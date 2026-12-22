"""Version-aware loader for FinOps FOCUS billing exports (FOCUS 1.0 to 1.4).

This module is new in v2 and is opt-in. The v1 loader `gcsi.ingest.load_focus` is unchanged, so every v1 command, default
and stored result behaves as before. Select this loader with `--format focus_any` (CLI) or call `load_focus_files`.

What it adds over the v1 loader:
  * reads one file, several files, a directory or a glob, in CSV, gzip CSV or Parquet (Parquet needs pyarrow);
  * accepts files from different FOCUS versions together ("version sharding"), by matching columns per file;
  * matches column names without regard to case, spaces, dashes or underscores;
  * lets the caller choose the cost measure (effective, billed, contracted or list);
  * refuses to add together rows in different billing currencies unless a currency is chosen;
  * returns a load report that says what was read, kept and dropped, so a reviewer can see what the numbers rest on.

Version detection is a lower bound taken from columns that a version introduced. It is a heuristic and is reported as
such. The columns used are those listed in the FOCUS 1.4 Cost and Usage column table with version notes:
1.2 BillingAccountType, 1.3 the Allocated* columns and ContractApplied, 1.4 CommitmentProgramEligibilityDetails,
PaymentCurrencyBilledCost and PaymentCurrencyInvoiceDetailId.

The loader is pure computation on local files. It makes no network calls and needs no credentials.
"""
from __future__ import annotations

import glob
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .ingest import make_entity, validate_panel

# Columns that first appeared in a version. Newest first. A file is labelled with the newest version it shows evidence of.
VERSION_MARKERS: tuple[tuple[str, frozenset[str]], ...] = (
    ("1.4", frozenset({"CommitmentProgramEligibilityDetails", "PaymentCurrencyBilledCost", "PaymentCurrencyInvoiceDetailId"})),
    ("1.3", frozenset({"AllocatedMethodDetails", "AllocatedMethodId", "AllocatedResourceId", "AllocatedResourceName",
                       "AllocatedTags", "ContractApplied"})),
    ("1.2", frozenset({"BillingAccountType"})),
)
ALLOCATION_COLUMNS = ("AllocatedMethodId", "AllocatedResourceId", "AllocatedMethodDetails", "AllocatedResourceName", "AllocatedTags")

# Field -> accepted column names, in order of preference. ProviderName is the 1.0 and 1.1 name; ServiceProviderName is the
# name in later versions (it is the name in the 1.4 column table).
ALIASES: dict[str, tuple[str, ...]] = {
    "date": ("ChargePeriodStart", "BillingPeriodStart"),
    "provider": ("ServiceProviderName", "ProviderName", "InvoiceIssuerName", "HostProviderName"),
    "category": ("ServiceCategory",),
    "service": ("ServiceName",),
    "usage": ("ConsumedQuantity", "PricingQuantity"),
    "charge_category": ("ChargeCategory",),
    "charge_class": ("ChargeClass",),
    "currency": ("BillingCurrency",),
}
COST_COLUMNS = {
    "effective": ("EffectiveCost", "BilledCost", "ContractedCost"),
    "billed": ("BilledCost",),
    "contracted": ("ContractedCost",),
    "list": ("ListCost",),
}
_READ_SUFFIXES = (".csv", ".csv.gz", ".parquet", ".pq")


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def detect_focus_version(columns: Iterable[str]) -> str:
    """Lowest FOCUS version consistent with the columns, from columns that a version introduced.

    Returns "1.4", "1.3" or "1.2" when a marker column is present, else "1.0-1.1" (the earlier versions cannot be told
    apart by the columns this loader reads). This is a lower bound: a file with no marker may still come from a later version.
    """
    have = {_norm(c) for c in columns}
    for version, markers in VERSION_MARKERS:
        if any(_norm(m) in have for m in markers):
            return version
    return "1.0-1.1"


@dataclass
class FileReport:
    path: str
    version: str
    rows_read: int
    rows_kept: int
    cost_column: str
    provider_column: str
    first_date: str
    last_date: str
    correction_rows: int = 0
    negative_cost_rows: int = 0
    allocation_columns: tuple = ()


@dataclass
class FocusLoadReport:
    files: list[FileReport] = field(default_factory=list)
    currencies: list[str] = field(default_factory=list)
    include_charges: tuple = ()
    cost_measure: str = "effective"
    notes: list[str] = field(default_factory=list)

    @property
    def versions(self) -> list[str]:
        return sorted({f.version for f in self.files})

    @property
    def rows_read(self) -> int:
        return sum(f.rows_read for f in self.files)

    @property
    def rows_kept(self) -> int:
        return sum(f.rows_kept for f in self.files)

    def to_text(self) -> str:
        lines = [
            f"FOCUS load: {len(self.files)} file(s), versions {', '.join(self.versions) or 'none'} (lower bounds from columns), "
            f"cost measure '{self.cost_measure}', charge categories {list(self.include_charges) or 'all'}",
            f"rows read {self.rows_read}, kept {self.rows_kept}, currencies {self.currencies or ['not stated']}",
        ]
        for f in self.files:
            lines.append(
                f"  {Path(f.path).name}: version >= {f.version}, {f.rows_read} read, {f.rows_kept} kept, cost={f.cost_column}, "
                f"provider={f.provider_column}, {f.first_date} to {f.last_date}, corrections {f.correction_rows}, negative cost rows {f.negative_cost_rows}"
            )
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)


def _expand(paths) -> list[Path]:
    if isinstance(paths, (str, Path)):
        paths = [paths]
    out: list[Path] = []
    for item in paths:
        p = Path(str(item))
        if p.is_dir():
            out += sorted(q for q in p.iterdir() if q.is_file() and q.name.lower().endswith(_READ_SUFFIXES))
        elif any(ch in str(item) for ch in "*?["):
            out += sorted(Path(x) for x in glob.glob(str(item)))
        elif p.is_file():
            out.append(p)
        else:
            raise FileNotFoundError(f"no such file or directory: {item}")
    if not out:
        raise ValueError("no FOCUS files found (looked for .csv, .csv.gz and .parquet)")
    return out


def _read(path: Path) -> pd.DataFrame:
    name = path.name.lower()
    if name.endswith((".parquet", ".pq")):
        try:
            return pd.read_parquet(path)
        except ImportError as e:  # pragma: no cover - depends on environment
            raise ImportError("Reading Parquet needs the optional package pyarrow (pip install pyarrow)") from e
    return pd.read_csv(path, low_memory=False)


def _column_map(df: pd.DataFrame) -> dict[str, str]:
    """Normalised column name -> actual name, first one wins."""
    out: dict[str, str] = {}
    for c in df.columns:
        out.setdefault(_norm(c), c)
    return out


def _pick(cmap: dict[str, str], names: Iterable[str]) -> str | None:
    for n in names:
        hit = cmap.get(_norm(n))
        if hit is not None:
            return hit
    return None


def _prepare(path: Path, cost: str, include_charges, usage_col: str | None) -> tuple[pd.DataFrame, FileReport]:
    df = _read(path)
    cmap = _column_map(df)
    version = detect_focus_version(df.columns)
    d = _pick(cmap, ALIASES["date"])
    c = _pick(cmap, COST_COLUMNS[cost])
    prov = _pick(cmap, ALIASES["provider"])
    cat = _pick(cmap, ALIASES["category"])
    svc = _pick(cmap, ALIASES["service"])
    missing = [k for k, v in (("date", d), ("cost", c), ("provider", prov), ("service category", cat), ("service", svc)) if v is None]
    if missing:
        raise ValueError(f"{path.name}: not a FOCUS file this loader can read; no column for {', '.join(missing)}")
    cc = _pick(cmap, ALIASES["charge_category"])
    klass = _pick(cmap, ALIASES["charge_class"])
    cur = _pick(cmap, ALIASES["currency"])
    u = usage_col if usage_col else _pick(cmap, ALIASES["usage"])
    if usage_col and usage_col not in df.columns:
        raise ValueError(f"{path.name}: usage column '{usage_col}' not found")
    n_read = len(df)
    corrections = int((df[klass].astype(str).str.lower() == "correction").sum()) if klass else 0
    if cc and include_charges:
        df = df[df[cc].isin(include_charges)]
    when = pd.to_datetime(df[d], utc=True, errors="coerce").dt.tz_localize(None).dt.normalize()
    costs = pd.to_numeric(df[c], errors="coerce")
    frame = pd.DataFrame({
        "_date": when, "_cost": costs, "_provider": df[prov], "_category": df[cat], "_service": df[svc],
        "_usage": pd.to_numeric(df[u], errors="coerce") if u else np.nan,
        "_currency": df[cur].astype("string") if cur else pd.Series(pd.NA, index=df.index, dtype="string"),
    })
    frame = frame.dropna(subset=["_date"])
    frame["_has_usage"] = bool(u)
    alloc = tuple(col for col in ALLOCATION_COLUMNS if _pick(cmap, [col]) is not None)
    rep = FileReport(
        path=str(path), version=version, rows_read=n_read, rows_kept=len(frame), cost_column=c, provider_column=prov,
        first_date=str(frame["_date"].min().date()) if len(frame) else "", last_date=str(frame["_date"].max().date()) if len(frame) else "",
        correction_rows=corrections, negative_cost_rows=int((frame["_cost"] < 0).sum()), allocation_columns=alloc,
    )
    return frame, rep


def load_focus_files(paths, cost: str = "effective", include_charges=("Usage",), currency: str | None = None,
                     usage_col: str | None = None, provider_map: dict | None = None) -> tuple[pd.DataFrame, FocusLoadReport]:
    """Load FOCUS billing files (any mix of versions 1.0 to 1.4) into the canonical entity panel plus a load report.

    paths           file, directory, glob, or a list of these
    cost            'effective' (default, falls back to BilledCost then ContractedCost), 'billed', 'contracted' or 'list'
    include_charges ChargeCategory values to keep. Default ('Usage',) as in v1, so purchases, taxes and credits do not
                    appear as anomalies. Pass () to keep every row.
    currency        keep only rows in this BillingCurrency. If None and the files hold more than one currency, the load
                    stops, because amounts in different currencies must not be added together.
    usage_col       override the usage column (default ConsumedQuantity, then PricingQuantity)
    provider_map    optional {old name: new name} applied to provider values, to join entities across versions whose
                    provider names differ (for example {'Amazon Web Services': 'AWS'})

    The grain and entity names are the same as the v1 loader: provider | service category | service, one row per day.
    """
    if cost not in COST_COLUMNS:
        raise ValueError(f"cost must be one of {sorted(COST_COLUMNS)}")
    report = FocusLoadReport(include_charges=tuple(include_charges or ()), cost_measure=cost)
    frames = []
    for path in _expand(paths):
        frame, rep = _prepare(path, cost, include_charges, usage_col)
        frames.append(frame)
        report.files.append(rep)
        if rep.allocation_columns:
            report.notes.append(f"{path.name}: split cost allocation columns present ({', '.join(rep.allocation_columns)}); "
                                "costs are summed as given and allocation is not interpreted")
        if rep.cost_column != COST_COLUMNS[cost][0]:
            report.notes.append(f"{path.name}: {COST_COLUMNS[cost][0]} not present, used {rep.cost_column}")
    df = pd.concat(frames, ignore_index=True)
    if provider_map:
        df["_provider"] = df["_provider"].replace(provider_map)
    if len(report.versions) > 1 and not provider_map:
        report.notes.append("files come from different FOCUS versions; provider names can differ between versions "
                            "(for example 'AWS' and 'Amazon Web Services'), so check entity names or pass provider_map")
    cur = df["_currency"].dropna().astype(str)
    report.currencies = sorted(cur.unique().tolist())
    if currency:
        df = df[df["_currency"].astype("string") == currency]
        if df.empty:
            raise ValueError(f"no rows in currency {currency}; found {report.currencies}")
    elif len(report.currencies) > 1:
        raise ValueError(f"files hold several billing currencies {report.currencies}; pass currency=... to pick one")
    # overlapping exports can double count a period; say so rather than guess
    spans = [(r.first_date, r.last_date, Path(r.path).name) for r in report.files if r.first_date]
    for i in range(len(spans)):
        for j in range(i + 1, len(spans)):
            if spans[i][0] <= spans[j][1] and spans[j][0] <= spans[i][1]:
                report.notes.append(f"date ranges of {spans[i][2]} and {spans[j][2]} overlap; check the files are not the same period twice")
    if df.empty:
        raise ValueError("no rows left after filtering; check include_charges and currency")
    has_usage = bool(df["_has_usage"].any())
    grp = df.groupby(["_date", "_provider", "_category", "_service"], as_index=False).agg(
        spend=("_cost", "sum"), usage=("_usage", "sum"))
    if not has_usage:
        grp["usage"] = np.nan
    panel = pd.DataFrame({
        "date": grp["_date"], "product": grp["_service"], "provider": grp["_provider"], "category": grp["_category"],
        "spend": grp["spend"], "usage": grp["usage"].astype(float),
    })
    panel["entity"] = [make_entity(a, b, c_) for a, b, c_ in zip(panel["product"], panel["provider"], panel["category"])]
    return validate_panel(panel), report
