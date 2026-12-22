"""Approval sheet (v2): a reviewer marks each case in a spreadsheet, and the marks come back as a decision log.

    gcsi review --input bill.csv          writes approvals.csv next to the report
    (a person fills in the last five columns)
    gcsi record --sheet approvals.csv     checks the sheet, adds it to decision_log.csv and prints a scorecard
    gcsi review ... --log decision_log.csv    does not ask again about cases already decided

Marks are a reviewer's judgment, not verified truth, and only flagged cases are ever marked, so the scorecard can say how often
people agreed with the tool. It cannot say how much the tool missed. Nothing is executed on an approval.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import pandas as pd

from .evaluation.stats import wilson
from .governance.audit import now_iso
from .schema import ACTION_CATALOG

FACTS = ["case_id", "cost_line", "direction", "started", "last_flagged_day", "off_forecast_per_week", "likely_cause",
         "proposed_action", "decision", "why", "reasoner", "policy_ref"]
MARKS = ["reviewer", "verdict", "real_problem", "actual_cause", "note"]
VERDICTS = ("approve", "reject")
PROBLEM = ("yes", "no", "unsure")
CAUSES = ("idle_resource", "runaway_job", "transfer_spike", "price_change", "demand", "new_workload", "one_off", "data_error", "other")
ASK_AGAIN = 1.5  # a decided case comes back if its weekly amount grows by more than this factor
SMALL_SAMPLE = 30


class SheetError(ValueError):
    """The sheet cannot be recorded as it stands."""


def case_id(cost_line: str, started: str, direction: str) -> str:
    return "case-" + hashlib.sha256(f"{cost_line}|{started}|{direction}".encode()).hexdigest()[:10]


def disarm(x):
    """Text from a billing file must not become a formula when a CSV is opened in a spreadsheet."""
    return "'" + x if isinstance(x, str) and x[:1] in ("=", "+", "-", "@", "\t", "\r") else x


def _rearm(x: str) -> str:
    return x[1:] if len(x) > 1 and x[0] == "'" and x[1] in "=+-@\t\r" else x


def _read(path: str | Path, what: str) -> pd.DataFrame:
    p = Path(path)
    if not p.is_file():
        raise SheetError(f"{what} not found: {p}")
    if p.suffix.lower() in (".xlsx", ".xls"):
        raise SheetError(f"{p.name}: save the sheet as CSV first")
    try:
        head = p.read_text(encoding="utf-8-sig").splitlines()[:1]
        sep = ";" if head and head[0].count(";") > head[0].count(",") else ","  # some spreadsheet locales save with semicolons
        df = pd.read_csv(p, sep=sep, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        raise SheetError(f"{p.name} could not be read as a CSV: {e}") from e
    missing = [c for c in FACTS + MARKS if c not in df.columns]
    if missing:
        raise SheetError(f"{p.name}: column(s) missing: {', '.join(missing)}")
    return df


def write_sheet(cases: pd.DataFrame, path: str | Path) -> Path:
    """Write the sheet with empty marks. A sheet that already has marks in it is never overwritten."""
    p, k = Path(path), 2
    while p.exists():
        try:
            marked = _read(p, "sheet")[MARKS].map(str.strip).ne("").any(axis=None)
        except SheetError:
            marked = True  # not ours, or not readable: leave it alone
        if not marked:
            break
        p = Path(path).with_name(f"{Path(path).stem}_{k}{Path(path).suffix}")
        k += 1
    out = cases.reindex(columns=FACTS)
    for c in MARKS:
        out[c] = ""
    out.map(disarm).to_csv(p, index=False, encoding="utf-8-sig")
    return p


def read_sheet(path: str | Path) -> pd.DataFrame:
    """Rows with a verdict, checked. All problems are reported together, with row numbers as a spreadsheet shows them."""
    name = Path(path).name
    df = _read(path, "sheet")
    df = df.map(lambda v: _rearm(v.strip()))
    for c in ("verdict", "real_problem", "actual_cause"):
        df[c] = df[c].str.lower().str.replace(" ", "_")
    df["verdict"] = df["verdict"].replace({"approved": "approve", "rejected": "reject"})
    marked = df[df[MARKS].ne("").any(axis=1)].copy()
    problems = []
    for i, r in marked.iterrows():
        at = f"row {i + 2}"
        for c in ("started", "last_flagged_day"):
            d = pd.to_datetime(r[c], errors="coerce")
            if pd.isna(d):
                problems.append(f"{at}: {c} is not a date ({r[c]!r})")
            else:
                marked.at[i, c] = r[c] = d.strftime("%Y-%m-%d")
        if case_id(r["cost_line"], r["started"], r["direction"]) != r["case_id"]:
            problems.append(f"{at}: the case details no longer match the case id; only the last five columns should be edited")
        if r["proposed_action"] not in ("", *ACTION_CATALOG):
            problems.append(f"{at}: unknown proposed_action {r['proposed_action']!r}")
        if r["verdict"] not in VERDICTS:
            problems.append(f"{at}: verdict must be approve or reject; found {r['verdict']!r}")
        if not r["reviewer"]:
            problems.append(f"{at}: reviewer is empty; a decision needs a name")
        if r["real_problem"] not in ("", *PROBLEM):
            problems.append(f"{at}: real_problem must be yes, no or unsure; found {r['real_problem']!r}")
        if r["actual_cause"] not in ("", *CAUSES):
            problems.append(f"{at}: actual_cause must be one of {', '.join(CAUSES)}; found {r['actual_cause']!r}")
        try:
            if not 0 <= float(r["off_forecast_per_week"]) < float("inf"):
                raise ValueError
        except ValueError:
            problems.append(f"{at}: off_forecast_per_week is not a number ({r['off_forecast_per_week']!r})")
    twice = marked.loc[marked["case_id"].duplicated(), "case_id"].unique()
    problems += [f"{c} appears more than once" for c in twice]
    if problems:
        more = f"\n  and {len(problems) - 20} more" if len(problems) > 20 else ""
        raise SheetError(f"{name}: nothing was recorded.\n  " + "\n  ".join(problems[:20]) + more)
    return marked[FACTS + MARKS].reset_index(drop=True)


def read_log(path: str | Path) -> pd.DataFrame:
    """Every recorded row, oldest first."""
    df = _read(path, "decision log")
    if "recorded_at" not in df.columns:
        raise SheetError(f"{Path(path).name} is not a decision log: it has no recorded_at column")
    df = df.map(_rearm)
    df["off_forecast_per_week"] = pd.to_numeric(df["off_forecast_per_week"], errors="coerce")
    return df


def latest(log: pd.DataFrame) -> pd.DataFrame:
    """One row per case. A later mark replaces an earlier one; the earlier row stays in the log."""
    return log.drop_duplicates("case_id", keep="last").reset_index(drop=True)


def record(sheet: str | Path, log: str | Path) -> tuple[int, pd.DataFrame]:
    """Add a filled sheet to the log. Returns (rows added, full log). The same marks are not added twice."""
    new, p = read_sheet(sheet), Path(log)
    if p.exists():
        now = latest(read_log(p)).set_index("case_id")[MARKS]
        same = [r.case_id in now.index and all(getattr(r, c) == now.at[r.case_id, c] for c in MARKS) for r in new.itertuples()]
        new = new[[not s for s in same]]
    if len(new):
        new = new.assign(recorded_at=now_iso())
        p.parent.mkdir(parents=True, exist_ok=True)
        cols = FACTS + MARKS + ["recorded_at"]
        with open(p, "a", newline="", encoding="utf-8") as fh:  # append only: past decisions are never rewritten
            w = csv.writer(fh)
            if fh.tell() == 0:
                w.writerow(cols)
            w.writerows([disarm(v) for v in row] for row in new[cols].itertuples(index=False))
    elif not p.exists():
        raise SheetError(f"{Path(sheet).name}: no marks found. Fill in reviewer and verdict, save as CSV, and try again")
    return len(new), read_log(p)


def earlier_decision(log: pd.DataFrame | None, cost_line: str, direction: str, start: str, end: str, weekly: float):
    """The latest mark on the same line over the same days, or None. A case that has grown well past it is asked again."""
    if log is None or log.empty:
        return None
    m = log[(log["cost_line"] == cost_line) & (log["direction"] == direction) & (log["started"] <= end) & (log["last_flagged_day"] >= start)]
    if m.empty:
        return None
    r = m.iloc[-1]
    return None if weekly > ASK_AGAIN * max(float(r["off_forecast_per_week"]), 1.0) else r


def _share(k: int, n: int) -> str:
    _, lo, hi = wilson(k, n)
    return f"{k} of {n} ({k / n:.0%}, 95% range {lo:.0%} to {hi:.0%})"


def scorecard(log: pd.DataFrame) -> str:
    """Plain-text summary of what reviewers said."""
    d = latest(log)
    n = len(d)
    out = [f"{n} case(s) decided by {d['reviewer'].str.lower().nunique()} reviewer(s)"]
    out.append(f"Proposals approved: {_share(int((d.verdict == 'approve').sum()), n)}")
    for a, g in d[d.proposed_action != ""].groupby("proposed_action"):
        out.append(f"  {a}: {int((g.verdict == 'approve').sum())} of {len(g)} approved")
    j = d[d.real_problem.isin(["yes", "no"])]
    if len(j):
        out.append(f"Flags that were a real problem: {_share(int((j.real_problem == 'yes').sum()), len(j))}")
        auto = j[(j.decision == "AUTO") & j.proposed_action.isin(["no_action", "recalculate_baseline"])]
        if len(auto):
            out.append(f"Accepted automatically but a real problem: {_share(int((auto.real_problem == 'yes').sum()), len(auto))}")
        yes = j[j.real_problem == "yes"]
        if len(yes):
            out.append(f"Off forecast in cases marked a real problem: {yes.off_forecast_per_week.sum():,.0f} a week")
    if n < SMALL_SAMPLE:
        out.append(f"Fewer than {SMALL_SAMPLE} decisions: read these as counts, not rates.")
    if not (d.decision == "AUTO").any():
        out.append("No automatic cases were marked, so nothing here says whether they were right. Spot check a few.")
    out.append("These are reviewers' judgments on flagged cases. Problems that were never flagged are not counted.")
    return "\n".join(out)
