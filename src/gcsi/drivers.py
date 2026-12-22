"""Multi-driver forecast and detection (v2, opt-in): spend explained by business drivers, not by the bill alone.

Three sources meet here: cloud spend, product usage and customer or revenue metrics. For each cost line

    spend_t = b0 + b1 * trend_t + sum_i( w_i * driver_i,t ) + weekday effects + e_t,   w_i >= 0

fitted on a trailing window of past days only. A driver may only raise the forecast when it rises, so a chance negative link
is never used. A day that leaves the forecast range is flagged. The incident then carries how much of the change the drivers
explain, weighted by what each driver has contributed to that line so far. A rise that the drivers explain is demand. A rise
they do not explain, or a cost that stays up after its drivers fall, is an incident.

The weights are associations in past data. They are not proof of cause. The v1 detector in `anomaly/detectors.py` is unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from .anomaly import attach_evidence, build_incidents
from .anomaly.detectors import _confirm
from .config import PolicyConfig, ResidualConfig
from .forecast import design_matrix
from .ingest import densify

JOIN_KEYS = ("entity", "product", "provider", "category")
MAX_DRIVERS = 6  # more than this cannot be told apart on a six-week window
DRIVER_WINDOW_DAYS = 84  # twelve weeks: six (the v1 window) is too short to tell several drivers apart
MAX_GAP_DAYS = 7  # a missing driver value is carried forward at most this long


@dataclass
class DriverTable:
    """Daily drivers matched to the cost lines of one panel."""

    names: list[str]
    values: pd.DataFrame  # date, entity, one column per driver
    notes: list[str] = field(default_factory=list)


def _is_id(name: str) -> bool:
    return name in ("id", "key") or name.endswith(("_id", "_key", " id", " key"))


def read_driver_file(path: str | Path, only=None) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    """Read one CSV. Returns (daily table, join keys, driver names, notes)."""
    p = Path(path)
    df = pd.read_csv(p)
    df.columns = [str(c).strip().lower() for c in df.columns]
    if df.columns.duplicated().any():
        raise ValueError(f"{p.name}: two columns have the same name")
    if "date" not in df.columns:
        raise ValueError(f"{p.name}: a driver file needs a 'date' column")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].isna().any():
        raise ValueError(f"{p.name}: {int(df['date'].isna().sum())} row(s) have no readable date")
    df["date"] = df["date"].dt.tz_localize(None).dt.normalize()
    keys = [k for k in JOIN_KEYS if k in df.columns]
    names = [c for c in df.columns if c not in ("date", *JOIN_KEYS) and pd.api.types.is_numeric_dtype(df[c])]
    ids = [c for c in names if _is_id(c)]
    names = [c for c in names if c not in ids and (not only or c in only)]
    other = [c for c in df.columns if c not in ("date", *JOIN_KEYS, *names, *ids) and not pd.api.types.is_numeric_dtype(df[c])]
    if not names:
        raise ValueError(f"{p.name}: no numeric driver column found" + (f" among {', '.join(only)}" if only else ""))
    notes = [f"{p.name}: {', '.join(ids)} read as identifiers and left out"] if ids else []
    if df.duplicated(["date", *keys]).any():
        notes.append(f"{p.name}: several rows per day were added up" + (f" across {', '.join(other)}" if other else "")
                     + ". That is right for counts and amounts, not for rates or averages.")
    for k in keys:
        df[k] = df[k].astype(str).str.strip()
    return df.groupby(["date", *keys], as_index=False)[names].sum(min_count=1), keys, names, notes


def match_drivers(panel: pd.DataFrame, paths, include_usage: bool = True, only=None) -> DriverTable:
    """Match driver files to cost lines on whatever keys each file has (entity, product, provider, category, or none).
    `only` keeps the named driver columns and ignores the rest."""
    only = [str(c).strip().lower() for c in only or []]
    dense = densify(panel)
    out, names, notes = dense[["date", *JOIN_KEYS]].copy(), [], []
    if include_usage and dense["usage"].notna().any():
        out["usage"], names = dense["usage"], ["usage"]
    for path in paths:
        tab, keys, cols, n = read_driver_file(path, only)
        notes += n
        clash = [c for c in cols if c in names]
        if clash:
            raise ValueError(f"{Path(path).name}: driver name(s) {', '.join(clash)} already used; rename the column, or name the "
                             "drivers you want with --use")
        for k in keys:
            out[k] = out[k].astype(str)
        out = out.merge(tab, on=["date", *keys], how="left")
        names += cols
        hit = out.groupby("entity")[cols].agg(lambda s: s.notna().any()).any(axis=1)
        if not hit.any():
            raise ValueError(f"{Path(path).name}: nothing matched. The file is joined on {', '.join(['date', *keys])}; check that "
                             "names and dates agree with the billing file")
        if not hit.all():
            notes.append(f"{Path(path).name}: {int((~hit).sum())} of {len(hit)} cost lines have no matching driver")
    if not names:
        raise ValueError("no drivers to use")
    absent = [c for c in only if c not in names]
    if absent:
        raise ValueError(f"driver(s) not found in any file: {', '.join(absent)}")
    if len(names) > MAX_DRIVERS:
        raise ValueError(f"{len(names)} drivers given; at most {MAX_DRIVERS} can be told apart. Name the ones that should move spend with --use")
    return DriverTable(names, out[["date", "entity", *names]], notes)


def _fit(B: np.ndarray, D: np.ndarray, y: np.ndarray, floor_abs: float, floor_rel: float):
    """Least squares with free base terms and non-negative driver weights. Returns (base, weights, robust scale)."""
    X = np.column_stack([B, D])
    s = np.where(X.std(axis=0) > 1e-12, X.std(axis=0), 1.0)
    lo = np.r_[np.full(B.shape[1], -np.inf), np.zeros(D.shape[1])]
    beta = lsq_linear(X / s, y, bounds=(lo, np.inf), method="bvls").x / s
    r = y - X @ beta
    n, p = X.shape
    mad = 1.4826 * np.median(np.abs(r - np.median(r))) * np.sqrt(n / max(n - p, 1))
    k = B.shape[1]
    return beta[:k], beta[k:], float(max(mad, floor_abs, floor_rel * np.mean(np.abs(y))))


def driver_detector(panel: pd.DataFrame, table: DriverTable | None, cfg: ResidualConfig = ResidualConfig(),
                    window: int = DRIVER_WINDOW_DAYS) -> pd.DataFrame:
    """Same rules as the v1 residual detector, with several drivers. Adds columns `flag_low` and `alert_low` for falls,
    `d_<name>` with the driver value used and `w_<name>` with that driver's share of the driver-linked spend.
    `table` None gives a forecast with no drivers, used as the comparison."""
    panel = densify(panel)
    names = table.names if table else []
    vals = dict(tuple(table.values.groupby("entity"))) if table else {}
    parts = []
    for ent, g in panel.groupby("entity", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        n, y = len(g), g["spend"].to_numpy(float)
        B = design_matrix(g["date"].to_numpy(), None, g["date"].iloc[0], use_usage=False)
        D = np.full((n, len(names)), np.nan)
        if ent in vals:
            v = vals[ent].set_index("date").reindex(g["date"])[names]
            D = v.ffill(limit=MAX_GAP_DAYS).to_numpy(float)  # carried forward only: no later value is ever used
        expected, scale, z = (np.full(n, np.nan) for _ in range(3))
        W = np.zeros((n, len(names)))
        high, low, excluded = (np.zeros(n, dtype=bool) for _ in range(3))
        fit, fit_t, streak = None, -(10**9), 0
        for t in range(cfg.min_train_days, n):
            if (fit is None or t - fit_t >= cfg.refit_every) and streak == 0:
                lo = max(0, t - window)
                idx = np.arange(lo, t)[~excluded[lo:t]]
                use = [j for j in range(len(names)) if np.isfinite(D[idx, j]).all() and D[idx, j].std() > 0]
                if len(idx) >= int(0.6 * cfg.min_train_days):
                    b, w, sc = _fit(B[idx], D[np.ix_(idx, use)], y[idx], cfg.scale_floor_abs, cfg.scale_floor_rel)
                    part = w * np.abs(D[np.ix_(idx, use)]).mean(axis=0)
                    fit, fit_t = (b, w, sc, use, part / part.sum() if part.sum() > 0 else part), t
            if fit is None:
                continue
            b, w, sc, use, share = fit
            if not np.isfinite(D[t, use]).all():
                continue  # a driver this line depends on is missing today: do not guess
            expected[t] = max(float(B[t] @ b + D[t, use] @ w), 0.0)
            W[t, use], scale[t] = share, sc
            r = y[t] - expected[t]
            z[t] = r / sc
            size = max(cfg.min_abs_excess_usd, cfg.min_rel_excess * expected[t])
            high[t] = z[t] >= cfg.z_thresh and r >= size
            low[t] = z[t] <= -cfg.z_thresh and -r >= size
            hit = high[t] or low[t]
            streak, excluded[t] = (streak + 1 if hit else 0), hit
        zz = np.nan_to_num(z, nan=0.0)
        out = pd.DataFrame({"date": g["date"], "entity": ent, "spend": y, "usage": g["usage"], "expected": expected, "scale": scale,
                            "z": z, "excess": y - expected, "flag": high, "alert": _confirm(high, zz, cfg.persistence, cfg.spike_z),
                            "flag_low": low, "alert_low": _confirm(low, -zz, cfg.persistence, cfg.spike_z)})
        for j, nm in enumerate(names):
            out[f"d_{nm}"], out[f"w_{nm}"] = D[:, j], W[:, j]
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


def explain(ev: dict, g: pd.DataFrame, names: list[str], start: str, detect: str, baseline_days: int = 14) -> None:
    """Add driver changes to an evidence packet and set the explained share from all drivers together."""
    d0, d1 = pd.Timestamp(start), pd.Timestamp(detect)
    seg, pre = g[(g["date"] >= d0) & (g["date"] <= d1)], g[g["date"] < d0].tail(baseline_days)
    drivers, moved, weight = {}, 0.0, 0.0
    for nm in names:
        a, b = pre[f"d_{nm}"].mean(), seg[f"d_{nm}"].mean()
        if not (np.isfinite(a) and np.isfinite(b)) or a <= 0:
            continue
        w = float(seg[f"w_{nm}"].iloc[0])
        chg = (b - a) / a
        drivers[nm] = {"change_pct": round(100 * chg, 1), "weight": round(w, 2)}
        moved, weight = moved + w * chg, weight + w
    ev["drivers"] = drivers
    spend = ev["spend_change_pct"]
    if not drivers:
        ev["usage_explained_share"] = ev["usage_change_pct"] = None
        return
    # the router reads `usage_explained_share`; here it covers every driver
    ev["driver_change_pct"] = round(100 * moved / weight, 1) if weight > 0 else 0.0
    # A change is explained only if spend moved the way it was flagged. Cost that stays put while its drivers fall is not.
    way = 1 if ev["direction"] == "rise" else -1
    ok = weight > 0 and spend is not None and way * spend > 5
    ev["usage_explained_share"] = round(float(np.clip(ev["driver_change_pct"] / spend, 0.0, 1.0)), 2) if ok else 0.0


def driver_incidents(daily: pd.DataFrame, names: list[str], policy: PolicyConfig, drops: bool = False) -> list:
    groups = dict(tuple(daily.groupby("entity", sort=False)))
    incs = attach_evidence(build_incidents(daily, "driver"), daily, policy)
    for i in incs:
        i.evidence["direction"] = "rise"
    if drops:
        low = daily.assign(flag=daily["flag_low"], alert=daily["alert_low"])
        falls = attach_evidence(build_incidents(low, "driver_low", tag="fall"), low, policy)
        for i in falls:  # sizes are reported as positive amounts, with the direction stated
            i.evidence |= {"direction": "fall", "z_score": abs(i.evidence["z_score"]),
                           "impact_measured_usd_per_week": round(abs(i.evidence["excess_daily_usd"]) * policy.period_days, 2)}
        incs += falls
    for i in incs:
        explain(i.evidence, groups[i.entity], names, i.start, i.detect)
    return incs


def forecast_error(daily: pd.DataFrame, days: pd.Series | None = None) -> float:
    """Sum of absolute misses over sum of spend (WAPE), one step ahead, on scored days. `days` limits which rows count."""
    ok = daily["expected"].notna() & (True if days is None else days)
    s = daily.loc[ok, "spend"]
    return float((s - daily.loc[ok, "expected"]).abs().sum() / s.abs().sum()) if s.abs().sum() > 0 else float("nan")
