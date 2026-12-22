"""Labeled synthetic data with several drivers (v2). Eight products by three categories: 24 cost lines.

Each line's spend is a fixed part plus a part that follows product usage plus a part that follows customers, mixed differently
by category. Revenue follows usage and drives nothing, so it is a tempting but redundant driver. The answer to every event is
known because it was put there. Data built from drivers favors a method that reads drivers: use it to check that the rule
works as stated, not to claim performance on real spend.

  idle_resource, runaway_job     waste    spend rises, no driver moves
  stranded_capacity              waste    usage and customers fall, spend stays where it was
  usage_surge, customer_surge    benign   one driver rises and spend follows it
  demand_fall                    benign   drivers fall and spend falls with them
  unexplained_fall               check    spend falls, no driver moves (outage, missing data)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .ingest import make_entity

NOISE = {"low": 0.03, "medium": 0.06, "high": 0.12}
MIX = {"compute": (0.70, 0.05), "storage": (0.05, 0.70), "observability": (0.38, 0.37)}  # usage part, customer part
WASTE = ("idle_resource", "runaway_job", "stranded_capacity")
BENIGN = ("usage_surge", "customer_surge", "demand_fall")


def generate(noise: str, seed: int, n_days: int = 150) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (billing panel, driver table by product, events)."""
    sd = NOISE[noise]
    rng = np.random.default_rng([seed, list(NOISE).index(noise), 77])
    dates = pd.date_range("2025-01-01", periods=n_days)
    t, weekend = np.arange(n_days), dates.dayofweek.to_numpy() >= 5
    kinds = list(rng.permutation(["usage_surge", "customer_surge", "demand_fall", "stranded_capacity",
                                  "idle_resource", "runaway_job", "unexplained_fall", "none"]))
    rows, drv, events = [], [], []
    for p, kind in enumerate(kinds):  # one event per product keeps every label unambiguous
        prod, s, dur = f"P{p + 1}", int(rng.integers(60, 115)), int(rng.integers(12, 25))
        on = (t >= s) & (t < s + dur)
        usage = 1e5 * (1 + rng.uniform(0, 0.002) * t) * np.where(weekend, 0.85, 1.05) * np.exp(np.cumsum(rng.normal(0, 0.015, n_days)))
        cust = 200 * (1 + rng.uniform(0, 0.002) * t) * np.exp(np.cumsum(rng.normal(0, 0.012, n_days)))
        ub, cb = usage.mean(), cust.mean()
        up, down = rng.uniform(1.5, 2.2), rng.uniform(0.45, 0.65)
        u_cost, c_cost = usage.copy(), cust.copy()  # what the cost responds to
        if kind == "usage_surge":
            usage = u_cost = np.where(on, usage * up, usage)
        elif kind == "customer_surge":
            cust = c_cost = np.where(on, cust * up, cust)
        elif kind in ("demand_fall", "stranded_capacity"):
            usage, cust = np.where(on, usage * down, usage), np.where(on, cust * down, cust)
            if kind == "demand_fall":
                u_cost, c_cost = usage, cust
        hit = str(rng.choice(list(MIX)))
        for cat, (a, b) in MIX.items():
            base = float(np.clip(rng.lognormal(np.log(600), 0.6), 150, 4000))
            y = base * ((1 - a - b) + a * u_cost / ub + b * c_cost / cb)
            touched = {"usage_surge": a > 0.2, "customer_surge": b > 0.2, "demand_fall": True, "stranded_capacity": True}.get(kind, cat == hit)
            if touched and kind == "idle_resource":
                y = y + on * base * rng.uniform(0.4, 1.0)
            elif touched and kind == "runaway_job":
                y = y + on * base * np.interp(t, [s, s + dur], [0.2, rng.uniform(1.0, 2.0)])
            elif touched and kind == "unexplained_fall":
                y = np.where(on, y * rng.uniform(0.3, 0.6), y)
            ent = make_entity(prod, "AWS", cat)
            rows.append(pd.DataFrame({"date": dates, "entity": ent, "product": prod, "provider": "AWS", "category": cat,
                                      "spend": np.round(np.clip(y * (1 + rng.normal(0, sd, n_days)), 0, None), 2)}))
            if kind != "none" and touched:
                events.append({"entity": ent, "kind": kind, "start": dates[s], "end": dates[min(s + dur - 1, n_days - 1)]})
        drv.append(pd.DataFrame({"date": dates, "product": prod, "usage": np.round(usage * (1 + rng.normal(0, 0.02, n_days)), 1),
                                 "customers": np.round(cust), "revenue": np.round(usage * 0.02 * (1 + rng.normal(0, 0.05, n_days)), 2)}))
    return pd.concat(rows, ignore_index=True), pd.concat(drv, ignore_index=True), pd.DataFrame(events)
