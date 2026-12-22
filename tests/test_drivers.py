from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from gcsi import cli, ingest, synth_drivers
from gcsi.config import PolicyConfig
from gcsi.drivers import driver_detector, driver_incidents, explain, match_drivers, read_driver_file
from gcsi.policy import ReviewPolicy
from gcsi.review import load_input, run_review

N, AT = 130, 100


def make(tmp_path, spend, seed=0, **drivers):
    """One cost line, plus a driver file. `spend` is a function of the drivers dict."""
    rng = np.random.default_rng(seed)
    d = pd.date_range("2025-01-01", periods=N)
    wob = lambda: np.exp(np.cumsum(rng.normal(0, 0.02, N)))
    drv = {k: base * wob() * np.where(np.arange(N) >= AT, mult, 1.0) for k, (base, mult) in drivers.items()}
    y = spend(drv) * (1 + rng.normal(0, 0.01, N))
    f = tmp_path / "drivers.csv"
    pd.DataFrame({"date": d, "product": "P1", **drv}).to_csv(f, index=False)
    return pd.DataFrame({"date": d, "entity": "P1|AWS|x", "product": "P1", "provider": "AWS", "category": "x", "spend": y}), f


mix = lambda d: 200 + 5 * d["usage"] + 3 * d["customers"]


def cases(panel, f, **pol):
    return run_review(panel, replace(ReviewPolicy(), **pol), drivers=[f]).cases


# --- the rule: a change is an incident unless its drivers moved with it --------
def test_rise_with_no_driver_move_is_unexplained(tmp_path):
    panel, f = make(tmp_path, mix, usage=(100, 1), customers=(100, 1))
    panel.loc[AT:, "spend"] += 600
    c = cases(panel, f)[0]
    assert c.evidence["usage_explained_share"] < 0.3 and c.route == "REVIEW" and not c.is_fall


def test_customer_growth_is_not_called_waste(tmp_path):
    panel, f = make(tmp_path, mix, usage=(100, 1), customers=(100, 1.8))
    assert all(c.decision.obj.action_class == "recalculate_baseline" for c in cases(panel, f))


def test_cost_that_stays_up_after_drivers_fall_is_an_incident(tmp_path):
    panel, f = make(tmp_path, mix, usage=(100, 1), customers=(100, 1))
    drv = pd.read_csv(f)
    drv.loc[AT:, ["usage", "customers"]] *= 0.5
    drv.to_csv(f, index=False)
    c = cases(panel, f)[0]
    assert c.evidence["usage_explained_share"] == 0 and "stayed up" in c.decision.obj.causal_factors[0]["factor"] and c.route == "REVIEW"


def test_falls_are_flagged_only_when_asked(tmp_path):
    panel, f = make(tmp_path, mix, usage=(100, 1), customers=(100, 1))
    panel.loc[AT:, "spend"] *= 0.4
    assert not cases(panel, f)
    c = cases(panel, f, flag_drops=True)[0]
    assert c.is_fall and c.weekly > 0 and c.excess_to_date > 0 and c.decision.obj.action_class == "send_alert"


def test_a_move_against_the_flag_never_counts_as_explained():
    g = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=20), "d_u": [100.0] * 15 + [50.0] * 5, "w_u": 1.0})
    ev = {"direction": "rise", "spend_change_pct": -10.0, "usage_change_pct": None}
    explain(ev, g, ["u"], "2025-01-16", "2025-01-17")
    assert ev["usage_explained_share"] == 0.0


# --- forecast ------------------------------------------------------------------
def test_unrelated_driver_gets_no_say_and_weights_never_go_negative(tmp_path):
    panel, f = make(tmp_path, lambda d: 1000 - 2 * d["noise"] + 5 * d["usage"], usage=(100, 1), noise=(100, 1))
    d = driver_detector(panel, match_drivers(panel, [f]))
    w = d[d.expected.notna()]
    assert (w.w_noise >= 0).all() and (w.w_usage >= 0).all() and w.w_noise.mean() < 0.1 < 0.8 < w.w_usage.mean()


def test_no_look_ahead(tmp_path):
    panel, f = make(tmp_path, mix, usage=(100, 1), customers=(100, 1))
    full = driver_detector(panel, match_drivers(panel, [f]))
    changed, drv = panel.copy(), pd.read_csv(f)
    changed.loc[90:, "spend"] *= 7
    drv.loc[90:, ["usage", "customers"]] *= 7
    drv.to_csv(f, index=False)
    other = driver_detector(changed, match_drivers(changed, [f]))
    pd.testing.assert_frame_equal(full.iloc[:90], other.iloc[:90])


def test_missing_driver_days_are_skipped_not_guessed(tmp_path):
    panel, f = make(tmp_path, mix, usage=(100, 1), customers=(100, 1))
    pd.read_csv(f).iloc[:95].to_csv(f, index=False)
    d = driver_detector(panel, match_drivers(panel, [f]))
    assert d.expected[95:102].notna().all() and d.expected[102:104].isna().all()  # carried 7 days, then no score


# --- driver files --------------------------------------------------------------
def test_sample_metrics_and_logs_load_as_two_driver_files():
    panel = ingest.load_any("data/sample")
    t = match_drivers(panel, ["data/sample/customer_metrics.csv", "data/sample/product_logs.csv"], include_usage=False,
                      only=["Daily_Revenue", "api_calls"])
    assert t.names == ["daily_revenue", "api_calls"] and any("added up" in n for n in t.notes) and any("identifiers" in n for n in t.notes)
    assert len(t.values) == panel.entity.nunique() * panel.date.nunique()


@pytest.mark.parametrize("text,msg", [
    ("day,usage\n2025-01-01,1\n", "'date' column"),
    ("date,usage\nnot a date,1\n", "no readable date"),
    ("date,product\n2025-01-01,P1\n", "no numeric driver"),
    ("date,product,usage\n2025-01-01,Other,1\n", "nothing matched"),
    ("date,usage,Usage\n2025-01-01,1,2\n", "same name"),
    ("date," + ",".join(f"d{i}" for i in range(7)) + "\n2025-01-01" + ",1" * 7 + "\n", "at most 6"),
])
def test_bad_driver_files_are_refused(tmp_path, text, msg):
    panel, _ = make(tmp_path, mix, usage=(100, 1), customers=(100, 1))
    f = tmp_path / "bad.csv"
    f.write_text(text)
    with pytest.raises(ValueError, match=msg):
        match_drivers(panel, [f])


def test_billed_quantity_is_left_out_when_business_drivers_are_given(tmp_path):
    p, f = make(tmp_path, mix, usage=(100, 1), customers=(100, 1))
    pd.DataFrame({"ChargePeriodStart": p.date, "EffectiveCost": p.spend, "ProviderName": "AWS", "ServiceCategory": "x", "ServiceName": "P1",
                  "ConsumedQuantity": p.spend, "ChargeCategory": "Usage", "BillingCurrency": "USD"}).to_csv(tmp_path / "focus.csv", index=False)
    panel, rep = load_input(tmp_path / "focus.csv")
    r = run_review(panel, load_report=rep, drivers=[f])
    assert r.facts["drivers"] == ["usage", "customers"] and r.facts["error_with"] < r.facts["error_without"]


def test_labeled_data_catches_waste_and_spares_customer_growth(tmp_path):
    panel, drv, ev = synth_drivers.generate("low", 500)
    f = tmp_path / "d.csv"
    drv.to_csv(f, index=False)
    t = match_drivers(panel, [f])
    incs = driver_incidents(driver_detector(panel, t), t.names, PolicyConfig(), drops=True)
    hit = lambda e: [i for i in incs if i.entity == e.entity and str(e.start.date()) <= i.detect and i.start <= str(e.end.date())]
    for e in ev[ev.kind.isin(["idle_resource", "runaway_job", "unexplained_fall"])].itertuples():
        assert hit(e) and hit(e)[0].evidence["usage_explained_share"] < 0.6


def test_command_line_with_two_driver_files(tmp_path, capsys):
    panel, f = make(tmp_path, mix, usage=(100, 1), customers=(100, 1))
    d = pd.read_csv(f)
    a, b, bill = tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "bill.csv"
    d[["date", "product", "usage"]].to_csv(a, index=False)
    d[["date", "product", "customers"]].to_csv(b, index=False)
    panel.to_csv(bill, index=False)
    cli.main(["review", "--input", str(bill), "--drivers", str(a), "--drivers", str(b), "--out", str(tmp_path / "o")])
    assert "Forecast built from: usage, customers" in (tmp_path / "o" / "report.html").read_text()
    with pytest.raises(SystemExit, match="already used"):
        cli.main(["review", "--input", str(bill), "--drivers", str(a), "--drivers", str(a), "--out", str(tmp_path / "o")])


def test_read_driver_file_strips_names(tmp_path):
    f = tmp_path / "d.csv"
    f.write_text(" Date , Product ,Usage\n2025-01-01, P1 ,3\n")
    tab, keys, names, _ = read_driver_file(f)
    assert (keys, names, tab["product"][0]) == (["product"], ["usage"], "P1")
