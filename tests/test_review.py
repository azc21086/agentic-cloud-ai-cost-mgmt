import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from gcsi import cli, synth
from gcsi.governance import AuditLog
from gcsi.llm.base import CachedLLM, LLMResponse
from gcsi.policy import PolicyError, ReviewPolicy, load_policy, policy_from_dict, policy_text, write_template
from gcsi.review import decisions_table, load_input, render_html, run_review


def panel_with_step(name="Svc|AWS|compute", before=100.0, after=300.0, usage=None, days=80, at=60):
    d = pd.date_range("2025-01-01", periods=days)
    s = np.where(np.arange(days) < at, before, after)
    u = np.full(days, 50.0) if usage is None else usage
    return pd.DataFrame({"date": d, "entity": name, "product": "Svc", "provider": "AWS", "category": "compute", "spend": s, "usage": u})


# --- policy file -----------------------------------------------------------
def test_template_matches_built_in_defaults(tmp_path):
    p = write_template(tmp_path / "policy.toml")
    assert load_policy(p).digest() == ReviewPolicy().digest()
    with pytest.raises(PolicyError, match="already exists"):
        write_template(p)


def test_policy_round_trips_through_its_file(tmp_path):
    pol = policy_from_dict({"limits": {"max_weekly_impact": 1234567.5, "min_confidence": 0.915, "automatic_actions": [], "hold_new_cost_lines": False},
                            "detection": {"min_daily_excess": 0.5, "sensitivity": 4, "days_to_confirm": 3}})
    f = tmp_path / "p.toml"
    f.write_text(policy_text(pol))
    assert load_policy(f).digest() == pol.digest() != ReviewPolicy().digest()


@pytest.mark.parametrize("raw,msg", [
    ({"limits": {"max_weekly_impct": 1}}, "unknown setting"),
    ({"limit": {}}, "unknown setting"),
    ({"limits": {"max_weekly_impact": -1}}, "max_weekly_impact"),
    ({"limits": {"max_weekly_impact": float("inf")}}, "max_weekly_impact"),
    ({"limits": {"min_confidence": 80}}, "between 0 and 1"),
    ({"limits": {"min_confidence": True}}, "min_confidence"),
    ({"limits": {"automatic_actions": ["delete_everything"]}}, "not a known action"),
    ({"limits": {"automatic_actions": ["purchase_commitment"]}}, "cannot be undone"),
    ({"limits": {"automatic_actions": "send_alert"}}, "must be a list"),
    ({"limits": {"hold_new_cost_lines": "no"}}, "true or false"),
    ({"detection": {"days_to_confirm": 0}}, "days_to_confirm"),
])
def test_bad_policies_are_refused(raw, msg):
    with pytest.raises(PolicyError, match=msg):
        policy_from_dict(raw)


# --- review ----------------------------------------------------------------
def test_unexplained_rise_goes_to_a_person():
    c, = run_review(panel_with_step()).cases
    assert c.route == "REVIEW" and c.is_open and "ACTION_NOT_PRE_APPROVED" in c.decision.obj.reason_codes
    assert c.excess_to_date == pytest.approx(20 * 200, rel=0.05)


def test_missing_usage_is_not_reported_as_flat_usage():
    c, = run_review(panel_with_step(usage=np.nan)).cases
    assert c.decision.obj.action_class == "send_alert" and "no usage or driver data" in c.decision.obj.causal_factors[0]["factor"]


def test_new_cost_line_is_held_and_the_hold_can_be_switched_off():
    panel = synth.generate("lumpy", 1001, 120, 6, 3).panel
    pick = lambda pol: next(c for c in run_review(panel, pol).cases
                            if c.entity == "Alpha|Google Cloud|storage" and c.start == "2025-02-03")
    held, free = pick(ReviewPolicy()), pick(replace(ReviewPolicy(), hold_new_cost_lines=False))
    assert (held.route, held.decision.obj.reason_codes) == ("REVIEW", ["NEW_COST_LINE"])
    assert free.route == "AUTO"


def test_holds_never_loosen_a_route_and_limits_are_obeyed():
    panel = synth.generate("growth", 1000, 120, 6, 3).panel
    pol = policy_from_dict({"limits": {"max_weekly_impact": 500}})
    a = {(c.entity, c.start): c for c in run_review(panel, pol).cases}
    b = {(c.entity, c.start): c for c in run_review(panel, replace(pol, hold_new_cost_lines=False)).cases}
    assert a.keys() == b.keys()
    assert all(b[k].route == "AUTO" for k, c in a.items() if c.route == "AUTO")
    assert all(c.weekly <= 500 for c in a.values() if c.route == "AUTO")


def test_short_history_and_unfit_limits_are_said_plainly():
    r = run_review(panel_with_step(days=20, at=15))
    assert not r.cases and "Not enough history" in r.warnings[0] and "Nothing could be checked" in render_html(r)
    assert any("Limits do not fit" in w for w in run_review(panel_with_step(before=1, after=3)).warnings)


def test_input_text_is_escaped_in_html_and_csv():
    r = run_review(panel_with_step(name="=cmd()<script>alert(1)</script>"))
    assert "<script" not in render_html(r) and "http" not in render_html(r)
    assert decisions_table(r)["cost_line"][0].startswith("'=")


def test_failed_model_calls_go_to_a_person_and_are_not_cached(tmp_path):
    class Down:
        name = "down"

        def complete(self, *a, **k):
            return LLMResponse(text="", model="down", error="timeout")

    cache = tmp_path / "c.jsonl"
    c, = run_review(panel_with_step(), llm=CachedLLM(Down(), path=str(cache))).cases
    assert (c.route, c.decision.obj.reason_codes) == ("REVIEW", ["MODEL_CALL_FAILED"]) and not cache.exists()


def test_audit_log_records_final_route(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl")
    r = run_review(panel_with_step(), audit=log)
    rec = json.loads((tmp_path / "a.jsonl").read_text())
    assert rec["decision"]["routing"] == r.cases[0].route and rec["decision"]["policy_ref"] == r.policy.digest()


# --- command line ----------------------------------------------------------
def test_command_line_end_to_end(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("GCSI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    f, pol, out = tmp_path / "bill.csv", tmp_path / "policy.toml", tmp_path / "out"
    panel_with_step().to_csv(f, index=False)
    cli.main(["init-policy", "--out", str(pol)])
    cli.main(["review", "--input", str(f), "--policy", str(pol), "--out", str(out)])
    assert {p.name for p in out.iterdir()} == {"report.html", "decisions.csv", "approvals.csv", "audit.jsonl"}
    assert "1 case(s): 1 for a person" in capsys.readouterr().out
    cli.main(["review", "--input", str(f), "--reasoner", "model", "--dry-run", "--out", str(tmp_path / "x")])
    assert "at most 3" in capsys.readouterr().out and not (tmp_path / "x").exists()
    for bad in (["--input", str(tmp_path / "none.csv")], ["--input", str(f), "--policy", str(tmp_path / "none.toml")],
                ["--input", str(f), "--reasoner", "model"]):
        with pytest.raises(SystemExit) as e:
            cli.main(["review", *bad, "--out", str(out)])
        assert isinstance(e.value.code, str)


def test_focus_files_are_recognised(tmp_path):
    p = panel_with_step()
    pd.DataFrame({"ChargePeriodStart": p.date, "EffectiveCost": p.spend, "ProviderName": "AWS", "ServiceCategory": "Compute",
                  "ServiceName": "EC2", "ConsumedQuantity": 5, "ChargeCategory": "Usage", "BillingCurrency": "EUR"}).to_csv(tmp_path / "f.csv", index=False)
    panel, rep = load_input(tmp_path / "f.csv")
    r = run_review(panel, load_report=rep)
    assert len(r.cases) == 1 and " EUR" in render_html(r) and any("metered quantity" in w for w in r.warnings)


# --- web form --------------------------------------------------------------
def test_web_form_uses_the_same_policy_and_review(tmp_path):
    pytest.importorskip("gradio")
    from gcsi import ui

    fns = {f.fn.__name__: f.fn for f in ui.build_app().fns.values() if f.fn}
    form = [100, 0.9, ["send_alert"], False, 10, 4, 3, True]
    saved = fns["save_policy"](*form)
    assert list(fns["read_policy"](saved)) == form
    f = tmp_path / "bill.csv"
    panel_with_step().to_csv(f, index=False)
    frame, files = fns["review_file"](str(f), None, "", None, *form)
    assert 'sandbox=""' in frame and "set in the web form" in frame and len(files) == 3
    with pytest.raises(Exception, match="whole number"):
        fns["save_policy"](100, 0.9, [], True, 10, 4, 2.5, False)
