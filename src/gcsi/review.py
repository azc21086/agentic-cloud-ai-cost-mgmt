"""One-command spend review: billing file in, one-page report out (v2, opt-in).

    load -> check the data -> detect -> propose -> apply the policy -> report.html, decisions.csv, audit.jsonl

The default reasoner is a small set of written rules. It needs no key, makes no network call and is not a language model.
A model can be used instead through any OpenAI-compatible endpoint. Nothing is executed either way: the report says what the
policy would allow. The detector, validator and router are the ones the paper uses, called without changes.
"""
from __future__ import annotations

import html
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import ingest
from .agent import Decision, assess, query_model
from .approvals import case_id, disarm, earlier_decision, write_sheet
from .anomaly import attach_evidence, build_incidents, residual_detector
from .config import LLMSettings
from .drivers import DriverTable, driver_detector, driver_incidents, forecast_error, match_drivers
from .governance import AuditLog, trail_entry
from .llm import make_client
from .llm.base import LLMResponse
from .llm.mock import _clean_record, _extract
from .policy import ReviewPolicy
from .schema import EXPLAINED_ACTIONS

NEW_LINE_RATIO = 0.10  # spend before the rise below this share of spend after it counts as a new cost line
MAX_CARDS = 50  # cases drawn in full in the HTML; decisions.csv always holds every case

ACTION_TEXT = {
    "no_action": "Take no action",
    "send_alert": "Alert the cost owner",
    "recalculate_baseline": "Accept the new level and reset the baseline",
    "stop_idle_resource": "Stop or schedule down the resource",
    "rightsize_instance": "Move to a smaller size",
    "apply_budget_cap": "Apply a spend cap",
    "purchase_commitment": "Buy a commitment",
}
ROUTE_TEXT = {"REVIEW": "A person decides", "REJECT": "Stopped, unusable output", "AUTO": "Allowed automatically"}
REASON_TEXT = {
    "ALL_AUTO_CONDITIONS_MET": "every limit in the policy is met",
    "ACTION_NOT_PRE_APPROVED": "the action is not on the automatic list",
    "IMPACT_ABOVE_MATERIALITY": "the weekly amount is above the limit",
    "CONFIDENCE_BELOW_THRESHOLD": "confidence is below the minimum",
    "INCONSISTENT_REPEATS": "repeated answers did not agree",
    "NEW_COST_LINE": "the line was close to zero before, so growth cannot be told apart from a forgotten resource",
    "VALIDATION_FAILED": "the model output failed validation",
    "MODEL_CALL_FAILED": "the model could not be reached",
}


class RulesReasoner:
    """Written rules in place of a model. Same rules as the clean mock, plus an honest answer when usage is missing."""

    name = "rules-only-v1"

    def complete(self, system, user, *, temperature=0.0, seed=None, repeat=0) -> LLMResponse:
        ev = _extract(user)
        rec = _clean_record(ev)
        fall, share, drv = ev.get("direction") == "fall", ev.get("usage_explained_share"), ev.get("drivers")
        if drv and share is not None:
            lead = max(drv, key=lambda k: drv[k]["weight"] * abs(drv[k]["change_pct"]))
            word = "fall" if fall else "rise"
            text = (f"{lead} moved and the {word} in spend followed it" if share >= 0.6 else
                    f"spend fell and the drivers explain {share:.0%} of it: check for an outage or missing data" if fall else
                    "the drivers fell and spend stayed up" if ev.get("driver_change_pct", 0) < -5 else
                    f"spend rose and the drivers explain {share:.0%} of it")
            rec["causal_factors"] = [{"factor": text, "evidence_ref": "usage_series", "share": 1.0}]
            rec["rationale"] = text
        if fall and (share is None or share < 0.6):
            rec["recommended_action"] = {"class": "send_alert", "params": {"entity": ev["entity"]}}
        if share is None:
            rec["causal_factors"] = [{"factor": f"spend {'below' if fall else 'above'} the forecast range; no usage or driver data to explain it",
                                      "evidence_ref": "forecast_interval", "share": 1.0}]
            rec["recommended_action"] = {"class": "send_alert", "params": {"entity": ev["entity"]}}
            rec["rationale"] = "Spend left the forecast range. This line has no usage or driver data, so the cause is unknown."
        return LLMResponse(text=json.dumps(rec), model=self.name, prompt_tokens=0, completion_tokens=0)


@dataclass
class Case:
    decision: Decision
    evidence: dict
    entity: str
    start: str
    end: str
    is_open: bool
    excess_to_date: float
    series: pd.DataFrame
    earlier: dict | None = None  # the reviewer mark already on this case, if any

    @property
    def route(self) -> str:
        return self.decision.obj.routing

    @property
    def case_id(self) -> str:
        return case_id(self.entity, self.start, "fall" if self.is_fall else "rise")

    @property
    def needs_person(self) -> bool:
        return self.route != "AUTO" and self.earlier is None

    @property
    def is_fall(self) -> bool:
        return self.evidence.get("direction") == "fall"

    @property
    def weekly(self) -> float:
        return float(self.evidence["impact_measured_usd_per_week"])


@dataclass
class ReviewResult:
    cases: list[Case]
    policy: ReviewPolicy
    facts: dict
    warnings: list[str] = field(default_factory=list)


def load_input(path: str | Path, fmt: str = "auto", currency: str | None = None):
    """Return (panel, load report or None). FOCUS input goes through the version-aware loader."""
    p = Path(path)
    if fmt == "auto":
        if p.is_dir():
            fmt = "sample" if all((p / f).exists() for f in ingest.SAMPLE_FILES.values()) else "focus_any"
        elif not p.exists():
            if not any(ch in str(path) for ch in "*?["):
                raise FileNotFoundError(f"input not found: {p}")
            fmt = "focus_any"
        elif p.suffix.lower() in (".parquet", ".gz"):
            fmt = "focus_any"
        else:
            cols = {c.strip().lower() for c in pd.read_csv(p, nrows=0).columns}
            fmt = "panel" if {"date", "entity", "spend"} <= cols else "focus_any"
    if fmt in ("focus", "focus_any"):
        from .focus import load_focus_files

        return load_focus_files(str(path), currency=currency)
    return ingest.load_any(p, fmt), None


def _facts(panel: pd.DataFrame, daily: pd.DataFrame, load_report, pol: ReviewPolicy,
           table: DriverTable | None = None) -> tuple[dict, list[str]]:
    days = int((panel["date"].max() - panel["date"].min()).days) + 1
    lines = int(panel["entity"].nunique())
    scored = daily[daily["expected"].notna()]
    usable = panel.groupby("entity")["usage"].agg(lambda s: bool(s.notna().any() and s.fillna(0).ne(0).any()))
    if table:
        usable = table.values.groupby("entity")[table.names].agg(lambda s: bool(s.notna().any())).any(axis=1)
    need = pol.detection.min_train_days
    cur = load_report.currencies if load_report else []
    facts = {
        "first_day": panel["date"].min().strftime("%Y-%m-%d"),
        "last_day": panel["date"].max().strftime("%Y-%m-%d"),
        "days": days, "cost_lines": lines, "records": int(len(panel)), "total_spend": float(panel["spend"].sum()),
        "days_scored": int(scored["date"].nunique()), "lines_scored": int(scored["entity"].nunique()),
        "lines_with_usage": int(usable.sum()), "drivers": table.names if table else [], "currency": cur[0] if len(cur) == 1 else "",
    }
    warn = []
    if days <= need:
        warn.append(f"Not enough history. The file covers {days} days and the forecast needs {need} before it can score "
                    "anything. No finding here means nothing was tested. Use 90 days or more.")
    elif days < 3 * need:
        warn.append(f"Short history. The first {need} days only train the forecast, so {facts['days_scored']} of {days} "
                    "days were checked. 90 days or more gives a steadier baseline.")
    peak = float(panel.groupby("entity")["spend"].max().max())
    if peak < pol.detection.min_abs_excess_usd:
        warn.append(f"Limits do not fit this file. The largest daily spend on any line is {peak:,.2f}, below the smallest rise "
                    f"the policy flags ({pol.detection.min_abs_excess_usd:g} a day), so nothing can be flagged. Lower min_daily_excess.")
    if facts["lines_with_usage"] < lines:
        warn.append(f"{lines - facts['lines_with_usage']} of {lines} cost lines have no usage or driver data. On those lines a change can be "
                    "found but not explained.")
    if table:
        warn += table.notes
        # judged on days that were not flagged, so a caught incident does not count as a forecast miss
        calm = ~(daily["flag"] | daily["flag_low"])
        facts["error_with"] = forecast_error(daily, calm)
        facts["error_without"] = forecast_error(driver_detector(panel, None, pol.detection), calm)
        if facts["error_with"] >= facts["error_without"]:
            warn.append(f"The drivers do not improve the forecast on this file (typical miss {facts['error_with']:.1%} with them, "
                        f"{facts['error_without']:.1%} without). Treat their explanations with care.")
    if load_report and not table:
        warn.append("Usage here is the provider's own metered quantity, so it moves with the bill. It can show that more was "
                    "consumed, not that the business needed it.")
    if load_report:
        warn += load_report.notes
    return facts, warn


def _apply_policy_holds(d: Decision, ev: dict, pol: ReviewPolicy, call_error: str | None) -> None:
    """Holds on top of the router. They only move a case towards a person, never away from one."""
    obj = d.obj
    if call_error:
        obj.reason_codes = ["MODEL_CALL_FAILED"]
        obj.routing = "REVIEW"
        obj.decision_trail.append(trail_entry("system", "ROUTED_REVIEW", "MODEL_CALL_FAILED"))
        return
    base, obs = ev.get("baseline_daily_spend_usd"), float(ev["observed_daily_spend_usd"])
    is_new = base is None or base < NEW_LINE_RATIO * obs
    if pol.hold_new_cost_lines and is_new and obj.routing == "AUTO" and obj.action_class in EXPLAINED_ACTIONS:
        obj.routing, obj.reason_codes = "REVIEW", ["NEW_COST_LINE"]
        obj.decision_trail.append(trail_entry("policy", "ROUTED_REVIEW", "NEW_COST_LINE"))


def find_incidents(panel: pd.DataFrame, pol: ReviewPolicy, table: DriverTable | None = None):
    """The v1 detector, or the multi-driver one when drivers are given or falls are wanted."""
    if table or pol.flag_drops:
        daily = driver_detector(panel, table, pol.detection)
        return daily, driver_incidents(daily, table.names if table else [], pol.limits, pol.flag_drops)
    daily = residual_detector(panel, pol.detection)
    return daily, attach_evidence(build_incidents(daily, "residual"), daily, pol.limits)


def driver_table(panel: pd.DataFrame, drivers, pol: ReviewPolicy, load_report=None, use=None) -> DriverTable | None:
    if drivers:
        return match_drivers(panel, drivers, include_usage=load_report is None, only=use)
    if pol.flag_drops and panel["usage"].notna().any():
        return match_drivers(panel, [])
    return None


def run_review(panel: pd.DataFrame, pol: ReviewPolicy | None = None, settings: LLMSettings | None = None,
               api_key: str | None = None, audit: AuditLog | None = None, load_report=None, llm=None,
               drivers=(), use=None, log: pd.DataFrame | None = None) -> ReviewResult:
    """Pure analysis. With `settings` None the written rules are used and nothing leaves the machine.

    `drivers` is a list of CSV files with business drivers (usage, customers, revenue). With a FOCUS export the provider's own
    metered quantity is then left out, because it restates the bill.
    """
    pol = pol or ReviewPolicy()
    if llm is None:
        llm = RulesReasoner() if settings is None else make_client(settings, api_key)
    settings = settings or LLMSettings()
    panel = ingest.validate_panel(panel)
    table = driver_table(panel, drivers, pol, load_report, use)
    daily, incidents = find_incidents(panel, pol, table)
    facts, warn = _facts(panel, daily, load_report, pol, table)
    facts["reasoner"] = llm.name
    last, groups, cases = daily["date"].max(), dict(tuple(daily.groupby("entity", sort=False))), []
    for inc in incidents:
        responses = query_model(inc, llm, settings)
        err = next((r.error for r in responses if r.error), None)
        d = assess(inc, responses, pol.limits)
        _apply_policy_holds(d, inc.evidence, pol, err)
        d.obj.policy_ref = pol.digest()
        g = groups[inc.entity]
        seg = g[(g["date"] >= inc.start) & (g["date"] <= inc.end)]
        c = Case(d, inc.evidence, inc.entity, inc.start, inc.end, pd.Timestamp(inc.end) == last,
                 float((-seg["excess"] if inc.detector == "driver_low" else seg["excess"]).clip(lower=0).sum()), g[["date", "spend", "expected"]].reset_index(drop=True))
        old = earlier_decision(log, c.entity, "fall" if c.is_fall else "rise", c.start, c.end, c.weekly)
        c.earlier = None if old is None else old.to_dict()
        cases.append(c)
        if audit:
            audit.write("review_decision", {"incident_id": inc.incident_id, "evidence": inc.evidence, "decision": d.obj.to_dict()})
    order = {"REVIEW": 0, "REJECT": 1, "AUTO": 2}
    cases.sort(key=lambda c: (order[c.route], c.earlier is not None, -c.weekly))
    return ReviewResult(cases, pol, facts, warn)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def reasons_text(codes: list) -> str:
    known = [REASON_TEXT[c] for c in codes if c in REASON_TEXT]
    detail = [c for c in codes if c not in REASON_TEXT]
    return "; ".join(known) + (f" ({', '.join(detail)})" if detail else "")


def _pct(x) -> str:
    return "n/a" if x is None else f"{x:+,.0f}%"


def _earlier(c: Case) -> str:
    if not c.earlier:
        return ""
    e = {k: html.escape(str(v)) for k, v in c.earlier.items()}
    word = "approved" if e["verdict"] == "approve" else "rejected"
    return f"<p><b>Already decided:</b> {word} by {e['reviewer']} on {e['recorded_at'][:10]}{'. ' + e['note'] if e['note'] else ''}</p>"


def _moves(ev: dict) -> str:
    if "drivers" not in ev:
        return f"usage {_pct(ev['usage_change_pct'])}"
    return ", ".join(f"{k} {_pct(v['change_pct'])}" for k, v in ev["drivers"].items()) or "no driver data"


def cause_text(c: Case) -> str:
    f = c.decision.obj.causal_factors
    return max(f, key=lambda i: i["share"])["factor"] if f else "none given"


def decisions_table(res: ReviewResult) -> pd.DataFrame:
    rows = [{
        "case": i, "case_id": c.case_id, "cost_line": c.entity, "direction": "fall" if c.is_fall else "rise", "started": c.start, "last_flagged_day": c.end, "still_open": c.is_open,
        "daily_before": c.evidence["baseline_daily_spend_usd"], "daily_during": c.evidence["observed_daily_spend_usd"],
        "spend_change_pct": c.evidence["spend_change_pct"], "usage_change_pct": c.evidence["usage_change_pct"],
        "driver_changes": "; ".join(f"{k} {v['change_pct']:+.1f}%" for k, v in c.evidence.get("drivers", {}).items()),
        "off_forecast_per_week": c.weekly, "off_forecast_to_date": round(c.excess_to_date, 2),
        "likely_cause": cause_text(c), "proposed_action": c.decision.obj.action_class if c.decision.valid else "",
        "confidence": c.decision.obj.confidence, "decision": c.route, "why": reasons_text(c.decision.obj.reason_codes),
        "reason_codes": ";".join(c.decision.obj.reason_codes), "reasoner": c.decision.obj.model,
        "earlier_decision": f"{c.earlier['verdict']} by {c.earlier['reviewer']}" if c.earlier else "",
        "policy_ref": c.decision.obj.policy_ref,
    } for i, c in enumerate(res.cases, 1)]
    return pd.DataFrame(rows, columns=None if rows else ["case", "cost_line", "decision", "why"]).map(disarm)


def _chart(c: Case, w: int = 300, h: int = 84, days: int = 60) -> str:
    end = pd.Timestamp(c.end) + pd.Timedelta(days=7)
    s = c.series[c.series["date"] <= end].tail(days).reset_index(drop=True)
    y, e = s["spend"].to_numpy(float), s["expected"].to_numpy(float)
    top = max(float(np.nanmax(np.concatenate([y, e]))), 1e-9) * 1.08
    xs = [4 + i * (w - 8) / max(len(s) - 1, 1) for i in range(len(s))]
    pts = lambda v: " ".join(f"{x:.1f},{h - 4 - (h - 8) * max(k, 0) / top:.1f}" for x, k in zip(xs, v) if np.isfinite(k))
    hit = np.flatnonzero((s["date"] >= c.start) & (s["date"] <= c.end))
    band = ""
    if len(hit):
        x0, x1 = xs[hit[0]] - 2, xs[hit[-1]] + 2
        band = f'<rect x="{x0:.1f}" y="0" width="{x1 - x0:.1f}" height="{h}" class="band"/>'
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Daily spend against forecast">{band}'
            f'<polyline points="{pts(e)}" class="fc"/><polyline points="{pts(y)}" class="sp"/></svg>')


_CSS = """
:root{color-scheme:light;--ink:#27272a;--mute:#52525b;--line:#e4e4e7;--bg:#fff;--card:#fff;--hot:#c2410c;--accent:#ea580c;--fc:#71717a;--hotbg:#fff7ed}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 "Source Sans Pro","Source Sans 3",system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:960px;margin:0 auto;padding:32px 20px 64px}h1{font-size:28px;line-height:1.25;margin:0 0 6px}h2{font-size:20px;margin:36px 0 12px}
h3{font-size:17px;margin:0;overflow-wrap:anywhere}p{margin:0 0 8px}.mute{color:var(--mute)}.small{font-size:14px}
.warn{background:var(--hotbg);border-radius:8px;padding:14px 18px;margin:20px 0}.warn ul{margin:6px 0 0;padding-left:20px}
.tot{display:flex;flex-wrap:wrap;gap:12px 40px;margin:20px 0}.tot b{display:block;font-size:26px;font-variant-numeric:tabular-nums}
.case{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:18px 20px;margin:0 0 14px;display:grid;grid-template-columns:1fr 300px;gap:8px 24px;break-inside:avoid}
.case svg{width:100%;height:auto}.sp{fill:none;stroke:var(--accent);stroke-width:1.8}.fc{fill:none;stroke:var(--fc);stroke-width:1.4;stroke-dasharray:4 3}.band{fill:var(--accent);opacity:.14}
.dec{font-weight:600}.REVIEW,.REJECT{color:var(--hot)}.AUTO{color:var(--ink)}
table{border-collapse:collapse;width:100%}td{border-bottom:1px solid var(--line);padding:7px 8px 7px 0;vertical-align:top}td+td{font-weight:600}
@media(max-width:700px){.case{grid-template-columns:1fr}}
"""


def render_html(res: ReviewResult, title: str = "Cloud spend review") -> str:
    """A single file with no scripts and no outside requests. All text from the input is escaped."""
    esc, f, lim, det = html.escape, res.facts, res.policy.limits, res.policy.detection
    cur = f" {esc(f['currency'])}" if f["currency"] else ""
    money = lambda v: f"{v:,.0f}{cur}"
    n = {r: sum(c.route == r for c in res.cases) for r in ROUTE_TEXT}
    rules = f["reasoner"] == RulesReasoner.name
    if not f["days_scored"]:
        head = "Nothing could be checked: the file is too short"
    elif not res.cases:
        head = f"No unusual {'change' if res.policy.flag_drops else 'rise'} found in the days checked"
    else:
        k = sum(c.needs_person for c in res.cases)
        head = f"{len(res.cases)} unusual {'change' if res.policy.flag_drops else 'rise'}{'s' * (len(res.cases) != 1)} found, {k} need{'s' * (k == 1)} a person"
        done = sum(c.earlier is not None for c in res.cases)
        head += f", {done} already decided" if done else ""
    out = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
           f"<title>{esc(title)}</title><style>{_CSS}</style></head><body><main>",
           f"<p class='mute'>{esc(title)} · {f['first_day']} to {f['last_day']}</p><h1>{head}</h1>",
           "<p class='mute'>Nothing was changed in any cloud account. This report shows what the policy would allow.</p>"]
    if res.warnings:
        out.append("<div class='warn'><b>Read this first</b><ul>" + "".join(f"<li>{esc(w)}</li>" for w in res.warnings) + "</ul></div>")
    rises = [c for c in res.cases if not c.is_fall]
    open_week = sum(c.weekly for c in rises if c.is_open)
    tot = [(money(f["total_spend"]), "total spend in the file"), (f"{f['cost_lines']:,}", "cost lines"),
           (f"{f['days_scored']} of {f['days']}", "days checked")]
    if res.cases:
        tot += [(money(sum(c.excess_to_date for c in rises)), "above forecast in flagged periods"),
                (money(open_week), "a week in cases still open")]
    out.append("<div class='tot'>" + "".join(f"<div><b>{a}</b><span class='mute small'>{b}</span></div>" for a, b in tot) + "</div>")
    if f["drivers"]:
        out.append(f"<p>Forecast built from: {esc(', '.join(f['drivers']))}. Typical daily miss {f['error_with']:.1%} with these drivers, "
                   f"{f['error_without']:.1%} without them.</p>")
    shown, last = res.cases[:MAX_CARDS], None
    if shown:
        out.append("<p class='small mute'>In each chart the solid line is spend, the dashed line is the forecast and the shaded part is the flagged period.</p>")
    for i, c in enumerate(shown, 1):
        if c.route != last:
            last = c.route
            out.append(f"<h2>{ROUTE_TEXT[last]} ({n[last]})</h2>")
        ev, o = c.evidence, c.decision.obj
        before = "no earlier spend" if ev["baseline_daily_spend_usd"] is None else money(ev["baseline_daily_spend_usd"])
        prop = ACTION_TEXT[o.action_class] if c.decision.valid else "No usable proposal"
        out.append(
            f"<div class='case'><div><h3>{i}. {esc(c.entity.replace('|', ' · '))}</h3>"
            f"<p class='small mute'>{c.start} to {c.end}{', still open on the last day' if c.is_open else ''}</p>"
            f"<p>Daily spend went from {before} to {money(ev['observed_daily_spend_usd'])}. Spend {_pct(ev['spend_change_pct'])}, {esc(_moves(ev))}.</p>"
            f"<p><b>{money(c.weekly)} a week</b> {'below' if c.is_fall else 'above'} forecast. {money(c.excess_to_date)} {'so far' if c.is_open else 'over the flagged days'}.</p>"
            f"<p>Likely cause: {esc(cause_text(c))}.</p><p>Proposal: {esc(prop)}. Confidence {o.confidence:.2f}.</p>"
            f"<p><span class='dec {c.route}'>{ROUTE_TEXT[c.route]}</span>: {esc(reasons_text(o.reason_codes))}.</p>{_earlier(c)}</div><div>{_chart(c)}</div></div>")
    if len(res.cases) > MAX_CARDS:
        out.append(f"<p>{len(res.cases) - MAX_CARDS} more cases are in decisions.csv.</p>")
    rows = [("Largest weekly amount allowed without a person", money(lim.tau_impact_usd)), ("Lowest confidence allowed without a person", f"{lim.tau_conf:.2f}"),
            ("Actions allowed without a person", "; ".join(ACTION_TEXT[a] for a in lim.auto_actions) or "none"),
            ("Hold new cost lines for a person", "yes" if res.policy.hold_new_cost_lines else "no"),
            ("Smallest daily rise flagged", money(det.min_abs_excess_usd)), ("Sensitivity", f"{det.z_thresh:g}"), ("Days to confirm", str(det.persistence)),
            ("Flag falls in spend", "yes" if res.policy.flag_drops else "no")]
    out.append("<h2>Policy in force</h2><table>" + "".join(f"<tr><td>{a}</td><td>{esc(b)}</td></tr>" for a, b in rows) + "</table>"
               f"<p class='small mute' style='margin-top:8px'>Source: {esc(res.policy.source)}. Reference {res.policy.digest()}.</p>")
    who = ("Proposals come from a short set of written rules. No language model was used and no data left this machine."
           if rules else f"Proposals were written by the model {esc(f['reasoner'])}. Cost line names and spend figures for flagged cases were sent to its endpoint.")
    out.append(f"<h2>How to read this</h2><p>{who}</p><p>A flag means spend left its forecast range. It does not prove waste, and a clean report does not prove there is none. "
               f"{'' if res.policy.flag_drops else 'Only rises are flagged. '}A driver that explains a change moved with it in the past, which is not proof of cause. This is a research prototype, so confirm each case before acting.</p></main></body></html>")
    return "".join(out)


def write_review(res: ReviewResult, out: str | Path) -> dict[str, Path]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"report": out / "report.html", "decisions": out / "decisions.csv"}
    paths["report"].write_text(render_html(res), encoding="utf-8")
    t = decisions_table(res)
    t.to_csv(paths["decisions"], index=False)
    if len(t):  # automatic cases are listed too, so that a few can be spot checked
        paths["approvals"] = write_sheet(t[t["earlier_decision"] == ""], out / "approvals.csv")
    return paths
