"""Policy file: the limits a finance owner sets, kept in a small text file instead of in code (v2, opt-in).

The file is TOML (comments allowed) or JSON. It is read as data and never executed. Unknown names, wrong types and values
out of range stop the run with a message that names the setting, so a typing mistake cannot quietly loosen a limit.
Only `gcsi review` reads this file. The experiment and every stored result keep using the defaults in `config.py`.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import PolicyConfig, ResidualConfig, _digest
from .schema import ACTION_CATALOG

TEMPLATE = """\
# Spend review policy. Edit the values, save, then run:
#   gcsi review --input your_billing_export.csv --policy policy.toml
# Amounts are in the currency of the billing file. The values below are examples, not recommendations.

[limits]
# Anything larger than this per week always goes to a person.
max_weekly_impact = 5000

# Proposals with lower confidence than this go to a person (0 to 1).
min_confidence = 0.80

# The only actions that may be marked as automatic. Everything else goes to a person.
# Choices: no_action, send_alert, recalculate_baseline, stop_idle_resource, rightsize_instance, apply_budget_cap
# purchase_commitment can never be automatic, because it cannot be undone.
automatic_actions = ["no_action", "send_alert", "recalculate_baseline"]

# Hold a proposal to accept the new spend level when the cost line was close to zero before.
# On such a line a jump in usage can look like growth when it is a forgotten resource.
hold_new_cost_lines = true

[detection]
# Ignore rises smaller than this per day.
min_daily_excess = 25

# How far above the forecast counts as unusual. Higher means fewer flags.
sensitivity = 3.5

# Days in a row a rise must last before it is flagged.
days_to_confirm = 2

# Also flag spend that falls below its forecast (an outage, missing billing data, or a change in scope).
flag_drops = false
"""

_KNOWN = {
    "limits": ("max_weekly_impact", "min_confidence", "automatic_actions", "hold_new_cost_lines"),
    "detection": ("min_daily_excess", "sensitivity", "days_to_confirm", "flag_drops"),
}


class PolicyError(ValueError):
    """The policy file cannot be used as written."""


@dataclass(frozen=True)
class ReviewPolicy:
    limits: PolicyConfig = field(default_factory=PolicyConfig)
    detection: ResidualConfig = field(default_factory=ResidualConfig)
    hold_new_cost_lines: bool = True
    flag_drops: bool = False
    source: str = "built-in example values"

    def digest(self) -> str:
        """Identifies the settings in force. The file name is left out: same settings, same digest."""
        d = asdict(self)
        d.pop("source")
        d["limits"]["auto_actions"] = sorted(d["limits"]["auto_actions"])
        return _digest(d)


def _number(section: str, name: str, value, low: float, high: float = math.inf) -> float:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and low <= value <= high
    if not ok:
        bound = f"between {low:g} and {high:g}" if math.isfinite(high) else f"{low:g} or more"
        raise PolicyError(f"[{section}] {name} must be a number, {bound}; found {value!r}")
    return float(value)


def policy_from_dict(raw: dict, source: str = "") -> ReviewPolicy:
    unknown = [str(s) for s in raw if s not in _KNOWN]
    for s, names in _KNOWN.items():
        body = raw.get(s, {})
        if not isinstance(body, dict):
            raise PolicyError(f"[{s}] must be a section with settings under it")
        unknown += [f"[{s}] {k}" for k in body if k not in names]
    if unknown:
        raise PolicyError(f"unknown setting(s): {', '.join(unknown)}. Known settings: "
                          + "; ".join(f"[{s}] {', '.join(n)}" for s, n in _KNOWN.items()))
    lim, det, base, rbase = raw.get("limits", {}), raw.get("detection", {}), PolicyConfig(), ResidualConfig()

    actions = lim.get("automatic_actions", list(base.auto_actions))
    if not isinstance(actions, list) or not all(isinstance(a, str) for a in actions):
        raise PolicyError("[limits] automatic_actions must be a list of action names")
    for a in actions:
        if a not in ACTION_CATALOG:
            raise PolicyError(f"[limits] automatic_actions: '{a}' is not a known action. Choices: {', '.join(ACTION_CATALOG)}")
        if not ACTION_CATALOG[a]["reversible"]:
            raise PolicyError(f"[limits] automatic_actions: '{a}' cannot be undone, so it can never be automatic")
    hold = lim.get("hold_new_cost_lines", True)
    if not isinstance(hold, bool):
        raise PolicyError("[limits] hold_new_cost_lines must be true or false")
    drops = det.get("flag_drops", False)
    if not isinstance(drops, bool):
        raise PolicyError("[detection] flag_drops must be true or false")
    days = det.get("days_to_confirm", rbase.persistence)
    if not isinstance(days, int) or isinstance(days, bool) or not 1 <= days <= 30:
        raise PolicyError(f"[detection] days_to_confirm must be a whole number from 1 to 30; found {days!r}")
    return ReviewPolicy(
        limits=PolicyConfig(
            tau_impact_usd=_number("limits", "max_weekly_impact", lim.get("max_weekly_impact", base.tau_impact_usd), 0),
            tau_conf=_number("limits", "min_confidence", lim.get("min_confidence", base.tau_conf), 0, 1),
            auto_actions=tuple(dict.fromkeys(actions)),
        ),
        detection=ResidualConfig(
            min_abs_excess_usd=_number("detection", "min_daily_excess", det.get("min_daily_excess", rbase.min_abs_excess_usd), 0),
            z_thresh=_number("detection", "sensitivity", det.get("sensitivity", rbase.z_thresh), 0.5, 100),
            persistence=days,
        ),
        hold_new_cost_lines=hold,
        flag_drops=drops,
        source=source or "settings passed in code",
    )


def load_policy(path: str | Path | None) -> ReviewPolicy:
    """Read a policy file. None gives the built-in example values."""
    if path is None:
        return ReviewPolicy()
    p = Path(path)
    if not p.is_file():
        raise PolicyError(f"policy file not found: {p}")
    text = p.read_text(encoding="utf-8-sig")
    try:
        if p.suffix.lower() == ".json":
            raw = json.loads(text)
        else:
            try:
                import tomllib
            except ModuleNotFoundError:  # Python 3.10
                import tomli as tomllib
            raw = tomllib.loads(text)
    except ValueError as e:  # both parsers raise subclasses of ValueError
        raise PolicyError(f"{p.name} could not be read: {e}") from e
    if not isinstance(raw, dict):
        raise PolicyError(f"{p.name} must hold named settings")
    return policy_from_dict(raw, source=p.name)


def policy_text(pol: ReviewPolicy) -> str:
    """The policy as a commented file. Reading it back gives the same settings."""
    lim, det = pol.limits, pol.detection
    values = {
        "max_weekly_impact": f"{lim.tau_impact_usd:.15g}", "min_confidence": f"{lim.tau_conf:.15g}",
        "automatic_actions": json.dumps(list(lim.auto_actions)), "hold_new_cost_lines": str(pol.hold_new_cost_lines).lower(),
        "min_daily_excess": f"{det.min_abs_excess_usd:.15g}", "sensitivity": f"{det.z_thresh:.15g}", "days_to_confirm": str(det.persistence),
        "flag_drops": str(pol.flag_drops).lower(),
    }
    lines = []
    for line in TEMPLATE.splitlines():
        name = line.split(" = ")[0]
        lines.append(f"{name} = {values[name]}" if name in values else line)
    return "\n".join(lines) + "\n"


def write_template(path: str | Path) -> Path:
    p = Path(path)
    if p.exists():
        raise PolicyError(f"{p} already exists; it was not changed. Choose another name with --out")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(TEMPLATE, encoding="utf-8")
    return p
