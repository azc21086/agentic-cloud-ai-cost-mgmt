"""What the review promises: no network, no key on disk, no code from input files, a local web interface."""
import ast
import re
import socket
from pathlib import Path

import pandas as pd
import pytest

from gcsi import cli
from gcsi.policy import PolicyError, load_policy
from gcsi.review import decisions_table, render_html, run_review

SRC = Path(__file__).resolve().parents[1] / "src" / "gcsi"
EVIL = '=HYPERLINK("http://x")<img src=x onerror=alert(1)>'


def bill(name="Svc|AWS|compute", days=80):
    d = pd.date_range("2025-01-01", periods=days)
    return pd.DataFrame({"date": d, "entity": name, "product": "P1", "spend": [100.0] * 60 + [400.0] * (days - 60), "usage": 50.0})


def files(tmp_path, driver="customers"):
    b, d = tmp_path / "bill.csv", tmp_path / "drivers.csv"
    bill().to_csv(b, index=False)
    pd.DataFrame({"date": pd.date_range("2025-01-01", periods=80), driver: [100 + i % 5 for i in range(80)]}).to_csv(d, index=False)
    return b, d


def test_rules_review_opens_no_connection(tmp_path, monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("network used")

    for n in ("connect", "connect_ex", "sendto"):
        monkeypatch.setattr(socket.socket, n, refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    b, d = files(tmp_path)
    cli.main(["review", "--input", str(b), "--drivers", str(d), "--out", str(tmp_path / "o")])
    assert (tmp_path / "o" / "report.html").exists()


def test_key_in_the_environment_is_never_written(tmp_path, monkeypatch, capsys):
    key = "sk-test-DO-NOT-LEAK-123456"
    monkeypatch.setenv("GCSI_API_KEY", key)
    b, _ = files(tmp_path)
    cli.main(["review", "--input", str(b), "--out", str(tmp_path / "o")])
    assert all(key not in p.read_text() for p in (tmp_path / "o").iterdir()) and key not in capsys.readouterr().out


def test_report_has_no_script_and_loads_nothing(tmp_path):
    html = render_html(run_review(bill(EVIL), drivers=[files(tmp_path, "<svg onload=alert(1)>")[1]]))
    assert not re.search(r"<(script|img|link|iframe|object|embed|form)\b|<svg onload|url\(|@import|\ssrc=(?!x onerror)", html, re.I)
    assert "&lt;img src=x" in html and "&lt;svg onload" in html


def test_spreadsheet_formulas_in_names_are_disarmed(tmp_path):
    t = decisions_table(run_review(bill(EVIL), drivers=[files(tmp_path, "=1+1")[1]]))
    text = t.select_dtypes(exclude="number").map(str)
    assert len(t) and not text.map(lambda v: v[:1] in "=+-@" and v != "").any(axis=None)


@pytest.mark.parametrize("name,text", [
    ("p.toml", "[limits]\nmax_weekly_impact = __import__('os').system('x')"),
    ("p.json", '{"limits": {"__class__": 1}}'),
    ("p.json", "[1, 2]"),
    ("p.toml", "\x00\x01"),
    ("p.json", '{"limits": {"max_weekly_impact": NaN}}'),
])
def test_hostile_policy_files_are_refused(tmp_path, name, text):
    f = tmp_path / name
    f.write_text(text)
    with pytest.raises(PolicyError):
        load_policy(f)


def test_package_has_no_dynamic_execution_or_unsafe_loading():
    bad = []
    for p in SRC.rglob("*.py"):
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("eval", "exec", "compile"):
                bad.append((p.name, n.func.id))
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""]
                bad += [(p.name, m) for m in mods if m.split(".")[0] in ("pickle", "marshal", "shelve", "subprocess", "requests", "urllib", "yaml")]
    assert not bad


def test_web_interface_stays_local_and_sends_no_analytics(monkeypatch):
    pytest.importorskip("gradio")
    from gcsi import ui

    assert ui.build_app().analytics_enabled is False
    got = {}
    monkeypatch.setattr(ui, "launch", lambda **k: got.update(k))
    cli.main(["ui"])
    assert got["server_name"] == "127.0.0.1" and not got.get("share")
