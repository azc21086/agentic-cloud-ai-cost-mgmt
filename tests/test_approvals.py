import numpy as np
import pandas as pd
import pytest

from gcsi import cli
from gcsi.approvals import MARKS, SheetError, latest, read_log, read_sheet, record, scorecard, write_sheet
from gcsi.review import decisions_table, render_html, run_review


def bill(names=("A|AWS|compute", "B|AWS|compute"), up=400.0, days=80):
    d = pd.date_range("2025-01-01", periods=days)
    return pd.concat([pd.DataFrame({"date": d, "entity": n, "product": n[0], "spend": np.where(np.arange(days) < 60, 100.0, up), "usage": 50.0})
                      for n in names], ignore_index=True)


def sheet(tmp_path, panel=None, fill=None, name="approvals.csv", **kw):
    p = write_sheet(decisions_table(run_review(bill() if panel is None else panel)), tmp_path / name)
    df = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    marks = {"reviewer": "Sam", "verdict": "approve", "real_problem": "yes", "actual_cause": "idle_resource", "note": "ok"} | (fill or {})
    for c, v in marks.items():
        df[c] = v
    df.to_csv(p, index=False, **kw)
    return p


def test_round_trip_and_no_double_counting(tmp_path):
    s, log = sheet(tmp_path), tmp_path / "log.csv"
    assert record(s, log)[0] == 2
    n, df = record(s, log)
    assert n == 0 and len(df) == 2 and set(df.verdict) == {"approve"}


def test_spreadsheet_habits_are_accepted(tmp_path):
    s = sheet(tmp_path, fill={"verdict": " Approved ", "actual_cause": "Idle Resource", "real_problem": "YES"}, sep=";")
    df = pd.read_csv(s, sep=";", dtype=str)
    df["started"] = pd.to_datetime(df.started).dt.strftime("%m/%d/%Y")  # a spreadsheet rewrote the dates
    df.to_csv(s, sep=";", index=False, encoding="utf-8-sig")
    r = read_sheet(s)
    assert set(r.verdict) == {"approve"} and set(r.actual_cause) == {"idle_resource"} and r.started[0].startswith("2025-")


@pytest.mark.parametrize("fill,msg", [
    ({"verdict": "maybe"}, "verdict must be"), ({"verdict": ""}, "verdict must be"), ({"reviewer": " "}, "needs a name"),
    ({"real_problem": "perhaps"}, "real_problem must be"), ({"actual_cause": "gremlins"}, "actual_cause must be"),
    ({"cost_line": "Other"}, "no longer match"), ({"off_forecast_per_week": "nan"}, "not a number"), ({"proposed_action": "x"}, "unknown proposed"),
])
def test_bad_marks_record_nothing_and_name_the_row(tmp_path, fill, msg):
    log = tmp_path / "log.csv"
    with pytest.raises(SheetError, match=msg) as e:
        record(sheet(tmp_path, fill=fill), log)
    assert "row 2" in str(e.value) and "row 3" in str(e.value) and not log.exists()


def test_empty_rows_are_skipped_and_an_empty_sheet_says_so(tmp_path):
    s = sheet(tmp_path)
    df = pd.read_csv(s, dtype=str)
    df.loc[1, MARKS] = ""
    df.to_csv(s, index=False)
    assert len(read_sheet(s)) == 1
    with pytest.raises(SheetError, match="no marks"):
        record(sheet(tmp_path, fill=dict.fromkeys(MARKS, ""), name="e.csv"), tmp_path / "none.csv")


def test_a_filled_sheet_is_never_overwritten(tmp_path):
    s = sheet(tmp_path)
    before = s.read_bytes()
    t = decisions_table(run_review(bill()))
    again = write_sheet(t, s)
    assert again.name == "approvals_2.csv" and s.read_bytes() == before
    assert write_sheet(t, s) == again  # the blank one may be replaced


def test_changed_mind_keeps_history(tmp_path):
    log = tmp_path / "log.csv"
    record(sheet(tmp_path), log)
    first = log.read_bytes()
    n, df = record(sheet(tmp_path, fill={"verdict": "reject"}, name="b.csv"), log)
    assert n == 2 and len(df) == 4 and set(latest(df).verdict) == {"reject"} and log.read_bytes().startswith(first)


def test_decided_cases_are_not_asked_again_unless_they_grow(tmp_path):
    _, log = record(sheet(tmp_path, fill={"note": "<b>known</b>"}), tmp_path / "log.csv")
    r = run_review(bill(days=85), log=log)
    page = render_html(r)
    assert not any(c.needs_person for c in r.cases) and "0 need a person, 2 already decided" in page
    assert "approved by Sam" in page and "&lt;b&gt;known" in page
    assert all(c.needs_person for c in run_review(bill(up=900.0), log=log).cases)
    assert all(c.needs_person for c in run_review(bill(names=("C|AWS|x",)), log=log).cases)


def test_formula_in_a_name_or_note_survives_safely(tmp_path):
    log = tmp_path / "log.csv"
    _, df = record(sheet(tmp_path, bill(names=("=1+1",)), fill={"note": "@SUM(A1)"}), log)
    assert df.cost_line[0] == "=1+1" and ",=1+1" not in log.read_text() and ",@SUM" not in log.read_text()


def test_scorecard_counts_and_caveats(tmp_path):
    _, df = record(sheet(tmp_path), tmp_path / "log.csv")
    df = pd.concat([df, df.assign(case_id=["x", "y"], decision="AUTO", proposed_action="recalculate_baseline", real_problem=["yes", "no"], verdict="reject")])
    s = scorecard(df)
    assert "4 case(s) decided by 1 reviewer" in s and "Proposals approved: 2 of 4" in s
    assert "Accepted automatically but a real problem: 1 of 2" in s and "Fewer than 30" in s and "never flagged" in s


def test_command_line_loop(tmp_path, capsys):
    b, out, log = tmp_path / "bill.csv", tmp_path / "o", tmp_path / "log.csv"
    bill().to_csv(b, index=False)
    cli.main(["review", "--input", str(b), "--out", str(out)])
    df = pd.read_csv(out / "approvals.csv", dtype=str)
    df["reviewer"], df["verdict"] = "Sam", "approve"
    df.to_csv(out / "approvals.csv", index=False)
    cli.main(["record", "--sheet", str(out / "approvals.csv"), "--log", str(log)])
    assert "2 decision(s) added" in capsys.readouterr().out
    cli.main(["review", "--input", str(b), "--log", str(log), "--out", str(out)])
    assert "2 of these already decided" in capsys.readouterr().out
    for args in (["record", "--sheet", str(tmp_path / "no.csv")], ["record", "--sheet", str(b)], ["review", "--input", str(b), "--log", str(b)]):
        with pytest.raises(SystemExit) as e:
            cli.main(args)
        assert isinstance(e.value.code, str)


def test_web_form_records_a_sheet(tmp_path):
    pytest.importorskip("gradio")
    from gcsi import ui

    fn = next(f.fn for f in ui.build_app().fns.values() if getattr(f.fn, "__name__", "") == "record_sheet")
    text, upd = fn(str(sheet(tmp_path)), None)
    assert "2 decision(s) added" in text and len(read_log(upd["value"])) == 2
    with pytest.raises(Exception, match="verdict must be"):
        fn(str(sheet(tmp_path, fill={"verdict": "?"}, name="c.csv")), None)
