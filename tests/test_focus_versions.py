"""Tests for the version-aware FOCUS loader (gcsi.focus). The v1 loader is covered in test_data_and_forecast.py."""
import gzip

import numpy as np
import pandas as pd
import pytest

from gcsi import focus, ingest


def _rows(provider_col="ProviderName", provider="AWS", extra=None, currency="USD", days=3):
    n = days * 2
    d = {
        "ChargePeriodStart": [f"2024-09-0{1 + i // 2}T00:00:00Z" for i in range(n)],
        "EffectiveCost": [10.0, 5.0] * days,
        "BilledCost": [9.0, 4.0] * days,
        provider_col: [provider] * n,
        "ServiceCategory": ["Compute"] * n,
        "ServiceName": ["EC2"] * n,
        "ChargeCategory": ["Usage"] * n,
        "ConsumedQuantity": [1.0, 2.0] * days,
        "BillingCurrency": [currency] * n,
    }
    d.update(extra or {})
    return pd.DataFrame(d)


def test_version_detection_is_a_lower_bound_from_marker_columns():
    assert focus.detect_focus_version(["ChargePeriodStart", "BilledCost"]) == "1.0-1.1"
    assert focus.detect_focus_version(["BillingAccountType"]) == "1.2"
    assert focus.detect_focus_version(["BillingAccountType", "AllocatedMethodId"]) == "1.3"
    assert focus.detect_focus_version(["AllocatedMethodId", "CommitmentProgramEligibilityDetails"]) == "1.4"
    assert focus.detect_focus_version(["PaymentCurrencyBilledCost"]) == "1.4"


def test_matches_v1_loader_on_a_v1_file(tmp_path):
    f = tmp_path / "f.csv"
    _rows().to_csv(f, index=False)
    old = ingest.load_focus(f)
    new, rep = focus.load_focus_files(f)
    pd.testing.assert_frame_equal(old.reset_index(drop=True), new.reset_index(drop=True))
    assert rep.versions == ["1.0-1.1"] and rep.rows_read == 6 and rep.rows_kept == 6


def test_reads_a_14_style_file_with_service_provider_name(tmp_path):
    f = tmp_path / "f14.csv"
    _rows(provider_col="ServiceProviderName", provider="Amazon Web Services",
          extra={"CommitmentProgramEligibilityDetails": ["{}"] * 6, "BillingAccountType": ["Billing"] * 6,
                 "AllocatedMethodId": [None] * 6}).to_csv(f, index=False)
    p, rep = focus.load_focus_files(f)
    assert rep.versions == ["1.4"] and rep.files[0].provider_column == "ServiceProviderName"
    assert p.provider.unique().tolist() == ["Amazon Web Services"]
    assert any("allocation" in n for n in rep.notes)


def test_mixed_versions_load_together_and_warn_about_provider_names(tmp_path):
    _rows().to_csv(tmp_path / "a.csv", index=False)
    b = _rows(provider_col="ServiceProviderName", provider="Amazon Web Services", extra={"BillingAccountType": ["x"] * 6})
    b["ChargePeriodStart"] = b["ChargePeriodStart"].str.replace("2024-09", "2024-10")
    b.to_csv(tmp_path / "b.csv", index=False)
    p, rep = focus.load_focus_files(tmp_path)
    assert rep.versions == ["1.0-1.1", "1.2"]
    assert any("provider names can differ" in n for n in rep.notes)
    p2, _ = focus.load_focus_files(tmp_path, provider_map={"Amazon Web Services": "AWS"})
    assert p2.provider.unique().tolist() == ["AWS"] and p2.entity.nunique() == 1


def test_gzip_and_directory_and_glob(tmp_path):
    f = tmp_path / "m.csv.gz"
    with gzip.open(f, "wt") as g:
        _rows().to_csv(g, index=False)
    assert focus.load_focus_files(f)[1].rows_read == 6
    assert focus.load_focus_files(tmp_path)[1].rows_read == 6
    assert focus.load_focus_files(str(tmp_path / "*.csv.gz"))[1].rows_read == 6


def test_parquet_when_available(tmp_path):
    pytest.importorskip("pyarrow")
    f = tmp_path / "p.parquet"
    _rows().to_parquet(f)
    assert focus.load_focus_files(f)[1].rows_read == 6


def test_column_names_match_without_regard_to_case_or_underscores(tmp_path):
    f = tmp_path / "f.csv"
    df = _rows().rename(columns={"ChargePeriodStart": "charge_period_start", "EffectiveCost": "effective_cost",
                                 "ServiceName": "service name"})
    df.to_csv(f, index=False)
    assert focus.load_focus_files(f)[0].spend.sum() == pytest.approx(45.0)


def test_cost_measure_choice_and_fallback(tmp_path):
    f = tmp_path / "f.csv"
    _rows().to_csv(f, index=False)
    assert focus.load_focus_files(f, cost="effective")[0].spend.sum() == pytest.approx(45.0)
    assert focus.load_focus_files(f, cost="billed")[0].spend.sum() == pytest.approx(39.0)
    g = tmp_path / "g.csv"
    _rows().drop(columns=["EffectiveCost"]).to_csv(g, index=False)
    p, rep = focus.load_focus_files(g)
    assert p.spend.sum() == pytest.approx(39.0) and any("used BilledCost" in n for n in rep.notes)
    with pytest.raises(ValueError):
        focus.load_focus_files(f, cost="list")


def test_mixed_currency_is_refused_unless_one_is_chosen(tmp_path):
    _rows(currency="USD").to_csv(tmp_path / "a.csv", index=False)
    b = _rows(currency="EUR", provider="Oracle")
    b.to_csv(tmp_path / "b.csv", index=False)
    with pytest.raises(ValueError, match="several billing currencies"):
        focus.load_focus_files(tmp_path)
    p, rep = focus.load_focus_files(tmp_path, currency="USD")
    assert set(p.provider) == {"AWS"} and rep.currencies == ["EUR", "USD"]


def test_non_usage_rows_are_dropped_by_default_and_kept_on_request(tmp_path):
    f = tmp_path / "f.csv"
    df = _rows()
    df.loc[0, "ChargeCategory"] = "Purchase"
    df.loc[1, "ChargeCategory"] = "Tax"
    df.to_csv(f, index=False)
    assert focus.load_focus_files(f)[1].rows_kept == 4
    assert focus.load_focus_files(f, include_charges=())[1].rows_kept == 6


def test_report_counts_corrections_and_negative_costs(tmp_path):
    f = tmp_path / "f.csv"
    df = _rows(extra={"ChargeClass": [None, "Correction"] + [None] * 4})
    df.loc[1, "EffectiveCost"] = -3.0
    df.to_csv(f, index=False)
    _, rep = focus.load_focus_files(f)
    assert rep.files[0].correction_rows == 1 and rep.files[0].negative_cost_rows == 1


def test_overlapping_files_are_flagged(tmp_path):
    _rows().to_csv(tmp_path / "a.csv", index=False)
    _rows().to_csv(tmp_path / "b.csv", index=False)
    assert any("overlap" in n for n in focus.load_focus_files(tmp_path)[1].notes)


def test_missing_required_columns_gives_a_clear_error(tmp_path):
    f = tmp_path / "f.csv"
    _rows().drop(columns=["ServiceName"]).to_csv(f, index=False)
    with pytest.raises(ValueError, match="no column for service"):
        focus.load_focus_files(f)


def test_load_any_focus_any_is_opt_in_and_auto_unchanged(tmp_path):
    f = tmp_path / "f.csv"
    _rows().to_csv(f, index=False)
    assert ingest.load_any(f, "focus_any").spend.sum() == pytest.approx(45.0)
    assert ingest.load_any(f).spend.sum() == pytest.approx(45.0)  # auto still uses the v1 loader
