"""Tests for the params loader and the real params file."""

import pytest

from btcmr.config import load_params


def test_real_params_file_loads():
    params = load_params()
    assert params["instrument"]["symbol"] == "BTCUSDT"
    assert params["research"]["holdout_start"] == "2025-10-01"


def test_non_mapping_file_is_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("- just\n- a list\n")
    with pytest.raises(ValueError):
        load_params(bad)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_params(tmp_path / "nope.yaml")


def test_params_override_is_temporary_and_deep():
    from btcmr.config import params_override

    before = load_params()
    with params_override({"adr": {"lookback_sessions": 20}}):
        inside = load_params()
        assert inside["adr"]["lookback_sessions"] == 20
        assert inside["adr"]["weekdays_only"] == before["adr"]["weekdays_only"]  # untouched
    assert load_params()["adr"]["lookback_sessions"] == before["adr"]["lookback_sessions"]
