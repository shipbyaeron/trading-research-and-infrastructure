"""Tests for the params loader and the real params file."""

import pytest

from btcmr.config import load_params


def test_real_params_file_loads():
    params = load_params()
    assert params["instrument"]["symbol"] == "BTCUSDT"
    assert params["risk"]["lots_full_size"] == 3


def test_non_mapping_file_is_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("- just\n- a list\n")
    with pytest.raises(ValueError):
        load_params(bad)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_params(tmp_path / "nope.yaml")
