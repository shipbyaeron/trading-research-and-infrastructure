"""Smoke test: every subpackage imports. Catches broken packaging early."""

import importlib

import pytest

SUBPACKAGES = ["data", "bars", "features", "regime", "events", "research", "live"]


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name):
    importlib.import_module(f"btcmr.{name}")
