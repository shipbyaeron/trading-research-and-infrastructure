"""Tests for the realized regime label (D11a)."""

import pandas as pd
import pytest

from btcmr.regime.labels import realized_regimes
from btcmr.testing.synthetic import synthetic_bars


def one_day(day: str, path: list[float]) -> pd.DataFrame:
    """1m bars following `path` (one price per minute, spread evenly over the session)."""
    n = 1440
    idx = [int(i * (len(path) - 1) / (n - 1)) for i in range(n)]
    px = pd.Series([path[i] for i in idx], dtype=float)
    return pd.DataFrame(
        {
            "ts": pd.date_range(day, periods=n, freq="1min").astype("datetime64[us]"),
            "open": px,
            "high": px + 0.5,
            "low": px - 0.5,
            "close": px,
            "volume": 1.0,
            "quote_volume": px,
            "price2_volume": px**2,
        }  # fmt: skip
    )


def test_trend_and_range_days():
    days = []
    for d in pd.date_range("2024-01-01", periods=21, freq="D"):
        days.append(one_day(d.strftime("%Y-%m-%d"), [100, 104, 100]))  # range 5 -> ADR 5
    days.append(one_day("2024-01-22", [100, 102, 100]))  # range 3: usage 0.6, comes back
    days.append(one_day("2024-01-23", [100, 101, 103, 106, 108]))  # one way up, close at high
    days.append(one_day("2024-01-24", [100, 108, 101]))  # big excursion that came back
    r = realized_regimes(pd.concat(days, ignore_index=True))
    assert r.loc["2024-01-23", "regime"] == "Volatile Trend"
    assert r.loc["2024-01-24", "regime"] == "Volatile Chop"
    assert r.loc["2024-01-22", "regime"] == "Quiet Range"


def test_quiet_trend():
    days = [one_day(d.strftime("%Y-%m-%d"), [100, 110, 100])
            for d in pd.date_range("2024-01-01", periods=22, freq="D")]  # fmt: skip
    days.append(one_day("2024-01-23", [100, 102, 104]))  # small, but one way
    r = realized_regimes(pd.concat(days, ignore_index=True))
    assert r.loc["2024-01-23", "regime"] == "Quiet Trend"


def test_no_label_without_adr_history():
    r = realized_regimes(synthetic_bars(days=5))
    assert r["regime"].isna().all()


def test_matches_in_sample_base_rates():
    """The decision in research_log.md 2026-10-08: 52.2 / 25.0 / 13.8 / 8.9 %."""
    from btcmr.bars.pipeline import load_bars

    try:
        bars = load_bars("2021-12-01", "2025-09-30")
    except FileNotFoundError:
        pytest.skip("bars not built")
    r = realized_regimes(bars)
    wk = r[(r.index >= "2022-01-01") & r["is_weekday"] & r["regime"].notna()]
    shares = wk["regime"].value_counts(normalize=True).mul(100).round(1)
    assert shares["Quiet Range"] == pytest.approx(52.2, abs=1.0)
    assert shares["Volatile Trend"] == pytest.approx(13.8, abs=1.0)
