"""D14b OI build and the venue aggregate."""

import numpy as np
import pandas as pd
import pytest

import btcmr.live.oi_venues as ov
from btcmr.regime.fuel import _max_build, oi_build


def test_max_build_finds_the_rise_from_the_trough():
    idx = pd.date_range("2026-10-14", periods=6, freq="5min")
    oi = pd.Series([100, 95, 90, 93, 99, 97.0], index=idx)
    pct, t0, t1 = _max_build(oi)
    assert t0 == idx[2] and t1 == idx[4] and pct == pytest.approx(0.10)


def _bars(prices, start):
    ts = pd.date_range(start, periods=len(prices), freq="1min")
    p = np.asarray(prices, float)
    return pd.DataFrame({"ts": ts, "close": p, "quote_volume": p, "volume": np.ones(len(p))})


def test_oi_build_long_trapped_when_oi_builds_into_a_fall():
    at = pd.Timestamp("2026-10-15")
    idx = pd.date_range(at - pd.Timedelta(days=62), at - pd.Timedelta(minutes=5), freq="5min")
    oi = pd.Series(100.0, index=idx)
    oi += np.sin(np.arange(len(idx)) / 50)  # ordinary daily wiggles for the reference
    last = idx >= at - pd.Timedelta(hours=8)
    oi[last] = np.linspace(99, 106, last.sum())  # a 7% build in the last 8 hours
    minutes = int((at - (at - pd.Timedelta(days=2))) / pd.Timedelta(minutes=1))
    prices = np.r_[np.full(minutes - 480, 83000.0), np.linspace(83000, 81500, 480)]
    b = oi_build(oi, _bars(prices, at - pd.Timedelta(days=2)), at, adr14=2500)
    assert b["strong"] and b["side"] == "long" and b["rank"] >= 0.8
    assert b["vwap"] > b["now"]


def test_core_oi_needs_every_core_venue():
    idx = pd.date_range("2026-10-15", periods=6, freq="5min")
    oi = pd.DataFrame({"binance": [1, 1, 1, 1, 1, 1.0],
                       "bybit": [2, np.nan, 2, np.nan, np.nan, np.nan]}, index=idx)  # fmt: skip
    s = ov.core_oi(oi)
    assert list(s) == [3, 3, 3, 3, 3, 3]  # gaps up to 15 minutes are carried
    oi["bybit"] = [2, np.nan, np.nan, np.nan, np.nan, 2.0]
    assert len(ov.core_oi(oi)) == 5  # a 20-minute gap: that row is dropped


def test_known_at_respects_the_publish_lag():
    idx = pd.date_range("2026-10-15 00:00", periods=3, freq="5min")
    s = pd.Series([1, 2, 3.0], index=idx)
    assert list(ov.known_at(s, pd.Timestamp("2026-10-15 00:08"))) == [1, 2]  # 00:05 + 3 min


def test_oi_build_long_freed_when_price_is_back_above_the_build():
    at = pd.Timestamp("2026-10-15")
    idx = pd.date_range(at - pd.Timedelta(days=62), at - pd.Timedelta(minutes=5), freq="5min")
    oi = pd.Series(100.0, index=idx) + np.sin(np.arange(len(idx)) / 50)
    build = (idx >= at - pd.Timedelta(hours=8)) & (idx < at - pd.Timedelta(hours=2))
    oi[build] = np.linspace(99, 106, build.sum())
    oi[idx >= at - pd.Timedelta(hours=2)] = 106
    minutes = 2 * 1440
    fall = np.linspace(83000, 81500, 360)  # 6h fall during the build
    prices = np.r_[np.full(minutes - 480, 83000.0), fall, np.linspace(81500, 83500, 120)]
    b = oi_build(oi, _bars(prices, at - pd.Timedelta(days=2)), at, adr14=2500)
    assert b["strong"] and b["side"] == "long_freed" and b["now"] > b["vwap"]
