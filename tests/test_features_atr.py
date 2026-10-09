"""Tests for the 30m ATR."""

import numpy as np
import pandas as pd
import pytest

from btcmr.features.atr import atr_30m
from btcmr.testing.lookahead import assert_no_lookahead
from btcmr.testing.synthetic import synthetic_bars


def test_constant_range_gives_that_range():
    n = 30 * 12
    ts = pd.date_range("2024-01-01", periods=n, freq="1min").astype("datetime64[us]")
    bars = pd.DataFrame({"ts": ts, "high": 101.0, "low": 99.0, "close": 100.0})
    atr = atr_30m(bars, length=3)
    assert np.isnan(atr.iloc[30 * 2])  # 2 periods known at 01:00: not enough yet
    assert atr.iloc[30 * 3 - 1] == pytest.approx(2.0)  # known at 01:29, the 3rd close
    assert atr.iloc[-1] == pytest.approx(2.0)


def test_value_changes_only_at_period_closes():
    bars = synthetic_bars(days=5)
    atr = atr_30m(bars, length=10).dropna()
    changes = bars.loc[atr.index[atr.diff().fillna(0) != 0], "ts"]
    assert (changes.dt.minute % 30 == 29).all()


@pytest.mark.lookahead
def test_no_lookahead():
    bars = synthetic_bars(days=6)
    assert_no_lookahead(lambda b: atr_30m(b, length=20), bars, n_cuts=6, min_history=1440,
                        cuts_at=["2024-01-04 10:47", "2024-01-05 03:12"])  # fmt: skip
