"""The lookahead harness must catch the classic leaks and accept honest features."""

import pandas as pd
import pytest

from btcmr.testing.lookahead import LookaheadError, assert_no_lookahead
from btcmr.testing.synthetic import synthetic_bars


@pytest.fixture(scope="module")
def bars():
    return synthetic_bars(days=2)


def day(b):
    return b["ts"].dt.floor("D")


# ---- honest features: must pass
HONEST = {
    "trailing rolling mean": lambda b: b["close"].rolling(30, min_periods=1).mean(),
    "cumulative delta": lambda b: b["delta"].cumsum(),
    "session running high": lambda b: b.groupby(day(b))["high"].cummax(),
    "session VWAP": lambda b: (
        (b["close"] * b["volume"]).groupby(day(b)).cumsum() / b["volume"].groupby(day(b)).cumsum()
    ),
    "15m OI change": lambda b: b["oi"].pct_change(15, fill_method=None),
    "ewm": lambda b: b["close"].ewm(span=20).mean(),
    "forward fill": lambda b: b["close"].where(b.index % 7 == 0).ffill(),
    "two columns": lambda b: pd.DataFrame({"a": b["close"].diff(), "b": b["delta"].cumsum()}),
}

# ---- leaky features: must fail
LEAKY = {
    "next bar": lambda b: b["close"].shift(-1),
    "centered rolling": lambda b: b["close"].rolling(31, center=True, min_periods=1).mean(),
    "full-sample z-score": lambda b: (b["close"] - b["close"].mean()) / b["close"].std(),
    "back fill": lambda b: b["close"].where(b.index % 7 == 0).bfill(),
    "whole-session high": lambda b: b.groupby(day(b))["high"].transform("max"),
    "session VWAP using whole day volume": lambda b: (
        (b["close"] * b["volume"]).groupby(day(b)).cumsum()
        / b["volume"].groupby(day(b)).transform("sum")
    ),
}


@pytest.mark.parametrize("name", HONEST)
def test_honest_features_pass(bars, name):
    assert_no_lookahead(HONEST[name], bars)


@pytest.mark.parametrize("name", LEAKY)
def test_leaky_features_are_caught(bars, name):
    with pytest.raises(LookaheadError):
        assert_no_lookahead(LEAKY[name], bars)


def test_wrong_output_length_is_rejected(bars):
    with pytest.raises(ValueError):
        assert_no_lookahead(lambda b: b["close"].iloc[:-1], bars)
