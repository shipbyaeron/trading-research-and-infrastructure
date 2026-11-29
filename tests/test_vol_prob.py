"""Volatile-day probability: DVOL time labelling, model fit and session shares."""

import numpy as np
import pandas as pd
import pytest

from btcmr.live import dvol
from btcmr.regime import vol_prob


def test_dvol_value_is_known_only_after_its_candle_closes():
    # candle opening 03:00 (close known at 04:00) must not be visible at 03:30
    s = pd.Series({pd.Timestamp("2026-10-20 03:00"): 40.0, pd.Timestamp("2026-10-20 04:00"): 50.0})
    assert dvol.known_at(s, pd.Timestamp("2026-10-20 03:30")) == 40.0
    assert dvol.known_at(s, pd.Timestamp("2026-10-20 04:00")) == 50.0
    assert dvol.known_at(s, pd.Timestamp("2026-10-20 02:00")) != dvol.known_at(
        s, pd.Timestamp("2026-10-20 02:00")
    )


def test_logit_predict_matches_the_fit_form():
    model = {
        "cols": ["a"],
        "mean": {"a": 1.0},
        "sd": {"a": 2.0},
        "params": {"const": 0.0, "a": 2.0},
    }
    p = vol_prob._logit_predict(model, {"a": 3.0})[0]  # z = 2 * (3 - 1) / 2 = 2
    assert abs(p - 1 / (1 + pow(2.718281828, -2))) < 1e-6


def test_call_accuracy_reads_the_bin_and_the_call_side():
    q = vol_prob.call_accuracy(0.37, "morning")  # quiet call, bin 30-40%: 1 - 0.354
    assert (q["lo"], q["hi"], q["n"]) == (0.3, 0.4, 347) and abs(q["right"] - 0.646) < 1e-9
    v = vol_prob.call_accuracy(0.75, "h7")  # volatile call, bin 70-80%
    assert v["right"] == 0.859 and v["n"] == 64
    assert vol_prob.call_accuracy(0.0, "pre")["lo"] == 0
    assert vol_prob.call_accuracy(1.0, "pre")["hi"] == 1


def test_session_shares_point_in_time():
    """Session shares (owner 2026-11-16): mean session range / day range over complete
    weekdays before `before`; the day of `before` and later never count."""
    ts = pd.date_range("2026-09-01", "2026-10-20 23:59", freq="1min")
    hrs = ts.hour + ts.minute / 60
    lo = np.where(hrs < 7, 100.0, np.where(hrs < 13.5, 130.0, 150.0))
    hi = np.where(hrs < 7, 140.0, np.where(hrs < 13.5, 170.0, 200.0))
    bars = pd.DataFrame({"ts": ts, "high": hi, "low": lo})
    before = pd.Timestamp("2026-10-20")
    later = bars["ts"] >= before
    bars.loc[later, "high"] = 10_000.0  # must be ignored
    sh = vol_prob.session_shares(bars, before)
    assert sh == pytest.approx({"asia": 0.4, "eu": 0.4, "us": 0.5})
    assert vol_prob.session_shares(bars, pd.Timestamp("2026-09-10")) is None  # too few days
