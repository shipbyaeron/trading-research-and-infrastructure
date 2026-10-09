"""Acceptance tests for Exercise 1: session and weekly VWAP with sigma bands (D3).

Written by Claude as the spec. The owner implements src/btcmr/features/vwap.py until all
of these pass, then adds one test of their own at the bottom of this file.

Run:  uv run pytest tests/test_features_vwap.py -v
"""

import numpy as np
import pandas as pd
import pytest

from btcmr.config import load_params
from btcmr.testing.lookahead import assert_no_lookahead
from btcmr.testing.synthetic import synthetic_bars

vwap_mod = pytest.importorskip("btcmr.features.vwap", reason="Exercise 1 not started yet")
vwap_bands = vwap_mod.vwap_bands
anchor_start = vwap_mod.anchor_start


def make_bars(rows):
    """rows: (ts, list of (price, qty) trades in that minute)."""
    out = []
    for ts, trades in rows:
        q = sum(qty for _, qty in trades)
        out.append(
            {
                "ts": pd.Timestamp(ts),
                "volume": float(q),
                "quote_volume": float(sum(p * qty for p, qty in trades)),
                "price2_volume": float(sum(p * p * qty for p, qty in trades)),
            }
        )
    return pd.DataFrame(out).astype({"ts": "datetime64[us]"})


# ---------------------------------------------------------------- anchor_start


def test_anchor_start_session_is_utc_midnight():
    ts = pd.Series(pd.to_datetime(["2024-01-03 00:00", "2024-01-03 23:59", "2024-01-04 00:00"]))
    assert anchor_start(ts, "session").tolist() == [
        pd.Timestamp("2024-01-03"),
        pd.Timestamp("2024-01-03"),
        pd.Timestamp("2024-01-04"),
    ]


def test_anchor_start_week_is_monday_midnight():
    # 2024-01-07 is a Sunday, 2024-01-08 a Monday.
    ts = pd.Series(pd.to_datetime(["2024-01-07 23:59", "2024-01-08 00:00", "2024-01-10 12:00"]))
    assert anchor_start(ts, "week").tolist() == [
        pd.Timestamp("2024-01-01"),
        pd.Timestamp("2024-01-08"),
        pd.Timestamp("2024-01-08"),
    ]


def test_anchor_start_month_is_the_first():
    ts = pd.Series(pd.to_datetime(["2024-02-29 23:59", "2024-03-01 00:00", "2024-03-15 10:00"]))
    assert anchor_start(ts, "month").tolist() == [
        pd.Timestamp("2024-02-01"),
        pd.Timestamp("2024-03-01"),
        pd.Timestamp("2024-03-01"),
    ]


def test_unknown_anchor_is_rejected():
    with pytest.raises(ValueError):
        anchor_start(pd.Series(pd.to_datetime(["2024-01-01"])), "year")


# ---------------------------------------------------------------- vwap_bands values


def test_hand_computed_vwap_and_sigma():
    bars = make_bars(
        [
            ("2024-01-01 00:00", [(100, 1)]),
            ("2024-01-01 00:01", [(101, 1), (104, 2)]),
            ("2024-01-01 00:02", []),  # no trades: nothing changes
        ]
    )
    out = vwap_bands(bars, "session")
    # Trades so far: 100 x1, 101 x1, 104 x2 -> VWAP 102.25, variance 12.75 / 4 = 3.1875
    assert out["vwap_session"].tolist() == pytest.approx([100.0, 102.25, 102.25])
    assert out["sigma_session"].tolist() == pytest.approx([0.0, np.sqrt(3.1875), np.sqrt(3.1875)])


def test_bands_use_multipliers_from_params():
    bars = make_bars([("2024-01-01 00:00", [(100, 1), (104, 1)])])  # VWAP 102, sigma 2
    out = vwap_bands(bars, "session")
    for k in load_params()["vwap"]["band_multipliers"]:
        assert out[f"vwap_session_upper_{k:g}"].iloc[0] == pytest.approx(102 + 2 * k)
        assert out[f"vwap_session_lower_{k:g}"].iloc[0] == pytest.approx(102 - 2 * k)


def test_custom_multipliers_override_params():
    bars = make_bars([("2024-01-01 00:00", [(100, 1), (104, 1)])])
    out = vwap_bands(bars, "session", multipliers=[1.5])
    assert out["vwap_session_upper_1.5"].iloc[0] == pytest.approx(105.0)
    assert "vwap_session_upper_1" not in out.columns


def test_session_vwap_resets_at_utc_midnight():
    bars = make_bars(
        [
            ("2024-01-01 23:59", [(100, 5)]),
            ("2024-01-02 00:00", [(200, 2)]),
        ]
    )
    out = vwap_bands(bars, "session")
    assert out["vwap_session"].iloc[1] == pytest.approx(200.0)
    assert out["sigma_session"].iloc[1] == pytest.approx(0.0)


def test_weekly_vwap_carries_through_weekend_and_resets_monday():
    bars = make_bars(
        [
            ("2024-01-05 10:00", [(100, 1)]),  # Friday
            ("2024-01-06 10:00", [(110, 1)]),  # Saturday: still the same week
            ("2024-01-08 00:00", [(300, 1)]),  # Monday: new week
        ]
    )
    out = vwap_bands(bars, "week")
    assert out["vwap_week"].tolist() == pytest.approx([100.0, 105.0, 300.0])


def test_no_trades_yet_gives_nan_not_inf():
    bars = make_bars(
        [
            ("2024-01-01 00:00", []),
            ("2024-01-01 00:01", [(100, 1)]),
        ]
    )
    out = vwap_bands(bars, "session")
    assert np.isnan(out["vwap_session"].iloc[0]) and np.isnan(out["sigma_session"].iloc[0])
    assert not np.isinf(out.select_dtypes("number").to_numpy()).any()
    assert out["vwap_session"].iloc[1] == pytest.approx(100.0)


def test_sigma_is_never_nan_from_float_rounding():
    # One price at a realistic BTC level: true variance is 0, but E[p^2] - VWAP^2 can come
    # out as a tiny negative number in floating point. sigma must be ~0, not NaN.
    bars = make_bars([("2024-01-01 00:00", [(85123.4, 0.3)] * 7)])
    bars = pd.concat([bars] * 50, ignore_index=True)
    bars["ts"] = pd.date_range("2024-01-01", periods=50, freq="1min").astype("datetime64[us]")
    sigma = vwap_bands(bars, "session")["sigma_session"]
    assert not sigma.isna().any()
    assert (sigma.abs() < 0.01).all()


def test_minutes_since_anchor_counts_to_bar_close():
    bars = make_bars(
        [(f"2024-01-01 {h:02d}:{m:02d}", [(100, 1)]) for h, m in [(0, 0), (0, 1), (23, 59)]]
    )
    out = vwap_bands(bars, "session")
    assert out["minutes_since_session"].tolist() == [1, 2, 1440]


def test_output_has_one_row_per_bar_in_same_order():
    bars = synthetic_bars(days=2)
    out = vwap_bands(bars, "session")
    assert len(out) == len(bars)
    assert out.index.equals(bars.index)


def test_input_is_not_modified():
    bars = synthetic_bars(days=1)
    before = bars.copy()
    vwap_bands(bars, "session")
    pd.testing.assert_frame_equal(bars, before)


# ---------------------------------------------------------------- point-in-time


@pytest.mark.lookahead
@pytest.mark.parametrize("anchor", ["session", "week", "month"])
def test_no_lookahead(anchor):
    assert_no_lookahead(lambda b: vwap_bands(b, anchor), synthetic_bars(days=9))


# ---------------------------------------------------------------- real data


def test_matches_direct_computation_on_real_trades():
    """FTX day: VWAP and sigma over all 4.8M trades of 2022-11-09, computed directly."""
    from btcmr.bars.pipeline import load_bars

    try:
        bars = load_bars("2022-11-09", "2022-11-09")
    except FileNotFoundError:
        pytest.skip("bars for 2022-11-09 not built")
    out = vwap_bands(bars, "session")
    assert out["vwap_session"].iloc[-1] == pytest.approx(17156.8511, abs=1e-3)
    assert out["sigma_session"].iloc[-1] == pytest.approx(818.5741, abs=1e-3)


# ---------------------------------------------------------------- properties


@pytest.mark.parametrize("anchor", ["session", "week"])
def test_vwap_lies_between_running_low_and_high(anchor):
    """A volume-weighted average of traded prices can never leave the traded range so far."""
    bars = synthetic_bars(days=9)
    vwap = vwap_bands(bars, anchor)[f"vwap_{anchor}"]
    period = anchor_start(bars["ts"], anchor)
    running_low = bars.groupby(period)["low"].cummin()
    running_high = bars.groupby(period)["high"].cummax()
    assert (vwap >= running_low - 1e-9).all()
    assert (vwap <= running_high + 1e-9).all()
