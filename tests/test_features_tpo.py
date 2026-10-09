"""Tests for TPO profiles, value areas and anomalies (D4)."""

import numpy as np
import pandas as pd
import pytest

from btcmr.config import load_params
from btcmr.features.tpo import (
    counts_from_blocks,
    find_anomalies,
    levels_from_counts,
    poc_index,
    row_height,
    session_profiles,
    tpo_features,
    value_area,
)
from btcmr.testing.lookahead import assert_no_lookahead
from btcmr.testing.synthetic import synthetic_bars

P = load_params()["tpo"]


# ---------------------------------------------------------------- rows


def test_row_height_scales_with_price():
    assert row_height(83_333, 0.0006, 1) == 50
    assert row_height(16_000, 0.0006, 1) == 10
    assert row_height(1_000, 0.0006, 1) == 1  # never below one unit
    assert row_height(4_166.7, 0.0006, 1) == 3  # 2.50002 -> 3
    assert row_height(25_000, 0.0006, 1) == 15
    assert row_height(4_250, 0.0006, 1) == 3  # exactly 2.55 -> 3; a half rounds up


def test_counts_one_tpo_per_block_per_row():
    # rows of 10: block A spans 100-129 (rows 10-12), block B spans 120-139 (rows 12-13)
    base, counts = counts_from_blocks([100, 120], [129.9, 139.9], 10)
    assert base == 10
    assert counts.tolist() == [1, 1, 2, 1]


# ---------------------------------------------------------------- POC / value area


def test_poc_tie_goes_to_row_nearest_middle():
    assert poc_index(np.array([5, 1, 1, 5, 1, 1, 1, 1])) == 3  # middle index is 3.5
    assert poc_index(np.array([1, 4, 1, 1, 4, 1])) == 1  # equal distance: lower row


def test_value_area_hand_computed():
    counts = np.array([1, 2, 3, 6, 9, 5, 2, 1, 1])  # total 30, 70% = 21
    poc, lo, hi = value_area(counts, 0.70)
    # POC row 4 (9). Above (5,2)=7 vs below (6,3)=9 -> below: rows 2-4, 18.
    # Above (5,2)=7 vs below (2,1)=3 -> above: rows 2-6, 25 >= 21. Stop.
    assert (poc, lo, hi) == (4, 2, 6)


def test_value_area_tie_goes_above():
    poc, lo, hi = value_area(np.array([1, 3, 5, 9, 5, 3, 1]), 0.5)
    assert (poc, lo, hi) == (3, 3, 5)


def test_levels_are_row_edges_and_poc_middle():
    lv = levels_from_counts(100, np.array([1, 2, 5, 2, 1]), 10.0, 0.70)
    assert lv["poc"] == pytest.approx(1025.0)  # row 102: 1020-1030, middle 1025
    # 70% of 11 = 7.7. From the POC (5): above (2,1)=3 ties below (2,1)=3 -> above wins:
    # rows 102-104 hold 8 TPOs. VAL = bottom of row 102, VAH = top of row 104.
    assert lv["val"] == pytest.approx(1020.0) and lv["vah"] == pytest.approx(1050.0)


# ---------------------------------------------------------------- anomalies


def test_anomalies_single_prints_tails_poor_extremes():
    # rows:   0  1  2  3  4  5  6  7  8
    counts = np.array([3, 4, 1, 1, 5, 6, 2, 1, 1])
    a = find_anomalies(0, counts, 10.0, session_high=89.0, session_low=0.0, poc=55.0, params=P)
    kinds = {x.kind: (x.lo, x.hi) for x in a}
    assert kinds["single_print"] == (20.0, 40.0)  # rows 2-3, inside the profile
    assert kinds["tail_high"] == (70.0, 90.0)  # rows 7-8 include the high, 2 rows
    assert kinds["poor_low"] == (0.0, 0.0)  # 3 TPOs on the lowest row
    assert "poor_high" not in kinds and "tail_low" not in kinds
    assert kinds["naked_poc"] == (55.0, 55.0)


def test_one_row_single_at_extreme_is_neither_tail_nor_single_print():
    a = find_anomalies(0, np.array([2, 5, 1]), 10.0, 29.0, 0.0, 15.0, P)
    assert {x.kind for x in a} == {"naked_poc", "poor_low"}


# ---------------------------------------------------------------- developing profile


def brute_force_developing(day_bars: pd.DataFrame, upto: int, row: float) -> dict:
    """Recompute the profile from scratch with bars 0..upto of one session."""
    part = day_bars.iloc[: upto + 1]
    block = ((part["ts"] - part["ts"].iloc[0].floor("D")).dt.total_seconds() // 60 // 30).astype(
        int
    )
    g = part.groupby(block)
    base, counts = counts_from_blocks(g["low"].min().to_numpy(), g["high"].max().to_numpy(), row)
    return levels_from_counts(base, counts, row, P["value_area_pct"])


def test_developing_matches_brute_force_at_random_minutes():
    bars = synthetic_bars(days=2, seed=3)
    feats = tpo_features(bars)
    day2 = bars["ts"].dt.floor("D") == bars["ts"].dt.floor("D").iloc[-1]
    day_bars = bars[day2].reset_index(drop=True)
    f = feats[day2].reset_index(drop=True)
    row = f["tpo_row"].iloc[0]
    for k in [0, 1, 29, 30, 31, 200, 777, 1439]:
        expected = brute_force_developing(day_bars, k, row)
        assert f.loc[k, "dev_poc"] == pytest.approx(expected["poc"]), k
        assert f.loc[k, "dev_vah"] == pytest.approx(expected["vah"]), k
        assert f.loc[k, "dev_val"] == pytest.approx(expected["val"]), k


def test_last_developing_value_equals_completed_profile():
    bars = synthetic_bars(days=3, seed=1)
    feats = tpo_features(bars)
    for p in session_profiles(bars):
        last = feats[bars["ts"].dt.floor("D") == p.session].iloc[-1]
        assert (last.dev_poc, last.dev_vah, last.dev_val) == pytest.approx((p.poc, p.vah, p.val))


def test_previous_session_levels_are_yesterdays_profile():
    bars = synthetic_bars(days=3, seed=2)
    feats = tpo_features(bars)
    profiles = session_profiles(bars)
    today = feats[bars["ts"].dt.floor("D") == profiles[2].session]
    assert today["prev_vah"].nunique() == 1  # fixed for the whole session
    assert today["prev_vah"].iloc[0] == pytest.approx(profiles[1].vah)
    assert feats.loc[bars["ts"].dt.floor("D") == profiles[0].session, "prev_vah"].isna().all()


def test_composite_uses_previous_weekdays_on_todays_grid():
    bars = synthetic_bars(days=15, start="2024-01-01", seed=4)  # Mon 1 Jan .. Mon 15 Jan
    feats = tpo_features(bars)
    profiles = {p.session: p for p in session_profiles(bars)}
    monday = pd.Timestamp("2024-01-15")
    prev5 = [profiles[pd.Timestamp(d)] for d in ["2024-01-08", "2024-01-09", "2024-01-10",
                                                 "2024-01-11", "2024-01-12"]]  # fmt: skip
    row = profiles[monday].row
    base, counts = counts_from_blocks(
        np.concatenate([p.block_lows for p in prev5]),
        np.concatenate([p.block_highs for p in prev5]),
        row,
    )
    expected = levels_from_counts(base, counts, row, P["value_area_pct"])
    got = feats[bars["ts"].dt.floor("D") == monday].iloc[0]
    assert got["comp5_vah"] == pytest.approx(expected["vah"])
    assert got["comp5_poc"] == pytest.approx(expected["poc"])
    # Jan 1-12 holds exactly 10 weekdays (weekend Jan 6-7 skipped), so comp10 exists
    prev10 = [p for d, p in profiles.items() if d < monday and p.is_weekday]
    assert len(prev10) == 10
    base, counts = counts_from_blocks(
        np.concatenate([p.block_lows for p in prev10]),
        np.concatenate([p.block_highs for p in prev10]),
        row,
    )
    assert got["comp10_val"] == pytest.approx(levels_from_counts(base, counts, row, 0.70)["val"])
    # Friday Jan 12 has only 9 earlier weekdays: no comp10 yet
    friday = feats[bars["ts"].dt.floor("D") == pd.Timestamp("2024-01-12")].iloc[0]
    assert np.isnan(friday["comp10_val"]) and not np.isnan(friday["comp5_val"])


@pytest.mark.lookahead
def test_no_lookahead():
    # 2024-01-01 is a Monday: comp10 exists from Jan 13. Cut inside Jan 15-16 so a
    # composite that wrongly included the current session would show. Guard: the tested
    # region really has composite values.
    bars = synthetic_bars(days=16, start="2024-01-01", seed=5)
    tested = tpo_features(bars)[bars["ts"] >= "2024-01-15"]
    assert tested[["prev_vah", "comp5_vah", "comp10_vah"]].notna().all().all()
    assert_no_lookahead(
        tpo_features,
        bars,
        n_cuts=4,
        min_history=1440 * 13,
        cuts_at=["2024-01-15 00:30", "2024-01-15 06:00", "2024-01-16 13:00"],
    )
