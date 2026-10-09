"""Tests for ADR and ADR usage (D2)."""

import numpy as np
import pandas as pd
import pytest

from btcmr.features.adr import adr_by_session, adr_features, session_table
from btcmr.testing.lookahead import assert_no_lookahead
from btcmr.testing.synthetic import synthetic_bars


def daily_bars(ranges: dict[str, float]) -> pd.DataFrame:
    """Two 1m bars per day: the day's low at 00:00 and its high at 12:00 (base price 100)."""
    rows = []
    for day, r in ranges.items():
        d = pd.Timestamp(day)
        rows.append({"ts": d, "open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0})
        rows.append(
            {"ts": d + pd.Timedelta(hours=12), "open": 100.0, "high": 100.0 + r,
             "low": 100.0, "close": 100.0 + r}
        )  # fmt: skip
    return pd.DataFrame(rows).astype({"ts": "datetime64[us]"})


def weekday_ranges(start: str, n_days: int, weekday_range, weekend_range=1.0) -> dict:
    out = {}
    for d in pd.date_range(start, periods=n_days, freq="D"):
        out[d.strftime("%Y-%m-%d")] = weekday_range(d) if d.dayofweek < 5 else weekend_range
    return out


def test_adr14_is_mean_of_previous_14_weekdays_only():
    # 2024-01-01 is a Monday. Weekday ranges 10, 11, 12, ...; weekend ranges 1 (ignored).
    counter = iter(range(10, 100))
    ranges = weekday_ranges("2024-01-01", 28, lambda d: float(next(counter)))
    s = adr_by_session(session_table(daily_bars(ranges)))
    weekdays = [r for d, r in ranges.items() if pd.Timestamp(d).dayofweek < 5]
    # 2024-01-22 (Monday) is weekday number 16 (index 15): previous 14 weekdays = idx 1..14
    assert s.loc["2024-01-22", "adr14"] == pytest.approx(np.mean(weekdays[1:15]))
    # Saturday 2024-01-20 and Sunday 2024-01-21 see the same 14 weekdays as Monday: the
    # 15 weekdays Jan 1-19 exist, the latest 14 of them are idx 1..14 (through Friday)
    assert s.loc["2024-01-20", "adr14"] == pytest.approx(np.mean(weekdays[1:15]))
    assert s.loc["2024-01-21", "adr14"] == s.loc["2024-01-20", "adr14"]


def test_not_enough_history_gives_nan():
    ranges = weekday_ranges("2024-01-01", 10, lambda d: 10.0)
    s = adr_by_session(session_table(daily_bars(ranges)))
    assert s["adr14"].isna().all()


def test_adr_used_prev_reads_previous_weekday_and_monday_reads_friday():
    ranges = weekday_ranges("2024-01-01", 30, lambda d: 10.0)
    ranges["2024-01-26"] = 25.0  # Friday: a big day
    s = adr_by_session(session_table(daily_bars(ranges)))
    # Monday 2024-01-29 reads Friday: 25 / 10 = 2.5 (ADR at Friday's start was 10)
    assert s.loc["2024-01-29", "adr_used_prev"] == pytest.approx(2.5)
    assert s.loc["2024-01-27", "adr_used_prev"] == pytest.approx(2.5)  # Saturday too
    # Tuesday reads Monday (range 10) against an ADR that now includes Friday's 25
    assert s.loc["2024-01-30", "adr_used_prev"] == pytest.approx(10 / ((13 * 10 + 25) / 14))


def test_adr_used_so_far_is_running_range_over_adr():
    ranges = weekday_ranges("2024-01-01", 22, lambda d: 10.0)
    bars = daily_bars(ranges)
    out = adr_features(bars)
    last_day = bars["ts"].dt.floor("D") == pd.Timestamp("2024-01-22")
    # 00:00 bar: range 0 so far; 12:00 bar: range 10 -> usage 1.0
    assert out.loc[last_day, "adr_used_so_far"].tolist() == pytest.approx([0.0, 1.0])
    assert out.loc[last_day, "adr14"].tolist() == pytest.approx([10.0, 10.0])


def test_output_aligned_with_bars():
    bars = synthetic_bars(days=3)
    out = adr_features(bars)
    assert len(out) == len(bars) and out.index.equals(bars.index)


@pytest.mark.lookahead
def test_no_lookahead():
    assert_no_lookahead(adr_features, synthetic_bars(days=24), min_history=1440 * 20)


def test_matches_brute_force_on_real_bars():
    """Recompute adr14 for one day straight from daily highs / lows of the bars."""
    from btcmr.bars.pipeline import load_bars

    try:
        bars = load_bars("2025-08-25", "2025-09-30")
    except FileNotFoundError:
        pytest.skip("bars not built")
    out = adr_features(bars)
    day = pd.Timestamp("2025-09-30")
    d = (
        bars.assign(day=bars["ts"].dt.floor("D"))
        .groupby("day")
        .agg(h=("high", "max"), l=("low", "min"))
    )
    rng = d["h"] - d["l"]
    prev_weekdays = rng[(rng.index < day) & (rng.index.dayofweek < 5)].tail(14)
    assert out.loc[bars["ts"].dt.floor("D") == day, "adr14"].iloc[0] == pytest.approx(
        prev_weekdays.mean()
    )
