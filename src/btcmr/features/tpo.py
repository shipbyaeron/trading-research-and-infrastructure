"""TPO profiles, value areas and anomalies (definition D4 in docs/definitions.md).

A TPO profile records how much TIME price spent at each price row: every 30-minute block
puts one TPO in every row between its low and high. The row with the most TPOs is the POC;
the 70% of TPOs around it is the value area. Thin parts of the profile (single prints,
tails) are where price moved too fast to build value: unfinished business.

Main entry points:
    session_profiles(bars)  completed profile of every session (levels + anomalies)
    tpo_features(bars)      per-bar developing, previous-session and composite levels

Point-in-time: the developing profile at bar t holds the completed 30m blocks plus the
current block up to the close of bar t. Previous-session and composite levels use only
sessions that ended before the current one started.

Prices: VAL = bottom of the lowest value row, VAH = top of the highest value row,
POC = middle of the POC row.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from btcmr.config import load_params

# ---------------------------------------------------------------- rows and counts


def row_height(session_open: float, row_pct: float, round_usd: float) -> float:
    """D4a: row = row_pct x session open, rounded to round_usd, at least one round_usd.

    Halves round up (Python's round() would send 2.5 to 2).
    """
    return max(round_usd, np.floor(row_pct * session_open / round_usd + 0.5) * round_usd)


def price_to_row(price, row: float):
    """Index of the row containing `price` on the grid of multiples of `row`.

    Rounding before floor guards against 85050.0 / 50 coming out as 1700.9999999.
    """
    return np.floor(np.round(np.asarray(price, dtype=float) / row, 9)).astype(np.int64)


def counts_from_blocks(lows, highs, row: float) -> tuple[int, np.ndarray]:
    """TPO count per row for a set of blocks. Returns (lowest row index, counts array)."""
    a, b = price_to_row(lows, row), price_to_row(highs, row)
    lo_rows, hi_rows = np.minimum(a, b), np.maximum(a, b)  # robust to high < low inputs
    base = int(lo_rows.min())
    counts = np.zeros(int(hi_rows.max()) - base + 1, dtype=np.int64)
    for lo, hi in zip(lo_rows - base, hi_rows - base, strict=True):
        counts[lo : hi + 1] += 1
    return base, counts


# ---------------------------------------------------------------- POC and value area


def poc_index(counts: np.ndarray) -> int:
    """Row with the most TPOs; ties go to the row closest to the middle of the range,
    then to the lower row."""
    top = np.flatnonzero(counts == counts.max())
    middle = (len(counts) - 1) / 2
    return int(top[np.argmin(np.abs(top - middle))])  # argmin keeps the first (lower) on ties


def value_area(counts: np.ndarray, va_pct: float) -> tuple[int, int, int]:
    """CBOT value area. Returns (poc, lowest value row, highest value row) as indices.

    From the POC, compare the next two rows above with the next two rows below, add the
    pair with more TPOs (above wins a tie), repeat until >= va_pct of all TPOs are inside.
    """
    poc = poc_index(counts)
    target = va_pct * counts.sum()
    lo = hi = poc
    inside = counts[poc]
    n = len(counts)
    while inside < target and (lo > 0 or hi < n - 1):
        up = counts[hi + 1 : min(hi + 3, n)]
        down = counts[max(lo - 2, 0) : lo]
        if len(up) and (not len(down) or up.sum() >= down.sum()):
            hi += len(up)
            inside += up.sum()
        else:
            lo -= len(down)
            inside += down.sum()
    return poc, lo, hi


def levels_from_counts(base: int, counts: np.ndarray, row: float, va_pct: float) -> dict:
    """POC / VAH / VAL prices of a profile."""
    poc, lo, hi = value_area(counts, va_pct)
    return {
        "poc": (base + poc + 0.5) * row,
        "val": (base + lo) * row,
        "vah": (base + hi + 1) * row,
    }


# ---------------------------------------------------------------- anomalies (D4c)


@dataclass
class Anomaly:
    """A level left by a completed session. Prices are a zone [lo, hi] (equal for a line)."""

    kind: str  # single_print | naked_poc | poor_high | poor_low | tail_high | tail_low
    lo: float
    hi: float


def find_anomalies(base: int, counts: np.ndarray, row: float, session_high: float,
                   session_low: float, poc: float, params: dict) -> list[Anomaly]:  # fmt: skip
    """D4c anomalies of one COMPLETED profile."""
    out = [Anomaly("naked_poc", poc, poc)]
    n = len(counts)
    if counts[-1] >= params["poor_extreme_min_tpos"]:
        out.append(Anomaly("poor_high", session_high, session_high))
    if counts[0] >= params["poor_extreme_min_tpos"]:
        out.append(Anomaly("poor_low", session_low, session_low))

    # Runs of consecutive rows holding exactly one TPO.
    single = counts == 1
    i = 0
    while i < n:
        if not single[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and single[j + 1]:
            j += 1
        length = j - i + 1
        lo_price, hi_price = (base + i) * row, (base + j + 1) * row
        if j == n - 1:  # run includes the session high
            if length >= params["tail_min_rows"]:
                out.append(Anomaly("tail_high", lo_price, hi_price))
        elif i == 0:  # run includes the session low
            if length >= params["tail_min_rows"]:
                out.append(Anomaly("tail_low", lo_price, hi_price))
        elif length >= params["single_print_min_rows"]:
            out.append(Anomaly("single_print", lo_price, hi_price))
        i = j + 1
    return out


# ---------------------------------------------------------------- one session


@dataclass
class SessionProfile:
    session: pd.Timestamp
    is_weekday: bool
    row: float
    block_lows: np.ndarray
    block_highs: np.ndarray
    base: int
    counts: np.ndarray
    poc: float
    vah: float
    val: float
    high: float
    low: float
    anomalies: list[Anomaly] = field(default_factory=list)


def _session_open(day_bars: pd.DataFrame) -> float:
    traded = day_bars[day_bars["volume"] > 0] if "volume" in day_bars else day_bars
    return float((traded if len(traded) else day_bars)["open"].iloc[0])


def _developing_one_session(highs, lows, minutes, row, block_minutes, va_pct):
    """Walk the session minute by minute; return per-minute dev POC/VAH/VAL and the final
    block lows/highs.

    Each block adds +1 to a row the first time its range reaches that row, so the profile
    only changes when a block's high or low extends. POC / value area are recomputed only
    then; otherwise the previous minute's values carry forward.
    """
    n = len(highs)
    out = np.full((n, 3), np.nan)
    a, b = price_to_row(highs, row), price_to_row(lows, row)
    hi_rows, lo_rows = np.maximum(a, b), np.minimum(a, b)  # robust to high < low inputs
    base = int(lo_rows.min())
    counts = np.zeros(int(hi_rows.max()) - base + 1, dtype=np.int64)
    seen_lo = seen_hi = None  # row range of the profile so far (relative to base)
    block = -1
    b_lo = b_hi = 0  # current block's row range
    block_lows, block_highs = [], []
    last = (np.nan, np.nan, np.nan)
    for k in range(n):
        lo, hi = lo_rows[k] - base, hi_rows[k] - base
        this_block = minutes[k] // block_minutes
        changed = False
        if this_block != block:  # a new 30m block starts
            block = this_block
            b_lo, b_hi = lo, hi
            counts[lo : hi + 1] += 1
            block_lows.append(lows[k])
            block_highs.append(highs[k])
            changed = True
        else:
            if lo < b_lo:
                counts[lo:b_lo] += 1
                b_lo, changed = lo, True
            if hi > b_hi:
                counts[b_hi + 1 : hi + 1] += 1
                b_hi, changed = hi, True
            block_lows[-1] = min(block_lows[-1], lows[k])
            block_highs[-1] = max(block_highs[-1], highs[k])
        seen_lo = lo if seen_lo is None else min(seen_lo, lo)
        seen_hi = hi if seen_hi is None else max(seen_hi, hi)
        if changed:
            window = counts[seen_lo : seen_hi + 1]
            p, v_lo, v_hi = value_area(window, va_pct)
            off = base + seen_lo
            last = ((off + p + 0.5) * row, (off + v_hi + 1) * row, (off + v_lo) * row)
        out[k] = last
    return out, np.array(block_lows), np.array(block_highs)


# ---------------------------------------------------------------- all sessions


def _iterate_sessions(bars: pd.DataFrame):
    day = bars["ts"].dt.floor("D")
    for session, idx in bars.groupby(day).indices.items():
        yield pd.Timestamp(session), idx


def _build(bars: pd.DataFrame, params: dict):
    """Developing values for every bar and the completed profile of every session."""
    dev = np.full((len(bars), 3), np.nan)
    profiles: list[SessionProfile] = []
    ts = bars["ts"].to_numpy()
    for session, idx in _iterate_sessions(bars):
        day_bars = bars.iloc[idx]
        row = row_height(_session_open(day_bars), params["row_pct"], params["row_round_usd"])
        minutes = ((ts[idx] - np.datetime64(session)) // np.timedelta64(1, "m")).astype(int)
        values, b_lows, b_highs = _developing_one_session(
            day_bars["high"].to_numpy(), day_bars["low"].to_numpy(), minutes, row,
            params["block_minutes"], params["value_area_pct"],
        )  # fmt: skip
        dev[idx] = values
        base, counts = counts_from_blocks(b_lows, b_highs, row)
        lv = levels_from_counts(base, counts, row, params["value_area_pct"])
        high, low = float(day_bars["high"].max()), float(day_bars["low"].min())
        profiles.append(
            SessionProfile(
                session=session, is_weekday=session.dayofweek < 5, row=row,
                block_lows=b_lows, block_highs=b_highs, base=base, counts=counts,
                poc=lv["poc"], vah=lv["vah"], val=lv["val"], high=high, low=low,
                anomalies=find_anomalies(base, counts, row, high, low, lv["poc"], params),
            )
        )  # fmt: skip
    return dev, profiles


def session_rows(bars: pd.DataFrame) -> pd.Series:
    """TPO row height of each bar's session (D4a), aligned with `bars`."""
    params = load_params()["tpo"]
    day = bars["ts"].dt.floor("D")
    traded = bars["open"].where(bars["volume"] > 0) if "volume" in bars else bars["open"]
    session_open = (
        traded.groupby(day).transform("first").fillna(bars["open"].groupby(day).transform("first"))
    )
    rows = {
        o: row_height(o, params["row_pct"], params["row_round_usd"]) for o in session_open.unique()
    }
    return session_open.map(rows)


def build_tpo(bars: pd.DataFrame) -> tuple[pd.DataFrame, list[SessionProfile]]:
    """Per-bar TPO features and session profiles in one pass (used by location)."""
    params = load_params()["tpo"]
    dev, profiles = _build(bars, params)
    return _assemble(bars, dev, profiles, params), profiles


def session_profiles(bars: pd.DataFrame) -> list[SessionProfile]:
    """Completed profile of every session in `bars` (the last one may be incomplete if the
    bars stop mid-session; callers decide which sessions count as completed)."""
    return _build(bars, load_params()["tpo"])[1]


def _composite(profiles: list[SessionProfile], row: float, va_pct: float) -> dict:
    """Composite of several completed sessions, rebuilt on one row grid."""
    lows = np.concatenate([p.block_lows for p in profiles])
    highs = np.concatenate([p.block_highs for p in profiles])
    base, counts = counts_from_blocks(lows, highs, row)
    return levels_from_counts(base, counts, row, va_pct)


def tpo_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Per-bar TPO levels (D4b), aligned with `bars` (same index).

    Columns: tpo_row (row height of the session), dev_poc / dev_vah / dev_val,
    prev_poc / prev_vah / prev_val, comp{N}_poc / comp{N}_vah / comp{N}_val for each N in
    tpo.composite_sessions. Previous and composite levels are NaN until enough earlier
    sessions are present in `bars`.
    """
    return build_tpo(bars)[0]


def _assemble(bars, dev, profiles, params) -> pd.DataFrame:
    out = pd.DataFrame(dev, columns=["dev_poc", "dev_vah", "dev_val"], index=bars.index)

    session_cols = ["tpo_row", "prev_poc", "prev_vah", "prev_val"]
    for n in params["composite_sessions"]:
        session_cols += [f"comp{n}_poc", f"comp{n}_vah", f"comp{n}_val"]
    per_session = {}
    for i, p in enumerate(profiles):
        values = {"tpo_row": p.row}
        # Previous session: the session just before, any day of the week (as on the chart).
        if i > 0 and (p.session - profiles[i - 1].session) == pd.Timedelta(days=1):
            prev = profiles[i - 1]
            values |= {"prev_poc": prev.poc, "prev_vah": prev.vah, "prev_val": prev.val}
        # Composite: the N most recent weekday sessions before this one, on today's grid.
        earlier_weekdays = [q for q in profiles[:i] if q.is_weekday]
        for n in params["composite_sessions"]:
            if len(earlier_weekdays) >= n:
                c = _composite(earlier_weekdays[-n:], p.row, params["value_area_pct"])
                values |= {f"comp{n}_poc": c["poc"], f"comp{n}_vah": c["vah"],
                           f"comp{n}_val": c["val"]}  # fmt: skip
        per_session[p.session] = values
    table = pd.DataFrame.from_dict(per_session, orient="index").reindex(columns=session_cols)
    day = bars["ts"].dt.floor("D")
    return pd.concat([out, table.reindex(day).set_axis(bars.index)], axis=1)
