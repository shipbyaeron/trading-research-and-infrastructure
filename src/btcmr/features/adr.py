"""ADR and ADR usage (definition D2 in docs/definitions.md).

ADR answers "how big is a normal day right now?", which turns a raw price range into the
Volatile / Quiet axis of the regime. Three numbers come out of it:

    adr14            mean range of the 14 most recent COMPLETED weekday sessions before
                     this session. Known at 00:00 UTC, fixed for the whole session.
    adr_used_prev    the previous completed weekday session's range / its own adr14.
                     The pre-session regime read (Monday reads Friday).
    adr_used_so_far  this session's range up to the close of bar t / adr14.
                     The "ADR Used (%)" row on the owner's MMT table, minute by minute.
"""

import pandas as pd

from btcmr.config import load_params


def session_table(bars: pd.DataFrame) -> pd.DataFrame:
    """One row per session (UTC day): open, high, low, close, range, weekday flag.

    Uses only the bars passed in, so a session is complete only if all its bars are there.
    """
    day = bars["ts"].dt.floor("D")
    g = bars.groupby(day)
    sessions = pd.DataFrame(
        {
            "open": g["open"].first(),
            "high": g["high"].max(),
            "low": g["low"].min(),
            "close": g["close"].last(),
        }
    )
    sessions.index.name = "session"
    sessions["range"] = sessions["high"] - sessions["low"]
    sessions["is_weekday"] = sessions.index.dayofweek < 5
    return sessions


def adr_by_session(sessions: pd.DataFrame, lookback: int | None = None) -> pd.DataFrame:
    """adr14 and adr_used_prev for every session, using only sessions BEFORE it.

    Args:
        sessions: output of `session_table`.
        lookback: number of weekday sessions; None reads adr.lookback_sessions.
    """
    params = load_params()["adr"]
    if lookback is None:
        lookback = params["lookback_sessions"]
    if not params["weekdays_only"]:
        raise NotImplementedError("D2 is locked to weekdays only")

    # 1. Weekday sessions only. On each weekday W: the mean range of the `lookback`
    #    weekdays ending AT W (inclusive), and W's own usage against the ADR known when W
    #    started (the mean ending at the weekday BEFORE W).
    weekdays = sessions.loc[sessions["is_weekday"], "range"]
    mean_through_w = weekdays.rolling(lookback).mean()
    adr_at_start_of_w = mean_through_w.shift(1)
    usage_of_w = weekdays / adr_at_start_of_w

    # 2. For every session D (weekend included), look up the latest weekday STRICTLY
    #    before D. `asof` on (D - 1 day) never reaches D itself: no lookahead.
    before = sessions.index - pd.Timedelta(days=1)
    out = pd.DataFrame(index=sessions.index)
    out["adr14"] = mean_through_w.asof(before).to_numpy()
    out["adr_used_prev"] = usage_of_w.asof(before).to_numpy()
    return out


def adr_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Per-bar adr14, adr_used_prev and adr_used_so_far, aligned with `bars` (same index).

    bars: 1m bars sorted by ts, with ts, open, high, low, close. Load enough history
    (about 3 weeks) before the first day you need, or the first values are NaN.
    """
    sessions = session_table(bars)
    per_session = adr_by_session(sessions)

    # 3. Attach the session values to every bar of that session.
    day = bars["ts"].dt.floor("D")
    out = per_session.reindex(day).set_axis(bars.index)

    # 4. Running session range up to and including bar t (cummax / cummin restart each day).
    running_high = bars.groupby(day)["high"].cummax()
    running_low = bars.groupby(day)["low"].cummin()
    out["adr_used_so_far"] = (running_high - running_low) / out["adr14"]
    return out
