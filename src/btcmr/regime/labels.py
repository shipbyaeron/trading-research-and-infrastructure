"""Realized regime label of each completed session (definition D11a).

This is the ANSWER the pre-session classifier (Phase 4) will be scored against. It is
computed after the session has closed, from that whole session, so it must never be used
as an input to a decision on the same day.

    volatile   session range / adr14 >= adr.volatile_min_usage            (D2)
    trending   |close - open| >= regime.trend_min_efficiency x range AND the close lies in
               the outer regime.trend_close_outer_frac of the range, on the side of the move
    regime     "Volatile Chop" | "Volatile Trend" | "Quiet Range" | "Quiet Trend"

Research variant kept alongside (the first D11a definition): `trending_vwap`, the close is
beyond +/-1 sigma of the session VWAP and the last 1m bar touching VWAP ends within the
first 360 minutes.
"""

import numpy as np
import pandas as pd

from btcmr.config import load_params
from btcmr.features.adr import adr_by_session, session_table
from btcmr.features.vwap import vwap_bands


def realized_regimes(bars: pd.DataFrame) -> pd.DataFrame:
    """One row per session present in `bars` (weekends included, flagged)."""
    params = load_params()
    rg, adr_p = params["regime"], params["adr"]
    s = session_table(bars)
    s = s.join(adr_by_session(s))

    # Volatility axis (D2).
    s["usage"] = s["range"] / s["adr14"]
    s["volatile"] = s["usage"] >= adr_p["volatile_min_usage"]

    # Structure axis: one-way travel with the close near the far end.
    move = s["close"] - s["open"]
    s["efficiency"] = move.abs() / s["range"].where(s["range"] > 0)
    far_end_distance = np.where(move >= 0, s["high"] - s["close"], s["close"] - s["low"])
    s["close_outer"] = far_end_distance <= rg["trend_close_outer_frac"] * s["range"]
    s["trending"] = (s["efficiency"] >= rg["trend_min_efficiency"]) & s["close_outer"]

    s["regime"] = np.select(
        [s["volatile"] & s["trending"], s["volatile"], s["trending"]],
        ["Volatile Trend", "Volatile Chop", "Quiet Trend"],
        default="Quiet Range",
    )
    s.loc[s["adr14"].isna(), "regime"] = None  # not enough history to say

    # Research variant: the VWAP "no return to the magnet" definition.
    v = vwap_bands(bars, "session", multipliers=[1])
    day = bars["ts"].dt.floor("D")
    touch = (bars["low"] <= v["vwap_session"]) & (bars["high"] >= v["vwap_session"])
    last_touch = v["minutes_since_session"].where(touch).groupby(day).max()
    last = v.groupby(day).last()
    beyond = (s["close"] - last["vwap_session"]).abs() > last["sigma_session"]
    s["trending_vwap"] = beyond & (last_touch.reindex(s.index).fillna(0) <= 360)
    return s
