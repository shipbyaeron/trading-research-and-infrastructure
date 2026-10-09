"""ATR on 30-minute bars (strategy.md 7.3 "must consider volatility (30m ATR)").

Same construction as the owner's MMT table (`m30.atr(100)`): Wilder's average of the 30m
true range. A 30m bar is known only at its close (its :29 / :59 minute); a period cut
short by the end of the data is never used.
"""

import numpy as np
import pandas as pd


def atr_30m(bars: pd.DataFrame, length: int = 100) -> pd.Series:
    """Per-1m ATR(length) of 30m bars, as known at each 1m bar's close (same index)."""
    period = bars["ts"].dt.floor("30min")
    g = bars.groupby(period)
    p = pd.DataFrame({"h": g["high"].max(), "l": g["low"].min(), "c": g["close"].last(),
                      "last": g["ts"].last()})  # fmt: skip
    p = p[p["last"] == p.index + pd.Timedelta(minutes=29)]  # complete periods only
    prev_close = p["c"].shift(1)
    tr = pd.concat([p["h"] - p["l"], (p["h"] - prev_close).abs(), (p["l"] - prev_close).abs()],
                   axis=1).max(axis=1)  # fmt: skip
    atr = tr.ewm(alpha=1 / length, adjust=False, min_periods=length).mean()
    # value known from each period's closing minute onwards
    pos = np.searchsorted(p["last"].to_numpy(), bars["ts"].to_numpy(), side="right") - 1
    values = np.where(pos >= 0, atr.to_numpy()[np.clip(pos, 0, None)], np.nan)
    return pd.Series(values, index=bars.index, name="atr30")
