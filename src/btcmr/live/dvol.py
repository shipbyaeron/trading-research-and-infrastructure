"""Deribit BTC DVOL (the BTC implied-volatility index), indexed by when a value is KNOWN.

Deribit labels a candle by its OPEN time and returns its close, so the close of the candle
opening at T is only known at T + resolution. Every series here is re-indexed to that
"known at" time, so a lookup at time t can never read the future (2026-10-20: the first
intraday test read one hour ahead because of this labelling).
"""

import httpx
import pandas as pd

URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"


def _fetch(start: pd.Timestamp, end: pd.Timestamp, resolution: str, step: pd.Timedelta,
           client: httpx.Client | None = None) -> pd.Series:  # fmt: skip
    c = client or httpx.Client(timeout=30)
    rows, t = [], start
    while t < end:
        stop = min(end, t + 900 * step)
        q = {"currency": "BTC", "resolution": resolution,
             "start_timestamp": int(t.tz_localize("UTC").timestamp() * 1000),
             "end_timestamp": int(stop.tz_localize("UTC").timestamp() * 1000)}  # fmt: skip
        rows += c.get(URL, params=q).json()["result"]["data"]
        t = stop + step
    if not rows:
        return pd.Series(dtype=float)
    s = pd.Series({pd.to_datetime(int(x[0]), unit="ms") + step: float(x[4]) for x in rows})
    s = s[~s.index.duplicated()].sort_index()
    return s[s.index <= pd.Timestamp.utcnow().tz_localize(None)]  # only closed candles


def daily(start: pd.Timestamp, end: pd.Timestamp, client=None) -> pd.Series:
    """Daily DVOL close, indexed by the UTC midnight at which it is known."""
    return _fetch(start, end, "1D", pd.Timedelta(days=1), client)


def hourly(start: pd.Timestamp, end: pd.Timestamp, client=None) -> pd.Series:
    """Hourly DVOL close, indexed by the hour at which it is known."""
    return _fetch(start, end, "3600", pd.Timedelta(hours=1), client)


def known_at(series: pd.Series, t: pd.Timestamp) -> float:
    """The latest value known at time t (NaN if none)."""
    v = series.asof(t) if len(series) else float("nan")
    return float(v) if v == v else float("nan")
