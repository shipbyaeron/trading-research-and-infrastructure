"""Anchored VWAP and sigma bands (definition D3 in docs/definitions.md).

VWAP is the strategy's magnet: the default exit target and, with its sigma bands, a
location tool. Every value at bar t uses only the trades from the anchor start up to and
including bar t (running sums), so it is exactly what a live chart showed at that minute.
"""

import numpy as np
import pandas as pd

from btcmr.config import load_params

ANCHORS = ("session", "week", "month")


def anchor_start(ts: pd.Series, anchor: str) -> pd.Series:
    """Start time of the anchor period each timestamp belongs to.

    anchor="session": 00:00 UTC of the same day (D1).
    anchor="week":    00:00 UTC of the Monday of the same week (D3).
    anchor="month":   00:00 UTC of the 1st of the same month (D3, added 2026-10-09).
    """
    if anchor not in ANCHORS:
        raise ValueError(f"anchor must be one of {ANCHORS}, got {anchor!r}")
    day = ts.dt.floor("D")
    if anchor == "session":
        return day
    if anchor == "month":
        return day - pd.to_timedelta(day.dt.day - 1, unit="D")
    # dayofweek: Monday = 0 ... Sunday = 6, so stepping back that many days lands on Monday.
    return day - pd.to_timedelta(day.dt.dayofweek, unit="D")


def vwap_bands(
    bars: pd.DataFrame,
    anchor: str = "session",
    multipliers: list[float] | None = None,
) -> pd.DataFrame:
    """Anchored VWAP, sigma and bands at the close of every bar.

    Args:
        bars: 1m bars sorted by ts, with at least ts, volume, quote_volume, price2_volume.
        anchor: "session" (UTC day), "week" (Monday 00:00 UTC) or "month" (1st, 00:00 UTC).
        multipliers: band multipliers k; None reads vwap.band_multipliers from params.yaml.

    Returns:
        One row per input row (same index) with columns vwap_<anchor>, sigma_<anchor>,
        vwap_<anchor>_upper_<k>, vwap_<anchor>_lower_<k> for each k, minutes_since_<anchor>.
        NaN until the first trade of each anchor period.
    """
    if multipliers is None:
        multipliers = load_params()["vwap"]["band_multipliers"]

    # 1. Which anchor period each bar belongs to.
    start = anchor_start(bars["ts"], anchor)

    # 2. Running sums since the anchor start, restarting at every new anchor.
    #    A running sum at bar t only contains bars <= t: this is the point-in-time step.
    sums = bars[["volume", "quote_volume", "price2_volume"]].groupby(start).cumsum()

    # 3. VWAP and sigma. Volume 0 (no trade yet) becomes NaN so we never divide by zero.
    volume = sums["volume"].where(sums["volume"] > 0)
    vwap = sums["quote_volume"] / volume
    variance = sums["price2_volume"] / volume - vwap**2
    # Floating point can leave a true zero variance as a tiny negative number.
    sigma = np.sqrt(variance.clip(lower=0))

    # 4. Assemble the output: VWAP, sigma, then upper/lower band for each multiplier.
    out = pd.DataFrame({f"vwap_{anchor}": vwap, f"sigma_{anchor}": sigma}, index=bars.index)
    for k in multipliers:
        out[f"vwap_{anchor}_upper_{k:g}"] = vwap + k * sigma
        out[f"vwap_{anchor}_lower_{k:g}"] = vwap - k * sigma

    # 5. Minutes from the anchor start to this bar's close (first bar of a session = 1).
    bar_close = bars["ts"] + pd.Timedelta(minutes=1)
    out[f"minutes_since_{anchor}"] = ((bar_close - start) // pd.Timedelta(minutes=1)).astype(
        "int64"
    )
    return out
