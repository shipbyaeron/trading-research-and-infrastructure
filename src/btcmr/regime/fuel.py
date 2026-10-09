"""OI fuel and crowding read for the morning report (definition D14).

"Is there fuel to be liquidated into forced participants?" Three measures, each ranked
against its own recent history so they travel across years:

    level      latest known OI vs the OI snapshots of the last fuel.lookback_days
               -> HIGH (top 20%), NORMAL, LOW (bottom 20%)
    change     OI change over the last 24 hours
    crowding   funding rate AND global long/short account ratio both in their top 25% of
               the last fuel.crowd_lookback_days -> longs crowded (fuel for a flush down);
               both in their bottom 25% -> shorts crowded (fuel for a squeeze up)
"""

import numpy as np
import pandas as pd

from btcmr.config import load_params


def rank(history: pd.Series, value: float) -> float:
    h = history.dropna().to_numpy()
    return float((h <= value).mean()) if len(h) and np.isfinite(value) else np.nan


def fuel_read(bars: pd.DataFrame, at: pd.Timestamp, funding_now: float | None = None,
              ls_now: float | None = None) -> dict:  # fmt: skip
    """Fuel read as known at `at`, using bars before it. `funding_now` / `ls_now` override
    the stored values (live API) when the latest days come from REST."""
    p = load_params()["fuel"]
    past = bars[bars["ts"] < at]
    snaps = past.dropna(subset=["oi"]).drop_duplicates("oi_snapshot_ts")
    recent = snaps[snaps["ts"] >= at - pd.Timedelta(days=p["lookback_days"])]
    oi_now = float(snaps["oi"].iloc[-1])
    day_ago = snaps[snaps["ts"] <= at - pd.Timedelta(hours=24)]
    oi_24h = float(day_ago["oi"].iloc[-1]) if len(day_ago) else np.nan
    level_rank = rank(recent["oi"], oi_now)
    level = (
        "HIGH" if level_rank >= p["high_pct"] else "LOW" if level_rank <= p["low_pct"] else "NORMAL"
    )

    crowd_from = at - pd.Timedelta(days=p["crowd_lookback_days"])
    hist = past[past["ts"] >= crowd_from]
    funding_hist = hist["funding_rate"].drop_duplicates()
    ls_hist = hist.get("global_ls_account_ratio", pd.Series(dtype=float))
    funding = (
        funding_now if funding_now is not None else float(hist["funding_rate"].dropna().iloc[-1])
    )
    ls = (
        ls_now
        if ls_now is not None
        else float(ls_hist.dropna().iloc[-1])
        if ls_hist.notna().any()
        else np.nan
    )
    f_rank, ls_rank = rank(funding_hist, funding), rank(ls_hist, ls)
    q = p["crowd_pct"]
    if f_rank >= 1 - q and ls_rank >= 1 - q:
        crowd = "long"
    elif f_rank <= q and ls_rank <= q:
        crowd = "short"
    else:
        crowd = "balanced"
    return {"oi": oi_now, "level": level, "level_rank": level_rank,
            "change_24h": oi_now / oi_24h - 1 if np.isfinite(oi_24h) else np.nan,
            "funding": funding, "funding_rank": f_rank, "ls": ls, "ls_rank": ls_rank,
            "crowd": crowd}  # fmt: skip
