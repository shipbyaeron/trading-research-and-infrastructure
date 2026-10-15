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
              ls_now: float | None = None, oi: pd.Series | None = None) -> dict:  # fmt: skip
    """Fuel read as known at `at`, using bars before it. `funding_now` / `ls_now` override
    the stored values (live API) when the latest days come from REST. `oi`: the aggregate
    OI across venues (index = snapshot time, only snapshots known at `at`, D14b); without
    it, Binance OI from the bars."""
    p = load_params()["fuel"]
    past = bars[bars["ts"] < at]
    if oi is None:
        snaps = past.dropna(subset=["oi"]).drop_duplicates("oi_snapshot_ts")
        oi = pd.Series(snaps["oi"].to_numpy(), index=snaps["ts"].to_numpy())
    recent = oi[oi.index >= at - pd.Timedelta(days=p["lookback_days"])]
    oi_now = float(oi.iloc[-1])
    day_ago = oi[oi.index <= at - pd.Timedelta(hours=24)]
    oi_24h = float(day_ago.iloc[-1]) if len(day_ago) else np.nan
    level_rank = rank(recent, oi_now)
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


# ---------------------------------------------------------------- D14b: OI build


def _max_build(oi: pd.Series) -> tuple[float, pd.Timestamp, pd.Timestamp] | None:
    """Largest OI rise from a trough to a later snapshot: (rise, trough time, peak time)."""
    if len(oi) < 2:
        return None
    rise = oi / oi.cummin() - 1
    t_end = rise.idxmax()
    t_start = oi[:t_end].idxmin()
    return float(rise.max()), t_start, t_end


def oi_build(oi: pd.Series, bars: pd.DataFrame, at: pd.Timestamp, adr14: float) -> dict:
    """D14b (owner 2026-10-15): where new positions were opened in the last
    fuel.build_window_h hours, and which side is now stuck with them.

    oi: aggregate OI (index = snapshot time, values in BTC), only snapshots known at `at`.
    The build = the largest rise from an OI trough to a later snapshot in the window.
    Strong = its size in the top (1 - build_strong_pct) of the same statistic taken at the
    previous build_ref_days daily opens. Side: price over the build window down by at least
    build_min_price_adr x ADR14 -> longs opened into the fall are trapped (fuel for a flush
    down); up by as much -> shorts trapped (fuel for a squeeze); otherwise flat. A trapped
    side whose price is already back through the build's VWAP is "freed" (long_freed /
    short_freed): the new positions are no longer underwater.
    """
    p = load_params()["fuel"]
    window = pd.Timedelta(hours=p["build_window_h"])
    found = _max_build(oi[oi.index >= at - window])
    if found is None:
        return {"ok": False}
    pct, t0, t1 = found
    ref = []
    for k in range(1, p["build_ref_days"] + 1):
        a = at - pd.Timedelta(days=k)
        r = _max_build(oi[(oi.index >= a - window) & (oi.index < a)])
        if r is not None and (oi.index < a - window).any():
            ref.append(r[0])
    rank_ = rank(pd.Series(ref), pct) if len(ref) >= 20 else np.nan
    past = bars[bars["ts"] < at]

    def close_at(t: pd.Timestamp) -> float:
        return float(past.loc[past["ts"] <= t, "close"].iloc[-1])

    seg = past[(past["ts"] >= t0) & (past["ts"] <= t1)]
    vwap = float(seg["quote_volume"].sum() / seg["volume"].sum()) if len(seg) else np.nan
    p0, p1, now = close_at(t0), close_at(t1), float(past["close"].iloc[-1])
    move = p1 - p0
    strong = bool(np.isfinite(rank_) and rank_ >= p["build_strong_pct"])
    side = None
    if strong:
        lim = p["build_min_price_adr"] * adr14
        side = "long" if move <= -lim else "short" if move >= lim else "flat"
        # owner 2026-10-15: price already back through the build's VWAP = the new positions
        # are no longer underwater, nobody is trapped any more
        if side == "long" and now >= vwap:
            side = "long_freed"
        elif side == "short" and now <= vwap:
            side = "short_freed"
    return {"ok": True, "pct": pct, "rank": rank_, "t0": t0, "t1": t1,
            "oi0": float(oi[t0]), "oi1": float(oi[t1]), "p0": p0, "p1": p1,
            "price_pct": p1 / p0 - 1, "vwap": vwap, "now": now, "strong": strong,
            "side": side, "n_ref": len(ref)}  # fmt: skip
