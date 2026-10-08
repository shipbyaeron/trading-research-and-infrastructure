"""Build 1-minute bars: the single table every feature is computed from.

One row per minute. `ts` is the bar OPEN time; the row describes [ts, ts + 1 min) and is
fully known at `ts + 1 min` (the bar close). Every column obeys that rule: nothing in a row
uses information published after its bar closed. This is what makes features built on top
of bars safe by construction.

Columns
    perp (from aggTrades)   open high low close volume quote_volume price2_volume
                            buy_volume sell_volume delta n_trades max_trade_qty
    spot (from 1m klines)   spot_close spot_volume spot_delta
    open interest (5m)      oi oi_value oi_snapshot_ts + long/short ratio columns,
                            as of the latest snapshot PUBLISHED before the bar closed
    funding                 funding_rate: last settled rate
    liquidations (BTCUSDT)  liq_long_usd liq_short_usd liq_long_n liq_short_n liq_covered

Conventions
    quote_volume = sum(price * qty) and price2_volume = sum(price^2 * qty) over the bar's
    trades: running sums of these give the exact trade-weighted VWAP and its variance
    (sigma^2 = sum(p^2 q) / sum(q) - VWAP^2), with no approximation from bar prices.
    volume in BTC. delta = taker buy volume - taker sell volume (BTC). A minute with no
    trades has volume 0 and open = high = low = close = previous close.
    liq_* are NaN wherever the recorder was not connected to every exchange for the whole
    minute (liq_covered = False), so "no data" is never mistaken for "no liquidations".
    CVD is not stored: `load_bars` adds it as a running sum of delta over the loaded range.
    Its level is arbitrary; only its changes mean anything.

The pure functions below take DataFrames and return DataFrames, so the live system can
call exactly the same code on streaming data (core principle 1).
"""

import numpy as np
import pandas as pd

ONE_MIN = pd.Timedelta(minutes=1)

OI_COLUMNS = [
    "oi",
    "oi_value",
    "top_trader_ls_account_ratio",
    "top_trader_ls_position_ratio",
    "global_ls_account_ratio",
    "taker_buy_sell_vol_ratio",
]
LIQ_COLUMNS = ["liq_long_usd", "liq_short_usd", "liq_long_n", "liq_short_n"]


def minute_grid(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Bar open times in [start, end)."""
    return pd.date_range(start, end, freq="1min", inclusive="left", name="ts").astype(
        "datetime64[us]"
    )


def drop_bad_prints(
    trades: pd.DataFrame, max_dev: float, ref_trades: int
) -> tuple[pd.DataFrame, int]:
    """Remove off-market prints (exchange glitches) before building bars.

    A trade is dropped if its price is more than `max_dev` (fraction) away from the median
    price of the `ref_trades` trades BEFORE it. Only past trades are used, so the same
    filter can run live, trade by trade, and cannot leak the future.

    Returns (clean trades, number dropped).
    """
    ref = trades["price"].shift(1).rolling(ref_trades, min_periods=1).median()
    bad = (trades["price"] / ref - 1).abs() > max_dev
    return trades[~bad], int(bad.sum())


def trades_to_bars(
    trades: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    prev_close: float = np.nan,
) -> pd.DataFrame:
    """Aggregate aggTrades into 1-minute bars covering [start, end).

    Args:
        trades: columns ts, price, qty, is_buyer_maker (as stored by the data layer).
        start, end: bar grid; every minute appears even if it had no trades.
        prev_close: last price before `start`, used to fill leading empty minutes.
            Never filled from a later trade, which would leak the future.
    """
    t = trades[(trades["ts"] >= start) & (trades["ts"] < end)]
    minute = t["ts"].dt.floor("min")
    taker_buy = ~t["is_buyer_maker"]
    frame = pd.DataFrame(
        {
            "minute": minute,
            "price": t["price"],
            "qty": t["qty"],
            "quote": t["price"] * t["qty"],
            "price2_qty": t["price"] * t["price"] * t["qty"],
            "buy_qty": t["qty"].where(taker_buy, 0.0),
        }
    )
    g = frame.groupby("minute", sort=True)
    bars = pd.DataFrame(
        {
            "open": g["price"].first(),
            "high": g["price"].max(),
            "low": g["price"].min(),
            "close": g["price"].last(),
            "volume": g["qty"].sum(),
            "quote_volume": g["quote"].sum(),
            "price2_volume": g["price2_qty"].sum(),
            "buy_volume": g["buy_qty"].sum(),
            "n_trades": g.size(),
            "max_trade_qty": g["qty"].max(),
        }
    )
    bars = bars.reindex(minute_grid(start, end))
    bars.index.name = "ts"

    for col in ["volume", "quote_volume", "price2_volume", "buy_volume", "max_trade_qty"]:
        bars[col] = bars[col].fillna(0.0)
    bars["n_trades"] = bars["n_trades"].fillna(0).astype("int64")
    # Empty minutes take the previous close (prev_close if the first minutes are empty).
    bars["close"] = bars["close"].ffill().fillna(prev_close)
    for col in ["open", "high", "low"]:
        bars[col] = bars[col].fillna(bars["close"])
    bars["sell_volume"] = bars["volume"] - bars["buy_volume"]
    bars["delta"] = bars["buy_volume"] - bars["sell_volume"]
    cols = ["open", "high", "low", "close", "volume", "quote_volume", "price2_volume", "buy_volume",
            "sell_volume", "delta", "n_trades", "max_trade_qty"]  # fmt: skip
    return bars[cols].reset_index()


def add_spot(bars: pd.DataFrame, spot_klines: pd.DataFrame) -> pd.DataFrame:
    """Join spot 1m klines (same bar labelling: ts = open time)."""
    spot = pd.DataFrame(
        {
            "ts": spot_klines["ts"],
            "spot_close": spot_klines["close"],
            "spot_volume": spot_klines["volume"],
            "spot_delta": 2 * spot_klines["taker_buy_volume"] - spot_klines["volume"],
        }
    )
    return bars.merge(spot, on="ts", how="left")


def add_open_interest(
    bars: pd.DataFrame, metrics: pd.DataFrame, publish_lag_s: float
) -> pd.DataFrame:
    """Attach the latest OI snapshot that was PUBLISHED before each bar closed.

    A snapshot stamped T is assumed known at T + publish_lag_s. A bar opening at ts
    closes at ts + 1 min, so it may use snapshots with T + lag <= ts + 1 min.
    `oi_snapshot_ts` keeps the snapshot time so staleness can be measured.
    """
    # Snapshots without an OI value are skipped: bars keep the last valid snapshot.
    snaps = metrics.dropna(subset=["oi"])[["ts", *OI_COLUMNS]].drop_duplicates("ts")
    snaps = snaps.sort_values("ts")
    snaps = snaps.rename(columns={"ts": "oi_snapshot_ts"})
    snaps["known_at"] = snaps["oi_snapshot_ts"] + pd.Timedelta(seconds=publish_lag_s)
    left = bars.assign(bar_close=bars["ts"] + ONE_MIN).sort_values("bar_close")
    out = pd.merge_asof(left, snaps, left_on="bar_close", right_on="known_at", direction="backward")
    return out.drop(columns=["bar_close", "known_at"])


def add_funding(bars: pd.DataFrame, funding: pd.DataFrame) -> pd.DataFrame:
    """Attach the last funding rate settled at or before each bar's close."""
    f = (
        funding[["ts", "funding_rate"]]
        .rename(columns={"ts": "funding_ts"})
        .sort_values("funding_ts")
    )
    left = bars.assign(bar_close=bars["ts"] + ONE_MIN)
    out = pd.merge_asof(left, f, left_on="bar_close", right_on="funding_ts", direction="backward")
    return out.drop(columns=["bar_close", "funding_ts"])


def connected_intervals(sessions: pd.DataFrame, now: pd.Timestamp) -> dict[str, list[tuple]]:
    """Per exchange, the [start, end) intervals during which the recorder was connected.

    `sessions` has columns ts, exchange, event (connected | disconnected | stale).
    An interval still open at the end of the log is closed at `now`.
    """
    out: dict[str, list[tuple]] = {}
    for exchange, ev in sessions.sort_values("ts").groupby("exchange"):
        intervals, opened = [], None
        for ts, event in zip(ev["ts"], ev["event"], strict=True):
            if event == "connected":
                opened = opened if opened is not None else ts
            elif opened is not None:
                intervals.append((opened, ts))
                opened = None
        if opened is not None:
            intervals.append((opened, now))
        out[exchange] = intervals
    return out


def add_liquidations(
    bars: pd.DataFrame,
    liqs: pd.DataFrame,
    sessions: pd.DataFrame,
    exchanges: tuple[str, ...] = ("binance", "bybit"),
    symbol: str = "BTCUSDT",
) -> pd.DataFrame:
    """Sum recorded liquidations per bar, by the side of the liquidated position.

    Bucketed by `recv_ts` (when we received it), which is when it became known.
    Bars where any exchange was not connected for the whole minute get NaN.
    """
    out = bars.copy()
    covered = np.zeros(len(out), dtype=bool)
    if not sessions.empty:
        now = max(sessions["ts"].max(), out["ts"].max() + ONE_MIN)
        intervals = connected_intervals(sessions, now)
        covered[:] = True
        for ex in exchanges:
            ex_cov = np.zeros(len(out), dtype=bool)
            for s, e in intervals.get(ex, []):
                ex_cov |= ((out["ts"] >= s) & (out["ts"] + ONE_MIN <= e)).to_numpy()
            covered &= ex_cov
    out["liq_covered"] = covered

    sym = liqs[(liqs["symbol"] == symbol) & liqs["exchange"].isin(exchanges)]
    if sym.empty:
        agg = pd.DataFrame(0.0, index=out["ts"], columns=LIQ_COLUMNS)
    else:
        b = sym.assign(ts=sym["recv_ts"].dt.floor("min"))
        agg = (
            b.pivot_table(
                index="ts", columns="liq_side", values="notional", aggfunc=["sum", "count"]
            )
            .reindex(out["ts"])
            .fillna(0.0)
        )
        agg.columns = [f"liq_{side}_{'usd' if how == 'sum' else 'n'}" for how, side in agg.columns]
        agg = agg.reindex(columns=LIQ_COLUMNS, fill_value=0.0)
    for col in LIQ_COLUMNS:
        out[col] = np.where(covered, agg[col].to_numpy(), np.nan)
    return out
