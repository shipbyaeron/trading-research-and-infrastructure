"""Fill the days Binance has not published yet, from its public REST API.

data.binance.vision publishes a day's files the next afternoon (Vietnam time), but the
morning report runs at 07:05. This module rebuilds provisional 1m bars for the missing
days from REST klines (perp and spot) and 5m OI history, in the same shape as stored bars,
so every feature function runs on them unchanged (core principle 1).

Differences from stored bars, all small: price2_volume is approximated from 1m klines
(sigma a little low), max_trade_qty / long-short ratios / funding / liquidations are empty,
and no bad-print filter is applied.
"""

import httpx
import numpy as np
import pandas as pd

from btcmr.bars.build import OI_COLUMNS, add_open_interest
from btcmr.config import load_params

FUT_KLINES = "https://fapi.binance.com/fapi/v1/klines"
SPOT_KLINES = "https://api.binance.com/api/v3/klines"
OI_HIST = "https://fapi.binance.com/futures/data/openInterestHist"


def _klines(client: httpx.Client, url: str, symbol: str, start: pd.Timestamp,
            end: pd.Timestamp) -> pd.DataFrame:  # fmt: skip
    rows, t, end_ms = [], int(start.timestamp() * 1000), int(end.timestamp() * 1000)
    while t < end_ms:
        page = client.get(url, params={"symbol": symbol, "interval": "1m", "startTime": t,
                                       "endTime": end_ms - 1, "limit": 1000}).json()  # fmt: skip
        if not page:
            break
        rows += page
        t = page[-1][0] + 60_000
    cols = ["ts", "open", "high", "low", "close", "volume", "close_ts", "quote_volume",
            "n_trades", "taker_buy_volume", "taker_buy_quote"]  # fmt: skip
    df = pd.DataFrame([r[:11] for r in rows], columns=cols).astype(float)
    df["ts"] = pd.to_datetime(df["ts"], unit="ms").astype("datetime64[us]")
    return df[df["ts"] < end]


def _open_interest(client: httpx.Client, symbol: str, start: pd.Timestamp,
                   end: pd.Timestamp) -> pd.DataFrame:  # fmt: skip
    rows, t, end_ms = [], int(start.timestamp() * 1000), int(end.timestamp() * 1000)
    while t < end_ms:
        page = client.get(OI_HIST, params={"symbol": symbol, "period": "5m", "startTime": t,
                                           "endTime": end_ms, "limit": 500}).json()  # fmt: skip
        if not page:
            break
        rows += page
        t = int(page[-1]["timestamp"]) + 300_000
    df = pd.DataFrame(rows)
    # The REST history labels each value 5 minutes LATER than the official metrics files
    # (REST 12:10 == metrics 12:05, checked 2026-10-12). Relabel to the files' convention
    # so live OI reads line up with research.
    stamp = pd.to_datetime(df["timestamp"].astype("int64"), unit="ms") - pd.Timedelta(minutes=5)
    out = pd.DataFrame({"ts": stamp,
                        "oi": df["sumOpenInterest"].astype(float),
                        "oi_value": df["sumOpenInterestValue"].astype(float)})  # fmt: skip
    out["ts"] = out["ts"].astype("datetime64[us]")
    for col in OI_COLUMNS[2:]:
        out[col] = np.nan
    return out.drop_duplicates("ts")


def provisional_bars(
    start: pd.Timestamp, end: pd.Timestamp, symbol: str = "BTCUSDT"
) -> pd.DataFrame:
    """1m bars for [start, end) rebuilt from REST, same columns as stored bars."""
    with httpx.Client(timeout=30) as client:
        fut = _klines(client, FUT_KLINES, symbol, start, end)
        spot = _klines(client, SPOT_KLINES, symbol, start, end)
        oi = _open_interest(client, symbol, start - pd.Timedelta(hours=1), end)
    vwap1 = (fut["quote_volume"] / fut["volume"]).where(fut["volume"] > 0, fut["close"])
    bars = pd.DataFrame({
        "ts": fut["ts"], "open": fut["open"], "high": fut["high"], "low": fut["low"],
        "close": fut["close"], "volume": fut["volume"], "quote_volume": fut["quote_volume"],
        "price2_volume": fut["volume"] * vwap1**2,
        "buy_volume": fut["taker_buy_volume"],
        "sell_volume": fut["volume"] - fut["taker_buy_volume"],
        "delta": 2 * fut["taker_buy_volume"] - fut["volume"],
        "n_trades": fut["n_trades"].astype("int64"), "max_trade_qty": np.nan,
    })  # fmt: skip
    sp = pd.DataFrame({"ts": spot["ts"], "spot_close": spot["close"], "spot_volume": spot["volume"],
                       "spot_delta": 2 * spot["taker_buy_volume"] - spot["volume"]})  # fmt: skip
    bars = bars.merge(sp, on="ts", how="left")
    bars = add_open_interest(bars, oi, load_params()["data"]["oi_publish_lag_s"])
    bars["funding_rate"] = np.nan
    bars["liq_covered"] = False
    for col in ("liq_long_usd", "liq_short_usd", "liq_long_n", "liq_short_n"):
        bars[col] = np.nan
    return bars
