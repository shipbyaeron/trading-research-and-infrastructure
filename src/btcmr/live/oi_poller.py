"""Record real-time open interest every few seconds (Binance and Bybit, BTCUSDT).

Why: historical OI exists only as 5-minute snapshots published ~3 minutes late, so every
OI read in research lags a fast flush by 3-8 minutes (definitions.md D7), while the owner
sees OI almost live. Recording our own high-frequency OI from now on lets the D7 reads be
re-tested at the speed they are actually traded.

Records (one JSON line each, same storage and backup as liquidations):
    ts        exchange timestamp of the value (naive UTC ISO)
    recv_ts   when we received it
    exchange  "binance" | "bybit"
    symbol    "BTCUSDT"
    oi        open interest in BTC, ONE side (comparable across exchanges)
    raw       the exchange fields we used
Bybit reports `openInterest` as both sides added up; its `singleOpenInterest` is the
one-side figure comparable to Binance, so that is what `oi` holds.
"""

import asyncio
import contextlib
import logging

import httpx

from btcmr.live.liq_feeds import now_utc_iso, utc_iso

BINANCE_OI_URL = "https://fapi.binance.com/fapi/v1/openInterest"
BYBIT_TICKER_URL = "https://api.bybit.com/v5/market/tickers"
POLL_EVERY_S = 5

log = logging.getLogger("btcmr.liq")


def parse_binance_oi(payload: dict, recv_ts: str) -> dict:
    return {
        "ts": utc_iso(int(payload["time"])),
        "recv_ts": recv_ts,
        "exchange": "binance",
        "symbol": payload["symbol"],
        "oi": float(payload["openInterest"]),
        "raw": payload,
    }


def parse_bybit_oi(payload: dict, recv_ts: str) -> dict:
    t = payload["result"]["list"][0]
    return {
        "ts": utc_iso(int(payload["time"])),
        "recv_ts": recv_ts,
        "exchange": "bybit",
        "symbol": t["symbol"],
        "oi": float(t["singleOpenInterest"]),
        "raw": {
            "openInterest": t["openInterest"],
            "singleOpenInterest": t["singleOpenInterest"],
            "markPrice": t["markPrice"],
        },
    }


async def _poll_one(client: httpx.AsyncClient, url: str, params: dict, parse, sink) -> None:
    try:
        r = await client.get(url, params=params)
        r.raise_for_status()
        sink.write(parse(r.json(), now_utc_iso()))
    except Exception as exc:  # one failed poll is a 5 s gap, never a crash
        log.warning("OI poll failed (%s): %s", url, exc)


async def poll_oi(sink, stop: asyncio.Event, symbol: str = "BTCUSDT") -> None:
    """Poll both exchanges every POLL_EVERY_S seconds until `stop` is set."""
    async with httpx.AsyncClient(timeout=4) as client:
        while not stop.is_set():
            await asyncio.gather(
                _poll_one(client, BINANCE_OI_URL, {"symbol": symbol}, parse_binance_oi, sink),
                _poll_one(
                    client,
                    BYBIT_TICKER_URL,
                    {"category": "linear", "symbol": symbol},
                    parse_bybit_oi,
                    sink,
                ),
            )
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), POLL_EVERY_S)
