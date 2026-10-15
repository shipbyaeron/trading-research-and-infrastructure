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

Added 2026-10-15 (owner: aggregate OI across venues, live/oi_venues.py): OKX, Bitget,
Hyperliquid and Deribit, polled once a minute, because these venues publish no OI history.
`oi` is in BTC as each venue reports it (Deribit: USD / mark price). That each is one
side like Binance is NOT yet verified: check before they join the aggregate.
"""

import asyncio
import contextlib
import logging

import httpx

from btcmr.live.liq_feeds import now_utc_iso, utc_iso

BINANCE_OI_URL = "https://fapi.binance.com/fapi/v1/openInterest"
BYBIT_TICKER_URL = "https://api.bybit.com/v5/market/tickers"
POLL_EVERY_S = 5
SLOW_EVERY_S = 60  # venues without OI history: recorded once a minute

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


def _record(exchange: str, ts_ms: int | None, oi: float, raw: dict, recv_ts: str) -> dict:
    ts = utc_iso(int(ts_ms)) if ts_ms else recv_ts
    return {"ts": ts, "recv_ts": recv_ts, "exchange": exchange, "symbol": "BTC", "oi": oi,
            "raw": raw}  # fmt: skip


def parse_okx_oi(payload: dict, recv_ts: str) -> dict:
    d = payload["data"][0]
    return _record("okx", int(d["ts"]), float(d["oiCcy"]), d, recv_ts)


def parse_bitget_oi(payload: dict, recv_ts: str) -> dict:
    d = payload["data"]
    return _record("bitget", int(d["ts"]), float(d["openInterestList"][0]["size"]), d, recv_ts)


def parse_hyperliquid_oi(payload: list, recv_ts: str) -> dict:
    names = [a["name"] for a in payload[0]["universe"]]
    ctx = payload[1][names.index("BTC")]
    raw = {"openInterest": ctx["openInterest"], "markPx": ctx["markPx"]}
    return _record("hyperliquid", None, float(ctx["openInterest"]), raw, recv_ts)


def parse_deribit_oi(payload: dict, recv_ts: str) -> dict:
    d = payload["result"][0]
    raw = {"open_interest_usd": d["open_interest"], "mark_price": d["mark_price"]}
    oi_btc = float(d["open_interest"]) / float(d["mark_price"])
    return _record("deribit", int(d["creation_timestamp"]), oi_btc, raw, recv_ts)


SLOW = [  # (method, url, params or json body, parser)
    ("GET", "https://www.okx.com/api/v5/public/open-interest",
     {"instType": "SWAP", "instId": "BTC-USDT-SWAP"}, parse_okx_oi),
    ("GET", "https://api.bitget.com/api/v2/mix/market/open-interest",
     {"symbol": "BTCUSDT", "productType": "usdt-futures"}, parse_bitget_oi),
    ("POST", "https://api.hyperliquid.xyz/info", {"type": "metaAndAssetCtxs"},
     parse_hyperliquid_oi),
    ("GET", "https://www.deribit.com/api/v2/public/get_book_summary_by_instrument",
     {"instrument_name": "BTC-PERPETUAL"}, parse_deribit_oi),
]  # fmt: skip


async def _poll_slow(client: httpx.AsyncClient, method: str, url: str, args: dict, parse, sink):
    try:
        if method == "POST":
            r = await client.post(url, json=args)
        else:
            r = await client.get(url, params=args)
        r.raise_for_status()
        sink.write(parse(r.json(), now_utc_iso()))
    except Exception as exc:  # a failed poll is a one-minute gap, never a crash
        log.warning("OI poll failed (%s): %s", url, exc)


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
        tick = 0
        while not stop.is_set():
            if tick % (SLOW_EVERY_S // POLL_EVERY_S) == 0:
                await asyncio.gather(*(_poll_slow(client, *v, sink) for v in SLOW))
            tick += 1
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
