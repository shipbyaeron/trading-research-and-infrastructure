"""Exchange liquidation feeds: where to connect and how to read each message.

Every message is turned into the same record shape, so research code never needs to know
which exchange a liquidation came from:

    ts           exchange event time (naive UTC string, ISO format, ms precision)
    recv_ts      when our machine received it (naive UTC); recv_ts - ts = feed latency
    exchange     "binance" | "bybit"
    symbol       e.g. "BTCUSDT"
    liq_side     side of the POSITION that was liquidated: "long" or "short"
                 (a long liquidation is a forced market SELL)
    price        Binance: average fill price. Bybit: bankruptcy price.
    qty          size in base coin (BTC for BTCUSDT)
    notional     price * qty, in USDT
    raw          the original message item, kept so we can re-parse if a rule was wrong

Coverage caveats (important for research):
- Binance pushes at most ONE liquidation per symbol per second (the latest). In a
  cascade most liquidations are not shown. Treat Binance as a lower bound.
- Bybit `allLiquidation` pushes all liquidations, batched every 500 ms.
"""

import json
from dataclasses import dataclass
from datetime import UTC, datetime

# Binance moved futures websockets to routed URLs. The legacy /ws/ route still accepts
# connections but delivers nothing, so the route below matters.
BINANCE_URL = "wss://fstream.binance.com/market/ws/!forceOrder@arr"
BYBIT_URL = "wss://stream.bybit.com/v5/public/linear"


def utc_iso(ms: int) -> str:
    """Epoch milliseconds -> naive UTC ISO string with millisecond precision."""
    return (
        datetime.fromtimestamp(ms / 1000, UTC)
        .replace(tzinfo=None)
        .isoformat(timespec="milliseconds")
    )


def now_utc_iso() -> str:
    return datetime.now(UTC).replace(tzinfo=None).isoformat(timespec="milliseconds")


def _record(exchange, symbol, liq_side, price, qty, ts_ms, raw, recv_ts) -> dict:
    return {
        "ts": utc_iso(ts_ms),
        "recv_ts": recv_ts,
        "exchange": exchange,
        "symbol": symbol,
        "liq_side": liq_side,
        "price": price,
        "qty": qty,
        "notional": price * qty,
        "raw": raw,
    }


@dataclass(frozen=True)
class Feed:
    """How to talk to one exchange.

    stale_after_s: if nothing at all arrives for this long, the connection is assumed dead
    (silently broken connections do happen) and is re-opened.
    ping_message: application-level ping some exchanges require to keep the socket open.
    """

    exchange: str
    url: str
    subscribe: tuple[str, ...] = ()
    ping_message: str | None = None
    ping_every_s: float = 20
    stale_after_s: float = 300

    def parse(self, message: str, recv_ts: str) -> list[dict]:
        return PARSERS[self.exchange](message, recv_ts)


def parse_binance(message: str, recv_ts: str) -> list[dict]:
    """Binance forceOrder. `S` is the liquidation ORDER side: SELL closes a long."""
    msg = json.loads(message)
    if msg.get("e") != "forceOrder":
        return []
    o = msg["o"]
    qty = float(o["z"])  # filled quantity
    if qty <= 0:
        return []
    return [
        _record(
            "binance",
            o["s"],
            "long" if o["S"] == "SELL" else "short",
            float(o["ap"]),
            qty,
            o["T"],
            o,
            recv_ts,
        )
    ]


def parse_bybit(message: str, recv_ts: str) -> list[dict]:
    """Bybit allLiquidation. `S` is the POSITION side: Buy means a long was liquidated."""
    msg = json.loads(message)
    if not str(msg.get("topic", "")).startswith("allLiquidation."):
        return []  # subscription acks, pongs
    return [
        _record(
            "bybit",
            d["s"],
            "long" if d["S"] == "Buy" else "short",
            float(d["p"]),
            float(d["v"]),
            d["T"],
            d,
            recv_ts,
        )
        for d in msg.get("data", [])
    ]


PARSERS = {"binance": parse_binance, "bybit": parse_bybit}


def default_feeds(bybit_symbols: tuple[str, ...] = ("BTCUSDT",)) -> list[Feed]:
    """Binance: every symbol (also acts as a liveness signal). Bybit: chosen symbols."""
    return [
        Feed(exchange="binance", url=BINANCE_URL, stale_after_s=300),
        Feed(
            exchange="bybit",
            url=BYBIT_URL,
            subscribe=(
                json.dumps(
                    {"op": "subscribe", "args": [f"allLiquidation.{s}" for s in bybit_symbols]}
                ),
            ),
            ping_message=json.dumps({"op": "ping"}),
            stale_after_s=90,  # pongs arrive every 20 s, so 90 s of silence = dead
        ),
    ]
