"""Record live taker flow of Bybit and OKX (perp and spot), as minute rows, forever.

Why: the structure model (research_log 2026-10-23) reads CVD summed over Binance, Bybit
and OKX. The Bybit / OKX history comes from daily archive files, published only after the
day ends; this recorder supplies the same minute rows live, so the desk computes the
inputs exactly as research did (one codebase: btcmr.data.multivenue.venue_minutes reads
both).

On disk, one CSV per source per UTC day, one row per closed minute:

    data/live/flow/<source>/YYYY-MM-DD.csv   minute, buy_btc, sell_btc, buy_usd, sell_usd, n_trades

Sources: bybit_perp, bybit_spot, okx_perp (size in contracts of 0.01 BTC), okx_spot.
Connection events go to the liquidation recorder's _sessions.jsonl (exchange "flow_*").

    uv run python -m btcmr.live.flow_recorder run
    uv run python -m btcmr.live.flow_recorder install-service
"""

import argparse
import asyncio
import contextlib
import json
import logging
import signal
import sys
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler

from btcmr.live.liq_feeds import Feed
from btcmr.live.liq_recorder import run_feed
from btcmr.paths import LIVE_DIR

FLOW_DIR = LIVE_DIR / "flow"
LOG_FILE = LIVE_DIR / "logs" / "flow_recorder.log"
SERVICE_LABEL = "com.btcmr.flow-recorder"
OKX_SWAP_CT = 0.01
COLUMNS = ["minute", "buy_btc", "sell_btc", "buy_usd", "sell_usd", "n_trades"]

log = logging.getLogger("btcmr.liq")  # run_feed logs through this logger


def parse_bybit(message: str, source: str) -> list[dict]:
    m = json.loads(message)
    if not str(m.get("topic", "")).startswith("publicTrade"):
        return []
    return [{"exchange": source, "ms": int(t["T"]), "buy": t["S"] == "Buy", "btc": float(t["v"]),
             "px": float(t["p"])} for t in m.get("data", [])]  # fmt: skip


def parse_okx(message: str, source: str) -> list[dict]:
    if message == "pong":
        return []
    m = json.loads(message)
    if m.get("arg", {}).get("channel") != "trades" or "data" not in m:
        return []
    k = OKX_SWAP_CT if source == "okx_perp" else 1.0
    return [{"exchange": source, "ms": int(t["ts"]), "buy": t["side"] == "buy",
             "btc": float(t["sz"]) * k, "px": float(t["px"])} for t in m["data"]]  # fmt: skip


@dataclass(frozen=True)
class FlowFeed(Feed):
    """A trade feed: parse() returns one dict per trade (run_feed passes them to the sink)."""

    def parse(self, message: str, recv_ts: str) -> list[dict]:
        return (parse_bybit if self.exchange.startswith("bybit") else parse_okx)(
            message, self.exchange
        )


def feeds() -> list[FlowFeed]:
    bybit_sub = (json.dumps({"op": "subscribe", "args": ["publicTrade.BTCUSDT"]}),)
    bybit_ping = json.dumps({"op": "ping"})
    okx_url = "wss://ws.okx.com:8443/ws/v5/public"

    def okx_sub(inst):
        return (json.dumps({"op": "subscribe", "args": [{"channel": "trades", "instId": inst}]}),)

    return [
        FlowFeed("bybit_perp", "wss://stream.bybit.com/v5/public/linear", bybit_sub, bybit_ping, 20, 120),  # noqa: E501
        FlowFeed("bybit_spot", "wss://stream.bybit.com/v5/public/spot", bybit_sub, bybit_ping, 20, 120),  # noqa: E501
        FlowFeed("okx_perp", okx_url, okx_sub("BTC-USDT-SWAP"), "ping", 25, 120),
        FlowFeed("okx_spot", okx_url, okx_sub("BTC-USDT"), "ping", 25, 120),
    ]  # fmt: skip


class MinuteSink:
    """Sums trades per source and minute; a minute is written once it has closed."""

    def __init__(self, root=FLOW_DIR):
        self.root = root
        self.open: dict[tuple[str, int], list[float]] = {}  # (source, minute ms) -> sums

    def write(self, t: dict) -> None:
        key = (t["exchange"], t["ms"] // 60_000 * 60_000)
        s = self.open.setdefault(key, [0.0, 0.0, 0.0, 0.0, 0])
        i = 0 if t["buy"] else 1
        s[i] += t["btc"]
        s[2 + i] += t["btc"] * t["px"]
        s[4] += 1

    def flush(self, now_ms: int) -> int:
        """Write every minute that ended before the current one; returns rows written."""
        import pandas as pd

        done = sorted(k for k in self.open if k[1] + 60_000 <= now_ms - 2_000)  # 2 s grace
        for src, minute in done:
            s = self.open.pop((src, minute))
            ts = pd.Timestamp(minute, unit="ms")
            path = self.root / src / f"{ts:%Y-%m-%d}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            new = not path.exists()
            with path.open("a") as f:
                if new:
                    f.write(",".join(COLUMNS) + "\n")
                f.write(
                    f"{ts:%Y-%m-%d %H:%M:%S},{s[0]:.6f},{s[1]:.6f},{s[2]:.2f},{s[3]:.2f},{s[4]}\n"
                )
        return len(done)


async def flush_loop(sink: MinuteSink, stop: asyncio.Event) -> None:
    import time

    while not stop.is_set():
        sink.flush(int(time.time() * 1000))
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), 5)
    sink.flush(int(time.time() * 1000) + 120_000)  # shutdown: write what is open


async def run() -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    sink = MinuteSink()
    log.info("flow recorder started")
    await asyncio.gather(*[run_feed(f, sink, stop) for f in feeds()], flush_loop(sink, stop))
    log.info("flow recorder stopped")


def setup_logging() -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    h = RotatingFileHandler(LOG_FILE, maxBytes=5_000_000, backupCount=3)
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.setLevel(logging.INFO)
    log.addHandler(h)
    if sys.stderr.isatty():
        log.addHandler(logging.StreamHandler())


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="flow_recorder")
    p.add_argument("command", choices=["run", "install-service", "uninstall-service"])
    a = p.parse_args(argv)
    from btcmr.live import desk  # local: desk imports a lot

    if a.command == "run":
        setup_logging()
        asyncio.run(run())
    elif a.command == "install-service":
        desk.install_service(
            SERVICE_LABEL, ["python", "-m", "btcmr.live.flow_recorder", "run"], "flow_recorder"
        )
    else:
        desk.uninstall_service(SERVICE_LABEL)


if __name__ == "__main__":
    main()
