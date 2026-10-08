"""Record live liquidations and real-time open interest, forever.

Why record ourselves: historical liquidation data is not free, historical OI is only 5m
snapshots published late, and every day not recorded is lost for good. This process runs
in the background 24/7 and builds our own history.

On disk (one JSON object per line, appended as messages arrive, so a crash loses nothing):

    data/live/liquidations/<exchange>/YYYY-MM-DD.jsonl   records (date = UTC receive date)
    data/live/liquidations/<exchange>/YYYY-MM-DD.jsonl.gz  past days, compressed ~10x
    data/live/liquidations/_sessions.jsonl               connect / disconnect / stale events
    data/live/oi/<exchange>/YYYY-MM-DD.jsonl(.gz)        OI every 5 s (see oi_poller.py)
    data/live/logs/liq_recorder.log                      human-readable log

Gaps: we only know a liquidation did not happen if we were connected at the time.
`_sessions.jsonl` is the record of when we were connected; research code must use it
to tell "no liquidations" apart from "not recording".

Backup: every 15 minutes, new or changed files are copied to Google Drive
(~/Library/CloudStorage/GoogleDrive-*/My Drive/btcmr-backup/), which syncs them.

Commands:
    uv run btcmr-liq run              run in the foreground (Ctrl+C to stop)
    uv run btcmr-liq install-service  run in the background via launchd, restart on crash/reboot
    uv run btcmr-liq uninstall-service
    uv run btcmr-liq status           what was recorded today and recent connection events
"""

import argparse
import asyncio
import contextlib
import gzip
import json
import logging
import shutil
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

import websockets

from btcmr.live.liq_feeds import Feed, default_feeds, now_utc_iso
from btcmr.live.oi_poller import poll_oi
from btcmr.paths import LIVE_DIR, PROJECT_ROOT

LIQ_DIR = LIVE_DIR / "liquidations"
OI_DIR = LIVE_DIR / "oi"
RECORDED_DIRS = (LIQ_DIR, OI_DIR)
SESSIONS_FILE = LIQ_DIR / "_sessions.jsonl"
LOG_FILE = LIVE_DIR / "logs" / "liq_recorder.log"
BACKUP_SUBDIR = Path("btcmr-backup")
BACKUP_EVERY_S = 15 * 60
SERVICE_LABEL = "com.btcmr.liq-recorder"
PLIST_PATH = Path.home() / "Library" / "LaunchAgents" / f"{SERVICE_LABEL}.plist"

log = logging.getLogger("btcmr.liq")


# ---------------------------------------------------------------- storage


class JsonlSink:
    """Appends records to one file per exchange per UTC day."""

    def __init__(self, root: Path = LIQ_DIR):
        self.root = root

    def write(self, record: dict) -> None:
        path = self.root / record["exchange"] / f"{record['recv_ts'][:10]}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(json.dumps(record, separators=(",", ":")) + "\n")


def log_session(event: str, exchange: str, detail: str = "", path: Path | None = None) -> None:
    """Append a connection event: connected | disconnected | stale."""
    path = path or SESSIONS_FILE  # looked up at call time, so tests can redirect it
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"ts": now_utc_iso(), "exchange": exchange, "event": event, "detail": detail}
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


# ---------------------------------------------------------------- backup


def find_google_drive() -> Path | None:
    """The 'My Drive' folder of Google Drive for desktop, if installed and signed in."""
    cloud = Path.home() / "Library" / "CloudStorage"
    candidates = sorted(cloud.glob("GoogleDrive-*/My Drive")) if cloud.exists() else []
    return candidates[0] if candidates else None


def compress_closed_days(src: Path = LIQ_DIR) -> int:
    """Gzip every daily file from a past UTC day. Returns the number of files compressed.

    Today's file stays plain text because it is still being appended to. A file must also
    be untouched for 5 minutes, so a write that started just before midnight can finish.
    """
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    n = 0
    for f in src.glob("*/????-??-??.jsonl"):
        if f.stem >= today or time.time() - f.stat().st_mtime < 300:
            continue
        gz = f.with_suffix(".jsonl.gz")
        with f.open("rb") as fin, gzip.open(gz, "wb") as fout:
            shutil.copyfileobj(fin, fout)
        f.unlink()
        n += 1
    return n


def backup(src: Path = LIQ_DIR, drive: Path | None = None) -> int:
    """Copy new or changed files from src into the Drive backup folder. Returns files copied.

    Files only ever grow (append) or get compressed, so a size change is enough to detect
    an update. When a day is compressed, its plain-text copy on Drive is removed.
    """
    drive = drive or find_google_drive()
    if drive is None or not src.exists():
        return 0
    dest_root = drive / BACKUP_SUBDIR / src.name
    copied = 0
    for f in [*src.rglob("*.jsonl"), *src.rglob("*.jsonl.gz")]:
        dest = dest_root / f.relative_to(src)
        if dest.exists() and dest.stat().st_size == f.stat().st_size:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dest)
        copied += 1
        if f.name.endswith(".gz"):
            dest.with_suffix("").unlink(missing_ok=True)  # drop the old uncompressed copy
    return copied


async def backup_loop(stop: asyncio.Event) -> None:
    warned = False
    while not stop.is_set():
        try:
            n = 0
            for d in RECORDED_DIRS:
                await asyncio.to_thread(compress_closed_days, d)
                n += await asyncio.to_thread(backup, d)
            if find_google_drive() is None and not warned:
                log.warning("Google Drive folder not found; backup skipped until it appears")
                warned = True
            elif n:
                log.info("backup: copied %d file(s) to Google Drive", n)
        except Exception:
            log.exception("backup failed")
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), BACKUP_EVERY_S)


# ---------------------------------------------------------------- feeds


async def _pinger(ws, feed: Feed) -> None:
    while True:
        await asyncio.sleep(feed.ping_every_s)
        await ws.send(feed.ping_message)


async def run_feed(feed: Feed, sink: JsonlSink, stop: asyncio.Event) -> None:
    """Keep one exchange connection alive forever, reconnecting with backoff."""
    backoff = 1
    while not stop.is_set():
        try:
            async with websockets.connect(
                feed.url, open_timeout=15, close_timeout=2, max_size=2**22
            ) as ws:
                for msg in feed.subscribe:
                    await ws.send(msg)
                log_session("connected", feed.exchange)
                log.info("%s connected", feed.exchange)
                backoff = 1
                pinger = asyncio.create_task(_pinger(ws, feed)) if feed.ping_message else None
                stopper = asyncio.create_task(stop.wait())
                try:
                    while not stop.is_set():
                        # Wait for a message OR a stop request, whichever comes first,
                        # so shutdown is immediate even when the market is quiet.
                        recv = asyncio.ensure_future(ws.recv())
                        done, _ = await asyncio.wait(
                            {recv, stopper},
                            timeout=feed.stale_after_s,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if recv not in done:
                            recv.cancel()
                            if stopper in done:
                                break
                            log_session("stale", feed.exchange, f"silent {feed.stale_after_s}s")
                            log.warning(
                                "%s silent for %ss, reconnecting", feed.exchange, feed.stale_after_s
                            )
                            break
                        for record in feed.parse(recv.result(), now_utc_iso()):
                            sink.write(record)
                finally:
                    stopper.cancel()
                    if pinger:
                        pinger.cancel()
            if not stop.is_set():
                log_session("disconnected", feed.exchange, "reconnect after stale")
        except Exception as exc:
            log_session("disconnected", feed.exchange, f"{type(exc).__name__}: {exc}")
            log.warning("%s disconnected: %s; retry in %ss", feed.exchange, exc, backoff)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), backoff)
            backoff = min(backoff * 2, 60)
    log_session("disconnected", feed.exchange, "shutdown")


async def run(feeds: list[Feed] | None = None) -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    sink = JsonlSink()
    tasks = [run_feed(f, sink, stop) for f in feeds or default_feeds()]
    tasks.append(poll_oi(JsonlSink(OI_DIR), stop))
    log.info("liquidation recorder started")
    await asyncio.gather(*tasks, backup_loop(stop))
    for d in RECORDED_DIRS:  # final backup on shutdown
        await asyncio.to_thread(backup, d)
    log.info("liquidation recorder stopped")


def setup_logging() -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = RotatingFileHandler(LOG_FILE, maxBytes=5_000_000, backupCount=5)
    file_handler.setFormatter(fmt)
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    log.setLevel(logging.INFO)
    log.addHandler(file_handler)
    if sys.stderr.isatty():  # interactive run; under launchd the file log is enough
        log.addHandler(console)


# ---------------------------------------------------------------- launchd service


def plist_xml(uv_path: str) -> str:
    """launchd job: start at login, restart if it dies, keep the Mac awake on AC power."""
    args = [
        "/usr/bin/caffeinate",
        "-s",
        uv_path,
        "run",
        "--project",
        str(PROJECT_ROOT),
        "btcmr-liq",
        "run",
    ]
    arg_xml = "\n".join(f"        <string>{a}</string>" for a in args)
    out = LIVE_DIR / "logs" / "launchd.out.log"
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key><string>{SERVICE_LABEL}</string>
    <key>ProgramArguments</key>
    <array>
{arg_xml}
    </array>
    <key>WorkingDirectory</key><string>{PROJECT_ROOT}</string>
    <key>RunAtLoad</key><true/>
    <key>KeepAlive</key><true/>
    <key>ThrottleInterval</key><integer>30</integer>
    <key>StandardOutPath</key><string>{out}</string>
    <key>StandardErrorPath</key><string>{out}</string>
</dict>
</plist>
"""


def install_service() -> None:
    uv_path = shutil.which("uv")
    if uv_path is None:
        raise SystemExit("uv not found on PATH")
    (LIVE_DIR / "logs").mkdir(parents=True, exist_ok=True)
    PLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    PLIST_PATH.write_text(plist_xml(uv_path))
    target = f"gui/{subprocess.check_output(['id', '-u'], text=True).strip()}"
    subprocess.run(["launchctl", "bootout", target, str(PLIST_PATH)], capture_output=True)
    subprocess.run(["launchctl", "bootstrap", target, str(PLIST_PATH)], check=True)
    print(f"Installed and started {SERVICE_LABEL}. Log: {LOG_FILE}")


def uninstall_service() -> None:
    target = f"gui/{subprocess.check_output(['id', '-u'], text=True).strip()}"
    subprocess.run(["launchctl", "bootout", target, str(PLIST_PATH)], capture_output=True)
    PLIST_PATH.unlink(missing_ok=True)
    print(f"Stopped and removed {SERVICE_LABEL}.")


# ---------------------------------------------------------------- status


def status() -> None:
    from collections import Counter

    print(f"Service installed: {PLIST_PATH.exists()}")
    drive = find_google_drive()
    print(f"Google Drive: {drive / BACKUP_SUBDIR if drive else 'NOT FOUND (no backup)'}")
    for ex_dir in sorted(p for p in LIQ_DIR.glob("*") if p.is_dir()):
        files = sorted(ex_dir.glob("????-??-??.jsonl"))
        if not files:
            continue
        rows = [json.loads(line) for line in files[-1].read_text().splitlines()]
        btc = [r for r in rows if r["symbol"] == "BTCUSDT"]
        sides = Counter(r["liq_side"] for r in btc)
        usd = sum(r["notional"] for r in btc)
        print(
            f"  {ex_dir.name:<8} {files[-1].stem}: {len(rows)} records "
            f"({len(btc)} BTCUSDT, ${usd:,.0f}; long={sides['long']} short={sides['short']})"
            f", last at {rows[-1]['recv_ts'] if rows else '-'}"
        )
    print("Open interest (every 5 s):")
    for ex_dir in sorted(p for p in OI_DIR.glob("*") if p.is_dir()):
        files = sorted(ex_dir.glob("????-??-??.jsonl"))
        if not files:
            continue
        rows = [json.loads(line) for line in files[-1].read_text().splitlines()]
        if rows:
            print(
                f"  {ex_dir.name:<8} {files[-1].stem}: {len(rows)} samples, "
                f"last {rows[-1]['oi']:,.1f} BTC at {rows[-1]['recv_ts']}"
            )
    if SESSIONS_FILE.exists():
        print("Recent connection events:")
        for line in SESSIONS_FILE.read_text().splitlines()[-8:]:
            e = json.loads(line)
            print(f"  {e['ts']} {e['exchange']:<8} {e['event']:<12} {e['detail']}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="btcmr-liq", description="Live liquidation recorder")
    parser.add_argument(
        "command", choices=["run", "install-service", "uninstall-service", "status"]
    )
    args = parser.parse_args(argv)
    if args.command == "run":
        setup_logging()
        asyncio.run(run())
    elif args.command == "install-service":
        install_service()
    elif args.command == "uninstall-service":
        uninstall_service()
    else:
        status()


if __name__ == "__main__":
    main()
