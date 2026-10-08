"""Tests for the live liquidation recorder. No network."""

import asyncio
import gzip
import json
import os
import time

import pytest

from btcmr.data.db import query
from btcmr.live import liq_recorder as rec
from btcmr.live.liq_feeds import Feed, parse_binance, parse_bybit

# Shapes copied from real messages captured on 2026-10-08.
BINANCE_MSG = json.dumps(
    {
        "e": "forceOrder",
        "E": 1791449204213,
        "o": {
            "s": "BTCUSDT",
            "S": "SELL",
            "o": "LIMIT",
            "f": "IOC",
            "q": "0.5",
            "p": "60000",
            "ap": "60100.5",
            "X": "FILLED",
            "l": "0.5",
            "z": "0.5",
            "T": 1791449203211,
            "ps": "BTCUSDT",
            "st": 1,
        },
    }
)
BYBIT_MSG = json.dumps(
    {
        "topic": "allLiquidation.BTCUSDT",
        "type": "snapshot",
        "ts": 1791449204000,
        "data": [
            {"T": 1791449203500, "s": "BTCUSDT", "S": "Buy", "v": "0.2", "p": "60000"},
            {"T": 1791449203600, "s": "BTCUSDT", "S": "Sell", "v": "1.0", "p": "61000"},
        ],
    }
)
RECV = "2026-10-08T08:46:44.000"


def test_binance_sell_order_is_a_long_liquidation():
    [r] = parse_binance(BINANCE_MSG, RECV)
    assert r["liq_side"] == "long"
    assert r["qty"] == 0.5 and r["price"] == 60100.5
    assert r["notional"] == pytest.approx(30050.25)
    assert r["ts"] == "2026-10-08T08:46:43.211"


def test_bybit_buy_side_is_a_long_liquidation():
    rows = parse_bybit(BYBIT_MSG, RECV)
    assert [r["liq_side"] for r in rows] == ["long", "short"]
    assert rows[1]["notional"] == 61000.0


def test_non_data_messages_are_ignored():
    assert parse_bybit('{"success":true,"op":"subscribe"}', RECV) == []
    assert parse_bybit('{"op":"pong"}', RECV) == []


def test_sink_writes_one_file_per_exchange_per_day(tmp_path):
    sink = rec.JsonlSink(tmp_path)
    for r in parse_binance(BINANCE_MSG, RECV) + parse_bybit(BYBIT_MSG, RECV):
        sink.write(r)
    assert len((tmp_path / "binance" / "2026-10-08.jsonl").read_text().splitlines()) == 1
    assert len((tmp_path / "bybit" / "2026-10-08.jsonl").read_text().splitlines()) == 2


def test_compress_only_past_days(tmp_path):
    old = tmp_path / "binance" / "2020-01-01.jsonl"
    old.parent.mkdir()
    old.write_text('{"a":1}\n')
    os.utime(old, (time.time() - 3600, time.time() - 3600))
    today = tmp_path / "binance" / f"{rec.datetime.now(rec.UTC):%Y-%m-%d}.jsonl"
    today.write_text('{"a":2}\n')

    assert rec.compress_closed_days(tmp_path) == 1
    assert not old.exists() and today.exists()
    with gzip.open(old.with_suffix(".jsonl.gz")) as f:
        assert f.read() == b'{"a":1}\n'


def test_backup_copies_changes_and_replaces_compressed_days(tmp_path):
    src, drive = tmp_path / "liquidations", tmp_path / "drive"
    f = src / "binance" / "2020-01-01.jsonl"
    f.parent.mkdir(parents=True)
    f.write_text('{"a":1}\n')
    assert rec.backup(src, drive) == 1
    assert rec.backup(src, drive) == 0  # unchanged -> nothing copied

    os.utime(f, (time.time() - 3600, time.time() - 3600))
    rec.compress_closed_days(src)
    assert rec.backup(src, drive) == 1
    backed = drive / "btcmr-backup" / "liquidations" / "binance"
    assert sorted(p.name for p in backed.iterdir()) == ["2020-01-01.jsonl.gz"]


def test_liquidations_view_reads_plain_and_gzipped_days(tmp_path):
    live = tmp_path / "live"
    sink = rec.JsonlSink(live / "liquidations")
    for r in parse_bybit(BYBIT_MSG, RECV):
        sink.write(r)
    for r in parse_binance(BINANCE_MSG, "2026-10-07T23:59:59.000"):
        sink.write(r)
    day = live / "liquidations" / "binance" / "2026-10-07.jsonl"
    os.utime(day, (time.time() - 3600, time.time() - 3600))
    rec.compress_closed_days(live / "liquidations")

    df = query(
        "SELECT exchange, liq_side, sum(notional) AS usd FROM liquidations "
        "GROUP BY ALL ORDER BY ALL",
        clean_dir=tmp_path / "clean",
        live_dir=live,
    )
    assert df.values.tolist() == [
        ["binance", "long", pytest.approx(30050.25)],
        ["bybit", "long", 12000.0],
        ["bybit", "short", 61000.0],
    ]


def test_stop_is_immediate_even_when_feed_is_silent(tmp_path, monkeypatch):
    """A quiet market must not delay shutdown until the next message."""

    class SilentSocket:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def send(self, msg):
            pass

        async def recv(self):
            await asyncio.sleep(3600)

    monkeypatch.setattr(rec.websockets, "connect", lambda *a, **k: SilentSocket())
    monkeypatch.setattr(rec, "SESSIONS_FILE", tmp_path / "_sessions.jsonl")
    feed = Feed(exchange="binance", url="ws://x", stale_after_s=3600)

    async def scenario():
        stop = asyncio.Event()
        task = asyncio.create_task(rec.run_feed(feed, rec.JsonlSink(tmp_path), stop))
        await asyncio.sleep(0.1)
        stop.set()
        await asyncio.wait_for(task, timeout=2)

    asyncio.run(scenario())


def test_tests_never_touch_real_sessions_file(tmp_path, monkeypatch):
    """Regression: a default argument once bound the real path at import time."""
    target = tmp_path / "s.jsonl"
    monkeypatch.setattr(rec, "SESSIONS_FILE", target)
    rec.log_session("connected", "binance")
    assert target.exists()


def test_oi_parsers_use_one_side_oi():
    from btcmr.live.oi_poller import parse_binance_oi, parse_bybit_oi

    b = parse_binance_oi(
        {"symbol": "BTCUSDT", "openInterest": "96375.675", "time": 1791458435167}, RECV
    )
    assert b["oi"] == 96375.675 and b["exchange"] == "binance"
    y = parse_bybit_oi(
        {
            "time": 1791458435000,
            "result": {
                "list": [
                    {
                        "symbol": "BTCUSDT",
                        "openInterest": "57843.446",
                        "singleOpenInterest": "28921.723",
                        "markPrice": "82393.4",
                    }
                ]
            },
        },
        RECV,
    )
    assert y["oi"] == 28921.723  # one side, comparable to Binance


def test_oi_live_view(tmp_path):
    from btcmr.live.oi_poller import parse_binance_oi

    sink = rec.JsonlSink(tmp_path / "live" / "oi")
    for i in range(3):
        sink.write(
            parse_binance_oi(
                {
                    "symbol": "BTCUSDT",
                    "openInterest": str(100 + i),
                    "time": 1791458435000 + i * 5000,
                },
                RECV,
            )
        )
    df = query(
        "SELECT avg(oi) AS m FROM oi_live", clean_dir=tmp_path / "c", live_dir=tmp_path / "live"
    )
    assert df["m"].iloc[0] == 101.0
