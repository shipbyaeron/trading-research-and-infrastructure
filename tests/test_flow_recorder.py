"""Flow recorder: exchange messages to minute rows; the shared reader prefers the archive."""

import json

import pandas as pd

from btcmr.live.flow_recorder import MinuteSink, parse_bybit, parse_okx


def test_parsers_side_and_size():
    b = parse_bybit(json.dumps({"topic": "publicTrade.BTCUSDT", "data": [
        {"T": 1_700_000_000_000, "S": "Sell", "v": "0.5", "p": "80000"}]}), "bybit_perp")  # fmt: skip  # noqa: E501
    assert b == [
        {"exchange": "bybit_perp", "ms": 1_700_000_000_000, "buy": False, "btc": 0.5, "px": 80000.0}
    ]
    o = parse_okx(json.dumps({"arg": {"channel": "trades"}, "data": [
        {"ts": "1700000000000", "side": "buy", "sz": "3", "px": "80000"}]}), "okx_perp")  # fmt: skip  # noqa: E501
    assert o[0]["btc"] == 0.03 and o[0]["buy"]  # swap size in contracts of 0.01 BTC
    assert parse_okx("pong", "okx_spot") == [] and parse_bybit('{"op":"pong"}', "bybit_spot") == []


def test_sink_writes_closed_minutes_only(tmp_path):
    s = MinuteSink(tmp_path)
    m0 = 1_700_000_040_000 // 60_000 * 60_000
    s.write({"exchange": "okx_spot", "ms": m0 + 1000, "buy": True, "btc": 1.0, "px": 100.0})
    s.write({"exchange": "okx_spot", "ms": m0 + 2000, "buy": False, "btc": 2.0, "px": 100.0})
    assert s.flush(m0 + 30_000) == 0  # minute still open
    assert s.flush(m0 + 63_000) == 1
    f = next((tmp_path / "okx_spot").glob("*.csv"))
    row = pd.read_csv(f).iloc[0]
    assert (row.buy_btc, row.sell_btc, row.n_trades) == (1.0, 2.0, 2)
