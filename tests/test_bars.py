"""Tests for the 1-minute bar builder. No network, no downloaded data needed."""

import numpy as np
import pandas as pd
import pytest

from btcmr.bars.build import (
    add_liquidations,
    add_open_interest,
    connected_intervals,
    drop_bad_prints,
    trades_to_bars,
)
from btcmr.bars.pipeline import build_day, load_bars, write_day
from btcmr.data.store import write_partition

T0 = pd.Timestamp("2024-03-05")


def trades(rows):
    """rows: (seconds after T0, price, qty, taker_side 'buy'|'sell')"""
    return pd.DataFrame(
        {
            "ts": [T0 + pd.Timedelta(seconds=s) for s, *_ in rows],
            "price": [p for _, p, _, _ in rows],
            "qty": [q for _, _, q, _ in rows],
            "is_buyer_maker": [side == "sell" for *_, side in rows],
        }
    ).astype({"ts": "datetime64[us]"})


def test_ohlc_volume_and_delta_sign():
    t = trades(
        [(1, 100, 1.0, "buy"), (20, 105, 2.0, "sell"), (40, 95, 0.5, "sell"), (59, 101, 1.0, "buy")]
    )
    b = trades_to_bars(t, T0, T0 + pd.Timedelta(minutes=1))
    r = b.iloc[0]
    assert (r.open, r.high, r.low, r.close) == (100, 105, 95, 101)
    assert r.volume == 4.5 and r.buy_volume == 2.0 and r.sell_volume == 2.5
    assert r.delta == -0.5  # taker buys 2.0 - taker sells 2.5
    assert r.n_trades == 4 and r.max_trade_qty == 2.0
    assert r.quote_volume == pytest.approx(100 * 1 + 105 * 2 + 95 * 0.5 + 101 * 1)
    assert r.price2_volume == pytest.approx(100**2 * 1 + 105**2 * 2 + 95**2 * 0.5 + 101**2 * 1)


def test_empty_minutes_use_previous_close_never_a_later_price():
    t = trades([(150, 110, 1.0, "buy")])  # only trade is in minute 2
    b = trades_to_bars(t, T0, T0 + pd.Timedelta(minutes=4), prev_close=100)
    assert b["close"].tolist() == [100, 100, 110, 110]
    assert b["open"].tolist() == [100, 100, 110, 110]
    assert b["volume"].tolist() == [0, 0, 1, 0]
    assert len(b) == 4


def test_oi_snapshot_used_only_after_publication_lag():
    bars = trades_to_bars(trades([]), T0, T0 + pd.Timedelta(minutes=10), prev_close=1)
    metrics = pd.DataFrame(
        {
            "ts": [T0 - pd.Timedelta(minutes=5), T0, T0 + pd.Timedelta(minutes=5)],
            "oi": [1.0, 2.0, 3.0],
        }
    ).astype({"ts": "datetime64[us]"})
    for c in ["oi_value", "top_trader_ls_account_ratio", "top_trader_ls_position_ratio",
              "global_ls_account_ratio", "taker_buy_sell_vol_ratio"]:  # fmt: skip
        metrics[c] = np.nan
    out = add_open_interest(bars, metrics, publish_lag_s=180)
    # Snapshot T0 is known at 00:03, i.e. from the bar opening 00:02 (closes 00:03).
    assert out["oi"].tolist() == [1, 1, 2, 2, 2, 2, 2, 3, 3, 3]

    # A snapshot with no value is skipped: bars keep the previous valid one.
    gap = metrics.copy()
    gap.loc[1, "oi"] = np.nan
    assert add_open_interest(bars, gap, publish_lag_s=180)["oi"].tolist()[:7] == [1] * 7

    # Changing a future snapshot must not change any earlier bar.
    metrics.loc[2, "oi"] = 999.0
    out2 = add_open_interest(bars, metrics, publish_lag_s=180)
    assert out2["oi"].iloc[:7].tolist() == out["oi"].iloc[:7].tolist()


def test_connected_intervals_close_on_disconnect_and_stay_open_at_end():
    ev = pd.DataFrame(
        {
            "ts": pd.to_datetime(["2024-03-05 00:00", "2024-03-05 00:10", "2024-03-05 00:12"]),
            "exchange": ["bybit"] * 3,
            "event": ["connected", "disconnected", "connected"],
        }
    )
    now = pd.Timestamp("2024-03-05 01:00")
    assert connected_intervals(ev, now)["bybit"] == [
        (pd.Timestamp("2024-03-05 00:00"), pd.Timestamp("2024-03-05 00:10")),
        (pd.Timestamp("2024-03-05 00:12"), now),
    ]


def test_liquidations_are_nan_when_not_recording():
    bars = trades_to_bars(trades([]), T0, T0 + pd.Timedelta(minutes=4), prev_close=1)
    sessions = pd.DataFrame(
        {
            "ts": [T0 + pd.Timedelta(minutes=1)] * 2 + [T0 + pd.Timedelta(minutes=3)],
            "exchange": ["binance", "bybit", "bybit"],
            "event": ["connected", "connected", "disconnected"],
        }
    )
    liqs = pd.DataFrame(
        {
            "recv_ts": [T0 + pd.Timedelta(seconds=s) for s in (30, 70, 80, 130)],
            "symbol": "BTCUSDT",
            "exchange": ["bybit", "binance", "bybit", "bybit"],
            "liq_side": ["long", "long", "short", "long"],
            "notional": [1_000.0, 2_000.0, 500.0, 300.0],
        }
    )
    out = add_liquidations(bars, liqs, sessions)
    assert out["liq_covered"].tolist() == [False, True, True, False]
    assert np.isnan(out["liq_long_usd"].iloc[0])  # recorder off: unknown, not zero
    assert out["liq_long_usd"].iloc[1] == 2_000.0 and out["liq_short_usd"].iloc[1] == 500.0
    assert out["liq_long_usd"].iloc[2] == 300.0 and out["liq_long_n"].iloc[2] == 1


def test_build_day_end_to_end(tmp_path):
    """Store fake inputs the way the data layer does, then build and reload a day."""
    clean, live, bars_root = tmp_path / "clean", tmp_path / "live", tmp_path / "bars"
    day = T0.date()

    def store(name, d, df):
        write_partition(df, clean / name / "BTCUSDT" / f"date={d}")

    t = trades([(s, 100 + (s % 7), 0.1, "buy" if s % 3 else "sell") for s in range(0, 86_400, 30)])
    store("perp_aggtrades", day, t.assign(agg_trade_id=np.arange(len(t))))
    minutes = pd.date_range(T0, periods=1440, freq="1min").astype("datetime64[us]")
    kl = pd.DataFrame({"ts": minutes, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
                       "volume": 0.2, "quote_volume": 20.0, "n_trades": 2,
                       "taker_buy_volume": 0.15, "taker_buy_quote_volume": 15.0})  # fmt: skip
    store("spot_klines_1m", day, kl)
    store(
        "perp_klines_1m",
        (T0 - pd.Timedelta(days=1)).date(),
        kl.assign(ts=kl.ts - pd.Timedelta(days=1), close=99.5),
    )
    snaps = pd.date_range(T0 - pd.Timedelta(days=1), periods=2 * 288, freq="5min").astype(
        "datetime64[us]"
    )
    m = pd.DataFrame({"ts": snaps, "oi": np.arange(len(snaps), dtype=float), "oi_value": 1.0,
                      "top_trader_ls_account_ratio": 1.0, "top_trader_ls_position_ratio": 1.0,
                      "global_ls_account_ratio": 1.0, "taker_buy_sell_vol_ratio": 1.0})  # fmt: skip
    store("perp_metrics", (T0 - pd.Timedelta(days=1)).date(), m[m.ts < T0])
    store("perp_metrics", day, m[m.ts >= T0])

    bars, info = build_day(day, clean_dir=clean, live_dir=live, oi_publish_lag_s=180)
    assert len(bars) == 1440
    assert info["empty_minutes"] == 0 and info["oi_missing_minutes"] == 0
    assert bars["spot_delta"].iloc[0] == pytest.approx(0.1)  # 2*0.15 - 0.2
    assert bars["oi_snapshot_ts"].iloc[0] == T0 - pd.Timedelta(minutes=5)  # yesterday's last
    assert not bars["liq_covered"].any() and bars["liq_long_usd"].isna().all()

    write_day(bars, info, bars_root / "perp_1m" / "BTCUSDT" / f"date={day}")
    loaded = load_bars(day, day, bars_root=bars_root)
    assert loaded["cvd"].iloc[-1] == pytest.approx(bars["delta"].sum())


def test_bad_prints_are_dropped_but_fast_real_moves_kept():
    rows = [(i, 100.0, 1.0, "buy") for i in range(50)]
    rows += [(50, 148.0, 0.001, "buy")]  # glitch: +48% on a tiny size
    rows += [(51 + i, 100.0 + 0.05 * i, 2.0, "buy") for i in range(40)]  # real 2% grind up
    rows += [(91, 70.0, 0.001, "sell")]  # glitch down
    clean, n = drop_bad_prints(trades(rows), max_dev=0.03, ref_trades=200)
    assert n == 2
    assert clean["price"].max() == pytest.approx(101.95)


def test_bad_print_filter_only_looks_back():
    rows = [(i, 100.0 + (i % 3), 1.0, "buy") for i in range(300)]
    t = trades(rows)
    base, _ = drop_bad_prints(t, 0.03, 200)
    future_changed = t.copy()
    future_changed.loc[200:, "price"] = 500.0  # wild future prices
    after, _ = drop_bad_prints(future_changed, 0.03, 200)
    assert after[after.index < 200].equals(base[base.index < 200])
