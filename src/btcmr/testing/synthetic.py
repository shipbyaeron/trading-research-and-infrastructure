"""Synthetic 1-minute bars with the same columns as real ones, for fast unit tests.

Real bars are best for checking that a feature makes sense; synthetic bars are best for
tests: they need no downloaded data, run in milliseconds, and are identical on every
machine. Prices follow a random walk, OI changes every 5 minutes, delta is noisy.
"""

import numpy as np
import pandas as pd


def synthetic_bars(days: int = 2, start: str = "2024-01-01", seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = days * 1440
    ts = pd.date_range(start, periods=n, freq="1min").astype("datetime64[us]")
    log_ret = rng.normal(0, 0.0008, n)
    close = 40_000 * np.exp(np.cumsum(log_ret))
    open_ = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(0, 0.0005, n)) * close
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    volume = rng.gamma(2.0, 60.0, n)
    buy_share = np.clip(0.5 + 40 * log_ret + rng.normal(0, 0.08, n), 0.02, 0.98)
    buy = volume * buy_share
    oi_steps = np.repeat(rng.normal(0, 0.002, n // 5 + 1), 5)[:n]
    oi = 100_000 * np.exp(np.cumsum(oi_steps) / 5)
    bars = pd.DataFrame(
        {
            "ts": ts,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "quote_volume": volume * close,
            "price2_volume": volume * close * close,
            "buy_volume": buy,
            "sell_volume": volume - buy,
            "delta": 2 * buy - volume,
            "n_trades": rng.poisson(800, n),
            "max_trade_qty": volume * rng.uniform(0.01, 0.2, n),
            "spot_close": close * (1 + rng.normal(0, 0.0001, n)),
            "spot_volume": volume * 0.3,
            "spot_delta": (2 * buy - volume) * 0.3 + rng.normal(0, 5, n),
            "oi": oi,
            "oi_value": oi * close,
            "funding_rate": 0.0001,
            "liq_covered": True,
            "liq_long_usd": rng.exponential(5_000, n) * (log_ret < -0.0015),
            "liq_short_usd": rng.exponential(5_000, n) * (log_ret > 0.0015),
        }
    )
    # OI snapshots every 5 minutes, each known 3 minutes after its timestamp
    bars["oi_snapshot_ts"] = (bars["ts"] - pd.Timedelta(minutes=3)).dt.floor("5min")
    bars["cvd"] = bars["delta"].cumsum()
    bars["spot_cvd"] = bars["spot_delta"].cumsum()
    return bars
