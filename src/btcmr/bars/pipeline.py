"""Build bars day by day from stored data, store them, and load them back.

    data/bars/perp_1m/<symbol>/date=YYYY-MM-DD/data.parquet
    data/bars/perp_1m/<symbol>/date=YYYY-MM-DD/_build.json   inputs + quality checks

Each day is built from that day's trades plus the context needed to be point-in-time
correct at midnight (previous close, the last OI snapshot of the previous day).

Quality check at build time: our bars are compared with Binance's own 1m perp klines.
Volume and close should match almost exactly; a mismatch means trades are missing.

Commands:
    uv run btcmr-bars build                       all days with trades, skip already built
    uv run btcmr-bars build --start 2022-11-01 --end 2022-11-30 --force
    uv run btcmr-bars status
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from btcmr.bars.build import (
    OI_COLUMNS,
    add_funding,
    add_liquidations,
    add_open_interest,
    add_spot,
    drop_bad_prints,
    trades_to_bars,
)
from btcmr.config import load_params
from btcmr.data.db import DEFAULT_SYMBOL, connect, dataset_files, sql_list
from btcmr.paths import BARS_DIR, CLEAN_DIR, LIVE_DIR

# Bump when the bar definition changes: older builds are then rebuilt automatically.
BUILD_VERSION = 3  # 2: bad print filter, 3: price2_volume
BAR_SET = "perp_1m"


def bars_dir(symbol: str = DEFAULT_SYMBOL, bars_root: Path = BARS_DIR) -> Path:
    return bars_root / BAR_SET / symbol


def build_day(
    day: date,
    symbol: str = DEFAULT_SYMBOL,
    clean_dir: Path = CLEAN_DIR,
    live_dir: Path = LIVE_DIR,
    oi_publish_lag_s: float | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Build one UTC day of bars. Returns (bars, build_info)."""
    data_params = load_params()["data"]
    if oi_publish_lag_s is None:
        oi_publish_lag_s = data_params["oi_publish_lag_s"]
    start = pd.Timestamp(day)
    end = start + pd.Timedelta(days=1)
    prev = day - timedelta(days=1)
    con = connect(symbol, clean_dir, live_dir)
    views = {
        r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()
    }

    def q(sql: str, params: list) -> pd.DataFrame:
        return con.execute(sql, params).df()

    trades = q(
        "SELECT ts, price, qty, is_buyer_maker FROM perp_aggtrades WHERE date = ? ORDER BY ts",
        [day],
    )
    prev_close = float("nan")
    if "perp_klines_1m" in views:
        pc = q("SELECT close FROM perp_klines_1m WHERE date = ? ORDER BY ts DESC LIMIT 1", [prev])
        if not pc.empty:
            prev_close = float(pc["close"].iloc[0])

    n_trades = len(trades)
    trades, n_bad = drop_bad_prints(
        trades, data_params["bad_print_max_dev"], data_params["bad_print_ref_trades"]
    )
    bars = trades_to_bars(trades, start, end, prev_close)
    info: dict = {
        "version": BUILD_VERSION,
        "day": day.isoformat(),
        "trades": n_trades,
        "bad_prints_removed": n_bad,
    }

    if "spot_klines_1m" in views:
        bars = add_spot(bars, q("SELECT * FROM spot_klines_1m WHERE date = ?", [day]))
    else:
        bars = bars.assign(
            spot_close=float("nan"), spot_volume=float("nan"), spot_delta=float("nan")
        )

    metrics = (
        q("SELECT * FROM perp_metrics WHERE date BETWEEN ? AND ? ORDER BY ts", [prev, day])
        if "perp_metrics" in views
        else pd.DataFrame(columns=["ts"])
    )
    if len(metrics):
        bars = add_open_interest(bars, metrics, oi_publish_lag_s)
    else:
        bars = bars.assign(oi_snapshot_ts=pd.NaT, **{c: float("nan") for c in OI_COLUMNS})

    funding = (
        q(
            "SELECT ts, funding_rate FROM perp_funding WHERE ts < ? ORDER BY ts DESC LIMIT 10",
            [end],
        )
        if "perp_funding" in views
        else pd.DataFrame()
    )
    bars = add_funding(bars, funding) if len(funding) else bars.assign(funding_rate=float("nan"))

    liqs = (
        q(
            "SELECT * FROM liquidations WHERE recv_ts >= ? AND recv_ts < ?",
            [start, end],
        )
        if "liquidations" in views
        else pd.DataFrame(columns=["recv_ts", "symbol", "exchange", "liq_side", "notional"])
    )
    sessions = (
        q("SELECT * FROM liq_sessions ORDER BY ts", [])
        if "liq_sessions" in views
        else pd.DataFrame(columns=["ts", "exchange", "event"])
    )
    bars = add_liquidations(bars, liqs, sessions, symbol=symbol)
    klines = (
        q("SELECT ts, close, volume FROM perp_klines_1m WHERE date = ?", [day])
        if "perp_klines_1m" in views
        else pd.DataFrame()
    )
    con.close()

    info.update(_quality(bars, klines))
    info["oi_publish_lag_s"] = oi_publish_lag_s
    info["liq_covered_minutes"] = int(bars["liq_covered"].sum())
    return bars, info


def _quality(bars: pd.DataFrame, klines: pd.DataFrame) -> dict:
    """Compare with Binance's own 1m klines and count empty / missing pieces."""
    q = {
        "empty_minutes": int((bars["n_trades"] == 0).sum()),
        "spot_missing_minutes": int(bars["spot_close"].isna().sum()),
        "oi_missing_minutes": int(bars["oi"].isna().sum()),
    }
    if klines.empty:
        return q | {"kline_check": "no klines"}
    m = bars.merge(klines, on="ts", suffixes=("", "_k"))
    vol_diff = (m["volume"] - m["volume_k"]).abs().sum() / max(m["volume_k"].sum(), 1e-12)
    return q | {
        "kline_volume_rel_diff": round(float(vol_diff), 6),
        "kline_close_mismatch_minutes": int(((m["close"] - m["close_k"]).abs() > 1e-6).sum()),
    }


def write_day(bars: pd.DataFrame, info: dict, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    tmp = target / "data.parquet.tmp"
    pq.write_table(pa.Table.from_pandas(bars, preserve_index=False), tmp, compression="zstd")
    os.replace(tmp, target / "data.parquet")
    (target / "_build.json").write_text(json.dumps(info, indent=2))


def is_built(target: Path) -> bool:
    info = target / "_build.json"
    return (
        (target / "data.parquet").exists()
        and info.exists()
        and json.loads(info.read_text()).get("version") == BUILD_VERSION
    )


def _build_and_write(day: date, symbol: str, force: bool) -> tuple[str, str]:
    target = bars_dir(symbol) / f"date={day.isoformat()}"
    if not force and is_built(target):
        return day.isoformat(), "skipped"
    try:
        bars, info = build_day(day, symbol)
    except Exception as exc:
        return day.isoformat(), f"fail: {type(exc).__name__}: {exc}"
    write_day(bars, info, target)
    flag = ""
    if info.get("kline_volume_rel_diff", 0) > 0.001:
        flag = f" (volume differs from klines by {info['kline_volume_rel_diff']:.2%})"
    return day.isoformat(), "built" + flag


def trade_days(symbol: str = DEFAULT_SYMBOL) -> list[date]:
    return [
        date.fromisoformat(Path(f).parent.name.removeprefix("date="))
        for f in dataset_files("perp_aggtrades", symbol)
    ]


def build_range(
    start: date | None, end: date | None, symbol: str, force: bool, workers: int
) -> None:
    from tqdm import tqdm

    days = [
        d for d in trade_days(symbol) if (start is None or d >= start) and (end is None or d <= end)
    ]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_build_and_write, d, symbol, force) for d in days]
        for fut in tqdm(futures, desc="bars", unit="day"):
            results.append(fut.result())
    counts: dict[str, int] = {}
    for day, status in results:
        key = status.split(" ")[0].rstrip(":")
        counts[key] = counts.get(key, 0) + 1
        if status not in ("built", "skipped"):
            print(f"  {day}: {status}")
    print(f"bars: {counts}")


def status(symbol: str = DEFAULT_SYMBOL) -> None:
    infos = [json.loads(p.read_text()) for p in sorted(bars_dir(symbol).glob("date=*/_build.json"))]
    if not infos:
        print("No bars built yet.")
        return
    df = pd.DataFrame(infos)
    print(f"{len(df)} days built, {df['day'].min()} .. {df['day'].max()}")
    for col in [
        "empty_minutes",
        "spot_missing_minutes",
        "oi_missing_minutes",
        "kline_volume_rel_diff",
    ]:
        if col in df:
            print(f"  {col:<28} max {df[col].max()}  (day {df.loc[df[col].idxmax(), 'day']})")
    print(f"  days with liquidation coverage: {(df['liq_covered_minutes'] > 0).sum()}")


def load_bars(
    start: str | date,
    end: str | date,
    symbol: str = DEFAULT_SYMBOL,
    bars_root: Path = BARS_DIR,
) -> pd.DataFrame:
    """Load bars for UTC days start..end (inclusive), adding `cvd` and `spot_cvd`.

    CVD is the running sum of delta from the first loaded bar: its level depends on where
    loading starts, its changes do not. Use differences, never levels.
    """
    import duckdb

    root = bars_dir(symbol, bars_root)
    days = pd.date_range(str(start), str(end), freq="D")
    files = [root / f"date={d.date().isoformat()}" / "data.parquet" for d in days]
    files = [str(f) for f in files if f.exists()]
    if not files:
        raise FileNotFoundError(f"No bars for {start}..{end}. Run: uv run btcmr-bars build")
    df = duckdb.sql(
        f"SELECT * FROM read_parquet({sql_list(files)}, hive_partitioning = false) ORDER BY ts"
    ).df()
    df["cvd"] = df["delta"].cumsum()
    df["spot_cvd"] = df["spot_delta"].fillna(0).cumsum()
    return df


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="btcmr-bars", description="Build 1m bars")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("build")
    p.add_argument("--start", type=date.fromisoformat)
    p.add_argument("--end", type=date.fromisoformat)
    p.add_argument("--symbol", default=DEFAULT_SYMBOL)
    p.add_argument("--force", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("status")
    p.add_argument("--symbol", default=DEFAULT_SYMBOL)
    args = parser.parse_args(argv)
    if args.command == "build":
        build_range(args.start, args.end, args.symbol, args.force, args.workers)
    else:
        status(args.symbol)


if __name__ == "__main__":
    main()
