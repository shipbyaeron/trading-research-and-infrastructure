"""Multi-venue history (owner 2026-10-23): trade flow of Bybit and OKX (perp and spot),
Binance futures book depth, Bybit open interest. Raw files are streamed, aggregated to
1-minute rows in UTC and deleted; only the minute aggregates are kept:

    data/multivenue/<source>/<YYYY-MM-DD or file>.parquet

    trades sources  minute, buy_btc, sell_btc, buy_usd, sell_usd, n_trades
    binance_depth   minute, bid_1..bid_5 / ask_1..ask_5 = USD notional within -k% / +k%
                    (last snapshot of the minute)
    bybit_oi        ts (5m), oi_btc

Sources checked 2026-10-23: public.bybit.com (perp from 2020-03, spot daily from
2022-11-10), static.okx.com trade archives (daily files cut at 16:00 UTC, i.e. UTC+8 days;
the swap size is in contracts of 0.01 BTC), data.binance.vision bookDepth (from
2023-01-01), Bybit v5 open-interest API (5m, back to 2022).

    uv run python -m btcmr.data.multivenue 2022-01-01 2026-10-21
"""

import gzip
import io
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, date, datetime, timedelta

import httpx
import numpy as np
import pandas as pd

from btcmr.paths import DATA_DIR

OUT = DATA_DIR / "multivenue"
OKX_SWAP_CT = 0.01  # BTC per BTC-USDT-SWAP contract
SOURCES = {
    "bybit_perp": lambda d: f"https://public.bybit.com/trading/BTCUSDT/BTCUSDT{d:%Y-%m-%d}.csv.gz",
    "bybit_spot": lambda d: f"https://public.bybit.com/spot/BTCUSDT/BTCUSDT_{d:%Y-%m-%d}.csv.gz",
    "okx_perp": lambda d: ("https://static.okx.com/cdn/okex/traderecords/trades/daily/"
                           f"{d:%Y%m%d}/BTC-USDT-SWAP-trades-{d:%Y-%m-%d}.zip"),
    "okx_spot": lambda d: ("https://static.okx.com/cdn/okex/traderecords/trades/daily/"
                           f"{d:%Y%m%d}/BTC-USDT-trades-{d:%Y-%m-%d}.zip"),
    "binance_depth": lambda d: ("https://data.binance.vision/data/futures/um/daily/bookDepth/"
                                f"BTCUSDT/BTCUSDT-bookDepth-{d:%Y-%m-%d}.zip"),
}  # fmt: skip
FIRST = {"bybit_spot": date(2022, 11, 10), "binance_depth": date(2023, 1, 1)}


def _get(client: httpx.Client, url: str, tries: int = 4) -> bytes | None:
    for k in range(tries):
        try:
            r = client.get(url)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.content
        except httpx.HTTPError:
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"download failed: {url}")


def _trades_to_minutes(ts_ms: np.ndarray, side_buy: np.ndarray, btc: np.ndarray, px: np.ndarray):
    minute = pd.to_datetime(ts_ms // 60_000 * 60_000, unit="ms")
    usd = btc * px
    df = pd.DataFrame({"minute": minute, "buy_btc": np.where(side_buy, btc, 0.0),
                       "sell_btc": np.where(side_buy, 0.0, btc), "buy_usd": np.where(side_buy, usd, 0.0),  # noqa: E501
                       "sell_usd": np.where(side_buy, 0.0, usd), "n_trades": 1})  # fmt: skip
    return df.groupby("minute", as_index=False).sum()


def parse(source: str, raw: bytes) -> pd.DataFrame:
    if source == "bybit_perp":
        t = pd.read_csv(
            io.BytesIO(gzip.decompress(raw)), usecols=["timestamp", "side", "size", "price"]
        )
        return _trades_to_minutes((t["timestamp"].to_numpy() * 1000).astype(np.int64),
                                  (t["side"] == "Buy").to_numpy(), t["size"].to_numpy(float),
                                  t["price"].to_numpy(float))  # fmt: skip
    if source == "bybit_spot":
        t = pd.read_csv(
            io.BytesIO(gzip.decompress(raw)), usecols=["timestamp", "price", "volume", "side"]
        )
        return _trades_to_minutes(t["timestamp"].to_numpy(np.int64), (t["side"] == "buy").to_numpy(),  # noqa: E501
                                  t["volume"].to_numpy(float), t["price"].to_numpy(float))  # fmt: skip  # noqa: E501
    if source in ("okx_perp", "okx_spot"):
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            t = pd.read_csv(z.open(z.namelist()[0]), usecols=["side", "price", "size", "created_time"],  # noqa: E501
                            encoding_errors="replace")  # fmt: skip
        size = t["size"].to_numpy(float) * (OKX_SWAP_CT if source == "okx_perp" else 1.0)
        return _trades_to_minutes(t["created_time"].to_numpy(np.int64), (t["side"] == "buy").to_numpy(),  # noqa: E501
                                  size, t["price"].to_numpy(float))  # fmt: skip
    if source == "binance_depth":
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            t = pd.read_csv(z.open(z.namelist()[0]))
        t["minute"] = pd.to_datetime(t["timestamp"]).dt.floor("1min")
        t = t.sort_values("timestamp").groupby(["minute", "percentage"], as_index=False).last()
        w = t.pivot(index="minute", columns="percentage", values="notional")
        w.columns = [f"bid_{-int(p)}" if p < 0 else f"ask_{int(p)}" for p in w.columns]
        return w.reset_index()
    raise ValueError(source)


def one(client: httpx.Client, source: str, d: date) -> str:
    path = OUT / source / f"{d:%Y-%m-%d}.parquet"
    if path.exists():
        return "skip"
    raw = _get(client, SOURCES[source](d))
    if raw is None:
        return "missing"
    df = parse(source, raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return "ok"


def bybit_oi(start: date, end: date, client: httpx.Client) -> int:
    """5m open interest from the Bybit v5 API, walked backwards in 200-row pages."""
    path = OUT / "bybit_oi" / "oi_5m.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    t_end = int(datetime(end.year, end.month, end.day, tzinfo=UTC).timestamp() * 1000) + 86_400_000
    t_start = int(datetime(start.year, start.month, start.day, tzinfo=UTC).timestamp() * 1000)
    rows = []
    while t_end > t_start:
        r = client.get("https://api.bybit.com/v5/market/open-interest",
                       params={"category": "linear", "symbol": "BTCUSDT", "intervalTime": "5min",
                               "endTime": t_end, "limit": 200})  # fmt: skip
        lst = r.json().get("result", {}).get("list", [])
        if not lst:
            break
        rows += lst
        t_end = min(int(x["timestamp"]) for x in lst) - 1
        time.sleep(0.12)
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["timestamp"].astype(np.int64), unit="ms")
    df["oi_btc"] = df["openInterest"].astype(float)
    df = df[["ts", "oi_btc"]].drop_duplicates("ts").sort_values("ts")
    df = df[df["ts"] >= pd.Timestamp(start)]
    if path.exists():  # merge: a short top-up never truncates the stored history
        df = (
            pd.concat([pd.read_parquet(path), df])
            .drop_duplicates("ts", keep="last")
            .sort_values("ts")
        )
    df.to_parquet(path)
    return len(df)


def run(start: date, end: date, workers: int = 4) -> None:
    client = httpx.Client(timeout=120, follow_redirects=True)
    days = [start + timedelta(days=k) for k in range((end - start).days + 1)]
    jobs = [(s, d) for s in SOURCES for d in days if d >= FIRST.get(s, start)]
    done = {"ok": 0, "skip": 0, "missing": 0, "error": 0}
    with ThreadPoolExecutor(workers) as ex:
        fut = {ex.submit(one, client, s, d): (s, d) for s, d in jobs}
        for k, f in enumerate(as_completed(fut), 1):
            try:
                done[f.result()] += 1
            except Exception as e:  # noqa: BLE001
                done["error"] += 1
                print("error", fut[f], e, flush=True)
            if k % 200 == 0:
                print(f"{k}/{len(jobs)}", done, flush=True)
    print("trades/depth done", done, flush=True)
    print("bybit OI rows", bybit_oi(start, end, client), flush=True)


LIVE_FLOW = DATA_DIR / "live" / "flow"  # minute rows written by btcmr.live.flow_recorder


def venue_minutes(source: str, start: pd.Timestamp | None = None,
                  end: pd.Timestamp | None = None) -> pd.DataFrame:  # fmt: skip
    """Minute buy / sell flow of one source (bybit_perp, bybit_spot, okx_perp, okx_spot),
    indexed by minute (UTC): the daily archive files where they exist, the live recorder's
    rows for the minutes the archive does not cover yet (today, yesterday before the files
    are published). The same rows feed research and the live desk."""
    cols = ["minute", "buy_btc", "sell_btc"]
    parts = []
    for f in sorted((OUT / source).glob("*.parquet")):
        d = pd.Timestamp(f.stem)
        if (start is None or d >= start.floor("D") - pd.Timedelta(days=1)) and (
            end is None or d <= end
        ):
            parts.append(pd.read_parquet(f, columns=cols))
    hist = pd.concat(parts) if parts else pd.DataFrame(columns=cols)
    live_parts = [pd.read_csv(f, usecols=cols, parse_dates=["minute"])
                  for f in sorted((LIVE_FLOW / source).glob("*.csv"))
                  if (start is None or pd.Timestamp(f.stem) >= start.floor("D")) and
                  (end is None or pd.Timestamp(f.stem) <= end)]  # fmt: skip
    if live_parts:
        live = pd.concat(live_parts)
        last = hist["minute"].max() if len(hist) else pd.Timestamp("1970-01-01")
        hist = pd.concat([hist, live[live["minute"] > last]])
    df = hist.drop_duplicates("minute").set_index("minute").sort_index()
    if start is not None:
        df = df[df.index >= start]
    if end is not None:
        df = df[df.index < end]
    return df


def bybit_oi_series() -> pd.Series:
    """Bybit OI (BTC) at 5m: the downloaded history plus the desk's live REST store."""
    from btcmr.live import oi_venues  # local: the live package imports data modules

    p = OUT / "bybit_oi" / "oi_5m.parquet"
    hist = pd.read_parquet(p).set_index("ts")["oi_btc"] if p.exists() else pd.Series(dtype=float)
    live = oi_venues.read_store("bybit")
    # the live store halves Bybit's figure (oi_venues.fetch_bybit); the history does not:
    # undo the halving so both are on the history's scale (research used it)
    live = live.set_index("ts")["oi"].astype(float) * 2 if len(live) else pd.Series(dtype=float)
    s = pd.concat([hist, live[live.index > (hist.index.max() if len(hist) else live.index.min())]])
    return s[~s.index.duplicated()].sort_index()


if __name__ == "__main__":
    run(date.fromisoformat(sys.argv[1]), date.fromisoformat(sys.argv[2]))
