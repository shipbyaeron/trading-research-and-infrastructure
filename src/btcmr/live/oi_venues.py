"""Open interest across venues, 5-minute snapshots in BTC, ONE side (Phase 6, D14b).

Why: the report's OI reads used Binance USDT-M only, while the owner reads an aggregate on
MMT. Owner decision 2026-10-15: the aggregate ("core") is every venue with a full 60-day
history; venues that only give the current value are recorded from now on and join the
core once they have 60 days.

    venue           source                                         history
    binance         official metrics files + REST (relabelled)     years
    bybit           REST /v5/market/open-interest (both sides / 2) 60+ days
    okx, bitget,    recorded by the liquidation recorder's poller   from 2026-10-15
    hyperliquid,    (live/oi_poller.py), one value a minute
    deribit

Binance COIN-M is left out: its metrics files and its REST history disagree by a factor
of 4 (checked 2026-10-15). Units: all one side, in BTC (Bybit reports both sides added up;
it is halved, checked against the recorded singleOpenInterest).

Snapshot at T = the value at T, known at T + data.oi_publish_lag_s (same rule as D7).

    uv run python -m btcmr.live.oi_venues update     # backfill / extend the stored history
"""

import argparse
import gzip
import json
import logging

import httpx
import pandas as pd

from btcmr.config import load_params
from btcmr.live.rest_fill import _open_interest
from btcmr.paths import CLEAN_DIR, LIVE_DIR

STORE_DIR = CLEAN_DIR / "oi_venues"
CORE = ["binance", "bybit"]  # venues in the aggregate (60-day history available)
RECORDED = ["okx", "bitget", "hyperliquid", "deribit"]
HISTORY_DAYS = 62
STEP = pd.Timedelta(minutes=5)
log = logging.getLogger("btcmr.desk")


# ---------------------------------------------------------------- fetchers


def fetch_bybit(start: pd.Timestamp, end: pd.Timestamp, client: httpx.Client) -> pd.DataFrame:
    """Bybit USDT perp OI at 5m. The API reports both sides added up: halved."""
    rows, t = [], start
    while t < end:
        t_end = min(t + 199 * STEP, end)
        page = client.get("https://api.bybit.com/v5/market/open-interest", params={
            "category": "linear", "symbol": "BTCUSDT", "intervalTime": "5min",
            "startTime": int(t.tz_localize("UTC").timestamp() * 1000),
            "endTime": int(t_end.tz_localize("UTC").timestamp() * 1000), "limit": 200,
        }).json()["result"]["list"]  # fmt: skip
        rows += page
        t = t_end + STEP
    if not rows:
        return pd.DataFrame(columns=["ts", "oi"])
    df = pd.DataFrame({"ts": pd.to_datetime([int(r["timestamp"]) for r in rows], unit="ms"),
                       "oi": [float(r["openInterest"]) / 2 for r in rows]})  # fmt: skip
    return df.drop_duplicates("ts").sort_values("ts")


def fetch_binance(start: pd.Timestamp, end: pd.Timestamp, client: httpx.Client) -> pd.DataFrame:
    """Binance USDT-M: the official metrics files where stored, REST for the rest."""
    parts = []
    for day in pd.date_range(start.floor("D"), end.floor("D"), freq="D"):
        f = CLEAN_DIR / "perp_metrics" / "BTCUSDT" / f"date={day:%Y-%m-%d}" / "data.parquet"
        if f.exists():
            parts.append(pd.read_parquet(f, columns=["ts", "oi"]))
    last = max(p["ts"].max() for p in parts) if parts else start - STEP
    if last < end - STEP:
        rest = _open_interest(client, "BTCUSDT", max(last + STEP, end - pd.Timedelta(days=29)), end)
        parts.append(rest[["ts", "oi"]])
    df = pd.concat(parts) if parts else pd.DataFrame(columns=["ts", "oi"])
    df = df[(df["ts"] >= start) & (df["ts"] < end) & (df["oi"] > 0)]
    return df.drop_duplicates("ts", keep="last").sort_values("ts")


FETCH = {"bybit": fetch_bybit, "binance": fetch_binance}


# ---------------------------------------------------------------- store


def _path(venue: str):
    return STORE_DIR / f"{venue}.parquet"


def read_store(venue: str) -> pd.DataFrame:
    p = _path(venue)
    return pd.read_parquet(p) if p.exists() else pd.DataFrame(columns=["ts", "oi"])


def update_store(venue: str, until: pd.Timestamp | None = None,
                 client: httpx.Client | None = None) -> int:  # fmt: skip
    """Extend the stored history of a fetchable venue up to `until`; returns new rows."""
    until = until or pd.Timestamp.utcnow().tz_localize(None).floor("5min")
    old = read_store(venue)
    start = (old["ts"].max() + STEP) if len(old) else until - pd.Timedelta(days=HISTORY_DAYS)
    if start >= until:
        return 0
    new = FETCH[venue](start, until, client or httpx.Client(timeout=30))
    df = pd.concat([old, new]).drop_duplicates("ts", keep="last").sort_values("ts")
    df["ts"] = pd.to_datetime(df["ts"]).astype("datetime64[us]")
    df["oi"] = df["oi"].astype(float)
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(_path(venue), index=False)
    return len(df) - len(old)


def recorded_5m(venue: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """5m snapshots from the poller's recordings: the last value at or before each T."""
    rows = []
    for day in pd.date_range(start.floor("D"), end.floor("D"), freq="D"):
        for suffix in (".jsonl.gz", ".jsonl"):
            f = LIVE_DIR / "oi" / venue / f"{day:%Y-%m-%d}{suffix}"
            if f.exists():
                opener = gzip.open if suffix.endswith(".gz") else open
                with opener(f, "rt") as fh:
                    rows += [json.loads(line) for line in fh if line.strip()]
    if not rows:
        return pd.DataFrame(columns=["ts", "oi"])
    rec = pd.DataFrame({"t": pd.to_datetime([r["ts"] for r in rows]),
                        "oi": [float(r["oi"]) for r in rows]}).sort_values("t")  # fmt: skip
    grid = pd.DataFrame({"ts": pd.date_range(start.ceil("5min"), end, freq="5min")})
    out = pd.merge_asof(grid, rec.rename(columns={"t": "ts"}), on="ts", direction="backward",
                        tolerance=pd.Timedelta(minutes=3))  # fmt: skip
    return out.dropna()


# ---------------------------------------------------------------- reading


def venue_oi(start: pd.Timestamp, end: pd.Timestamp, live: bool = True) -> pd.DataFrame:
    """OI per venue (columns) on a 5m grid (index = snapshot time) for [start, end).
    Stored history, topped up from the venue's REST for the last hours when `live`."""
    cols = {}
    client = httpx.Client(timeout=30)
    for v in CORE:
        df = read_store(v)
        last = df["ts"].max() if len(df) else start
        if live and last < end - STEP:
            try:
                df = pd.concat([df, FETCH[v](max(last + STEP, start), end, client)])
            except Exception as exc:
                log.warning("OI top-up failed for %s: %s", v, type(exc).__name__)
        cols[v] = df.drop_duplicates("ts", keep="last").set_index("ts")["oi"]
    for v in RECORDED:
        df = recorded_5m(v, start, end)
        if len(df):
            cols[v] = df.set_index("ts")["oi"]
    out = pd.DataFrame(cols).sort_index()
    return out[(out.index >= start) & (out.index < end)]


def core_oi(oi: pd.DataFrame) -> pd.Series:
    """The aggregate: sum of the core venues; a missing snapshot is carried for at most
    15 minutes, otherwise the row is dropped (never a sum over a different venue set)."""
    core = oi.reindex(columns=CORE).ffill(limit=3)
    return core.dropna().sum(axis=1)


def known_at(series: pd.Series, at: pd.Timestamp) -> pd.Series:
    """Snapshots already published at `at` (snapshot time + publish lag <= at)."""
    lag = pd.Timedelta(seconds=load_params()["data"]["oi_publish_lag_s"])
    return series[series.index + lag <= at]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="oi_venues")
    parser.add_argument("command", choices=["update"])
    parser.parse_args(argv)
    for v in CORE:
        print(v, "+", update_store(v), "rows")


if __name__ == "__main__":
    main()
