"""Tests for the Phase 1 data layer. No network: Binance files are faked locally."""

import hashlib
import shutil
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from btcmr.data.db import load, query
from btcmr.data.download import NotPublishedError, download_range, process_period
from btcmr.data.parse import parse_zip
from btcmr.data.sources import get_dataset
from btcmr.data.store import partition_dir, read_report
from btcmr.data.validate import validate

DAY = date(2024, 3, 5)
DAY_MS = int((datetime(2024, 3, 5) - datetime(1970, 1, 1)).total_seconds() * 1000)


# ---------- helpers that build fake Binance files ----------


def kline_rows(day_ms: int, n: int = 1440, scale: int = 1) -> list[str]:
    """n one-minute klines starting at day_ms. scale=1000 writes microseconds (spot 2025+)."""
    rows = []
    for i in range(n):
        t = (day_ms + i * 60_000) * scale
        rows.append(f"{t},100,101,99,100.5,10,{t + 59_999 * scale},1000,5,4,400,0")
    return rows


def aggtrade_rows(day_ms: int, ids: list[int]) -> list[str]:
    return [
        f"{i},100.0,0.5,{i},{i},{day_ms + k * 1000},{'true' if k % 2 else 'false'}"
        for k, i in enumerate(ids)
    ]


def make_zip(path: Path, rows: list[str], header: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(([header] if header else []) + rows) + "\n"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(path.stem + ".csv", body)
    return path


def fake_fetcher(files: dict[str, Path], bad_checksum: bool = False):
    """A drop-in for http_fetch that serves local zips by URL."""

    def fetch(url: str, dest: Path) -> None:
        is_checksum = url.endswith(".CHECKSUM")
        src = files.get(url.removesuffix(".CHECKSUM"))
        if src is None:
            raise NotPublishedError(url)
        if is_checksum:
            digest = "0" * 64 if bad_checksum else hashlib.sha256(src.read_bytes()).hexdigest()
            dest.write_text(f"{digest}  {src.name}\n")
        else:
            shutil.copy(src, dest)

    return fetch


# ---------- parsing ----------


def test_parse_futures_with_header(tmp_path):
    ds = get_dataset("perp_aggtrades")
    z = make_zip(
        tmp_path / "a.zip", aggtrade_rows(DAY_MS, [10, 11, 12]), header=",".join(ds.raw_columns)
    )
    df = parse_zip(z, ds)
    assert list(df.columns) == ["ts", "agg_trade_id", "price", "qty", "is_buyer_maker"]
    assert df["ts"].iloc[0] == pd.Timestamp("2024-03-05 00:00:00")
    assert df["is_buyer_maker"].tolist() == [False, True, False]


def test_parse_spot_without_header_in_microseconds(tmp_path):
    ds = get_dataset("spot_klines_1m")
    z = make_zip(tmp_path / "s.zip", kline_rows(DAY_MS, n=3, scale=1000))
    df = parse_zip(z, ds)
    assert df["ts"].tolist() == [
        pd.Timestamp("2024-03-05") + pd.Timedelta(minutes=i) for i in range(3)
    ]
    assert "n_trades" in df.columns and "ignore" not in df.columns


def test_parse_metrics_string_time_and_empty_ratios(tmp_path):
    ds = get_dataset("perp_metrics")
    rows = ['2024-03-05 00:00:00,BTCUSDT,70000.5,4.5e9,"","","",""']
    df = parse_zip(make_zip(tmp_path / "m.zip", rows, header=",".join(ds.raw_columns)), ds)
    assert df.loc[0, "oi"] == 70000.5
    assert pd.isna(df.loc[0, "global_ls_account_ratio"])


# ---------- validation ----------


def _klines_df(tmp_path, rows):
    return parse_zip(make_zip(tmp_path / "k.zip", rows), get_dataset("spot_klines_1m"))


def test_full_kline_day_is_ok(tmp_path):
    report = validate(_klines_df(tmp_path, kline_rows(DAY_MS)), get_dataset("spot_klines_1m"), DAY)
    assert report.status == "ok", report


def test_missing_minutes_warn(tmp_path):
    report = validate(
        _klines_df(tmp_path, kline_rows(DAY_MS, n=1430)), get_dataset("spot_klines_1m"), DAY
    )
    assert report.status == "warn"
    assert "10 missing minutes" in report.warnings[0]


def test_rows_from_another_day_fail(tmp_path):
    rows = kline_rows(DAY_MS) + kline_rows(DAY_MS + 86_400_000, n=1)
    report = validate(_klines_df(tmp_path, rows), get_dataset("spot_klines_1m"), DAY)
    assert report.status == "fail"


def test_inconsistent_high_low_fails(tmp_path):
    rows = kline_rows(DAY_MS)
    rows[5] = rows[5].replace(",101,99,", ",99,101,")  # high below low
    report = validate(_klines_df(tmp_path, rows), get_dataset("spot_klines_1m"), DAY)
    assert report.status == "fail"


def test_aggtrade_id_gap_warns(tmp_path):
    ds = get_dataset("perp_aggtrades")
    df = parse_zip(make_zip(tmp_path / "a.zip", aggtrade_rows(DAY_MS, [1, 2, 5, 6])), ds)
    report = validate(df, ds, DAY)
    assert report.status == "warn"
    assert "2 ids missing" in report.warnings[0]


# ---------- pipeline + storage + DuckDB ----------


@pytest.fixture
def env(tmp_path):
    ds = get_dataset("spot_klines_1m")
    files = {}
    for k in range(3):
        d = DAY + timedelta(days=k)
        ms = DAY_MS + k * 86_400_000
        files[ds.url("BTCUSDT", d)] = make_zip(tmp_path / "src" / f"{d}.zip", kline_rows(ms))
    return {
        "ds": ds,
        "files": files,
        "clean": tmp_path / "clean",
        "raw": tmp_path / "raw",
    }


def test_pipeline_stores_validates_and_deletes_zip(env):
    out = process_period(
        env["ds"],
        "BTCUSDT",
        DAY,
        clean_dir=env["clean"],
        raw_dir=env["raw"],
        fetch=fake_fetcher(env["files"]),
    )
    assert out.status == "ok"
    target = partition_dir(env["ds"], "BTCUSDT", DAY, env["clean"])
    assert (target / "data.parquet").exists()
    assert read_report(target)["status"] == "ok"
    assert not list((env["raw"]).rglob("*.zip"))


def test_pipeline_is_resumable(env):
    kw = dict(clean_dir=env["clean"], raw_dir=env["raw"], fetch=fake_fetcher(env["files"]))
    assert process_period(env["ds"], "BTCUSDT", DAY, **kw).status == "ok"
    assert process_period(env["ds"], "BTCUSDT", DAY, **kw).status == "skipped"


def test_bad_checksum_is_quarantined_not_stored(env):
    out = process_period(
        env["ds"],
        "BTCUSDT",
        DAY,
        clean_dir=env["clean"],
        raw_dir=env["raw"],
        fetch=fake_fetcher(env["files"], bad_checksum=True),
    )
    assert out.status == "fail" and "ChecksumError" in out.detail
    assert not (partition_dir(env["ds"], "BTCUSDT", DAY, env["clean"]) / "data.parquet").exists()
    assert list((env["raw"] / "quarantine").rglob("*.zip"))


def test_unpublished_day_is_missing(env):
    out = process_period(
        env["ds"],
        "BTCUSDT",
        DAY + timedelta(days=30),
        clean_dir=env["clean"],
        raw_dir=env["raw"],
        fetch=fake_fetcher(env["files"]),
    )
    assert out.status == "missing"


def test_download_range_then_query_with_duckdb(env):
    outcomes = download_range(
        env["ds"],
        "BTCUSDT",
        DAY,
        DAY + timedelta(days=3),
        workers=2,
        min_free_gb=0,
        clean_dir=env["clean"],
        raw_dir=env["raw"],
        fetch=fake_fetcher(env["files"]),
        progress=False,
    )
    assert [o.status for o in outcomes] == ["ok", "ok", "ok", "missing"]

    df = load(
        "spot_klines_1m", DAY + timedelta(days=1), DAY + timedelta(days=2), clean_dir=env["clean"]
    )
    assert len(df) == 2 * 1440
    assert df["ts"].min() == pd.Timestamp("2024-03-06")
    assert df["ts"].is_monotonic_increasing

    per_day = query(
        "SELECT date, count(*) AS n FROM spot_klines_1m GROUP BY date ORDER BY date",
        clean_dir=env["clean"],
    )
    assert per_day["n"].tolist() == [1440, 1440, 1440]


# ---------- real Binance (run with: uv run pytest -m network) ----------


@pytest.mark.network
def test_real_download_one_metrics_day(tmp_path):
    out = process_period(
        get_dataset("perp_metrics"),
        "BTCUSDT",
        date(2022, 1, 1),
        clean_dir=tmp_path / "clean",
        raw_dir=tmp_path / "raw",
    )
    assert out.status in ("ok", "warn")


def test_metrics_zero_oi_is_missing_not_a_failure(tmp_path):
    ds = get_dataset("perp_metrics")
    rows = [
        f"2024-03-05 {h:02d}:{m:02d}:00,BTCUSDT,{0 if (h, m) == (1, 10) else 70000},4.5e9,1,1,1,1"
        for h in range(24)
        for m in range(0, 60, 5)
    ]
    df = parse_zip(make_zip(tmp_path / "m.zip", rows, header=",".join(ds.raw_columns)), ds)
    assert df["oi"].isna().sum() == 1
    report = validate(df, ds, DAY)
    assert report.status == "warn"
