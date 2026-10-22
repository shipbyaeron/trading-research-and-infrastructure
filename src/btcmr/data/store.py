"""Where and how clean data is stored on disk.

Layout (Hive-style partitions, one folder per day, which DuckDB understands natively):

    data/clean/<dataset>/<symbol>/date=YYYY-MM-DD/data.parquet
    data/clean/<dataset>/<symbol>/date=YYYY-MM-DD/_validation.json

Monthly datasets use the first day of the month as their `date`.
Why one file per day: downloads can resume, a bad day can be re-fetched alone, and a query
for one week only opens seven files.
"""

import json
import os
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from btcmr.data.sources import Dataset
from btcmr.data.validate import ValidationReport
from btcmr.paths import CLEAN_DIR

DATA_FILE = "data.parquet"
REPORT_FILE = "_validation.json"


def partition_dir(ds: Dataset, symbol: str, period: date, clean_dir: Path = CLEAN_DIR) -> Path:
    if ds.frequency == "monthly":
        period = period.replace(day=1)
    return clean_dir / ds.name / symbol / f"date={period.isoformat()}"


def write_partition(df: pd.DataFrame, target: Path) -> None:
    """Write a DataFrame as zstd-compressed parquet, atomically.

    Atomic = write to a temp file then rename, so an interrupted run never leaves a
    half-written file that looks valid.
    """
    target.mkdir(parents=True, exist_ok=True)
    tmp = target / (DATA_FILE + ".tmp")
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp, compression="zstd")
    os.replace(tmp, target / DATA_FILE)


def write_report(report: ValidationReport, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    (target / REPORT_FILE).write_text(json.dumps(report.to_dict(), indent=2))


def read_report(target: Path) -> dict | None:
    path = target / REPORT_FILE
    return json.loads(path.read_text()) if path.exists() else None


def is_stored(target: Path) -> bool:
    """True if the partition holds data that passed validation (ok or warn)."""
    report = read_report(target)
    return (target / DATA_FILE).exists() and report is not None and report["status"] != "fail"


def iter_reports(ds: Dataset, symbol: str, clean_dir: Path = CLEAN_DIR) -> list[dict]:
    """All validation reports stored for one dataset, sorted by period."""
    root = clean_dir / ds.name / symbol
    return sorted(
        (json.loads(p.read_text()) for p in root.glob(f"date=*/{REPORT_FILE}")),
        key=lambda r: r["period"],
    )
