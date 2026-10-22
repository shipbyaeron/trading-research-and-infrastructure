"""Turn a downloaded Binance zip into a clean pandas DataFrame.

Handles the format quirks that changed over the years:
- futures CSVs have a header row, spot CSVs do not;
- spot timestamps switched from milliseconds to microseconds on 2025-01-01;
- metrics files use a text timestamp instead of an epoch integer.
"""

import zipfile
from pathlib import Path

import pandas as pd
import pyarrow.csv as pacsv

from btcmr.data.sources import Dataset

# Epoch values above this are microseconds; below are milliseconds.
# (2026 in ms is ~1.8e12, in us ~1.8e15.)
_US_THRESHOLD = 10**14


def parse_zip(zip_path: Path, ds: Dataset) -> pd.DataFrame:
    """Read the single CSV inside `zip_path` and return it with the stored column names.

    The result has a `ts` column (naive UTC, microsecond resolution) followed by the
    other columns in `ds.rename`, sorted by `ts` (stable, so file order is kept on ties).
    """
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if m.endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"{zip_path.name}: expected one CSV inside, found {members}")
        with zf.open(members[0]) as f:
            first_byte = f.read(1)
        has_header = not first_byte.isdigit()

        column_types = dict(ds.raw_types)
        if ds.time_format == "epoch":
            column_types[ds.time_column] = "int64"
        with zf.open(members[0]) as f:
            table = pacsv.read_csv(
                f,
                read_options=pacsv.ReadOptions(
                    column_names=list(ds.raw_columns), skip_rows=1 if has_header else 0
                ),
                convert_options=pacsv.ConvertOptions(
                    column_types=column_types, include_columns=list(ds.rename)
                ),
            )

    df = table.to_pandas()
    df[ds.time_column] = _to_timestamp(df[ds.time_column], ds)
    df = df.rename(columns=ds.rename)[list(ds.rename.values())]
    df = df[["ts"] + [c for c in df.columns if c != "ts"]]
    for col in ds.zero_as_missing:
        df[col] = df[col].mask(df[col] == 0)
    return df.sort_values("ts", kind="stable").reset_index(drop=True)


def _to_timestamp(values: pd.Series, ds: Dataset) -> pd.Series:
    """Convert a raw time column to naive UTC datetime64[us]."""
    if ds.time_format == "string":
        return pd.to_datetime(values, format="%Y-%m-%d %H:%M:%S").astype("datetime64[us]")
    unit = "us" if values.max() > _US_THRESHOLD else "ms"
    return pd.to_datetime(values, unit=unit).astype("datetime64[us]")
