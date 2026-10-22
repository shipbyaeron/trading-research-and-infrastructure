"""Query stored data with DuckDB.

Why DuckDB: it runs SQL directly on the parquet files, with no database server and no
import step. Filtering on `date` only opens the matching day folders, so asking for one
week of trades out of four years is fast.

Typical use:

    from btcmr.data.db import load, query

    trades = load("perp_aggtrades", "2022-11-08", "2022-11-09")
    oi = query("SELECT ts, oi FROM perp_metrics WHERE date = '2022-11-09'")

Each dataset is exposed as a view with the same name (see btcmr.data.sources.DATASETS),
with an extra `date` column taken from the folder name.

Recorded live data (btcmr.live.liq_recorder) is exposed as three more views:
`liquidations` (one row per liquidation, all exchanges and symbols), `liq_sessions`
(connect / disconnect events, needed to tell "no liquidations" from "not recording") and
`oi_live` (open interest every 5 s, Binance and Bybit, from 2026-10-08).
"""

from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

from btcmr.data.sources import DATASETS, get_dataset
from btcmr.data.store import DATA_FILE
from btcmr.paths import CLEAN_DIR, LIVE_DIR

DEFAULT_SYMBOL = "BTCUSDT"


def dataset_files(
    name: str, symbol: str = DEFAULT_SYMBOL, clean_dir: Path = CLEAN_DIR
) -> list[str]:
    """Paths of every stored parquet file for one dataset.

    Listed in Python rather than with a DuckDB glob because the project folder name
    contains square brackets, which glob patterns treat as special characters.
    """
    root = clean_dir / get_dataset(name).name / symbol
    return sorted(str(p) for p in root.glob(f"date=*/{DATA_FILE}"))


def sql_list(files: list[str]) -> str:
    """Views cannot take query parameters, so file lists are written into the SQL."""
    return "[" + ", ".join("'" + f.replace("'", "''") + "'" for f in files) + "]"


def connect(
    symbol: str = DEFAULT_SYMBOL, clean_dir: Path = CLEAN_DIR, live_dir: Path = LIVE_DIR
) -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB connection with one view per dataset that has data on disk."""
    con = duckdb.connect()
    for name in DATASETS:
        files = dataset_files(name, symbol, clean_dir)
        if files:
            con.execute(
                f"CREATE VIEW {name} AS "
                f"SELECT * FROM read_parquet({sql_list(files)}, hive_partitioning = true)"
            )

    liq_dir = live_dir / "liquidations"
    liq_files = sorted(
        str(p) for pattern in ("*/*.jsonl", "*/*.jsonl.gz") for p in liq_dir.glob(pattern)
    )
    if liq_files:
        con.execute(f"""
            CREATE VIEW liquidations AS
            SELECT ts::TIMESTAMP AS ts, recv_ts::TIMESTAMP AS recv_ts, exchange, symbol,
                   liq_side, price, qty, notional
            FROM read_json({sql_list(liq_files)}, format = 'newline_delimited',
                columns = {{ts: 'VARCHAR', recv_ts: 'VARCHAR', exchange: 'VARCHAR',
                           symbol: 'VARCHAR', liq_side: 'VARCHAR', price: 'DOUBLE',
                           qty: 'DOUBLE', notional: 'DOUBLE'}})
        """)
    oi_files = sorted(
        str(p) for pattern in ("*/*.jsonl", "*/*.jsonl.gz") for p in (live_dir / "oi").glob(pattern)
    )
    if oi_files:
        con.execute(f"""
            CREATE VIEW oi_live AS
            SELECT ts::TIMESTAMP AS ts, recv_ts::TIMESTAMP AS recv_ts, exchange, symbol, oi
            FROM read_json({sql_list(oi_files)}, format = 'newline_delimited',
                columns = {{ts: 'VARCHAR', recv_ts: 'VARCHAR', exchange: 'VARCHAR',
                           symbol: 'VARCHAR', oi: 'DOUBLE'}})
        """)
    sessions = liq_dir / "_sessions.jsonl"
    if sessions.exists():
        con.execute(f"""
            CREATE VIEW liq_sessions AS
            SELECT ts::TIMESTAMP AS ts, exchange, event, detail
            FROM read_json({sql_list([str(sessions)])}, format = 'newline_delimited',
                columns = {{ts: 'VARCHAR', exchange: 'VARCHAR', event: 'VARCHAR',
                           detail: 'VARCHAR'}})
        """)
    return con


def query(
    sql: str,
    params: list | None = None,
    symbol: str = DEFAULT_SYMBOL,
    clean_dir: Path = CLEAN_DIR,
    live_dir: Path = LIVE_DIR,
) -> pd.DataFrame:
    """Run SQL against the dataset views and return a DataFrame."""
    with connect(symbol, clean_dir, live_dir) as con:
        return con.execute(sql, params or []).df()


def load(
    name: str,
    start: str | date,
    end: str | date,
    columns: list[str] | None = None,
    symbol: str = DEFAULT_SYMBOL,
    clean_dir: Path = CLEAN_DIR,
) -> pd.DataFrame:
    """Load one dataset for the UTC days start..end (both inclusive), sorted by ts."""
    ds = get_dataset(name)
    if not dataset_files(name, symbol, clean_dir):
        raise FileNotFoundError(f"No stored data for {name} / {symbol}. Download it first.")
    cols = ", ".join(columns) if columns else "* EXCLUDE (date)"
    # Monthly files are partitioned by month start, so widen the partition filter;
    # the ts filter then trims to the exact days requested.
    sql = f"""
        SELECT {cols} FROM {ds.name}
        WHERE date BETWEEN date_trunc('month', ?::DATE) AND ?::DATE
          AND ts >= ?::DATE AND ts < ?::DATE + INTERVAL 1 DAY
        ORDER BY ts
    """
    s, e = str(start), str(end)
    return query(sql, [s, e, s, e], symbol, clean_dir)
