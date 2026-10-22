"""Catalog of every dataset we download from data.binance.vision.

Why a catalog: each Binance file type has its own quirks (header or not, column names,
time unit, daily or monthly files). Writing those quirks down once, as data, means the
downloader, validator and storage code stay generic. Adding a dataset = adding one entry.

Time convention for the whole project: every stored timestamp column is called `ts`,
is naive (no timezone attached) and is in UTC.
"""

from dataclasses import dataclass, field
from datetime import date
from typing import Literal

import pyarrow as pa

BASE_URL = "https://data.binance.vision/data"

Frequency = Literal["daily", "monthly"]
TimeFormat = Literal["epoch", "string"]


@dataclass(frozen=True)
class Dataset:
    """Description of one Binance file type.

    Attributes:
        name: Our name for the dataset; also the folder name under data/clean/.
        url_path: Path template under BASE_URL. Placeholders: {symbol}, {period}.
        frequency: "daily" files (one per UTC day) or "monthly" files.
        raw_columns: Column names of the CSV, in file order (used when there is no header).
        rename: Raw column -> stored column. Only these columns are kept.
        raw_types: Arrow types for the kept raw columns (except the time column).
        time_column: Raw column holding the timestamp; stored as `ts`.
        time_format: "epoch" (integer ms or us, auto-detected) or "string".
        note: Point-in-time caveats for whoever builds features on this dataset.
        zero_as_missing: Stored columns where the exchange writes 0 for "no value";
            parsed as NaN so a missing snapshot is never read as a real zero.
    """

    name: str
    url_path: str
    frequency: Frequency
    raw_columns: tuple[str, ...]
    rename: dict[str, str]
    raw_types: dict[str, pa.DataType]
    time_column: str
    time_format: TimeFormat = "epoch"
    note: str = ""
    expected_rows: int | None = field(default=None)
    zero_as_missing: tuple[str, ...] = ()

    def url(self, symbol: str, period: date) -> str:
        """Full download URL for one file."""
        return f"{BASE_URL}/{self.url_path.format(symbol=symbol, period=period_key(self, period))}"


def period_key(ds: Dataset, period: date) -> str:
    """String used in file names: YYYY-MM-DD for daily files, YYYY-MM for monthly ones."""
    return period.strftime("%Y-%m-%d" if ds.frequency == "daily" else "%Y-%m")


_KLINE_COLUMNS = (
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
)
_KLINE_RENAME = {
    "open_time": "ts",
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "volume": "volume",
    "quote_volume": "quote_volume",
    "count": "n_trades",
    "taker_buy_volume": "taker_buy_volume",
    "taker_buy_quote_volume": "taker_buy_quote_volume",
}
_KLINE_TYPES = {
    "open": pa.float64(),
    "high": pa.float64(),
    "low": pa.float64(),
    "close": pa.float64(),
    "volume": pa.float64(),
    "quote_volume": pa.float64(),
    "count": pa.int64(),
    "taker_buy_volume": pa.float64(),
    "taker_buy_quote_volume": pa.float64(),
}
_KLINE_NOTE = (
    "ts is the bar OPEN time. A bar's values are only known at ts + 1 minute. "
    "Delta per bar = 2 * taker_buy_volume - volume."
)

DATASETS: dict[str, Dataset] = {
    ds.name: ds
    for ds in [
        Dataset(
            name="perp_aggtrades",
            url_path="futures/um/daily/aggTrades/{symbol}/{symbol}-aggTrades-{period}.zip",
            frequency="daily",
            raw_columns=(
                "agg_trade_id",
                "price",
                "quantity",
                "first_trade_id",
                "last_trade_id",
                "transact_time",
                "is_buyer_maker",
            ),
            rename={
                "transact_time": "ts",
                "agg_trade_id": "agg_trade_id",
                "price": "price",
                "quantity": "qty",
                "is_buyer_maker": "is_buyer_maker",
            },
            raw_types={
                "agg_trade_id": pa.int64(),
                "price": pa.float64(),
                "quantity": pa.float64(),
                "is_buyer_maker": pa.bool_(),
            },
            time_column="transact_time",
            note=(
                "is_buyer_maker=True means the SELLER was the aggressor (taker sell). "
                "agg_trade_id is contiguous per symbol; a gap means missing trades."
            ),
        ),
        Dataset(
            name="perp_klines_1m",
            url_path="futures/um/daily/klines/{symbol}/1m/{symbol}-1m-{period}.zip",
            frequency="daily",
            raw_columns=_KLINE_COLUMNS,
            rename=_KLINE_RENAME,
            raw_types=_KLINE_TYPES,
            time_column="open_time",
            note=_KLINE_NOTE + " Used to cross-check bars built from aggTrades.",
            expected_rows=1440,
        ),
        Dataset(
            name="spot_klines_1m",
            url_path="spot/daily/klines/{symbol}/1m/{symbol}-1m-{period}.zip",
            frequency="daily",
            raw_columns=_KLINE_COLUMNS,
            rename=_KLINE_RENAME,
            raw_types=_KLINE_TYPES,
            time_column="open_time",
            note=_KLINE_NOTE + " Source of spot delta / CVD (strategy.md 3.5).",
            expected_rows=1440,
        ),
        Dataset(
            name="perp_metrics",
            url_path="futures/um/daily/metrics/{symbol}/{symbol}-metrics-{period}.zip",
            frequency="daily",
            raw_columns=(
                "create_time",
                "symbol",
                "sum_open_interest",
                "sum_open_interest_value",
                "count_toptrader_long_short_ratio",
                "sum_toptrader_long_short_ratio",
                "count_long_short_ratio",
                "sum_taker_long_short_vol_ratio",
            ),
            rename={
                "create_time": "ts",
                "sum_open_interest": "oi",
                "sum_open_interest_value": "oi_value",
                "count_toptrader_long_short_ratio": "top_trader_ls_account_ratio",
                "sum_toptrader_long_short_ratio": "top_trader_ls_position_ratio",
                "count_long_short_ratio": "global_ls_account_ratio",
                "sum_taker_long_short_vol_ratio": "taker_buy_sell_vol_ratio",
            },
            raw_types={
                "sum_open_interest": pa.float64(),
                "sum_open_interest_value": pa.float64(),
                "count_toptrader_long_short_ratio": pa.float64(),
                "sum_toptrader_long_short_ratio": pa.float64(),
                "count_long_short_ratio": pa.float64(),
                "sum_taker_long_short_vol_ratio": pa.float64(),
            },
            time_column="create_time",
            time_format="string",
            zero_as_missing=("oi", "oi_value"),
            note=(
                "OI snapshot every 5 minutes, in BTC (oi) and USDT (oi_value). "
                "Binance writes 0 for a missing snapshot; parsed as NaN. "
                "Ratio columns are empty in early files. Publication lag of each snapshot "
                "must be handled when aligning to 1m bars (Phase 2)."
            ),
            expected_rows=288,
        ),
        Dataset(
            name="perp_funding",
            url_path="futures/um/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{period}.zip",
            frequency="monthly",
            raw_columns=("calc_time", "funding_interval_hours", "last_funding_rate"),
            rename={
                "calc_time": "ts",
                "funding_interval_hours": "funding_interval_hours",
                "last_funding_rate": "funding_rate",
            },
            raw_types={
                "funding_interval_hours": pa.int64(),
                "last_funding_rate": pa.float64(),
            },
            time_column="calc_time",
            note="One row per funding event. Used for cost accounting (core principle 5).",
        ),
    ]
}


def get_dataset(name: str) -> Dataset:
    """Look up a dataset by name, with a helpful error if the name is wrong."""
    try:
        return DATASETS[name]
    except KeyError:
        raise KeyError(f"Unknown dataset {name!r}. Known: {sorted(DATASETS)}") from None
