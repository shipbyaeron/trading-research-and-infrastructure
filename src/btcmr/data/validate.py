"""Data quality checks, run on every file before it is stored.

Why: a silent data error (a missing hour, a duplicated day, a price of zero) produces a fake
signal that looks exactly like a real one. Every file therefore gets a verdict:

- "ok":   all checks pass.
- "warn": usable, but something is worth knowing (a few missing minutes, a trade-id gap).
          Stored, and the warning is kept next to the data.
- "fail": not trustworthy. NOT stored; the raw zip is quarantined for inspection.
"""

from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from typing import Literal

import pandas as pd

from btcmr.data.sources import Dataset

Status = Literal["ok", "warn", "fail"]


@dataclass
class ValidationReport:
    """Result of validating one file. Saved as `_validation.json` next to the data."""

    dataset: str
    period: str
    rows: int
    status: Status = "ok"
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checked_at: str = ""

    def fail(self, msg: str) -> None:
        self.errors.append(msg)
        self.status = "fail"

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)
        if self.status == "ok":
            self.status = "warn"

    def to_dict(self) -> dict:
        return asdict(self)


def period_window(ds: Dataset, period: date) -> tuple[datetime, datetime]:
    """[start, end) in UTC covered by one file: a day, or a calendar month."""
    start = datetime(period.year, period.month, period.day if ds.frequency == "daily" else 1)
    if ds.frequency == "daily":
        return start, start + timedelta(days=1)
    next_month = datetime(start.year + start.month // 12, start.month % 12 + 1, 1)
    return start, next_month


def validate(df: pd.DataFrame, ds: Dataset, period: date) -> ValidationReport:
    """Run the generic checks plus the dataset-specific ones."""
    report = ValidationReport(
        dataset=ds.name,
        period=period.isoformat(),
        rows=len(df),
        checked_at=datetime.now().isoformat(timespec="seconds"),
    )
    if df.empty:
        report.fail("file has no rows")
        return report

    start, end = period_window(ds, period)
    outside = ((df["ts"] < start) | (df["ts"] >= end)).sum()
    if outside:
        report.fail(f"{outside} rows have ts outside [{start}, {end})")
    if df["ts"].isna().any():
        report.fail("null timestamps")
    if not df["ts"].is_monotonic_increasing:
        report.fail("timestamps not sorted")

    checks = {
        "perp_aggtrades": _check_aggtrades,
        "perp_klines_1m": _check_klines,
        "spot_klines_1m": _check_klines,
        "perp_metrics": _check_metrics,
        "perp_funding": _check_funding,
    }
    checks[ds.name](df, ds, report)
    return report


def _check_aggtrades(df: pd.DataFrame, ds: Dataset, report: ValidationReport) -> None:
    if (df["price"] <= 0).any() or (df["qty"] <= 0).any():
        report.fail("non-positive price or quantity")
    ids = df["agg_trade_id"]
    if ids.duplicated().any():
        report.fail(f"{ids.duplicated().sum()} duplicated agg_trade_id")
    steps = ids.diff().dropna()
    if (steps < 0).any():
        report.fail("agg_trade_id goes backwards")
    gaps = steps[steps > 1]
    if len(gaps):
        report.warn(f"{len(gaps)} agg_trade_id gaps, {int((gaps - 1).sum())} ids missing")


def _check_klines(df: pd.DataFrame, ds: Dataset, report: ValidationReport) -> None:
    if df["ts"].duplicated().any():
        report.fail(f"{df['ts'].duplicated().sum()} duplicated minutes")
    if (df["ts"].dt.second != 0).any():
        report.fail("bar open times not aligned to the minute")
    bad_hl = (df["high"] < df[["open", "close"]].max(axis=1)) | (
        df["low"] > df[["open", "close"]].min(axis=1)
    )
    if bad_hl.any():
        report.fail(f"{bad_hl.sum()} bars with high/low inconsistent with open/close")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        report.fail("non-positive prices")
    if (df["taker_buy_volume"] > df["volume"] * (1 + 1e-9)).any():
        report.fail("taker buy volume exceeds total volume")
    missing = (ds.expected_rows or 0) - df["ts"].nunique()
    if missing > 0:
        report.warn(f"{missing} missing minutes")


def _check_metrics(df: pd.DataFrame, ds: Dataset, report: ValidationReport) -> None:
    dupes = df["ts"].duplicated().sum()
    if dupes:
        report.warn(f"{dupes} duplicated snapshots")
    if (df["oi"] < 0).any():
        report.fail("negative open interest")
    n_missing_values = int(df["oi"].isna().sum())
    if n_missing_values:
        report.warn(f"{n_missing_values} snapshots with no OI value (exchange wrote 0)")
    missing = (ds.expected_rows or 0) - df["ts"].nunique()
    if missing > 0:
        report.warn(f"{missing} missing 5m snapshots")


def _check_funding(df: pd.DataFrame, ds: Dataset, report: ValidationReport) -> None:
    if (df["funding_rate"].abs() > 0.05).any():
        report.fail("funding rate above 5% per interval, implausible")
