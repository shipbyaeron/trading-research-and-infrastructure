"""Download Binance files, verify them, validate them, store them as parquet.

One file goes through this pipeline:

    fetch zip + .CHECKSUM -> verify sha256 -> parse -> validate -> write parquet -> delete zip

Design choices:
- Resumable: a period already stored (and not failed) is skipped, so you can stop and
  restart a multi-year download at any time.
- Raw zips are deleted after success (disk budget). Failed files are kept in
  data/raw/quarantine/ so they can be inspected.
- A disk guard stops the run before the drive fills up.
"""

import hashlib
import shutil
from collections import Counter
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import httpx
from tqdm import tqdm

from btcmr.data.parse import parse_zip
from btcmr.data.sources import Dataset, period_key
from btcmr.data.store import is_stored, partition_dir, write_partition, write_report
from btcmr.data.validate import validate
from btcmr.paths import CLEAN_DIR, DATA_DIR, RAW_DIR


class NotPublishedError(Exception):
    """Binance has no file for this period (404): not published yet, or never existed."""


class ChecksumError(Exception):
    """Downloaded bytes do not match Binance's published sha256."""


Fetcher = Callable[[str, Path], None]


def http_fetch(url: str, dest: Path) -> None:
    """Download `url` to `dest`, streaming to disk. Retries transient errors 3 times."""
    for attempt in range(3):
        try:
            with httpx.stream("GET", url, timeout=60, follow_redirects=True) as r:
                if r.status_code == 404:
                    raise NotPublishedError(url)
                r.raise_for_status()
                with dest.open("wb") as f:
                    for chunk in r.iter_bytes(1 << 20):
                        f.write(chunk)
            return
        except (httpx.TransportError, httpx.HTTPStatusError):
            if attempt == 2:
                raise


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Outcome:
    """What happened to one period: stored ok/warn, skipped, missing (404) or fail."""

    period: date
    status: str
    detail: str = ""


def process_period(
    ds: Dataset,
    symbol: str,
    period: date,
    *,
    clean_dir: Path = CLEAN_DIR,
    raw_dir: Path = RAW_DIR,
    fetch: Fetcher = http_fetch,
    force: bool = False,
    keep_raw: bool = False,
) -> Outcome:
    """Run the full pipeline for one file. Never raises for expected problems."""
    target = partition_dir(ds, symbol, period, clean_dir)
    if not force and is_stored(target):
        return Outcome(period, "skipped")

    url = ds.url(symbol, period)
    work = raw_dir / ds.name / symbol
    work.mkdir(parents=True, exist_ok=True)
    zip_path = work / f"{symbol}-{period_key(ds, period)}.zip"
    checksum_path = zip_path.with_suffix(".zip.CHECKSUM")
    try:
        fetch(url, zip_path)
        fetch(url + ".CHECKSUM", checksum_path)
        expected = checksum_path.read_text().split()[0]
        if sha256_of(zip_path) != expected:
            raise ChecksumError(zip_path.name)
        df = parse_zip(zip_path, ds)
        report = validate(df, ds, period)
    except NotPublishedError:
        return Outcome(period, "missing", url)
    except Exception as exc:  # anything else: quarantine and keep going
        _quarantine(zip_path, raw_dir, ds, symbol)
        return Outcome(period, "fail", f"{type(exc).__name__}: {exc}")
    finally:
        checksum_path.unlink(missing_ok=True)

    write_report(report, target)
    if report.status == "fail":
        _quarantine(zip_path, raw_dir, ds, symbol)
        return Outcome(period, "fail", "; ".join(report.errors))
    write_partition(df, target)
    if not keep_raw:
        zip_path.unlink(missing_ok=True)
    return Outcome(period, report.status, "; ".join(report.warnings))


def _quarantine(zip_path: Path, raw_dir: Path, ds: Dataset, symbol: str) -> None:
    if zip_path.exists():
        q = raw_dir / "quarantine" / ds.name / symbol
        q.mkdir(parents=True, exist_ok=True)
        shutil.move(zip_path, q / zip_path.name)


def periods_between(ds: Dataset, start: date, end: date) -> list[date]:
    """Every period (day or month start) whose file covers part of [start, end]."""
    if ds.frequency == "daily":
        return [start + timedelta(days=i) for i in range((end - start).days + 1)]
    months, d = [], start.replace(day=1)
    while d <= end:
        months.append(d)
        d = date(d.year + d.month // 12, d.month % 12 + 1, 1)
    return months


def download_range(
    ds: Dataset,
    symbol: str,
    start: date,
    end: date,
    *,
    workers: int = 4,
    min_free_gb: float = 30,
    force: bool = False,
    keep_raw: bool = False,
    clean_dir: Path = CLEAN_DIR,
    raw_dir: Path = RAW_DIR,
    fetch: Fetcher = http_fetch,
    progress: bool = True,
) -> list[Outcome]:
    """Download every period in [start, end] with a few parallel workers.

    Stops submitting new work if free disk space drops below `min_free_gb`.
    Returns one Outcome per period that was attempted.
    """
    periods = periods_between(ds, start, end)
    outcomes: list[Outcome] = []
    bar = tqdm(total=len(periods), desc=ds.name, unit="file", disable=not progress)

    def collect(done: set[Future]) -> None:
        for fut in done:
            out = fut.result()
            outcomes.append(out)
            if out.status == "fail":
                tqdm.write(f"FAIL {ds.name} {out.period}: {out.detail}")
            bar.update(1)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        in_flight: set[Future] = set()
        for p in periods:
            # Keep at most 2 x workers files in flight, so the disk check below stays live.
            if len(in_flight) >= 2 * workers:
                done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                collect(done)
            if _free_gb(clean_dir) < min_free_gb:
                tqdm.write(f"Stopping: less than {min_free_gb} GB free on disk.")
                break
            in_flight.add(
                pool.submit(
                    process_period,
                    ds,
                    symbol,
                    p,
                    clean_dir=clean_dir,
                    raw_dir=raw_dir,
                    fetch=fetch,
                    force=force,
                    keep_raw=keep_raw,
                )
            )
        collect(wait(in_flight).done)
    bar.close()
    return sorted(outcomes, key=lambda o: o.period)


def summarize(outcomes: list[Outcome]) -> dict[str, int]:
    return dict(Counter(o.status for o in outcomes))


def _free_gb(path: Path) -> float:
    probe = path if path.exists() else DATA_DIR
    while not probe.exists():
        probe = probe.parent
    return shutil.disk_usage(probe).free / 1e9
