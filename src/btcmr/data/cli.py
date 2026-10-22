"""Command line entry point: `uv run btcmr-data <command>`.

Commands:
    download  Fetch, verify, validate and store one or more datasets for a date range.
    status    Coverage per dataset: how many periods are ok / warn / fail / not stored.
    audit     Cross-file checks that a single file cannot see (trade-id continuity).

Examples:
    uv run btcmr-data download --start 2022-01-01
    uv run btcmr-data download --datasets perp_metrics --start 2024-01-01 --end 2024-01-31
    uv run btcmr-data status
    uv run btcmr-data audit
"""

import argparse
from datetime import UTC, date, datetime, timedelta

from btcmr.config import load_params
from btcmr.data.db import DEFAULT_SYMBOL, dataset_files, query
from btcmr.data.download import download_range, periods_between, summarize
from btcmr.data.sources import DATASETS, get_dataset
from btcmr.data.store import iter_reports


def _yesterday_utc() -> date:
    return datetime.now(UTC).date() - timedelta(days=1)


def cmd_download(args: argparse.Namespace) -> None:
    end = args.end or _yesterday_utc()
    for name in args.datasets:
        ds = get_dataset(name)
        outcomes = download_range(
            ds,
            args.symbol,
            args.start,
            end,
            workers=args.workers,
            min_free_gb=args.min_free_gb,
            force=args.force,
            keep_raw=args.keep_raw,
        )
        print(f"{name}: {summarize(outcomes)}")
        for o in outcomes:
            if o.status == "missing" and o.period < end - timedelta(days=2):
                print(f"  not published: {o.period}")


def cmd_status(args: argparse.Namespace) -> None:
    start = args.start or date.fromisoformat(load_params()["research"]["data_start"])
    end = args.end or _yesterday_utc()
    print(f"Coverage {start} .. {end} ({args.symbol})")
    for name, ds in DATASETS.items():
        expected = {p.isoformat() for p in periods_between(ds, start, end)}
        reports = [r for r in iter_reports(ds, args.symbol) if r["period"] in expected]
        counts = {s: sum(r["status"] == s for r in reports) for s in ("ok", "warn", "fail")}
        stored = counts["ok"] + counts["warn"]
        print(
            f"  {name:<16} {stored:>5}/{len(expected):<5} stored"
            f"  ok={counts['ok']} warn={counts['warn']} fail={counts['fail']}"
            f"  not_stored={len(expected) - stored}"
        )
        if args.verbose:
            for r in reports:
                if r["status"] != "ok":
                    print(f"    {r['period']} {r['status']}: {r['errors'] + r['warnings']}")


def cmd_audit(args: argparse.Namespace) -> None:
    """agg_trade_id must continue exactly from one day to the next."""
    if not dataset_files("perp_aggtrades", args.symbol):
        print("No perp_aggtrades stored yet.")
        return
    gaps = query(
        """
        WITH d AS (
            SELECT date, min(agg_trade_id) AS first_id, max(agg_trade_id) AS last_id
            FROM perp_aggtrades GROUP BY date
        )
        SELECT date, first_id - lag(last_id) OVER (ORDER BY date) - 1 AS missing_ids,
               date - lag(date) OVER (ORDER BY date) AS days_since_prev
        FROM d QUALIFY missing_ids <> 0 OR days_since_prev > 1
        """,
        symbol=args.symbol,
    )
    if gaps.empty:
        print("perp_aggtrades: agg_trade_id continuous across all stored days.")
    else:
        print("perp_aggtrades: discontinuities between stored days:")
        print(gaps.to_string(index=False))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="btcmr-data", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--symbol", default=DEFAULT_SYMBOL)
        p.add_argument("--start", type=date.fromisoformat)
        p.add_argument("--end", type=date.fromisoformat, help="inclusive; default yesterday UTC")

    p = sub.add_parser("download", help="download and store data")
    add_common(p)
    p.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--min-free-gb", type=float, default=30)
    p.add_argument("--force", action="store_true", help="re-download periods already stored")
    p.add_argument("--keep-raw", action="store_true", help="keep zips after storing")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("status", help="coverage summary")
    add_common(p)
    p.add_argument("-v", "--verbose", action="store_true", help="list every non-ok period")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("audit", help="cross-day continuity checks")
    add_common(p)
    p.set_defaults(func=cmd_audit)

    args = parser.parse_args(argv)
    if args.command == "download" and args.start is None:
        args.start = date.fromisoformat(load_params()["research"]["data_start"])
    args.func(args)


if __name__ == "__main__":
    main()
