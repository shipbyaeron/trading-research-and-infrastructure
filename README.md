# BTC orderflow research infrastructure

Data pipeline, point-in-time feature library and volatility research behind my discretionary
BTC intraday trading (mean reversion on orderflow: delta, CVD, open interest, liquidations,
VWAP, TPO / value area).

This is the public part of a private research repo. **The strategy itself (entry rules,
signal logic, strategy parameters, alerting, sizing and journal code) is removed.** What is
here is the infrastructure and the research process, plus one complete piece of research
with its holdout result: a HAR + DVOL forecast of the day's range.

## What I wanted to find out

I trade BTC by reading orderflow at session levels. Before trusting any rule, I wanted to
know which parts of that read can be measured, and which hold up after costs on data the
model has never seen. That needs three things most retail backtests skip:

1. **Data that is known at time t, and nothing else.** Every feature is computed
   incrementally, and every feature has a lookahead test.
2. **A test that is written before it is run.** Hypothesis, inputs, metric and pass rule go
   in the research log first; the result goes in after, even when it fails.
3. **A holdout that is locked.** 2025-10-01 to 2026-09-30 was set aside on day one and
   opened once per question.

## Results so far

| Question | Result |
|---|---|
| Range forecast for the trading window: HAR + DVOL vs ATR(100) | **Holdout log RMSE 0.279 vs 0.363 for ATR** (in-sample 0.328 vs 0.394, better in all 4 years). Pre-registered 2026-11-12. |
| Volatile-day probability, before the open | Hit 65.9% vs 60.5% "always quiet" on the holdout, best Brier score of 4 models. Weak but real, and well calibrated. |
| Volatile-day update during the session | 70-75% at the intraday checkpoints. Found and fixed a 1-hour DVOL lookahead in my own test; conclusions held. |
| Mechanical version of my MR setups (not in this repo) | **No edge after costs.** ~122,600 MR candidate rules and 20,000-model searches, every finalist negative on the holdout. |

The last row is the most useful one for me: the mechanical rules do not carry the edge, so
what I trade stays discretionary, and the machine does what it measures well (volatility,
range, data). Full write-ups, with every number: [docs/research_log_volatility.md](docs/research_log_volatility.md).

## What is in the repo

| Part | What it does | Where |
|---|---|---|
| Data layer | Binance USD-M perp + spot: aggTrades, 1m klines, 5m OI metrics, funding, from 2022 (~4 years of tick data). Download with checksums, validation, trade-id continuity audit, parquet by day, DuckDB queries. Bybit / OKX flow. | `src/btcmr/data/` |
| 1m bars | Delta, CVD, spot CVD, OI attached only after its publication lag (measured: 20-139 s, set to 180 s), funding, liquidations, bad-print filter calibrated on the full history. | `src/btcmr/bars/` |
| Features | Session / weekly / monthly VWAP with sigma bands (exact, from running sums), TPO profile with value area, POC, single prints, poor highs / lows, composite value, ADR usage, ATR. | `src/btcmr/features/` |
| Lookahead harness | Recomputes a feature with the future cut off and checks nothing at time t changed. Reused by every feature test. | `src/btcmr/testing/lookahead.py` |
| Volatility research | HAR realized variance, Markov switching, extended model, intraday update, range forecast vs ATR. | `src/btcmr/research/vol_*.py`, `sl_forecast.py` |
| Volatility model (live) | Morning probability and range forecast, intraday updates, DVOL from Deribit. | `src/btcmr/regime/vol_prob.py`, `src/btcmr/live/dvol.py` |
| Recorders | 24/7 liquidation stream (Binance + Bybit), OI every 5 s across venues, Bybit / OKX trade flow. Ran on a small cloud server so history accumulates while the laptop sleeps. | `src/btcmr/live/` |
| Parameters | Every number used by the code lives in one file (public subset). | `config/params.yaml` |

## How this was built

I designed the research and made every decision: what to measure, how each idea becomes a
number, the pre-registrations, the pass rules, what to keep and what to drop. The code was
written with Claude Code (an AI coding assistant) to those specs; I review it block by
block and check feature values against my trading terminal. My own Python is basic. Commits
are co-authored with Claude for that reason.

The history here is the real history of the private repo, filtered to the files above
(49 of 271 commits touch them). Nothing was squashed or rewritten except removing paths.

## Run it

Python 3.13 via [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest                     # unit, acceptance and lookahead tests, no data needed
uv run btcmr-data download        # full history from 2022 (~15 GB, resumable)
uv run btcmr-bars build           # 1m bars
uv run python -m btcmr.research.sl_forecast   # HAR + DVOL vs ATR
```

All timestamps are naive UTC. Kline `ts` is the bar open time, so a bar is only known one
minute later; every column in a bar row is known at `ts + 1 min`.
