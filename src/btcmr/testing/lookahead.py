"""Reusable lookahead test: does a feature at time t use anything from after t?

Why this matters: a feature that peeks at the future even by one bar makes a backtest look
brilliant and then fails live. Peeking is easy to do by accident (a centered rolling
window, a session high computed over the whole day, a `shift(-1)`, filling NaNs backwards,
normalising by a full-sample mean). This test catches all of those mechanically.

The idea, two checks per cut point t:
1. Truncation: compute the feature on data up to t only. Values at or before t must equal
   the values computed on the full data.
2. Perturbation: scramble every numeric value after t. Values at or before t must not move.

Either check failing means the feature at t depends on data after t.

Contract for the feature function:
    fn(bars: pd.DataFrame) -> pd.Series | pd.DataFrame
    - `bars` is sorted by `ts`, one row per bar (row t is known at the close of bar t);
    - the output has one row per input row, in the same order (same index).

Usage in a test:

    from btcmr.testing.lookahead import assert_no_lookahead
    from btcmr.testing.synthetic import synthetic_bars

    def test_session_vwap_has_no_lookahead():
        assert_no_lookahead(session_vwap, synthetic_bars(days=3))
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

FeatureFn = Callable[[pd.DataFrame], pd.Series | pd.DataFrame]


class LookaheadError(AssertionError):
    """Raised when a feature value depends on data from after its own time."""


def _as_frame(out: pd.Series | pd.DataFrame) -> pd.DataFrame:
    return out.to_frame() if isinstance(out, pd.Series) else out


def _first_difference(a: pd.DataFrame, b: pd.DataFrame, rtol: float) -> tuple[int, str] | None:
    """Position and column of the first value that differs (NaN equals NaN)."""
    for col in a.columns:
        x, y = a[col].to_numpy(), b[col].to_numpy()
        if np.issubdtype(x.dtype, np.number) and np.issubdtype(y.dtype, np.number):
            same = np.isclose(x, y, rtol=rtol, atol=0, equal_nan=True)
        else:
            same = (pd.isna(x) & pd.isna(y)) | (x == y)
        bad = np.flatnonzero(~np.asarray(same, dtype=bool))
        if len(bad):
            return int(bad[0]), col
    return None


def _perturb_after(bars: pd.DataFrame, i: int, rng: np.random.Generator) -> pd.DataFrame:
    """Copy of bars where every numeric value in rows after position i is scrambled."""
    out = bars.copy()
    numeric = out.select_dtypes(include="number").columns
    n_after = len(out) - i - 1
    if n_after > 0 and len(numeric):
        noise = rng.uniform(0.5, 1.5, size=(n_after, len(numeric)))
        block = out.iloc[i + 1 :][numeric].to_numpy(dtype=float) * noise + rng.normal(
            0, 1, size=noise.shape
        )
        for k, col in enumerate(numeric):
            values = out[col].to_numpy(dtype=float, copy=True)
            values[i + 1 :] = block[:, k]
            out[col] = values
    return out


def assert_no_lookahead(
    fn: FeatureFn,
    bars: pd.DataFrame,
    n_cuts: int = 12,
    seed: int = 0,
    rtol: float = 1e-9,
    min_history: int = 1,
    cuts_at: list[str] | None = None,
) -> None:
    """Fail loudly if `fn` uses future data. See module docstring for the contract.

    Args:
        fn: the feature function under test.
        bars: test data, sorted by `ts`. Use real bars or `synthetic_bars`.
        n_cuts: number of random cut points t to test (plus the first and last allowed).
        seed: random seed, so a failure is reproducible.
        rtol: relative tolerance for float comparison (cumulative sums can differ in the
            last digits when computed on different lengths).
        min_history: earliest cut position, for features that need some warm-up rows.
        cuts_at: extra cut times (e.g. "2024-01-23 02:00"), always tested on top of the
            random ones. Use them for moments where a leak would show, such as the middle
            of a reference window. Random cuts alone can miss them.
    """
    if not bars["ts"].is_monotonic_increasing:
        raise ValueError("bars must be sorted by ts")
    bars = bars.reset_index(drop=True)
    full = _as_frame(fn(bars)).reset_index(drop=True)
    if len(full) != len(bars):
        raise ValueError(f"feature returned {len(full)} rows for {len(bars)} input rows")

    rng = np.random.default_rng(seed)
    last = len(bars) - 2  # need at least one row after the cut
    cuts = {min_history, last, *rng.integers(min_history, last + 1, size=n_cuts)}
    for when in cuts_at or []:
        cuts.add(int(np.searchsorted(bars["ts"].to_numpy(), np.datetime64(pd.Timestamp(when)))))
    cuts = sorted(c for c in cuts if 0 <= c <= last)
    for i in cuts:
        t = bars["ts"].iloc[i]
        truncated = _as_frame(fn(bars.iloc[: i + 1].copy())).reset_index(drop=True)
        diff = _first_difference(full.iloc[: i + 1], truncated, rtol)
        if diff is not None:
            row, col = diff
            raise LookaheadError(
                f"Truncation check failed: column {col!r} at ts={bars['ts'].iloc[row]} "
                f"changes when data after ts={t} is removed. "
                f"Full data: {full[col].iloc[row]!r}, truncated: {truncated[col].iloc[row]!r}."
            )
        perturbed = _as_frame(fn(_perturb_after(bars, i, rng))).reset_index(drop=True)
        diff = _first_difference(full.iloc[: i + 1], perturbed.iloc[: i + 1], rtol)
        if diff is not None:
            row, col = diff
            raise LookaheadError(
                f"Perturbation check failed: column {col!r} at ts={bars['ts'].iloc[row]} "
                f"changes when data after ts={t} is altered."
            )
