"""Volatile-day label G3 (research_log 2026-10-16): information only, never a gate.

G1 = ADR used so far >= regime_forecast.nowcast_bins[1] (0.6), at that moment;
G2 = yesterday's ADR usage >= regime_forecast.adr_prev_bins[1] (1.5);
G3 = G1 or G2. It failed its test narrowly (t 1.89 < 2), so the desk shows it on alerts
and in the report to build forward evidence; nothing is blocked on it.
"""

import math

from btcmr.config import load_params


def vol_label(used_so_far: float, used_prev: float) -> dict:
    rf = load_params()["regime_forecast"]
    ok = lambda x: x is not None and not (isinstance(x, float) and math.isnan(x))  # noqa: E731
    g1 = ok(used_so_far) and used_so_far >= rf["nowcast_bins"][1]
    g2 = ok(used_prev) and used_prev >= rf["adr_prev_bins"][1]
    return {"g1": bool(g1), "g2": bool(g2), "g3": bool(g1 or g2),
            "adr_so_far": float(used_so_far) if ok(used_so_far) else None,
            "adr_prev": float(used_prev) if ok(used_prev) else None}  # fmt: skip


def vol_line(v: dict) -> str:
    """One short report / alert line, e.g. 'G3 BẬT  ADR 72% · hqua 117%'. Information only."""
    pct = lambda x: "–" if x is None else f"{x:.0%}"  # noqa: E731
    state = "BẬT" if v["g3"] else "tắt"
    return f"G3 {state}  ADR {pct(v['adr_so_far'])} · hqua {pct(v['adr_prev'])}"
