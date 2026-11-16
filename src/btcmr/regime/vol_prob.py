"""Probability of a volatile day (D11a, 24h range >= ADR14): HAR + DVOL in the morning,
updated at 03:00, 05:00, 07:00 UTC (10:00, 12:00, 14:00 VN). Owner decision 2026-10-20
after the tests in research_log (morning HAR + DVOL; combined update at all three times,
option b). Coefficients are fit on ALL data from 2022 (holdout included, its testing job
done) and refit every quarter; the forward log is the clean check.

Inputs, all known at the time of the forecast:
    morning (00:00 UTC)  x1 = log(RV yesterday / base), x2 = log(mean RV 7 days / base),
                         x3 = log(mean RV 30 days / base), base = mean RV of the 14
                         previous weekdays; d1 = log(DVOL/100/sqrt(365) x open / ADR14),
                         d2 = log(DVOL now / DVOL 3 days ago). RV = sum of squared 5m log
                         returns over the UTC day.
    update at h          prior = logit of the morning probability, u = log(range so far /
                         ADR14), r = log(RV so far x 24 / h / base), v = log(DVOL at h /
                         DVOL at 00:00).

Range forecast for the Session SL (owner 2026-11-12, research_log "Session SL from HAR +
DVOL"): the same morning inputs in an OLS on log(24h range / ADR14), the continuous version of
the volatile target; forecast range % = ADR14 % x exp(yhat). TradeVault's min SL = k x this x
the session weight. Fit with the logit, on the same days.

    uv run python -m btcmr.regime.vol_prob fit      # (re)fit and save the coefficients
"""

import argparse
import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import statsmodels.api as sm

from btcmr.bars.pipeline import load_bars
from btcmr.features.adr import adr_by_session, session_table
from btcmr.live import dvol as dvol_api
from btcmr.paths import DATA_DIR

MODEL_FILE = DATA_DIR / "research" / "vol_prob_model.json"
CHECKPOINTS = [4, 7, 10, 13]  # UTC: 11:00, 14:00, 17:00, 20:00 VN (owner 2026-10-21)
MORNING = ["x1", "x2", "x3", "d1", "d2"]
UPDATE = ["prior", "u", "r", "v"]
REFIT_DAYS = 91
# Research calibration (research_log 2026-10-21): weekdays 2022-01-31 .. 2026-10-19, each
# year scored by a model fit on the other years; "pre" rebuilt as made live. bins[i] =
# [days, share volatile] for P in CAL_EDGES[i] .. CAL_EDGES[i + 1]. Same table as TradeVault.
CAL_EDGES = [0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1]
CALIBRATION = {
    "pre": [[129, 0.178], [217, 0.3], [340, 0.338], [281, 0.434],
            [157, 0.497], [67, 0.687], [23, 0.739], [17, 0.882]],
    "morning": [[125, 0.144], [210, 0.319], [347, 0.354], [281, 0.409],
            [172, 0.523], [63, 0.619], [22, 0.818], [11, 1.0]],
    "h4": [[216, 0.199], [250, 0.236], [246, 0.337], [187, 0.39],
            [130, 0.515], [99, 0.646], [54, 0.852], [49, 0.939]],
    "h7": [[276, 0.167], [216, 0.292], [217, 0.295], [166, 0.367],
            [126, 0.508], [97, 0.619], [64, 0.859], [69, 0.986]],
    "h10": [[292, 0.195], [216, 0.25], [198, 0.242], [161, 0.41],
            [127, 0.528], [97, 0.619], [61, 0.852], [79, 0.975]],
    "h13": [[357, 0.176], [178, 0.174], [161, 0.292], [142, 0.394],
            [118, 0.525], [102, 0.637], [63, 0.762], [110, 0.991]],
}  # fmt: skip


def call_accuracy(p: float, kind: str) -> dict:
    """How often the call this P makes (volatile if P >= 0.5, else quiet) was right in the
    research data, at checkpoint `kind`, among days with P in the same bin."""
    i = next(j for j in range(len(CAL_EDGES) - 1) if p <= CAL_EDGES[j + 1] or j == 7)
    n, share = CALIBRATION[kind][i]
    return {"right": share if p >= 0.5 else 1 - share, "n": n,
            "lo": CAL_EDGES[i], "hi": CAL_EDGES[i + 1]}  # fmt: skip


# ---------------------------------------------------------------- inputs


def _rv_5m(bars: pd.DataFrame) -> pd.Series:
    """Squared 5m log returns, indexed by the 5m bucket start (return into its close)."""
    c5 = bars.set_index("ts")["close"].resample("5min").last()
    return np.log(c5).diff() ** 2


def daily_inputs(bars: pd.DataFrame, dvol_d: pd.Series) -> pd.DataFrame:
    """One row per UTC day in `bars`: morning inputs and the D11a label. A day's inputs use
    only data before 00:00 of that day; its label uses the day itself (training only)."""
    sessions = session_table(bars)
    adr = adr_by_session(sessions)
    r2 = _rv_5m(bars)
    rv = r2.groupby(r2.index.floor("D")).sum(min_count=200).reindex(sessions.index)
    wk = rv[sessions["is_weekday"]]
    base = wk.shift(1).rolling(14, min_periods=14).mean().reindex(sessions.index).ffill()
    d = pd.DataFrame(index=sessions.index)
    d["open"], d["range"] = sessions["open"], sessions["range"]
    d["is_weekday"], d["adr14"] = sessions["is_weekday"], adr["adr14"]
    d["base"] = base
    d["x1"] = np.log(rv.shift(1) / base)
    d["x2"] = np.log(rv.shift(1).rolling(7, min_periods=7).mean() / base)
    d["x3"] = np.log(rv.shift(1).rolling(30, min_periods=30).mean() / base)
    now = dvol_d.reindex(d.index)  # known at 00:00 of the day
    ago = dvol_d.reindex(d.index - pd.Timedelta(days=3))
    d["d1"] = np.log(
        now.to_numpy() / 100 / np.sqrt(365) * d["open"].to_numpy() / d["adr14"].to_numpy()
    )
    d["d2"] = np.log(now.to_numpy() / ago.to_numpy())
    d["volatile"] = (d["range"] / d["adr14"] >= 1.0).astype(float)
    return d


def update_inputs(bars: pd.DataFrame, day: pd.Timestamp, h: int, row: pd.Series,
                  dvol_h: pd.Series, r2: pd.Series | None = None) -> dict:  # fmt: skip
    """u, r, v for `day` at h hours, from bars before day + h only. `r2` (squared 5m
    returns of `bars`) may be passed in to avoid recomputing it in loops."""
    cut = day + pd.Timedelta(hours=h)
    ts = bars["ts"].to_numpy()
    lo, hi = np.searchsorted(ts, np.datetime64(day)), np.searchsorted(ts, np.datetime64(cut))
    s = bars.iloc[lo:hi]
    if r2 is None:
        r2 = _rv_5m(bars.iloc[:hi])
    rv_so_far = r2[(r2.index >= day) & (r2.index < cut)].sum()
    return {
        "u": float(np.log((s["high"].max() - s["low"].min()) / row["adr14"])),
        "r": float(np.log(rv_so_far * 24 / h / row["base"])),
        "v": float(np.log(dvol_api.known_at(dvol_h, cut) / dvol_api.known_at(dvol_h, day))),
    }


# ---------------------------------------------------------------- fitting


def _logit_fit(df: pd.DataFrame, cols: list[str]) -> dict:
    mu, sd = df[cols].mean(), df[cols].std().replace(0, 1)
    m = sm.Logit(df["volatile"], sm.add_constant((df[cols] - mu) / sd)).fit(disp=0, maxiter=200)
    return {"cols": cols, "mean": mu.to_dict(), "sd": sd.to_dict(),
            "params": m.params.to_dict(), "n": int(len(df))}  # fmt: skip


def _logit_predict(model: dict, x: dict | pd.DataFrame) -> np.ndarray:
    df = pd.DataFrame([x]) if isinstance(x, dict) else x
    z = model["params"]["const"] + sum(
        model["params"][c] * (df[c] - model["mean"][c]) / model["sd"][c] for c in model["cols"]
    )
    return np.asarray(1 / (1 + np.exp(-z)), float)


def training_frame(start: str = "2022-01-01") -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Daily inputs for every weekday with full inputs from `start` to the last stored day,
    plus the hourly DVOL and the bars-derived update inputs per checkpoint."""
    end = pd.Timestamp.utcnow().tz_localize(None).floor("D")
    dv_d = dvol_api.daily(pd.Timestamp(start) - pd.Timedelta(days=40), end)
    dv_h = dvol_api.hourly(pd.Timestamp(start) - pd.Timedelta(days=2), end)
    parts, ups = [], []
    for y in range(int(start[:4]), end.year + 1):
        lo = max(pd.Timestamp(start), pd.Timestamp(f"{y}-01-01") - pd.Timedelta(days=60))
        try:
            bars = load_bars(lo.date(), min(end, pd.Timestamp(f"{y}-12-31")).date())
        except FileNotFoundError:
            continue
        d = daily_inputs(bars.drop(columns=["cvd", "spot_cvd"], errors="ignore"), dv_d)
        d = d[(d.index.year == y) & d["is_weekday"]].dropna(subset=MORNING + ["volatile"])
        d = d[d.index + pd.Timedelta(days=1) <= bars["ts"].max() + pd.Timedelta(minutes=1)]
        bars = bars.reset_index(drop=True)
        r2 = _rv_5m(bars)
        for day, row in d.iterrows():
            for h in CHECKPOINTS:
                ups.append({"day": day, "h": h, **update_inputs(bars, day, h, row, dv_h, r2)})
        parts.append(d)
    return pd.concat(parts), dv_h, pd.DataFrame(ups)


def _range_fit(d: pd.DataFrame) -> dict:
    df = d.assign(y=np.log(d["range"] / d["adr14"])).replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=MORNING + ["y"])
    m = sm.OLS(df["y"], sm.add_constant(df[MORNING])).fit()
    return {"cols": MORNING, "params": m.params.to_dict(), "n": int(len(df))}


def range_pct(model: dict, x: dict, adr14: float, price: float) -> float:
    """Forecast 24h range of the day in % of price (Session SL, owner 2026-11-12)."""
    rm = model["range"]
    yhat = rm["params"]["const"] + sum(rm["params"][c] * x[c] for c in rm["cols"])
    return float(adr14 / price * 100 * np.exp(yhat))


# Expected range by session (owner 2026-11-16, TradeVault P(volatile) Details): Asia 07:00-14:00,
# Europe 14:00-20:30, US 20:30-07:00 UTC+7 = these UTC hours of the session day.
SESSION_HOURS = {"asia": (0.0, 7.0), "eu": (7.0, 13.5), "us": (13.5, 24.0)}
SHARE_DAYS = 30


def session_shares(bars: pd.DataFrame, before: pd.Timestamp, days: int = SHARE_DAYS) -> dict | None:
    """Mean (session range / day range) per session over the last `days` complete weekday UTC
    sessions that ended by `before` (00:00 UTC of a day). Uses only bars before `before`."""
    b = bars[bars["ts"] < before].set_index("ts")
    out = {k: [] for k in SESSION_HOURS}
    for day, g in b.groupby(b.index.floor("D")):
        if day.dayofweek >= 5 or len(g) < 1380:  # weekdays with (almost) every minute
            continue
        rng = g["high"].max() - g["low"].min()
        if not rng > 0:
            continue
        hrs = (g.index - day) / pd.Timedelta(hours=1)
        for k, (lo, hi) in SESSION_HOURS.items():
            s = g[(hrs >= lo) & (hrs < hi)]
            out[k].append((s["high"].max() - s["low"].min()) / rng if len(s) else np.nan)
    if min(len(v) for v in out.values()) < days:
        return None
    return {k: float(np.nanmean(v[-days:])) for k, v in out.items()}


def fit_range(d: pd.DataFrame | None = None) -> dict:
    """Add (or refresh) the range forecast in the saved model without refitting the logit."""
    if d is None:
        d, _, _ = training_frame_daily()
    model = load_model()
    model["range"] = _range_fit(d)
    MODEL_FILE.write_text(json.dumps(model, indent=2, default=float))
    return model


def training_frame_daily(start: str = "2022-01-01") -> tuple[pd.DataFrame, None, None]:
    """The daily part of training_frame (no intraday update inputs): enough for the range fit."""
    end = pd.Timestamp.utcnow().tz_localize(None).floor("D")
    dv_d = dvol_api.daily(pd.Timestamp(start) - pd.Timedelta(days=40), end)
    parts = []
    for y in range(int(start[:4]), end.year + 1):
        lo = max(pd.Timestamp(start), pd.Timestamp(f"{y}-01-01") - pd.Timedelta(days=60))
        try:
            bars = load_bars(lo.date(), min(end, pd.Timestamp(f"{y}-12-31")).date())
        except FileNotFoundError:
            continue
        d = daily_inputs(bars.drop(columns=["cvd", "spot_cvd"], errors="ignore"), dv_d)
        d = d[(d.index.year == y) & d["is_weekday"]].dropna(subset=MORNING + ["volatile"])
        d = d[d.index + pd.Timedelta(days=1) <= bars["ts"].max() + pd.Timedelta(minutes=1)]
        parts.append(d)
    return pd.concat(parts), None, None


def fit() -> dict:
    d, _, ups = training_frame()
    morning = _logit_fit(d, MORNING)
    # out-of-fold morning probability (by year) as the prior of the updates
    prior = pd.Series(np.nan, index=d.index)
    for y in sorted(set(d.index.year)):
        m = d.index.year == y
        prior[m] = _logit_predict(_logit_fit(d[~m], MORNING), d[m])
    p = prior.clip(1e-4, 1 - 1e-4)
    d["prior"] = np.log(p / (1 - p))
    updates = {}
    for h in CHECKPOINTS:
        u = ups[ups["h"] == h].set_index("day")
        df = d.join(u[["u", "r", "v"]], how="inner").replace([np.inf, -np.inf], np.nan)
        updates[str(h)] = _logit_fit(df.dropna(subset=UPDATE), UPDATE)
    model = {"fitted_at": datetime.now(UTC).isoformat(timespec="seconds"),
             "data_from": str(d.index.min().date()), "data_to": str(d.index.max().date()),
             "morning": morning, "updates": updates, "range": _range_fit(d)}  # fmt: skip
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    MODEL_FILE.write_text(json.dumps(model, indent=2, default=float))
    return model


def load_model() -> dict | None:
    return json.loads(MODEL_FILE.read_text()) if MODEL_FILE.exists() else None


def needs_refit(model: dict | None) -> bool:
    if model is None:
        return True
    if set(model["updates"]) != {str(h) for h in CHECKPOINTS}:  # checkpoints changed
        return True
    age = datetime.now(UTC) - datetime.fromisoformat(model["fitted_at"])
    return age.days >= REFIT_DAYS


# ---------------------------------------------------------------- live


def provisional_prob(bars: pd.DataFrame, now: pd.Timestamp, model: dict | None = None) -> dict:
    """Provisional morning probability for the NEXT session, made before it opens (owner
    2026-10-20: wanted by 05:50 VN; the official one stays at 07:05 VN).

    Approximations, against the official inputs at 00:00 UTC: the current UTC day is not
    over, so its RV is its RV so far scaled to 24 hours; DVOL is the latest hourly value
    known now; the open is the last price; ADR14 is the current session's (the next one
    would add today's range, not known yet). Uses only bars before `now`.
    """
    model = model or load_model()
    if model is None:
        return {"ok": False}
    day = now.floor("D") + pd.Timedelta(days=1)  # the session being forecast
    past = bars[bars["ts"] < now]
    sessions = session_table(past)
    adr = adr_by_session(sessions)
    r2 = _rv_5m(past)
    rv = r2.groupby(r2.index.floor("D")).sum(min_count=1).reindex(sessions.index)
    today = now.floor("D")
    hours = (now - today) / pd.Timedelta(hours=1)
    if today not in rv.index or hours < 12:
        return {"ok": False}
    rv.loc[today] = rv.loc[today] * 24 / hours  # the day so far, scaled to 24 hours
    wk = rv[sessions["is_weekday"]]
    base = wk.tail(14).mean() if len(wk) >= 14 else np.nan
    dv_h = dvol_api.hourly(now - pd.Timedelta(days=4), now)
    dv_now = dvol_api.known_at(dv_h, now)
    dv_ago = dvol_api.known_at(dv_h, now - pd.Timedelta(days=3))
    adr14 = float(adr.loc[today, "adr14"])
    x = {
        "x1": float(np.log(rv.loc[today] / base)),
        "x2": float(np.log(rv.tail(7).mean() / base)),
        "x3": float(np.log(rv.tail(30).mean() / base)) if len(rv.dropna()) >= 30 else np.nan,
        "d1": float(np.log(dv_now / 100 / np.sqrt(365) * float(past["close"].iloc[-1]) / adr14)),
        "d2": float(np.log(dv_now / dv_ago)),
    }
    if any(not np.isfinite(v) for v in x.values()):
        return {"ok": False}
    price = float(past["close"].iloc[-1])
    rng = range_pct(model, x, adr14, price) if "range" in model else None
    return {"ok": True, "day": day, "p": float(_logit_predict(model["morning"], x)[0]),
            "inputs": x, "range_pct": rng, "adr14": adr14, "price": price,
            "shares": session_shares(past, today)}  # fmt: skip


def morning_prob(bars: pd.DataFrame, day: pd.Timestamp, model: dict | None = None) -> dict:
    """Morning probability for `day` from bars before its 00:00 (and DVOL then)."""
    model = model or load_model()
    if model is None:
        return {"ok": False}
    dv_d = dvol_api.daily(day - pd.Timedelta(days=10), day + pd.Timedelta(days=1))
    d = daily_inputs(bars[bars["ts"] < day + pd.Timedelta(days=1)], dv_d)
    if day not in d.index or d.loc[day, MORNING].isna().any():
        return {"ok": False}
    row = d.loc[day]
    x = {c: float(row[c]) for c in MORNING}
    rng = range_pct(model, x, float(row["adr14"]), float(row["open"])) if "range" in model else None
    return {"ok": True, "p": float(_logit_predict(model["morning"], x)[0]), "inputs": x,
            "row": row, "range_pct": rng}  # fmt: skip


def update_prob(bars: pd.DataFrame, day: pd.Timestamp, h: int, model: dict | None = None) -> dict:
    """Updated probability at h hours, from bars before day + h (and DVOL then)."""
    model = model or load_model()
    # the morning inputs need the session's opening price (first 1m bar, known at 00:00);
    # nothing later of the day is used by them
    am = morning_prob(bars[bars["ts"] <= day], day, model) if model else {"ok": False}
    if not am["ok"] or str(h) not in model["updates"]:
        return {"ok": False}
    dv_h = dvol_api.hourly(day - pd.Timedelta(hours=2), day + pd.Timedelta(hours=h))
    x = update_inputs(bars, day, h, am["row"], dv_h)
    p0 = min(max(am["p"], 1e-4), 1 - 1e-4)
    x["prior"] = float(np.log(p0 / (1 - p0)))
    if any(not np.isfinite(v) for v in x.values()):
        return {"ok": False}
    return {"ok": True, "p": float(_logit_predict(model["updates"][str(h)], x)[0]),
            "p_morning": am["p"], "inputs": x}  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="vol_prob")
    parser.add_argument("command", choices=["fit", "fit-range"])
    a = parser.parse_args(argv)
    if a.command == "fit-range":
        m = fit_range()
        print("range n", m["range"]["n"], {k: round(v, 3) for k, v in m["range"]["params"].items()})
        return
    m = fit()
    print(json.dumps({k: m[k] for k in ("fitted_at", "data_from", "data_to")}))
    print(
        "morning n", m["morning"]["n"], {k: round(v, 3) for k, v in m["morning"]["params"].items()}
    )
    for h, u in m["updates"].items():
        print(f"update {h}h n", u["n"], {k: round(v, 3) for k, v in u["params"].items()})


if __name__ == "__main__":
    main()
