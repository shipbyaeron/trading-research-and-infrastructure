"""Session SL: does a HAR + DVOL forecast of the day's size predict the stop's noise better
than ATR? (pre-registered 2026-11-12, research_log).

Target N_D = mean 30m true range (% of the previous close) in 09:00-17:00 VN of weekday D.
Predictors, both frozen at 00:00 UTC (07:00 VN) and both times the session weight w:
    A  ATR(100) of closed 30m candles, % of the last close (TradeVault stopRules.js)
    B  ADR14% x exp(yhat), yhat = OLS of log(range / ADR14) on the volatility model's
       morning inputs x1, x2, x3, d1, d2 (vol_prob.daily_inputs)
Score: RMSE of log(N_D) - log(c x predictor), c (and B's OLS) fit on the training years.

    uv run python -m btcmr.research.sl_forecast
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm

from btcmr.bars.pipeline import load_bars
from btcmr.config import load_params
from btcmr.live import dvol as dvol_api
from btcmr.paths import DATA_DIR
from btcmr.regime.vol_prob import MORNING, daily_inputs

ATR_N, W_DAYS, W_FROM, W_TO = 100, 30, 9, 17
OUT = DATA_DIR / "research" / "sl_forecast"


def candles_30m(bars: pd.DataFrame) -> pd.DataFrame:
    """Complete 30m candles (h, l, c) with their true range in % of the previous close."""
    g = bars.set_index("ts").resample("30min")
    c = pd.DataFrame({"h": g["high"].max(), "l": g["low"].min(), "c": g["close"].last(),
                      "n": g["close"].count()})  # fmt: skip
    c = c[c["n"] == 30]
    pc = c["c"].shift(1)
    ok = c.index.to_series().diff() == pd.Timedelta(minutes=30)
    tr = pd.concat([c["h"] - c["l"], (c["h"] - pc).abs(), (c["l"] - pc).abs()], axis=1).max(axis=1)
    c["tr_usd"] = tr.where(ok)
    c["tr_pct"] = (tr / pc * 100).where(ok)
    return c


def per_day(c: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """For each UTC day D: ATR% and w known at 00:00 UTC (closed candles before D only), and
    the target N_D from D's 02:00-10:00 UTC candles."""
    vn_slot = ((c.index.hour * 60 + c.index.minute + 7 * 60) % 1440) // 30
    out = []
    for d in days:
        past = c[c.index < d]  # a candle starting before 00:00 closes by 00:00: known
        tr = past["tr_usd"].dropna()
        atr = tr.iloc[-ATR_N:].mean() / past["c"].iloc[-1] * 100 if len(tr) >= ATR_N else np.nan
        win = past[past.index >= d - pd.Timedelta(days=W_DAYS)]
        m = (
            win["tr_pct"]
            .groupby(vn_slot[(c.index < d) & (c.index >= d - pd.Timedelta(days=W_DAYS))])
            .mean()
        )
        w = m.loc[W_FROM * 2 : W_TO * 2 - 1].mean() / m.mean() if m.notna().sum() == 48 else np.nan
        today = c[(c.index >= d + pd.Timedelta(hours=2)) & (c.index < d + pd.Timedelta(hours=10))]
        n = today["tr_pct"].mean() if today["tr_pct"].notna().sum() == 16 else np.nan
        out.append({"day": d, "atr": atr, "w": w, "noise": n})
    return pd.DataFrame(out).set_index("day")


def build(start: str = "2022-01-01", end: str = "2026-09-30") -> pd.DataFrame:
    dv = dvol_api.daily(
        pd.Timestamp(start) - pd.Timedelta(days=40), pd.Timestamp(end) + pd.Timedelta(days=1)
    )
    parts = []
    for y in range(int(start[:4]), int(end[:4]) + 1):
        lo = pd.Timestamp(f"{y}-01-01") - pd.Timedelta(days=60)
        hi = min(pd.Timestamp(end), pd.Timestamp(f"{y}-12-31"))
        bars = load_bars(max(lo, pd.Timestamp(start)).date(), hi.date())
        bars = bars.drop(columns=["cvd", "spot_cvd"], errors="ignore")
        d = daily_inputs(bars, dv)
        d = d[(d.index.year == y) & d["is_weekday"]]
        d = d.join(per_day(candles_30m(bars), d.index))
        parts.append(d)
    d = pd.concat(parts)
    d["adr_pct"] = d["adr14"] / d["open"] * 100
    d["y"] = np.log(d["range"] / d["adr14"])
    return d.replace([np.inf, -np.inf], np.nan).dropna(subset=MORNING + ["y", "atr", "w", "noise"])


def fit_b(train: pd.DataFrame):
    return sm.OLS(train["y"], sm.add_constant(train[MORNING])).fit()


def pred_b(model, df: pd.DataFrame) -> pd.Series:
    yhat = model.predict(sm.add_constant(df[MORNING], has_constant="add"))
    return df["adr_pct"] * np.exp(yhat)


def score(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Log errors on `test` of both predictors, everything fit on `train`."""
    ob = fit_b(train)
    res = {}
    for name, ptr, pte in [
        ("A_atr", train["atr"] * train["w"], test["atr"] * test["w"]),
        ("B_har_dvol", pred_b(ob, train) * train["w"], pred_b(ob, test) * test["w"]),
    ]:
        c = np.mean(np.log(train["noise"]) - np.log(ptr))  # scale fit on train only
        res[name] = np.log(test["noise"]) - np.log(pte) - c
        res[name + "_logp"] = np.log(pte)
    return res


def rmse(e) -> float:
    return float(np.sqrt(np.mean(np.square(e))))


def main() -> None:
    p = load_params()["research"]
    ins_end, ho_start, ho_end = p["insample_end"], p["holdout_start"], p["holdout_end"]
    d = build(end=ho_end)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_parquet(OUT / "days.parquet")
    ins = d[(d.index >= "2022-01-31") & (d.index <= ins_end)]
    errs = {"A_atr": [], "B_har_dvol": []}
    corr = {"A_atr": [], "B_har_dvol": []}
    for y in sorted(set(ins.index.year)):
        te = ins.index.year == y
        r = score(ins[~te], ins[te])
        for k in errs:
            errs[k].append(r[k])
            corr[k].append(pd.DataFrame({"p": r[k + "_logp"], "n": np.log(ins[te]["noise"])}))
    print(f"In-sample weekdays: {len(ins)}")
    for k in errs:
        e = pd.concat(errs[k])
        cc = pd.concat(corr[k]).corr().iloc[0, 1]
        print(f"  {k:11s} RMSE {rmse(e):.4f}  corr(log) {cc:.3f}")
    ob = fit_b(ins)
    print("  B coefficients (all in-sample):", ob.params.round(3).to_dict())
    return ins, d, ho_start, ho_end


if __name__ == "__main__":
    main()


def holdout() -> None:
    """Opened ONCE (pre-registration): everything fit on all in-sample, scored on the holdout."""
    p = load_params()["research"]
    d = pd.read_parquet(OUT / "days.parquet")
    ins = d[(d.index >= "2022-01-31") & (d.index <= p["insample_end"])]
    ho = d[(d.index >= p["holdout_start"]) & (d.index <= p["holdout_end"])]
    r = score(ins, ho)
    print(f"Holdout weekdays: {len(ho)}")
    for k in ("A_atr", "B_har_dvol"):
        cc = np.corrcoef(r[k + "_logp"], np.log(ho["noise"]))[0, 1]
        print(f"  {k:11s} RMSE {rmse(r[k]):.4f}  corr(log) {cc:.3f}")
