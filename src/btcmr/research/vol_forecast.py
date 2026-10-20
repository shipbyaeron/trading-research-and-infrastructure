"""Pre-session forecast of a volatile day: HAR and Markov switching (pre-registered
2026-10-20, research_log). Target: D11a volatility label (24h range / ADR14 >= 1),
weekdays 2022-01-03 .. 2025-09-30. Leave-one-year-out; information up to the previous day.

    uv run python -m btcmr.research.vol_forecast
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from btcmr.bars.pipeline import load_bars
from btcmr.config import load_params
from btcmr.regime.labels import realized_regimes

YEARS = [2022, 2023, 2024, 2025]


def daily_frame() -> pd.DataFrame:
    """One row per UTC day: D11a fields and the day's realized variance (5m returns)."""
    end = load_params()["research"]["insample_end"]
    regs, rvs = [], []
    for y in YEARS:
        start = f"{y - 1}-11-01" if y > 2022 else "2022-01-01"
        stop = end if y == 2025 else f"{y}-12-31"
        b = load_bars(start, stop).drop(columns=["cvd", "spot_cvd"]).reset_index(drop=True)
        reg = realized_regimes(b)
        regs.append(reg[(reg.index >= f"{y}-01-01") & (reg.index <= stop)])
        c5 = b.set_index("ts")["close"].resample("5min").last()
        r = np.log(c5).diff()
        rv = (r**2).groupby(r.index.floor("D")).sum(min_count=200)
        rvs.append(rv)
    d = pd.concat(regs)
    d = d[~d.index.duplicated()]
    rv = pd.concat(rvs)
    rv = rv[~rv.index.duplicated()].sort_index()
    d["rv"] = rv.reindex(d.index)
    return d.sort_index()


def har_features(d: pd.DataFrame) -> pd.DataFrame:
    """x1..x3 for each day, from RV of earlier days only, scaled by the 14-weekday base."""
    rv = d["rv"]
    wk = rv[d["is_weekday"]]
    base = wk.shift(1).rolling(14, min_periods=14).mean().reindex(d.index).ffill()
    x = pd.DataFrame(index=d.index)
    x["x1"] = np.log(rv.shift(1) / base)
    x["x2"] = np.log(rv.shift(1).rolling(7, min_periods=7).mean() / base)
    x["x3"] = np.log(rv.shift(1).rolling(30, min_periods=30).mean() / base)
    return x


def har_predict(d: pd.DataFrame) -> pd.Series:
    x = har_features(d)
    df = pd.concat([x, d[["volatile", "is_weekday"]]], axis=1).dropna()
    df = df[df["is_weekday"]]
    out = pd.Series(np.nan, index=df.index)
    for y in YEARS:
        test = df.index.year == y
        xs = sm.add_constant(df.loc[~test, ["x1", "x2", "x3"]])
        m = sm.Logit(df.loc[~test, "volatile"].astype(float), xs).fit(disp=0)
        out[test] = m.predict(sm.add_constant(df.loc[test, ["x1", "x2", "x3"]], has_constant="add"))
    return out


def _filter_forecast(y: np.ndarray, mu, sig, trans) -> np.ndarray:
    """Hamilton filter; returns P(volatile on t) using information up to t-1.
    trans[i, j] = P(S_t = j | S_{t-1} = i)."""
    evals, evecs = np.linalg.eig(trans.T)
    pi = np.real(evecs[:, np.argmin(abs(evals - 1))])
    filt = pi / pi.sum()
    p_hi = 1 - norm.cdf((0 - mu) / sig)  # P(y >= 0 | state)
    out = np.empty(len(y))
    for t, yt in enumerate(y):
        pred = filt @ trans
        out[t] = pred @ p_hi
        lik = norm.pdf(yt, mu, sig)
        f = pred * lik
        filt = f / f.sum() if f.sum() > 0 else pred
    return out


def ms_predict(d: pd.DataFrame, k: int) -> pd.Series:
    w = d[d["is_weekday"] & d["adr14"].notna()]
    yv = np.log(w["range"] / w["adr14"]).replace([np.inf, -np.inf], np.nan).dropna()
    out = pd.Series(np.nan, index=yv.index)
    for yr in YEARS:
        test = yv.index.year == yr
        res = MarkovRegression(yv[~test].to_numpy(), k_regimes=k, trend="c",
                               switching_variance=True).fit(disp=False, search_reps=20)  # fmt: skip
        par = dict(zip(res.model.param_names, np.asarray(res.params), strict=True))
        mu = np.array([par[f"const[{i}]"] for i in range(k)])
        sig = np.sqrt([par[f"sigma2[{i}]"] for i in range(k)])
        # regime_transition[j, i] = P(S_t = j | S_{t-1} = i): transposed to rows = from
        trans = res.regime_transition[:, :, 0].T
        order = np.argsort(mu)
        mu, sig, trans = mu[order], sig[order], trans[np.ix_(order, order)]
        prob = _filter_forecast(yv.to_numpy(), mu, sig, trans)
        out[test] = prob[test]
        print(f"  MS{k} fit without {yr}: means {np.round(np.exp(mu), 2)} x ADR, "
              f"stay {np.round(np.diag(trans), 2)}")  # fmt: skip
    return out


def evaluate(name: str, p: pd.Series, d: pd.DataFrame) -> dict:
    df = pd.concat([p.rename("p"), d["volatile"]], axis=1).dropna()
    df["pred"] = df["p"] >= 0.5
    df["vol"] = df["volatile"].astype(bool)
    hit = (df["pred"] == df["vol"]).mean()
    base = {}
    brier, brier0 = [], []
    for y in YEARS:
        s = df[df.index.year == y]
        rate = df[df.index.year != y]["vol"].mean()  # base rate from the other years
        brier.append(((s["p"] - s["vol"]) ** 2).sum())
        brier0.append(((rate - s["vol"]) ** 2).sum())
        base[y] = ((s["pred"] == s["vol"]).mean(), 1 - s["vol"].mean())
    return {"model": name, "n": len(df), "hit": hit, "always_quiet": 1 - df["vol"].mean(),
            "brier": sum(brier) / len(df), "brier_base": sum(brier0) / len(df),
            "caught": df.loc[df["vol"], "pred"].mean(), "called": df["pred"].mean(),
            "years_beat_quiet": sum(h > q for h, q in base.values()), "by_year": base,
            "calib": df.groupby(pd.cut(df["p"], [0, .2, .35, .5, .65, .8, 1]), observed=True)
                       ["vol"].agg(["mean", "size"])}  # fmt: skip


def main() -> None:
    np.random.seed(0)  # the MS fits try random starting values: keep runs reproducible
    d = daily_frame()
    wk = d[d["is_weekday"] & d["adr_used_prev"].notna()]
    rule = (wk["adr_used_prev"] >= 1.5).astype(float)
    results = [evaluate("150% rule", rule, d), evaluate("HAR", har_predict(d), d)]
    for k in (2, 3):
        results.append(evaluate(f"MS{k}", ms_predict(d, k), d))
    for r in results:
        print(f"\n== {r['model']}: n {r['n']}  hit {r['hit']:.3f}  always-quiet "
              f"{r['always_quiet']:.3f}  Brier {r['brier']:.4f} vs base {r['brier_base']:.4f}  "
              f"volatile days caught {r['caught']:.2f}  called volatile {r['called']:.2f}  "
              f"years beating quiet {r['years_beat_quiet']}/4")  # fmt: skip
        for y, (h, q) in r["by_year"].items():
            print(f"   {y}: hit {h:.3f} vs quiet {q:.3f}")
        print(r["calib"].round(3).to_string())


if __name__ == "__main__":
    main()
