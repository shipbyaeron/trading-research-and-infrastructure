"""Extended pre-session model of a volatile day (pre-registered 2026-10-20, research_log).

HAR inputs plus macro days, DVOL, options expiry, pre-open variance, NR7, OI build,
funding deviation and day of week, in ONE logistic regression. In-sample: leave-one-year-
out 2022-2025. Holdout (2025-10-01 .. 2026-09-30): used once, fit on all in-sample years.

    uv run python -m btcmr.research.vol_model
"""

import httpx
import numpy as np
import pandas as pd
import statsmodels.api as sm

from btcmr.bars.pipeline import load_bars
from btcmr.config import load_params
from btcmr.paths import PROJECT_ROOT
from btcmr.regime.fuel import _max_build
from btcmr.regime.labels import realized_regimes

IN_YEARS = [2022, 2023, 2024, 2025]
HOLDOUT = ("2025-10-01", "2026-09-30")
LAG = pd.Timedelta(seconds=180)
GROUPS = {
    "HAR": ["x1", "x2", "x3"],
    "macro": ["cpi", "nfp", "fomc"],
    "DVOL": ["d1", "d2"],
    "expiry": ["exp_m", "exp_q"],
    "pre-open RV": ["pre"],
    "NR7": ["nr7"],
    "OI / funding": ["oi_build", "fund_dev"],
    "weekday": ["mon", "tue", "thu", "fri"],
}
FEATURES = [f for g in GROUPS.values() for f in g]


# ---------------------------------------------------------------- data


def load_days(end: str) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Per-day D11a frame and per-day RV / pre-open RV; Binance OI snapshots and funding."""
    regs, rvs, pres, ois, funds = [], [], [], [], []
    for y in range(2022, int(end[:4]) + 1):
        start = f"{y - 1}-10-01" if y > 2022 else "2022-01-01"
        stop = min(pd.Timestamp(end), pd.Timestamp(f"{y}-12-31")).strftime("%Y-%m-%d")
        b = load_bars(start, stop).drop(columns=["cvd", "spot_cvd"]).reset_index(drop=True)
        reg = realized_regimes(b)
        regs.append(reg[(reg.index >= f"{y}-01-01") & (reg.index <= stop)])
        c5 = b.set_index("ts")["close"].resample("5min").last()
        r2 = np.log(c5).diff() ** 2
        rvs.append(r2.groupby(r2.index.floor("D")).sum(min_count=200))
        late = r2[r2.index.hour >= 18]
        pres.append(late.groupby(late.index.floor("D")).sum(min_count=50) * 4)
        snaps = b.dropna(subset=["oi"]).drop_duplicates("oi_snapshot_ts")
        ois.append(pd.Series(snaps["oi"].to_numpy(), index=snaps["oi_snapshot_ts"].to_numpy()))
        f = b.dropna(subset=["funding_rate"]).drop_duplicates("funding_rate", keep="first")
        funds.append(pd.Series(f["funding_rate"].to_numpy(), index=f["ts"].to_numpy()))

    def cat(parts):
        s = pd.concat(parts)
        return s[~s.index.duplicated()].sort_index()

    return cat(regs), cat(rvs), cat(pres), cat(ois), cat(funds)


def dvol_daily() -> pd.Series:
    """Deribit BTC DVOL daily close, indexed by the UTC day it closes."""
    rows, t = [], int(pd.Timestamp("2021-06-01", tz="UTC").timestamp() * 1000)
    end = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    with httpx.Client(timeout=30) as c:
        while t < end:
            url = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
            stop = min(end, t + 900 * 86400000)
            q = {"currency": "BTC", "start_timestamp": t, "end_timestamp": stop, "resolution": "1D"}
            r = c.get(url, params=q).json()["result"]["data"]
            if not r:
                break
            rows += r
            t = int(r[-1][0]) + 86400000
    s = pd.Series({pd.to_datetime(int(x[0]), unit="ms"): float(x[4]) for x in rows}).sort_index()
    return s[~s.index.duplicated()]


def macro_days() -> pd.DataFrame:
    cal = pd.read_csv(PROJECT_ROOT / "config" / "macro_calendar.csv", parse_dates=["date"])
    return cal.pivot_table(index="date", columns="event", values="event", aggfunc="size").notna()


def last_friday(d: pd.Timestamp) -> bool:
    return d.dayofweek == 4 and (d + pd.Timedelta(days=7)).month != d.month


# ---------------------------------------------------------------- features (as known at 00:00 UTC)


def features(reg, rv, pre, oi, fund, dvol, macro) -> pd.DataFrame:
    d = reg.copy()
    days = d.index
    rv = rv.reindex(days)
    wk_rv = rv[d["is_weekday"]]
    base = wk_rv.shift(1).rolling(14, min_periods=14).mean().reindex(days).ffill()
    x = pd.DataFrame(index=days)
    x["x1"] = np.log(rv.shift(1) / base)
    x["x2"] = np.log(rv.shift(1).rolling(7, min_periods=7).mean() / base)
    x["x3"] = np.log(rv.shift(1).rolling(30, min_periods=30).mean() / base)
    for ev, col in (("CPI", "cpi"), ("NFP", "nfp"), ("FOMC", "fomc")):
        x[col] = days.isin(macro.index[macro.get(ev, pd.Series(False, index=macro.index))]).astype(
            float
        )
    dv_prev = dvol.reindex(
        days - pd.Timedelta(days=1)
    ).to_numpy()  # yesterday's close = value at 00:00
    dv_prev4 = dvol.reindex(days - pd.Timedelta(days=4)).to_numpy()
    open_px = d["open"].to_numpy()
    implied_move = dv_prev / 100 / np.sqrt(365) * open_px
    x["d1"] = np.log(implied_move / d["adr14"].to_numpy())
    x["d2"] = np.log(dv_prev / dv_prev4)
    x["exp_m"] = np.array([last_friday(t) for t in days], float)
    x["exp_q"] = (x["exp_m"].astype(bool) & days.month.isin([3, 6, 9, 12])).astype(float)
    x["pre"] = np.log(pre.reindex(days - pd.Timedelta(days=1)).to_numpy() / base.to_numpy())
    rng = d.loc[d["is_weekday"], "range"]
    nr7 = (rng <= rng.rolling(7, min_periods=7).min()).shift(1)  # yesterday narrowest of 7
    x["nr7"] = nr7.reindex(days).ffill().fillna(False).astype(float)
    # OI build (D14b statistic on Binance OI) and funding deviation, as known at the open
    known = pd.Series(oi.to_numpy(), index=oi.index + LAG)
    builds, ki = {}, known.index.to_numpy()
    for t in days:
        lo = np.searchsorted(ki, np.datetime64(t - pd.Timedelta(hours=24)), side="right")
        hi = np.searchsorted(ki, np.datetime64(t), side="right")
        mb = _max_build(known.iloc[lo:hi])
        builds[t] = mb[0] if mb else np.nan
    b = pd.Series(builds)
    x["oi_build"] = [(b[(b.index < t) & (b.index >= t - pd.Timedelta(days=60))] <= b[t]).mean()
                     if np.isfinite(b[t]) else np.nan for t in days]  # fmt: skip
    f_known = fund[fund.index < days.max() + pd.Timedelta(days=1)]
    dev = []
    for t in days:
        h = f_known[(f_known.index < t) & (f_known.index >= t - pd.Timedelta(days=60))]
        dev.append(abs((h <= h.iloc[-1]).mean() - 0.5) if len(h) > 20 else np.nan)
    x["fund_dev"] = dev
    for k, name in ((0, "mon"), (1, "tue"), (3, "thu"), (4, "fri")):
        x[name] = (days.dayofweek == k).astype(float)
    x["volatile"] = d["volatile"].astype(float)
    x["is_weekday"] = d["is_weekday"]
    x["rule"] = (d["adr_used_prev"] >= 1.5).astype(float)
    return x


# ---------------------------------------------------------------- model


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> np.ndarray:
    mu, sd = train[cols].mean(), train[cols].std().replace(0, 1)
    xt = sm.add_constant((train[cols] - mu) / sd, has_constant="add")
    m = sm.Logit(train["volatile"], xt).fit(disp=0, maxiter=200)
    xs = sm.add_constant((test[cols] - mu) / sd, has_constant="add")
    return np.asarray(m.predict(xs)), m


def score(df: pd.DataFrame, p: np.ndarray, base_rate: float) -> dict:
    vol = df["volatile"].to_numpy().astype(bool)
    pred = p >= 0.5
    return {"n": len(df), "hit": (pred == vol).mean(), "quiet": 1 - vol.mean(),
            "brier": ((p - vol) ** 2).mean(), "brier_base": ((base_rate - vol) ** 2).mean(),
            "caught": pred[vol].mean() if vol.any() else np.nan, "called": pred.mean()}  # fmt: skip


def loyo(x: pd.DataFrame, cols: list[str]) -> pd.Series:
    out = pd.Series(np.nan, index=x.index)
    for y in IN_YEARS:
        test = x.index.year == y
        out[test], _ = fit_predict(x[~test], x[test], cols)
    return out


def main() -> None:
    end = HOLDOUT[1]
    reg, rv, pre, oi, fund = load_days(end)
    x = features(reg, rv, pre, oi, fund, dvol_daily(), macro_days())
    x = x[x["is_weekday"]].dropna(subset=FEATURES)
    ins = x[(x.index >= "2022-01-03") & (x.index <= load_params()["research"]["insample_end"])]
    hold = x[(x.index >= HOLDOUT[0]) & (x.index <= HOLDOUT[1])]
    pd.set_option("display.width", 160)

    def report(name, df, p, base_rate):
        s = score(df, p, base_rate)
        print(
            f"{name:<22} n {s['n']}  hit {s['hit']:.3f}  quiet {s['quiet']:.3f}  "
            f"Brier {s['brier']:.4f} vs {s['brier_base']:.4f}  caught {s['caught']:.2f}"
        )
        return s

    print("== IN-SAMPLE, leave-one-year-out")
    p_full = loyo(ins, FEATURES)
    p_har = loyo(ins, GROUPS["HAR"])
    rate = ins["volatile"].mean()
    report("150% rule", ins, ins["rule"].to_numpy(), rate)
    report("HAR", ins, p_har.to_numpy(), rate)
    s = report("Extended model", ins, p_full.to_numpy(), rate)
    for y in IN_YEARS:
        m = ins.index.year == y
        v = ins["volatile"][m].astype(bool)
        print(f"   {y}: hit {((p_full[m] >= 0.5) == v).mean():.3f} vs quiet {1 - v.mean():.3f}")
    calib = pd.DataFrame({"p": p_full, "v": ins["volatile"]})
    print(calib.groupby(pd.cut(calib["p"], [0, .2, .35, .5, .65, .8, 1]), observed=True)["v"]
          .agg(["mean", "size"]).round(3).to_string())  # fmt: skip
    print("\n   drop-one change in LOYO Brier (positive = the group helps):")
    for g, cols in GROUPS.items():
        if g == "HAR":
            continue
        rest = [c for c in FEATURES if c not in cols]
        pb = loyo(ins, rest)
        print(f"   {g:<14} {((pb - ins['volatile']) ** 2).mean() - s['brier']:+.4f}")
    _, m_all = fit_predict(ins, ins.iloc[:5], FEATURES)
    print("\n   standardized coefficients (fit on all in-sample):")
    print(m_all.params.round(3).to_string())

    print("\n== HOLDOUT (used once)", HOLDOUT, "base rate from in-sample")
    report("150% rule", hold, hold["rule"].to_numpy(), rate)
    report("HAR", hold, fit_predict(ins, hold, GROUPS["HAR"])[0], rate)
    report("Extended model", hold, fit_predict(ins, hold, FEATURES)[0], rate)


if __name__ == "__main__":
    main()
