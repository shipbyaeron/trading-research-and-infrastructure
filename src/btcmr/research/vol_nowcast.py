"""Intraday update of the volatile-day probability (pre-registered 2026-10-20).

At 03:00, 05:00, 07:00 UTC: morning HAR + DVOL probability (out-of-fold) plus range and
realized variance so far and the DVOL change since the open, in a logistic regression per
checkpoint, leave-one-year-out; against the current nowcast bins.

    uv run python -m btcmr.research.vol_nowcast
"""

import httpx
import numpy as np
import pandas as pd

from btcmr.bars.pipeline import load_bars
from btcmr.config import load_params
from btcmr.research import vol_model as vm

CHECKPOINTS = [3, 5, 7]
BINS = [0.4, 0.6]


def dvol_hourly() -> pd.Series:
    rows, t = [], int(pd.Timestamp("2021-12-01", tz="UTC").timestamp() * 1000)
    end = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    url = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
    with httpx.Client(timeout=30) as c:
        while t < end:
            stop = min(end, t + 900 * 3600000)
            q = {
                "currency": "BTC",
                "start_timestamp": t,
                "end_timestamp": stop,
                "resolution": "3600",
            }
            rows += c.get(url, params=q).json()["result"]["data"]
            t = stop + 3600000
    s = pd.Series({pd.to_datetime(int(x[0]), unit="ms"): float(x[4]) for x in rows}).sort_index()
    return s[~s.index.duplicated()]


def intraday(end: str) -> pd.DataFrame:
    """Per day and checkpoint: range and realized variance from 00:00 to h (UTC)."""
    out = []
    for y in range(2022, int(end[:4]) + 1):
        stop = min(pd.Timestamp(end), pd.Timestamp(f"{y}-12-31")).strftime("%Y-%m-%d")
        b = load_bars(f"{y}-01-01", stop).set_index("ts")
        c5 = b["close"].resample("5min").last()
        r2 = np.log(c5).diff() ** 2
        day = b.index.floor("D")
        for h in CHECKPOINTS:
            m = (b.index - day) < pd.Timedelta(hours=h)
            g = b[m].groupby(day[m])
            rng = g["high"].max() - g["low"].min()
            mr = (r2.index - r2.index.floor("D")) < pd.Timedelta(hours=h)
            rv = r2[mr].groupby(r2.index[mr].floor("D")).sum()
            out.append(pd.DataFrame({"h": h, "range_so_far": rng, "rv_so_far": rv}))
    return pd.concat(out)


def main() -> None:
    end = load_params()["research"]["insample_end"]
    reg, rv, pre, oi, fund = vm.load_days(end)
    x = vm.features(reg, rv, pre, oi, fund, vm.dvol_daily(), vm.macro_days())
    x = x[x["is_weekday"]].dropna(subset=vm.FEATURES)
    x = x[(x.index >= "2022-01-03") & (x.index <= end)]
    prior = vm.loyo(x, vm.GROUPS["HAR"] + vm.GROUPS["DVOL"]).clip(1e-4, 1 - 1e-4)
    x["prior"] = np.log(prior / (1 - prior))
    # RV base (14 weekdays) as in the HAR features
    rvd = rv.reindex(reg.index)
    base = rvd[reg["is_weekday"]].shift(1).rolling(14, min_periods=14).mean()
    base = base.reindex(reg.index).ffill()
    dv = dvol_hourly()
    intra = intraday(end)
    for h in CHECKPOINTS:
        i = intra[intra["h"] == h].reindex(x.index)
        df = x.copy()
        df["u_raw"] = i["range_so_far"] / reg.loc[x.index, "adr14"]
        df["u"] = np.log(df["u_raw"])
        df["r"] = np.log(i["rv_so_far"] * 24 / h / base.reindex(x.index))
        # Deribit labels an hourly candle by its OPEN time and gives its close: the value
        # known at time T is the close of the candle opening at T - 1h (fixed 2026-10-20:
        # the first run read T + 1h, one hour of lookahead).
        hour = pd.Timedelta(hours=1)
        df["v"] = np.log(dv.reindex(x.index + pd.Timedelta(hours=h) - hour).to_numpy()
                         / dv.reindex(x.index - hour).to_numpy())  # fmt: skip
        df = df.dropna(subset=["prior", "u", "r", "v"])
        p = vm.loyo(df, ["prior", "u", "r", "v"])
        # benchmark: current nowcast bins, share volatile per bin from the other years
        bins = pd.cut(df["u_raw"], [-np.inf, *BINS, np.inf], labels=False)
        pb = pd.Series(np.nan, index=df.index)
        for y in vm.IN_YEARS:
            t = df.index.year == y
            share = df.loc[~t].groupby(bins[~t])["volatile"].mean()
            pb[t] = bins[t].map(share).to_numpy()
        rate = df["volatile"].mean()
        print(f"\n== {h + 7:02d}:00 VN (checkpoint {h}:00 UTC)")
        for name, q in (("current bins", pb), ("prior only", prior.reindex(df.index)),
                        ("combined", p)):  # fmt: skip
            s = vm.score(df, q.to_numpy(), rate)
            vol = df["volatile"].astype(bool)
            yrs = [((q[df.index.year == y] >= 0.5) == vol[df.index.year == y]).mean()
                   for y in vm.IN_YEARS]  # fmt: skip
            print(
                f"{name:<14} n {s['n']}  hit {s['hit']:.3f}  Brier {s['brier']:.4f}  "
                f"caught {s['caught']:.2f}  by year {' / '.join(f'{v:.3f}' for v in yrs)}"
            )
        c = pd.DataFrame({"p": p, "v": df["volatile"]})
        print(c.groupby(pd.cut(c["p"], [0, .2, .35, .5, .65, .8, 1]), observed=True)["v"]
              .agg(["mean", "size"]).round(3).to_string())  # fmt: skip


if __name__ == "__main__":
    main()
