"""Volatile-day probability: DVOL time labelling, forecast log, push of outcomes."""

import json

import pandas as pd

import btcmr.live.forecast_log as fl
import btcmr.live.tradevault_sync as sync
from btcmr.live import dvol
from btcmr.regime import vol_prob


def test_dvol_value_is_known_only_after_its_candle_closes():
    # candle opening 03:00 (close known at 04:00) must not be visible at 03:30
    s = pd.Series({pd.Timestamp("2026-10-20 03:00"): 40.0, pd.Timestamp("2026-10-20 04:00"): 50.0})
    assert dvol.known_at(s, pd.Timestamp("2026-10-20 03:30")) == 40.0
    assert dvol.known_at(s, pd.Timestamp("2026-10-20 04:00")) == 50.0
    assert dvol.known_at(s, pd.Timestamp("2026-10-20 02:00")) != dvol.known_at(
        s, pd.Timestamp("2026-10-20 02:00")
    )


def test_logit_predict_matches_the_fit_form():
    model = {
        "cols": ["a"],
        "mean": {"a": 1.0},
        "sd": {"a": 2.0},
        "params": {"const": 0.0, "a": 2.0},
    }
    p = vol_prob._logit_predict(model, {"a": 3.0})[0]  # z = 2 * (3 - 1) / 2 = 2
    assert abs(p - 1 / (1 + pow(2.718281828, -2))) < 1e-6


def test_forecast_log_keeps_the_first_and_only_today(tmp_path, monkeypatch):
    monkeypatch.setattr(vol_prob, "load_model", lambda: {"fitted_at": "2026-10-20T05:00:00"})
    db = tmp_path / "f.db"
    day, now = pd.Timestamp("2026-10-20"), pd.Timestamp("2026-10-20 00:05")
    assert fl.record(day, "morning", 0.31, {"x1": 0.1}, db, now)
    assert not fl.record(day, "morning", 0.99, {}, db, now)  # first one kept
    assert not fl.record(pd.Timestamp("2026-10-19"), "morning", 0.5, {}, db, now)  # not today
    sessions = pd.DataFrame({"volatile": [1.0]}, index=[day])
    assert fl.fill_outcomes(sessions, db) == 1
    with fl.closing(fl.connect(db)) as c:
        assert [tuple(r) for r in c.execute("SELECT p, outcome FROM forecasts")] == [(0.31, 1.0)]


class FakeClient:
    def __init__(self):
        self.bodies = []

    def post(self, url, headers, content):
        self.bodies.append(json.loads(content))

        class R:
            status_code, text = 201, ""

        return R()


def test_push_forecasts_sends_forecast_then_outcome_once(tmp_path, monkeypatch):
    monkeypatch.setattr(vol_prob, "load_model", lambda: {"fitted_at": "x"})
    monkeypatch.setattr(sync, "_config", lambda: ("https://x.supabase.co", "anon"))
    db = tmp_path / "f.db"
    day = pd.Timestamp("2026-10-20")
    fl.record(day, "morning", 0.31, {}, db, pd.Timestamp("2026-10-20 00:05"))
    c = FakeClient()
    assert sync.push_forecasts(db, c) == 1
    fl.record(day, "h3", 0.4, {}, db, pd.Timestamp("2026-10-20 03:01"))
    assert sync.push_forecasts(db, c) == 1
    sessions = pd.DataFrame({"volatile": [0.0], "range": [1500.0], "adr14": [2000.0]}, index=[day])
    fl.fill_outcomes(sessions, db)
    assert sync.push_forecasts(db, c) == 1  # one outcome row per day, not per forecast
    assert sync.push_forecasts(db, c) == 0
    assert [(b["kind"], b["p"]) for b in c.bodies] == [
        ("morning", 0.31),
        ("h3", 0.4),
        ("outcome", 0.0),
    ]
    assert c.bodies[-1]["inputs"] == {"usage": 0.75}


def test_provisional_forecast_is_logged_the_evening_before(tmp_path, monkeypatch):
    monkeypatch.setattr(vol_prob, "load_model", lambda: {"fitted_at": "x"})
    db = tmp_path / "f.db"
    evening = pd.Timestamp("2026-10-19 22:45")
    assert fl.record(pd.Timestamp("2026-10-20"), "pre", 0.36, {}, db, evening)
    assert not fl.record(pd.Timestamp("2026-10-21"), "pre", 0.36, {}, db, evening)  # 2 days out
    assert not fl.record(pd.Timestamp("2026-10-20"), "morning", 0.36, {}, db, evening)  # not yet


def test_call_accuracy_reads_the_bin_and_the_call_side():
    q = vol_prob.call_accuracy(0.37, "morning")  # quiet call, bin 30-40%: 1 - 0.354
    assert (q["lo"], q["hi"], q["n"]) == (0.3, 0.4, 347) and abs(q["right"] - 0.646) < 1e-9
    v = vol_prob.call_accuracy(0.75, "h7")  # volatile call, bin 70-80%
    assert v["right"] == 0.859 and v["n"] == 64
    assert vol_prob.call_accuracy(0.0, "pre")["lo"] == 0
    assert vol_prob.call_accuracy(1.0, "pre")["hi"] == 1


def test_regime_split_sums_to_one():
    s = vol_prob.regime_split(0.45, {"trend_share_volatile": 0.341, "trend_share_quiet": 0.136})
    assert abs(sum(s.values()) - 1) < 1e-12
    assert abs(s["Volatile Trend"] - 0.45 * 0.341) < 1e-12
