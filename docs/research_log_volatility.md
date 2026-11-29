# Research log: data and volatility (public excerpt)

Verbatim entries from the project's research log, kept in the order they were written.
Every test was written down before it was run (PRE-REGISTRATION), then run once, with the
result and the decision recorded after. The full log also covers the strategy tests, which
are not part of this repo; those entries are left out here, not edited.

"Owner" = me (Hoang Long). "VN" = Vietnam time, UTC+7. The code runs in UTC.

## 2026-10-08: Sample period and holdout (decision, no test run)
- Hypothesis: n/a (design decision taken before looking at any data).
- Data / period: 2022-01-01 onward. In-sample 2022-01-01 to 2025-09-30 (~1,369 sessions).
  Locked holdout 2025-10-01 to 2026-09-30 (365 sessions). Later sessions = forward data.
- Reasoning: Gate 0 must beat the 40.9% baseline; detecting a 50% vs 40.9% hit rate at
  80% power, one-sided alpha 5%, needs ~180 holdout sessions. Event-study cells
  (tier x regime x tempo) need on the order of 100 events each. 2022 included on purpose
  for LUNA / FTX cascade days (the negative-skew tail). Pre-2022 excluded: different
  leverage / liquidity structure.
- Liquidations: MMT Pro Monthly, no API key (API is a separate product). Consequence:
  OI drop is the primary terminal-fuel proxy over the full sample; liquidations are a
  secondary feature tested only on the shorter window we can record or buy.
- Variants tried so far: 0.
- Decision: locked. Recorded in config/params.yaml under `research`.


## 2026-10-08: Bad print filter recalibrated (data quality, not a strategy test)
- First calibration (3% from the trailing 200-trade median) was set on a handful of days.
  The full build showed it removed real trades in three genuine violent moves:
  2022-09-21 18:00 UTC (FOMC, 408 trades / 155 BTC), 2023-08-17 21:45 (flash crash,
  29 trades / 25 BTC), 2025-10-10 21:20 (record liquidation event, 65 trades / 2.9 BTC).
- Over the whole history real moves deviate at most 4.4%; the glitch prints of 2022-09-06
  deviate 8.6-48%. Trade-to-trade jumps do not separate them (up to 4.6% in the FOMC burst).
- Decision: threshold 6%. Two tiny glitch prints remain on 2022-09-06 (0.009 BTC, day high
  +$66). Only the four days that had removals were rebuilt (a stricter threshold cannot
  remove more elsewhere).
- Variants tried so far: 0 (no strategy test has been run yet).


## 2026-10-20: PRE-REGISTRATION, HAR forecast of a volatile day (pre-session)
- Question (owner): does a HAR model (Corsi 2009) call "volatile vs quiet" better than the
  current Session Plan rule (yesterday's ADR used >= 150% -> volatile)?
- Target: D11a volatility label of the session (range / ADR14 >= 1), weekdays,
  2022-01-03 .. 2025-09-30 (in-sample, n ~ 962). Holdout untouched.
- Inputs, known at 00:00 UTC: daily realized variance RV = sum of squared 5m log returns
  over the UTC day (every calendar day). Scaled to the target's own yardstick: base = mean
  RV over the 14 previous weekdays (the ADR14 window). x1 = log(RV yesterday / base),
  x2 = log(mean RV last 7 days / base), x3 = log(mean RV last 30 days / base).
- Model: logistic regression of the label on x1, x2, x3; predict volatile if p >= 0.5.
  Validation: leave-one-year-out (fit on the other years, predict the held-out year), as
  in the 2026-10-09 forecast feasibility test.
- Benchmarks: always quiet (61.2%) and the 150% rule (63.5%, threshold chosen on this
  same data, so optimistic).
- Pass = all of: (1) hit rate above the 150% rule overall; (2) above always-quiet in at
  least 3 of 4 years; (3) Brier score below the always-base-rate forecast. Also reported:
  calibration by probability bucket, share of volatile days caught. One run.
- AMENDMENT before any run (2026-10-20, owner): add Markov switching models and keep the
  24-hour session (D11a as is, not the 07:00-17:00 window).
  - Series: y = log(session range / ADR14), weekdays in sequence (Friday -> Monday).
  - MS2 and MS3: Markov-switching mean and variance (statsmodels MarkovRegression),
    states ordered by mean. Fit on the other years (leave-one-year-out); the held-out
    year is FILTERED forward with those parameters (Hamilton filter, information up to the
    previous day only; smoothed probabilities are never used).
  - Forecast for day t: state probabilities P(S_t | y up to t-1) = filtered(t-1) x
    transition matrix. P(volatile) = sum_k P(S_t = k) x P(y >= 0 | k) under each state's
    normal; call volatile if >= 0.5.
  - Same pass criteria as HAR, each model judged on its own. Models compared: HAR, MS2,
    MS3 (3 variants, noted for the multiple-testing tally).

## 2026-10-20: RESULT of the volatile-day forecast test (HAR, MS2, MS3; 24h session)
- Run as pre-registered (commits e54721b, 20246cd), src/btcmr/research/vol_forecast.py.
  Weekdays 2022-01-03 .. 2025-09-30, leave-one-year-out. Always quiet = 61.2%.
- 150% rule: hit 63.5%, catches 22% of volatile days (benchmark; threshold chosen in-sample).
- HAR (logit on RV yesterday / 7d / 30d vs the 14-weekday base): hit 63.2%, beats quiet in
  4/4 years (65.0 / 62.7 / 60.7 / 65.1%), Brier 0.2270 vs 0.2377. FAILS criterion 1 (not
  above the 150% rule). Calibration: p < 0.2 -> 14% volatile (n 43); 0.2-0.35 -> 31%;
  0.35-0.5 -> 41%; 0.5-0.65 -> 55%; 0.65-0.8 -> 83% (n 12).
- MS2 (2 states: ~0.8x and ~1.4x ADR, expected stay 8-12 days quiet, ~3.5 days volatile):
  hit 63.7%, 4/4 years, Brier 0.2296. PASSES all three, by 0.2 points on the rule
  (standard error of a hit rate here ~1.5 points: not distinguishable).
- MS3: hit 63.0-63.6% across runs (unstable fit: a third state of 1-13 days), Brier
  0.2303. Fails criterion 1 in most runs; not reliable.
- Reading: every model lands at 63-64%, about 2 points above always-quiet. Pre-session,
  volatility is only weakly predictable for this 24h binary label; most volatile days
  (~78%) come without warning. What the models add over the rule is a calibrated
  probability (HAR spans 14% to 83%) rather than a better yes/no call.
- Decision: owner to decide whether the Session Plan shows a probability (HAR or MS2)
  instead of the 150% rule. No adoption by default. Variants in the tally: 3.

## 2026-10-20: PRE-REGISTRATION, extended volatile-day model (HAR + other inputs)
- Owner, after the HAR / MS result: add the other known-before-the-open inputs (VIX left
  out by the owner). One model, all inputs at once; no search over subsets.
- Target and sample as the HAR test (D11a 24h label, weekdays). Inputs known at 00:00 UTC:
  - HAR x1, x2, x3 (as before).
  - Macro day dummies on the UTC date: CPI, NFP (BLS archive), FOMC statement day (Fed
    calendar; unscheduled notation votes excluded). File config/macro_calendar.csv.
  - DVOL (Deribit, daily, value at the previous UTC close): d1 = log(implied daily move /
    ADR14 as %) with implied daily move = DVOL / sqrt(365); d2 = log(DVOL / DVOL 3 days
    earlier).
  - Options expiry dummies: monthly (last Friday of the month), quarterly (last Friday of
    Mar / Jun / Sep / Dec).
  - Pre-open realized variance: RV of 18:00-24:00 UTC of the previous day x 4, as log
    ratio to the 14-weekday RV base.
  - NR7: yesterday's (weekday) range the narrowest of the last 7 weekdays.
  - OI build (D14b statistic on Binance OI, the only venue with history from 2022): rank
    of the largest 24h OI rise vs the previous 60 daily opens; funding deviation =
    |rank of the latest funding in 60 days - 0.5|.
  - Day of week dummies (Wednesday = base).
- Model: plain logistic regression, inputs standardized; volatile if p >= 0.5.
- In-sample (leave-one-year-out 2022-2025), pass = all: hit above HAR (63.2%) and the 150%
  rule (63.5%); Brier below HAR (0.2270); above always-quiet in >= 3 of 4 years.
- HOLDOUT, used here for the first time and ONCE (2025-10-01 .. 2026-09-30, weekdays):
  fit on all in-sample years, predict the holdout. Pass = hit above always-quiet AND at
  least the 150% rule on the holdout, Brier below the base-rate forecast. HAR alone is
  reported on the holdout for comparison. Whatever the result, no refit or retest on it.
- Reported, not criteria: standardized coefficients, drop-one change in LOYO Brier per
  input group, volatile days caught, calibration.

## 2026-10-20: RESULT of the extended volatile-day model (and the first holdout use)
- Run as pre-registered (commit d516b24), src/btcmr/research/vol_model.py.
- In-sample, leave-one-year-out (n 957): extended model hit 64.3% (HAR 63.2%, rule 63.5%,
  always-quiet 61.2%), Brier 0.2226 (HAR 0.2270), catches 34% of volatile days (HAR 20%).
  By year 64.6 / 65.8 / 65.3 / 60.5% vs always-quiet 64.6 / 60.0 / 59.5 / 61.0%: above it
  in only 2 of 4 years. FAILS the in-sample criterion (>= 3 of 4 years).
- Drop-one change in Brier (positive = helps): DVOL +0.0090; every other group <= 0
  (macro -0.0025, expiry -0.0006, OI / funding -0.0005, weekday -0.0005, pre-open RV
  -0.0002, NR7 0.0000): only DVOL adds out-of-sample information. Largest coefficients:
  d1 (implied move vs ADR) +0.50, pre-open RV +0.28, Monday +0.19, d2 +0.18, CPI +0.17,
  FOMC +0.16.
- HOLDOUT 2025-10-01 .. 2026-09-30 (n 261, used once, fit on all in-sample): extended
  hit 63.6%, Brier 0.2269; HAR alone hit 65.5%, Brier 0.2275; rule 63.2%; always-quiet
  60.5%; base-rate Brier 0.2389. The extended model passes the holdout criterion, but
  adds nothing over HAR alone there.
- Reading: pre-session, a volatile 24h day is predictable only to ~63-65% (vs ~61%
  always-quiet), with every reasonable model. Past volatility (HAR) carries almost all of
  it, DVOL a little more; the calendar and the other inputs do not help out of sample.
  The holdout is now spent for this question: no refit or retest on it.
- Decision: owner. Candidate: show a probability from HAR (+ DVOL) in the Session Plan;
  the yes/no call cannot be made reliable pre-session; the intraday nowcast (by 10:00 VN)
  remains the useful volatility read.

## 2026-10-20: Post hoc, HAR + DVOL only (descriptive, NOT a test)
- Asked by the owner after the extended-model result. Chosen after seeing that DVOL was
  the only group that helped, so it is a selected model: in-sample numbers are optimistic
  and the holdout cannot be used (already spent on this question).
- In-sample leave-one-year-out (n 957): hit 65.7% (HAR 63.2%, extended 64.3%, always-quiet
  61.2%), above always-quiet in 4 of 4 years (66.2 / 64.6 / 66.4 / 65.6%), Brier 0.2179
  (best of all), catches 33% of volatile days. Calibration: p < 0.2 -> 17% (n 89);
  0.2-0.35 -> 29%; 0.35-0.5 -> 40%; 0.5-0.65 -> 56%; 0.65-0.8 -> 71% (n 34); > 0.8 ->
  100% (n 9).
- The only clean check left is forward: log the model's probability each morning from now
  on and compare after enough sessions.

## 2026-10-20: PRE-REGISTRATION, intraday update of the volatile-day probability
- Owner: update the morning probability at the three update times (03:00, 05:00, 07:00
  UTC = 10:00, 12:00, 14:00 VN).
- Target: D11a 24h volatile label, weekdays 2022-01-03 .. 2025-09-30 (holdout not used:
  spent on this question).
- Inputs at checkpoint h, known by then: prior = logit of the morning HAR + DVOL
  probability (out-of-fold: leave-one-year-out, so the held-out year never trains it);
  u = log(range 00:00..h / ADR14); r = log(RV 00:00..h x 24 / h / 14-weekday RV base);
  v = log(DVOL at h / DVOL at 00:00) (Deribit hourly).
  Note: the morning model itself was chosen post hoc (research_log, same day).
- Model per checkpoint: logistic regression on prior, u, r, v; volatile if p >= 0.5;
  leave-one-year-out.
- Benchmark per checkpoint: the current nowcast (regime_forecast: ADR used so far in
  bins < 40% / 40-60% / > 60%), its volatile share per bin estimated on the other years,
  volatile if >= 0.5.
- Pass, judged at each checkpoint: hit above the benchmark, Brier below it, and above the
  benchmark in >= 3 of 4 years. Reported: calibration, volatile days caught. One run.

## 2026-10-20: RESULT of the intraday volatile-day update
- Run as pre-registered (commit 14603ac), src/btcmr/research/vol_nowcast.py. n 957,
  leave-one-year-out. Benchmark = current nowcast bins (binary call per bin).
- 10:00 VN: combined hit 71.4% vs bins 67.9% (prior alone 65.7%), Brier 0.1991 vs 0.2067,
  above the bins in 4/4 years (74.2 / 68.8 / 69.1 / 74.4%), volatile days caught 48% vs
  36%. PASSES.
- 12:00 VN: combined 71.0% vs bins 71.0%, Brier 0.1930 vs 0.2005, above in 1/4 years,
  caught 50% vs 32%. FAILS (hit not above).
- 14:00 VN: combined 72.3% vs bins 72.7%, Brier 0.1873 vs 0.1944, above in 2/4 years,
  caught 52% vs 40%. FAILS (hit not above).
- Reading: the morning probability adds most at 10:00, when the session has told little
  yet; later the range so far dominates and the two match on yes/no calls. At every
  checkpoint the combined probability is better calibrated (lower Brier) and flags about
  half of the volatile days instead of a third. Calibration at 10:00: p < 0.2 -> 19%
  (n 178), 0.65-0.8 -> 78% (n 71), > 0.8 -> 97% (n 36).
- Decision: owner. By the pre-registered rule only the 10:00 update earns the switch.

## 2026-10-20: SECOND look at the volatile-day holdout (owner request, declared before running)
- Owner: model choice must rest on the holdout. HAR + DVOL is scored on the holdout
  2025-10-01 .. 2026-09-30, fit on all in-sample years, next to the models already scored
  there (rule, HAR, extended). Choosing among these on the holdout makes it a selection
  set: the chosen model's holdout number is mildly optimistic (4 candidates). The clean
  estimate comes from the forward log. No refit after this look.
- Result (n 261): HAR + DVOL hit 65.9%, Brier 0.2214 (best); HAR 65.5% / 0.2275; extended
  63.6% / 0.2269; 150% rule 63.2%; always-quiet 60.5%; base-rate Brier 0.2389. Half-years:
  Q4-25..Q1-26 HAR+DVOL 65.4% vs HAR 63.8% (quiet 57.7%); Q2..Q3-26 66.4% vs 67.2%
  (quiet 63.4%). HAR + DVOL calls volatile only 10% of days and catches 19% of them;
  its probabilities run low on the holdout (p 0.2-0.35 -> 37% volatile, n 111).
- Reading: HAR + DVOL is the best of the four on the holdout, narrowly (0.4 points over
  HAR on hits, clearer on Brier). Holdout now closed for this question.

## 2026-10-20: CORRECTION, intraday update test had one hour of DVOL lookahead
- Found while building the live version: Deribit labels hourly DVOL candles by their open
  time and returns the close, so "DVOL at h" read the value at h + 1h. Fixed (value at h =
  close of the candle opening at h - 1h) and re-run, nothing else changed.
- Corrected: 10:00 VN combined 70.6% (was 71.4%) vs bins 67.9%, Brier 0.2002, above the
  bins in 4/4 years: still PASSES. 12:00: 71.8% vs 71.0%, 1/4 years: still fails.
  14:00: 72.5% vs 72.7%: still fails. Conclusions unchanged; owner chose option (b):
  combined model at all three times.
- The daily DVOL inputs were checked: day t reads the candle of day t-1, whose close is
  at 00:00 of day t. No lookahead there.

### 2026-10-20: calibration of P(volatile) by checkpoint (descriptive, no decision)
Weekdays 2022-01-31 .. 2026-10-16 (n 1,230), each year scored by a model fit on the other
years. The 05:45 VN provisional was rebuilt per day exactly as made live (22:45 UTC the day
before, `vol_prob.provisional_prob`). Hit / Brier: 05:45 64.7% / 0.219, 07:05 64.7% / 0.219,
10:00 69.4% / 0.203, 12:00 71.1% / 0.195, 14:00 72.1% / 0.189; always quiet 60.9%. The
provisional loses nothing against the official. Calibrated in every bin: the label is near a
coin flip for P 40-60%, reliable below 20% and above 70%. Table shown in TradeVault Forward
testing. The data include the spent holdout, so this is a research estimate, not the clean test.

### 2026-10-21: intraday checkpoints moved to 11:00 / 14:00 / 17:00 / 20:00 VN (owner)
Owner may trade later sessions. Update models refit at 04 / 07 / 10 / 13 UTC on all data
(was 03 / 05 / 07); same inputs (prior, range so far, RV so far, DVOL change). Calibration,
weekdays 2022-01-31 .. 2026-10-19 (n 1,231), each year by a model fit on the other years,
hit / Brier: 05:45 64.8% / 0.219, 07:05 64.8% / 0.219, 11:00 70.2% / 0.199, 14:00 72.1% /
0.189, 17:00 72.9% / 0.186, 20:00 75.1% / 0.173; always quiet 60.9%. Not a new edge test:
later checkpoints see more of the day, so the gain is expected. Forward log kinds h4, h7,
h10, h13 from today; the h3 / h5 rows of 2026-10-20 .. 21 stay in the log, not scored.
Telegram REGIME now shows the call's probability, the research hit rate at that time and
level in plain words, and the four regimes (P split by the trend share in each class).

## 2026-11-12: Session SL from the volatility model's inputs, HAR + DVOL vs ATR (pre-registration)
- Question (owner): the Session SL min uses ATR(100) 30m x w while the volatile call uses HAR +
  DVOL (src/btcmr/regime/vol_prob.py). Align them: does a HAR + DVOL forecast of the day's size
  predict the noise the stop faces better than ATR? Owner chose inputs (a): exactly the model's
  morning inputs x1, x2, x3, d1, d2.
- Target N_D: mean true range (% of the previous close) of the 16 30m candles in 09:00-17:00 VN
  (02:00-10:00 UTC) of weekday D: the noise inside the owner's trading hours.
- Both predictors frozen at 00:00 UTC (07:00 VN, the morning read), both times w (session
  weight, 30 days, as live since 2026-11-11):
  A (current): ATR(100) of closed 30m candles at 00:00 UTC, % of the last close (TradeVault's).
  B (aligned): F_D = ADR14% x exp(yhat), yhat = OLS of log(24h range / ADR14) on the morning
    inputs: the continuous version of the model's own target (volatile = range / ADR14 >= 1).
- Metric: out-of-sample RMSE of log(N_D) - log(c x predictor), c = one scale constant (and B's
  OLS) fit on the training years only; leave-one-year-out over in-sample weekdays 2022-01-31 ..
  2025-09-30. Correlation of the logs reported as information.
- Decision rule: B replaces ATR if its in-sample RMSE is lower; then the holdout
  (2025-10-01 .. 2026-09-30, unused for this question) is opened ONCE with c and B's OLS fit on
  all in-sample: confirmed if B's RMSE is lower there too. Otherwise ATR stays. No other
  variants (DVOL alone etc.) are scored for the decision.
- Variants tried so far on this question: 2.

## 2026-11-12: Session SL from HAR + DVOL vs ATR (result)
- Run: src/btcmr/research/sl_forecast.py (data/research/sl_forecast/days.parquet).
- In-sample, leave-one-year-out, 957 weekdays: RMSE of the log error A (ATR x w) 0.394,
  B (HAR + DVOL x w) 0.328; corr of logs 0.66 vs 0.72. B lower in every year (2022 0.368 vs
  0.355, 2023 0.404 vs 0.335, 2024 0.408 vs 0.320, 2025 0.395 vs 0.295) -> B passes.
- Holdout opened ONCE (261 weekdays, fit on all in-sample): A 0.363, B 0.279; corr 0.55 vs
  0.72 -> CONFIRMED. B's OLS (all in-sample): const 0.192, x1 0.048, x2 0.157, x3 0.026,
  d1 0.601, d2 0.948 (DVOL carries most of it, as in the volatile model).
- Reading: the model's own inputs predict the noise in 09:00-17:00 VN clearly better than the
  2-day ATR (typical miss about 32% vs 44%). Next (owner): put the forecast on the ATR scale,
  re-measure k on the winners, then TradeVault.
- Holdout now also used for: the Session SL predictor (HAR + DVOL vs ATR).
