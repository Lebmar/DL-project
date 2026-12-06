# Preregistered addendum v7 — Conditional quantile conformal with neural-memory features (CQR-NM)

**Frozen before any CQR-NM result was computed.** Written 2026-12-06.
This addendum follows six preregistered boundary results (v2–v6). It is the last
planned A+ attempt: if it fails its criterion, the project is finalised at its
current A-level claim and no seventh rule search will be run.

## 1. Why this is a different algorithm class

Every previous attempt (v2 CSGM, v3 CDGC, v4 DL-CDGC, v5 CCHC, v6 MSC) kept the
interval form

\[
C_t=[a_t-s_t c_t,\; a_t+s_t c_t]
\]

with a **single neural scale** \(s_t\) and a **scalar** multiplier \(c_t\) chosen
by a gate, an ensemble or a stratum. CQR-NM replaces the scalar multiplier with
two learned conditional quantile functions:

\[
\hat q_\alpha(x_t),\quad \hat q_{1-\alpha}(x_t),
\qquad
E_t(x)=\max\{\hat q_\alpha(x_t)-y_t,\; y_t-\hat q_{1-\alpha}(x_t)\},
\]

and sets \(C_t=[\hat q_\alpha(x_t)-\hat c,\;\hat q_{1-\alpha}(x_t)+\hat c]\) with
\(\hat c\) the \((1-\alpha)\)-empirical quantile of \(E\) on a calibration split.
The interval is asymmetric and feature-dependent. Under exchangeability of
calibration and test points, CQR gives finite-sample marginal coverage
\(\ge 1-\alpha\) (Romano–Corbett–Candes 2019); this guarantee is inherited, not
new. The **new content** is the test of whether neural-memory features supply a
conditional quantile signal that scalar-scale calibration cannot.

## 2. Features \(x_t\) — all computable before time \(t\)

For context \(a=64\) neural predictions \(\mu_t, s_t(64), s_t(16)\):

1. \(d_t=\log s_t(64)-\log s_t(16)\) (memory separation)
2. \(v_t=\log s_t(64)\) (absolute neural scale)
3. \(r^{(k)}_t=\frac{1}{k}\sum_{i=t-k}^{t-1}|\mu_i-y_i|/s_i(64)\), \(k\in\{16,64\}\)
4. \(m^{(k)}_t=\frac{1}{k}\sum_{i=t-k}^{t-1}\mathbf 1\{|\mu_i-y_i|>s_i(64)c_i^{\rm roll}\}\), \(k\in\{16,64\}\), where \(c^{\rm roll}\) is the causal rolling90 quantile
5. \(g_t=\) trailing \(64\)-day mean of \(y_i\) (local level)

No future observation, no event label, no true scale enters \(x_t\).

## 3. Model, grid and selection

- Estimator: `HistGradientBoostingRegressor(loss="quantile")`, two fits at quantiles \(0.05\) and \(0.95\).
- Grid: `max_iter` ∈ {60, 120}, `learning_rate` ∈ {0.05, 0.1}, `max_leaf_nodes` ∈ {7, 15}, `min_samples_leaf` ∈ {40, 80}.
- Selection: **simulation development datasets d0–d2 only**, GRU context 64, seeds 1701–1703. Leave-one-dataset-out CV over d0–d2: for each held-out dataset, train on the other two datasets with a 70/30 path split (training / conformal calibration), and score the held-out dataset. Pick the hyperparameter with the lowest mean interval score across the three folds. Ties within 0.005 broken by coverage closest to 0.90. The chosen model is frozen for all confirmation and real-data runs.
- Comparison: rolling128 conformal on the same issued scale \(s_t(64)\) (the strongest fixed comparator in v2–v6), and CCHC from v5 where available.
- No real-data value is ever used to choose a hyperparameter.

## 4. Data splits

### Simulation (confirmation)
Development d0–d2; confirmation d3–d5; 10 GRU seeds; 128 paired paths per file.
The same issued/control artifacts as all previous addenda are used, so the
neural weights are frozen and shared across comparators.

### Real data (blind, never used in v2–v6)
Fresh GRU trained **through 2006**, validated 2007, as in v5, on USD/JPY/GBP/CHF
ECB reference rates. Splits:
- 2008-01-01 to 2009-12-31: **blind crisis window A**
- 2020-01-01 to 2020-12-31: **blind crisis window B**
- 2010-01-01 to 2019-12-31: normal-period guardrail
The CQR-NM model is fit on a separate 1999–2007 training slice and calibrated on
2007; no crisis-window observation enters fitting or calibration. The windows
were opened in v5/v6 for *other* methods; they are not independent of those
attempts, and this is disclosed. All results here are tests of a new algorithm,
not a new blind dataset.

## 5. Endpoints and uncertainty

For each window/method: mean interval score, empirical coverage, mean width.
Primary estimand: improvement over rolling128 = score(rolling128) − score(CQR-NM),
positive meaning CQR-NM is better. Uncertainty: crossed bootstrap for
simulation (dataset × seed × path); 20-day date-block bootstrap, 2000
repetitions, for real windows. All intervals are 95%.

## 6. Success criteria (all required)

1. Simulation d3–d5 GRU context 64: pooled improvement CI excludes zero AND improvement positive in ≥2 of 3 datasets.
2. Real window A (2008–2009) and window B (2020): improvement CI excludes zero in both, with positive point estimates.
3. Coverage in [0.87, 0.93] in both real windows.
4. Normal-period guardrail: no significant deterioration (>0.02) relative to rolling128.

If any criterion fails, CQR-NM is recorded as a boundary result. No further
algorithm search will be run after this addendum.

## 7. Honesty constraints

- All attempts v2–v7 are disclosed in `final_findings.md`; no favourable subset is selected.
- CQR's marginal coverage guarantee is inherited from the literature and is not claimed as a new theorem.
- The exact interval-score identity from `gate_selection_theory.md` still applies: a method that narrows intervals in a selected regime must satisfy the same coverage-selection condition. CQR-NM is justified by *conditional quantile* estimation, not by gaming that condition.
- Training cost and extra model complexity are reported as limitations if the gain is small.
