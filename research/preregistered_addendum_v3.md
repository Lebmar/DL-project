# Preregistered addendum v3 — context-differential gated calibration (CDGC)

Frozen 2026-12-05, before any evaluation on replication datasets 3–5 or on the fresh real-data sets declared below. This is a second A+ attempt after the v2 CSGM rule failed its preregistered entry criterion. It converts the project's central mechanistic finding into a deployable calibration rule that uses the forecaster itself as a regime sensor.

## 1. Motivation

The v2 rule used a trailing miss rate to detect undercoverage. It improved recovery but lagged at entry. The local theory in `research/phase_dependence_theory.md` says that the useful gate should predict the *coverage regime* before misses accumulate. A causal signal is available from the two deployed forecaster contexts: the log-scale separation

\[
d_t=\log s_t(64)-\log s_t(16).
\]

Development diagnostics on datasets 0–2 only show that the short-window change \(\Delta d_t=d_t-d_{t-L}\) is positive at shock entry and negative in recovery. This motivates using the **context-differential scale trend** as the gate, rather than the realised miss rate. No replication dataset or fresh real-data outcome has been examined for this rule.

## 2. Rule definition: CDGC(L, theta)

Run the same frozen forecaster at contexts 16 and 64. Issue intervals using context 64. At time \(t\ge128\):

1. Compute the causal scale separation \(d_t=\log s_t(64)-\log s_t(16)\).
2. Compute the trend \(T_t^{(L)}=d_t-d_{t-L}\), with \(L\in\{16,32\}\).
3. Gate \(g_t=\mathbf 1\{T_t^{(L)}>\theta\}\).
4. Compute causal rolling 0.9 quantile thresholds from context-64 normalised scores \(r_i=|y_i-\mu_i(64)|/s_i(64)\), for \(W\in\{32,128\}\).
5. Issue
   \[
   h_t^{\mathrm{CDGC}}=
   \begin{cases}
   h_t^{(128)}(64), & g_t=1,\\
   h_t^{(32)}(64), & g_t=0.
   \end{cases}
   \]

All quantities use information available at or before \(t\). Event onset, duration, true scale and future labels never enter the rule. For \(t<128\), issue the rolling-32 threshold.

## 3. Hyperparameters and frozen selection

- Grid: \(L\in\{16,32\}\), \(\theta\in\{0.02,0.05,0.10\}\).
- Development data: GRU, primary Gaussian \(\kappa=3\), \(D=128\), datasets 0, 1, 2 only; all 10 training seeds and 128 paired paths.
- Selection: minimise the mean of entry32 and recovery64 adjusted interval scores at context 64. Ties within 0.001 are broken by event-phase coverage closest to 0.90.
- The selected \((L,\theta)\) is frozen. Replication datasets 3, 4, 5 are used once for confirmation; TCN is an exploratory robustness row. No re-tuning on replication or real data.

## 4. Comparators and endpoints

All methods consume identical observed returns and issued neural scales:

- `rolling32`, `rolling128` (fixed-window baselines);
- `csgm` from addendum v2 with its frozen \(L=32,\tau=0.12\), as a gated-rule comparator;
- `native`, `aci(\gamma=0.01)`, `two_ewma(fast=0.80)`.

Primary endpoint: paired interval-score improvement over the better fixed rolling window on replication datasets 3–5, GRU context 64, averaged over entry32 and recovery64. Secondary endpoints: entry32 alone, recovery64 alone, adjusted coverage and width.

## 5. Fresh real-data confirmation — declared before evaluation

Neither the 2026-10-12 to 2026-12-04 segment nor the v2 crosses AUD/CAD/NOK/SEK/NZD are reused. Fresh crosses declared now: **PLN, CZK, HUF, ISK, TRY, BRL, MXN, ZAR** from the same ECB archive. These were not used in any prior script or result.

Training through 2018-12-31; validation/checkpoint selection 2019-01-01 to 2020-12-31; calibration replay from 2019-01-01; evaluation 2021-01-01 to 2026-10-09. The same GRU architecture and seeds \((731,1731,2731)\) are used. Because several declared crosses start later, the real-data panel is restricted to the complete-case window beginning 2008-01-02, the first date on which all eight series are available. All series are standardised by their own 2018 training standard deviation exactly as in the existing pipeline. Inference uses a 20-day date-block bootstrap with 2000 repetitions.

## 6. Decision rules

A **method contribution** is supported only if:

1. On replication datasets 3–5, the phase-averaged paired improvement over `fixed-best` is positive in 3/3 datasets and its crossed bootstrap 95% interval excludes zero;
2. Entry32 improvement is non-negative in at least 2/3 replication datasets;
3. Adjusted recovery coverage stays at or above 0.85 in every replication dataset;
4. On the fresh ECB crosses, the paired interval-score improvement over `fixed-best` at context 64 has a positive point estimate and a 95% block-bootstrap interval excluding zero.

Failure of any condition means the result is reported as a boundary result. The existing A-level contribution statement remains unchanged; no new-algorithm claim is made.

## 7. Provenance and limitations

- New script: `scripts/run_context_gated_calibration.py`; outputs: `outputs/context_gated_calibration/`.
- Existing issued archives and the sealed ECB archive are read-only inputs.
- The rule requires two context lengths at deployment; this is a real deployment cost and must be stated.
- Fresh crosses share EUR and are not independent assets.
- No coverage guarantee is claimed. The rule is motivated by a local score-sensitivity proposition, not a finite-sample theorem.
