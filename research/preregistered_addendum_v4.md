# Preregistered addendum v4 — default-long dual-signal gated calibration (DL-CDGC)

Frozen 2026-12-05, before evaluation on any replication dataset or fresh real-data set named below. This is the third preregistered A+ attempt. It is explicitly motivated by the two boundary results: v2 (miss-rate gate) reacted too late at entry, while v3 (scale-trend gate) improved simulation but rarely activated on FX. The natural synthesis is to keep the long window as the default and switch to the short window only when two independent causal signals jointly indicate recovery.

## 1. Rule definition: DL-CDGC(L, theta, Lp, tau)

Deploy the frozen forecaster at contexts 16 and 64; issue intervals with context 64. For \(t\ge128\):

1. Scale separation \(d_t=\log s_t(64)-\log s_t(16)\).
2. Trend \(T_t^{(L)}=d_t-d_{t-L}\), \(L\in\{16,32\}\).
3. Miss rate \(\hat p_t^{(L_p)}\) from the rolling-32 calibration series over the last \(L_p\) observations, \(L_p\in\{32,64\}\).
4. Switch to the short window only when both signals indicate a settled post-shock regime:
   \[
   g_t=\mathbf 1\{T_t^{(L)}<-\theta\ \wedge\ \hat p_t^{(L_p)}<\tau\}.
   \]
5. Issue
   \[
   h_t^{\mathrm{DL\text{-}CDGC}}=
   \begin{cases}
   h_t^{(32)}(64), & g_t=1,\\
   h_t^{(128)}(64), & g_t=0.
   \end{cases}
   \]

All inputs are causal. Event onset, duration, true scale and future labels never enter the rule. For \(t<128\), issue the rolling-128 threshold.

## 2. Hyperparameters and frozen selection

- Grid: \(L\in\{16,32\}\), \(\theta\in\{0.01,0.02,0.05\}\), \(L_p\in\{32,64\}\), \(\tau\in\{0.05,0.08,0.10\}\).
- Development data: GRU, primary Gaussian \(\kappa=3\), \(D=128\), datasets 0–2 only, all 10 seeds and 128 paired paths.
- Selection: minimise the mean of entry32 and recovery64 adjusted interval scores at context 64. Ties within 0.001 are broken by event-phase coverage closest to 0.90.
- The selected tuple is frozen. Replication datasets 3–5 are used once; TCN is exploratory. No re-tuning on replication or real data.

## 3. Comparators and endpoints

All methods consume identical returns and issued scales:

- `rolling128` (default fixed comparator), `rolling32`;
- `csgm` (v2 frozen \(L=32,\tau=0.12\)) and `cdgc` (v3 frozen \(L=32,\theta=0.02\)) as gated-rule comparators;
- `native`, `aci(\gamma=0.01)`, `two_ewma(fast=0.80)`.

Primary endpoint: paired improvement over `rolling128` on datasets 3–5, GRU context 64, averaged over entry32 and recovery64. Secondary: entry32, recovery64, coverage and width.

## 4. Fresh real-data confirmation — declared before evaluation

No previously analysed currency is reused. Fresh crosses declared now: **CNY, HKD, SGD, KRW, INR, IDR, MYR, PHP, THB, ILS** from the same ECB archive. These were not used in the original public-FX pilot, v2, or v3. The complete-case panel starts 2011-01-03, the first date on which all ten series are available.

Training through 2018-12-31; validation/checkpoint selection 2019-01-01 to 2020-12-31; calibration replay from 2019-01-01; evaluation 2021-01-01 to 2026-10-09. Same GRU architecture and seeds \((731,1731,2731)\). Inference uses 20-day date-block bootstrap with 2000 repetitions.

## 5. Decision rules

A **method contribution** is supported only if:

1. Pooled crossed-bootstrap 95% interval for GRU context-64 phase-averaged improvement over `rolling128` excludes zero, with positive mean;
2. Entry32 improvement is non-negative in at least 2/3 replication datasets;
3. Recovery coverage of the rule is at least 0.85 in each replication dataset;
4. On the fresh ECB crosses, paired interval-score improvement over `rolling128` has a positive point estimate and a 95% block-bootstrap interval excluding zero.

Failure of any condition means the result is reported as a boundary result. Because this is the third attempt, any success must be presented with the full attempt sequence; no claim of a single-shot confirmation is permitted.

## 6. Provenance and limitations

- New script: `scripts/run_default_long_gated_calibration.py`; outputs: `outputs/default_long_gated_calibration/`.
- Existing issued archives and sealed ECB archive are read-only.
- The rule requires two contexts at deployment; this cost must be stated.
- Fresh crosses share EUR and are not independent assets.
- No coverage guarantee is claimed.
