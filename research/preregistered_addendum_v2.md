# Preregistered addendum v2 — coverage-gated calibration memory

Frozen 2026-12-05, before any run of the rule described below. This addendum upgrades the bounded diagnosis in `final_findings.md` to a falsifiable methodological claim. It does **not** replace or overwrite the earlier confirmatory results.

## 1. Motivation and theoretical link

`research/theoretical_analysis.md` gives the local sensitivity identity

\[
\partial \ell_t/\partial h_t = 2 - 20\,\mathbf 1\{|y_t|>h_t\},
\]

so the marginal value of widening an interval is negative under undercoverage and can become positive when coverage returns to nominal. The confirmatory simulation shows that the rolling-window contrast has exactly this phase structure: at shock entry, `W=128` lowers the adjusted interval score relative to `W=32`; in recovery it raises it. The sealed ECB interaction has the same sign.

The proposed rule turns that mechanism into an operational calibrator: use a long rolling memory while the trailing miss rate signals undercoverage, and a short rolling memory once the miss rate returns near nominal. The rule is causal; it never uses event labels, true scale, or future observations.

## 2. Rule definition: CSGM(L, tau)

Fix a deployed forecaster context \(a\in\{16,64\}\) and its frozen neural scale \(s_t(a)\), centre \(\mu_t(a)\). All quantities below are computed online.

1. For \(t\ge W\), compute the two causal rolling quantile thresholds
   \[
   h_t^{(W)}(a)=q^{(W)}_{0.9}\bigl(r_{t-W:t-1}(a)\bigr)\,s_t(a),\qquad
   r_i(a)=|y_i-\mu_i(a)|/s_i(a),\quad W\in\{32,128\}.
   \]
2. Use the short-window series as the **gate monitor**: \(m_i=\mathbf 1\{|y_i-\mu_i(a)|>h_i^{(32)}(a)\}\).
3. Trailing miss rate over the last \(L\) issued observations:
   \[
   \hat p_t^{(L)}=L^{-1}\sum_{i=t-L}^{t-1} m_i .
   \]
4. Gate: \(g_t=\mathbf 1\{\hat p_t^{(L)}>\tau\}\).
5. Issued half-width:
   \[
   h_t^{\mathrm{CSGM}}(a)=
   \begin{cases}
   h_t^{(128)}(a), & g_t=1,\\
   h_t^{(32)}(a), & g_t=0.
   \end{cases}
   \]

Evaluation starts at \(t=128\) for all methods so that both candidate windows are defined. The gate uses only \(i<t\); changing future \(y\) cannot change any issued \(h_t\).

## 3. Hyperparameters and frozen selection

- Development grid: \(L\in\{32,64\}\), \(\tau\in\{0.12,0.15,0.20\}\).
- Development data: GRU, primary Gaussian \(\kappa=3\), \(D=128\), datasets 0, 1, 2 only; all 10 training seeds and 128 paired paths. Entry32 and recovery64 adjusted interval scores are both used.
- Selection rule: at context \(a=64\), minimise the mean of the two phase-adjusted interval scores across the development datasets. Ties within 0.001 are broken by mean **event-phase coverage** closest to 0.90. The selected \((L,\tau)\) is then frozen and never re-estimated.
- Replication data: datasets 3, 4, 5, same scenario, all seeds and paths; GRU is primary, TCN is reported as an exploratory robustness row. No hyperparameter is re-tuned on replication data.

## 4. Comparators and endpoints

All comparators consume the identical issued neural centres/scales and identical observed returns:

- `rolling32`, `rolling128` (fixed-window baselines);
- `native` (no calibration beyond neural scale);
- `aci` with \(\gamma=0.01\) and clipped \(\alpha\in[0.01,0.5]\);
- `two_ewma` with slow decay 0.98 and fast decay 0.80;
- `garch_t` on simulation where the pinned fit exists (secondary only).

Primary endpoint: adjusted interval score on **entry32**, event minus matched no-change control at the same absolute dates, for context \(a=64\). Secondary endpoints: entry32 at \(a=16\), recovery64 at both contexts, adjusted coverage and adjusted width.

The estimand for the method claim is the paired improvement

\[
\Delta_{p,a}=E_p^{\text{fixed-best}}(a)-E_p^{\mathrm{CSGM}}(a),
\]

where `fixed-best` is the better of `rolling32` and `rolling128` on the development datasets. Positive \(\Delta\) means CSGM lowers the interval score.

## 5. Fresh real-data confirmation — declared before evaluation

The previously opened ECB segment `2026-10-12` to `2026-12-04` is **not reused**. The prior addendum committed not to revisit it, and this project honours that commitment.

Fresh currency crosses are declared now: **AUD, CAD, NOK, SEK, NZD** from the same ECB archive. These crosses were never used in `run_public_fx_pilot.py`, `analyze_public_fx.py`, or `run_public_fx_sealed_holdout.py`. Training uses data through 2018-12-31; validation/checkpoint selection uses 2019-01-01 to 2020-12-31; calibration replay starts 2019-01-01; evaluation is 2021-01-01 to 2026-10-09. The same GRU architecture, seeds \((731,1731,2731)\), 12 epochs, and train-standardisation pipeline as the existing public-FX pilot are used, with only the asset list changed.

Real-data inference uses a 20-day date-block bootstrap with 2000 repetitions, preserving cross-currency dependence. The primary real-data endpoint is paired interval-score improvement of CSGM at context 64 over the better fixed rolling window.

## 6. Decision rules

A **method contribution** is supported only if all of the following hold:

1. On replication datasets 3–5, CSGM improves entry32 adjusted interval score over `fixed-best` in at least 3 of 3 datasets at context 64;
2. The crossed bootstrap 95% interval for the mean replication improvement excludes zero;
3. Adjusted entry coverage under CSGM stays at or above 0.85 in every replication dataset;
4. On the fresh ECB crosses, the paired 20-day-block-bootstrap 95% interval for interval-score improvement excludes zero with a positive point estimate.

If these conditions fail, the result is reported as a **negative or boundary result**: the phase dependence is diagnostically real but does not yield a deployable improvement under this rule. The existing contribution statement remains unchanged and no claim of a new algorithm is made.

## 7. Provenance and limitations

- New script: `scripts/run_phase_aware_calibration.py`; outputs: `outputs/phase_aware_calibration/`.
- Existing issued archives are read-only inputs; no model is retrained on simulation data.
- Real-data models are trained from scratch on the five declared crosses; no prior checkpoint is reused.
- Fresh crosses share EUR and are not independent assets; the real-data result is confirmatory only for this declared family, not a market-wide claim.
- The rule chooses between two window lengths; it is not claimed to be optimal over all conformal or adaptive calibrators.
- No coverage guarantee is claimed. The rule is motivated by a first-order score identity, not by a finite-sample theorem.
