# Preregistered addendum v5 — Cross-Context Hedge Conformal (CCHC)

**Date frozen:** 2026-12-06 00:20 GMT+8  
**Status:** frozen before running any CCHC result, before touching any new ECB window.  
**Supersedes:** exploratory gate-search intuitions in addenda v2-v4. v2-v4 remain valid as reported boundary results.

## 1. Motivation and what is new

Addenda v2-v4 tested three *phase gates* that switch between rolling calibration windows using either miss-rate (CSGM) or the neural scale gap `log s(64) - log s(16)` (CDGC, DL-CDGC). All three improved simulation replication but degraded or tied on previously unseen ECB cross-currency sets. The failure mode is systematic, not stochastic: the gate relies on event structure that is explicit in the simulator but absent in real ECB history.

This addendum deliberately abandons phase gating. The new object is an **online ensemble of conformal experts** in which the neural context-length distinction is used as an expert feature rather than as a switch. The contribution is a method with a bounded-regret statement, not another threshold rule.

## 2. Algorithm (fully specified)

Let `a ∈ {16,64}` be the forecaster context and `W ∈ {32,128}` a conformal calibration window. Define four experts `e = (a,W)`, `K=4`. At time `t`:

1. Normalized score for expert `(a,W)`: `r_i(a) = |y_i - mu_i(a)| / max(s_i(a), 1e-9)`.
2. Expert half-width:
   `h_t(a,W) = s_t(a) * Quantile_{1-alpha}( r_{t-W:t-1}(a) )`, with `alpha = 0.1`,
   quantile index `rank = ceil((W+1)*0.9) - 1` (0-based).
3. Expert interval score: `ell_t(e) = 2 h_t(e) + 20 max(|y_t - mu_t(a)| - h_t(e), 0)`.
4. Maintain exponentially discounted cumulative expert loss
   `L_t(e) = rho L_{t-1}(e) + ell_t(e)`, `rho = 2^(-1/H)`, discount half-life `H`.
5. Predictable Hedge weights `pi_t(e) ∝ exp(-eta L_{t-1}(e))`; weights use information strictly before `t`.
6. Ensemble half-width `h_t = sum_e pi_t(e) h_t(e)`. Report interval `[mu_t - h_t, mu_t + h_t]`.

The ensemble is *predictable*: no future observation enters `pi_t` or `h_t`. In simulation, `mu_t(a)=0` and `s_t(a)` is the issued neural scale, exactly as in the frozen confirmatory pipeline.

## 3. Theory to be written (target, not yet claimed)

A companion note `research/cross_context_conformal_theory.md` will establish:

- **Convexity identity:** `ell(h) = 2h + 20(|y|-h)_+` is convex in `h`; hence `ell(sum_e pi_e h_e) <= sum_e pi_e ell(h_e)` pointwise for any predictable weights. This is exact, not first-order.
- **Bounded-regret bound:** for losses bounded by `B_T = max_{t<=T,e} ell_t(e)`, exponential weights satisfy
  `sum_t ell_t(ensemble) <= min_e sum_t ell_t(e) + log K / eta + eta B_T T / 2`.
  This bounds the ensemble against the best fixed `(a,W)` expert. It is a regret statement, not a coverage theorem.
- **Honest limit:** each expert's conformal quantile has finite-sample marginal coverage under within-context exchangeability; the predictable mixture is *not* claimed to inherit a marginal coverage guarantee. Coverage is therefore audited empirically and reported as a primary metric.

## 4. Hyperparameter grid and selection

Frozen grid: `eta ∈ {0.01, 0.05}`, `H ∈ {64, 256}`. No other values will be evaluated for the primary claim.

- **Development datasets:** d0, d1, d2, GRU only.
- **Selection objective:** minimize the mean of the two phase-adjusted interval scores
  `J = (J_entry + J_recovery)/2`, where each phase score is `event score - matched control score`
  on `entry = [onset, onset+32)` and `recovery = [end, end+64)`.
  Ties within 0.001 are broken by mean adjusted coverage closest to 0.90.
- The selected `(eta,H)` is frozen and never re-estimated on replication or real data.

## 5. Replication and uncertainty

- **Replication datasets:** d3, d4, d5; both GRU (primary) and TCN (secondary).
- **Estimand:** `Delta_p = score(rolling128) - score(CCHC)` on phase `p`, excluding control subtraction for the real-data comparison. Positive means CCHC is better.
- **Simulation uncertainty:** crossed bootstrap over seeds and paths, 2000 resamples, paired by path, exactly as in the frozen confirmatory pipeline.
- **Real-data uncertainty:** 20-day date-block bootstrap, 2000 repetitions, paired by date across assets.
- All outputs, chosen hyperparameters, source hashes and wall-clock metadata are written to `outputs/cross_context_conformal/`.

## 6. Blind real-data windows

New ECB archive (already downloaded, hash recorded in the sealed-holdout manifest) is used **only** for two windows that have never been inspected or used for any tuning in this project:

1. **Crisis A:** 2008-01-01 to 2009-12-31.
2. **Crisis B:** 2020-01-01 to 2020-12-31.

To avoid leakage from the existing checkpoint protocol (which trained through 2018 and validated on 2019-2020), a *fresh* GRU is trained for this addendum:

- standardization and training end: `<= 2006-12-31`;
- validation/checkpoint selection: `2007-01-01` to `2007-12-31`;
- conformal replay begins `2007-01-01` after checkpoint freezing;
- evaluation windows: Crisis A and Crisis B as above;
- assets: `USD, JPY, GBP, CHF` (complete history, same four crosses as the original pilot);
- seeds: `731, 1731, 2731`; architecture and 12-epoch budget identical to `run_public_fx_pilot.py`.

Normal-period audit: 2010-01-01 to 2019-12-31, using the same frozen model and replay, reported as a guardrail rather than a success criterion.

## 7. Decision rule (pre-registered)

**A+ method claim is permitted only if all of the following hold:**

1. Simulation replication: on GRU d3-d5, `Delta_entry > 0` and `Delta_recovery > 0`, each with crossed-bootstrap 95% CI excluding zero.
2. Crisis A: `Delta > 0` with date-block 95% CI excluding zero, and empirical coverage in `[0.87, 0.93]`.
3. Crisis B: `Delta > 0` with date-block 95% CI excluding zero, and empirical coverage in `[0.87, 0.93]`.
4. Normal-period guardrail: CCHC interval score is not worse than `rolling128` by more than 0.02 in absolute standardized units.

If any criterion fails, CCHC is recorded as a **third boundary result**, the contribution statement remains the existing A-grade bounded diagnosis plus local theory, and no new-algorithm claim is made. The complete v2-v5 attempt sequence is disclosed in `final_findings.md`.

## 8. Prohibited actions after freezing

- No changing `eta`, `H`, expert set, quantile rank, or loss definition after seeing replication or real-data results.
- No reusing the already-seen 2021-2026 ECB crosses for selection.
- No retraining on Crisis A or Crisis B.
- No claiming conditional or marginal coverage guarantees beyond the stated regret/convexity results.
