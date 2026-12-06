# Preregistered addendum v6 — Memory-stratified conformal coverage

**Date frozen:** 2026-12-06 10:05 GMT+8  
**Status:** frozen before computing any stratified-conformal confirmatory result.  
**Exploratory source (disclosed):** the already-inspected 2021+ USD/JPY/GBP/CHF pilot (`outputs/public_fx/predictions.csv.gz`) was used only to notice that pooled rolling128 coverage differs by the neural scale gap. Its numbers are not used in any confirmatory statistic.

## 1. New question

Prior addenda asked whether a rule can beat fixed rolling128 on **mean interval score**. They failed on real data. This addendum asks a different, core-conformal question:

> Does the observable neural memory separation create **conditional miscoverage**, and can a memory-stratified conformal rule restore conditional coverage with a finite-sample guarantee?

The endpoint is conditional validity, not mean score. Mean score is retained only as a guardrail.

## 2. Algorithm (frozen)

Let `d_t = log s_t(64) - log s_t(16)` be the observable context-scale gap at time `t`. Freeze threshold \(\theta=0\) and strata

\[
g_t = \mathbf 1\{d_t > \theta\} \in \{0,1\}.
\]

Primary forecaster context is \(a=64\), \(\alpha=0.1\), normalized score \(r_i=|y_i-\mu_i(64)|/s_i(64)\).

**Memory-stratified conformal (MSC).** At time `t`, use the most recent \(W=128\) observations with \(g_i=g_t\), \(i<t\), and set

\[
h_t^{\mathrm{MSC}} = s_t(64)\, Q_{1-\alpha}\{r_i: i<t,\ g_i=g_t,\ \text{last }128\},
\]

with the same empirical rank convention as the existing rolling calibrator: `rank = ceil((W+1)*0.9)-1`, adapted to the available stratum-window length. Implementation clarification recorded 2026-12-06 10:25, before interpreting any real-data endpoint: if a stratum has no past observation at time `t`, MSC falls back to the pooled rolling128 half-width at that time. This prevents undefined quantiles and leaves the defined stratified behaviour unchanged.

**Comparator.** Pooled rolling128: same calculation but using the last 128 observations irrespective of \(g_i\). This is the `rolling128` used in v2–v5.

Both methods are causal: \(d_t,s_t,\mu_t\) are issued before \(y_t\) is revealed.

## 3. Theory to be stated

Under exchangeability of normalized scores **within each stratum**, the stratified empirical quantile gives finite-sample conditional marginal coverage:

\[
P\bigl(|Y_{t+1}-\mu_{t+1}|\le h_{t+1}^{\mathrm{MSC}}\mid g_{t+1}=s\bigr)\ge 1-\alpha
\]

up to the usual discrete-quantile correction. This is a genuine conditional-validity statement for the two memory strata. It is not a universal conditional guarantee: it fails if exchangeability within stratum fails, and it does not imply coverage in arbitrary covariate cells. No mean-score superiority is claimed.

## 4. Endpoints and guardrails

Define stratum-wise coverage \(\hat c_s\) for \(s\in\{0,1\}\) and

\[
D = \max_s |\hat c_s - 0.90|.
\]

Primary endpoints:

1. `D_pooled` and `D_MSC`.
2. `Delta_D = D_pooled - D_MSC` (positive means MSC improves conditional validity).
3. Stratum coverages \(\hat c_0,\hat c_1\) for both methods.
4. Mean interval score for both methods; guardrail `Delta_score = score_pooled - score_MSC >= -0.02`.

Uncertainty: 20-day date-block bootstrap for real data, 2000 reps; crossed seed/path bootstrap for simulation.

## 5. Confirmatory datasets and status

- **Simulation primary:** datasets d3–d5, GRU, identical trajectories and issued scales as prior addenda. This is untouched for the MSC endpoint.
- **Fresh real assets (blind in asset dimension):** DKK and RON from the same ECB archive. These two crosses have never been opened or used in v1–v5. Evaluation period 2021-01-01 to 2026-10-09. A fresh GRU is trained through 2006-12-31, validated in 2007, with replay from 2007; DKK/RON are included in training so no new checkpoint is fitted after seeing them.
- **Pre-opened real windows (replication, not blind):** 2008–2009 and 2020 on USD/JPY/GBP/CHF. These windows were opened in v5 for a *different endpoint* (mean interval score of CCHC). The conditional-coverage endpoint was not inspected before this freeze, so they may be used as replication only, never as blind evidence.

## 6. Decision rule

A method claim is permitted only if:

1. Simulation d3–d5: `Delta_D > 0` with crossed-bootstrap 95% CI excluding zero, and guardrail satisfied.
2. Fresh DKK/RON: `Delta_D > 0` with date-block 95% CI excluding zero, and guardrail satisfied.
3. Pre-opened 2008/2020: same direction, guardrail satisfied.

If any fails, MSC is recorded as a **fourth boundary result**; the contribution statement remains the existing bounded diagnosis. Complete attempt sequence v2–v6 is disclosed.
