# Conditional quantile conformal with neural-memory features — validity and scope

**Associated addendum:** `research/preregistered_addendum_v7.md`.
**Status:** theoretical framing written before interpreting any CQR-NM result.
Empirical outcomes are appended at the end after the preregistered test runs.

## 1. Contrast with v2–v6

All six previous calibration attempts kept the interval form

\[
C_t=[a_t-s_t c_t,\;a_t+s_t c_t],
\]

a single neural scale \(s_t\) and a scalar multiplier \(c_t\). Under that form,
`gate_selection_theory.md` shows that a predictable widening rule can reduce
interval score only if its signal selects states with excess-miss fraction
above 0.1. CQR-NM changes the interval form itself:

\[
\hat q_\alpha(x),\ \hat q_{1-\alpha}(x)
\ \text{learned from }x,\qquad
C(x)=[\hat q_\alpha(x)-\hat c,\ \hat q_{1-\alpha}(x)+\hat c],
\]

so both the centre and the half-width depend on the feature vector \(x\). The
interval is asymmetric when the two conditional quantiles are not symmetric
about the neural mean. Scalar-scale calibration is the special case
\(\hat q_\alpha(x)=a-s_t q\), \(\hat q_{1-\alpha}(x)=a+s_t q\).

## 2. Inherited finite-sample marginal validity

Let \((X_i,Y_i)\), \(i=1,\dots,n\), be calibration points and \((X_{n+1},Y_{n+1})
\) a test point, jointly exchangeable. Define the conformity score

\[
E_i=\max\{\hat q_\alpha(X_i)-Y_i,\;Y_i-\hat q_{1-\alpha}(X_i)\},
\]

where the quantile functions are fitted on an independent training split and
are therefore fixed on the calibration and test points. With
\(\hat c=Q_{1-\alpha}(\{E_i\}_{i=1}^n)\) and
\(C(X_{n+1})=[\hat q_\alpha(X_{n+1})-\hat c,\hat q_{1-\alpha}(X_{n+1})+\hat c]\),
the standard CQR rank argument gives

\[
\boxed{\ \mathbb P\!\left(Y_{n+1}\in C(X_{n+1})\right)\ \ge\ 1-\alpha\ }
\]

for every distribution and every sample size, with the usual random-tie
convention. This is the Romano–Corbett–Candès (2019) guarantee. It is
**inherited from the literature** and is not a new result of this project.

Two conditions matter here and are audited rather than assumed:
1. the quantile functions are trained on data disjoint from calibration and
   test (otherwise exchangeability of \(E_i\) fails);
2. feature construction at time \(t\) uses only observations before \(t\).

## 3. What is genuinely new, and what is not

- **New:** the test of whether neural context-memory features — the scale gap
  \(d_t=\log s_t(64)-\log s_t(16)\), log scale, trailing residual and miss
  statistics — carry *conditional quantile* information that the scalar
  rolling90 calibrator does not. This is an algorithmic question about the
  representation, not about a gate.
- **New:** the comparison of an asymmetric, feature-dependent conformal
  interval against the strong fixed rolling128 calibrator on the same issued
  neural predictions, with crossed and date-block bootstrap uncertainty.
- **Not new:** the conformal validity argument, the quantile regression
  estimator, and the interval score definition.
- **Not claimed:** a conditional coverage guarantee. CQR's guarantee is
  marginal; conditional validity would require a stronger assumption (e.g. a
  consistently estimated conditional distribution) that is not verified here.
- **Not claimed:** superiority of neural memory over a non-neural baseline.
  The comparison is internal to the same issued predictions.

## 4. Why this route can succeed where gates failed

`gate_selection_theory.md` shows that a gate which *widens* in a selected
regime needs the regime's excess-miss fraction above 0.1. CQR-NM does not rely
on widening a fixed interval: it can *narrow* the interval where the learned
conditional distribution is concentrated and shift the interval where the
conditional quantiles are asymmetric. Its mechanism for reducing score is
therefore not constrained by condition (3) of that note. Whether the neural
features actually supply such conditional information is an empirical
question, resolved by the preregistered criterion.

## 5. Known limitations

- Extra model complexity: two gradient-boosted quantile regressors versus one
  rolling quantile. If the score gain is small, the simpler calibrator is
  preferable on parsimony grounds.
- The real-data windows (2008–2009, 2020) were opened in v5/v6 for other
  methods; CQR-NM's test is of a new algorithm on the same windows, not on an
  independent dataset.
- The 2007 fit window is short; quantile estimation may be unstable.
- Coverage is audited empirically; a failure of exchangeability (e.g. regime
  shift between 2007 and 2020) invalidates the inherited guarantee.

## 6. Empirical outcome of the preregistered test

- **Simulation replication (d3–d5, GRU, frozen hyperparameters):** improvement
  over rolling128 is \(+0.307\) at entry (95% crossed-bootstrap CI
  \([0.265,0.354]\)) and \(+0.306\) at recovery (CI \([0.274,0.339]\)), positive
  in 3/3 datasets in both phases. Criterion 1 is met, and the magnitude is the
  largest of any preregistered attempt (v2–v6).
- **Blind crisis A (2008–2009):** improvement \(-0.658\), 95% date-block CI
  \([-1.203,-0.257]\); CQR coverage \(0.785\), below the preregistered
  \([0.87,0.93]\) band.
- **Blind crisis B (2020):** improvement \(-0.165\), CI \([-0.290,0.005]\);
  CQR coverage \(0.910\), inside the band.
- **Normal-period guardrail (2010–2019):** \(-0.210\), CI \([-0.260,-0.164]\) —
  a significant deterioration exceeding the 0.02 tolerance.

Criteria 2, 3 and 4 all fail. CQR-NM is recorded as the sixth preregistered
boundary result. The inherited marginal guarantee did not rescue the method:
the 2007 calibration window is not exchangeable with the 2008–2009 crisis, and
empirical coverage collapsed to 0.785. This is precisely the regime-shift
limitation anticipated in Section 5, not a contradiction of the CQR theorem.

A **post-hoc, non-preregistered diagnostic** (`scripts/diagnose_cqr_rolling_refit.py`)
tests expanding-window yearly refitting to separate "algorithm failure" from
"stale-model deployment failure". It cannot upgrade the preregistered verdict.
Result: with yearly refitting, CQR-NM coverage recovers into the 0.87–0.91 band
in all windows, but the interval score is still worse than rolling128 in all
three windows (2008–2009: \(-0.685\), CI \([-1.119,-0.338]\); 2020: \(-0.035\),
CI \([-0.090,0.017]\); normal 2010–2019: \(-0.094\), CI \([-0.129,-0.062]\)).
The failure is therefore **not** explained by a stale 2007 model: the learned
conditional quantiles do not transfer to real ECB crosses even when refitted
each year. This is consistent with `gate_selection_theory.md` — on real FX the
observable features do not select the excess-miss regime that a narrower or
shifted interval would need.
