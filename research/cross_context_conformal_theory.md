# Cross-Context Hedge Conformal: exact convexity and bounded regret

**Associated addendum:** `research/preregistered_addendum_v5.md`  
**Status:** derived after freezing the algorithm but before interpreting the blind real-data result. The empirical outcome is reported at the end; it does not alter the statements below.

## 1. Setup

Let `e = (a,W) ∈ {16,64} × {32,128}`, so `K=4`. At time `t` each expert outputs a half-width

\[
h_t(e)=s_t(a)\,Q_{1-\alpha}\!\left(\{|y_i-\mu_i(a)|/s_i(a)\}_{i=t-W}^{t-1}\right),
\qquad \alpha=0.1 .
\]

The ensemble uses predictable exponential weights

\[
\pi_t(e)=\frac{\exp(-\eta L_{t-1}(e))}{\sum_{e'}\exp(-\eta L_{t-1}(e'))},
\qquad
L_t(e)=\rho L_{t-1}(e)+\ell_t(e),\quad \rho=2^{-1/H},
\]

and issues \(h_t=\sum_e \pi_t(e)h_t(e)\). Both \(\pi_t\) and \(h_t(e)\) use observations strictly before \(t\).

## 2. Exact convexity identity

The 90% interval score in half-width form is

\[
\ell(h)=2h+20\,(|y-\mu|-h)_+ .
\]

It is convex in \(h\), because it is the sum of a linear term and a nonnegative multiple of a hinge. Therefore, for any weights \(\pi_e\ge 0\) with \(\sum_e\pi_e=1\),

\[
\boxed{\ \ell\!\left(\sum_e \pi_e h_e\right)\;\le\;\sum_e \pi_e\,\ell(h_e)\ }
\]

with no approximation, no Taylor expansion, and no distributional assumption. This is the exact analogue of the finite-path identity in `phase_dependence_theory.md`, now applied to the ensemble rather than to a single threshold change.

## 3. Bounded-regret statement

Assume expert losses are bounded by \(B_T=\max_{t\le T,e}\ell_t(e)\). The standard exponential-weights bound gives

\[
\sum_{t=1}^{T}\sum_e \pi_t(e)\,\ell_t(e)
\;\le\;
\min_{e}\sum_{t=1}^{T}\ell_t(e)
+\frac{\log K}{\eta}
+\frac{\eta B_T^{2}T}{2}.
\]

Combining with Section 2,

\[
\sum_{t=1}^{T}\ell_t(h_t)
\;\le\;
\min_{e}\sum_{t=1}^{T}\ell_t(h_t(e))
+\frac{\log K}{\eta}
+\frac{\eta B_T^{2}T}{2}.
\]

Thus the predictable ensemble cannot lose much, in average interval score, relative to the best fixed context/window expert selected in hindsight. The preregistered sketch wrote the last term as \(\eta B_TT/2\); the correct quadratic loss bound is \(\eta B_T^2T/2\). This correction does not affect any empirical decision, because no A+ claim was made on the basis of the bound.

## 4. What is deliberately not claimed

- **No marginal coverage guarantee for the mixture.** Each expert's conformal quantile has finite-sample marginal coverage under exchangeability within its own context/window. A predictable mixture of four such intervals is not automatically marginally valid, and the paper does not claim that it is. Coverage is audited empirically and reported as a primary metric.
- **No phase sign theorem.** The convexity result is phase-agnostic. The phase-dependent sign reversal remains the separate local proposition in `phase_dependence_theory.md`.
- **No universal superiority.** The regret bound compares the ensemble only to the four fixed experts in its own class, not to all possible calibrators.

## 5. Empirical outcome of the preregistered test

- **Simulation replication (d3–d5, GRU, frozen \(\eta=0.01,H=64\)):** improvement over fixed rolling128 is \(+0.108\) at entry (95% crossed-bootstrap CI \([0.026,0.192]\)) and \(+0.133\) at recovery (CI \([0.113,0.156]\)). Criterion 1 of the addendum is met.
- **Blind crisis A (2008–2009):** improvement \(+0.0048\), 95% date-block CI \([-0.051,0.067]\), CCHC coverage \(0.918\).
- **Blind crisis B (2020):** improvement \(-0.0089\), CI \([-0.064,0.063]\), CCHC coverage \(0.910\).
- **Normal-period guardrail (2010–2019):** improvement \(-0.0133\), CI \([-0.029,0.004]\), within the pre-registered 0.02 tolerance.

Criteria 2 and 3 require positive improvements with CIs excluding zero in both crisis windows. They **fail**. CCHC is therefore recorded as a third preregistered boundary result, not as a deployable method and not as an A+ contribution. The convexity/regret note is retained as a correct but bounded theoretical addition.
