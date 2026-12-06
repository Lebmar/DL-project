# A necessary coverage-selection condition for memory-gated calibration

**Status:** theoretical synthesis after v2–v6, written before any further experiment.  
**Purpose:** turn four preregistered negative results into one falsifiable statement rather than a list of failed rules.

## 1. Exact decomposition for any threshold change

For the 90% interval score with half-width \(h\), centre \(\mu\) and observation \(y\),

\[
\ell(h)=2h+20\,(|y-\mu|-h)_+ .
\]

Consider two half-widths \(h_L>h_S>0\) and define the **realised excess-miss fraction in the widened band**

\[
A=\frac{1}{h_L-h_S}\int_{h_S}^{h_L}\mathbf 1\{|y-\mu|>u\}\,du
\in[0,1].
\]

Then, exactly,

\[
\boxed{\ \ell(h_L)-\ell(h_S)=(h_L-h_S)\,(2-20A)\ } \tag{1}
\]

because the width increases by \(2(h_L-h_S)\) and the hinge penalty decreases by \(20\) times the measure of the widened band that covers \(y\). This is the same finite-path identity used in `phase_dependence_theory.md`, now applied to any two calibration thresholds.

## 2. Necessary condition for a gate to help

Let \(G_t\in\{0,1\}\) be any **predictable** gate that chooses the longer memory / wider threshold \(h_t^{(L)}\) when \(G_t=1\) and the shorter \(h_t^{(S)}\) otherwise. Assume \(h_t^{(L)}\ge h_t^{(S)}\) whenever the gate fires. The gate's mean interval-score gain relative to always using the short threshold is

\[
\Delta_G
= \mathbb E\Bigl[\sum_t (h_t^{(L)}-h_t^{(S)})\,(2-20A_t)\,G_t\Bigr]. \tag{2}
\]

Since \(h_t^{(L)}-h_t^{(S)}\ge0\), a **necessary condition** for \(\Delta_G>0\) is

\[
\boxed{\ \mathbb E[\,2-20A_t\mid G_t=1\,]<0
\quad\Longleftrightarrow\quad
\mathbb E[A_t\mid G_t=1]>0.1\ } \tag{3}
\]

The gate must select states whose conditional excess-miss fraction exceeds the nominal 0.1. If it selects states with \(E[A_t\mid G_t=1]<0.1\), widening the interval strictly **increases** expected score. This condition is independent of architecture, seed count, or the particular functional form of the gate.

A more operational version for a scalar signal \(z_t\) and threshold \(\theta\): if \(G_t=\mathbf 1\{z_t>\theta\}\), then

\[
\Delta_G>0 \;\Longrightarrow\;
\mathbb E[A_t\mid z_t>\theta]>0.1
\;\text{and}\;
\operatorname{Cov}(z_t,A_t)>0
\]

up to the usual caveats about the selected tail and the size of \(h_t^{(L)}-h_t^{(S)}\). A gate built on a signal that is negatively correlated with the miss process cannot help, regardless of how it is tuned.

## 3. Why the real-data attempts failed

The preregistered attempts v2–v5 used either the trailing miss rate or the observable neural scale gap \(d_t=\log s_t(64)-\log s_t(16)\) to choose between rolling32 and rolling128. Their simulation success came from the simulator's shock entry, where coverage is about 0.73 and therefore \(E[A_t]\approx0.27>0.1\), satisfying (3).

The already-inspected 2021+ ECB pilot (disclosed exploratory source, not used as blind evidence) gives the opposite regime ordering for the scale-gap signal:

| scale-gap stratum | coverage of context-64 rolling128 | implied miss rate |
|---|---:|---:|
| \(d_t\le0\) | 0.9006 | 0.0994 |
| \(d_t>0\) | 0.9225 | 0.0775 |

The positive-gap stratum — the natural "long-memory scale dominates" state — is an **overcoverage** regime with miss rate 0.0775 < 0.1. By (3), any rule that widens intervals in that stratum must worsen expected score. This explains why v3/v4 gates that reacted to scale-trend signals failed to transfer, and why v5's Hedge ensemble, which averages over both strata, could only tie rolling128 on blind crisis windows.

It also explains v6: memory-stratified conformal equalises conditional coverage but cannot improve mean score, because the pooled calibrator already sits near the score optimum even though its conditional coverage by \(d_t\) is unequal. Conditional validity and mean score are different objectives; fixing the former can cost the latter.

## 4. Falsifiable prediction

A future memory-aware calibration rule can beat fixed rolling128 on fresh ECB crosses **only if** its selection signal satisfies (3) there. Concretely, before tuning any gate one should estimate \(\mathbb E[A_t\mid G_t=1]\) on a validation segment. If it is below 0.1, the rule should not be expected to improve interval score, and reporting a simulation-only gain would be misleading.

This is a genuine negative-result theory: it does not say memory-aware calibration is impossible, but it gives a necessary condition that all three gated rules and the ensemble failed on real data.

## 5. Scope and limitations

- \(A_t\) is the excess-miss fraction over the widened band; for small threshold changes it approaches the point miss indicator, but the identity (1) is exact for any \(h_L>h_S\).
- Condition (3) is written here as necessary only. **Update 2026-12-06:** `research/optimal_gate_theory.md` Theorem 1 shows it is in fact necessary *and sufficient* once the weighted excess-miss fraction \(\bar A_G=E[G\Delta h A]/E[G\Delta h]\) is used; under constant \(\Delta h\) it reduces to \(E[A\mid G=1]>0.1\). The weaker claim in this note is retained for the historical record and is superseded by the later document.
- The empirical table is exploratory and comes from 2021+ pilot data; blind 2008/2009 and 2020 windows were used in v5/v6 for other endpoints and are cited only as replication of the failure, not as new blind evidence.
- No claim is made about conditional coverage guarantees; that belongs to `cross_context_conformal_theory.md` and `phase_dependence_theory.md`.
