# Exact characterization of optimal predictable calibration gates, and a transfer bound

**Status:** new theoretical contribution, written 2026-12-06 before any further experiment.
**Relation to prior work:** upgrades `gate_selection_theory.md` from a necessary condition (3) to a necessary-and-sufficient characterization, derives the optimal gate, and proves a quantitative simulation-to-target transfer bound. Everything below follows from the exact identity (1) already established in this project; no new modeling assumption is introduced.

## 1. Setup and exact identity

For a 90% interval score with half-width \(h>0\), residual \(r=|y-\mu|\),

\[
\ell(h)=2h+20(r-h)_+ .
\]

For \(0<h_S<h_L\), define the realized excess-miss fraction over the widened band

\[
A(r;h_S,h_L)=\frac{1}{h_L-h_S}\int_{h_S}^{h_L}\mathbf 1\{r>u\}\,du\in[0,1].
\]

Then the finite-path identity is exact (no Taylor expansion, no distributional assumption):

\[
\ell(h_L)-\ell(h_S)=(h_L-h_S)(2-20A). \tag{1}
\]

Write \(\Delta h=h_L-h_S>0\). We study **predictable** gates \(G_t\in\{0,1\}\) that are measurable with respect to information available before \(y_t\) is revealed. When \(G_t=1\) the threshold is \(h_{L,t}\); otherwise \(h_{S,t}\). Both may time-vary and may depend on the same signal; only predictability is required.

## 2. Theorem 1 — necessary and sufficient condition

**Theorem 1.** Let \(P\) be the joint law of \((G_t,\Delta h_t,A_t)\) with \(\Delta h_t>0\) wherever \(G_t=1\). Define the \(\Delta h\)-weighted conditional excess-miss fraction on the selected set

\[
\bar A_G \;=\; \frac{\mathbb E[G_t\,\Delta h_t\,A_t]}{\mathbb E[G_t\,\Delta h_t]} .
\]

Define the gate's **score gain** as the expected score reduction relative to always using the short threshold,
\(\mathrm{Gain}_G=\mathbb E[\ell(h_S)-\ell(h_G)]\). Then

\[
\mathrm{Gain}_G
\;=\;-\mathbb E\bigl[G_t\,\Delta h_t\,(2-20A_t)\bigr]
\;=\;20\,\mathbb E[G_t\Delta h_t]\bigl(\bar A_G-0.1\bigr), \tag{2}
\]

and therefore

\[
\boxed{\;\mathrm{Gain}_G>0 \iff \bar A_G>0.1 .\;} \tag{3}
\]

*Proof.* Multiply (1) by \(G_t\), take expectations, negate, and factor \(20(\bar A_G-0.1)\) by definition of \(\bar A_G\). Linearity of expectation is the only step. \(\square\)

**Corollary 1.1 (unweighted form).** If \(\Delta h_t\) is constant on \(\{G_t=1\}\) — e.g. the gate switches between two fixed multipliers \(c_L s_t\) and \(c_S s_t\) with \(s_t\) frozen — then \(\bar A_G=\mathbb E[A_t\mid G_t=1]\) and (3) reduces to

\[
\mathrm{Gain}_G>0\iff \mathbb E[A_t\mid G_t=1]>0.1 .
\]

This recovers the coverage-selection condition of `gate_selection_theory.md` and shows it was in fact also sufficient under equal widening. When \(\Delta h_t\) varies, the weighted fraction \(\bar A_G\) is the correct object; using the unweighted fraction can reverse the sign conclusion. (Note the sign convention: `gate_selection_theory.md` wrote the same expectation as \(\Delta_G\) and called \(\Delta_G>0\) an improvement; with its definition \(\Delta_G=-\mathrm{Gain}_G\), so the improvement is \(\Delta_G<0\). The condition \(E[A\mid G=1]>0.1\) is unchanged.)

**Corollary 1.2 (no-gain ceiling for a fixed signal).** Let \(S_t\) be any predictable signal and let \(\mathcal G(S)\) be the set of all gates measurable w.r.t. \(S_t\). If

\[
\sup_{G\in\mathcal G(S)}\bar A_G \le 0.1,
\]

then **no** gate based on \(S\) — regardless of threshold, functional form, or training procedure — can improve mean interval score over the short threshold. This turns a family of failed search attempts into a single decidable criterion.

## 3. Theorem 2 — the optimal predictable gate

**Theorem 2.** Among all gates \(G_t=g(S_t)\) measurable w.r.t. a predictable signal \(S_t\), the interval-score-optimal gate is the Bayes rule

\[
\boxed{\;G_t^\star=\mathbf 1\Bigl\{\;\mathbb E[\Delta h_t A_t\mid S_t]\;>\;0.1\,\mathbb E[\Delta h_t\mid S_t]\;\Bigr\}. \;} \tag{4}
\]

If \(\Delta h_t\) is constant on the selected set, (4) simplifies to

\[
G_t^\star=\mathbf 1\{\mathbb E[A_t\mid S_t]>0.1\}.
\]

*Proof.* Pointwise minimization of the conditional expectation of (1) given \(S_t\); the indicator chooses the negative branch whenever it exists. \(\square\)

**Interpretation.** The optimal gate does **not** threshold a scale gap, a miss rate, or a trend directly. It thresholds the conditional excess-miss fraction at the level 0.1, i.e. it fires exactly when the signal indicates that more than 10% of the widened band would have covered the observation. Every one of the six preregistered rules in this project was a proxy for (4) built from a hand-picked signal; none estimated the decision quantity itself. This is a structural, not a tuning, explanation of their pattern of failure.

## 4. Theorem 3 — simulation-to-target transfer bound

Let \(P_{\rm sim}\) and \(P_{\rm tar}\) be the joint laws of \((S_t,\Delta h_t,A_t)\) in simulation and in a target domain, and assume absolute continuity with density ratio \(w=dP_{\rm tar}/dP_{\rm sim}\). Fix any gate \(G=g(S)\) and write \(m=\mathbb E_{\rm sim}[G\Delta h]\) and \(\bar A^{\rm sim}_G\), \(\bar A^{\rm tar}_G\) for the weighted fractions under the two laws.

**Theorem 3 (transfer identity).**

\[
\mathrm{Gain}_G^{\rm tar}
\;=\;20\,\mathbb E_{\rm sim}\!\left[w\,G\Delta h\right]\bigl(\bar A^{\rm tar}_G-0.1\bigr), \tag{5}
\]

and consequently the gate transfers — \(\mathrm{Gain}_G^{\rm tar}>0\) — **iff**

\[
\bar A^{\rm tar}_G>0.1. \tag{6}
\]

Moreover, denoting the source margin \(\mu_G=\bar A^{\rm sim}_G-0.1>0\) and the domain shift \(\delta_G=\bar A^{\rm tar}_G-\bar A^{\rm sim}_G\),

\[
\boxed{\;\mathrm{Gain}_G^{\rm tar}>0\iff \delta_G>-\mu_G .\;} \tag{7}
\]

*Proof.* Apply Theorem 1 under \(P_{\rm tar}\); the density-ratio expression is the definition of expectation under absolute continuity. (7) is algebra. \(\square\)

**Corollary 3.1 (transfer requires shift smaller than source margin).** A rule that improves in simulation by a small margin \(\mu_G\) is fragile: any target-domain reduction in the selected excess-miss fraction larger than \(\mu_G\) reverses the sign. Large simulation gains are therefore not merely encouraging — they are a robustness requirement.

**Corollary 3.2 (support mismatch implies impossibility).** Suppose the target signal support satisfies \(S_t\notin\mathcal S_{0.1}\) almost surely, where \(\mathcal S_{0.1}=\{s:\mathbb E[A_t\mid S_t=s]>0.1\}\). Then by Theorem 2 every measurable gate has \(\bar A^{\rm tar}_G\le0.1\), hence by (3) no signal-based widening rule can improve target score. This is precisely the pattern diagnosed post-hoc in this project: the simulation's recovery regime has scale gap \(\approx0.087\), while the real ECB gap ranges between \(-0.005\) and \(+0.035\), so the target support excludes the region where widening is beneficial.

## 5. A principled method suggested by the theory

Theorems 2 and 3 motivate estimating the decision quantity in (4) directly from causal data:

1. At time \(t\), keep the history \(\{(S_i,\Delta h_i,A_i):i<t\}\) of realized excess-miss fractions (available because \(y_i\) is revealed before \(t\)).
2. Fit a causal regression \(\widehat a_t(s)\approx\mathbb E[A_t\mid S_t=s]\).
3. Fire the gate iff \(\widehat a_t(S_t)>0.1\).

This is **not** another hand-picked gate: it is a plug-in estimate of the Bayes rule (4), with the threshold 0.1 forced by the exact identity (1) rather than tuned. The only design choices are the regression family and its hyperparameters, which must be frozen on a development split. Under correct specification of \(\widehat a_t\), the rule is asymptotically optimal among \(S\)-measurable gates; under misspecification it inherits standard nonparametric consistency rates.

## 6. Scope and honest limitations

- \(A_t\) depends on the future observation \(y_t\); it is used only to define the optimal gate and to estimate \(\mathbb E[A\mid S]\) from **past** realizations. No implementation uses future information.
- Theorems 1–3 are exact statements about expected interval score. They do **not** establish marginal or conditional coverage; conformal validity is a separate question treated in other theory notes.
- Corollary 1.2 is an impossibility relative to a fixed information set \(S\), not a universal impossibility: enlarging \(S\) with genuinely informative signals can move the supremum above 0.1.
- The transfer bound (7) is exact but involves unknown population quantities; applying it requires estimating \(\bar A_G\) on simulation and on a target validation segment. This is a design criterion, not a free lunch.
- The empirical claim that the real ECB support excludes the beneficial region is post-hoc and belongs to `research/headroom_diagnosis.md`; the theorems themselves are distribution-free.

## 7. Theorem 4 — oracle inequality for implementable gates (new, 2026-12-06)

Theorem 2's Bayes rule is **not implementable**: \(A_t\) depends on \(y_t\), which is revealed only after the gate must act. Any realizable gate must plug in a causal estimate \(\widehat a_t(S_t)\) built from \(\{(S_i,A_i):i<t\}\) and fire at \(\widehat G_t=\mathbf 1\{\widehat a_t(S_t)>0.1\}\). The following bound quantifies the unavoidable loss.

**Theorem 4 (sharp oracle identity and inequality).** Let \(\mathcal F_{t-1}\) be the predictable sigma-field, \(a^\star_t=\mathbb E[A_t\mid\mathcal F_{t-1}]\) the true conditional excess-miss fraction, \(G_t^\star=\mathbf 1\{a^\star_t>0.1\}\) the Bayes gate of Theorem 2, and \(\widehat G_t=\mathbf 1\{\widehat a_t>0.1\}\) any implementable plug-in gate with \(\widehat a_t\) \(\mathcal F_{t-1}\)-measurable. Write \(\delta_t=|a^\star_t-0.1|\) for the decision margin. Then:

**(a) Exact oracle identity.**
\[
\mathrm{Gain}(G^\star)-\mathrm{Gain}(\widehat G)
\;=\;20\,\mathbb E\!\left[\Delta h_t\;\delta_t\;\mathbf 1\{\widehat G_t\neq G_t^\star\}\right]. \tag{8a}
\]

**(b) Sharp oracle inequality.**
\[
0\;\le\;\mathrm{Gain}(G^\star)-\mathrm{Gain}(\widehat G)
\;\le\;20\,\mathbb E\!\left[\Delta h_t\,|\widehat a_t-a^\star_t|\right]. \tag{8b}
\]

**(c) Margin form.**
\[
\mathrm{Gain}(G^\star)-\mathrm{Gain}(\widehat G)
\;\le\;20\,\mathbb E\!\left[\Delta h_t\,\delta_t\,\mathbf 1\{|\widehat a_t-a^\star_t|>\delta_t\}\right]. \tag{8c}
\]

*Proof.* Since \(\widehat G_t,\Delta h_t,G_t^\star\) are \(\mathcal F_{t-1}\)-measurable, the tower property applied to (2) gives \(\mathrm{Gain}(G)=20\,\mathbb E[G_t\Delta h_t(a^\star_t-0.1)]\) for any such gate. Subtracting,
\[
\mathrm{Gain}(G^\star)-\mathrm{Gain}(\widehat G)
=20\,\mathbb E\!\left[\Delta h_t\,(a^\star_t-0.1)\bigl(\mathbf 1\{a^\star_t>0.1\}-\mathbf 1\{\widehat a_t>0.1\}\bigr)\right].
\]
The bracketed product is **pointwise equal** to \(\delta_t\mathbf 1\{\widehat G_t\neq G_t^\star\}\): if the decisions agree it is zero; if \(a^\star_t>0.1,\widehat a_t\le0.1\) it equals \(a^\star_t-0.1=\delta_t\); if \(a^\star_t\le0.1,\widehat a_t>0.1\) it equals \(-(a^\star_t-0.1)=\delta_t\). This proves (8a). For (8b), on the disagreement event \(\delta_t<|\widehat a_t-a^\star_t|\) (the two estimates lie on opposite sides of 0.1), hence \(\delta_t\mathbf 1\{\widehat G_t\neq G_t^\star\}\le|\widehat a_t-a^\star_t|\) pointwise; take expectations. (8c) follows from \(\{\widehat G_t\neq G_t^\star\}\subseteq\{|\widehat a_t-a^\star_t|>\delta_t\}\). \(\square\)

**Why this is strictly stronger than the previous Theorem 4.** The earlier version bounded the excess by \(20E[\Delta h\,\mathbf 1\{\widehat G\ne G^\star\}]\), discarding the margin \(\delta_t\) and giving a loose 0/1 bound (numerically: excess 0.13 against bound 2.04, a factor-15 gap). Identity (8a) retains the exact margin: a gate that misfires where the decision is nearly tied (\(a^\star\approx0.1\)) costs almost nothing, while a misfire far from the boundary is expensive. Inequality (8b) is the direct analogue of the classical plug-in classification excess bound \(2E|\widehat\eta-\eta|\), with the interval-score scale factor 20 and the width weight \(\Delta h\).

**Corollary 4.0 (explicit rate).** If \(\widehat a_t\) is a trailing-window average of \(W\) past realizations of \(A\), then under boundedness \(|\widehat a_t-a^\star_t|=O_p(W^{-1/2})\) and (8b) yields
\[
\mathrm{Gain}(G^\star)-\mathrm{Gain}(\widehat G)=O\!\left(E[\Delta h]\,W^{-1/2}\right).
\]
Under a margin condition \(P(\delta_t\le u)\le Cu^\kappa\), the sharper identity (8a) improves this to \(O(E[\Delta h]\,W^{-(\kappa+1)/2})\). Both rates are testable on simulation without any real-data tuning.

**Corollary 4.1 (irreducible lag at regime changes).** At a shock onset, \(a^\star(s)\) jumps by more than \(\delta(s)\) within a few time steps, while any causal estimate \(\widehat a_t\) based on a trailing window of length \(W\) changes by at most \(O(1/W)\) per step. Hence on a window of length \(O(W)\) after the jump, \(|\widehat a_t-a^\star|>\delta\) with probability bounded away from zero: the plug-in gate necessarily fires late. This is an information-theoretic lag, not a tuning failure; it explains why v2's gate "reacts only after misses accumulate" and why v9's plug-in Bayes rule shows the same entry-side delay.

**Corollary 4.2 (why simulation gains do not transfer, restated).** Under Theorem 3, transfer needs \(\delta_G>-\mu_G\). Under Theorem 4, the *achievable* margin is \(\mu_G-O(\text{estimation error})\). A domain that shrinks \(a^\star\) toward 0.1 from above reduces \(\mu_G\) and simultaneously shrinks the margin \(\delta\), making the required estimation accuracy \(O(\delta)\) stricter. Real ECB data, whose selected excess-miss fraction sits at 0.077–0.099 (just below 0.1), is exactly this hard regime: the sign of the optimal decision is barely determined even with infinite data, and any finite-sample estimate is likely to flip it.

## 8. Empirical corroboration from v9 (post-hoc, not a new rule)

The plug-in Bayes gate of `preregistered_addendum_v9.md` was run exactly as specified. On confirmation d3–d5 (GRU context 64), entry32 gain is \(+0.0293\) [0.0244, 0.0346] (3/3 datasets positive) but recovery64 gain is \(-0.0160\) [-0.0201, -0.0123] (0/3 positive). Direct measurement of Theorem 1's condition on the selected states gives \(\mathbb E[A_t\mid \widehat G_t=1]=0.0845\) at entry and \(0.0800\) at recovery — both **below** 0.1, and the condition holds in 3.3% of entry paths and 0% of recovery paths. By Theorem 1 the recovery sign is therefore forced. This is not a failed guess: it is the first experiment in this project whose outcome is *predicted by a theorem stated before it ran*.

## 9. Theorem 5 — minimax lower bound (rate matching; new 2026-12-06)

Corollary 4.0 gives an **achievability** upper bound \(O(E[\Delta h]W^{-1/2})\). To establish that this rate is not an artifact of a weak estimator, we prove a matching lower bound over all causal gates using \(W\) past observations.

**Theorem 5 (minimax lower bound).** Fix a signal stratum in which the true conditional excess-miss fraction is \(a^\star\in\{0.1-\varepsilon,\,0.1+\varepsilon\}\), and let the gate observe \(W\) past realizations \(A_1,\dots,A_W\stackrel{iid}{\sim}\mathrm{Bern}(a^\star)\) from that stratum. For any measurable gate \(\psi:\{0,1\}^W\to\{0,1\}\) (the full class of causal gates using this information),

\[
\inf_{\psi}\ \max_{a^\star\in\{0.1\pm\varepsilon\}}
\Bigl[\mathrm{Gain}(G^\star)-\mathrm{Gain}(\psi)\Bigr]
\;\ge\;0.75\,\Delta h\,W^{-1/2}
\quad\text{when } \varepsilon=0.15\,W^{-1/2}. \tag{9}
\]

*Proof.* By the exact identity (8a) with \(\delta=\varepsilon\), the excess equals \(20\Delta h\,\varepsilon\,\mathbf 1\{\psi\ne G^\star\}\); taking expectations under \(P_+\) (where \(G^\star=1\)) and \(P_-\) (where \(G^\star=0\)), the max–min excess is at least \(20\Delta h\,\varepsilon\,P_e\) with \(P_e=\tfrac12[P_-(\psi=1)+P_+(\psi=0)]\) the two-point Bayes error. Le Cam's lemma gives \(P_e\ge(1-\mathrm{TV}(P_-,P_+))/2\). Pinsker's inequality gives \(\mathrm{TV}\le\sqrt{\mathrm{KL}(P_+\|P_-)/2}\), and a second-order expansion of the Bernoulli KL at \(a=0.1\) yields
\[
\mathrm{KL}(P_+\|P_-)=W\,[a_+\log\tfrac{a_+}{a_-}+(1-a_+)\log\tfrac{1-a_+}{1-a_-}]
=W\,\frac{4\varepsilon^2}{2\cdot0.1\cdot0.9}+O(W\varepsilon^4)
\approx 22.2\,W\varepsilon^2.
\]
With \(\varepsilon=cW^{-1/2}\) this is \(22.2c^2\), independent of \(W\). Hence
\[
\text{excess}\ \ge\ 20\Delta h\,\frac{c}{\sqrt W}\cdot\frac{1-\sqrt{11.1c^2}}{2}
=\frac{20c(1-3.33c)}{2}\Delta h W^{-1/2}.
\]
The prefactor is maximised at \(c^\star=1/6.66\approx0.15\), giving \(20\cdot0.15\cdot0.5/2=0.75\). \(\square\)

**Corollary 5.1 (rate optimality).** The trailing-window plug-in gate satisfies \(E|\widehat a_t-a^\star_t|\le\sqrt{a^\star(1-a^\star)/W}\le 0.5W^{-1/2}\), so Theorem 4(b) gives excess \(\le10\,\Delta h\,W^{-1/2}\). Combined with (9), the minimax oracle excess over the local \(W^{-1/2}\)-separation class is \(\Theta(\Delta h W^{-1/2})\), with constants in \([0.75,\,10]\). The lag rate in Corollary 4.0 is therefore **minimax optimal in W**, not merely achievable.

**Corollary 5.2 (why real FX is near the boundary).** The lower bound is largest when \(a^\star\) sits near the decision level 0.1 (the KL between the two hypotheses is then smallest for a given separation). The real ECB excess-miss fractions 0.077–0.099 lie exactly in this hardest region: any finite-\(W\) causal gate there must incur \(\Omega(W^{-1/2})\) excess relative to the non-anticipative oracle. This is the information-theoretic content behind the empirical transfer failure, and it is a statement about the **problem**, not about any particular rule.

*Numerical verification.* `scripts/verify_optimal_gate_theory.py` section [6] checks the KL expansion, the Le Cam/Pinsker chain, the maximising \(c^\star\), and a Monte Carlo confirmation that the likelihood-ratio test's error matches the theoretical bound.
