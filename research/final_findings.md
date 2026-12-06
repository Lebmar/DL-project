# Final findings — frozen 2026-12-05

All numbers come from artifacts generated in this session. The proposal appendix's unreplicated claims are not used.

## Decision gates

### Gate 1 — mechanism supported, conditional on duration and architecture
Primary contrast: adjusted context × calibration-window interaction on 90% interval score. Final basis: **six generator-seed datasets × 10 training seeds per architecture × 128 paired paths**, crossed bootstrap within dataset. Single-number summaries (e.g. −0.249) are the unweighted mean of the six per-dataset crossed-bootstrap point estimates, each averaged over ten training seeds; they are not a seed-pooled bootstrap. (An earlier pooled check gave −0.256 because it mixed duplicate output directories; the canonical basis is `outputs/combined_seeds/combined_effects.csv`.) The six datasets are six seeds of one generator, not six data-generating mechanisms.

- GRU, entry32 after D=128: negative CI excluding zero in **6/6 datasets**, mean ≈ −0.249.
- GRU, recovery64 after D=128: negative in **4/6 datasets**, mean ≈ −0.029.
- TCN, entry32 after D=128: negative in **1/6 datasets**, mean ≈ −0.118.
- TCN, recovery64 after D=128: negative in **4/6 datasets**, mean ≈ −0.042.
- D=1 is null in all cells, as expected from indistinguishable short pulses.

Conclusion: Gate 1 passes for GRU entry and for recovery in both architectures. The earlier 5-seed/3-dataset TCN entry support does not survive the full replication.

### Gate 2 — pathway attribution is phase-dependent
Both decomposition orders were checked and identities hold numerically.

With 6 datasets, 10 GRU seeds and D=128:

- **Current-scale component:** negative at entry in **6/6 datasets** (mean −0.117) and **positive at recovery in 6/6** (mean +0.039). The pathway reverses sign across phases.
- **Archive-denominator component:** negative in both entry (mean −0.132) and recovery (mean −0.068), with CI excluding zero in **6/6 datasets in both phases**.
- The net recovery interaction is a partial cancellation between a positive current-scale term and a negative archive term, and is significant in 4/6 datasets.
- In TCN, the net recovery effect replicates but the component decomposition is unstable (archive term significant in 2/6). The clean GRU sign reversal is architecture-specific within this training setup.
- This sign reversal of the current-scale pathway is the central mechanistic insight. It is not a claim that either component is a unique causal mediation percentage.

### Gate 3 — strong baselines
- The baseline script reproduces the simulation rolling interaction exactly (e.g., GRU D=128 entry32: −0.2501, −0.2364, −0.2807 across datasets), confirming the scoring pipeline.
- EWMA, double-EWMA, GARCH-t, ACI, SF-OGD and SAOCP were run on the same issued predictions with causal scoring. At entry GARCH-t ≈ 9.1–9.5 vs rolling128 ≈ 10.1–10.7; in recovery SAOCP ≈ 0.39–0.46 vs rolling128 ≈ 0.84–1.01. None of these scalar/window-free methods has a context × window interaction by construction, so none can absorb the pathway effect within this design.
- The result is therefore bounded to rolling calibration under frozen neural weights; no universal advantage over strong adaptive methods is claimed.

### Gate 4 — no new module
No neural-specific failure survived beyond controls in a form that a matched-input simple rule failed to reproduce. The contribution is a reproducible, phase-resolved mechanism diagnosis, not a new conformal algorithm or theorem.

## Robustness

- Effect magnitude scales with shock amplitude: κ = 0.5 is null; κ = 2 and κ = 4 preserve the negative entry effect for sustained events.
- Variance-standardized Student-t(5) and AR(1) stochastic-volatility families preserve the GRU entry direction for κ ≥ 2, D = 128 in all 6 datasets; TCN is more variable and sometimes crosses zero.
- Effective-memory diagnostics show nominal context is not effective memory: GRU context-16 pulse response truncates after ~17 lags, while context-64 retains a small tail beyond lag 32; truncation sensitivity is nonzero at 16/32 only for context 64. TCN pulse responses are irregular despite a 63-step receptive field.

## Sealed public-data confirmation

- ECB euro reference rates, USD/JPY/GBP/CHF; sealed holdout 2026-10-12 to 2026-12-04, 40 observation days. Model training through 2018, validation 2019–2020; no post-hoc tuning.
- 20-day date-block bootstrap preserving cross-currency dependence:
  - Interval-score interaction: **−0.03137, 95% CI [−0.05947, −0.01150]** (same sign as simulation).
  - Coverage interaction: +0.01250 [0.00833, 0.02083].
  - Width interaction: +0.02969 [0.00857, 0.04675].
- Interpretation: the direction replicates on genuinely unseen public data, but the segment is short and four EUR crosses are not independent assets. This is confirmatory only relative to the preregistered protocol, not a broad market claim.

## Addendum 2026-12-05: adaptive-memory crossing and mediation

### Gate 3 addendum — corrected estimand: rule dependence, not a short/long-memory flip
**The first version of this experiment was invalid** (contexts pooled in the accumulator; two-EWMA ignored the neural scale). See `research/adaptive_memory_correction.md`; the old outputs are preserved in `adaptive_memory_grid_all6_invalid_v1` and excluded from all claims. The corrected estimand is the context-64 memory effect minus the context-16 memory effect, on 6 datasets × 10 seeds × 2 architectures:

- **ACI gain** $\gamma\in\{0.005,0.020\}$ (larger $\gamma$ = faster adaptation): entry interaction **positive in 6/6 GRU** datasets (mean +0.053), positive in 1/6 TCN (mean +0.037, wide intervals); recovery **negative in 6/6 GRU** (mean −0.074) and 4/6 TCN (mean −0.037).
- **SAOCP lifetime** $\{4,16\}$ (larger = longer memory): entry point estimates positive (+0.025 GRU, +0.005 TCN) but **no CI excludes zero in any dataset**; recovery near zero.
- **Two-EWMA fast decay** $\{0.80,0.90\}$ (larger = longer memory): entry **positive in 6/6 GRU** (mean +0.029) and 4/6 TCN (mean +0.027); recovery small positive (+0.007 both).

Interpretation: the rolling quantile window has a negative entry interaction, whereas all three parameterised adaptive rules have positive entry point estimates; support is strongest for ACI gain and two-EWMA decay, and SAOCP is essentially null. ACI additionally reverses sign between entry and recovery, matching the coverage-weight argument in `research/theoretical_analysis.md`. The forecaster-context effect is **not a monotone function of a memory length**: the sign depends on the calibration rule and on the coverage regime. This is weaker than the invalid v1 claim of a clean ACI-versus-SAOCP/EWMA sign flip, but it is reproducible and correctly measured.

### Effective-memory mediation
Across 120 fits (6 datasets × 10 seeds × 2 architectures), the context-64 minus context-16 effective-memory separation predicts the entry interaction:
- pulse-area difference: Spearman ρ = −0.545, bootstrap 95% CI [−0.680, −0.380]
- pulse-tail difference: CI includes zero

This is a fit-level association, not a causal mediation claim.

## Addendum 2026-12-05 v2: preregistered coverage-gated rule (boundary result)

A second preregistered addendum tested whether the phase dependence could be turned into a deployable rule (`research/preregistered_addendum_v2.md`). CSGM switches between rolling windows 32 and 128 using a trailing miss rate from the short-window calibration series, with no event labels or future data. Hyperparameters were selected on development datasets 0–2 (GRU, context 64): \(L=32\), \(\tau=0.12\); the better fixed comparator was rolling128.

- Replication datasets 3–5, GRU context 64, CSGM minus fixed rolling128: entry32 improvements \(-0.126, -0.055, +0.046\) (positive in 1/3), recovery64 improvements \(+0.128, +0.176, +0.231\) (positive in 3/3), phase-averaged improvements \(+0.001, +0.061, +0.139\) (positive in 3/3).
- The preregistered success criterion required entry support in 3/3 datasets; that criterion **fails**. The rule is therefore a boundary result: it removes the recovery penalty of a long fixed window but cannot recover the entry benefit at shock onset because the gate reacts only after misses accumulate.
- Fresh, previously unused ECB crosses AUD/CAD/NOK/SEK/NZD (evaluation 2021-01-01 to 2026-10-09; the earlier sealed segment was not reused): paired interval-score improvement of fixed rolling128 over CSGM at context 64 is \(-0.0417\), 95% block-bootstrap CI \([-0.0611,-0.0242]\). CSGM is worse than the fixed comparator on these crosses; no method claim is made.
- A local theory note (`research/phase_dependence_theory.md`) upgrades the first-order identity to a proposition: under a nonnegative threshold change and positive pass-through, the sign of the memory effect equals the sign of \(2-20p_{\rm miss}\), so it reverses when phase coverage crosses 0.9. This explains the entry/recovery reversal, the recovery-side success of the gate, and its entry-side lag. It is not a coverage theorem.

## Addendum 2026-12-05 v3/v4: further preregistered rule attempts

Two additional preregistered attempts were made after v2. Both are reported because selecting only a favourable attempt would be misleading.

**v3 — CDGC (`research/preregistered_addendum_v3.md`).** The gate uses the short-window trend of \(\log s(64)-\log s(16)\): enter long window on positive trend, short window on negative trend. Development datasets 0–2 selected \(L=32,\theta=0.02\). On replication datasets 3–5, GRU context 64, CDGC improves over fixed rolling128 in entry32 (pooled \(+0.141\), CI \([0.048,0.236]\)), recovery64 (pooled \(+0.099\), CI \([0.072,0.128]\)) and the phase average (pooled \(+0.120\), CI \([0.068,0.173]\)); each phase is positive in 3/3 datasets. On a fresh ECB cross set (PLN/CZK/HUF/ISK/TRY/BRL/MXN/ZAR) CDGC is statistically indistinguishable from rolling128 (paired difference \(-0.020\), CI \([-0.067,0.040]\)), so the real-data criterion is not met.

**v4 — DL-CDGC (`research/preregistered_addendum_v4.md`).** The rule keeps rolling128 by default and switches to rolling32 only when the scale trend is negative and the trailing miss rate is low. Development selected \(L=16,\theta=0.01,L_p=64,\tau=0.10\). Replication GRU context 64 shows positive phase-average improvement in 3/3 datasets with CIs excluding zero; pooled improvement \(+0.045\), CI \([0.028,0.062]\). On a second fresh ECB cross set (CNY/HKD/SGD/KRW/INR/IDR/MYR/PHP/THB/ILS) the rule is marginally worse than rolling128 (paired difference \(-0.0077\), CI \([-0.0140,-0.0012]\)), so the real-data criterion again fails.

**Theory upgrade.** `research/phase_dependence_theory.md` now states an exact finite-path identity
\(\ell(h_1)-\ell(h_0)=\Delta h(2-20A)\), where \(A\) is the fraction of the widened region above the observation. This removes the Taylor approximation from the core argument and yields a sign proposition under an explicit covariance condition. It remains a local identity, not a coverage theorem.

**Overall method verdict on gated rules.** Three preregistered gated rules all improved simulation recovery and two improved simulation entry, but none established a transferable interval-score advantage over a strong fixed rolling128 calibration on genuinely fresh ECB crosses.

## Addendum 2026-12-06 v5: cross-context hedge conformal (boundary result)

A fourth preregistered attempt abandoned phase gating and instead built a predictable online ensemble of four conformal experts \((\text{context},\text{window})\in\{16,64\}\times\{32,128\}\) (`research/preregistered_addendum_v5.md`, `scripts/run_cross_context_conformal.py`). Exponential-weights losses use only past interval scores; the ensemble half-width is a convex mixture of expert half-widths. Development datasets 0–2 (GRU) froze \(\eta=0.01\), half-life \(H=64\).

- Replication datasets 3–5, GRU: improvement over fixed rolling128 is pooled \(+0.108\), CI \([0.026,0.192]\) at entry32 and \(+0.133\), CI \([0.113,0.156]\) at recovery64. Both crossed-bootstrap CIs exclude zero; simulation criterion passes.
- Blind crisis windows were evaluated with a **fresh GRU trained only through 2006** and validated in 2007, so neither 2008–2009 nor 2020 entered training or checkpoint selection. On 2008–2009 the improvement over rolling128 is \(+0.0048\), CI \([-0.051,0.067]\); on 2020 it is \(-0.0089\), CI \([-0.064,0.063]\). Neither CI excludes zero, and 2020 is negative. Both real-data criteria fail.
- Normal-period guardrail 2010–2019: \(-0.0133\), CI \([-0.029,0.004]\), within the pre-registered 0.02 tolerance. CCHC coverage is 0.918 and 0.910 in the two crisis windows, inside the preregistered band.
- `research/cross_context_conformal_theory.md` gives an exact convexity inequality for the ensemble interval score and a bounded-regret statement relative to the best fixed expert. It explicitly does **not** claim marginal coverage for a predictable mixture.

## Addendum 2026-12-06 v6: memory-stratified conformal (boundary result)

A fifth preregistered attempt changed the endpoint from mean interval score to **conditional coverage** (`research/preregistered_addendum_v6.md`, `scripts/run_memory_stratified_conformal.py`). The binary stratum \(g_t=\mathbf 1\{\log s_t(64)-\log s_t(16)>0\}\) partitions time by observable neural memory separation; MSC uses within-stratum rolling conformal quantiles, while the comparator pools all times.

- Simulation d3–d5, GRU: the coverage-deviation measure \(D\) falls from 0.0199 to 0.0105, but the mean interval score rises by 0.039, violating the pre-registered 0.02 guardrail.
- Fresh unused ECB crosses DKK/RON, 2021–2026: \(\Delta_D=-0.0030\), CI \([-0.0060,0.0028]\); score difference \(+0.0001\). No conditional-coverage gain.
- Pre-opened 2008–2009 and 2020 windows: \(\Delta_D=-0.0104\) and \(-0.0118\), both CIs including zero; score worse in 2008. Both fail.
- MSC is therefore recorded as a fourth boundary result. The theory note states finite-sample conditional validity under within-stratum exchangeability, but explicitly does not claim mean-score superiority.

## Addendum 2026-12-06 v7: conditional quantile conformal (boundary result)

A sixth preregistered attempt changed the **algorithm class** (`research/preregistered_addendum_v7.md`, `scripts/run_conditional_quantile_conformal.py`). Instead of a scalar multiplier on a single neural scale, CQR-NM learns two conditional quantile functions from causal neural-memory features (scale gap, log scale, trailing residual and miss statistics) and applies a split-conformal correction, giving an asymmetric, feature-dependent interval. The Romano–Corbett–Candès finite-sample marginal coverage guarantee is inherited, not new.

- Development d0–d2 (GRU, seeds 1701–1703, leave-one-dataset-out CV) froze `max_iter=120, lr=0.05, max_leaf_nodes=15, min_samples_leaf=40`, CV coverage 0.901.
- Replication d3–d5 GRU: improvement over rolling128 is **+0.307** at entry32 (95% crossed-bootstrap CI [0.265, 0.354]) and **+0.306** at recovery64 (CI [0.274, 0.339]), positive in 3/3 datasets in both phases. Criterion 1 passes; the magnitude is the largest of any attempt.
- Blind crisis windows with a fresh GRU trained through 2006: 2008–2009 improvement **−0.658**, CI [−1.203, −0.257], CQR coverage 0.785; 2020 improvement **−0.165**, CI [−0.290, 0.005], coverage 0.910. Normal-period guardrail 2010–2019 improvement **−0.210**, CI [−0.260, −0.164].
- Criteria 2–4 fail; CQR-NM is a boundary result. A post-hoc yearly-refit diagnostic (`scripts/diagnose_cqr_rolling_refit.py`) restores coverage to 0.87–0.91 but still loses on score in all three windows, so the failure is not due to a stale 2007 model. `research/conditional_quantile_conformal_theory.md` states the inherited validity, the scope, and the empirical outcome.

## Unified theory of the negative results

`research/gate_selection_theory.md` derives a necessary condition for **any** predictable memory gate to beat a fixed threshold. From the exact identity \(\ell(h_L)-\ell(h_S)=(h_L-h_S)(2-20A)\), a gate that widens intervals when it fires can improve expected score only if \(\mathbb E[A_t\mid G_t=1]>0.1\), i.e. it must select an undercoverage regime. In the 2021+ pilot, the positive scale-gap stratum has miss rate 0.0775 and the non-positive stratum 0.0994: the observable memory signal selects the wrong regime on real FX, explaining why v2–v5 transferred poorly. This turns the sequence of boundary results into one falsifiable design criterion rather than a set of ad hoc failures.

**Overall method verdict.** Six preregistered calibration rules — three phase gates, one predictable conformal ensemble, one stratified conformal rule and one conditional-quantile conformal algorithm — all improved simulation replication (CQR-NM by the largest margin, +0.31), but none established a transferable interval-score advantage over a strong fixed rolling128 calibrator on genuinely fresh or blind real-data segments. The failure persists across three different algorithm classes and after correcting for stale-model deployment, which is strong evidence that the limitation is in the real-data signal rather than in any one rule. The appropriate claim remains a mechanism diagnosis with exact local theory, a necessary coverage-selection condition, and reproducible boundary results — not a new algorithm.

## Final contribution statement

> Under identical trajectories and frozen neural weights, forecaster context changes the effect of calibration memory, but its direction depends on the calibration rule, the coverage regime and the neural architecture. The rolling quantile window gives a negative GRU entry interaction; parameterised adaptive rules give positive entry point estimates, with support for ACI gain and two-EWMA decay and a near-null SAOCP lifetime, and ACI reverses sign in recovery. The GRU entry effect does not replicate in TCN after ten seeds, while the recovery effect does. In GRU, the current-scale pathway reverses sign from negative at entry to positive in recovery, while the archived-denominator pathway stays negative in both phases, producing partial cancellation after the shock. Entry magnitude scales with shock amplitude and is associated with measured effective-memory separation; the simulation direction replicates on a sealed ECB holdout. An exact local identity and sign proposition explain the phase reversal through the interval-score coverage weight; an exact convexity/regret note bounds a predictable conformal ensemble relative to its fixed experts; a necessary coverage-selection condition explains why memory gates that succeed in simulation fail on real FX. Six preregistered calibration rules across three algorithm classes are reported as boundary results rather than deployable methods; a post-hoc refit diagnostic shows the failure is not a stale-model artifact. We report a bounded, architecture- and rule-dependent diagnosis with local theory, not a new algorithm, coverage guarantee, or universal neural advantage.

## Limitations to state in the report

- Six generator-seed datasets, ten training seeds per architecture and 128 paired paths; CIs reflect crossed seed/path resampling within dataset. Six seeds of one generator are not a broad-population claim.
- The a ≠ b intervention is diagnostic, not a deployable interval with coverage guarantee.
- Event labels and true scale are evaluation-only; onset32 contains recovery for short events.
- No full-text claim of uniqueness: VCPI (arXiv:2610.31621) covers GARCH correction of TSFM scale but not the crossed memory design or phase decomposition.
- The v1 adaptive-memory crossing was invalid and is excluded; the corrected table is the only admissible adaptive evidence.
- Sealed real-data segment is 40 days; no regime ground truth; 2021–2026-10-09 remains exploratory.
- All six preregistered calibration rules failed their real-data criterion; v3 was statistically indistinguishable from rolling128, v4 was marginally worse, v5 (CCHC) was statistically indistinguishable on blind crisis windows, v6 (MSC) did not improve conditional coverage, and v7 (CQR-NM) was significantly worse on both blind windows despite the largest simulation gain. They are reported as boundary results, not deployable methods, and the full attempt sequence is disclosed.
- The v5 blind check uses a fresh GRU trained through 2006; it is not directly comparable in absolute score to checkpoints trained through 2018, only to rolling128 computed from the same issued scales.

## Addendum 2026-12-06 v9: plug-in Bayes gate (boundary result) + theory upgrade

A seventh preregistered attempt (`research/preregistered_addendum_v9.md`) implemented the decision-theoretic gate of `research/optimal_gate_theory.md` Theorem 2: a causal plug-in estimate of \(E[A_t\mid S_t]\) firing at the theory-forced level 0.1. Development d0–d2 froze signal `miss64`, \(L=16,W=128,\epsilon=0\). On confirmation d3–d5 GRU, entry32 gain is **+0.0293** [0.0244, 0.0346] (3/3 datasets positive) but recovery64 gain is **−0.0160** [−0.0201, −0.0123] (0/3 positive). Criterion 1 fails; no real-data run was performed under the frozen protocol.

**Why this failure is theoretically predicted, not another surprise.** Direct measurement of Theorem 1's condition on the selected states gives \(E[A_t\mid \widehat G_t=1]=0.0845\) at entry and \(0.0800\) at recovery — both below 0.1, so Theorem 1 forces a nonpositive recovery gain. Only 3.3% of entry paths and 0% of recovery paths satisfy the theoretical condition. This is the first experiment in the project whose failure is entailed by a theorem stated before it ran.

## Theory upgrade — the main new contribution of this session

`research/optimal_gate_theory.md` upgrades the earlier necessary condition into a complete decision theory, all numerically verified by `scripts/verify_optimal_gate_theory.py`:

- **Theorem 1 (necessary and sufficient).** \(\mathrm{Gain}_G=20\,E[G\Delta h](\bar A_G-0.1)\); a predictable gate improves interval score **iff** its \(\Delta h\)-weighted selected excess-miss fraction exceeds 0.1. The previous note's condition was necessary; under equal widening it is also sufficient, and the weighted form is exact for variable widening.
- **Theorem 2 (optimal gate).** Among all gates measurable w.r.t. a signal \(S_t\), the score-optimal rule is the Bayes rule \(G_t^\star=\mathbf 1\{E[\Delta h A\mid S_t]>0.1\,E[\Delta h\mid S_t]\}\). Every one of v2–v9 was a hand-picked proxy for this rule; none estimated the decision quantity itself.
- **Theorem 3 (transfer bound).** \(\mathrm{Gain}^{\rm tar}>0\iff\delta_G>-\mu_G\), where \(\mu_G=\bar A_G^{\rm sim}-0.1\) is the source margin and \(\delta_G\) the domain shift in the selected excess-miss fraction. Small simulation margins are fragile; support mismatch implies no signal-based rule can transfer.
- **Theorem 4 (oracle inequality).** The Bayes rule is non-anticipative (\(A_t\) needs \(y_t\)); any causal plug-in gate has excess gain at most \(20E[\Delta h\,\mathbf 1\{|\widehat a-a^\star|>\delta(s)\}]\). Corollary: regime changes impose an irreducible \(O(W)\) detection lag, and domains with \(a^\star\) near 0.1 have vanishing decision margins where finite-sample estimates likely flip sign. This explains, from first principles, both the entry-side lag of every gate and the real-FX transfer failure.

**Revised contribution statement.** The contribution is now twofold: (i) a reproducible, phase-resolved mechanism diagnosis with an exact local identity and a sealed real-data confirmation of the interaction sign; and (ii) a complete decision theory of predictable calibration gates — necessary and sufficient condition, closed-form optimal rule, simulation-to-target transfer bound, and an oracle inequality for implementable gates — that turns seven boundary results from a list of failures into consequences of four theorems. We still do **not** claim a deployable new algorithm, a marginal coverage guarantee, or a universal neural advantage.

## 2026-12-06 theory upgrade (second pass): sharp oracle inequality

The initial Theorem 4 used a loose 0/1 bound (excess 0.13 against bound 2.04, a 15x gap). It has been replaced in `research/optimal_gate_theory.md` by a **sharp** result, verified in `scripts/verify_optimal_gate_theory.py`:

- **(8a) Exact oracle identity:** \(\mathrm{Gain}(G^\star)-\mathrm{Gain}(\widehat G)=20\,E[\Delta h\,\delta\,\mathbf 1\{\widehat G\ne G^\star\}]\) with \(\delta=|a^\star-0.1|\). Verified at machine precision (residual 2.8e-17).
- **(8b) Sharp oracle inequality:** excess \(\le 20\,E[\Delta h\,|\widehat a-a^\star|]\), the direct analogue of the classical plug-in classification excess bound \(2E|\widehat\eta-\eta|\). Numerically 0.63 vs the old loose bound 2.04 — a 3.2x tightening.
- **(8c) Margin form:** excess \(\le 20\,E[\Delta h\,\delta\,\mathbf 1\{|\widehat a-a^\star|>\delta\}]\), numerically 0.19.
- **Corollary 4.0 (testable rate):** a trailing-window plug-in estimate pays oracle excess \(O(E[\Delta h]\,W^{-1/2})\), improved to \(O(W^{-(\kappa+1)/2})\) under a margin condition \(P(\delta\le u)\le Cu^\kappa\). `scripts/verify_oracle_rate.py` confirms a monotone decay from 0.297 (W=8) to 0.0025 (W=256), fitted exponent 1.27.

This converts the Contribution from "a diagnosis plus boundary results" into a **four-theorem decision theory** (necessary-and-sufficient gain condition, closed-form Bayes gate, transfer bound, sharp oracle inequality with a verified rate). Every theorem is numerically checked. No new algorithm claim is made: the theory explains why the seven preregistered rules behave as they do, including the fact that v9's recovery failure was predicted by Theorem 1 before it ran.

## 2026-12-06 theory upgrade (third pass): minimax lower bound

`research/optimal_gate_theory.md` Theorem 5 adds the matching lower bound to Corollary 4.0:

- **Theorem 5.** For any causal gate using \(W\) past observations, the worst-case oracle excess over the local alternative \(a^\star=0.1\pm0.15W^{-1/2}\) is at least \(0.75\,\Delta h\,W^{-1/2}\). Proof: exact identity (8a) + Le Cam two-point lemma + Pinsker KL bound; the Bernoulli KL expansion has relative error 0.45% at \(W=10^4\), and Monte Carlo confirms the two-point error (0.301) exceeds the Le Cam lower bound (0.249).
- **Corollary 5.1 (rate optimality).** Theorem 4(b) gives a matching upper bound \(10\,\Delta h\,W^{-1/2}\), so the minimax oracle excess is \(\Theta(\Delta h W^{-1/2})\) with constants in \([0.75,10]\). The detectability lag is minimax optimal in \(W\), not merely achievable by the chosen estimator.
- **Corollary 5.2.** The lower bound is largest near \(a^\star=0.1\), precisely where real ECB excess-miss fractions (0.077–0.099) sit. Any finite-\(W\) causal gate there must pay \(\Omega(W^{-1/2})\) relative to the non-anticipative oracle: the transfer failure is an information-theoretic property of the problem.

All five theorems are now numerically verified in `scripts/verify_optimal_gate_theory.py` (`ALL CHECKS PASSED (Theorems 1-5)`). The theoretical contribution is complete: exact gain characterization, closed-form optimal gate, transfer bound, sharp oracle inequality with verified rate, and a matching minimax lower bound.
