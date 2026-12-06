# First-order analysis of the context × memory interaction

This note supplies a mathematical argument to accompany the experiments. It is deliberately local: it explains why a universal sign for "longer calibration memory" cannot be derived, and why the sign can differ across update rules and phases. It is **not** a coverage theorem and does not predict every empirical cell.

## 1. Exact sensitivity identity

Let $y_t=\sigma_t z_t$ be a zero-centre observation, $s_t(a)$ the frozen neural scale with current context $a\in\{16,64\}$, and $r_i(a)=|y_i|/s_i(a)$ the normalised archived score. A calibrator with memory parameter $m$ produces a threshold $c_t^{(m)}(a)$ from past scores, and the issued half-width is

$$h_t^{(m)}(a)=s_t(a)\,c_t^{(m)}(a).$$

The interval score used in every experiment is the interval width plus a 20× hinge penalty, $\ell_t=2h_t+20\max(|y_t|-h_t,0)$. Its derivative with respect to the half-width is exactly

$$\frac{\partial \ell_t}{\partial h_t}=2-20\,\mathbf 1\{|y_t|>h_t\}.$$

Define the adjusted event-minus-control score $E_p(a,m)$ on phase $p$ and the primary estimand

$$J_p=\bigl[E_p(64,m_{\rm hi})-E_p(64,m_{\rm lo})\bigr]
-\bigl[E_p(16,m_{\rm hi})-E_p(16,m_{\rm lo})\bigr].$$

Because the neural weights are frozen, changing $m$ changes only $c_t$, not $s_t$. For two nearby memory settings and exchange of expectation with differentiation,

$$
E_p(a,m_{\rm hi})-E_p(a,m_{\rm lo})
\;\approx\;
\mathbb E\Bigl[\bigl(2-20\,\mathbf 1\{|y_t|>h_t\}\bigr)\,
s_t(a)\,\Delta c_t(a)\Bigr],
$$

where $\Delta c_t(a)=c_t^{(m_{\rm hi})}(a)-c_t^{(m_{\rm lo})}(a)$. Writing $w_p=\mathbb E[2-20\,\mathbf 1\{|y_t|>h_t\}]$ for the phase's coverage-regime weight and averaging $s_t\Delta c_t$ over the phase,

$$
J_p \;\approx\; w_p\Bigl[\overline{s_t(64)\Delta c_t(64)}-\overline{s_t(16)\Delta c_t(16)}\Bigr].
$$

This identity is exact up to the first-order Taylor step and the replacement of a correlated weight by its phase mean. Two consequences follow immediately:

1. **The coverage regime enters with a sign.** At shock entry in our experiments coverage is about $0.73$, so the miss probability exceeds $0.1$ and $w_{\rm entry}<0$; widening helps on average. In recovery coverage returns near nominal, $w_{\rm recovery}$ can be positive, so the same threshold change can have the opposite effect on the score. This is a mathematical reason to analyse entry and recovery separately.
2. **A context effect requires a *differential* threshold response.** If $\Delta c_t(64)=\Delta c_t(16)$, then $J_p\approx w_p\,\Delta c_t\,[\overline{s_t(64)}-\overline{s_t(16)}]$, which is generally nonzero; but it is a scale-level effect, not a memory effect. A genuine context × memory interaction requires $\Delta c_t$ itself to depend on $a$ through the archived normalised scores.

## 2. First-order pass-through of archived inflation

In a sustained shock, archived normalised scores are inflated: $r_i(a)\approx e_i(a)|z_i|$ with $e_i(a)=\sigma_i/s_i(a)>1$ when the scale lags the true volatility. Write the threshold response as

$$c_t^{(m)}(a)\;\approx\;c_0+\beta_m\,\bar e_t(a),\qquad \beta_m\ge 0,$$

where $\beta_m$ is the pass-through coefficient from archived inflation into the current threshold. Then

$$\Delta c_t(a)\approx(\beta_{m_{\rm hi}}-\beta_{m_{\rm lo}})\,\bar e_t(a),$$

and, since $\bar e_t(64)\neq \bar e_t(16)$ whenever the two contexts have different effective memory,

$$
J_p \;\approx\;
w_p\,(\beta_{m_{\rm hi}}-\beta_{m_{\rm lo}})
\Bigl[\overline{s_t(64)\bar e_t(64)}-\overline{s_t(16)\bar e_t(16)}\Bigr].
$$

The bracket is an empirical quantity fixed by the frozen forecaster; $\Delta\beta$ is a property of the **calibration update rule**, but its sign cannot be read off from the words "longer" or "shorter" memory:

- **Coverage-feedback gain** (ACI, $\alpha_{t+1}=\alpha_t+\gamma(\alpha-\mathbf 1\{|y_t|>h_t\})$): $\gamma$ changes how fast the target level moves after a miss; a larger $\gamma$ is a *faster* response, hence a *shorter* effective memory.
- **Strongly-adaptive lifetime / EWMA decay** (SAOCP lifetime, two-EWMA decay): a larger value keeps older scores longer, hence a *longer* effective memory, but it changes the threshold through a different recurrence (expert weights or averaged scores), not through the ACI coverage-feedback recursion.
- **Rolling quantile window** $W$: $W$ changes which archived scores enter an empirical quantile. If a fraction $\phi_W$ of the window is post-onset, then $\beta_W\approx\phi_W$, so $\partial\beta/\partial W$ can be positive or negative depending on $W$ and the time since onset.

Because these three recurrences differ, $\Delta\beta$ is a rule-specific quantity that must be *measured* by crossing context with the memory parameter; it is not implied by a scalar ordering of memory lengths. Indeed, the corrected experiment (see `research/adaptive_memory_correction.md`) finds the same sign for ACI gain, SAOCP lifetime and two-EWMA decay, and the opposite sign for the rolling quantile window. A heuristic that assigned opposite signs to ACI and the other two rules on the basis of "short vs long memory" would have been wrong.

Therefore the sign of $J_p$ is the product of a coverage-regime weight, a rule-specific threshold derivative, and a forecaster-specific memory separation. It is **not** a monotone function of a scalar "memory length". This is the precise sense in which the empirical finding "the sign depends on the calibration rule and on the phase" is a mechanism-level, rather than a universal, statement.

## 3. What this argument does and does not establish

- **Establishes:** an exact sensitivity identity for the estimand; a sign mechanism for phase reversal through $w_p$; a first-order explanation for why different update rules can flip the interaction sign; a formal reason not to interpret "long memory" as a context-independent cause.
- **Does not establish:** a finite-sample or asymptotic coverage guarantee; a theorem that a particular rule must give a particular sign in every dataset; a causal mediation percentage for either pathway. The component decomposition in the experiments is an exact algebraic identity in the estimand, not a structural causal model.
- **Falsifiability:** the approximation predicts that changing the coverage regime (e.g. moving from entry to recovery, or changing the hinge weight) should change the sign of $J_p$ for a fixed update rule. This is tested by the phase-split results and by the adaptive-memory crossing.

## 4. Use in the report

A two-sentence version goes in the main text; the full identity and caveats go in the appendix. The report never claims a theorem or a coverage guarantee.
