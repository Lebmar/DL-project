# Preregistered addendum v9 — Plug-in Bayes optimal gate (PBOG)

**Frozen 2026-12-06, before any v9 experiment was run.**
**Theoretical basis:** `research/optimal_gate_theory.md` Theorems 1–3, numerically verified by `scripts/verify_optimal_gate_theory.py`.

## 1. Motivation and difference from v2–v8

All six prior preregistered rules used a hand-picked signal (trailing miss rate, scale gap, scale trend) as a *proxy* for when to widen. Theorem 2 shows the interval-score-optimal predictable gate is not a tuned threshold on such a proxy but the Bayes rule

\[
G_t^\star=\mathbf 1\{\widehat{\mathbb E}[A_t\mid S_t]>0.1\},
\]

where \(A_t\) is the realized excess-miss fraction over the widened band and the threshold 0.1 is forced by the exact identity (1), not tuned. v9 implements a **causal plug-in estimate** of this rule: estimate \(E[A\mid S]\) from past realized scores, fire when the estimate exceeds 0.1. This is a new method class — decision-theoretic gate synthesis — not another proxy rule.

## 2. Signals, widths, and estimator

- Base thresholds: rolling128 \(h_S=s_t q_{128}\), widening to rolling32 \(h_L=s_t q_{32}\) when the gate fires. Note \(q_{32}\) is not necessarily \(>q_{128}\); the algorithm uses the *actual* wider of the two per time point, so \(\Delta h_t=|s_t(q_{32}-q_{128})|\) and \(h_L=\max\). If the two are equal the gate has no effect.
- Signal set \(S_t\) (all predictable, frozen): trailing miss rate of rolling128 over lengths \(L\in\{16,32,64\}\), log scale gap \(\log s_{64}-\log s_{16}\), and trailing interval score. Development selects the single signal by mean gain on d0–d2.
- Estimator: for each time t, use only \(i<t\) realized \(A_i\) (available because \(y_i\) is revealed at i+1) within a trailing window of \(W\in\{128,256\}\) observations; form \(\widehat a_t\) as the smoothed mean of \(A_i\) conditional on the signal being above/below its trailing median. Hyperparameters \((L,W)\) frozen on d0–d2.
- Gate fires iff \(\widehat a_t>0.1+\epsilon\) with \(\epsilon\in\{0,0.01\}\) frozen on dev. The 0.1 is fixed by theory.

## 3. Decision criteria (unchanged structure from v2–v8)

1. **Simulation replication d3–d5, GRU context 64:** mean gain of PBOG over fixed rolling128 positive with crossed-bootstrap 95% CI excluding zero in both entry32 and recovery64, and positive in at least 2 of 3 datasets per phase.
2. **Fresh real-data crosses** (unused in v2–v8): paired interval-score improvement over rolling128 positive with 20-day date-block bootstrap CI excluding zero.
3. **Blind crisis windows** with fresh GRU trained through 2006: improvement \(\ge0\) in 2008–2009 and in 2020, each CI not significantly negative.
4. **Normal-period guardrail 2010–2019:** improvement \(\ge-0.02\).

All criteria must pass for a method claim. Any failure is recorded as a boundary result; no post-hoc retuning after seeing real data.

## 4. Falsification and stopping

If criterion 1 fails, the plug-in Bayes rule does not survive simulation and the project records it as a boundary result. If only 2 fails but 1 passes, this is further evidence of the transfer gap quantified in Theorem 3 and no method claim is made. No further rule search after v9: the theoretical contribution stands independently of the empirical outcome.
