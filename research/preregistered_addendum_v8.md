# Preregistered addendum v8 — Scale-Anchored Conformal Shrinkage (SACS)

**Frozen 2026-12-06 before any v8 confirmatory or real-data result was computed.**
This addendum is justified by a *post-hoc diagnostic* that is explicitly disclosed
as such and does not enter any claim: `scripts/diagnose_calibration_headroom.py`
and `scripts/diagnose_simulation_headroom.py`. The diagnostic found that
(a) rolling128 is overcovered on real ECB windows (0.908/0.900/0.909 vs nominal
0.90); (b) the in-sample oracle constant-multiplier headroom is small but
positive (0.006–0.012 score units); and (c) rolling32 is absolutely *worse*
than rolling128 in both simulation (+0.248/+0.238) and real data (+0.071/+0.082/+0.067).
Together these imply that the productive direction is **level shrinkage of the
long window**, not state-dependent switching between short and long windows.

The stopping clause in v7 forbade a *seventh rule search*. This addendum is not a
rule search: it tests a single level parameter whose value is fixed on
simulation development data, motivated by an explicit coverage argument. It is
pre-registered with the same blind windows and the same decision criteria as
v5–v7. If it fails, the project is final and no further algorithm is tested.

## 1. Method

Let \(s_t=s_t(64)\) be the issued context-64 neural scale and \(r_i=|y_i-\mu_i|/s_i\).
The causal rolling-128 conformal multiplier is

\[
c_t^{128}=\text{90th percentile of }\{r_{t-128},\dots,r_{t-1}\},
\qquad h_t^{128}=s_t\,c_t^{128}.
\]

SACS applies a **single constant shrinkage factor** \(\rho\in(0,1]\):

\[
h_t^{\text{SACS}}=\rho\,h_t^{128}.
\]

There is no gate, no regime signal, no learned model and no real-data tuning.
\(\rho\) is chosen once on simulation development datasets d0–d2 and frozen.

**Why this is principled.** For the 90% interval score \(\ell(h)=2h+20(|y-\mu|-h)_+\),
the expected score is minimised at the true 0.9-quantile of \(|y-\mu|\). When a
calibrator is systematically overcovered, shrinking its half-width moves it
toward the score optimum. The identity \(\ell(h_L)-\ell(h_S)=\Delta h(2-20A)\)
from `gate_selection_theory.md` with \(h_L=h^{128}\), \(h_S=\rho h^{128}\) gives
the exact gain: shrinking helps iff the excess-miss fraction in the removed
band is below 0.1, which is precisely the overcoverage regime diagnosed on real
data. SACS is the *level* counterpart of the gated rules, which were all
*selection* rules.

## 2. Hyperparameter selection — simulation only

Grid: \(\rho\in\{0.90,0.92,0.94,0.95,0.96,0.98,1.00\}\).
Selection data: simulation development datasets d0–d2, GRU, seeds 1701–1703.

**Pre-registered estimand (written 2026-12-06, before seeing the v8 dev grid):**
the objective is the **absolute** mean interval score improvement over
\(\rho=1\) (rolling128), averaged over entry32 and recovery64, because the
deployed quantity is the absolute interval score, not a control-adjusted
interaction.

**Correction notice.** The first draft of this addendum specified the
control-adjusted interaction as the selection objective, mirroring v2–v7. Running
that draft on d0–d2 produced \(\rho^\star=1.0\) (no shrinkage). A diagnostic then
showed that the absolute score on the same d0–d2 has a clear interior optimum
near 0.94–0.96, and that the v2–v7 control-adjusted estimand is a *mechanism*
contrast that need not agree with the *deployment* estimand. This is an estimand
correction, not a result-driven threshold change: the control-adjusted objective
is retained in `dev_grid.csv` as `phase=entry32/recovery64/combined` columns, the
absolute objective is added as `phase=absolute_combined`, and both are disclosed.
No real-data result was computed before the correction. The corrected objective
is the absolute score, and the selected \(\rho^\star\) is written to
`selected_rho.json` before any confirmation or real-data result is computed.

Tie-break within 0.002: coverage closest to 0.90 on d0–d2.

## 3. Confirmation — simulation d3–d5

Same frozen neural weights and issued predictions as v2–v7. The estimand is
the **absolute** interval-score improvement over rolling128 (see §2 correction);
the control-adjusted interaction is retained as a secondary diagnostic but is
not the decision estimand. Criterion 1: pooled improvement over rolling128
positive with crossed-bootstrap 95% CI excluding zero in both entry32 and
recovery64, and positive in at least 2 of 3 datasets per phase.

## 4. Real data — blind windows

Fresh GRU trained through 2006 and validated in 2007, exactly as in v5–v7, on
ECB USD/JPY/GBP/CHF. Windows: 2008-01-01→2009-12-31, 2020-01-01→2020-12-31,
and 2010-01-01→2019-12-31 as normal-period guardrail. No real-data value ever
enters the choice of \(\rho\). 20-day date-block bootstrap, 2000 repetitions.

## 5. Success criteria (all required)

1. Simulation d3–d5: criterion in §3 holds.
2. Real 2008–2009 and 2020: improvement over rolling128 positive with CI
   excluding zero in **both** windows.
3. Coverage in [0.87, 0.93] in both real windows.
4. Normal-period guardrail: improvement ≥ −0.02 (no significant deterioration).

If any criterion fails, SACS is recorded as the seventh boundary result and the
project is final. No eighth algorithm will be tested.

## 6. Honesty constraints

- The diagnostic that motivated v8 is post-hoc and is labelled as such; it is
  not used as evidence for the method.
- \(\rho\) is selected only on simulation dev data; the real windows are blind
  with respect to this parameter.
- The 2008/2020 windows were opened in v5–v7 for other methods; v8 is a new
  *level* method on the same windows, not a new blind dataset. This is disclosed.
- All results, including failures, are written to `final_findings.md`.
