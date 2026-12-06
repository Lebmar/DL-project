# Preregistered addendum — strong-adaptive memory crossing

Frozen 2026-12-05 after the main simulation and before any adaptive-memory crossing runs. This addendum addresses the Gate 3 limitation that scalar or window-free baselines cannot define the crossed estimand.

## New question
Does the forecaster context interaction survive when the calibration method has its own explicit memory parameter, not only a rolling window?

## Fixed inputs
- Issued predictions from all confirmatory run directories, covering six datasets × ten training seeds per architecture; primary Gaussian κ=3, D=128 files only.
- Forecaster contexts a ∈ {16, 64}; identical issued scales and identical observed returns for all methods.
- Phases: entry32 and recovery64, event minus matched no-change control at the same absolute dates.
- True scale, onset, duration and future labels remain evaluation-only.

## Methods and memory grids
- SAOCP from the pinned author source with lifetime ∈ {4, 8, 16}. All other author defaults fixed; maximum score scale estimated only from pre-onset control scores.
- ACI with γ ∈ {0.005, 0.01, 0.02}, clipped alpha to [0.01, 0.5] as in the existing public-FX pilot.
- SF-OGD is retained as a no-lifetime strong control.
- A matched-input two-EWMA rule with slow decay fixed at 0.98 and fast decay ∈ {0.80, 0.90} is the simple-rule control.

## Estimand
For each calibration method m and memory levels h_lo, h_hi:
\[
J^{m}_{p}=[E^{m}_{p}(64,h_{hi})-E^{m}_{p}(64,h_{lo})]-[E^{m}_{p}(16,h_{hi})-E^{m}_{p}(16,h_{lo})].
\]
For SAOCP, h is lifetime; for ACI, h is γ; for two-EWMA, h is the fast-decay weight. This mirrors the rolling-window estimand.

## Inference and decision
- 2000 crossed bootstrap resamples of training seeds and paired paths within each dataset.
- SAOCP uses 32 paths per seed for compute reasons; ACI and two-EWMA use all 128 paths.
- A strong-adaptive memory interaction is supported only if its crossed 95% interval excludes zero in at least two datasets and the sign agrees in at least four of five seeds.
- If supported, the contribution is upgraded to: the forecaster-pathway interaction persists under parameterised strong adaptive calibration. If not supported, the contribution is sharpened to: the rolling-window interaction is absorbed when calibration memory is tuned by strong adaptive rules, and the report must say so explicitly.
- No hyperparameters are chosen on the sealed ECB segment; that segment has already been opened once and will not be revisited.

## Effective-memory mediation addendum
Using existing diagnostics only, define per-fit effective-memory statistics: pulse-response half-life, response area over lags 0–32, and truncation-decay index. Test whether the difference between context 64 and 16 predicts the magnitude of J across 30 fits using Spearman correlation with a fit-level bootstrap. No new simulation data are generated for this analysis.
