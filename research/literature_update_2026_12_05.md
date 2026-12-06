# Literature gap update — 2026-12-05

## Full text obtained for the closest prior work

The previously inaccessible Cho & Matteson workshop paper is available under a changed title:

> Jason B. Cho and David S. Matteson (2026). *Volatility-Corrected Prediction Intervals: Locally Adaptive Uncertainty Quantification for Probabilistic Time-Series Forecasting*. arXiv:2610.31621, published 2026-10-22.

Full text: https://arxiv.org/html/2610.31621. The earlier ICLR 2026 TSALM workshop abstract corresponded to this work; no 403 workaround was used. This is now the single closest prior paper.

## What it does

- Defines *local scale miscalibration*: TSFM intervals can have near-nominal marginal coverage while local rolling coverage varies systematically.
- VCPI: extract the base forecaster's predictive scale, fit GARCH(1,1) / GJR-GARCH / EGARCH with normal or skewed-t errors to standardized residuals, and apply a multiplicative correction.
- Baselines: Native, ACI, quantile tracking (QT), EnbPI, SPCI.
- Theory: under an upward volatility jump, GARCH's first update is asymptotically closer to the oracle half-width than QT's, because GARCH uses squared-error magnitude while QT uses only a binary miss indicator. Analysis is conditional on a shock event and limited to the first step after the jump.
- Empirical: fixed TSFM context window 256, fixed VCPI calibration window W = 256; horizon blocks 1–4, 5–8, 9–16; RMSCE, marginal coverage, median width.

## What it does NOT do

- No intervention on the base forecaster's context length or effective scale memory.
- No manipulation or diagnostic of conformal score-memory length.
- No factorial crossing of predictor scale memory × calibration score memory.
- No shock-entry/shock-exit/recovery phase split; theory covers only the first step after an upward jump.
- No decomposition attributing adaptation to forecaster-scale versus calibration-memory pathways.

## Implication for this project

The candidate contribution remains viable as a **bounded mechanism study**, not as a new GARCH correction method:

> Under identical trajectories and frozen neural weights, we study how the forecaster's current scale response and the archived calibration-score memory jointly determine interval adaptation at shock entry and exit, and whether the effect survives EWMA/GARCH/strong-adaptive controls.

The report must cite VCPI explicitly and must not claim that GARCH-based correction of neural scale is new. The project's distinctiveness is the cross-intervention, phase decomposition, effective-memory diagnostics, and the honest treatment of null or absorbed effects.
