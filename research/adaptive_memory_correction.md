# Methodological correction: adaptive-memory crossing (2026-12-05)

## What was wrong

The first version of `scripts/run_adaptive_memory_grid.py` (output: `outputs/adaptive_memory_grid_all6_invalid_v1/`) made two errors:

1. **Contexts were pooled in the accumulator.** Records were keyed by `(dataset, architecture, method, level, phase)` without the forecaster context. The reported "interaction" was therefore
   `[mean adjusted score at high memory over both contexts] - [mean at low memory over both contexts]`,
   i.e. the *average effect of the memory parameter*, not a context × memory interaction.
2. **Two-EWMA ignored the neural scale.** `two_ewma_half(y, fast)` built its EWMA from raw $y^2$ and returned $Q_{0.9}$ times that average. It was forecaster-independent, so it could not produce a context interaction by construction. Its large positive number (about $+0.39$ to $+0.51$) was the global effect of changing the EWMA decay, mislabelled as an interaction.

These errors affected only the adaptive-memory crossing experiment. The primary crossed simulation, decomposition, effective-memory mediation, strong baselines and sealed ECB holdout use different scripts and were not affected.

## What was fixed

1. Keys now include `context`; the corrected estimand is
   `[(high memory - low memory) at context 64] - [(high memory - low memory) at context 16]`,
   with crossed bootstrap over seeds and paths. Per-context memory effects are exported separately to `adaptive_memory_by_context.csv` for audit.
2. `two_ewma_half(y, scale, fast)` now computes EWMA of the *normalised* squared scores $(y/s)^2$ and rescales by the issued scale, so the rule consumes the same issued predictions as every other method.
3. The old output directory was preserved as `adaptive_memory_grid_all6_invalid_v1` and must not be used in any report, figure or claim.

## Consequence for the scientific claim

The invalid v1 table suggested that the interaction sign flips between threshold feedback (negative for ACI) and squared-error/averaging rules (positive for SAOCP/two-EWMA). A 12-file smoke test of the corrected script no longer shows this pattern: ACI gain, SAOCP lifetime and two-EWMA decay all have positive entry interactions on the first datasets, while the rolling quantile window remains negative. The final claim must be based on the corrected full run and must be worded as a dependence on the *calibration rule*, not on a narrative about short versus long memory.

The theoretical note `research/theoretical_analysis.md` was revised in the same way: it now supplies an exact sensitivity identity and explicitly refuses to assign a sign from memory-length intuition alone.

## Status

Corrected full run: `outputs/adaptive_memory_grid_corrected_run.log` → `outputs/adaptive_memory_grid_all6/`. Report, slides, video and `final_findings.md` must be regenerated from the corrected table before submission.
