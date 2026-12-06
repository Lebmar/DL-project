# Effective-memory mediation note — 2026-12-05

Addendum analysis under `research/preregistered_addendum_2026_12_05.md`. No new simulation data were generated.

## Fit-level test
For each of the 30 frozen fits, we computed the entry32 interval-score interaction at D=128 directly from the issued archives, and two effective-memory contrasts from the pulse diagnostics: area under the response above1 over lags 0–32 and mean tail above1 over lags 16–32, each taken as context64 minus context16.

With six datasets and ten seeds per architecture, the analysis uses 120 fits (60 GRU, 60 TCN). Across all fits, Spearman correlations with the interaction were:
- pulse-area difference: rho = −0.545, bootstrap 95% CI [−0.680, −0.380]
- pulse-tail difference: rho = −0.176, CI [−0.466, 0.136]
- truncation difference: rho = 0.092, CI [−0.205, 0.349]

Within the 30 GRU fits:
- pulse-area difference: rho = −0.554, CI [−0.740, −0.260]
- pulse-tail difference: rho = −0.548, CI [−0.722, −0.262]
- truncation difference: CI includes zero

## Interpretation
Larger learned effective-memory separation between context 16 and 64 predicts a more negative entry interaction for GRU. This converts the earlier descriptive effective-memory result into a fit-level association with the primary estimand. It is correlational across 15 fits, not a causal mediation claim, and should be reported as supporting evidence for H3 rather than as proof that effective memory causes the interaction.

Artifacts: `outputs/effective_memory_mediation/fit_level_mediation.csv`, `mediation_summary.csv`.
