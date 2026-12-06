# Neural Memory and Interval Calibration

DSAA2012 Deep Learning course project (final state, 2026-12-06). Question: **how does a neural forecaster's scale memory change the quality of online conformal prediction when volatility shocks enter and leave?** All evidence comes from a frozen public ECB reference-rate archive and from simulated generators with shared paired paths.

**Claim (final).** This is a bounded, architecture- and rule-dependent **mechanism diagnosis with local theory and complete boundary-result disclosure** — not a new conformal algorithm, coverage theorem, or universal neural advantage. Six preregistered calibration rules across three algorithm classes were tested; all improved simulation replication but none established a transferable interval-score gain on genuinely fresh or blind real-data segments. The full attempt sequence is disclosed in [`research/final_findings.md`](research/final_findings.md).

## Start here

| Item | Path |
|---|---|
| **Final findings, all decision gates, limitations** | [`research/final_findings.md`](research/final_findings.md) |
| Pre-registered protocol (main experiment) | [`research/preregistered_protocol.md`](research/preregistered_protocol.md) |
| Pre-registered addenda v2–v7 (one per A+ attempt) | [`research/preregistered_addendum_v2.md`](research/preregistered_addendum_v2.md) … [`v7`](research/preregistered_addendum_v7.md) |
| Exact interval-score identity and phase-sign proposition | [`research/phase_dependence_theory.md`](research/phase_dependence_theory.md) |
| Necessary condition for a memory gate to improve | [`research/gate_selection_theory.md`](research/gate_selection_theory.md) |
| Conformal ensemble convexity/regret note | [`research/cross_context_conformal_theory.md`](research/cross_context_conformal_theory.md) |
| Conditional-quantile conformal scope note | [`research/conditional_quantile_conformal_theory.md`](research/conditional_quantile_conformal_theory.md) |
| Literature review with originality boundary | [`research/literature_review_2026_12_05.md`](research/literature_review_2026_12_05.md) |
| Course-requirement mapping | [`research/course_requirements.md`](research/course_requirements.md) |
| Public-data source and licence | [`data/public/README.md`](data/public/README.md) |

The written report, slides and narrated video live one level above this repository: `../../05_report/report.pdf`, `../../06_slides/slides.pdf`, `../../07_video/presentation.mp4`. The figures used by them are committed under `outputs/report_figures/`.

## Evidence chain

1. **Mechanism, conditional on duration and architecture.** Six generator-seed datasets × 10 training seeds × 128 paired paths, crossed bootstrap within dataset. GRU entry32 after D=128: −0.249, CI excluding zero in 6/6 datasets; recovery64 sign-reversing current-scale pathway; TCN entry does not replicate. Simulated direction replicates on a sealed ECB holdout (2026-10-12 → 2026-12-04): interval-score interaction −0.03137, 95% CI [−0.05947, −0.01150].
2. **Pathway attribution.** Current-scale component is negative at entry and positive at recovery (6/6 GRU datasets); archived-denominator component is negative in both phases (6/6). Partial cancellation after the shock explains why net recovery is weaker.
3. **Strong baselines.** EWMA, double-EWMA, GARCH-t, ACI, SF-OGD and SAOCP score the same issued predictions. None has a context × window interaction by construction; no universal advantage is claimed.
4. **Adaptive-memory correction.** The first adaptive-grid version was invalid (contexts pooled; two-EWMA ignored neural scale) and is excluded; outputs are preserved in `outputs/adaptive_memory_grid_all6_invalid_v1/` with [`research/adaptive_memory_correction.md`](research/adaptive_memory_correction.md).
5. **Six preregistered calibration attempts.** v2 CSGM, v3 CDGC, v4 DL-CDGC, v5 CCHC, v6 MSC, v7 CQR-NM. All passed their simulation criterion (CQR-NM by the largest margin, +0.31) and all failed their real-data criterion. Reported as boundary results with frozen protocols and full output manifests.
6. **Unified negative theory.** From `ℓ(h_L)−ℓ(h_S)=Δh(2−20A)`, any widening gate improves expected score only if `E[A|G=1]>0.1`, i.e. it must select undercoverage. On real FX the observable memory signal selects the wrong coverage regime; a post-hoc yearly-refit diagnostic rules out a stale-model explanation for CQR-NM.

## Scripts and outputs

| Script | Purpose | Output |
|---|---|---|
| `scripts/run_pilot.py` | hand-summary MLP pilot | `outputs/pilot/` |
| `scripts/run_gru_simulation.py` | GRU context × calibration pilot | `outputs/gru_simulation/` |
| `scripts/run_archive_intervention.py` | current-scale vs archive-denominator attribution | `outputs/archive_intervention/` |
| `scripts/run_public_fx_pilot.py` | from-scratch GRU on ECB rates | `outputs/public_fx/` |
| `scripts/run_strong_calibration.py` | pinned SF-OGD / SAOCP baselines | `outputs/strong_calibration/` |
| `scripts/analyze_public_fx.py` | paired date-block inference | `outputs/public_fx/` |
| `scripts/run_confirmatory_simulation.py` | six datasets × 10 seeds × 2 architectures | `outputs/confirmatory_simulation*/` |
| `scripts/run_confirmatory_baselines.py` | six strong baselines on issued forecasts | `outputs/confirmatory_baselines/` |
| `scripts/run_adaptive_memory_grid.py` | corrected ACI / SAOCP / two-EWMA crossing | `outputs/adaptive_memory_grid*/` |
| `scripts/analyze_effective_memory_mediation.py` | pulse-area mediation association | `outputs/effective_memory_mediation/` |
| `scripts/run_public_fx_sealed_holdout.py` | sealed 2026-10-12 → 2026-12-04 confirmation | `outputs/public_fx_sealed_holdout/` |
| `scripts/run_phase_aware_calibration.py` | v2 CSGM (dev / confirm / real) | `outputs/phase_aware_calibration/` |
| `scripts/run_context_gated_calibration.py` | v3 CDGC | `outputs/context_gated_calibration/` |
| `scripts/run_default_long_gated_calibration.py` | v4 DL-CDGC | `outputs/default_long_gated_calibration/` |
| `scripts/run_cross_context_conformal.py` | v5 CCHC hedge-weighted conformal | `outputs/cross_context_conformal/` |
| `scripts/run_memory_stratified_conformal.py` | v6 MSC | `outputs/memory_stratified_conformal/` |
| `scripts/run_conditional_quantile_conformal.py` | v7 CQR-NM | `outputs/conditional_quantile_conformal/` |
| `scripts/diagnose_cqr_rolling_refit.py` | post-hoc yearly-refit diagnostic (not preregistered) | `outputs/conditional_quantile_conformal/` |
| `scripts/make_report_figures.py` | report figures | `outputs/report_figures/` |
| `scripts/make_video.py` | slides → narrated MP4 | `../../07_video/` |
| `scripts/verify_artifacts.py` | provenance/hash audit over 52 checks | JSON on stdout |

Each result directory stores a `run_manifest*.json` with script hash, data hash, split definitions, seeds and bootstrap settings. Large row-level CSVs are stored as `.csv.gz` where possible; expanded bytes match the original CSV exactly.

## Local reproduction

The frozen environment is Python 3.12.14 and Torch 2.14.1; exact pins in `requirements-lock.txt`. v7 additionally needs `scikit-learn==1.9.1` (install into the venv after `ensurepip` if `uv` is unavailable). All training runs on CPU with four threads.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt
.venv/bin/python -m ensurepip
.venv/bin/python -m pip install scikit-learn==1.9.1
.venv/bin/python scripts/verify_artifacts.py
```

Re-running the full confirmatory chain requires the generated simulation artifacts under `outputs/confirmatory_simulation*/` (committed summaries and manifests; large issued `.npz` files can be regenerated with `scripts/run_confirmatory_simulation.py` using seeds 1701–1710). The sealed ECB archive is frozen in `data/public/`; no network access is required for analysis.

## Interpretation boundaries

- Target coverage is 90%; the interval score is `2h + 20·max(|y−μ|−h, 0)`. All metrics are causal: only issued centres/scales and past observations enter the calibration rule.
- Simulation true scale, event labels and duration are evaluation-only. Six generator seeds are six replicate datasets of one generator, not six data-generating mechanisms.
- `a ≠ b` interventions are diagnostic, not deployable intervals with coverage guarantees.
- The sealed real segment has 40 days; 2021–2026 is exploratory and cannot be called blind. The 2008/2020 windows were opened by earlier addenda for other methods, so v7 is a new algorithm test, not a new blind dataset.
- All six preregistered calibration rules failed at least one real-data criterion. They are disclosed as boundary results; the preregistered charter stops algorithm search after v7.
- SF-OGD/SAOCP use the authors' pinned source with licence and copyright headers retained in `outputs/strong_calibration/vendor/`. No algorithm modification or expert aggregation was made.
- This project does not read, copy or use the WeBank competition data, derived features, samples or results, and stores no HPC credentials. Course policy on tool use applies; the proposal is a student-reviewed draft.
