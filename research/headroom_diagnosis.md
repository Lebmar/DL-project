# Interval-score headroom diagnosis — why six rules failed and where the ceiling is

**Status:** post-hoc diagnostic, written 2026-12-06. Not preregistered. Used only
to explain negative results and to bound what any future rule could achieve.
No claim in the report depends on these numbers being confirmatory.

Scripts: `scripts/diagnose_calibration_headroom.py`,
`scripts/diagnose_simulation_headroom.py`, and the diagnostic blocks recorded in
`outputs/calibration_headroom_diagnostic/`. The aborted v8 attempt is documented
in `research/preregistered_addendum_v8.md` and its `outputs/scale_anchored_shrinkage/`.

## 1. Three facts that were not previously measured

**Fact 1 — real rolling128 is slightly overcovered.**
On the fresh-GRU ECB windows, context-64 rolling128 coverage is
0.9077 (2008–2009), 0.8998 (2020) and 0.9087 (2010–2019), against a nominal 0.90.
The score-optimal half-width corresponds to coverage exactly 0.90, so the fixed
comparator sits just past its optimum.

**Fact 2 — the real headroom is positive but small.**
The in-sample best constant multiplier on the issued rolling128 half-width is
ρ* ≈ 0.955 / 0.980 / 0.940 (windows above), with score gains of only
0.0123 / 0.0062 / 0.0089. So the *entire* level-correction opportunity is around
0.6–1.2% of the interval score. A rule cannot recover more than this by any
constant rescaling, no matter how it is learned.

**Fact 3 — short windows are absolutely worse in both domains.**
score(rolling32) − score(rolling128), computed with the correct per-path phase
bounds, is **+0.248 at simulation entry and +0.238 at recovery**, and
**+0.071 / +0.082 / +0.067** on the three real windows. In 2020, rolling32 loses
to rolling128 in 100% of asset–seed pairs. All six preregistered rules chose
between rolling32 and rolling128 (or mixtures thereof); they were therefore
optimising over a set whose absolute baseline is dominated.

## 2. The estimand mismatch

The six attempts selected rules by **control-adjusted** interval-score
interaction, `[score(128) − score(control,128)] − [score(rule) − score(control,rule)]`.
That is the correct estimand for the *mechanism* question (does neural context
change the calibration-window effect?), but it is not the deployment estimand,
which is the absolute interval score of the issued interval.

The two objectives disagree in sign. On simulation d0–d2, the absolute score
prefers a constant multiplier ρ ≈ 0.94–0.96 at both phases, while the
control-adjusted objective prefers ρ = 1.0 at every grid point. This is why the
first draft of addendum v8 selected ρ = 1.0 as soon as the mechanism estimand was
used for selection, and why §2 of that addendum was corrected to the absolute
estimand before any confirmatory or real result was computed. The correction and
both objective columns are preserved in `outputs/scale_anchored_shrinkage/dev_grid.csv`.

## 3. The phase signal does not transfer — a distributional explanation

With the correct per-path estimand, the oracle constant multiplier is sharply
phase-dependent in simulation: **ρ* = 1.15 at entry32 (headroom 0.524) and
ρ* = 0.85 at recovery64 (headroom 0.412)**, in 3/3 development datasets and all
seeds. Entry wants a *wider* interval; recovery wants a *narrower* one. This is
a much larger opportunity than any of the six rules captured (+0.1 to +0.31),
and it is a genuine phase reversal, consistent in sign with the exact identity
in `phase_dependence_theory.md`.

The observable memory-separation signal \(d_t=\log s_t(64)-\log s_t(16)\)
separates these phases in simulation: entry mean 0.0077 (range −0.015 to 0.032),
recovery mean 0.0869 (range 0.029 to 0.292). On real ECB data the same signal
has mean −0.005 to +0.035 and straddles zero for every asset. The real series
therefore almost never visits the high-gap regime that in simulation marks the
narrowing phase. Any gate calibrated to the simulation gap distribution is
extrapolating off real-data support.

This is a sharper explanation of the transfer failure than the earlier
coverage-selection condition. It is not that the gate selects the wrong
coverage state; it is that the **phase-defining signal has different support in
the two domains**, so the simulation-optimal rule has no real-domain analogue.

## 4. What this implies for A+

- A deployable real-data gain from rescaling rolling128 is capped near 0.01
  score units (Fact 2). Even a perfectly learned level correction cannot
  produce the +0.1–0.3 gains seen in simulation.
- The much larger simulation opportunity (0.4–0.5) requires distinguishing
  entry from recovery. The only signal that does so in simulation does not
  transfer to real FX (§3), and no alternative signal was validated before the
  preregistered stopping rule.
- Six rules × three algorithm classes all failed the real criterion. Combined
  with Facts 1–3, the pattern is a property of the real data-generating process,
  not of any one rule family.
- Therefore the honest A-level claim stands. Attempting a seventh gate after
  these diagnostics would be rule search on a dataset whose headroom is already
  measured to be ~1%, and would be p-hacking.

## 5. Limitations

- The oracle multipliers are in-sample upper bounds, not achievable by any
  causal rule; they are used only to bound headroom.
- The v8 selection-estimand correction was made after seeing the control-adjusted
  dev grid but before any real-data result; it is disclosed rather than hidden.
- Real windows 2008/2020 were opened by v5–v7 for other endpoints; these
  diagnostics reuse them and are not new blind evidence.
- The phase-gap distribution comparison uses one fresh GRU seed for real data;
  it is descriptive, not a formal test.
