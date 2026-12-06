"""Preregistered addendum: cross forecaster context with adaptive-calibration memory."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from run_strong_calibration import author_algorithms, emit_update

ROOT = Path(__file__).resolve().parents[1]
DIRS = [ROOT / "outputs" / name / "issued" for name in (
    "confirmatory_simulation", "confirmatory_simulation_extra",
    "confirmatory_simulation_extra_tcn", "confirmatory_simulation_extra2",
    "confirmatory_simulation_extra2_tcn", "confirmatory_simulation_extra3",
    "confirmatory_simulation_extra3_tcn")]
OUT = ROOT / "outputs" / "adaptive_memory_grid_all6"
COVERAGE = 0.1
Q90 = float(norm.ppf(1 - COVERAGE / 2))
BOOTSTRAP = 2000
N_PATHS_STRONG = 32
LIFETIMES = (4, 8, 16)
GAMMAS = (0.005, 0.01, 0.02)
FAST_DECAYS = (0.80, 0.90)


def aci_half(y, scale, gamma):
    half = Q90 * scale
    alpha = np.full(y.shape[0], COVERAGE)
    for t in range(1, y.shape[1]):
        half[:, t] = norm.ppf(1 - alpha / 2) * scale[:, t]
        miss = np.abs(y[:, t]) > half[:, t]
        alpha = np.clip(alpha + gamma * (COVERAGE - miss.astype(float)), 0.01, 0.5)
    return half


def two_ewma_half(y, scale, fast):
    """Scale-aware two-EWMA: EWMA of normalized squared scores, rescaled by the issued scale."""
    r2 = (y / scale) ** 2
    slow = np.empty_like(r2)
    f = np.empty_like(r2)
    slow[:, 0] = r2[:, 0]
    f[:, 0] = r2[:, 0]
    for t in range(1, y.shape[1]):
        slow[:, t] = 0.98 * slow[:, t - 1] + 0.02 * r2[:, t - 1]
        f[:, t] = fast * f[:, t - 1] + (1 - fast) * r2[:, t - 1]
    return Q90 * scale * (0.5 * np.sqrt(slow) + 0.5 * np.sqrt(f))


def metric(y, half, lo, hi):
    scores, covers, widths = [], [], []
    for i in range(len(y)):
        a, b = int(lo[i]), int(hi[i])
        if b <= a:
            scores.append(np.nan)
            covers.append(np.nan)
            widths.append(np.nan)
            continue
        h = half[i, a:b]
        w = 2 * h
        scores.append((w + 20 * np.maximum(np.abs(y[i, a:b]) - h, 0)).mean())
        covers.append((np.abs(y[i, a:b]) <= h).mean())
        widths.append(w.mean())
    return np.asarray(scores), np.asarray(covers), np.asarray(widths)


def make_saocp(cls, maximum, lifetime):
    obj = cls(model=None, train_data=None, horizon=1, coverage=COVERAGE,
              max_scale=float(maximum), lifetime=int(lifetime))
    assert obj.model is None
    assert obj.predict(horizon=1) == (0., 0.)
    return obj


def saocp_stream(cls, scores, scale, warmup, lo, hi, lifetime):
    maximum = float(np.max(warmup) * np.sqrt(3.0))
    cal = make_saocp(cls, maximum, lifetime)
    for s in warmup:
        emit_update(cal, float(s), 0.0, 1.0)
    qs = []
    for t in range(int(lo), int(hi)):
        qs.append(float(cal.predict(horizon=1)[1]) * float(scale[t]))
        emit_update(cal, float(scores[t]), 0.0, 1.0)
    return np.asarray(qs)


def crossed_bootstrap(arrays, reps=BOOTSTRAP, seed=44191):
    grid = np.asarray(arrays, dtype=float)
    grid = grid[:, np.isfinite(grid).all(axis=0)]
    if grid.shape[1] == 0:
        return {"mean": float("nan"), "ci95_low": float("nan"),
                "ci95_high": float("nan"), "seed_min": float("nan"),
                "seed_max": float("nan")}
    rng = np.random.default_rng(seed)
    draws = np.empty(reps)
    for b in range(reps):
        si = rng.integers(0, grid.shape[0], grid.shape[0])
        ti = rng.integers(0, grid.shape[1], grid.shape[1])
        draws[b] = grid[np.ix_(si, ti)].mean()
    sm = grid.mean(axis=1)
    return {"mean": float(grid.mean()),
            "ci95_low": float(np.quantile(draws, .025)),
            "ci95_high": float(np.quantile(draws, .975)),
            "seed_min": float(sm.min()), "seed_max": float(sm.max())}


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0,
                        help="process only the first N archives (smoke test)")
    parser.add_argument("--out", default=None, help="override output directory")
    args = parser.parse_args()
    if args.out:
        OUT = Path(args.out)
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    files = []
    for d in DIRS:
        files.extend(sorted(d.glob("*k3_D128_primary.npz")))
    if args.limit:
        files = files[:args.limit]
    if not files:
        raise SystemExit("No issued D128 archives")
    algos = author_algorithms()
    accum = {}
    for path in files:
        stem = path.stem
        parts = stem.split("_")
        dataset, kind, seed = int(parts[0][1:]), parts[1], int(parts[2][1:])
        with np.load(path) as z:
            y = z["y"]
            yc = z["y_control"]
            onset = z["onset"].astype(int)
            end = z["end"].astype(int)
            scales = {16: z["issued_scale16"], 64: z["issued_scale64"]}
            controls = {16: z["control_scale16"], 64: z["control_scale64"]}
        for context in (16, 64):
            s, sc = scales[context], controls[context]
            ev_score = np.abs(y) / s
            ct_score = np.abs(yc) / sc
            simple = {"aci_gamma": {g: (aci_half(y, s, g), aci_half(yc, sc, g))
                                    for g in GAMMAS},
                      "two_ewma": {f: (two_ewma_half(y, s, f), two_ewma_half(yc, sc, f))
                                   for f in FAST_DECAYS}}
            strong_idx = np.arange(min(N_PATHS_STRONG, len(y)))
            strong = {"saocp_lifetime": {}}
            for lifetime in LIFETIMES:
                he = np.full_like(y, np.nan)
                hc = np.full_like(yc, np.nan)
                for i in strong_idx:
                    lo, hi = onset[i], end[i] + 64
                    warm = ct_score[i, 128:min(256, onset[i])]
                    if len(warm) < 32:
                        warm = ct_score[i, 64:128]
                    he[i, lo:hi] = saocp_stream(algos["saocp"], ev_score[i], s[i],
                                                warm, lo, hi, lifetime)
                    hc[i, lo:hi] = saocp_stream(algos["saocp"], ct_score[i], sc[i],
                                                warm, lo, hi, lifetime)
                strong["saocp_lifetime"][lifetime] = (he, hc, strong_idx)
            all_methods = {**simple, **strong}
            for method, levels in all_methods.items():
                for level, bundle in levels.items():
                    half, half_control = bundle[0], bundle[1]
                    valid = bundle[2] if len(bundle) > 2 else np.arange(len(y))
                    mask = np.isin(np.arange(len(y)), valid)
                    for phase in ("entry32", "recovery64"):
                        lo = np.clip(onset if phase == "entry32" else end, 0, y.shape[1])
                        hi = np.clip(onset + 32 if phase == "entry32" else end + 64,
                                     0, y.shape[1])
                        lo = np.where(mask, lo, 0)
                        hi = np.where(mask, hi, 0)
                        e = metric(y, half, lo, hi)[0]
                        c = metric(yc, half_control, lo, hi)[0]
                        adj = e - c
                        accum.setdefault((dataset, kind, context, method, level, phase), []).append(adj)
        print(json.dumps({"file": path.name, "elapsed": time.time() - started}), flush=True)

    # Correct estimand: [memory effect at context 64] - [memory effect at context 16].
    # The two contexts must stay separate; pooling them would estimate only the mean
    # effect of the memory parameter and would not be a context interaction at all.
    grouped = {}
    for (dataset, kind, context, method, level, phase), arrays in accum.items():
        grouped.setdefault((dataset, kind, method, phase), {}).setdefault(level, {})[context] = np.asarray(arrays)
    summary, detail = [], []
    for (dataset, kind, method, phase), levels in grouped.items():
        lo_level, hi_level = min(levels), max(levels)
        lo, hi = levels[lo_level], levels[hi_level]
        if not {16, 64}.issubset(lo) or not {16, 64}.issubset(hi):
            continue
        for context in (16, 64):
            cross = hi[context] - lo[context]
            detail.append({"dataset": dataset, "architecture": kind, "method": method,
                           "phase": phase, "context": context, "memory_low": lo_level,
                           "memory_high": hi_level, **crossed_bootstrap(cross)})
        interaction = (hi[64] - lo[64]) - (hi[16] - lo[16])
        summary.append({"dataset": dataset, "architecture": kind, "method": method,
                        "phase": phase, "memory_low": lo_level, "memory_high": hi_level,
                        **crossed_bootstrap(interaction)})
    pd.DataFrame(summary).to_csv(OUT / "adaptive_memory_interaction.csv", index=False)
    pd.DataFrame(detail).to_csv(OUT / "adaptive_memory_by_context.csv", index=False)
    manifest = {"date": "2026-12-05",
                "protocol": "research/preregistered_addendum_2026_12_05.md",
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "inputs": [str(d) for d in DIRS], "method_memory_grids": {
                    "saocp_lifetime": list(LIFETIMES), "aci_gamma": list(GAMMAS),
                    "two_ewma_fast": list(FAST_DECAYS)},
                "strong_paths_per_seed": N_PATHS_STRONG,
                "bootstrap_reps": BOOTSTRAP, "wall_seconds": time.time() - started,
                "estimand": "(high-memory minus low-memory adjusted score at context 64) minus (same at context 16)",
                "limitations": ["SAOCP uses 32 paths per seed; ACI and two-EWMA use 128",
                                "memory grids are diagnostic, not tuned on sealed data",
                                "no coverage guarantee for financial score bounds",
                                "ACI gain increases adaptation speed (shorter memory); SAOCP lifetime and two-EWMA decay increase memory length: signs are reported in raw parameter direction"]}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"wall_seconds": manifest["wall_seconds"],
                      "rows": len(summary)}), flush=True)


if __name__ == "__main__":
    main()
