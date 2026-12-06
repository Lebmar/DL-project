"""Recompute primary interactions with all available GRU seeds (10 vs 5)."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DIRS = [ROOT / "outputs" / "confirmatory_simulation",
        ROOT / "outputs" / "confirmatory_simulation_extra",
        ROOT / "outputs" / "confirmatory_simulation_extra_tcn",
        ROOT / "outputs" / "confirmatory_simulation_extra2",
        ROOT / "outputs" / "confirmatory_simulation_extra2_tcn",
        ROOT / "outputs" / "confirmatory_simulation_extra3",
        ROOT / "outputs" / "confirmatory_simulation_extra3_tcn"]
OUT = ROOT / "outputs" / "combined_seeds"
OUT.mkdir(parents=True, exist_ok=True)
ALPHA = 0.1
METRICS = ("interval_score", "width", "empirical_coverage")
EFFECTS = ("original_diagonal", "current_x_window_archive64",
           "archive_x_window_current16")


def rolling_q(y, scale, w):
    score = np.abs(y) / scale
    rank = int(np.ceil((w + 1) * (1 - ALPHA))) - 1
    q = np.full_like(score, np.nan)
    for t in range(w, score.shape[1]):
        q[:, t] = np.partition(score[:, t - w:t], rank, axis=1)[:, rank]
    return q


def phase_metrics(y, half, lo, hi):
    scores, widths, covers = [], [], []
    for i in range(len(y)):
        a, b = int(lo[i]), int(hi[i])
        if b <= a:
            scores.append(np.nan); widths.append(np.nan); covers.append(np.nan)
            continue
        h = half[i, a:b]
        scores.append((2*h + 20*np.maximum(np.abs(y[i, a:b]) - h, 0)).mean())
        widths.append((2*h).mean())
        covers.append((np.abs(y[i, a:b]) <= h).mean())
    return {"interval_score": np.asarray(scores),
            "width": np.asarray(widths),
            "empirical_coverage": np.asarray(covers)}


def factorial(cells):
    p = cells
    original = p[(64,64,128)] - p[(64,64,32)] - p[(16,16,128)] + p[(16,16,32)]
    current = p[(64,64,128)] - p[(64,64,32)] - p[(16,64,128)] + p[(16,64,32)]
    archive = p[(16,64,128)] - p[(16,64,32)] - p[(16,16,128)] + p[(16,16,32)]
    return {"original_diagonal": original,
            "current_x_window_archive64": current,
            "archive_x_window_current16": archive}


def crossed_bootstrap(arrays, reps=2000, seed=86211):
    grid = np.asarray(arrays, dtype=float)
    grid = grid[:, np.isfinite(grid).all(axis=0)]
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
            "seed_min": float(sm.min()), "seed_max": float(sm.max()),
            "seeds_positive": int((sm > 0).sum()),
            "seeds_negative": int((sm < 0).sum()),
            "n_seeds": int(grid.shape[0])}


def main():
    accum = defaultdict(list)
    files = []
    for d in DIRS:
        files.extend(sorted((d / "issued").glob("*primary.npz")))
    for path in files:
        parts = path.stem.split("_")
        dataset, arch, seed = int(parts[0][1:]), parts[1], int(parts[2][1:])
        scenario = "_".join(parts[3:])
        duration = int(scenario.split("_D")[1].split("_")[0])
        with np.load(path) as z:
            y, yc = z["y"], z["y_control"]
            onset, end = z["onset"].astype(int), z["end"].astype(int)
            scales = {16: z["issued_scale16"], 64: z["issued_scale64"]}
            controls = {16: z["control_scale16"], 64: z["control_scale64"]}
        qe = {(b, w): rolling_q(y, scales[b], w) for b in (16, 64) for w in (32, 128)}
        qc = {(b, w): rolling_q(yc, controls[b], w) for b in (16, 64) for w in (32, 128)}
        for phase in ("entry32", "recovery64"):
            lo = np.clip(onset if phase == "entry32" else end, 0, y.shape[1])
            hi = np.clip(onset + 32 if phase == "entry32" else end + 64, 0, y.shape[1])
            if np.all(hi <= lo):
                continue
            cells_e, cells_c = {}, {}
            for a in (16, 64):
                for b in (16, 64):
                    for w in (32, 128):
                        key = (a, b, w)
                        cells_e[key] = phase_metrics(y, scales[a] * qe[(b, w)], lo, hi)
                        cells_c[key] = phase_metrics(yc, controls[a] * qc[(b, w)], lo, hi)
            for metric in METRICS:
                ev = factorial({k: v[metric] for k, v in cells_e.items()})
                ct = factorial({k: v[metric] for k, v in cells_c.items()})
                for effect in EFFECTS:
                    accum[(dataset, arch, scenario, duration, phase, metric, effect)].append(
                        ev[effect] - ct[effect])
    rows = []
    for key, arrays in accum.items():
        dataset, arch, scenario, duration, phase, metric, effect = key
        rows.append({"dataset": dataset, "architecture": arch, "scenario": scenario,
                     "duration": duration, "phase": phase, "metric": metric,
                     "effect": effect, **crossed_bootstrap(arrays)})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "combined_effects.csv", index=False)
    manifest = {"date": "2026-12-05", "source_sha256": hashlib.sha256(
        Path(__file__).read_bytes()).hexdigest(),
        "inputs": [str(d) for d in DIRS], "bootstrap_reps": 2000,
        "datasets": list(range(6)),
        "gru_seeds": list(range(1701, 1711)), "tcn_seeds": list(range(1701, 1711))}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    key = frame[(frame.architecture == "gru") & frame.metric.eq("interval_score")
                & frame.scenario.str.contains("D128") & frame.effect.eq("original_diagonal")]
    print(key.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
