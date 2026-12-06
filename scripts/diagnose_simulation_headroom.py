"""POST-HOC DIAGNOSTIC — simulation side of the headroom comparison.

Computes the in-sample oracle constant-multiplier headroom over rolling128
on the same confirmatory simulation artifacts used by all six preregistered
attempts. In-sample oracle is an upper bound for any causal rule restricted
to a constant multiplier on the issued neural scale.
"""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from run_phase_aware_calibration import (
    PHASES, ROOT, phase_bounds, rolling_quantiles, sim_files, load_sim)

OUT = ROOT / "outputs" / "calibration_headroom_diagnostic"
GRID = np.arange(0.5, 1.51, 0.01)


def score_half(y, h):
    return 2 * h + 20 * np.maximum(np.abs(y) - h, 0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sim_files():
        dataset, kind, seed, z = load_sim(path)
        if kind != "gru":
            continue
        y, scale = z["y"], z["issued_scale64"]
        onset, end = z["onset"].astype(int), z["end"].astype(int)
        r = np.abs(y) / np.maximum(scale, 1e-9)
        q128 = rolling_quantiles(r, 128)
        base = scale * q128
        for phase in PHASES:
            lo_arr, hi_arr = phase_bounds(onset, end, phase, y.shape[1])
            lo, hi = int(np.median(lo_arr)), int(np.median(hi_arr))
            if hi <= lo:
                continue
            scores = [score_half(y[:, lo:hi], base[:, lo:hi] * c).mean() for c in GRID]
            c_star = float(GRID[int(np.argmin(scores))])
            s0 = score_half(y[:, lo:hi], base[:, lo:hi]).mean()
            s1 = float(np.min(scores))
            rows.append({"dataset": dataset, "seed": seed, "phase": phase,
                         "c_star": c_star, "score_rolling128": float(s0),
                         "score_oracle_const": s1,
                         "headroom": float(s0 - s1),
                         "relative_headroom": float((s0 - s1) / s0),
                         "cover_rolling128": float(np.mean(np.abs(y[:, lo:hi]) <= base[:, lo:hi])),
                         "cover_oracle_const": float(np.mean(np.abs(y[:, lo:hi]) <= base[:, lo:hi] * c_star))})
    det = pd.DataFrame(rows)
    det.to_csv(OUT / "simulation_oracle_constant.csv", index=False)
    summary = []
    for phase in PHASES:
        sub = det[det.phase == phase]
        summary.append({"phase": phase, "median_c_star": float(sub.c_star.median()),
                        "mean_headroom": float(sub.headroom.mean()),
                        "mean_relative_headroom": float(sub.relative_headroom.mean()),
                        "cover_rolling128": float(sub.cover_rolling128.mean()),
                        "cover_oracle_const": float(sub.cover_oracle_const.mean()),
                        "n_runs": len(sub)})
    frame = pd.DataFrame(summary)
    frame.to_csv(OUT / "simulation_headroom_summary.csv", index=False)
    manifest = {"date": "2026-12-06",
                "status": "POST-HOC DIAGNOSTIC — not preregistered",
                "inputs": [str(p.relative_to(ROOT)) for p in sim_files()],
                "grid": [0.5, 1.5, 0.01], "python": platform.python_version(),
                "numpy": np.__version__}
    (OUT / "simulation_run_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
