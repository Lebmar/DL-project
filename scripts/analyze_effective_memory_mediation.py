"""Test whether effective-memory differences predict the interaction across fits."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "outputs" / "confirmatory_simulation"
EXTRA = ROOT / "outputs" / "confirmatory_simulation_extra"
EXTRA_TCN = ROOT / "outputs" / "confirmatory_simulation_extra_tcn"
EXTRA2 = ROOT / "outputs" / "confirmatory_simulation_extra2"
EXTRA2_TCN = ROOT / "outputs" / "confirmatory_simulation_extra2_tcn"
EXTRA3 = ROOT / "outputs" / "confirmatory_simulation_extra3"
EXTRA3_TCN = ROOT / "outputs" / "confirmatory_simulation_extra3_tcn"
OUT = ROOT / "outputs" / "effective_memory_mediation"
OUT.mkdir(parents=True, exist_ok=True)


def rolling_half(y, scale, w):
    score = np.abs(y) / scale
    rank = int(np.ceil((w + 1) * 0.9)) - 1
    half = np.full_like(score, np.nan)
    for t in range(w, score.shape[1]):
        half[:, t] = np.partition(score[:, t - w:t], rank, axis=1)[:, rank] * scale[:, t]
    return half


def score_matrix(y, half, lo, hi):
    out = []
    for i in range(len(y)):
        h = half[i, lo[i]:hi[i]]
        out.append((2 * h + 20 * np.maximum(np.abs(y[i, lo[i]:hi[i]]) - h, 0)).mean())
    return np.asarray(out)


def fit_interaction(npz_path):
    with np.load(npz_path) as z:
        y, yc = z["y"], z["y_control"]
        onset, end = z["onset"].astype(int), z["end"].astype(int)
        scales = {16: z["issued_scale16"], 64: z["issued_scale64"]}
        controls = {16: z["control_scale16"], 64: z["control_scale64"]}
    lo = onset
    hi = np.minimum(onset + 32, y.shape[1])
    cells = {}
    for a in (16, 64):
        for w in (32, 128):
            e = score_matrix(y, rolling_half(y, scales[a], w), lo, hi)
            c = score_matrix(yc, rolling_half(yc, controls[a], w), lo, hi)
            cells[(a, w)] = e - c
    j = (cells[(64, 128)] - cells[(64, 32)]) - (cells[(16, 128)] - cells[(16, 32)])
    return float(np.mean(j))


def main():
    diag = pd.concat([pd.read_csv(p / "effective_memory_diagnostics.csv")
                      for p in (SIM, EXTRA, EXTRA_TCN, EXTRA2, EXTRA2_TCN,
                                EXTRA3, EXTRA3_TCN)],
                     ignore_index=True)
    pulse = diag[diag.diagnostic == "pulse_response"].copy()
    trunc = diag[diag.diagnostic == "truncation"].copy()
    mem = []
    for (dataset, arch, seed), g in pulse.groupby(["dataset", "architecture", "train_seed"]):
        p64 = g[g.context == 64].sort_values("value")
        p16 = g[g.context == 16].sort_values("value")
        area64 = float(np.trapezoid(p64.effect.to_numpy() - 1, p64.value.to_numpy()))
        area16 = float(np.trapezoid(p16.effect.to_numpy() - 1, p16.value.to_numpy()))
        tail64 = float(np.mean(p64[p64.value.between(16, 32)].effect.to_numpy() - 1))
        tail16 = float(np.mean(p16[p16.value.between(16, 32)].effect.to_numpy() - 1))
        t = trunc[(trunc.dataset == dataset) & (trunc.architecture == arch)
                  & (trunc.train_seed == seed)]
        t16 = t[t.context == 16].sort_values("value")
        t64 = t[t.context == 64].sort_values("value")
        mem.append({"dataset": dataset, "architecture": arch, "train_seed": seed,
                    "pulse_area_diff": area64 - area16,
                    "pulse_tail_diff": tail64 - tail16,
                    "truncation_diff": float(np.nansum(t64.effect) - np.nansum(t16.effect))})
    memory = pd.DataFrame(mem)
    rows = []
    issued = []
    for d in (SIM, EXTRA, EXTRA_TCN, EXTRA2, EXTRA2_TCN, EXTRA3, EXTRA3_TCN):
        issued.extend(sorted((d / "issued").glob("*k3_D128_primary.npz")))
    for path in issued:
        parts = path.stem.split("_")
        rows.append({"dataset": int(parts[0][1:]), "architecture": parts[1],
                     "train_seed": int(parts[2][1:]), "interaction": fit_interaction(path)})
    frame = pd.DataFrame(rows).merge(memory, on=["dataset", "architecture", "train_seed"],
                                     how="inner")
    frame.to_csv(OUT / "fit_level_mediation.csv", index=False)
    results = []
    rng = np.random.default_rng(71917)
    for column in ("pulse_area_diff", "pulse_tail_diff", "truncation_diff"):
        rho = float(spearmanr(frame[column], frame.interaction).statistic)
        boots = []
        n = len(frame)
        for _ in range(2000):
            ix = rng.integers(0, n, n)
            boots.append(spearmanr(frame[column].to_numpy()[ix],
                                   frame.interaction.to_numpy()[ix]).statistic)
        results.append({"statistic": column, "spearman_rho": rho,
                        "ci95_low": float(np.quantile(boots, .025)),
                        "ci95_high": float(np.quantile(boots, .975)),
                        "n_fits": n})
    pd.DataFrame(results).to_csv(OUT / "mediation_summary.csv", index=False)
    manifest = {"date": "2026-12-05",
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "inputs": [str(SIM / "effective_memory_diagnostics.csv"), str(SIM / "issued")],
                "outcome": "entry32 interval-score interaction, D=128",
                "bootstrap_reps": 2000}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(pd.DataFrame(results).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
