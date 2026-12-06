"""Preregistered addendum v8: Scale-Anchored Conformal Shrinkage (SACS).

Frozen protocol: research/preregistered_addendum_v8.md.
The shrinkage factor rho is selected on simulation dev d0-d2 only, then frozen
before confirmation d3-d5 and the blind real windows.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_public_fx_pilot import ALPHA, FEATURE_LOOKBACK, predict
from run_cross_context_conformal import (
    ARCHIVE, BLOCK, BOOTSTRAP, CRISIS_ASSETS, CRISIS_A, CRISIS_B, NORMAL,
    REAL_SEEDS, REPLAY_START, TRAIN_END, VAL_START, VAL_END,
    build_arrays_crisis, fit_crisis, ROOT)
from run_phase_aware_calibration import (
    PHASES, ROOT as PROOT, crossed_bootstrap, date_block_bootstrap,
    load_sim, metrics_from_half, phase_bounds, rolling_quantiles, sim_files)

OUT = ROOT / "outputs" / "scale_anchored_shrinkage"
RHO_GRID = (0.90, 0.92, 0.94, 0.95, 0.96, 0.98, 1.00)
SIM_DIRS = PROOT / "outputs"


def halves_for(z, key_y="y", key_scale="issued_scale64"):
    y, scale = z[key_y], z[key_scale]
    r = np.abs(y) / np.maximum(scale, 1e-9)
    q128 = rolling_quantiles(r, 128)
    return y, scale * q128


def paired_delta(y, scale, yc, scalec, onset, end, rho):
    """Control-adjusted improvement of rho*rolling128 over rolling128."""
    h_rho = rho * scale
    h_base = scale
    hc_rho = rho * scalec
    hc_base = scalec
    per = {}
    for phase in PHASES:
        lo, hi = phase_bounds(onset, end, phase, y.shape[1])
        a_rho = metrics_from_half(y, h_rho, lo, hi)[0].mean()
        a_base = metrics_from_half(y, h_base, lo, hi)[0].mean()
        c_rho = metrics_from_half(yc, hc_rho, lo, hi)[0].mean()
        c_base = metrics_from_half(yc, hc_base, lo, hi)[0].mean()
        per[phase] = (a_base - c_base) - (a_rho - c_rho)
    per["combined"] = (per["entry32"] + per["recovery64"]) / 2
    return per


def development(limit=0):
    files = [p for p in sim_files() if int(p.stem.split("_")[0][1:]) <= 2]
    if limit:
        files = files[:limit]
    acc = {}
    cov = {}
    for path in files:
        dataset, kind, seed, z = load_sim(path)
        if kind != "gru":
            continue
        y, base = halves_for(z)
        yc, basec = halves_for(z, "y_control", "control_scale64")
        onset, end = z["onset"].astype(int), z["end"].astype(int)
        for rho in RHO_GRID:
            per = paired_delta(y, base, yc, basec, onset, end, rho)
            for phase, v in per.items():
                acc.setdefault((rho, phase), []).append(np.array([v]))
            # Pre-registered estimand: ABSOLUTE score improvement on the
            # deployed path (corrected on 2026-12-06; see addendum v8 §2).
            abs_imp = []
            for phase in PHASES:
                lo, hi = phase_bounds(onset, end, phase, y.shape[1])
                s_base = metrics_from_half(y, base, lo, hi)[0].mean()
                s_rho = metrics_from_half(y, rho * base, lo, hi)[0].mean()
                abs_imp.append(s_base - s_rho)
            acc.setdefault((rho, "absolute_combined"), []).append(
                np.array([np.mean(abs_imp)]))
            for phase in PHASES:
                acc.setdefault((rho, "absolute_" + phase), []).append(
                    np.array([abs_imp[PHASES.index(phase)]]))
                if rho == 1.0:
                    lo_c, hi_c = phase_bounds(onset, end, phase, y.shape[1])
                    cov.setdefault(phase, []).append(
                        metrics_from_half(y, base, lo_c, hi_c)[1].mean())
    rows = []
    for (rho, phase), arr in acc.items():
        rows.append({"rho": rho, "phase": phase, **crossed_bootstrap(arr)})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "dev_grid.csv", index=False)
    sel = frame[frame.phase == "absolute_combined"].sort_values("mean", ascending=False)
    best = float(sel.iloc[0].rho)
    chosen = {"rho": best, "dev_objective": float(sel.iloc[0]["mean"]),
              "selection": "max ABSOLUTE interval-score improvement on d0-d2 GRU (see addendum v8 §2 correction)",
              "grid": list(RHO_GRID), "dev_datasets": [0, 1, 2], "seeds": [1701, 1702, 1703]}
    (OUT / "selected_rho.json").write_text(json.dumps(chosen, indent=2))
    print(json.dumps(chosen, indent=2), flush=True)
    return chosen


def confirmation(state, limit=0):
    files = [p for p in sim_files() if int(p.stem.split("_")[0][1:]) >= 3]
    if limit:
        files = files[:limit]
    acc, covs = {}, {}
    for path in files:
        dataset, kind, seed, z = load_sim(path)
        if kind != "gru":
            continue
        y, base = halves_for(z)
        onset, end = z["onset"].astype(int), z["end"].astype(int)
        for phase in PHASES:
            lo, hi = phase_bounds(onset, end, phase, y.shape[1])
            s_base = metrics_from_half(y, base, lo, hi)[0].mean()
            s_rho = metrics_from_half(y, state["rho"] * base, lo, hi)[0].mean()
            acc.setdefault((dataset, phase), []).append(np.array([s_base - s_rho]))
            if phase == "entry32":
                covs.setdefault(dataset, []).append(
                    metrics_from_half(y, state["rho"] * base, lo, hi)[1].mean())
    rows = []
    for (dataset, phase), arr in acc.items():
        rows.append({"dataset": dataset, "phase": phase, **crossed_bootstrap(arr)})
    pooled = {}
    for (dataset, phase), arr in acc.items():
        pooled.setdefault(phase, []).extend(arr)
    for phase, arr in pooled.items():
        rows.append({"dataset": "pooled", "phase": phase, **crossed_bootstrap(arr)})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "confirmation_paired_improvement.csv", index=False)
    pd.DataFrame([{"dataset": d, "sacs_coverage": float(np.nanmean(v))}
                  for d, v in covs.items()]).to_csv(OUT / "confirmation_coverage.csv", index=False)
    print(frame.to_string(index=False), flush=True)
    return frame


def real_evaluation(state, limit_seeds=0, epochs=12):
    started = time.time()
    with zipfile.ZipFile(ARCHIVE) as z:
        frame = pd.read_csv(io.BytesIO(z.read("eurofxref-hist.csv")), na_values=["N/A"])
    frame["Date"] = pd.to_datetime(frame["Date"])
    frame = frame.sort_values("Date").set_index("Date")[CRISIS_ASSETS].dropna()
    returns = 100 * np.log(frame / frame.shift(1)).iloc[1:]
    x, y, meta, train_std = build_arrays_crisis(returns)
    seeds = REAL_SEEDS[:limit_seeds] if limit_seeds else REAL_SEEDS
    rows, fits = [], []
    for seed in seeds:
        model, _, val_loss = fit_crisis(x, y, meta, seed, epochs)
        fits.append({"seed": seed, "validation_nll": float(val_loss)})
        mu, s = predict(model, x, 64)
        for asset in CRISIS_ASSETS:
            ix = np.flatnonzero((meta.asset == asset).to_numpy())
            actual = np.asarray(mu)[ix] * 0 + y[ix].numpy() * train_std[asset]
            m = np.asarray(mu)[ix] * train_std[asset]
            sc = np.asarray(s)[ix] * train_std[asset]
            dates = meta.date.iloc[ix].to_numpy()
            keep = dates >= np.datetime64(REPLAY_START)
            actual, m, sc, dates = actual[keep], m[keep], sc[keep], dates[keep]
            r = np.abs(actual - m) / np.maximum(sc, 1e-9)
            q = rolling_quantiles(r, 128)
            base = sc * q
            for start, end, label in (CRISIS_A, CRISIS_B, NORMAL):
                lo = int(np.searchsorted(dates, np.datetime64(start)))
                hi = int(np.searchsorted(dates, np.datetime64(end), side="right"))
                if hi <= lo + 128:
                    continue
                for method, h in (("sacs", state["rho"] * base), ("rolling128", base)):
                    hh = h[lo:hi]
                    yy = actual[lo:hi]
                    for d, ss, cv, wd in zip(
                            dates[lo:hi],
                            2 * hh + 20 * np.maximum(np.abs(yy - m[lo:hi]) - hh, 0),
                            (np.abs(yy - m[lo:hi]) <= hh).astype(float), 2 * hh):
                        rows.append({"date": d, "asset": asset, "seed": seed,
                                     "window": label, "method": method,
                                     "score": float(ss), "coverage": float(cv)})
    detail = pd.DataFrame(rows)
    detail["date"] = pd.to_datetime(detail["date"])
    detail.to_csv(OUT / "real_detail.csv", index=False)
    summary = []
    for label in (CRISIS_A[2], CRISIS_B[2], NORMAL[2]):
        sub = detail[detail.window == label]
        piv = sub.pivot_table(index="date", columns=["asset", "seed", "method"],
                              values="score")
        sacs = piv.xs("sacs", level="method", axis=1).mean(axis=1)
        base = piv.xs("rolling128", level="method", axis=1).mean(axis=1)
        summary.append({"window": label, "metric": "delta_roll_minus_sacs",
                        **date_block_bootstrap(base - sacs)})
        for method in ("sacs", "rolling128"):
            v = piv.xs(method, level="method", axis=1).mean(axis=1)
            summary.append({"window": label, "metric": f"{method}_score",
                            **date_block_bootstrap(v)})
        cp = sub.pivot_table(index="date", columns=["asset", "seed", "method"],
                             values="coverage")
        for method in ("sacs", "rolling128"):
            v = cp.xs(method, level="method", axis=1).mean(axis=1)
            summary.append({"window": label, "metric": f"{method}_coverage",
                            **date_block_bootstrap(v)})
    frame = pd.DataFrame(summary)
    frame.to_csv(OUT / "real_summary.csv", index=False)
    manifest = {"date": "2026-12-06",
                "protocol": "research/preregistered_addendum_v8.md",
                "rho": state["rho"], "seeds": list(seeds), "assets": CRISIS_ASSETS,
                "epochs": epochs, "train_end": TRAIN_END,
                "validation": [VAL_START, VAL_END], "replay_start": REPLAY_START,
                "windows": [CRISIS_A[:2], CRISIS_B[:2], NORMAL[:2]],
                "data_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
                "block_days": BLOCK, "bootstrap_reps": BOOTSTRAP,
                "fits": fits, "wall_seconds": time.time() - started,
                "python": platform.python_version(), "torch": torch.__version__,
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT / "run_manifest_real.json").write_text(json.dumps(manifest, indent=2))
    print(frame.to_string(index=False), flush=True)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("dev", "confirm", "real", "all"), default="all")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--real-limit-seeds", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if args.mode in ("dev", "all"):
        state = development(args.limit)
    else:
        state = json.loads((OUT / "selected_rho.json").read_text())
    if args.mode in ("confirm", "all"):
        confirmation(state, args.limit)
    if args.mode in ("real", "all"):
        real_evaluation(state, args.real_limit_seeds, args.epochs)


if __name__ == "__main__":
    main()
