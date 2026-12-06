"""Preregistered addendum v3: context-differential gated calibration (CDGC).

The gate uses the short-window trend of log scale separation between context 64
and context 16 to switch between rolling windows 128 and 32. It is causal and
evaluated on held-out simulation datasets and freshly declared ECB crosses.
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
from scipy.stats import norm

from run_public_fx_pilot import (ALPHA, FEATURE_LOOKBACK, URL,
                                 ProbabilisticGRU, fit, predict)
from run_phase_aware_calibration import (
    PHASES, Q90, ROOT, BLOCK, BOOTSTRAP, REAL_SEEDS, TRAIN_END, VAL_END,
    EVAL_START, SEALED_SPLIT, ARCHIVE, L_GRID, TAU_GRID,
    rolling_quantiles, csgm_quantiles, aci_quantiles, two_ewma_quantiles,
    metrics_from_half, crossed_bootstrap, date_block_bootstrap,
    sim_files, load_sim, phase_bounds)

OUT = ROOT / "outputs" / "context_gated_calibration"
FRESH_ASSETS = ["PLN", "CZK", "HUF", "ISK", "TRY", "BRL", "MXN", "ZAR"]
L_TREND_GRID = (16, 32)
THETA_GRID = (0.02, 0.05, 0.10)
V2_CHOICE = ROOT / "outputs" / "phase_aware_calibration" / "selected_hyperparameters.json"


# ---------------------------------------------------------------------------
# CDGC primitive
# ---------------------------------------------------------------------------
def cdgc_quantiles(scores, q32, q128, s16, s64, length, theta):
    """Gate rolling windows by the trend of log scale separation."""
    s16 = np.broadcast_to(s16, scores.shape)
    s64 = np.broadcast_to(s64, scores.shape)
    d = np.log(np.maximum(s64, 1e-9)) - np.log(np.maximum(s16, 1e-9))
    trend = np.full_like(d, np.nan)
    trend[:, length:] = d[:, length:] - d[:, :-length]
    q = np.full_like(scores, np.nan)
    gate_rate = np.full_like(scores, np.nan)
    for t in range(128, scores.shape[1]):
        gate = trend[:, t] > theta
        q[:, t] = np.where(gate, q128[:, t], q32[:, t])
        gate_rate[:, t] = gate.astype(float)
    return q, trend, gate_rate


def sim_bundle(scores64, s16, s64, scores64_c, s16_c, s64_c,
               length, theta, csgm_choice=None):
    """All half-width candidates for one file, context 64."""
    s16 = np.broadcast_to(s16, scores64.shape)
    s64 = np.broadcast_to(s64, scores64.shape)
    s16_c = np.broadcast_to(s16_c, scores64_c.shape)
    s64_c = np.broadcast_to(s64_c, scores64_c.shape)
    q32 = rolling_quantiles(scores64, 32)
    q128 = rolling_quantiles(scores64, 128)
    qc32 = rolling_quantiles(scores64_c, 32)
    qc128 = rolling_quantiles(scores64_c, 128)
    qcdgc, trend, gate = cdgc_quantiles(
        scores64, q32, q128, s16, s64, length, theta)
    qcdgc_c, _, _ = cdgc_quantiles(
        scores64_c, qc32, qc128, s16_c, s64_c, length, theta)
    out = {
        "rolling32": (s64 * q32, s64_c * qc32),
        "rolling128": (s64 * q128, s64_c * qc128),
        "cdgc": (s64 * qcdgc, s64_c * qcdgc_c),
        "native": (Q90 * s64, Q90 * s64_c),
        "aci": (s64 * aci_quantiles(scores64), s64_c * aci_quantiles(scores64_c)),
        "two_ewma": (s64 * two_ewma_quantiles(scores64),
                     s64_c * two_ewma_quantiles(scores64_c)),
    }
    if csgm_choice:
        qc, _ = csgm_quantiles(scores64, q32, q128,
                               int(csgm_choice["length"]),
                               float(csgm_choice["tau"]))
        qcc, _ = csgm_quantiles(scores64_c, qc32, qc128,
                                int(csgm_choice["length"]),
                                float(csgm_choice["tau"]))
        out["csgm"] = (s64 * qc, s64_c * qcc)
    return out, gate, trend


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def development(limit=0):
    files = [p for p in sim_files()
             if int(p.stem.split("_")[0][1:]) <= 2
             and p.stem.split("_")[1] == "gru"]
    if limit:
        files = files[:limit]
    accum = {}
    for path in files:
        dataset, kind, seed, z = load_sim(path)
        onset, end = z["onset"].astype(int), z["end"].astype(int)
        s16, s64 = z["issued_scale16"], z["issued_scale64"]
        c16, c64 = z["control_scale16"], z["control_scale64"]
        scores = np.abs(z["y"]) / s64
        scores_c = np.abs(z["y_control"]) / c64
        fixed = {
            "rolling32": (s64 * rolling_quantiles(scores, 32),
                          c64 * rolling_quantiles(scores_c, 32)),
            "rolling128": (s64 * rolling_quantiles(scores, 128),
                           c64 * rolling_quantiles(scores_c, 128)),
        }
        for length in L_TREND_GRID:
            for theta in THETA_GRID:
                bundle, _, _ = sim_bundle(scores, s16, s64, scores_c, c16, c64,
                                          length, theta)
                for phase in PHASES:
                    lo, hi = phase_bounds(onset, end, phase, z["y"].shape[1])
                    for name in ("rolling32", "rolling128", "cdgc"):
                        h, hc = bundle[name]
                        em = metrics_from_half(z["y"], h, lo, hi)
                        cm = metrics_from_half(z["y_control"], hc, lo, hi)
                        accum.setdefault((length, theta, dataset, phase, name),
                                         []).append((em[0] - cm[0], em[1]))
    rows = []
    for (length, theta, dataset, phase, name), vals in accum.items():
        score = np.concatenate([v[0] for v in vals])
        cov = np.concatenate([v[1] for v in vals])
        rows.append({"length": length, "theta": theta, "dataset": dataset,
                     "phase": phase, "method": name,
                     "adjusted_score": float(np.nanmean(score)),
                     "event_coverage": float(np.nanmean(cov))})
    grid = pd.DataFrame(rows)
    grid.to_csv(OUT / "dev_grid.csv", index=False)
    obj = grid.groupby(["length", "theta", "method"]).agg(
        score=("adjusted_score", "mean"),
        event_coverage=("event_coverage", "mean")).reset_index()
    best = None
    for _, r in obj[obj.method == "cdgc"].iterrows():
        key = (float(r.score), abs(float(r.event_coverage) - 0.9),
               int(r.length), float(r.theta))
        if best is None or key < best[0]:
            best = (key, r.to_dict())
    chosen = best[1]
    fixed = obj[obj.method.isin(["rolling32", "rolling128"])].sort_values("score").iloc[0]
    state = {"length": int(chosen["length"]), "theta": float(chosen["theta"]),
             "objective_score": float(chosen["score"]),
             "event_coverage": float(chosen["event_coverage"]),
             "fixed_best": str(fixed["method"]),
             "fixed_best_score": float(fixed["score"]),
             "selection": "development datasets 0-2, GRU context64, entry32+recovery64"}
    (OUT / "selected_hyperparameters.json").write_text(
        json.dumps(state, indent=2), encoding="utf-8")
    print(json.dumps(state, indent=2), flush=True)
    return state


def confirmation(state, limit=0):
    v2 = json.loads(V2_CHOICE.read_text(encoding="utf-8")) if V2_CHOICE.exists() else None
    files = [p for p in sim_files() if int(p.stem.split("_")[0][1:]) >= 3]
    if limit:
        files = files[:limit]
    improved = {}
    coverage = {}
    gate_rows = []
    for path in files:
        dataset, kind, seed, z = load_sim(path)
        onset, end = z["onset"].astype(int), z["end"].astype(int)
        s16, s64 = z["issued_scale16"], z["issued_scale64"]
        c16, c64 = z["control_scale16"], z["control_scale64"]
        scores = np.abs(z["y"]) / s64
        scores_c = np.abs(z["y_control"]) / c64
        bundle, gate, trend = sim_bundle(
            scores, s16, s64, scores_c, c16, c64,
            state["length"], state["theta"], v2)
        per_phase = []
        for phase in PHASES:
            lo, hi = phase_bounds(onset, end, phase, z["y"].shape[1])
            hf, hfc = bundle[state["fixed_best"]]
            hc, hcc = bundle["cdgc"]
            ef = metrics_from_half(z["y"], hf, lo, hi)[0]
            cf = metrics_from_half(z["y_control"], hfc, lo, hi)[0]
            ec = metrics_from_half(z["y"], hc, lo, hi)[0]
            cc = metrics_from_half(z["y_control"], hcc, lo, hi)[0]
            delta = (ef - cf) - (ec - cc)
            improved.setdefault((dataset, kind, phase), []).append(delta)
            coverage.setdefault((dataset, kind, phase), []).append(
                metrics_from_half(z["y"], hc, lo, hi)[1])
            per_phase.append(delta)
            mask = np.zeros_like(gate, dtype=bool)
            for i in range(len(onset)):
                mask[i, lo[i]:hi[i]] = True
            gate_rows.append({"dataset": dataset, "architecture": kind,
                              "phase": phase, "gate_rate": float(
                                  np.nanmean(np.where(mask, gate, np.nan)))})
        improved.setdefault((dataset, kind, "combined"), []).append(
            (per_phase[0] + per_phase[1]) / 2)
    rows = []
    for (dataset, kind, phase), arrays in improved.items():
        rows.append({"dataset": dataset, "architecture": kind, "phase": phase,
                     **crossed_bootstrap(arrays)})
    pooled = {}
    for (dataset, kind, phase), arrays in improved.items():
        if kind == "gru":
            pooled.setdefault(phase, []).extend(arrays)
    for phase, arrays in pooled.items():
        rows.append({"dataset": "pooled", "architecture": "gru", "phase": phase,
                     **crossed_bootstrap(arrays)})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "confirmation_paired_improvement.csv", index=False)
    pd.DataFrame(gate_rows).to_csv(OUT / "gate_diagnostics.csv", index=False)
    covrows = []
    for (dataset, kind, phase), arrays in coverage.items():
        covrows.append({"dataset": dataset, "architecture": kind, "phase": phase,
                        "cdgc_coverage": float(np.nanmean(np.concatenate(arrays)))})
    pd.DataFrame(covrows).to_csv(OUT / "cdgc_coverage.csv", index=False)
    print(frame.to_string(index=False), flush=True)
    return frame


# ---------------------------------------------------------------------------
# Fresh ECB crosses
# ---------------------------------------------------------------------------
def load_fresh_returns():
    with zipfile.ZipFile(ARCHIVE) as z:
        raw = z.read("eurofxref-hist.csv")
    frame = pd.read_csv(io.BytesIO(raw), na_values=["N/A"])
    frame["Date"] = pd.to_datetime(frame["Date"])
    frame = frame.sort_values("Date").set_index("Date")[FRESH_ASSETS]
    # Complete-case panel: all declared crosses are available from 2008-01-02.
    frame = frame.dropna()
    if (frame.index.max() < np.datetime64(EVAL_START)
            or not frame.index.is_unique
            or frame.isna().any().any()
            or not (frame > 0).all().all()):
        raise ValueError("Fresh ECB crosses failed data audit")
    returns = 100 * np.log(frame / frame.shift(1)).iloc[1:]
    return returns, {"sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
                     "first": str(frame.index.min().date()),
                     "last": str(frame.index.max().date()),
                     "rows": len(frame), "assets": FRESH_ASSETS, "source_url": URL}


def build_fresh_arrays(returns):
    train_std = returns.loc[returns.index <= TRAIN_END, FRESH_ASSETS].std(ddof=1)
    x, y, dates, symbols = [], [], [], []
    for symbol in FRESH_ASSETS:
        standardized = returns[symbol].to_numpy() / train_std[symbol]
        windows = np.lib.stride_tricks.sliding_window_view(
            standardized, FEATURE_LOOKBACK)[:-1].copy()
        features = np.stack([windows, np.clip(windows ** 2, 0, 100)], axis=-1).astype(np.float32)
        x.append(features)
        y.append(standardized[FEATURE_LOOKBACK:].astype(np.float32))
        dates.extend(returns.index[FEATURE_LOOKBACK:])
        symbols.extend([symbol] * len(features))
    metadata = pd.DataFrame({"date": dates, "asset": symbols})
    return torch.from_numpy(np.concatenate(x)), torch.from_numpy(np.concatenate(y)), metadata, train_std


def real_fresh(state, limit_assets=0, limit_seeds=0):
    v2 = json.loads(V2_CHOICE.read_text(encoding="utf-8")) if V2_CHOICE.exists() else None
    returns, meta = load_fresh_returns()
    assets = FRESH_ASSETS[:limit_assets] if limit_assets else FRESH_ASSETS
    seeds = REAL_SEEDS[:limit_seeds] if limit_seeds else REAL_SEEDS
    x, y, metadata, train_std = build_fresh_arrays(returns)
    rows = []
    for seed in seeds:
        model, _, val_loss = fit(x, y, metadata, seed, 12)
        preds = {c: predict(model, x, c) for c in (16, 64)}
        for symbol in assets:
            ix = np.flatnonzero((metadata.asset == symbol).to_numpy())
            actual = y[ix].numpy() * train_std[symbol]
            dates = metadata.date.iloc[ix].to_numpy()
            replay = np.searchsorted(dates, np.datetime64("2019-01-01"))
            actual, dates = actual[replay:], dates[replay:]
            mu64 = preds[64][0][ix] * train_std[symbol]
            s64 = preds[64][1][ix] * train_std[symbol]
            s16 = preds[16][1][ix] * train_std[symbol]
            mu64, s64, s16 = mu64[replay:], s64[replay:], s16[replay:]
            scores = np.abs(actual - mu64) / np.maximum(s64, 1e-9)
            bundle, _, _ = sim_bundle(
                scores[None, :], s16[None, :], s64[None, :],
                scores[None, :], s16[None, :], s64[None, :],
                state["length"], state["theta"], v2)
            mask = (dates >= np.datetime64(EVAL_START)) & \
                   (dates <= np.datetime64(SEALED_SPLIT))
            for name, (half, _) in bundle.items():
                h = half[0]
                for i in np.flatnonzero(mask):
                    miss = max(abs(actual[i] - mu64[i]) - h[i], 0.0)
                    rows.append({"date": str(pd.Timestamp(dates[i]).date()),
                                 "asset": symbol, "seed": seed, "method": name,
                                 "interval_score": 2 * h[i] + 20 * miss,
                                 "coverage": float(miss == 0),
                                 "width": float(2 * h[i])})
        print(json.dumps({"seed": seed, "validation_nll": float(val_loss)}), flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "fresh_real_predictions.csv", index=False)

    summary = []
    fixed = state["fixed_best"]
    for metric in ("interval_score", "coverage", "width"):
        pivot = frame.groupby(["date", "method"])[metric].mean().unstack()
        imp = pivot[fixed] - pivot["cdgc"]
        summary.append({"metric": metric, "comparison": f"{fixed}_minus_cdgc",
                        **date_block_bootstrap(imp)})
        for method in (fixed, "cdgc", "csgm", "rolling32", "rolling128", "aci", "two_ewma"):
            if method in pivot.columns:
                summary.append({"metric": metric, "method": method,
                                **date_block_bootstrap(pivot[method])})
    frame_summary = pd.DataFrame(summary)
    frame_summary.to_csv(OUT / "fresh_real_summary.csv", index=False)
    manifest = {"date": "2026-12-05", "protocol": "research/preregistered_addendum_v3.md",
                "hyperparameters": state, "source_sha256": hashlib.sha256(
                    Path(__file__).read_bytes()).hexdigest(),
                "data": meta, "train_end": TRAIN_END, "validation_end": VAL_END,
                "evaluation_start": EVAL_START, "evaluation_end": SEALED_SPLIT,
                "reused_sealed_segment": False, "reused_v2_crosses": False,
                "seeds": list(seeds), "assets": assets,
                "bootstrap": {"block_days": BLOCK, "reps": BOOTSTRAP},
                "limitations": ["fresh crosses share EUR and are not independent assets",
                                "rule requires both context lengths at deployment",
                                "no coverage guarantee claimed"]}
    (OUT / "fresh_real_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(frame_summary.to_string(index=False), flush=True)
    return frame_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("dev", "confirm", "real", "all"), default="all")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--real-limit-assets", type=int, default=0)
    parser.add_argument("--real-limit-seeds", type=int, default=0)
    args = parser.parse_args()
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if args.mode in ("dev", "all"):
        state = development(args.limit)
    else:
        path = OUT / "selected_hyperparameters.json"
        if not path.exists():
            raise SystemExit("Run --mode dev first")
        state = json.loads(path.read_text(encoding="utf-8"))
    if args.mode in ("confirm", "all"):
        confirmation(state, args.limit)
    if args.mode in ("real", "all"):
        real_fresh(state, args.real_limit_assets, args.real_limit_seeds)
    manifest = {"mode": args.mode,
                "protocol": "research/preregistered_addendum_v3.md",
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "python": platform.python_version(), "torch": torch.__version__,
                "wall_seconds": time.time() - started}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"wall_seconds": manifest["wall_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
