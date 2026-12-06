"""Preregistered addendum v4: default-long dual-signal gated calibration.

The rule keeps rolling128 by default and switches to rolling32 only when the
context scale trend is negative and the trailing miss rate is low.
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

from run_public_fx_pilot import (FEATURE_LOOKBACK, URL, fit, predict)
from run_phase_aware_calibration import (
    PHASES, Q90, ROOT, BLOCK, BOOTSTRAP, REAL_SEEDS, TRAIN_END, VAL_END,
    EVAL_START, SEALED_SPLIT, ARCHIVE,
    rolling_quantiles, aci_quantiles, two_ewma_quantiles,
    metrics_from_half, crossed_bootstrap, date_block_bootstrap,
    sim_files, load_sim, phase_bounds)
from run_context_gated_calibration import (
    cdgc_quantiles, OUT as CDGC_OUT, FRESH_ASSETS as CDGC_ASSETS)

OUT = ROOT / "outputs" / "default_long_gated_calibration"
FRESH_ASSETS = ["CNY", "HKD", "SGD", "KRW", "INR", "IDR", "MYR", "PHP", "THB", "ILS"]
L_TREND_GRID = (16, 32)
THETA_GRID = (0.01, 0.02, 0.05)
L_MISS_GRID = (32, 64)
TAU_MISS_GRID = (0.05, 0.08, 0.10)
V2_FILE = CDGC_OUT / "selected_hyperparameters.json"


def dlcdgc_quantiles(scores, q32, q128, s16, s64, length, theta,
                     miss_length, tau):
    s16 = np.broadcast_to(s16, scores.shape)
    s64 = np.broadcast_to(s64, scores.shape)
    d = np.log(np.maximum(s64, 1e-9)) - np.log(np.maximum(s16, 1e-9))
    trend = np.full_like(d, np.nan)
    trend[:, length:] = d[:, length:] - d[:, :-length]
    miss = (scores > q32).astype(np.int32)
    prefix = np.concatenate([np.zeros((miss.shape[0], 1), dtype=np.int32),
                             np.cumsum(miss, axis=1)], axis=1)
    q = np.full_like(scores, np.nan)
    gate = np.full_like(scores, np.nan)
    for t in range(128, scores.shape[1]):
        p = (prefix[:, t] - prefix[:, t - miss_length]) / float(miss_length)
        switch = (trend[:, t] < -theta) & (p < tau)
        q[:, t] = np.where(switch, q32[:, t], q128[:, t])
        gate[:, t] = switch.astype(float)
    return q, gate


def sim_bundle(scores, s16, s64, scores_c, s16_c, s64_c,
               length, theta, miss_length, tau):
    s16 = np.broadcast_to(s16, scores.shape)
    s64 = np.broadcast_to(s64, scores.shape)
    s16_c = np.broadcast_to(s16_c, scores_c.shape)
    s64_c = np.broadcast_to(s64_c, scores_c.shape)
    q32 = rolling_quantiles(scores, 32)
    q128 = rolling_quantiles(scores, 128)
    qc32 = rolling_quantiles(scores_c, 32)
    qc128 = rolling_quantiles(scores_c, 128)
    qdl, gate = dlcdgc_quantiles(scores, q32, q128, s16, s64,
                                  length, theta, miss_length, tau)
    qdlc, _ = dlcdgc_quantiles(scores_c, qc32, qc128, s16_c, s64_c,
                                length, theta, miss_length, tau)
    out = {
        "rolling32": (s64 * q32, s64_c * qc32),
        "rolling128": (s64 * q128, s64_c * qc128),
        "dlcdgc": (s64 * qdl, s64_c * qdlc),
        "aci": (s64 * aci_quantiles(scores), s64_c * aci_quantiles(scores_c)),
        "two_ewma": (s64 * two_ewma_quantiles(scores),
                     s64_c * two_ewma_quantiles(scores_c)),
    }
    return out, gate


def development(limit=0):
    files = [p for p in sim_files()
             if int(p.stem.split("_")[0][1:]) <= 2
             and p.stem.split("_")[1] == "gru"]
    if limit:
        files = files[:limit]
    accum = {}
    for path in files:
        dataset, _, _, z = load_sim(path)
        onset, end = z["onset"].astype(int), z["end"].astype(int)
        s16, s64 = z["issued_scale16"], z["issued_scale64"]
        c16, c64 = z["control_scale16"], z["control_scale64"]
        scores = np.abs(z["y"]) / s64
        scores_c = np.abs(z["y_control"]) / c64
        for length in L_TREND_GRID:
            for theta in THETA_GRID:
                for mp in L_MISS_GRID:
                    for tau in TAU_MISS_GRID:
                        bundle, _ = sim_bundle(scores, s16, s64, scores_c, c16, c64,
                                               length, theta, mp, tau)
                        for phase in PHASES:
                            lo, hi = phase_bounds(onset, end, phase, z["y"].shape[1])
                            h, hc = bundle["dlcdgc"]
                            em = metrics_from_half(z["y"], h, lo, hi)
                            cm = metrics_from_half(z["y_control"], hc, lo, hi)
                            accum.setdefault((length, theta, mp, tau, dataset, phase),
                                             []).append((em[0] - cm[0], em[1]))
    rows = []
    for key, vals in accum.items():
        length, theta, mp, tau, dataset, phase = key
        score = np.concatenate([v[0] for v in vals])
        cov = np.concatenate([v[1] for v in vals])
        rows.append({"length": length, "theta": theta, "miss_length": mp,
                     "tau": tau, "dataset": dataset, "phase": phase,
                     "adjusted_score": float(np.nanmean(score)),
                     "event_coverage": float(np.nanmean(cov))})
    grid = pd.DataFrame(rows)
    grid.to_csv(OUT / "dev_grid.csv", index=False)
    obj = grid.groupby(["length", "theta", "miss_length", "tau"]).agg(
        score=("adjusted_score", "mean"),
        event_coverage=("event_coverage", "mean")).reset_index()
    best = None
    for _, r in obj.iterrows():
        key = (float(r.score), abs(float(r.event_coverage) - 0.9),
               int(r.length), float(r.theta), int(r.miss_length), float(r.tau))
        if best is None or key < best[0]:
            best = (key, r.to_dict())
    chosen = best[1]
    state = {"length": int(chosen["length"]), "theta": float(chosen["theta"]),
             "miss_length": int(chosen["miss_length"]), "tau": float(chosen["tau"]),
             "objective_score": float(chosen["score"]),
             "event_coverage": float(chosen["event_coverage"]),
             "fixed_best": "rolling128",
             "selection": "development datasets 0-2, GRU context64, entry32+recovery64"}
    (OUT / "selected_hyperparameters.json").write_text(
        json.dumps(state, indent=2), encoding="utf-8")
    print(json.dumps(state, indent=2), flush=True)
    return state


def confirmation(state, limit=0):
    files = [p for p in sim_files() if int(p.stem.split("_")[0][1:]) >= 3]
    if limit:
        files = files[:limit]
    improved = {}
    coverage = {}
    gate_rows = []
    for path in files:
        dataset, kind, _, z = load_sim(path)
        onset, end = z["onset"].astype(int), z["end"].astype(int)
        s16, s64 = z["issued_scale16"], z["issued_scale64"]
        c16, c64 = z["control_scale16"], z["control_scale64"]
        scores = np.abs(z["y"]) / s64
        scores_c = np.abs(z["y_control"]) / c64
        bundle, gate = sim_bundle(scores, s16, s64, scores_c, c16, c64,
                                  state["length"], state["theta"],
                                  state["miss_length"], state["tau"])
        per = []
        for phase in PHASES:
            lo, hi = phase_bounds(onset, end, phase, z["y"].shape[1])
            hf, hfc = bundle["rolling128"]
            hc, hcc = bundle["dlcdgc"]
            ef = metrics_from_half(z["y"], hf, lo, hi)[0]
            cf = metrics_from_half(z["y_control"], hfc, lo, hi)[0]
            ec = metrics_from_half(z["y"], hc, lo, hi)[0]
            cc = metrics_from_half(z["y_control"], hcc, lo, hi)[0]
            delta = (ef - cf) - (ec - cc)
            improved.setdefault((dataset, kind, phase), []).append(delta)
            coverage.setdefault((dataset, kind, phase), []).append(
                metrics_from_half(z["y"], hc, lo, hi)[1])
            per.append(delta)
            mask = np.zeros_like(gate, dtype=bool)
            for i in range(len(onset)):
                mask[i, lo[i]:hi[i]] = True
            gate_rows.append({"dataset": dataset, "architecture": kind,
                              "phase": phase, "switch_rate": float(
                                  np.nanmean(np.where(mask, gate, np.nan)))})
        improved.setdefault((dataset, kind, "combined"), []).append(
            (per[0] + per[1]) / 2)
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
    pd.DataFrame([{"dataset": d, "architecture": k, "phase": p,
                   "rule_coverage": float(np.nanmean(np.concatenate(v)))}
                  for (d, k, p), v in coverage.items()]).to_csv(
        OUT / "rule_coverage.csv", index=False)
    print(frame.to_string(index=False), flush=True)
    return frame


def load_fresh_returns():
    with zipfile.ZipFile(ARCHIVE) as z:
        raw = z.read("eurofxref-hist.csv")
    frame = pd.read_csv(io.BytesIO(raw), na_values=["N/A"])
    frame["Date"] = pd.to_datetime(frame["Date"])
    frame = frame.sort_values("Date").set_index("Date")[FRESH_ASSETS]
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
            mu = preds[64][0][ix] * train_std[symbol]
            s64 = preds[64][1][ix] * train_std[symbol]
            s16 = preds[16][1][ix] * train_std[symbol]
            mu, s64, s16 = mu[replay:], s64[replay:], s16[replay:]
            scores = np.abs(actual - mu) / np.maximum(s64, 1e-9)
            bundle, _ = sim_bundle(scores[None, :], s16[None, :], s64[None, :],
                                    scores[None, :], s16[None, :], s64[None, :],
                                    state["length"], state["theta"],
                                    state["miss_length"], state["tau"])
            mask = (dates >= np.datetime64(EVAL_START)) & \
                   (dates <= np.datetime64(SEALED_SPLIT))
            for name, (half, _) in bundle.items():
                h = half[0]
                for i in np.flatnonzero(mask):
                    miss = max(abs(actual[i] - mu[i]) - h[i], 0.0)
                    rows.append({"date": str(pd.Timestamp(dates[i]).date()),
                                 "asset": symbol, "seed": seed, "method": name,
                                 "interval_score": 2 * h[i] + 20 * miss,
                                 "coverage": float(miss == 0),
                                 "width": float(2 * h[i])})
        print(json.dumps({"seed": seed, "validation_nll": float(val_loss)}), flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "fresh_real_predictions.csv", index=False)
    summary = []
    for metric in ("interval_score", "coverage", "width"):
        pivot = frame.groupby(["date", "method"])[metric].mean().unstack()
        imp = pivot["rolling128"] - pivot["dlcdgc"]
        summary.append({"metric": metric, "comparison": "rolling128_minus_dlcdgc",
                        **date_block_bootstrap(imp)})
        for method in ("rolling128", "dlcdgc", "rolling32", "aci", "two_ewma"):
            if method in pivot.columns:
                summary.append({"metric": metric, "method": method,
                                **date_block_bootstrap(pivot[method])})
    frame_summary = pd.DataFrame(summary)
    frame_summary.to_csv(OUT / "fresh_real_summary.csv", index=False)
    manifest = {"date": "2026-12-05", "protocol": "research/preregistered_addendum_v4.md",
                "hyperparameters": state, "source_sha256": hashlib.sha256(
                    Path(__file__).read_bytes()).hexdigest(),
                "data": meta, "train_end": TRAIN_END, "validation_end": VAL_END,
                "evaluation_start": EVAL_START, "evaluation_end": SEALED_SPLIT,
                "reused_sealed_segment": False, "reused_v2_crosses": False,
                "reused_v3_crosses": False, "seeds": list(seeds), "assets": assets,
                "bootstrap": {"block_days": BLOCK, "reps": BOOTSTRAP},
                "limitations": ["fresh crosses share EUR and are not independent assets",
                                "rule requires two contexts at deployment",
                                "third iterative attempt; all attempts must be reported",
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
                "protocol": "research/preregistered_addendum_v4.md",
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "python": platform.python_version(), "torch": torch.__version__,
                "wall_seconds": time.time() - started}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"wall_seconds": manifest["wall_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
