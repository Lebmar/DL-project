"""Preregistered addendum v2: coverage-gated calibration memory (CSGM).

The rule switches between rolling windows 32 and 128 using a trailing miss rate
computed from the short-window calibration series. It is causal, consumes only
issued neural centres/scales and observed returns, and is evaluated first on
held-out simulation datasets and then on freshly declared ECB crosses.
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

from run_public_fx_pilot import (ALPHA, FEATURE_LOOKBACK, Q90, URL,
                                 ProbabilisticGRU, fit, predict)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "phase_aware_calibration"
SIM_DIRS = [ROOT / "outputs" / name / "issued" for name in (
    "confirmatory_simulation", "confirmatory_simulation_extra",
    "confirmatory_simulation_extra_tcn", "confirmatory_simulation_extra2",
    "confirmatory_simulation_extra2_tcn", "confirmatory_simulation_extra3",
    "confirmatory_simulation_extra3_tcn")]
ARCHIVE = ROOT / "data" / "public" / "ecb_reference_rates_sealed_20261205.zip"
FRESH_ASSETS = ["AUD", "CAD", "NOK", "SEK", "NZD"]
REAL_SEEDS = (731, 1731, 2731)
TRAIN_END = "2018-12-31"
VAL_END = "2020-12-31"
EVAL_START = "2021-01-01"
SEALED_SPLIT = "2026-10-09"
BLOCK = 20
BOOTSTRAP = 2000
L_GRID = (32, 64)
TAU_GRID = (0.12, 0.15, 0.20)
PHASES = ("entry32", "recovery64")


# ---------------------------------------------------------------------------
# Core causal calibration primitives
# ---------------------------------------------------------------------------
def rolling_quantiles(scores: np.ndarray, window: int) -> np.ndarray:
    """Causal rolling 0.9 quantile of normalised scores; NaN before `window`."""
    rank = int(np.ceil((window + 1) * (1 - ALPHA))) - 1
    q = np.full_like(scores, np.nan)
    for t in range(window, scores.shape[1]):
        q[:, t] = np.partition(scores[:, t - window:t], rank, axis=1)[:, rank]
    return q


def csgm_quantiles(scores: np.ndarray, q32: np.ndarray, q128: np.ndarray,
                   length: int, tau: float):
    """Gate quantiles; returns (quantile, gate_rate). Uses only past misses."""
    miss = (scores > q32).astype(np.int32)
    prefix = np.concatenate([np.zeros((miss.shape[0], 1), dtype=np.int32),
                             np.cumsum(miss, axis=1)], axis=1)
    q = np.full_like(scores, np.nan)
    gate_rates = np.full_like(scores, np.nan)
    for t in range(128, scores.shape[1]):
        past = (prefix[:, t] - prefix[:, t - length]) / float(length)
        gate = past > tau
        q[:, t] = np.where(gate, q128[:, t], q32[:, t])
        gate_rates[:, t] = past
    return q, gate_rates


def aci_quantiles(scores: np.ndarray, gamma: float = 0.01) -> np.ndarray:
    """Clipped ACI on normalised scores; returns quantile multiplier."""
    q = np.full_like(scores, np.nan)
    alpha = np.full(scores.shape[0], ALPHA)
    for t in range(1, scores.shape[1]):
        q[:, t] = norm.ppf(1 - alpha / 2)
        miss = scores[:, t] > q[:, t]
        alpha = np.clip(alpha + gamma * (ALPHA - miss.astype(float)), 0.01, 0.5)
    return q


def two_ewma_quantiles(scores: np.ndarray, fast: float = 0.80) -> np.ndarray:
    """Scale-aware two-EWMA quantile multiplier on normalised scores."""
    r2 = scores ** 2
    slow = np.empty_like(r2)
    f = np.empty_like(r2)
    slow[:, 0] = r2[:, 0]
    f[:, 0] = r2[:, 0]
    for t in range(1, r2.shape[1]):
        slow[:, t] = 0.98 * slow[:, t - 1] + 0.02 * r2[:, t - 1]
        f[:, t] = fast * f[:, t - 1] + (1 - fast) * r2[:, t - 1]
    return Q90 * (0.5 * np.sqrt(slow) + 0.5 * np.sqrt(f))


def metrics_from_half(y: np.ndarray, half: np.ndarray, lo: np.ndarray, hi: np.ndarray):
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
    return (np.asarray(scores), np.asarray(covers), np.asarray(widths))


def crossed_bootstrap(arrays, reps: int = BOOTSTRAP, seed: int = 44191) -> dict:
    grid = np.asarray(arrays, dtype=float)
    if grid.ndim == 1:
        grid = grid.reshape(-1, 1)
    while grid.ndim > 2:
        grid = grid.reshape(-1, grid.shape[-1])
    grid = grid[:, np.isfinite(grid).all(axis=0)]
    if grid.shape[1] == 0:
        return {"mean": float("nan"), "ci95_low": float("nan"),
                "ci95_high": float("nan"), "seed_min": float("nan"),
                "seed_max": float("nan")}
    rng = np.random.default_rng(seed)
    draws = np.empty(reps)
    for _ in range(reps):
        si = rng.integers(0, grid.shape[0], grid.shape[0])
        ti = rng.integers(0, grid.shape[1], grid.shape[1])
        draws[_] = grid[np.ix_(si, ti)].mean()
    sm = grid.mean(axis=1)
    return {"mean": float(grid.mean()),
            "ci95_low": float(np.quantile(draws, 0.025)),
            "ci95_high": float(np.quantile(draws, 0.975)),
            "seed_min": float(sm.min()), "seed_max": float(sm.max())}


def date_block_bootstrap(values: pd.Series, reps: int = BOOTSTRAP,
                         seed: int = 99117) -> dict:
    values = values.dropna()
    if values.empty:
        return {"mean": float("nan"), "ci95_low": float("nan"),
                "ci95_high": float("nan")}
    n = len(values)
    rng = np.random.default_rng(seed)
    blocks = int(np.ceil(n / BLOCK))
    draws = np.empty(reps)
    for b in range(reps):
        starts = rng.integers(0, max(1, n - BLOCK + 1), size=blocks)
        ix = np.concatenate([np.arange(s, min(s + BLOCK, n)) for s in starts])[:n]
        draws[b] = values.iloc[ix].mean()
    return {"mean": float(values.mean()),
            "ci95_low": float(np.quantile(draws, 0.025)),
            "ci95_high": float(np.quantile(draws, 0.975))}


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def sim_files() -> list[Path]:
    files = []
    for d in SIM_DIRS:
        files.extend(sorted(d.glob("*k3_D128_primary.npz")))
    return files


def load_sim(path: Path):
    parts = path.stem.split("_")
    dataset = int(parts[0][1:])
    kind = parts[1]
    seed = int(parts[2][1:])
    with np.load(path) as z:
        payload = {k: z[k] for k in (
            "y", "y_control", "issued_scale16", "issued_scale64",
            "control_scale16", "control_scale64", "onset", "end")}
    return dataset, kind, seed, payload


def sim_half_bundle(scores, scale, scores_c, scale_c, length, tau):
    scale = np.broadcast_to(scale, scores.shape)
    scale_c = np.broadcast_to(scale_c, scores_c.shape)
    q32 = rolling_quantiles(scores, 32)
    q128 = rolling_quantiles(scores, 128)
    qc32 = rolling_quantiles(scores_c, 32)
    qc128 = rolling_quantiles(scores_c, 128)
    qcsgm, gate = csgm_quantiles(scores, q32, q128, length, tau)
    qcsgm_c, _ = csgm_quantiles(scores_c, qc32, qc128, length, tau)
    return {
        "rolling32": (scale * q32, scale_c * qc32),
        "rolling128": (scale * q128, scale_c * qc128),
        "csgm": (scale * qcsgm, scale_c * qcsgm_c),
        "native": (Q90 * scale, Q90 * scale_c),
        "aci": (scale * aci_quantiles(scores), scale_c * aci_quantiles(scores_c)),
        "two_ewma": (scale * two_ewma_quantiles(scores),
                     scale_c * two_ewma_quantiles(scores_c)),
    }, gate


def phase_bounds(onset, end, phase, length):
    """Preregistered protocol: entry32 = onset:onset+32, recovery64 = end:end+64."""
    if phase == "entry32":
        lo, hi = onset, onset + 32
    elif phase == "recovery64":
        lo, hi = end, end + 64
    else:
        raise ValueError(f"unknown phase {phase}")
    lo = np.clip(lo, 0, length)
    hi = np.clip(hi, 0, length)
    return lo, np.maximum(lo, hi)


def simulation_dev(limit: int = 0):
    accum = {}
    files = [p for p in sim_files() if int(p.stem.split("_")[0][1:]) <= 2
             and p.stem.split("_")[1] == "gru"]
    if limit:
        files = files[:limit]
    for path in files:
        dataset, kind, seed, z = load_sim(path)
        onset, end = z["onset"].astype(int), z["end"].astype(int)
        for context in (16, 64):
            s, sc = z[f"issued_scale{context}"], z[f"control_scale{context}"]
            scores = np.abs(z["y"]) / s
            scores_c = np.abs(z["y_control"]) / sc
            base = {k: (rolling_quantiles(scores, 32) if k == "rolling32"
                        else rolling_quantiles(scores, 128))
                    for k in ("rolling32", "rolling128")}
            base_c = {k: (rolling_quantiles(scores_c, 32) if k == "rolling32"
                          else rolling_quantiles(scores_c, 128))
                      for k in ("rolling32", "rolling128")}
            for length in L_GRID:
                for tau in TAU_GRID:
                    q, _ = csgm_quantiles(scores, base["rolling32"],
                                          base["rolling128"], length, tau)
                    qc, _ = csgm_quantiles(scores_c, base_c["rolling32"],
                                           base_c["rolling128"], length, tau)
                    methods = {"rolling32": (s * base["rolling32"], sc * base_c["rolling32"]),
                               "rolling128": (s * base["rolling128"], sc * base_c["rolling128"]),
                               "csgm": (s * q, sc * qc)}
                    for phase in PHASES:
                        lo, hi = phase_bounds(onset, end, phase, z["y"].shape[1])
                        for name, (h, hc) in methods.items():
                            em = metrics_from_half(z["y"], h, lo, hi)
                            cm = metrics_from_half(z["y_control"], hc, lo, hi)
                            accum.setdefault((length, tau, dataset, context, phase, name),
                                             []).append((em[0] - cm[0], em[1] - cm[1], em[1]))
    rows = []
    for (length, tau, dataset, context, phase, name), vals in accum.items():
        score = np.concatenate([v[0] for v in vals])
        cov = np.concatenate([v[1] for v in vals])
        event_cov = np.concatenate([v[2] for v in vals])
        rows.append({"length": length, "tau": tau, "dataset": dataset,
                     "context": context, "phase": phase, "method": name,
                     "adjusted_score": float(np.nanmean(score)),
                     "adjusted_coverage": float(np.nanmean(cov)),
                     "event_coverage": float(np.nanmean(event_cov))})
    grid = pd.DataFrame(rows)
    grid.to_csv(OUT / "dev_grid.csv", index=False)
    sel = grid[(grid.context == 64) & (grid.length.isin(L_GRID))]
    obj = sel.groupby(["length", "tau", "method"]).agg(
        score=("adjusted_score", "mean"),
        event_coverage=("event_coverage", "mean")).reset_index()
    best_row = None
    for _, r in obj.iterrows():
        key = (float(r.score), abs(float(r.event_coverage) - 0.9),
               int(r.length), float(r.tau), r.method)
        if best_row is None or key < best_row[0]:
            best_row = (key, r.to_dict())
    best = best_row[1]
    fixed_best = obj[obj.method.isin(["rolling32", "rolling128"])].sort_values("score").iloc[0]
    chosen = {"length": int(best["length"]), "tau": float(best["tau"]),
              "objective_score": float(best["score"]),
              "event_coverage": float(best["event_coverage"]),
              "fixed_best": str(fixed_best["method"]),
              "fixed_best_score": float(fixed_best["score"]),
              "selection": "development datasets 0-2, GRU, context 64, entry32+recovery64"}
    (OUT / "selected_hyperparameters.json").write_text(
        json.dumps(chosen, indent=2), encoding="utf-8")
    print(json.dumps(chosen, indent=2), flush=True)
    return chosen


def simulation_confirm(chosen: dict, limit: int = 0):
    accum = {}
    files = [p for p in sim_files() if int(p.stem.split("_")[0][1:]) >= 3]
    if limit:
        files = files[:limit]
    for path in files:
        dataset, kind, seed, z = load_sim(path)
        onset, end = z["onset"].astype(int), z["end"].astype(int)
        for context in (16, 64):
            s, sc = z[f"issued_scale{context}"], z[f"control_scale{context}"]
            scores = np.abs(z["y"]) / s
            scores_c = np.abs(z["y_control"]) / sc
            bundle, gate = sim_half_bundle(scores, s, scores_c, sc,
                                            chosen["length"], chosen["tau"])
            for phase in PHASES:
                lo, hi = phase_bounds(onset, end, phase, z["y"].shape[1])
                for name, (h, hc) in bundle.items():
                    e = metrics_from_half(z["y"], h, lo, hi)
                    c = metrics_from_half(z["y_control"], hc, lo, hi)
                    for metric_name, idx in (("score", 0), ("coverage", 1), ("width", 2)):
                        accum.setdefault((dataset, kind, context, phase, name, metric_name),
                                         []).append(e[idx] - c[idx])
                mask = np.zeros_like(gate, dtype=bool)
                for i in range(len(onset)):
                    mask[i, lo[i]:hi[i]] = True
                accum.setdefault((dataset, kind, context, phase, "gate_rate", "rate"),
                                 []).append(np.nanmean(np.where(mask, gate, np.nan)))
    rows = []
    for (dataset, kind, context, phase, name, metric), arrays in accum.items():
        stats = crossed_bootstrap(arrays)
        rows.append({"dataset": dataset, "architecture": kind, "context": context,
                     "phase": phase, "method": name, "metric": metric, **stats})
    detail = pd.DataFrame(rows)
    detail.to_csv(OUT / "confirmation_detail.csv", index=False)
    return detail


def simulation_paired_improvement(chosen: dict, limit: int = 0):
    """Second pass: keep seed × path paired delta for bootstrap inference."""
    accum = {}
    files = [p for p in sim_files() if int(p.stem.split("_")[0][1:]) >= 3]
    if limit:
        files = files[:limit]
    for path in files:
        dataset, kind, seed, z = load_sim(path)
        onset, end = z["onset"].astype(int), z["end"].astype(int)
        for context in (16, 64):
            s, sc = z[f"issued_scale{context}"], z[f"control_scale{context}"]
            scores = np.abs(z["y"]) / s
            scores_c = np.abs(z["y_control"]) / sc
            bundle, _ = sim_half_bundle(scores, s, scores_c, sc,
                                         chosen["length"], chosen["tau"])
            for phase in PHASES:
                lo, hi = phase_bounds(onset, end, phase, z["y"].shape[1])
                hf, hfc = bundle[chosen["fixed_best"]]
                hc, hcc = bundle["csgm"]
                ef = metrics_from_half(z["y"], hf, lo, hi)[0]
                cf = metrics_from_half(z["y_control"], hfc, lo, hi)[0]
                ec = metrics_from_half(z["y"], hc, lo, hi)[0]
                cc = metrics_from_half(z["y_control"], hcc, lo, hi)[0]
                accum.setdefault((dataset, kind, context, phase), []).append(
                    (ef - cf) - (ec - cc))
    rows = []
    for (dataset, kind, context, phase), arrays in accum.items():
        rows.append({"dataset": dataset, "architecture": kind, "context": context,
                     "phase": phase, **crossed_bootstrap(arrays)})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "confirmation_paired_improvement.csv", index=False)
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
    if not frame.index.is_unique or frame.isna().any().any() or not (frame > 0).all().all():
        raise ValueError("Fresh ECB crosses failed data audit")
    returns = 100 * np.log(frame / frame.shift(1)).iloc[1:]
    meta = {"sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
            "first": str(frame.index.min().date()), "last": str(frame.index.max().date()),
            "rows": len(frame), "assets": FRESH_ASSETS, "source_url": URL}
    return returns, meta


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


def real_fresh(chosen: dict, limit_assets: int = 0, limit_seeds: int = 0):
    returns, data_meta = load_fresh_returns()
    assets = FRESH_ASSETS[:limit_assets] if limit_assets else FRESH_ASSETS
    seeds = REAL_SEEDS[:limit_seeds] if limit_seeds else REAL_SEEDS
    x, y, metadata, train_std = build_fresh_arrays(returns)
    rows = []
    for seed in seeds:
        model, history, val_loss = fit(x, y, metadata, seed, 12)
        preds = {c: predict(model, x, c) for c in (16, 64)}
        for symbol in assets:
            ix = np.flatnonzero((metadata.asset == symbol).to_numpy())
            actual = y[ix].numpy() * train_std[symbol]
            dates = metadata.date.iloc[ix].to_numpy()
            replay_start = np.searchsorted(dates, np.datetime64("2019-01-01"))
            actual = actual[replay_start:]
            dates = dates[replay_start:]
            for context in (16, 64):
                mu = preds[context][0][ix] * train_std[symbol]
                sigma = preds[context][1][ix] * train_std[symbol]
                mu, sigma = mu[replay_start:], sigma[replay_start:]
                scores = np.abs(actual - mu) / np.maximum(sigma, 1e-9)
                arr = scores[None, :]
                bundle, _ = sim_half_bundle(arr, sigma, arr, sigma,
                                             chosen["length"], chosen["tau"])
                eval_mask = (dates >= np.datetime64(EVAL_START)) & \
                            (dates <= np.datetime64(SEALED_SPLIT))
                for name, (half, _) in bundle.items():
                    h = half[0]
                    for i in np.flatnonzero(eval_mask):
                        miss = max(abs(actual[i] - mu[i]) - h[i], 0.0)
                        rows.append({"date": str(pd.Timestamp(dates[i]).date()),
                                     "asset": symbol, "seed": seed, "context": context,
                                     "method": name, "interval_score": 2 * h[i] + 20 * miss,
                                     "coverage": float(miss == 0), "width": float(2 * h[i])})
        print(json.dumps({"seed": seed, "validation_nll": float(val_loss)}), flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "fresh_real_predictions.csv", index=False)

    summary = []
    fixed = chosen["fixed_best"]
    for context in (16, 64):
        for metric in ("interval_score", "coverage", "width"):
            pivot = frame[frame.context == context].groupby(
                ["date", "method"])[metric].mean().unstack()
            imp = pivot[fixed] - pivot["csgm"]
            stats = date_block_bootstrap(imp)
            summary.append({"context": context, "metric": metric,
                            "comparison": f"{fixed}_minus_csgm", **stats})
            for method in (fixed, "csgm", "rolling32", "rolling128", "aci", "two_ewma"):
                s2 = date_block_bootstrap(pivot[method])
                summary.append({"context": context, "metric": metric,
                                "method": method, **s2})
    frame_summary = pd.DataFrame(summary)
    frame_summary.to_csv(OUT / "fresh_real_summary.csv", index=False)
    manifest = {"date": "2026-12-05",
                "protocol": "research/preregistered_addendum_v2.md",
                "hyperparameters": chosen,
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "data": data_meta, "train_end": TRAIN_END, "validation_end": VAL_END,
                "evaluation_start": EVAL_START, "evaluation_end": SEALED_SPLIT,
                "sealed_segment_reused": False,
                "seeds": list(seeds), "assets": assets,
                "bootstrap": {"block_days": BLOCK, "reps": BOOTSTRAP},
                "limitations": ["fresh crosses share EUR and are not independent assets",
                                "no regime ground truth in real data",
                                "rule selects between two rolling windows only",
                                "no coverage guarantee claimed"]}
    (OUT / "fresh_real_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(frame_summary.to_string(index=False), flush=True)
    return frame_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("dev", "confirm", "real", "all"), default="all")
    parser.add_argument("--limit", type=int, default=0, help="limit simulation files (smoke test)")
    parser.add_argument("--real-limit-assets", type=int, default=0)
    parser.add_argument("--real-limit-seeds", type=int, default=0)
    args = parser.parse_args()
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    if args.mode in ("dev", "all"):
        chosen = simulation_dev(args.limit)
    else:
        path = OUT / "selected_hyperparameters.json"
        if not path.exists():
            raise SystemExit("Run --mode dev first")
        chosen = json.loads(path.read_text(encoding="utf-8"))
    if args.mode in ("confirm", "all"):
        simulation_confirm(chosen, args.limit)
        simulation_paired_improvement(chosen, args.limit)
    if args.mode in ("real", "all"):
        real_fresh(chosen, args.real_limit_assets, args.real_limit_seeds)
    manifest = {"mode": args.mode, "protocol": "research/preregistered_addendum_v2.md",
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "python": platform.python_version(), "torch": torch.__version__,
                "wall_seconds": time.time() - started}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"wall_seconds": manifest["wall_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
