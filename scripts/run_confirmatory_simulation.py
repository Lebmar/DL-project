"""Preregistered confirmatory simulation: GRU vs causal TCN, three datasets.

Same innovation paths and event onsets across architectures and training seeds.
True scale, event duration and onset are evaluation-only. Off-diagonal current/
archive contexts are diagnostic interventions, not deployable algorithms.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import platform
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.special import ndtr
from scipy.stats import norm, t as student_t
from torch import nn

from run_gru_simulation import ScaleGRU, draw_context, gaussian_loss, infer_targets, intervals
from run_pilot import training_paths

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "confirmatory_simulation"
ALPHA = 0.1
Q90 = float(norm.ppf(0.95))
CONTEXTS = (16, 64)
WINDOWS = (32, 128)
DATASETS = (0, 1, 2)
SEEDS = (1701, 1702, 1703, 1704, 1705)
LENGTH = 768
N_PATHS = 128
BURN_IN = 128
BOOTSTRAP_REPS = 2000
METRICS = ("interval_score", "expected_coverage", "width")

PRIMARY = [("gaussian", 3.0, d, "primary") for d in (1, 5, 32, 128)]
ROBUST = [(fam, k, d, "robustness")
          for fam in ("studentt", "sv")
          for k in (2.0, 4.0, 0.5)
          for d in (5, 128)]
SCENARIOS = PRIMARY + ROBUST


def scenario_name(family, kappa, duration, tag):
    return f"{family}_k{kappa:g}_D{duration}_{tag}"


class CausalConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel, dilation):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel, dilation=dilation, padding=0)

    def forward(self, x):
        return self.conv(F.pad(x, (self.pad, 0)))


class ScaleTCN(nn.Module):
    """Causal dilated TCN, receptive field 63, matched roughly to the GRU."""

    def __init__(self, hidden=12, levels=5, kernel=3):
        super().__init__()
        layers = []
        for i in range(levels):
            layers.append(CausalConv1d(2 if i == 0 else hidden, hidden, kernel, 2 ** i))
            layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(hidden, 1)

    def forward(self, observed_context):
        x = torch.stack((observed_context / 3.0,
                         torch.log1p(observed_context.abs())), dim=-1)
        z = self.net(x.transpose(1, 2))[:, :, -1]
        return self.head(z).squeeze(-1).clamp(-3, 3)


def build_model(kind):
    return ScaleGRU() if kind == "gru" else ScaleTCN()


def fit_model(kind, seed, dataset, epochs, patience=5):
    torch.manual_seed(seed + 1000 * dataset)
    rng = np.random.default_rng(seed + 1000 * dataset)
    train_y = training_paths(seed + 10000 + 1000 * dataset, n=128, length=512)
    valid_y = training_paths(seed + 20000 + 1000 * dataset, n=40, length=512)
    model = build_model(kind)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    v_paths = rng.integers(0, len(valid_y), 2048)
    v_times = rng.integers(64, valid_y.shape[1], 2048)
    valid_x = {c: draw_context(valid_y, v_paths, v_times, c) for c in CONTEXTS}
    valid_target = torch.tensor(valid_y[v_paths, v_times], dtype=torch.float32)
    history, best, best_loss, stale = [], None, float("inf"), 0
    for epoch in range(epochs):
        model.train()
        batch_losses = []
        contexts = rng.permutation(np.resize(np.array(CONTEXTS), 24))
        for context in contexts:
            paths = rng.integers(0, len(train_y), 128)
            times = rng.integers(64, train_y.shape[1], 128)
            x = draw_context(train_y, paths, times, int(context))
            target = torch.tensor(train_y[paths, times], dtype=torch.float32)
            loss = gaussian_loss(model(x), target)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            batch_losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            val = float(np.mean([float(gaussian_loss(model(valid_x[c]), valid_target))
                                 for c in CONTEXTS]))
        history.append({"dataset": dataset, "architecture": kind, "train_seed": seed,
                        "epoch": epoch + 1, "train_nll": float(np.mean(batch_losses)),
                        "validation_nll": val})
        if val < best_loss - 1e-6:
            best_loss = val
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best)
    model.eval()
    meta = {"dataset": dataset, "architecture": kind, "train_seed": seed,
            "epochs_run": len(history), "best_epoch": int(np.argmin([h["validation_nll"]
                                                                      for h in history])) + 1,
            "best_validation_nll": best_loss,
            "still_improving_at_stop": bool(np.argmin([h["validation_nll"] for h in history]) == len(history) - 1),
            "parameters": sum(p.numel() for p in model.parameters())}
    return model, history, meta


def infer_variable(model, y, context, starts, stops, batch_size=1024):
    """Per-path causal windows; returns padded (n_windows, max_window) scales."""
    times, paths, offsets = [], [], []
    for i, (lo, hi) in enumerate(zip(starts, stops)):
        for t in range(int(lo), int(hi)):
            times.append(t)
            paths.append(i)
            offsets.append(t - int(lo))
    if not times:
        return np.empty((len(starts), 0))
    times = np.asarray(times)
    paths = np.asarray(paths)
    offsets = np.asarray(offsets)
    output = np.empty(len(times))
    with torch.no_grad():
        for i in range(0, len(times), batch_size):
            tt, pp = times[i:i + batch_size], paths[i:i + batch_size]
            idx = tt[:, None] + np.arange(-context, 0)[None, :]
            x = y[pp[:, None], np.maximum(idx, 0)]
            x = np.where(idx < 0, 0.0, x)
            output[i:i + batch_size] = np.exp(
                model(torch.tensor(x, dtype=torch.float32)).numpy())
    rows = np.full((len(starts), int(np.max(stops - starts))), np.nan)
    rows[paths, offsets] = output
    return rows


def make_test_arrays(dataset, family, kappa, duration):
    rng = np.random.default_rng(90000 + 1000 * dataset)
    if family == "studentt":
        z = student_t.rvs(df=5, size=(N_PATHS, LENGTH), random_state=rng) / np.sqrt(5.0 / 3.0)
    else:
        z = rng.standard_normal((N_PATHS, LENGTH))
    onset = rng.integers(200, 501, size=N_PATHS)
    if family == "sv":
        logsigma = np.zeros((N_PATHS, LENGTH))
        for t in range(1, LENGTH):
            logsigma[:, t] = 0.98 * logsigma[:, t - 1] + rng.normal(0, 0.08, N_PATHS)
        base = np.exp(logsigma - np.median(logsigma, axis=1, keepdims=True))
    else:
        base = np.ones((N_PATHS, LENGTH))
    sigma = base.copy()
    for i in range(N_PATHS):
        lo, hi = onset[i], min(LENGTH, onset[i] + duration)
        sigma[i, lo:hi] = base[i, lo:hi] * kappa
    return {"z": z, "y": z * sigma, "y_control": z * base,
            "sigma": sigma, "sigma_control": base, "onset": onset,
            "end": np.minimum(onset + duration, LENGTH)}


def phase_bounds(onset, end, rel_lo, rel_hi):
    lo = np.minimum(onset + rel_lo, LENGTH)
    hi = np.minimum(np.minimum(onset + rel_hi, end + max(rel_hi, 0)), LENGTH)
    hi = np.maximum(lo, hi)
    return lo, hi


def per_path_metrics(y, sigma, half, lo, hi):
    out = {}
    sl = []
    for i in range(len(y)):
        sl.append(slice(int(lo[i]), int(hi[i])))
    widths, scores, covers, expected = [], [], [], []
    for i, s in enumerate(sl):
        h, val, sig = half[i, s], y[i, s], sigma[i, s]
        w = 2 * h
        widths.append(w.mean())
        scores.append((w + 20 * np.maximum(np.abs(val) - h, 0)).mean())
        covers.append((np.abs(val) <= h).mean())
        expected.append((2 * ndtr(h / np.maximum(sig, 1e-9)) - 1).mean())
    out["interval_score"] = np.asarray(scores)
    out["expected_coverage"] = np.asarray(expected)
    out["width"] = np.asarray(widths)
    out["empirical_coverage"] = np.asarray(covers)
    return out


PHASES = (("pre", -64, 0), ("entry32", 0, 32),
          ("event_late", 64, 128), ("recovery64", 256, 320))


def factorial_effects(cells):
    p = cells
    original = p[(64, 64, 128)] - p[(64, 64, 32)] - p[(16, 16, 128)] + p[(16, 16, 32)]
    current16 = p[(64, 16, 128)] - p[(64, 16, 32)] - p[(16, 16, 128)] + p[(16, 16, 32)]
    current64 = p[(64, 64, 128)] - p[(64, 64, 32)] - p[(16, 64, 128)] + p[(16, 64, 32)]
    archived16 = p[(16, 64, 128)] - p[(16, 64, 32)] - p[(16, 16, 128)] + p[(16, 16, 32)]
    archived64 = p[(64, 64, 128)] - p[(64, 64, 32)] - p[(64, 16, 128)] + p[(64, 16, 32)]
    pair32 = p[(64, 64, 32)] - p[(64, 16, 32)] - p[(16, 64, 32)] + p[(16, 16, 32)]
    pair128 = p[(64, 64, 128)] - p[(64, 16, 128)] - p[(16, 64, 128)] + p[(16, 16, 128)]
    if not np.allclose(original, current64 + archived16, atol=1e-9):
        print("DEBUG decomposition mismatch", np.nanmax(np.abs(original - current64 - archived16)), flush=True)
        raise AssertionError("decomposition current64+archived16")
    if not np.allclose(original, current16 + archived64, atol=1e-9):
        print("DEBUG decomposition mismatch2", np.nanmax(np.abs(original - current16 - archived64)), flush=True)
        raise AssertionError("decomposition current16+archived64")
    return {"original_diagonal": original,
            "current_x_window_archive16": current16,
            "current_x_window_archive64": current64,
            "archive_x_window_current16": archived16,
            "archive_x_window_current64": archived64,
            "three_way": current64 - current16}


def bootstrap_summary(arrays, reps=BOOTSTRAP_REPS, seed=730192):
    """arrays: list of per-seed path arrays. Returns mean, CI, seed signs."""
    grid = np.asarray(arrays)
    rng = np.random.default_rng(seed)
    draws = np.empty(reps)
    for b in range(reps):
        si = rng.integers(0, grid.shape[0], grid.shape[0])
        ti = rng.integers(0, grid.shape[1], grid.shape[1])
        draws[b] = grid[np.ix_(si, ti)].mean()
    sm = grid.mean(axis=1)
    return {"mean": float(grid.mean()),
            "ci95_low": float(np.quantile(draws, 0.025)),
            "ci95_high": float(np.quantile(draws, 0.975)),
            "seed_min": float(sm.min()), "seed_max": float(sm.max()),
            "seeds_positive": int((sm > 0).sum()), "seeds_negative": int((sm < 0).sum())}


def effective_memory(model, kind, dataset, seed):
    """Pulse response, truncation sensitivity and magnitude-feature ablation."""
    rng = np.random.default_rng(400000 + 1000 * dataset + seed)
    noise = rng.standard_normal((64, LENGTH))
    t0 = 320
    pulsed = noise.copy()
    pulsed[:, t0] *= 5.0
    rows = []
    for context in CONTEXTS:
        base = infer_targets(model, noise, context)
        changed = infer_targets(model, pulsed, context, t0, t0 + 33)
        response = changed[:, :33] / base[:, t0:t0 + 33]
        # Truncation: keep only the most recent k observations.
        for k in (4, 8, 16, 32, 64):
            if k > context:
                continue
            idx = t0 + np.arange(-context, 0)
            x = noise[:, np.maximum(idx, 0)]
            x = np.where(idx < 0, 0.0, x)
            x[:, :context - k] = 0.0
            with torch.no_grad():
                trunc = np.exp(model(torch.tensor(x, dtype=torch.float32)).numpy())
            rows.append({"dataset": dataset, "architecture": kind, "train_seed": seed,
                         "context": context, "diagnostic": "truncation", "value": k,
                         "effect": float(np.mean(np.abs(np.log(trunc / base[:, t0]))))})
        for lag in range(0, 33):
            rows.append({"dataset": dataset, "architecture": kind, "train_seed": seed,
                         "context": context, "diagnostic": "pulse_response", "value": lag,
                         "effect": float(np.mean(response[:, lag]))})
    return rows


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--primary-only", action="store_true")
    parser.add_argument("--datasets", type=int, nargs="*", default=list(DATASETS))
    parser.add_argument("--architectures", type=str, nargs="*", default=["gru", "tcn"])
    parser.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.epochs = 2
        args.datasets = [0]
        args.architectures = ["gru"]
        args.seeds = [1701]
    if args.output_dir:
        OUT = Path(args.output_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    issued_dir = OUT / "issued"
    issued_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    started = time.time()
    scenarios = SCENARIOS[:4] if args.smoke else (PRIMARY if args.primary_only else SCENARIOS)
    n = N_PATHS
    effect_accum = defaultdict(list)
    metric_accum = defaultdict(list)
    diagnostics, histories, train_meta = [], [], []
    seed_wall = []

    for dataset in args.datasets:
        for kind in args.architectures:
            for seed in args.seeds:
                t0 = time.time()
                model, hist, meta = fit_model(kind, seed, dataset, args.epochs)
                histories.extend(hist)
                train_meta.append(meta)
                diagnostics.extend(effective_memory(model, kind, dataset, seed))
                base_scale_cache = {}
                # One frozen model per seed; scenarios share the same innovation paths.
                for family, kappa, duration, tag in scenarios:
                    if (dataset, family) not in base_scale_cache:
                        control_data = make_test_arrays(dataset, family, 1.0, 0)
                        base_scale_cache[(dataset, family)] = {
                            c: infer_targets(model, control_data["y_control"], c)
                            for c in CONTEXTS}
                    base_scale = base_scale_cache[(dataset, family)]
                    data = make_test_arrays(dataset, family, kappa, duration)
                    if len(data["y"]) != n:
                        raise ValueError("path count mismatch")
                    y, yc = data["y"], data["y_control"]
                    sigma, onset, end = data["sigma"], data["onset"], data["end"]
                    scales = {c: base_scale[c].copy() for c in CONTEXTS}
                    for c in CONTEXTS:
                        starts = onset + 1
                        stops = np.minimum(LENGTH, onset + duration + c)
                        mask = stops > starts
                        if mask.any():
                            vals = infer_variable(model, y, c, starts[mask], stops[mask])
                            for j, i in enumerate(np.where(mask)[0]):
                                lo, hi = int(starts[i]), int(stops[i])
                                scales[c][i, lo:hi] = vals[j, :hi - lo]
                    q_event = {(b, w): intervals(y, scales[b], w) / scales[b]
                               for b in CONTEXTS for w in WINDOWS}
                    q_control = {(b, w): intervals(yc, base_scale[b], w) / base_scale[b]
                                 for b in CONTEXTS for w in WINDOWS}
                    scenario = scenario_name(family, kappa, duration, tag)
                    if tag == "primary":
                        np.savez_compressed(
                            issued_dir / f"d{dataset}_{kind}_s{seed}_{scenario}.npz",
                            y=y.astype(np.float32),
                            y_control=yc.astype(np.float32),
                            sigma_true=sigma.astype(np.float32),
                            sigma_control=data["sigma_control"].astype(np.float32),
                            issued_scale16=scales[16].astype(np.float32),
                            issued_scale64=scales[64].astype(np.float32),
                            control_scale16=base_scale[16].astype(np.float32),
                            control_scale64=base_scale[64].astype(np.float32),
                            onset=onset.astype(np.int32),
                            end=end.astype(np.int32))
                    for phase_name, rel_lo, rel_hi in PHASES:
                        if phase_name == "pre" and rel_lo == -64:
                            lo = np.maximum(onset - 64, 0)
                            hi = onset
                        elif phase_name == "event_late":
                            lo, hi = onset + rel_lo, np.minimum(end, onset + rel_hi)
                        elif phase_name == "recovery64":
                            lo, hi = end, np.minimum(LENGTH, end + 64)
                            if np.all(hi <= lo):
                                continue
                        else:
                            lo, hi = onset + rel_lo, np.minimum(LENGTH, onset + rel_hi)
                        if np.all(hi <= lo):
                            continue
                        cells, controls = {}, {}
                        for a in CONTEXTS:
                            for b in CONTEXTS:
                                for w in WINDOWS:
                                    key = (a, b, w)
                                    cells[key] = per_path_metrics(
                                        y, sigma, scales[a] * q_event[(b, w)], lo, hi)
                                    controls[key] = per_path_metrics(
                                        yc, sigma, base_scale[a] * q_control[(b, w)], lo, hi)
                                    for metric in METRICS:
                                        metric_accum[(dataset, kind, scenario, phase_name,
                                                      a, b, w, metric)].append(
                                            cells[key][metric])
                        for metric in METRICS:
                            stacked = np.stack([v[metric] for v in cells.values()])
                            if np.isnan(stacked).any():
                                print("DEBUG NaN", dataset, kind, seed, scenario, phase_name, metric, flush=True)
                                raise AssertionError("NaN in factorial cells")
                            ev = factorial_effects({k: v[metric] for k, v in cells.items()})
                            ct = factorial_effects({k: v[metric] for k, v in controls.items()})
                            for effect, values in ev.items():
                                adjusted = values - ct[effect]
                                key = (dataset, kind, scenario, phase_name, metric, effect)
                                effect_accum[key].append(adjusted)
                seed_wall.append({"dataset": dataset, "architecture": kind,
                                  "train_seed": seed, "wall_seconds": time.time() - t0})
                print(json.dumps({"dataset": dataset, "architecture": kind,
                                  "seed": seed, "wall_seconds": time.time() - t0}), flush=True)

    summary_rows = []
    for key, arrays in effect_accum.items():
        dataset, kind, scenario, phase, metric, effect = key
        z = bootstrap_summary(arrays)
        summary_rows.append({"dataset": dataset, "architecture": kind, "scenario": scenario,
                             "phase": phase, "metric": metric, "effect": effect, **z})
    effects = pd.DataFrame(summary_rows)
    effects.to_csv(OUT / "effects_by_dataset_seed_crossed_bootstrap.csv", index=False)

    metric_rows = []
    for key, arrays in metric_accum.items():
        dataset, kind, scenario, phase, a, b, w, metric = key
        grid = np.asarray(arrays)
        metric_rows.append({"dataset": dataset, "architecture": kind, "scenario": scenario,
                            "phase": phase, "current_context": a, "archive_context": b,
                            "window": w, "metric": metric,
                            "mean": float(grid.mean()),
                            "seed_min": float(grid.mean(axis=1).min()),
                            "seed_max": float(grid.mean(axis=1).max())})
    pd.DataFrame(metric_rows).to_csv(OUT / "metrics_by_configuration.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(OUT / "effective_memory_diagnostics.csv", index=False)
    pd.DataFrame(histories).to_csv(OUT / "training_history.csv", index=False)
    pd.DataFrame(train_meta).to_csv(OUT / "training_summary.csv", index=False)
    pd.DataFrame(seed_wall).to_csv(OUT / "runtime_by_seed.csv", index=False)

    manifest = {"date": "2026-12-05", "protocol": "research/preregistered_protocol.md",
                "python": platform.python_version(), "torch": torch.__version__,
                "numpy": np.__version__, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "protocol_sha256": hashlib.sha256((ROOT / "research/preregistered_protocol.md").read_bytes()).hexdigest(),
                "datasets": args.datasets, "architectures": args.architectures,
                "train_seeds": args.seeds, "epochs": args.epochs, "patience": 5,
                "primary_only": bool(args.primary_only),
                "test_paths_per_dataset": n, "length": LENGTH, "burn_in": BURN_IN,
                "scenarios": [scenario_name(*s) for s in scenarios],
                "contexts": list(CONTEXTS), "windows": list(WINDOWS),
                "bootstrap_reps": BOOTSTRAP_REPS,
                "wall_seconds": time.time() - started,
                "limitations": ["crossed bootstrap over 5 seeds and 128 paths within each dataset; only 3 datasets",
                                "a != b is diagnostic intervention without coverage guarantee",
                                "true sigma and event labels are evaluation-only",
                                "no real data in this run",
                                "entry32 includes recovery for short events"]}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"wall_seconds": manifest["wall_seconds"],
                      "effects_rows": len(effects),
                      "primary_entries": effects[(effects.scenario.str.contains("primary"))
                                                 & (effects.metric.eq("interval_score"))
                                                 & (effects.effect.eq("original_diagonal"))
                                                 & (effects.phase.eq("entry32"))].to_dict("records")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
