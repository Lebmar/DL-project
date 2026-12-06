"""Strong calibration baselines on the issued predictions of the confirmatory run.

All methods consume the same issued neural scale and the same observed returns.
True sigma, onset, duration and future labels never enter a method. SF-OGD and
SAOCP use the pinned author source via the existing hash-checked adapter.
"""
from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, t as student_t

from run_pilot import training_paths
from run_strong_calibration import author_algorithms, create, emit_update

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / "outputs" / "confirmatory_simulation" / "issued"
OUT = ROOT / "outputs" / "confirmatory_baselines"
ALPHA = 0.1
Q90 = float(norm.ppf(0.95))
Q90_T5 = float(student_t.ppf(0.95, 5))
BOOTSTRAP = 2000


def garch_fit(dataset):
    y = training_paths(10000 + 1000 * dataset, n=32, length=512).ravel()

    def nll(params):
        omega, a, b = params
        if omega <= 0 or a < 0 or b < 0 or a + b >= 0.999:
            return 1e12
        var = np.empty_like(y)
        var[0] = np.var(y)
        for t in range(1, len(y)):
            var[t] = omega + a * y[t - 1] ** 2 + b * var[t - 1]
        return float(np.mean(np.log(var) + y ** 2 / var))

    res = minimize(nll, [0.05, 0.10, 0.85], method="Nelder-Mead",
                   options={"maxiter": 300, "xatol": 1e-6, "fatol": 1e-6})
    return {"omega": float(res.x[0]), "alpha": float(res.x[1]),
            "beta": float(res.x[2]), "nll": float(res.fun)}


def ewma_scale(y, lam):
    s2 = np.empty_like(y)
    s2[:, 0] = y[:, 0] ** 2
    for t in range(1, y.shape[1]):
        s2[:, t] = lam * s2[:, t - 1] + (1 - lam) * y[:, t - 1] ** 2
    return np.sqrt(s2)


def garch_scale(y, params):
    s2 = np.empty_like(y)
    s2[:, 0] = np.var(y, axis=1)
    for t in range(1, y.shape[1]):
        s2[:, t] = (params["omega"] + params["alpha"] * y[:, t - 1] ** 2
                    + params["beta"] * s2[:, t - 1])
    return np.sqrt(s2)


def aci_half(y, scale, gamma=0.01):
    n, length = y.shape
    half = Q90 * scale
    alpha = np.full(n, ALPHA)
    for t in range(1, length):
        z = norm.ppf(1 - alpha / 2)
        half[:, t] = z * scale[:, t]
        miss = np.abs(y[:, t]) > half[:, t]
        alpha = np.clip(alpha + gamma * (ALPHA - miss.astype(float)), 0.01, 0.99)
    return half


def path_scores(y, scale):
    return np.abs(y) / scale


def phase_bounds(onset, end, rel_lo, rel_hi, length):
    return np.clip(onset + rel_lo, 0, length), np.clip(rel_hi, 0, length)


def run_strong(method, cls, scores, scale, warm_scores, lo, hi):
    warm = np.asarray(warm_scores)
    maximum = float(np.max(warm) * np.sqrt(3.0))
    cal = create(cls, method, maximum)
    for s in warm:
        emit_update(cal, float(s), 0.0, 1.0)
    qs = []
    for t in range(int(lo), int(hi)):
        q = float(cal.predict(horizon=1)[1])
        qs.append(q * float(scale[t]))
        emit_update(cal, float(scores[t]), 0.0, 1.0)
    return np.asarray(qs)


def metrics_from_half(y, half, lo, hi):
    widths, scores, covers = [], [], []
    for i in range(len(y)):
        a, b = int(lo[i]), int(hi[i])
        if b <= a:
            widths.append(np.nan)
            scores.append(np.nan)
            covers.append(np.nan)
            continue
        h = half[i, a:b]
        w = 2 * h
        widths.append(w.mean())
        scores.append((w + 20 * np.maximum(np.abs(y[i, a:b]) - h, 0)).mean())
        covers.append((np.abs(y[i, a:b]) <= h).mean())
    return np.asarray(scores), np.asarray(widths), np.asarray(covers)


def crossed_bootstrap(arrays, reps=BOOTSTRAP, seed=83271):
    grid = np.asarray(arrays, dtype=float)
    if grid.ndim != 2:
        raise ValueError("expected seed × path grid")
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
            "ci95_low": float(np.quantile(draws, 0.025)),
            "ci95_high": float(np.quantile(draws, 0.975)),
            "seed_min": float(sm.min()), "seed_max": float(sm.max())}


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(IN.glob("*.npz"))
    if not files:
        raise SystemExit("No issued prediction archives; run confirmatory simulation first.")
    algorithms = author_algorithms()
    garch_params = {d: garch_fit(d) for d in (0, 1, 2)}
    accum = {}
    rows = []
    for path in files:
        stem = path.stem
        parts = stem.split("_")
        dataset = int(parts[0][1:])
        kind = parts[1]
        seed = int(parts[2][1:])
        scenario = "_".join(parts[3:])
        duration = int(scenario.split("_D")[1].split("_")[0])
        with np.load(path) as z:
            y = z["y"]
            yc = z["y_control"]
            sigma_true = z["sigma_true"]
            sigma_control = z["sigma_control"]
            onset = z["onset"].astype(int)
            end = z["end"].astype(int)
            scales = {16: z["issued_scale16"], 64: z["issued_scale64"]}
            scales_control = {16: z["control_scale16"], 64: z["control_scale64"]}
        length = y.shape[1]
        for context in (16, 64):
            scale = scales[context]
            scale_control = scales_control[context]
            stats = path_scores(y, scale)
            ctrl_stats = path_scores(yc, scale_control)
            # Vectorised rolling quantiles, causal and identical to simulation.
            def rolling_half(w):
                q = np.empty_like(y)
                q[:] = np.nan
                rank = int(np.ceil((w + 1) * 0.9)) - 1
                for t in range(w, length):
                    q[:, t] = np.partition(stats[:, t - w:t], rank, axis=1)[:, rank]
                return scale * q

            def rolling_control(w):
                q = np.empty_like(yc)
                q[:] = np.nan
                rank = int(np.ceil((w + 1) * 0.9)) - 1
                for t in range(w, length):
                    q[:, t] = np.partition(ctrl_stats[:, t - w:t], rank, axis=1)[:, rank]
                return scale_control * q

            ew = ewma_scale(y, 0.94)
            ewc = ewma_scale(yc, 0.94)
            fast, slow = ewma_scale(y, 0.80), ewma_scale(y, 0.98)
            fastc, slowc = ewma_scale(yc, 0.80), ewma_scale(yc, 0.98)
            gs = garch_scale(y, garch_params[dataset])
            gsc = garch_scale(yc, garch_params[dataset])
            methods = {
                "native": (Q90 * scale, Q90 * scale_control),
                "rolling32": (rolling_half(32), rolling_control(32)),
                "rolling128": (rolling_half(128), rolling_control(128)),
                "aci": (aci_half(y, scale), aci_half(yc, scale_control)),
                "ewma": (Q90 * ew, Q90 * ewc),
                "double_ewma": (Q90 * (0.5 * fast + 0.5 * slow),
                                Q90 * (0.5 * fastc + 0.5 * slowc)),
                "garch_t": (Q90_T5 * gs, Q90_T5 * gsc),
            }
            strong_idx = np.arange(min(16, len(y))) if (duration == 128 and context == 64) else np.array([], dtype=int)
            if len(strong_idx):
                for method, cls in algorithms.items():
                    target, control = {}, {}
                    for i in strong_idx:
                        lo, hi = onset[i], end[i] + 64
                        warm = ctrl_stats[i, 128:min(256, onset[i])]
                        if len(warm) < 32:
                            warm = ctrl_stats[i, 64:128]
                        target[i] = run_strong(f"{method}", cls, stats[i], scale[i],
                                               warm, lo, hi)
                        control[i] = run_strong(f"{method}", cls, ctrl_stats[i],
                                                scale_control[i], warm, lo, hi)
                    h = np.full_like(y, np.nan)
                    hc = np.full_like(yc, np.nan)
                    for i in strong_idx:
                        lo, hi = onset[i], end[i] + 64
                        h[i, lo:hi] = target[i]
                        hc[i, lo:hi] = control[i]
                    methods[f"{method}_strong"] = (h, hc, strong_idx)
            for method, bundle in methods.items():
                half, half_control = bundle[0], bundle[1]
                valid = bundle[2] if len(bundle) > 2 else np.arange(len(y))
                for phase, rel_lo, rel_hi in (("entry32", 0, 32), ("recovery64", 256, 320)):
                    lo = np.clip(onset if phase == "entry32" else end, 0, length)
                    hi = np.clip(onset + rel_hi if phase == "entry32" else end + 64, 0, length)
                    lo = np.where(np.isin(np.arange(len(y)), valid), lo, 0)
                    hi = np.where(np.isin(np.arange(len(y)), valid), hi, 0)
                    if np.all(hi <= lo):
                        continue
                    e = metrics_from_half(y, half, lo, hi)
                    c = metrics_from_half(yc, half_control, lo, hi)
                    for name, ev, cv in zip(("interval_score", "width", "coverage"), e, c):
                        adj = ev - cv
                        key = (dataset, kind, scenario, context, method, phase, name)
                        accum.setdefault(key, []).append(adj)
                        rows.append({"dataset": dataset, "architecture": kind,
                                     "scenario": scenario, "seed": seed, "context": context,
                                     "method": method, "phase": phase, "metric": name,
                                     "event_mean": float(np.nanmean(ev)),
                                     "control_mean": float(np.nanmean(cv)),
                                     "adjusted_mean": float(np.nanmean(adj))})
        print(json.dumps({"file": path.name, "elapsed": time.time() - started}), flush=True)

    seed_frame = pd.DataFrame(rows)
    pivot = seed_frame[seed_frame.method.isin(["rolling32", "rolling128"])].pivot_table(
        index=["dataset", "architecture", "scenario", "phase", "seed", "metric"],
        columns=["method", "context"], values="adjusted_mean")
    pivot["interaction"] = ((pivot[("rolling128", 64)] - pivot[("rolling32", 64)])
                            - (pivot[("rolling128", 16)] - pivot[("rolling32", 16)]))
    interaction_rows = pivot.groupby(level=["dataset", "architecture", "scenario",
                                            "phase", "metric"])["interaction"].agg(
        ["mean", "min", "max"]).reset_index()
    interaction_rows.to_csv(OUT / "baseline_rolling_interaction.csv", index=False)

    summary = []
    for key, arrays in accum.items():
        dataset, kind, scenario, context, method, phase, metric = key
        summary.append({"dataset": dataset, "architecture": kind, "scenario": scenario,
                        "context": context, "method": method, "phase": phase,
                        "metric": metric, **crossed_bootstrap(arrays)})
    pd.DataFrame(summary).to_csv(OUT / "baseline_crossed_bootstrap.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "baseline_by_seed.csv", index=False)
    manifest = {"date": "2026-12-05", "python": platform.python_version(),
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "input": str(IN), "methods": ["native", "rolling32", "rolling128", "aci",
                                              "ewma", "double_ewma", "garch_t",
                                              "sfogd_strong", "saocp_strong"],
                "garch_parameters": garch_params,
                "bootstrap_reps": BOOTSTRAP,
                "wall_seconds": time.time() - started,
                "limitations": ["strong methods use pre-onset control scores for warmup and scale estimate",
                                "no theoretical coverage guarantee is claimed for financial scores",
                                "control subtraction uses identical absolute target dates"]}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"wall_seconds": manifest["wall_seconds"],
                      "summary_rows": len(summary)}), flush=True)


if __name__ == "__main__":
    main()
