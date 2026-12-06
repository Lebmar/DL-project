"""Preregistered addendum v6: memory-stratified conformal coverage.

The endpoint is conditional coverage by the observable neural scale gap, not
mean interval score. All confirmatory statistics are computed after freezing
research/preregistered_addendum_v6.md.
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

from run_public_fx_pilot import FEATURE_LOOKBACK, URL, predict
from run_cross_context_conformal import (
    OUT as V5_OUT, ROOT, ARCHIVE, BLOCK, BOOTSTRAP, TRAIN_END,
    VAL_START, VAL_END, REPLAY_START, REAL_SEEDS,
    fit_crisis, load_crisis_returns)
from run_phase_aware_calibration import (
    crossed_bootstrap, sim_files, load_sim)

OUT = ROOT / "outputs" / "memory_stratified_conformal"
THETA = 0.0
WINDOW = 128
CORE_ASSETS = ["USD", "JPY", "GBP", "CHF"]
FRESH_ASSETS = ["DKK", "RON"]
WINDOWS = {
    "core": [("2008-01-01", "2009-12-31", "crisis_2008_2009"),
             ("2020-01-01", "2020-12-31", "crisis_2020")],
    "fresh": [("2021-01-01", "2026-10-09", "fresh_dkk_ron_2021_2026")],
}


# ---------------------------------------------------------------------------
# Core stratified conformal primitive
# ---------------------------------------------------------------------------
def quantile_rows(scores):
    """Empirical 0.9 quantile along the last axis, with frozen rank rule."""
    m = scores.shape[-1]
    r = min(m - 1, int(np.ceil((m + 1) * 0.9)) - 1)
    return np.partition(scores, r, axis=-1)[..., r]


def stratified_halves(y, mu, s16, s64, theta=THETA, window=WINDOW):
    """Return MSC half-widths, pooled half-widths, and stratum labels.

    Inputs are 2-D arrays (paths, time) or broadcastable 1-D arrays.
    """
    y = np.asarray(y, dtype=float)
    mu = np.broadcast_to(np.asarray(mu, dtype=float), y.shape)
    s16 = np.broadcast_to(np.asarray(s16, dtype=float), y.shape)
    s64 = np.broadcast_to(np.asarray(s64, dtype=float), y.shape)
    gap = np.log(np.maximum(s64, 1e-9)) - np.log(np.maximum(s16, 1e-9))
    strata = (gap > theta).astype(int)
    r = np.abs(y - mu) / np.maximum(s64, 1e-9)
    h_msc = np.full_like(y, np.nan)
    h_pool = np.full_like(y, np.nan)
    n_time = y.shape[1]
    for t in range(window, n_time):
        h_pool[:, t] = s64[:, t] * quantile_rows(r[:, t - window:t])
        for g in (0, 1):
            rows = np.flatnonzero(strata[:, t] == g)
            if rows.size == 0:
                continue
            for i in rows:
                cols = np.flatnonzero(strata[i, :t] == g)[-window:]
                if cols.size == 0:
                    continue
                q = quantile_rows(r[i, cols][None, :])[0]
                h_msc[i, t] = s64[i, t] * q
    # Implementation clarification (recorded in addendum v6): when a stratum
    # has no past observation, fall back to the pooled rolling half-width.
    h_msc = np.where(np.isfinite(h_msc), h_msc, h_pool)
    return h_msc, h_pool, strata


def score_cov(y, mu, half, lo=0, hi=None):
    y = np.asarray(y, dtype=float)
    half = np.asarray(half, dtype=float)
    mu = np.broadcast_to(np.asarray(mu, dtype=float), y.shape)
    if hi is None:
        hi = y.shape[-1]
    if y.ndim == 1:
        yy, h, m = y[lo:hi], half[lo:hi], mu[lo:hi]
    else:
        yy, h, m = y[:, lo:hi], half[:, lo:hi], mu[:, lo:hi]
    sc = 2 * h + 20 * np.maximum(np.abs(yy - m) - h, 0)
    cov = (np.abs(yy - m) <= h).astype(float)
    return sc, cov


def coverage_deviation(cov, strata):
    out = {}
    for g in (0, 1):
        mask = strata == g
        out[g] = float(cov[mask].mean()) if mask.any() else np.nan
    vals = [v for v in out.values() if np.isfinite(v)]
    dev = float(max(abs(v - 0.9) for v in vals)) if vals else np.nan
    return out, dev


# ---------------------------------------------------------------------------
# Simulation confirmation
# ---------------------------------------------------------------------------
def simulation_confirmation(limit=0):
    files = [p for p in sim_files() if int(p.stem.split("_")[0][1:]) >= 3]
    if limit:
        files = files[:limit]
    accum = {}
    coverage_rows = []
    for path in files:
        dataset, kind, _, z = load_sim(path)
        y = z["y"]
        mu = np.zeros_like(y)
        hm, hp, strata = stratified_halves(y, mu, z["issued_scale16"],
                                           z["issued_scale64"])
        for name, half in (("msc", hm), ("pooled", hp)):
            sc, cov = score_cov(y, mu, half, WINDOW, y.shape[1])
            cmap, dev = coverage_deviation(cov, strata[:, WINDOW:])
            accum.setdefault((dataset, kind, name, "D"), []).append(np.array([dev]))
            accum.setdefault((dataset, kind, name, "score"), []).append(np.array([sc.mean()]))
            for g in (0, 1):
                coverage_rows.append({"dataset": dataset, "architecture": kind,
                                      "method": name, "stratum": g,
                                      "coverage": cmap[g]})
    rows = []
    for (dataset, kind, name, metric), arrays in accum.items():
        rows.append({"dataset": dataset, "architecture": kind, "method": name,
                     "metric": metric, **crossed_bootstrap(arrays)})
    base = {(r["dataset"], r["architecture"], r["metric"], r["method"]): r["mean"]
            for r in rows}
    delta_rows = []
    for (d, k, metric) in sorted(set((x[0], x[1], x[2]) for x in base)):
        delta_rows.append({"dataset": d, "architecture": k, "metric": metric,
                           "delta_pooled_minus_msc": base[(d, k, metric, "pooled")]
                           - base[(d, k, metric, "msc")]})
    pooled = {}
    for (d, k, name, metric), arrays in accum.items():
        if k == "gru" and metric in ("D", "score"):
            pooled.setdefault((name, metric), []).extend(arrays)
    for (name, metric), arrays in pooled.items():
        rows.append({"dataset": "pooled", "architecture": "gru", "method": name,
                     "metric": metric, **crossed_bootstrap(arrays)})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "simulation_summary.csv", index=False)
    pd.DataFrame(delta_rows).to_csv(OUT / "simulation_delta.csv", index=False)
    pd.DataFrame(coverage_rows).to_csv(OUT / "simulation_coverage.csv", index=False)
    print(frame.to_string(index=False), flush=True)
    return frame


# ---------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------
def load_returns_for(assets):
    with zipfile.ZipFile(ARCHIVE) as z:
        raw = z.read("eurofxref-hist.csv")
    frame = pd.read_csv(io.BytesIO(raw), na_values=["N/A"])
    frame["Date"] = pd.to_datetime(frame["Date"])
    frame = frame.sort_values("Date").set_index("Date")[assets].dropna()
    if (not frame.index.is_unique or frame.isna().any().any()
            or not (frame > 0).all().all()
            or frame.index.min() > np.datetime64(TRAIN_END)):
        raise ValueError(f"ECB audit failed for {assets}")
    returns = 100 * np.log(frame / frame.shift(1)).iloc[1:]
    return returns, {"sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
                     "assets": assets, "first": str(frame.index.min().date()),
                     "last": str(frame.index.max().date())}


def build_arrays(returns, assets):
    train_std = returns.loc[returns.index <= TRAIN_END].std(ddof=1)
    if train_std.isna().any() or (train_std <= 0).any():
        raise ValueError("Invalid training standard deviations")
    x, y, dates, symbols = [], [], [], []
    for symbol in assets:
        z = returns[symbol].to_numpy() / train_std[symbol]
        w = np.lib.stride_tricks.sliding_window_view(z, FEATURE_LOOKBACK)[:-1].copy()
        feat = np.stack([w, np.clip(w ** 2, 0, 100)], axis=-1).astype(np.float32)
        x.append(feat)
        y.append(z[FEATURE_LOOKBACK:].astype(np.float32))
        dates.extend(returns.index[FEATURE_LOOKBACK:])
        symbols.extend([symbol] * len(feat))
    metadata = pd.DataFrame({"date": dates, "asset": symbols})
    return (torch.from_numpy(np.concatenate(x)),
            torch.from_numpy(np.concatenate(y)), metadata, train_std)


def date_bootstrap_delta(frame, metric):
    """Block bootstrap of pooled-minus-MSC metric from per-date rows."""
    pivot = frame.pivot_table(index="date", columns="method", values=metric)
    delta = (pivot["pooled"] - pivot["msc"]).dropna()
    if delta.empty:
        return {"mean": np.nan, "ci95_low": np.nan, "ci95_high": np.nan}
    n = len(delta)
    rng = np.random.default_rng(99117)
    blocks = int(np.ceil(n / BLOCK))
    draws = np.empty(BOOTSTRAP)
    for b in range(BOOTSTRAP):
        starts = rng.integers(0, max(1, n - BLOCK + 1), size=blocks)
        ix = np.concatenate([np.arange(s, min(s + BLOCK, n)) for s in starts])[:n]
        draws[b] = delta.iloc[ix].mean()
    return {"mean": float(delta.mean()),
            "ci95_low": float(np.quantile(draws, 0.025)),
            "ci95_high": float(np.quantile(draws, 0.975))}


def date_bootstrap_D_delta(sub):
    """Bootstrap of D(pooled) - D(msc) using the same resampled dates."""
    piv = sub.pivot_table(index="date", columns=["method", "stratum"],
                          values="coverage")
    if piv.empty:
        return {"mean": np.nan, "ci95_low": np.nan, "ci95_high": np.nan}
    n = len(piv)
    rng = np.random.default_rng(44191)
    blocks = int(np.ceil(n / BLOCK))
    draws = np.empty(BOOTSTRAP)
    for b in range(BOOTSTRAP):
        starts = rng.integers(0, max(1, n - BLOCK + 1), size=blocks)
        ix = np.concatenate([np.arange(s, min(s + BLOCK, n)) for s in starts])[:n]
        smp = piv.iloc[ix]
        devs = {}
        for method in ("msc", "pooled"):
            vals = [smp[(method, g)].mean() for g in (0, 1)
                    if (method, g) in smp.columns]
            devs[method] = max(abs(v - 0.9) for v in vals) if vals else np.nan
        draws[b] = devs["pooled"] - devs["msc"]
    point = {}
    for method in ("msc", "pooled"):
        vals = [piv[(method, g)].mean() for g in (0, 1)
                if (method, g) in piv.columns]
        point[method] = max(abs(v - 0.9) for v in vals) if vals else np.nan
    return {"mean": float(point["pooled"] - point["msc"]),
            "ci95_low": float(np.nanquantile(draws, 0.025)),
            "ci95_high": float(np.nanquantile(draws, 0.975))}


def real_evaluation(group, limit_seeds=0, epochs=12):
    started = time.time()
    assets = CORE_ASSETS if group == "core" else FRESH_ASSETS
    returns, source = load_returns_for(assets)
    x, y, meta, train_std = build_arrays(returns, assets)
    seeds = REAL_SEEDS[:limit_seeds] if limit_seeds else REAL_SEEDS
    rows, fits = [], []
    for seed in seeds:
        model, _, val_loss = fit_crisis(x, y, meta, seed, epochs)
        fits.append({"seed": seed, "validation_nll": float(val_loss)})
        pred16 = predict(model, x, 16)
        pred64 = predict(model, x, 64)
        for asset in assets:
            ix = np.flatnonzero((meta.asset == asset).to_numpy())
            actual = y[ix].numpy() * train_std[asset]
            mu16 = pred16[0][ix] * train_std[asset]
            s16 = pred16[1][ix] * train_std[asset]
            mu64 = pred64[0][ix] * train_std[asset]
            s64 = pred64[1][ix] * train_std[asset]
            dates = meta.date.iloc[ix].to_numpy()
            keep = dates >= np.datetime64(REPLAY_START)
            actual, dates = actual[keep], dates[keep]
            mu16, s16, mu64, s64 = mu16[keep], s16[keep], mu64[keep], s64[keep]
            if len(actual) <= WINDOW:
                continue
            hm, hp, strata = stratified_halves(
                actual[None, :], mu64[None, :], s16[None, :], s64[None, :])
            hm, hp, strata = hm[0], hp[0], strata[0]
            for start, end, label in WINDOWS[group]:
                lo = int(np.searchsorted(dates, np.datetime64(start)))
                hi = int(np.searchsorted(dates, np.datetime64(end), side="right"))
                if hi <= lo + WINDOW:
                    continue
                for method, half in (("msc", hm), ("pooled", hp)):
                    sc, cov = score_cov(actual, mu64, half, lo, hi)
                    for d, g, s, c in zip(dates[lo:hi], strata[lo:hi], sc, cov):
                        rows.append({"date": d, "asset": asset, "seed": seed,
                                     "window": label, "stratum": int(g),
                                     "method": method, "score": float(s),
                                     "coverage": float(c)})
    detail = pd.DataFrame(rows)
    if detail.empty:
        raise ValueError("No real evaluation rows produced")
    detail["date"] = pd.to_datetime(detail["date"])
    detail.to_csv(OUT / f"real_detail_{group}.csv", index=False)
    summary = []
    for label in [w[2] for w in WINDOWS[group]]:
        sub = detail[detail.window == label]
        cmap = {}
        for method in ("msc", "pooled"):
            msub = sub[sub.method == method]
            cs, dev = coverage_deviation(msub.coverage.to_numpy(),
                                         msub.stratum.to_numpy())
            cmap[method] = (cs, dev)
            summary.append({"window": label, "method": method,
                            "coverage_stratum0": cs[0], "coverage_stratum1": cs[1],
                            "D": dev, "score": float(msub.score.mean())})
        # Bootstrap D: recompute from resampled dates within each method.
        for method in ("msc", "pooled"):
            msub = sub[sub.method == method]
            piv = msub.pivot_table(index="date", columns="stratum", values="coverage")
            n = len(piv)
            rng = np.random.default_rng(44191)
            draws = np.empty(BOOTSTRAP)
            blocks = int(np.ceil(n / BLOCK))
            for b in range(BOOTSTRAP):
                starts = rng.integers(0, max(1, n - BLOCK + 1), size=blocks)
                ix = np.concatenate([np.arange(s, min(s + BLOCK, n)) for s in starts])[:n]
                smp = piv.iloc[ix]
                vals = [smp[g].mean() for g in (0, 1) if g in smp.columns]
                draws[b] = max(abs(v - 0.9) for v in vals) if vals else np.nan
            stat = float(cmap[method][1])
            summary.append({"window": label, "method": method,
                            "metric": "D_bootstrap", "mean": stat,
                            "ci95_low": float(np.nanquantile(draws, 0.025)),
                            "ci95_high": float(np.nanquantile(draws, 0.975))})
        summary.append({"window": label, "metric": "Delta_D_pooled_minus_msc",
                        **date_bootstrap_D_delta(sub)})
        summary.append({"window": label, "metric": "Delta_score_pooled_minus_msc",
                        **date_bootstrap_delta(sub, "score")})
    frame = pd.DataFrame(summary)
    frame.to_csv(OUT / f"real_summary_{group}.csv", index=False)
    manifest = {"date": "2026-12-06", "protocol": "research/preregistered_addendum_v6.md",
                "group": group, "assets": assets, "seeds": list(seeds),
                "theta": THETA, "window": WINDOW, "train_end": TRAIN_END,
                "validation": [VAL_START, VAL_END], "replay_start": REPLAY_START,
                "windows": WINDOWS[group], "data": source, "fits": fits,
                "block_days": BLOCK, "bootstrap_reps": BOOTSTRAP,
                "wall_seconds": time.time() - started,
                "python": platform.python_version(), "torch": torch.__version__,
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT / f"run_manifest_{group}.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(frame.to_string(index=False), flush=True)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("sim", "core", "fresh", "all"), default="all")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--real-limit-seeds", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if args.mode in ("sim", "all"):
        simulation_confirmation(args.limit)
    if args.mode in ("core", "all"):
        real_evaluation("core", args.real_limit_seeds, args.epochs)
    if args.mode in ("fresh", "all"):
        real_evaluation("fresh", args.real_limit_seeds, args.epochs)


if __name__ == "__main__":
    main()
