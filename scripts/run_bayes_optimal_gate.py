"""Preregistered addendum v9: plug-in Bayes optimal gate (PBOG).

Implements the decision-theoretic gate of research/optimal_gate_theory.md
Theorem 2: fire the wider threshold iff a causal estimate of the realized
excess-miss fraction E[A_t | S_t] exceeds the theory-forced level 0.1.

Dev d0-d2 selects (signal, L, W, eps); confirmation d3-d5; real blind windows
use a fresh GRU trained through 2006. No rule is retuned after real results.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_public_fx_pilot import ALPHA, FEATURE_LOOKBACK, ProbabilisticGRU, nll, predict
from run_phase_aware_calibration import (
    ROOT, ARCHIVE, BLOCK, BOOTSTRAP, PHASES,
    rolling_quantiles, metrics_from_half, crossed_bootstrap,
    date_block_bootstrap, sim_files, load_sim, phase_bounds)
from run_cross_context_conformal import (
    CRISIS_ASSETS, REAL_SEEDS, TRAIN_END, VAL_START, VAL_END, REPLAY_START,
    CRISIS_A, CRISIS_B, NORMAL, CONTEXTS,
    load_crisis_returns, build_arrays_crisis, fit_crisis)

OUT = ROOT / "outputs" / "bayes_optimal_gate"
SIGNALS = ("miss16", "miss32", "miss64", "gap", "score")
L_GRID = (16, 32, 64)
W_GRID = (128, 256)
EPS_GRID = (0.0, 0.01)
LEVEL = 0.1  # forced by exact identity (1), never tuned


def excess_miss_fraction(r, h_s, h_l):
    """A = fraction of widened band [h_s,h_l] lying below residual r."""
    return np.clip((r - h_s) / np.maximum(h_l - h_s, 1e-12), 0.0, 1.0)


def signal_series(y, mu, s, h_short, h_long, name, L):
    """Causal signals computed from rolling128 residuals. Shape (n_paths,n_time)."""
    r = np.abs(y - mu) / np.maximum(s, 1e-9)
    miss = (r > np.quantile(r, 0.90)).astype(float)  # replaced below by causal miss
    # causal trailing miss rate of the interval whose half-width is h_short/s
    rs = np.abs(y - mu) / np.maximum(h_short, 1e-12)
    causal_miss = (rs > 1.0).astype(float)
    if name.startswith("miss"):
        W = int(name[4:])
        out = np.full_like(rs, np.nan)
        csum = np.concatenate([np.zeros((rs.shape[0], 1)), np.cumsum(causal_miss, axis=1)], axis=1)
        for t in range(W, rs.shape[1]):
            out[:, t] = (csum[:, t] - csum[:, t - W]) / W
        return out
    if name == "gap":
        return np.full_like(rs, np.nan)  # gap handled by caller (needs two scales)
    if name == "score":
        loss = 2 * h_short + 20 * np.abs(y - mu - np.clip(y - mu, -h_short, h_short))
        out = np.full_like(rs, np.nan)
        csum = np.concatenate([np.zeros((loss.shape[0], 1)), np.cumsum(loss, axis=1)], axis=1)
        for t in range(L, loss.shape[1]):
            out[:, t] = (csum[:, t] - csum[:, t - L]) / L
        return out
    raise ValueError(name)


def gap_signal(log_gap, L):
    out = np.full_like(log_gap, np.nan)
    csum = np.concatenate([np.zeros((log_gap.shape[0], 1)), np.cumsum(log_gap, axis=1)], axis=1)
    for t in range(L, log_gap.shape[1]):
        out[:, t] = (csum[:, t] - csum[:, t - L]) / L
    return out


def pbog_halves(y, mu, s, gap_raw, signal_name, L, W, eps):
    """Return gated half-widths and the gate, all predictable."""
    y = np.asarray(y, float)
    mu = np.broadcast_to(np.asarray(mu, float), y.shape)
    s = np.broadcast_to(np.asarray(s, float), y.shape)
    r = np.abs(y - mu) / np.maximum(s, 1e-9)
    q32 = rolling_quantiles(r, 32)
    q128 = rolling_quantiles(r, 128)
    h_s = s * q128
    h_l = s * q32
    # actual longer/shorter (rolling32 may be below rolling128)
    lo = np.minimum(h_s, h_l)
    hi = np.maximum(h_s, h_l)
    delta = hi - lo

    if signal_name == "gap":
        sig = gap_signal(gap_raw, L)
    else:
        sig = signal_series(y, mu, s, h_s, hi, signal_name, L)

    # causal conditional mean of A given signal above/below its trailing median
    A = excess_miss_fraction(np.abs(y - mu), lo, hi)
    n_path, n_time = y.shape
    ahat = np.full_like(sig, np.nan)
    gate = np.zeros_like(sig)
    for t in range(W + 1, n_time):
        s_t = sig[:, t]
        valid = np.isfinite(s_t)
        if not valid.any():
            continue
        hist_sig = sig[valid, t - W:t]
        hist_A = A[valid, t - W:t]
        ok = np.isfinite(hist_sig) & np.isfinite(hist_A)
        if ok.sum() < 10:
            continue
        med = np.nanmedian(hist_sig[ok])
        # estimate E[A | S above median] and E[A | S below median] from past only
        hi_m = ok & (hist_sig >= med)
        lo_m = ok & (hist_sig < med)
        a_hi = hist_A[hi_m].mean() if hi_m.any() else np.nan
        a_lo = hist_A[lo_m].mean() if lo_m.any() else np.nan
        est = np.where(s_t >= med, a_hi, a_lo)
        ahat[valid, t] = est
        gate[valid, t] = (est > LEVEL + eps).astype(float)
    # Protocol: base is ALWAYS fixed rolling128; the gate can only widen to the
    # wider of (rolling32, rolling128). It never narrows below the comparator.
    out = np.where(gate > 0, hi, h_s)
    return out, gate, ahat, h_s, hi


def sim_metrics(z, half, lo=None, hi_idx=None):
    y = z["y"]
    onset, end = z["onset"].astype(int), z["end"].astype(int)
    rows = {}
    for phase in PHASES:
        a, b = phase_bounds(onset, end, phase, y.shape[1])
        sc, cv, wd = metrics_from_half(y, half, a, b)
        rows[phase] = (float(np.nanmean(sc)), float(np.nanmean(cv)))
    return rows


def dev_mode():
    rows = []
    files = [p for p in sim_files() if int(p.stem.split("_")[0][1:]) <= 2
             and p.stem.split("_")[1] == "gru"]
    for path in files:
        d, k, seed, z = load_sim(path)
        y = z["y"]
        mu = np.zeros_like(y)
        s = z["issued_scale64"]
        gap = np.log(np.maximum(z["issued_scale64"], 1e-9)) - np.log(np.maximum(z["issued_scale16"], 1e-9))
        for sig in SIGNALS:
            for L in L_GRID:
                # For miss* signals L is ignored by signal_series (W embedded in name);
                # for score/gap L is the trailing length.
                for W in W_GRID:
                    for eps in EPS_GRID:
                        half, gate, ahat, lo, hi = pbog_halves(y, mu, s, gap, sig, L, W, eps)
                        m = sim_metrics(z, half)
                        base = sim_metrics(z, lo)  # fixed rolling-long comparator
                        for ph in PHASES:
                            rows.append({"signal": sig, "L": L, "W": W, "eps": eps,
                                         "phase": ph, "dataset": d, "seed": seed,
                                         "gain": base[ph][0] - m[ph][0],
                                         "fire_rate": float(np.nanmean(gate))})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "dev_grid.csv", index=False)
    agg = frame.groupby(["signal", "L", "W", "eps", "phase"]).gain.mean().unstack()
    agg["combined"] = agg.mean(axis=1)
    best = agg.sort_values("combined", ascending=False).iloc[0]
    idx = best.name
    selected = {"signal": idx[0], "L": int(idx[1]), "W": int(idx[2]),
                "eps": float(idx[3]), "level": LEVEL,
                "combined_gain": float(best["combined"]),
                "selection": "max combined gain on d0-d2 GRU",
                "grid": {"signals": list(SIGNALS), "L": list(L_GRID),
                         "W": list(W_GRID), "eps": list(EPS_GRID)},
                "dev_datasets": [0, 1, 2], "seeds": "all d0-d2 simulation seeds"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selected.json").write_text(json.dumps(selected, indent=2))
    print("SELECTED", json.dumps(selected, indent=2))
    print(agg.sort_values("combined", ascending=False).head(12).round(4).to_string())


def confirm_mode():
    state = json.loads((OUT / "selected.json").read_text())
    rows = []
    files = [p for p in sim_files() if int(p.stem.split("_")[0][1:]) >= 3
             and p.stem.split("_")[1] == "gru"]
    for path in files:
        d, k, seed, z = load_sim(path)
        y = z["y"]
        mu = np.zeros_like(y)
        s = z["issued_scale64"]
        gap = np.log(np.maximum(s, 1e-9)) - np.log(np.maximum(z["issued_scale16"], 1e-9))
        half, gate, ahat, lo, hi = pbog_halves(
            y, mu, s, gap, state["signal"], state["L"], state["W"], state["eps"])
        m = sim_metrics(z, half)
        base = sim_metrics(z, lo)
        for ph in PHASES:
            rows.append({"dataset": d, "seed": seed, "phase": ph,
                         "gain": base[ph][0] - m[ph][0],
                         "pbog_cov": m[ph][1], "base_cov": base[ph][1],
                         "fire_rate": float(np.nanmean(gate))})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "confirmation.csv", index=False)
    summary = []
    for ph in PHASES:
        arr = frame[frame.phase == ph].groupby("dataset").gain.apply(list).to_dict()
        pooled = [x for v in arr.values() for x in v]
        stat = crossed_bootstrap(pooled)
        per_ds = {int(d): float(np.mean(v)) for d, v in arr.items()}
        summary.append({"phase": ph, **stat, "per_dataset": per_ds,
                        "positive_datasets": sum(v > 0 for v in per_ds.values())})
    (OUT / "confirmation_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def real_mode(limit_assets=0, limit_seeds=0, epochs=12):
    state = json.loads((OUT / "selected.json").read_text())
    started = time.time()
    returns, source = load_crisis_returns()
    x, y, metadata, train_std = build_arrays_crisis(returns)
    seeds = REAL_SEEDS[:limit_seeds] if limit_seeds else REAL_SEEDS
    assets = CRISIS_ASSETS[:limit_assets] if limit_assets else CRISIS_ASSETS
    rows = []
    for seed in seeds:
        model, history, val_loss = fit_crisis(x, y, metadata, seed, epochs)
        preds = {c: predict(model, x, c) for c in CONTEXTS}
        for asset in assets:
            ix = np.flatnonzero((metadata.asset == asset).to_numpy())
            actual = y[ix].numpy() * train_std[asset]
            dates = metadata.date.iloc[ix].to_numpy()
            p16, p64 = preds[16], preds[64]
            mu16, s16 = p16[0][ix] * train_std[asset], p16[1][ix] * train_std[asset]
            mu64, s64 = p64[0][ix] * train_std[asset], p64[1][ix] * train_std[asset]
            keep = dates >= np.datetime64(REPLAY_START)
            actual, dates = actual[keep], dates[keep]
            mu16, s16, mu64, s64 = mu16[keep], s16[keep], mu64[keep], s64[keep]
            gap = np.log(np.maximum(s64, 1e-9)) - np.log(np.maximum(s16, 1e-9))
            r64 = np.abs(actual - mu64) / np.maximum(s64, 1e-9)
            q128 = rolling_quantiles(r64[None, :], 128)[0]
            base = s64 * q128
            half, gate, ahat, lo, hi = pbog_halves(
                actual[None, :], mu64[None, :], s64[None, :], gap[None, :],
                state["signal"], state["L"], state["W"], state["eps"])
            half, gate = half[0], gate[0]
            for start, end, label in (CRISIS_A, CRISIS_B, NORMAL):
                a = int(np.searchsorted(dates, np.datetime64(start)))
                b = int(np.searchsorted(dates, np.datetime64(end), side="right"))
                if b <= a:
                    continue
                for method, h in (("pbog", half), ("rolling128", base)):
                    hh = h[a:b]
                    yy = actual[a:b]
                    sc = 2 * hh + 20 * np.maximum(np.abs(yy) - hh, 0)
                    cv = (np.abs(yy) <= hh).astype(float)
                    for d, s_, c_ in zip(dates[a:b], sc, cv):
                        rows.append({"date": d, "asset": asset, "seed": seed,
                                     "window": label, "method": method,
                                     "score": float(s_), "coverage": float(c_)})
    detail = pd.DataFrame(rows)
    detail["date"] = pd.to_datetime(detail["date"])
    detail.to_csv(OUT / "real_detail.csv", index=False)
    summary = []
    for label in (CRISIS_A[2], CRISIS_B[2], NORMAL[2]):
        sub = detail[detail.window == label]
        pivot = sub.pivot_table(index="date", columns=["asset", "seed", "method"], values="score")
        pb = pivot.xs("pbog", level="method", axis=1).mean(axis=1)
        base = pivot.xs("rolling128", level="method", axis=1).mean(axis=1)
        delta = base - pb
        summary.append({"window": label, "metric": "gain_roll_minus_pbog",
                        **date_block_bootstrap(delta)})
    (OUT / "real_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("elapsed_s", round(time.time() - started, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("dev", "confirm", "real"), required=True)
    ap.add_argument("--limit-assets", type=int, default=0)
    ap.add_argument("--limit-seeds", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode == "dev":
        dev_mode()
    elif args.mode == "confirm":
        confirm_mode()
    else:
        real_mode(args.limit_assets, args.limit_seeds, args.epochs)


if __name__ == "__main__":
    main()
