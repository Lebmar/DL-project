"""POST-HOC DIAGNOSTIC (not preregistered, not used for any claim).

Question: on the real ECB windows, how much interval-score headroom exists
relative to the best *constant* multiplier on the same issued neural scale?
If no headroom exists, no memory-aware rule can help and the negative-result
theory is complete. If headroom exists, its predictability is measured with
strictly causal signals.

This script only writes to outputs/calibration_headroom_diagnostic/.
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

OUT = ROOT / "outputs" / "calibration_headroom_diagnostic"


def rolling_half(r, scale, window=128):
    """Causal rolling conformal half-width on normalised scores."""
    rank = int(np.ceil((window + 1) * (1 - ALPHA))) - 1
    q = np.full_like(r, np.nan)
    for t in range(window, len(r)):
        q[t] = np.partition(r[t - window:t], rank)[rank]
    return scale * q


def score_half(y, mu, h):
    return 2 * h + 20 * np.maximum(np.abs(y - mu) - h, 0)


def boot(values, seed=99117):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"mean": np.nan, "ci95_low": np.nan, "ci95_high": np.nan}
    n = len(v)
    rng = np.random.default_rng(seed)
    blocks = int(np.ceil(n / BLOCK))
    draws = np.empty(BOOTSTRAP)
    for b in range(BOOTSTRAP):
        starts = rng.integers(0, max(1, n - BLOCK + 1), size=blocks)
        ix = np.concatenate([np.arange(s, min(s + BLOCK, n)) for s in starts])[:n]
        draws[b] = v[ix].mean()
    return {"mean": float(v.mean()), "ci95_low": float(np.quantile(draws, 0.025)),
            "ci95_high": float(np.quantile(draws, 0.975))}


def main():
    started = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(ARCHIVE) as z:
        frame = pd.read_csv(io.BytesIO(z.read("eurofxref-hist.csv")), na_values=["N/A"])
    frame["Date"] = pd.to_datetime(frame["Date"])
    frame = frame.sort_values("Date").set_index("Date")[CRISIS_ASSETS].dropna()
    returns = 100 * np.log(frame / frame.shift(1)).iloc[1:]
    x, y, meta, train_std = build_arrays_crisis(returns)
    seeds = REAL_SEEDS[:args.seeds]

    rows, oracle_rows = [], []
    for seed in seeds:
        model, _, val_loss = fit_crisis(x, y, meta, seed, args.epochs)
        mu64, s64 = predict(model, x, 64)
        for asset in CRISIS_ASSETS:
            ix = np.flatnonzero((meta.asset == asset).to_numpy())
            actual = y[ix].numpy() * train_std[asset]
            mu = np.asarray(mu64)[ix] * train_std[asset]
            s = np.asarray(s64)[ix] * train_std[asset]
            dates = meta.date.iloc[ix].to_numpy()
            keep = dates >= np.datetime64(REPLAY_START)
            actual, mu, s, dates = actual[keep], mu[keep], s[keep], dates[keep]
            r = np.abs(actual - mu) / np.maximum(s, 1e-9)
            h128 = rolling_half(r, s, 128)
            h32 = rolling_half(r, s, 32)
            for start, end, label in (CRISIS_A, CRISIS_B, NORMAL):
                lo = int(np.searchsorted(dates, np.datetime64(start)))
                hi = int(np.searchsorted(dates, np.datetime64(end), side="right"))
                if hi <= lo + 128:
                    continue
                yy, mm = actual[lo:hi], mu[lo:hi]
                base = h128[lo:hi]
                # Diagnostic oracle: constant multiplier minimising score on
                # this window (in-sample, NOT deployable, NOT a rule).
                grid = np.arange(0.5, 1.51, 0.01)
                scores = [score_half(yy, mm, base * c).mean() for c in grid]
                c_star = float(grid[int(np.argmin(scores))])
                best = float(np.min(scores))
                oracle_rows.append({"seed": seed, "asset": asset, "window": label,
                                    "c_star": c_star,
                                    "score_rolling128": float(score_half(yy, mm, base).mean()),
                                    "score_oracle_const": best,
                                    "score_rolling32": float(score_half(yy, mm, h32[lo:hi]).mean()),
                                    "cover_rolling128": float(np.mean(np.abs(yy - mm) <= base)),
                                    "cover_oracle_const": float(np.mean(np.abs(yy - mm) <= base * c_star))})
                for c in (0.85, 0.90, 0.95, 1.0, 1.05, 1.10):
                    hh = base * c
                    rows.append({"seed": seed, "asset": asset, "window": label,
                                 "date": None, "multiplier": c,
                                 "score": float(score_half(yy, mm, hh).mean()),
                                 "coverage": float(np.mean(np.abs(yy - mm) <= hh))})

    detail = pd.DataFrame(rows)
    detail.to_csv(OUT / "multiplier_grid_by_asset_seed.csv", index=False)
    ora = pd.DataFrame(oracle_rows)
    ora.to_csv(OUT / "oracle_constant_by_asset_seed.csv", index=False)
    summary = []
    for label in (CRISIS_A[2], CRISIS_B[2], NORMAL[2]):
        sub = ora[ora.window == label]
        summary.append({"window": label, "metric": "score_rolling128",
                        **boot(sub.score_rolling128 - sub.score_oracle_const)})
        summary.append({"window": label, "metric": "median_c_star",
                        "mean": float(sub.c_star.median()), "ci95_low": np.nan,
                        "ci95_high": np.nan})
        summary.append({"window": label, "metric": "cover_rolling128",
                        "mean": float(sub.cover_rolling128.mean()),
                        "ci95_low": np.nan, "ci95_high": np.nan})
        summary.append({"window": label, "metric": "cover_oracle_const",
                        "mean": float(sub.cover_oracle_const.mean()),
                        "ci95_low": np.nan, "ci95_high": np.nan})
    frame = pd.DataFrame(summary)
    frame.to_csv(OUT / "headroom_summary.csv", index=False)
    manifest = {"date": "2026-12-06", "status": "POST-HOC DIAGNOSTIC — not preregistered",
                "protocol": "research/preregistered_addendum_v7.md (stopping rule applies)",
                "seeds": list(seeds), "epochs": args.epochs, "assets": CRISIS_ASSETS,
                "train_end": TRAIN_END, "validation": [VAL_START, VAL_END],
                "windows": [CRISIS_A[:2], CRISIS_B[:2], NORMAL[:2]],
                "data_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
                "wall_seconds": time.time() - started,
                "python": platform.python_version(), "torch": torch.__version__}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(frame.to_string(index=False), flush=True)
    print("\nPer-asset oracle multipliers:\n", ora.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
