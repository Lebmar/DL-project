"""One-shot confirmatory evaluation on the sealed ECB holdout.

Run only after the simulation protocol, code and all hyperparameters are frozen.
The holdout archive is downloaded to a separate path and never overwrites the
October 2026 cache used for exploration.
"""
from __future__ import annotations

import hashlib
import io
import json
import platform
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

from run_public_fx_pilot import (ALPHA, ASSETS, FEATURE_LOOKBACK, OUT as PILOT_OUT,
                                 Q90, URL, build_arrays, calibrate, fit, predict)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "public_fx_sealed_holdout"
ARCHIVE = ROOT / "data" / "public" / "ecb_reference_rates_sealed_20261205.zip"
SPLIT = "2026-10-09"
BLOCK = 20
BOOTSTRAP = 2000


def load_sealed_returns():
    if not ARCHIVE.exists():
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                        "--max-time", "120", URL, "-o", str(ARCHIVE)], check=True)
    with zipfile.ZipFile(ARCHIVE) as z:
        raw = z.read("eurofxref-hist.csv")
    frame = pd.read_csv(io.BytesIO(raw), na_values=["N/A"])
    frame["Date"] = pd.to_datetime(frame["Date"])
    frame = frame.sort_values("Date").set_index("Date")[ASSETS]
    if not frame.index.is_unique or frame.isna().any().any() or not (frame > 0).all().all():
        raise ValueError("ECB archive failed data audit")
    returns = 100 * np.log(frame / frame.shift(1))
    returns = returns.iloc[1:]
    meta = {"sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
            "first": str(frame.index.min().date()), "last": str(frame.index.max().date()),
            "rows": len(frame), "source_url": URL}
    return returns, meta


def rolling_half(score, sigma, window):
    half = np.full_like(score, np.nan)
    rank = int(np.ceil((window + 1) * (1 - ALPHA))) - 1
    for t in range(window, len(score)):
        half[t] = np.partition(score[t - window:t], rank)[rank] * sigma[t]
    return half


def interval_score(y, half):
    return 2 * half + (2 / ALPHA) * np.maximum(np.abs(y) - half, 0)


def crossed_context_half(y, mu_a, sigma_a, sigma_b, score_b, window):
    return rolling_half(score_b, sigma_a, window)


def date_block_bootstrap(values_by_date, reps=BOOTSTRAP, seed=99117):
    """values_by_date: DataFrame indexed by date, columns are assets/configs."""
    dates = values_by_date.index.to_numpy()
    n = len(dates)
    rng = np.random.default_rng(seed)
    draws = np.empty(reps)
    blocks = int(np.ceil(n / BLOCK))
    for b in range(reps):
        starts = rng.integers(0, max(1, n - BLOCK + 1), size=blocks)
        ix = np.concatenate([np.arange(s, min(s + BLOCK, n)) for s in starts])[:n]
        draws[b] = values_by_date.iloc[ix].to_numpy().mean()
    return float(values_by_date.to_numpy().mean()), float(np.quantile(draws, .025)), float(np.quantile(draws, .975))


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    returns, source = load_sealed_returns()
    holdout = returns.loc[returns.index > SPLIT]
    if holdout.empty:
        raise SystemExit("No post-2026-10-09 ECB observations available")
    # Training/validation features may include history up to the holdout start.
    x, y, metadata, train_std = build_arrays(returns)
    hold_meta = metadata[metadata.date > SPLIT].copy()
    if hold_meta.empty:
        raise SystemExit("No holdout rows in feature array")
    rows, fits, histories = [], [], []
    for seed in (731, 1731, 2731):
        model, history, val_loss = fit(x, y, metadata, seed, 12)
        histories.extend(history)
        preds = {}
        for context in (16, 64):
            mu, sigma = predict(model, x, context)
            preds[context] = (mu, sigma)
        for a in (16, 64):
            for b in (16, 64):
                for w in (32, 128):
                    mu_a, sigma_a = preds[a]
                    mu_b, sigma_b = preds[b]
                    score_b = np.abs(y.numpy() - mu_b) / np.maximum(sigma_b, 1e-9)
                    half = crossed_context_half(y.numpy(), mu_a, sigma_a, sigma_b,
                                                score_b, w)
                    for pos, i in enumerate(hold_meta.index):
                        if not np.isfinite(half[i]):
                            continue
                        rows.append({"date": hold_meta.iloc[pos].date,
                                     "asset": hold_meta.iloc[pos].asset,
                                     "seed": seed, "current": a, "archive": b,
                                     "window": w,
                                     "interval_score": interval_score(y.numpy()[i], half[i]),
                                     "coverage": float(abs(y.numpy()[i]) <= half[i]),
                                     "width": float(2 * half[i])})
        fits.append({"seed": seed, "validation_nll": float(val_loss),
                     "holdout_rows": int(len(hold_meta)) * 8})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "holdout_predictions.csv", index=False)
    pd.DataFrame(histories).to_csv(OUT / "training_history.csv", index=False)

    summary = []
    for metric in ("interval_score", "coverage", "width"):
        pivot = frame.groupby(["date", "current", "archive", "window"])[metric].mean().unstack(
            ["current", "archive", "window"])
        def effect(col_hi, col_lo, col2_hi, col2_lo):
            d1 = pivot[col_hi] - pivot[col_lo]
            d2 = pivot[col2_hi] - pivot[col2_lo]
            return d1 - d2
        interaction = effect((64, 64, 128), (64, 64, 32),
                             (16, 16, 128), (16, 16, 32))
        mean, lo, hi = date_block_bootstrap(interaction)
        summary.append({"metric": metric, "interaction_mean": mean,
                        "ci95_low": lo, "ci95_high": hi})
        for label, col in [("gru64_rolling128", (64, 64, 128)),
                           ("gru64_rolling32", (64, 64, 32)),
                           ("gru16_rolling128", (16, 16, 128)),
                           ("gru16_rolling32", (16, 16, 32))]:
            m, l, h = date_block_bootstrap(pivot[[col]])
            summary.append({"metric": metric, "series": label,
                            "mean": m, "ci95_low": l, "ci95_high": h})
    pd.DataFrame(summary).to_csv(OUT / "holdout_summary.csv", index=False)
    manifest = {"date": "2026-12-05", "protocol": "research/preregistered_protocol.md",
                "status": "one-shot confirmatory after protocol freeze",
                "python": platform.python_version(), "torch": torch.__version__,
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "data": source, "split": SPLIT,
                "holdout_first": str(holdout.index.min().date()),
                "holdout_last": str(holdout.index.max().date()),
                "holdout_observations": int(len(holdout)),
                "date_block_days": BLOCK, "bootstrap_reps": BOOTSTRAP,
                "fits": fits, "wall_seconds": time.time() - started,
                "limitations": ["four EUR crosses are not independent assets",
                                "checkpoints selected on 2019-2020 validation only",
                                "no event labels or true scales in real data",
                                "single sealed evaluation; do not retune on this segment"]}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
