"""Preregistered addendum v7: Conditional quantile conformal with neural-memory features.

CQR-NM learns two conditional quantile functions q_0.05(x), q_0.95(x) from
causal features derived from neural scales and past residuals, then applies a
split-conformal correction. This is a different algorithm class from v2-v6:
the interval is asymmetric and feature-dependent, not a scalar multiplier on a
single neural scale.

Modes:
  dev      select hyperparameters on simulation d0-d2 only
  confirm  frozen-model replication on d3-d5 with crossed bootstrap
  real     fresh GRU through 2006, blind crisis windows, date-block bootstrap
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

from run_public_fx_pilot import (ALPHA, FEATURE_LOOKBACK, URL,
                                 ProbabilisticGRU, nll, predict)
from run_phase_aware_calibration import (
    ROOT, ARCHIVE, BLOCK, BOOTSTRAP, PHASES,
    rolling_quantiles, metrics_from_half, crossed_bootstrap,
    date_block_bootstrap, sim_files, load_sim, phase_bounds)

from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

OUT = ROOT / "outputs" / "conditional_quantile_conformal"
QUANTILES = (0.05, 0.95)
LOOKBACK = 64
GRID_MAX_ITER = (60, 120)
GRID_LR = (0.05, 0.1)
GRID_LEAVES = (7, 15)
GRID_MIN_LEAF = (40, 80)
DEV_SEEDS = (1701, 1702, 1703)
CONFIRM_SEEDS = None  # all available seeds

CRISIS_ASSETS = ["USD", "JPY", "GBP", "CHF"]
REAL_SEEDS = (731, 1731, 2731)
TRAIN_END = "2006-12-31"
VAL_START = "2007-01-01"
VAL_END = "2007-12-31"
REPLAY_START = "2007-01-01"
CRISIS_A = ("2008-01-01", "2009-12-31", "crisis_2008_2009")
CRISIS_B = ("2020-01-01", "2020-12-31", "crisis_2020")
NORMAL = ("2010-01-01", "2019-12-31", "normal_2010_2019")


# ---------------------------------------------------------------------------
# Feature construction and CQR core
# ---------------------------------------------------------------------------
def rolling_mean_past(a, k):
    """Backward-looking mean at each t of the k observations before t."""
    out = np.full(a.shape, np.nan)
    n = a.shape[-1]
    for t in range(k, n):
        out[..., t] = np.nanmean(a[..., t - k:t], axis=-1)
    return out


def build_features(y, mu, s16, s64):
    """Return X with shape (..., n_time, 6). All features are causal."""
    y = np.asarray(y, dtype=float)
    mu = np.broadcast_to(np.asarray(mu, dtype=float), y.shape)
    s16 = np.broadcast_to(np.asarray(s16, dtype=float), y.shape)
    s64 = np.broadcast_to(np.asarray(s64, dtype=float), y.shape)
    eps = 1e-9
    gap = np.log(np.maximum(s64, eps)) - np.log(np.maximum(s16, eps))
    scale = np.log(np.maximum(s64, eps))
    resid = np.abs(y - mu) / np.maximum(s64, eps)
    # Causal rolling90 quantile of |y-mu|/s64 at each t.
    qroll = rolling_quantiles(resid, 128)
    miss = (np.abs(y - mu) > s64 * qroll).astype(float)
    r16 = rolling_mean_past(resid, 16)
    r64 = rolling_mean_past(resid, 64)
    m16 = rolling_mean_past(miss, 16)
    m64 = rolling_mean_past(miss, 64)
    loc = rolling_mean_past(y, 64)
    X = np.stack([gap, scale, r16, r64, m16, m64, loc], axis=-1)
    return X


def flatten_valid(X, y):
    mask = np.isfinite(X).all(axis=-1) & np.isfinite(y)
    return X[mask], y[mask]


def fit_quantile_models(X, y, params):
    models = []
    for q in QUANTILES:
        m = HistGradientBoostingRegressor(
            loss="quantile", quantile=q,
            max_iter=int(params["max_iter"]),
            learning_rate=float(params["learning_rate"]),
            max_leaf_nodes=int(params["max_leaf_nodes"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            max_bins=127, early_stopping=False, random_state=731)
        m.fit(X, y)
        models.append(m)
    return models


def conformity(models, X, y):
    lo = models[0].predict(X)
    hi = models[1].predict(X)
    # Swap if crossed (rare, but protects score computation).
    swap = lo > hi
    if swap.any():
        lo = np.where(swap, hi, lo)
        hi = np.where(swap, models[0].predict(X), hi)
    return np.maximum(np.maximum(lo - y, y - hi), 0.0)


def calibrate(models, X, y, alpha=ALPHA):
    e = conformity(models, X, y)
    r = min(len(e) - 1, int(np.ceil((len(e) + 1) * (1 - alpha))) - 1)
    return float(np.partition(e, max(0, r))[max(0, r)])


def cqr_intervals(models, c, X):
    """X may be 2-D (rows, features) or 3-D (paths, time, features).

    Returns lo, hi with the same leading shape as X; invalid rows are NaN.
    """
    X = np.asarray(X, dtype=float)
    lead = X.shape[:-1]
    flat = X.reshape(-1, X.shape[-1])
    valid = np.isfinite(flat).all(axis=-1)
    lo_f = np.full(len(flat), np.nan)
    hi_f = np.full(len(flat), np.nan)
    if valid.any():
        lo = models[0].predict(flat[valid]) - c
        hi = models[1].predict(flat[valid]) + c
        swap = lo > hi
        if swap.any():
            lo, hi = np.where(swap, hi, lo), np.where(swap, lo, hi)
        lo_f[valid], hi_f[valid] = lo, hi
    return lo_f.reshape(lead), hi_f.reshape(lead)


def interval_metrics(y, lo, hi):
    pen = np.maximum(np.maximum(lo - y, y - hi), 0.0)
    return (float(np.mean((hi - lo) + (2 / ALPHA) * pen)),
            float(np.mean((y >= lo) & (y <= hi))),
            float(np.mean(hi - lo)))


def param_grid():
    import os
    smoke = os.environ.get("CQR_SMOKE") == "1"
    its = (60,) if smoke else GRID_MAX_ITER
    lrs = (0.05,) if smoke else GRID_LR
    leaves = (7,) if smoke else GRID_LEAVES
    mins = (40,) if smoke else GRID_MIN_LEAF
    for it in its:
        for lr in lrs:
            for leaf in leaves:
                for ms in mins:
                    yield {"max_iter": it, "learning_rate": lr,
                           "max_leaf_nodes": leaf, "min_samples_leaf": ms}


# ---------------------------------------------------------------------------
# Simulation development
# ---------------------------------------------------------------------------
def _sim_records(files, seeds):
    """Yield (dataset, seed, X, y, control_y, onset, end) per file."""
    for path in files:
        dataset, kind, seed, z = load_sim(path)
        if kind != "gru" or (seeds and seed not in seeds):
            continue
        y = z["y"]
        mu = np.zeros_like(y)
        X = build_features(y, mu, z["issued_scale16"], z["issued_scale64"])
        yield dataset, seed, X, y, z


def development(limit=0):
    files = [p for p in sim_files()
             if int(p.stem.split("_")[0][1:]) <= 2]
    if limit:
        max_d = min(limit, 3) - 1
        files = [p for p in files
                 if int(p.stem.split("_")[0][1:]) <= max_d]
    records = list(_sim_records(files, DEV_SEEDS))
    datasets = sorted({r[0] for r in records})
    if len(datasets) < 2:
        raise ValueError("development needs at least two datasets for dataset-CV")
    # Leave-one-dataset-out CV over available dev datasets.
    folds = [(tuple(d for d in datasets if d != va), va) for va in datasets]
    results = []
    for params in param_grid():
        fold_scores, fold_covs = [], []
        for train_ds, va in folds:
            train_parts, cal_parts = [], []
            for d, seed, X, y, z in records:
                n = X.shape[0]
                split = int(n * 0.7)
                if d in train_ds:
                    train_parts.append((X[:split], y[:split]))
                    cal_parts.append((X[split:], y[split:]))
            Xt = np.concatenate([p[0] for p in train_parts])
            yt = np.concatenate([p[1] for p in train_parts])
            Xc = np.concatenate([p[0] for p in cal_parts])
            yc = np.concatenate([p[1] for p in cal_parts])
            Xt, yt = flatten_valid(Xt, yt)
            Xc, yc = flatten_valid(Xc, yc)
            models = fit_quantile_models(Xt, yt, params)
            c = calibrate(models, Xc, yc)
            scores, covs = [], []
            for d, seed, X, y, z in records:
                if d != va:
                    continue
                Xv, yv = flatten_valid(X, y)
                lo, hi = cqr_intervals(models, c, Xv)
                s, cv, _ = interval_metrics(yv, lo, hi)
                scores.append(s)
                covs.append(cv)
            fold_scores.append(float(np.mean(scores)))
            fold_covs.append(float(np.mean(covs)))
        results.append({**params,
                        "val_score": float(np.mean(fold_scores)),
                        "val_coverage": float(np.mean(fold_covs))})
    grid = pd.DataFrame(results)
    grid.to_csv(OUT / "dev_grid.csv", index=False)
    best = None
    for _, r in grid.iterrows():
        key = (float(r.val_score), abs(float(r.val_coverage) - 0.9))
        if best is None or key < best[0]:
            best = (key, r.to_dict())
    state = {k: best[1][k] for k in params}
    state.update({"val_score": float(best[1]["val_score"]),
                  "val_coverage": float(best[1]["val_coverage"]),
                  "selection": "d0-d2 GRU, 3 seeds, two-fold dataset CV",
                  "alpha": ALPHA})
    (OUT / "selected_hyperparameters.json").write_text(
        json.dumps(state, indent=2), encoding="utf-8")
    print(json.dumps(state, indent=2), flush=True)
    return state


def read_state():
    return json.loads((OUT / "selected_hyperparameters.json").read_text())


def fit_frozen(state, files):
    """Fit on d0-d2 with 70/30 path split for calibration."""
    train_parts, cal_parts = [], []
    for d, seed, X, y, z in _sim_records(files, DEV_SEEDS):
        n = X.shape[0]
        split = int(n * 0.7)
        cal_parts.append((X[split:], y[split:]))
        train_parts.append((X[:split], y[:split]))
    Xt = np.concatenate([p[0] for p in train_parts])
    yt = np.concatenate([p[1] for p in train_parts])
    Xc = np.concatenate([p[0] for p in cal_parts])
    yc = np.concatenate([p[1] for p in cal_parts])
    Xt, yt = flatten_valid(Xt, yt)
    Xc, yc = flatten_valid(Xc, yc)
    models = fit_quantile_models(Xt, yt, state)
    c = calibrate(models, Xc, yc)
    return models, c


# ---------------------------------------------------------------------------
# Simulation confirmation (frozen model)
# ---------------------------------------------------------------------------
def confirmation(state, limit=0):
    files = [p for p in sim_files() if int(p.stem.split("_")[0][1:]) >= 3]
    if limit:
        files = files[:limit]
    models, c = fit_frozen(state, [p for p in sim_files()
                                   if int(p.stem.split("_")[0][1:]) <= 2])
    improved, cov_cqr, cov_base = {}, {}, {}
    for path in files:
        dataset, kind, seed, z = load_sim(path)
        if kind != "gru":
            continue
        y = z["y"]
        mu = np.zeros_like(y)
        X = build_features(y, mu, z["issued_scale16"], z["issued_scale64"])
        lo, hi = cqr_intervals(models, c, X)
        qroll = rolling_quantiles(np.abs(y) / np.maximum(z["issued_scale64"], 1e-9), 128)
        hbase = z["issued_scale64"] * qroll
        # Control path uses its own scales; apply the same frozen CQR model.
        yc = z["y_control"]
        Xc = build_features(yc, np.zeros_like(yc),
                            z["control_scale16"], z["control_scale64"])
        loc, hic = cqr_intervals(models, c, Xc)
        qrollc = rolling_quantiles(np.abs(yc) / np.maximum(z["control_scale64"], 1e-9), 128)
        hbasec = z["control_scale64"] * qrollc
        onset, end = z["onset"].astype(int), z["end"].astype(int)
        for phase in PHASES:
            plo, phi = phase_bounds(onset, end, phase, y.shape[1])
            sc_c = metrics_asym(y, lo, hi, plo, phi)[0]
            cv_c = metrics_asym(y, lo, hi, plo, phi)[1]
            sc_b = metrics_from_half(y, hbase, plo, phi)[0]
            cv_b = metrics_from_half(y, hbase, plo, phi)[1]
            sc_ctrl_c = metrics_asym(yc, loc, hic, plo, phi)[0]
            sc_ctrl_b = metrics_from_half(yc, hbasec, plo, phi)[0]
            # Each metric array is per-path; average path pairs before bootstrap.
            delta = float(np.nanmean((sc_b - sc_ctrl_b) - (sc_c - sc_ctrl_c)))
            improved.setdefault((dataset, phase), []).append(delta)
            cov_cqr.setdefault((dataset, phase), []).append(float(np.nanmean(cv_c)))
            cov_base.setdefault((dataset, phase), []).append(float(np.nanmean(cv_b)))
    rows = []
    for (dataset, phase), arrays in improved.items():
        rows.append({"dataset": dataset, "phase": phase,
                     **crossed_bootstrap(arrays)})
    pooled = {}
    for (dataset, phase), arrays in improved.items():
        pooled.setdefault(phase, []).extend(arrays)
    for phase, arrays in pooled.items():
        rows.append({"dataset": "pooled", "phase": phase,
                     **crossed_bootstrap(arrays)})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "confirmation_paired_improvement.csv", index=False)
    cov_rows = []
    for (d, p), v in cov_cqr.items():
        cov_rows.append({"dataset": d, "phase": p,
                         "cqr_coverage": float(np.nanmean(v)),
                         "rolling128_coverage": float(np.nanmean(cov_base[(d, p)]))})
    pd.DataFrame(cov_rows).to_csv(OUT / "confirmation_coverage.csv", index=False)
    print(frame.to_string(index=False), flush=True)
    return frame


def metrics_asym(y, lo, hi, lo_ix, hi_ix):
    lo_ix = np.asarray(lo_ix)
    hi_ix = np.asarray(hi_ix)
    out = []
    for i in range(len(y)):
        a, b = int(lo_ix[i]), int(hi_ix[i])
        lo_i, hi_i = lo[i, a:b], hi[i, a:b]
        yy = y[i, a:b]
        pen = np.maximum(np.maximum(lo_i - yy, yy - hi_i), 0)
        out.append((float(np.mean((hi_i - lo_i) + (2 / ALPHA) * pen)),
                    float(np.mean((yy >= lo_i) & (yy <= hi_i))),
                    float(np.mean(hi_i - lo_i))))
    return tuple(np.asarray(x) for x in zip(*out))


# ---------------------------------------------------------------------------
# Real data: fresh GRU trained through 2006
# ---------------------------------------------------------------------------
def load_crisis_returns():
    with zipfile.ZipFile(ARCHIVE) as z:
        raw = z.read("eurofxref-hist.csv")
    frame = pd.read_csv(io.BytesIO(raw), na_values=["N/A"])
    frame["Date"] = pd.to_datetime(frame["Date"])
    frame = frame.sort_values("Date").set_index("Date")[CRISIS_ASSETS]
    if (not frame.index.is_unique or frame.isna().any().any()
            or not (frame > 0).all().all()
            or frame.index.min() > np.datetime64("2006-01-01")):
        raise ValueError("Crisis data failed audit")
    returns = 100 * np.log(frame / frame.shift(1)).iloc[1:]
    meta = {"sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
            "first": str(frame.index.min().date()),
            "last": str(frame.index.max().date()),
            "source_url": URL}
    return returns, meta


def build_arrays_crisis(returns, train_end=TRAIN_END):
    train_std = returns.loc[returns.index <= train_end].std(ddof=1)
    x, y, dates, symbols = [], [], [], []
    for symbol in CRISIS_ASSETS:
        std = returns[symbol].to_numpy() / train_std[symbol]
        windows = np.lib.stride_tricks.sliding_window_view(
            std, FEATURE_LOOKBACK)[:-1].copy()
        features = np.stack([windows, np.clip(windows ** 2, 0, 100)], axis=-1)
        x.append(features.astype(np.float32))
        y.append(std[FEATURE_LOOKBACK:].astype(np.float32))
        dates.extend(returns.index[FEATURE_LOOKBACK:])
        symbols.extend([symbol] * len(features))
    metadata = pd.DataFrame({"date": dates, "asset": symbols})
    return (torch.from_numpy(np.concatenate(x)),
            torch.from_numpy(np.concatenate(y)), metadata, train_std)


def fit_crisis(x, y, metadata, seed, epochs=12):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train = np.flatnonzero((metadata.date <= TRAIN_END).to_numpy())
    val = np.flatnonzero(((metadata.date >= VAL_START)
                          & (metadata.date <= VAL_END)).to_numpy())
    if len(train) == 0 or len(val) == 0:
        raise ValueError("Invalid crisis split")
    model = ProbabilisticGRU()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    best, best_val = None, float("inf")
    for _ in range(epochs):
        model.train()
        order = rng.permutation(train)
        for start in range(0, len(order), 256):
            ix = order[start:start + 256]
            context = int(rng.choice((16, 64)))
            loss = nll(model, x[ix], y[ix], context)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
        model.eval()
        with torch.no_grad():
            terms = []
            for context in (16, 64):
                for start in range(0, len(val), 512):
                    ix = val[start:start + 512]
                    terms.append((len(ix), nll(model, x[ix], y[ix], context).item()))
            val_loss = sum(n * l for n, l in terms) / len(val)
        if val_loss < best_val:
            best_val = val_loss
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best)
    return model, float(best_val)


def real_evaluation(state, limit_assets=0, limit_seeds=0, epochs=12):
    started = time.time()
    returns, source = load_crisis_returns()
    x, y, metadata, train_std = build_arrays_crisis(returns)
    seeds = REAL_SEEDS[:limit_seeds] if limit_seeds else REAL_SEEDS
    assets = CRISIS_ASSETS[:limit_assets] if limit_assets else CRISIS_ASSETS
    rows, fits = [], []
    for seed in seeds:
        model, val_loss = fit_crisis(x, y, metadata, seed, epochs)
        fits.append({"seed": seed, "validation_nll": val_loss})
        mu16, s16 = predict(model, x, 16)
        mu64, s64 = predict(model, x, 64)
        for asset in assets:
            ix = np.flatnonzero((metadata.asset == asset).to_numpy())
            actual = y[ix].numpy() * train_std[asset]
            dates = metadata.date.iloc[ix].to_numpy()
            mu16a = mu16[ix] * train_std[asset]
            s16a = s16[ix] * train_std[asset]
            mu64a = mu64[ix] * train_std[asset]
            s64a = s64[ix] * train_std[asset]
            keep = dates >= np.datetime64(REPLAY_START)
            actual, dates = actual[keep], dates[keep]
            mu16a, s16a = mu16a[keep], s16a[keep]
            mu64a, s64a = mu64a[keep], s64a[keep]
            X = build_features(actual[None, :], mu64a[None, :],
                               s16a[None, :], s64a[None, :])
            # CQR fit on 2007 only; no crisis observation enters fit/calibration.
            fit_mask = (dates >= np.datetime64("2007-01-01")) & (dates <= np.datetime64("2007-12-31"))
            Xf, yf = X[0][fit_mask], actual[fit_mask]
            Xf, yf = flatten_valid(Xf, yf)
            if len(yf) < 60:
                continue
            split = int(0.7 * len(yf))
            models = fit_quantile_models(Xf[:split], yf[:split], state)
            c = calibrate(models, Xf[split:], yf[split:])
            lo, hi = cqr_intervals(models, c, X[0])
            qroll = rolling_quantiles((np.abs(actual - mu64a) / np.maximum(s64a, 1e-9))[None, :], 128)[0]
            hbase = s64a * qroll
            for start, end, label in (CRISIS_A, CRISIS_B, NORMAL):
                a = int(np.searchsorted(dates, np.datetime64(start)))
                b = int(np.searchsorted(dates, np.datetime64(end), side="right"))
                if b <= a:
                    continue
                for method in ("cqr_nm", "rolling128"):
                    if method == "cqr_nm":
                        lsub, hsub = lo[a:b], hi[a:b]
                        sc = (hsub - lsub) + (2 / ALPHA) * np.maximum(
                            np.maximum(lsub - actual[a:b], actual[a:b] - hsub), 0)
                        cv = ((actual[a:b] >= lsub) & (actual[a:b] <= hsub)).astype(float)
                        wd = hsub - lsub
                    else:
                        h = hbase[a:b]
                        sc = 2 * h + 20 * np.maximum(np.abs(actual[a:b]) - h, 0)
                        cv = (np.abs(actual[a:b]) <= h).astype(float)
                        wd = 2 * h
                    for d, s, v, w in zip(dates[a:b], sc, cv, wd):
                        rows.append({"date": d, "asset": asset, "seed": seed,
                                     "window": label, "method": method,
                                     "interval_score": float(s), "coverage": float(v),
                                     "width": float(w)})
    detail = pd.DataFrame(rows)
    detail["date"] = pd.to_datetime(detail["date"])
    detail.to_csv(OUT / "real_detail.csv", index=False)
    summary = []
    for label in (CRISIS_A[2], CRISIS_B[2], NORMAL[2]):
        sub = detail[detail.window == label]
        piv = sub.pivot_table(index="date", columns=["asset", "seed", "method"],
                              values="interval_score")
        cqr = piv.xs("cqr_nm", level="method", axis=1).mean(axis=1)
        roll = piv.xs("rolling128", level="method", axis=1).mean(axis=1)
        summary.append({"window": label, "metric": "delta_roll_minus_cqr",
                        **date_block_bootstrap(roll - cqr)})
        for method in ("cqr_nm", "rolling128"):
            val = piv.xs(method, level="method", axis=1).mean(axis=1)
            summary.append({"window": label, "metric": f"{method}_score",
                            **date_block_bootstrap(val)})
        cp = sub.pivot_table(index="date", columns=["asset", "seed", "method"],
                             values="coverage")
        for method in ("cqr_nm", "rolling128"):
            val = cp.xs(method, level="method", axis=1).mean(axis=1)
            summary.append({"window": label, "metric": f"{method}_coverage",
                            **date_block_bootstrap(val)})
    frame = pd.DataFrame(summary)
    frame.to_csv(OUT / "real_summary.csv", index=False)
    manifest = {
        "date": "2026-12-06",
        "protocol": "research/preregistered_addendum_v7.md",
        "hyperparameters": state,
        "train_end": TRAIN_END, "validation": [VAL_START, VAL_END],
        "cqr_fit_year": "2007",
        "windows": {"crisis_A": CRISIS_A[:2], "crisis_B": CRISIS_B[:2],
                    "normal": NORMAL[:2]},
        "assets": assets, "seeds": list(seeds), "epochs": epochs,
        "data": source,
        "bootstrap": {"block_days": BLOCK, "reps": BOOTSTRAP},
        "fits": fits, "wall_seconds": time.time() - started,
        "python": platform.python_version(), "torch": torch.__version__,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "limitations": ["fresh checkpoint trained through 2006",
                        "windows opened in v5/v6 for other methods",
                        "CQR marginal coverage guarantee is inherited, not new",
                        "EUR crosses are correlated"],
    }
    (OUT / "run_manifest_real.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(frame.to_string(index=False), flush=True)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("dev", "confirm", "real", "all"), default="all")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--real-limit-assets", type=int, default=0)
    parser.add_argument("--real-limit-seeds", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if args.mode in ("dev", "all"):
        development(args.limit)
    if args.mode in ("confirm", "all"):
        confirmation(read_state(), args.limit)
    if args.mode in ("real", "all"):
        real_evaluation(read_state(), args.real_limit_assets,
                        args.real_limit_seeds, args.epochs)


if __name__ == "__main__":
    main()
