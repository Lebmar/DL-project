"""Preregistered addendum v5: Cross-Context Hedge Conformal (CCHC).

This script implements a predictable online ensemble of conformal experts.
It never uses future observations in the ensemble weights. Simulation
development is on d0-d2, replication on d3-d5, and the real-data evaluation
uses two crisis windows with a fresh GRU trained only through 2006.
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
    ROOT, Q90, ARCHIVE, BLOCK, BOOTSTRAP, PHASES,
    rolling_quantiles, metrics_from_half, crossed_bootstrap,
    date_block_bootstrap, sim_files, load_sim, phase_bounds)

OUT = ROOT / "outputs" / "cross_context_conformal"
ETA_GRID = (0.01, 0.05)
HALFLIFE_GRID = (64, 256)
WINDOWS = (32, 128)
CONTEXTS = (16, 64)
EXPERTS = tuple((a, w) for a in CONTEXTS for w in WINDOWS)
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
# Core algorithm
# ---------------------------------------------------------------------------
def expert_halves(y, mu, scale):
    """Return dict[(context, window)] -> half-width array, shape y.shape."""
    mu = np.broadcast_to(mu, y.shape)
    scale = np.broadcast_to(scale, y.shape)
    r = np.abs(y - mu) / np.maximum(scale, 1e-9)
    quantiles = {w: rolling_quantiles(r, w) for w in WINDOWS}
    out = {}
    for a in CONTEXTS:
        for w in WINDOWS:
            out[(a, w)] = scale * quantiles[w]
    return out


def interval_loss(y, mu, half):
    return 2 * half + (2 / ALPHA) * np.maximum(np.abs(y - mu) - half, 0)


def hedge_ensemble(y, mu, halves, eta, halflife):
    """Predictable exponential-weights ensemble of conformal experts.

    `halves` maps expert -> array shaped (n_paths, n_time) or (1, n_time).
    Weights at time t use only losses strictly before t.
    """
    y = np.asarray(y, dtype=float)
    mu = np.broadcast_to(np.asarray(mu, dtype=float), y.shape)
    stack = np.stack([np.broadcast_to(np.asarray(halves[e], dtype=float), y.shape)
                      for e in EXPERTS], axis=-1)
    losses = 2 * stack + (2 / ALPHA) * np.maximum(
        np.abs(y[..., None] - mu[..., None]) - stack, 0)
    rho = 2.0 ** (-1.0 / float(halflife))
    n_time = y.shape[1]
    first = max(WINDOWS)
    discounted = np.zeros(stack.shape)
    for t in range(first + 1, n_time):
        discounted[:, t, :] = rho * discounted[:, t - 1, :] + losses[:, t - 1, :]
    logits = -eta * discounted
    logits -= logits.max(axis=-1, keepdims=True)
    weights = np.exp(logits)
    weights /= weights.sum(axis=-1, keepdims=True)
    ens = (weights * stack).sum(axis=-1)
    ens[:, :first] = np.nan
    weights[:, :first, :] = np.nan
    return ens, weights


def flat_metrics(y, half, lo, hi):
    h = half[lo:hi]
    yy = y[lo:hi]
    return (float(np.mean(2 * h + 20 * np.maximum(np.abs(yy) - h, 0))),
            float(np.mean(np.abs(yy) <= h)),
            float(np.mean(2 * h)))


def sim_bundle(z, eta, halflife, include_fixed=True):
    y, yc = z["y"], z["y_control"]
    s16, s64 = z["issued_scale16"], z["issued_scale64"]
    c16, c64 = z["control_scale16"], z["control_scale64"]
    mu = np.zeros_like(y)
    muc = np.zeros_like(yc)
    he = expert_halves(y, mu, s64)
    hc = expert_halves(yc, muc, c64)
    out = {}
    for e in eta_grid(eta):
        for h in halflife_grid(halflife):
            ens, _ = hedge_ensemble(y, mu, he, e, h)
            ensc, _ = hedge_ensemble(yc, muc, hc, e, h)
            out[(e, h)] = (ens, ensc)
    if include_fixed:
        out["rolling128"] = (he[(64, 128)], hc[(64, 128)])
        out["rolling32"] = (he[(64, 32)], hc[(64, 32)])
    return out


def eta_grid(value):
    return ETA_GRID if value is None else (value,)


def halflife_grid(value):
    return HALFLIFE_GRID if value is None else (value,)


# ---------------------------------------------------------------------------
# Simulation development and replication
# ---------------------------------------------------------------------------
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
        bundle = sim_bundle(z, None, None)
        for eta in ETA_GRID:
            for hl in HALFLIFE_GRID:
                h, hc = bundle[(eta, hl)]
                for phase in PHASES:
                    lo, hi = phase_bounds(onset, end, phase, z["y"].shape[1])
                    em = metrics_from_half(z["y"], h, lo, hi)
                    cm = metrics_from_half(z["y_control"], hc, lo, hi)
                    accum.setdefault((eta, hl, dataset, phase), []).append(
                        (em[0] - cm[0], em[1]))
    rows = []
    for (eta, hl, dataset, phase), vals in accum.items():
        score = np.concatenate([v[0] for v in vals])
        cov = np.concatenate([v[1] for v in vals])
        rows.append({"eta": eta, "halflife": hl, "dataset": dataset,
                     "phase": phase,
                     "adjusted_score": float(np.nanmean(score)),
                     "event_coverage": float(np.nanmean(cov))})
    grid = pd.DataFrame(rows)
    grid.to_csv(OUT / "dev_grid.csv", index=False)
    obj = grid.groupby(["eta", "halflife"]).agg(
        score=("adjusted_score", "mean"),
        coverage=("event_coverage", "mean")).reset_index()
    best = None
    for _, r in obj.iterrows():
        key = (float(r.score), abs(float(r.coverage) - 0.9),
               float(r.eta), float(r.halflife))
        if best is None or key < best[0]:
            best = (key, r.to_dict())
    chosen = best[1]
    state = {"eta": float(chosen["eta"]),
             "halflife": float(chosen["halflife"]),
             "objective_score": float(chosen["score"]),
             "event_coverage": float(chosen["coverage"]),
             "selection": "d0-d2 GRU, entry32+recovery64, event-minus-control adjusted score"}
    (OUT / "selected_hyperparameters.json").write_text(
        json.dumps(state, indent=2), encoding="utf-8")
    print(json.dumps(state, indent=2), flush=True)
    return state


def read_state():
    return json.loads((OUT / "selected_hyperparameters.json").read_text())


def confirmation(state, limit=0):
    files = [p for p in sim_files() if int(p.stem.split("_")[0][1:]) >= 3]
    if limit:
        files = files[:limit]
    improved, coverage = {}, {}
    for path in files:
        dataset, kind, _, z = load_sim(path)
        onset, end = z["onset"].astype(int), z["end"].astype(int)
        bundle = sim_bundle(z, state["eta"], state["halflife"])
        h, hc = bundle[(state["eta"], state["halflife"])]
        hb, hbc = bundle["rolling128"]
        per = []
        for phase in PHASES:
            lo, hi = phase_bounds(onset, end, phase, z["y"].shape[1])
            em = metrics_from_half(z["y"], h, lo, hi)[0]
            cm = metrics_from_half(z["y_control"], hc, lo, hi)[0]
            bm = metrics_from_half(z["y"], hb, lo, hi)[0]
            bmc = metrics_from_half(z["y_control"], hbc, lo, hi)[0]
            delta = (bm - bmc) - (em - cm)
            improved.setdefault((dataset, kind, phase), []).append(delta)
            coverage.setdefault((dataset, kind, phase), []).append(
                metrics_from_half(z["y"], h, lo, hi)[1])
            per.append(delta)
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
    pd.DataFrame([{"dataset": d, "architecture": k, "phase": p,
                   "cchc_coverage": float(np.nanmean(np.concatenate(v)))}
                  for (d, k, p), v in coverage.items()]).to_csv(
        OUT / "confirmation_coverage.csv", index=False)
    print(frame.to_string(index=False), flush=True)
    return frame


# ---------------------------------------------------------------------------
# Real data: fresh GRU with pre-2008 training only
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
        raise ValueError("Crisis-window ECB data failed audit")
    returns = 100 * np.log(frame / frame.shift(1)).iloc[1:]
    meta = {"sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
            "first": str(frame.index.min().date()),
            "last": str(frame.index.max().date()),
            "rows": len(frame), "source_url": URL}
    return returns, meta


def build_arrays_crisis(returns, train_end=TRAIN_END):
    train_std = returns.loc[returns.index <= train_end].std(ddof=1)
    x, y, dates, symbols = [], [], [], []
    for symbol in CRISIS_ASSETS:
        standardized = returns[symbol].to_numpy() / train_std[symbol]
        windows = np.lib.stride_tricks.sliding_window_view(
            standardized, FEATURE_LOOKBACK)[:-1].copy()
        features = np.stack([windows, np.clip(windows ** 2, 0, 100)], axis=-1)
        x.append(features.astype(np.float32))
        y.append(standardized[FEATURE_LOOKBACK:].astype(np.float32))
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
        raise ValueError("Invalid crisis train/validation split")
    model = ProbabilisticGRU()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best, best_val = None, float("inf")
    history = []
    for _ in range(epochs):
        model.train()
        order = rng.permutation(train)
        for start in range(0, len(order), 256):
            ix = order[start:start + 256]
            context = int(rng.choice(CONTEXTS))
            loss = nll(model, x[ix], y[ix], context)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            terms = []
            for context in CONTEXTS:
                for start in range(0, len(val), 512):
                    ix = val[start:start + 512]
                    terms.append((len(ix), nll(model, x[ix], y[ix], context).item()))
            val_loss = sum(n * l for n, l in terms) / len(val)
        history.append({"seed": seed, "val_nll": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best)
    return model, history, float(best_val)


def real_evaluation(state, limit_assets=0, limit_seeds=0, epochs=12):
    started = time.time()
    returns, source = load_crisis_returns()
    x, y, metadata, train_std = build_arrays_crisis(returns)
    seeds = REAL_SEEDS[:limit_seeds] if limit_seeds else REAL_SEEDS
    assets = CRISIS_ASSETS[:limit_assets] if limit_assets else CRISIS_ASSETS
    rows, fits = [], []
    for seed in seeds:
        model, history, val_loss = fit_crisis(x, y, metadata, seed, epochs)
        fits.append({"seed": seed, "validation_nll": val_loss, "epochs": epochs})
        preds = {}
        for context in CONTEXTS:
            mu, sigma = predict(model, x, context)
            preds[context] = (mu, sigma)
        for asset in assets:
            ix = np.flatnonzero((metadata.asset == asset).to_numpy())
            actual = y[ix].numpy() * train_std[asset]
            dates = metadata.date.iloc[ix].to_numpy()
            mu16 = preds[16][0][ix] * train_std[asset]
            s16 = preds[16][1][ix] * train_std[asset]
            mu64 = preds[64][0][ix] * train_std[asset]
            s64 = preds[64][1][ix] * train_std[asset]
            keep = dates >= np.datetime64(REPLAY_START)
            actual, dates = actual[keep], dates[keep]
            mu16, s16 = mu16[keep], s16[keep]
            mu64, s64 = mu64[keep], s64[keep]
            # Build expert half-widths for each context; pooled expert set is the
            # union of the two context-specific rolling conformal intervals.
            r16 = np.abs(actual - mu16) / np.maximum(s16, 1e-9)
            r64 = np.abs(actual - mu64) / np.maximum(s64, 1e-9)
            q16 = {w: rolling_quantiles(r16[None, :], w)[0] for w in WINDOWS}
            q64 = {w: rolling_quantiles(r64[None, :], w)[0] for w in WINDOWS}
            halves = np.stack([s16 * q16[32], s16 * q16[128],
                               s64 * q64[32], s64 * q64[128]], axis=-1)[None, :, :]
            yy, m16n, m64n = actual[None, :], mu16[None, :], mu64[None, :]
            losses = np.empty_like(halves)
            for j, (mc, sc) in enumerate([(m16n, s16[None, :]), (m16n, s16[None, :]),
                                          (m64n, s64[None, :]), (m64n, s64[None, :])]):
                losses[:, :, j] = interval_loss(yy, mc, halves[:, :, j])
            rho = 2.0 ** (-1.0 / float(state["halflife"]))
            discounted = np.zeros_like(halves)
            first = max(WINDOWS)
            for t in range(first + 1, len(actual)):
                discounted[:, t, :] = (rho * discounted[:, t - 1, :]
                                       + losses[:, t - 1, :])
            logits = -state["eta"] * discounted
            logits -= logits.max(axis=-1, keepdims=True)
            weights = np.exp(logits)
            weights /= weights.sum(axis=-1, keepdims=True)
            ens = (weights * halves).sum(axis=-1)[0]
            ens[:max(WINDOWS)] = np.nan
            rolling128 = s64 * q64[128]
            for start, end, label in (CRISIS_A, CRISIS_B, NORMAL):
                lo = int(np.searchsorted(dates, np.datetime64(start)))
                hi = int(np.searchsorted(dates, np.datetime64(end), side="right"))
                if hi <= lo:
                    continue
                for method, half in (("cchc", ens), ("rolling128", rolling128),
                                     ("rolling32", s64 * q64[32])):
                    h = half[lo:hi]
                    yy = actual[lo:hi]
                    scores = 2 * h + 20 * np.maximum(np.abs(yy) - h, 0)
                    covers = (np.abs(yy) <= h).astype(float)
                    widths = 2 * h
                    for d, sc, cv, wd in zip(dates[lo:hi], scores, covers, widths):
                        rows.append({"date": d, "asset": asset, "seed": seed,
                                     "window": label, "method": method,
                                     "interval_score": float(sc),
                                     "coverage": float(cv),
                                     "width": float(wd)})
    detail = pd.DataFrame(rows)
    detail["date"] = pd.to_datetime(detail["date"])
    detail.to_csv(OUT / "real_detail.csv", index=False)
    summary = []
    for label in (CRISIS_A[2], CRISIS_B[2], NORMAL[2]):
        sub = detail[detail.window == label]
        pivot = sub.pivot_table(index="date", columns=["asset", "seed", "method"],
                                values="interval_score")
        cchc = pivot.xs("cchc", level="method", axis=1).mean(axis=1)
        roll = pivot.xs("rolling128", level="method", axis=1).mean(axis=1)
        delta = roll - cchc
        stats = date_block_bootstrap(delta)
        summary.append({"window": label, "metric": "delta_score_roll_minus_cchc",
                        **stats})
        for method in ("cchc", "rolling128", "rolling32"):
            val = pivot.xs(method, level="method", axis=1).mean(axis=1)
            summary.append({"window": label, "metric": f"{method}_score",
                            **date_block_bootstrap(val)})
        covp = sub.pivot_table(index="date", columns=["asset", "seed", "method"],
                               values="coverage")
        for method in ("cchc", "rolling128", "rolling32"):
            val = covp.xs(method, level="method", axis=1).mean(axis=1)
            summary.append({"window": label, "metric": f"{method}_coverage",
                            **date_block_bootstrap(val)})
    frame = pd.DataFrame(summary)
    frame.to_csv(OUT / "real_summary.csv", index=False)
    manifest = {
        "date": "2026-12-06",
        "protocol": "research/preregistered_addendum_v5.md",
        "hyperparameters": state,
        "train_end": TRAIN_END, "validation": [VAL_START, VAL_END],
        "replay_start": REPLAY_START,
        "windows": {"crisis_A": CRISIS_A[:2], "crisis_B": CRISIS_B[:2],
                    "normal": NORMAL[:2]},
        "assets": assets, "seeds": list(seeds), "epochs": epochs,
        "data": source, "bootstrap": {"block_days": BLOCK, "reps": BOOTSTRAP},
        "fits": fits, "wall_seconds": time.time() - started,
        "python": platform.python_version(), "torch": torch.__version__,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "limitations": ["fresh checkpoint trained through 2006 to avoid crisis leakage",
                        "EUR crosses are correlated",
                        "no regime labels or executable prices",
                        "no marginal coverage guarantee claimed for the predictable mixture"],
    }
    (OUT / "run_manifest_real.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(frame.to_string(index=False), flush=True)
    print(json.dumps({"wall_seconds": manifest["wall_seconds"]}, indent=2), flush=True)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("dev", "confirm", "real", "all"),
                        default="all")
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
