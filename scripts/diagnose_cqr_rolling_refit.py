"""POST-HOC DIAGNOSTIC ONLY — not part of the preregistered v7 criterion.

The v7 preregistration deployed a single 2007-fitted CQR model on 2008-2020.
That is an unfair online deployment: by 2020 the model is 13 years stale.
This diagnostic asks whether CQR-NM with expanding-window yearly refitting
(the natural online deployment) behaves differently. It cannot be used as
evidence for an A+ claim; it only explains the v7 failure mechanism.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import run_conditional_quantile_conformal as m
from run_phase_aware_calibration import date_block_bootstrap
from run_public_fx_pilot import ALPHA

OUT = m.OUT
YEARS = list(range(2008, 2021))
WINDOWS = {
    "crisis_2008_2009": ("2008-01-01", "2009-12-31"),
    "crisis_2020": ("2020-01-01", "2020-12-31"),
    "normal_2010_2019": ("2010-01-01", "2019-12-31"),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    state = m.read_state()
    returns, source = m.load_crisis_returns()
    x, y, metadata, train_std = m.build_arrays_crisis(returns)
    torch.set_num_threads(4)
    rows = []
    for seed in m.REAL_SEEDS:
        model, _ = m.fit_crisis(x, y, metadata, seed, epochs=12)
        mu16, s16 = m.predict(model, x, 16)
        mu64, s64 = m.predict(model, x, 64)
        for asset in m.CRISIS_ASSETS:
            ix = np.flatnonzero((metadata.asset == asset).to_numpy())
            actual = y[ix].numpy() * train_std[asset]
            dates = metadata.date.iloc[ix].to_numpy()
            mu16a, s16a = mu16[ix] * train_std[asset], s16[ix] * train_std[asset]
            mu64a, s64a = mu64[ix] * train_std[asset], s64[ix] * train_std[asset]
            keep = dates >= np.datetime64("2007-01-01")
            actual, dates = actual[keep], dates[keep]
            mu16a, s16a = mu16a[keep], s16a[keep]
            mu64a, s64a = mu64a[keep], s64a[keep]
            X = m.build_features(actual[None, :], mu64a[None, :],
                                 s16a[None, :], s64a[None, :])[0]
            qroll = m.rolling_quantiles(
                (np.abs(actual - mu64a) / np.maximum(s64a, 1e-9))[None, :], 128)[0]
            hbase = s64a * qroll
            pred_lo = np.full(len(actual), np.nan)
            pred_hi = np.full(len(actual), np.nan)
            for year in YEARS:
                fit_mask = dates < np.datetime64(f"{year}-01-01")
                test_mask = ((dates >= np.datetime64(f"{year}-01-01"))
                             & (dates < np.datetime64(f"{year+1}-01-01")))
                Xf, yf = m.flatten_valid(X[fit_mask], actual[fit_mask])
                if len(yf) < 100 or not test_mask.any():
                    continue
                split = int(0.7 * len(yf))
                qm = m.fit_quantile_models(Xf[:split], yf[:split], state)
                c = m.calibrate(qm, Xf[split:], yf[split:])
                lo, hi = m.cqr_intervals(qm, c, X[test_mask])
                pred_lo[test_mask], pred_hi[test_mask] = lo, hi
                print(f"refit seed={seed} asset={asset} year={year} "
                      f"nfit={len(yf)} c={c:.3f}", flush=True)
            ok = np.isfinite(pred_lo) & np.isfinite(pred_hi)
            sc_cqr = ((pred_hi[ok] - pred_lo[ok]) + (2 / ALPHA)
                      * np.maximum(np.maximum(pred_lo[ok] - actual[ok],
                                              actual[ok] - pred_hi[ok]), 0))
            cv_cqr = ((actual[ok] >= pred_lo[ok]) & (actual[ok] <= pred_hi[ok])).astype(float)
            sc_roll = 2 * hbase[ok] + 20 * np.maximum(np.abs(actual[ok]) - hbase[ok], 0)
            cv_roll = (np.abs(actual[ok]) <= hbase[ok]).astype(float)
            for label, (start, end) in WINDOWS.items():
                mask = ok & (dates >= np.datetime64(start)) & (dates <= np.datetime64(end))
                if not mask.any():
                    continue
                for method, sc, cv in (("cqr_nm_rolling", sc_cqr, cv_cqr),
                                       ("rolling128", sc_roll, cv_roll)):
                    # Map subset scores back using ok index alignment.
                    idx = np.flatnonzero(ok)
                    sel = np.isin(idx, np.flatnonzero(mask))
                    for d, s, v in zip(dates[mask], sc[sel], cv[sel]):
                        rows.append({"date": d, "asset": asset, "seed": seed,
                                     "window": label, "method": method,
                                     "interval_score": float(s), "coverage": float(v)})
    detail = pd.DataFrame(rows)
    detail["date"] = pd.to_datetime(detail["date"])
    detail.to_csv(OUT / "diagnostic_rolling_refit_detail.csv", index=False)
    summary = []
    for label in WINDOWS:
        sub = detail[detail.window == label]
        piv = sub.pivot_table(index="date", columns=["asset", "seed", "method"],
                              values="interval_score")
        cqr = piv.xs("cqr_nm_rolling", level="method", axis=1).mean(axis=1)
        roll = piv.xs("rolling128", level="method", axis=1).mean(axis=1)
        summary.append({"window": label, "metric": "delta_roll_minus_cqr",
                        **date_block_bootstrap(roll - cqr)})
        cp = sub.pivot_table(index="date", columns=["asset", "seed", "method"],
                             values="coverage")
        for method in ("cqr_nm_rolling", "rolling128"):
            val = cp.xs(method, level="method", axis=1).mean(axis=1)
            summary.append({"window": label, "metric": f"{method}_coverage",
                            **date_block_bootstrap(val)})
    frame = pd.DataFrame(summary)
    frame.to_csv(OUT / "diagnostic_rolling_refit_summary.csv", index=False)
    print(frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
