"""Generate report figures from frozen confirmatory artifacts only."""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "outputs" / "confirmatory_simulation"
BASE = ROOT / "outputs" / "confirmatory_baselines"
OUT = ROOT / "outputs" / "report_figures"
OUT.mkdir(parents=True, exist_ok=True)


def errbar(ax, x, y, lo, hi, label, marker, offset=0.0):
    ax.errorbar(np.asarray(x) + offset, y, yerr=[y - lo, hi - y], fmt=marker,
                capsize=3, linewidth=1.2, markersize=4, label=label)


def fig_interaction_by_phase():
    f = pd.read_csv(SIM / "effects_by_dataset_seed_crossed_bootstrap.csv")
    s = f[(f.metric == "interval_score") & f.scenario.str.contains("primary")
          & (f.effect == "original_diagonal") & f.phase.isin(["entry32", "recovery64"])]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=False)
    for col, phase in enumerate(("entry32", "recovery64")):
        ax = axes[col]
        for kind, marker, off in (("gru", "o", -0.08), ("tcn", "s", 0.08)):
            for dataset in (0, 1, 2):
                z = s[(s.phase == phase) & (s.architecture == kind) & (s.dataset == dataset)]
                pivot = z.assign(D=z.scenario.str.extract(r"_D(\d+)")[0].astype(int)).groupby("D")
                x = np.array([1, 5, 32, 128])
                y = np.array([pivot.get_group(d)["mean"].iloc[0] if d in pivot.groups else np.nan for d in x])
                lo = np.array([pivot.get_group(d)["ci95_low"].iloc[0] if d in pivot.groups else np.nan for d in x])
                hi = np.array([pivot.get_group(d)["ci95_high"].iloc[0] if d in pivot.groups else np.nan for d in x])
                errbar(ax, np.log10(x), y, lo, hi, f"{kind.upper()} d{dataset}",
                       marker, off + (dataset - 1) * 0.04)
        ax.axhline(0, color="0.3", linewidth=0.8)
        ax.set_xticks(np.log10([1, 5, 32, 128]), ["1", "5", "32", "128"])
        ax.set_xlabel("Event duration")
        ax.set_title("Shock entry" if phase == "entry32" else "64-step recovery")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Adjusted interval-score interaction")
    axes[0].legend(fontsize=7, ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "interaction_by_phase.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_decomposition():
    f = pd.read_csv(SIM / "effects_by_dataset_seed_crossed_bootstrap.csv")
    s = f[(f.metric == "interval_score") & f.scenario.eq("gaussian_k3_D128_primary")
          & f.phase.isin(["entry32", "recovery64"])
          & f.effect.isin(["original_diagonal", "current_x_window_archive64",
                           "archive_x_window_current16"])]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    for col, phase in enumerate(("entry32", "recovery64")):
        ax = axes[col]
        for j, (effect, label) in enumerate([
            ("original_diagonal", "Diagonal"),
            ("current_x_window_archive64", "Current scale"),
            ("archive_x_window_current16", "Archive denominator")]):
            z = s[(s.phase == phase) & (s.architecture == "gru") & (s.effect == effect)]
            errbar(ax, np.arange(3) + (j - 1) * 0.22, z["mean"].to_numpy(),
                   z.ci95_low.to_numpy(), z.ci95_high.to_numpy(), label,
                   ["o", "s", "^"][j])
        ax.axhline(0, color="0.3", linewidth=0.8)
        ax.set_xticks(range(3), [f"Dataset {i}" for i in range(3)])
        ax.set_title("Shock entry" if phase == "entry32" else "Recovery")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Adjusted effect (interval score)")
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "pathway_decomposition.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_combined_decomposition():
    path = ROOT / "outputs" / "combined_seeds" / "combined_effects.csv"
    if not path.exists():
        return
    f = pd.read_csv(path)
    s = f[(f.architecture == "gru") & (f.metric == "interval_score")
          & f.scenario.str.contains("D128")
          & f.effect.isin(["original_diagonal", "current_x_window_archive64",
                           "archive_x_window_current16"])]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    labels = ["Diagonal", "Current scale", "Archive denominator"]
    effects = ["original_diagonal", "current_x_window_archive64",
               "archive_x_window_current16"]
    for col, phase in enumerate(("entry32", "recovery64")):
        ax = axes[col]
        for j, (effect, label) in enumerate(zip(effects, labels)):
            z = s[(s.phase == phase) & (s.effect == effect)].sort_values("dataset")
            errbar(ax, np.arange(len(z)) + (j - 1) * 0.22, z["mean"].to_numpy(),
                   z.ci95_low.to_numpy(), z.ci95_high.to_numpy(), label,
                   ["o", "s", "^"][j])
        ax.axhline(0, color="0.3", linewidth=0.8)
        ax.set_xticks(range(len(z)), [f"Dataset {i}" for i in sorted(s.dataset.unique())])
        ax.set_title("Shock entry" if phase == "entry32" else "Recovery (10 seeds)")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Adjusted effect (interval score)")
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "combined_pathway_decomposition.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_effective_memory():
    d = pd.read_csv(SIM / "effective_memory_diagnostics.csv")
    p = d[d.diagnostic == "pulse_response"]
    t = d[d.diagnostic == "truncation"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for kind, marker in (("gru", "o"), ("tcn", "s")):
        z = p[(p.architecture == kind) & (p.context == 64)]
        g = z.groupby("value")["effect"].agg(["mean", "std", "count"])
        x = g.index.to_numpy()
        y = g["mean"].to_numpy()
        se = g["std"].to_numpy() / np.sqrt(g["count"].to_numpy())
        axes[0].plot(x, y, marker=marker, label=kind.upper(), linewidth=1.2)
        axes[0].fill_between(x, y - se, y + se, alpha=0.15)
        z2 = t[(t.architecture == kind) & (t.context == 64)]
        g2 = z2.groupby("value")["effect"].agg(["mean", "std", "count"])
        x2 = g2.index.to_numpy()
        y2 = g2["mean"].to_numpy()
        se2 = g2["std"].to_numpy() / np.sqrt(g2["count"].to_numpy())
        axes[1].errorbar(x2, y2, yerr=se2, fmt=marker, capsize=3,
                         label=kind.upper(), linewidth=1.2)
    axes[0].axhline(1, color="0.3", linewidth=0.8)
    axes[0].set_xlabel("Lag after unit pulse")
    axes[0].set_ylabel("Mean scale ratio")
    axes[0].set_title("Effective scale response")
    axes[1].set_xlabel("Most recent observations kept")
    axes[1].set_ylabel("|log scale change|")
    axes[1].set_title("Truncation sensitivity")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "effective_memory.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_baselines():
    path = BASE / "baseline_crossed_bootstrap.csv"
    if not path.exists():
        return
    b = pd.read_csv(path)
    s = b[(b.scenario.str.contains("k3_D128")) & (b.context == 64)
          & (b.metric == "interval_score") & b.phase.isin(["entry32", "recovery64"])]
    methods = ["native", "rolling32", "rolling128", "aci", "ewma", "double_ewma",
               "garch_t", "sfogd_strong", "saocp_strong"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    for col, phase in enumerate(("entry32", "recovery64")):
        ax = axes[col]
        for dataset in (0, 1, 2):
            z = s[(s.phase == phase) & (s.architecture == "gru") & (s.dataset == dataset)]
            z = z.set_index("method").reindex(methods)
            errbar(ax, np.arange(len(methods)) + (dataset - 1) * 0.2,
                   z["mean"].to_numpy(), z.ci95_low.to_numpy(),
                   z.ci95_high.to_numpy(), f"d{dataset}", "o")
        ax.axhline(0, color="0.3", linewidth=0.8)
        ax.set_xticks(range(len(methods)), methods, rotation=40, ha="right", fontsize=7)
        ax.set_title("Shock entry" if phase == "entry32" else "Recovery")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Adjusted interval-score interaction")
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "strong_baselines.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_adaptive_memory():
    path = ROOT / "outputs" / "adaptive_memory_grid_all6" / "adaptive_memory_interaction.csv"
    if not path.exists():
        return
    a = pd.read_csv(path).drop_duplicates()
    a = a[a.architecture.eq("gru") & a.metric.notna()] if "metric" in a.columns else a[a.architecture.eq("gru")]
    methods = ["aci_gamma", "saocp_lifetime", "two_ewma"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=False)
    for col, phase in enumerate(("entry32", "recovery64")):
        ax = axes[col]
        datasets = sorted(a.dataset.unique())
        offsets = np.linspace(-0.2, 0.2, len(datasets))
        for d, off in zip(datasets, offsets):
            z = a[a.dataset.eq(d) & a.phase.eq(phase)].set_index("method").reindex(methods)
            errbar(ax, np.arange(len(methods)) + off,
                   z["mean"].to_numpy(), z.ci95_low.to_numpy(),
                   z.ci95_high.to_numpy(), f"dataset {d}", "o")
        ax.axhline(0, color="0.3", linewidth=0.8)
        ax.set_xticks(range(len(methods)), ["ACI gain", "SAOCP lifetime", "Two-EWMA"])
        ax.set_title("Shock entry" if phase == "entry32" else "Recovery")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Forecaster context interaction")
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "adaptive_memory_crossing.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_combined_interaction():
    path = ROOT / "outputs" / "combined_seeds" / "combined_effects.csv"
    if not path.exists():
        return
    f = pd.read_csv(path)
    s = f[(f.metric == "interval_score") & (f.effect == "original_diagonal")
          & f.phase.isin(["entry32", "recovery64"])]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for col, phase in enumerate(("entry32", "recovery64")):
        ax = axes[col]
        for kind, marker, off in (("gru", "o", -0.08), ("tcn", "s", 0.08)):
            for dataset in range(6):
                z = s[(s.phase == phase) & (s.architecture == kind) & (s.dataset == dataset)]
                x = np.log10([1, 5, 32, 128])
                y = np.array([float(z[z.duration == d]["mean"].iloc[0]) if (z.duration == d).any()
                              else np.nan for d in (1, 5, 32, 128)])
                lo = np.array([float(z[z.duration == d]["ci95_low"].iloc[0]) if (z.duration == d).any()
                               else np.nan for d in (1, 5, 32, 128)])
                hi = np.array([float(z[z.duration == d]["ci95_high"].iloc[0]) if (z.duration == d).any()
                               else np.nan for d in (1, 5, 32, 128)])
                shift = off + (dataset - 1) * 0.04
                errbar(ax, x + shift, y, lo, hi, f"{kind.upper()} d{dataset}", marker)
        ax.axhline(0, color="0.3", linewidth=0.8)
        ax.set_xticks(np.log10([1, 5, 32, 128]), ["1", "5", "32", "128"])
        ax.set_xlabel("Event duration")
        ax.set_title("Shock entry" if phase == "entry32" else "64-step recovery")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Adjusted interval-score interaction")
    axes[0].legend(fontsize=7, ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "combined_interaction_by_phase.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    fig_combined_interaction()
    fig_combined_decomposition()
    fig_interaction_by_phase()
    fig_decomposition()
    fig_effective_memory()
    fig_baselines()
    fig_adaptive_memory()
    manifest = {"date": "2026-12-05", "python": platform.python_version(),
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "inputs": [str(SIM / "effects_by_dataset_seed_crossed_bootstrap.csv"),
                           str(SIM / "effective_memory_diagnostics.csv"),
                           str(BASE / "baseline_crossed_bootstrap.csv")],
                "figures": sorted(p.name for p in OUT.glob("*.pdf"))}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
