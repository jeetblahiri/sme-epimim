#!/usr/bin/env python3
"""make_figures_clinical.py - DCA, LOCO-calibration, subtype-concentration figures.
Run after run_clinical.py. Writes results/figures/figC*.png(.pdf)."""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="talk")

from sme_epimim import data as D

TAB = D.HERE / "results" / "tables"
FIG = D.HERE / "results" / "figures"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=150, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig); print("  wrote", name)


def fig_dca():
    df = pd.read_csv(TAB / "CLINICAL_dca.csv")
    settings = ["IHBAS", "MAX", "POOLED"]
    fig, axes = plt.subplots(1, 3, figsize=(19, 6), sharey=True)
    for ax, s in zip(axes, settings):
        d = df[df.setting == s].sort_values("pt")
        ax.plot(d.pt, d.nb_model, "-o", color="#d53e4f", label="SME model", lw=2.5)
        ax.plot(d.pt, d.nb_all, "--", color="#3288bd", label="treat all as epilepsy")
        ax.axhline(0, ls=":", c="grey", label="treat none")
        ax.set_xlabel("Threshold probability $p_t$"); ax.set_title(s)
        ax.set_ylim(-0.05, max(0.05, d.nb_model.max() * 1.2))
    axes[0].set_ylabel("Net benefit"); axes[0].legend(fontsize=11)
    fig.suptitle("Decision-curve analysis: clinical net benefit of the SME biomarker", fontsize=16)
    save(fig, "figC1_decision_curve")


def fig_loco_calibration():
    df = pd.read_csv(TAB / "CLINICAL_loco_calibration.csv")
    df = df[df.rep == "MB-vech-meanstd"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    steps = ["BAcc_naive_t0p5", "BAcc_threshcal", "BAcc_featurecal_t0p5", "BAcc_featurecal_threshcal"]
    labels = ["naive\n(src thr 0.5)", "threshold\nrecal.", "feature\nrecal.", "feature+\nthreshold"]
    cols = ["#999999", "#fdae61", "#66c2a5", "#5e4fa2"]
    for ax, (_, r) in zip(axes, df.iterrows()):
        vals = [r[s] for s in steps]
        ax.bar(range(len(steps)), vals, color=cols)
        ax.axhline(0.5, ls=":", c="grey")
        ax.axhline(r["AUC_naive"], ls="--", c="red", label=f"AUC (fixed) = {r['AUC_naive']:.2f}")
        ax.set_xticks(range(len(steps))); ax.set_xticklabels(labels, fontsize=10)
        ax.set_title(r["direction"]); ax.set_ylim(0.4, 0.85); ax.legend(fontsize=10)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=10)
    axes[0].set_ylabel("Balanced accuracy on target center")
    fig.suptitle("Cross-center transfer: threshold vs feature recalibration (MB-vech-meanstd)",
                 fontsize=15)
    save(fig, "figC2_loco_calibration")


def fig_subtype_concentration():
    bd = pd.read_csv(TAB / "CLINICAL_subtype_breakdown.csv")
    ex = pd.read_csv(TAB / "CLINICAL_subtype_exclusion.csv")
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.5))
    # left: mean P(epilepsy) per subtype
    bd = bd.sort_values("mean_P_epilepsy")
    colors = ["#b62a2a" if s.startswith("Epi") else "#2a5fb6" for s in bd.subtype]
    axes[0].barh(bd.subtype, bd.mean_P_epilepsy, color=colors)
    axes[0].axvline(0.5, ls="--", c="grey")
    for yi, (_, r) in enumerate(bd.iterrows()):
        axes[0].text(r.mean_P_epilepsy + 0.01, yi, f"n={r['n']}, rec={r['recognition']:.2f}",
                     va="center", fontsize=9)
    axes[0].set_xlim(0, 1.05); axes[0].set_xlabel("mean model P(epilepsy)")
    axes[0].set_title("Per-subtype model output (red=epilepsy, blue=mimicker)")
    # right: exclusion AUC
    axes[1].bar(range(len(ex)), ex.auc, color="#d53e4f")
    axes[1].axhline(0.5, ls=":", c="grey")
    axes[1].set_xticks(range(len(ex)))
    axes[1].set_xticklabels([s.replace(" ", "\n") for s in ex.scenario], fontsize=9)
    axes[1].set_ylim(0.5, 0.9); axes[1].set_ylabel("AUC (matched-subtype cohort)")
    for i, (_, r) in enumerate(ex.iterrows()):
        axes[1].text(i, r.auc + 0.005, f"{r.auc:.3f}\nn={int(r.n_subjects)}", ha="center", fontsize=9)
    axes[1].set_title("Drop-the-easy-subtype sensitivity (is the signal concentrated?)")
    fig.suptitle("Subtype-concentration confound probe", fontsize=16)
    save(fig, "figC3_subtype_concentration")


def main():
    for fn in [fig_dca, fig_loco_calibration, fig_subtype_concentration]:
        try:
            fn()
        except Exception as e:
            import traceback; print(f"  [FAIL] {fn.__name__}: {e}"); traceback.print_exc()


if __name__ == "__main__":
    main()
