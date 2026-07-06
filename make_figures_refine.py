#!/usr/bin/env python3
"""
make_figures_refine.py - Figures for the refined MB-SME (>0.80) and the subtype
exploration. Writes results/figures/figX*.png(.pdf). Run after run_refine.py and
run_subtype.py.
"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve, auc as _auc

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="talk")

from sme_epimim import data as D
from sme_epimim import spectral as S

TAB = D.HERE / "results" / "tables"
FIG = D.HERE / "results" / "figures"
STORE = D.HERE / "results" / "store"
CH = D.CHANNELS
BANDS = S.BAND_NAMES


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=150, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  wrote", name)


def montage_info():
    import mne
    info = mne.create_info(CH, sfreq=125.0, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1020"),
                     match_case=False, on_missing="ignore")
    return info


# --------------------------------------------------- progression to >0.80
def figX_progression():
    w = pd.read_csv(TAB / "REFINE_within.csv")
    t = pd.read_csv(TAB / "REFINE_transfer.csv")
    methods = ["BB-vech-mean (orig SME)", "MB-vech-meanstd (MB-SME)",
               "MB-vech-traj (refined)", "ENSEMBLE(vech+pow)-traj"]
    labels = ["orig SME", "MB-SME", "MB-vech-traj", "ensemble-traj"]
    colors = ["#999999", "#66c2a5", "#d53e4f", "#5e4fa2"]

    def within_auc(center, m):
        d = w[(w.center == center) & (w.rep == m)]
        return d["pooled_auc"].max() if len(d) else np.nan

    def ho_auc(scope, m):
        d = t[(t.exp == "heldout") & (t.scope == scope) & (t.rep == m)]
        return d["auc"].max() if len(d) else np.nan

    settings = {
        "IHBAS\n(within CV)": lambda m: within_auc("IHBAS", m),
        "MAX\n(within CV)": lambda m: within_auc("MAX", m),
        "IHBAS\n(held-out)": lambda m: ho_auc("IHBAS", m),
        "MAX\n(held-out)": lambda m: ho_auc("MAX", m),
        "Pooled\n(held-out)": lambda m: ho_auc("overall", m),
    }
    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(settings)); wbar = 0.2
    for i, (m, lab, col) in enumerate(zip(methods, labels, colors)):
        vals = [fn(m) for fn in settings.values()]
        ax.bar(x + (i - 1.5) * wbar, vals, wbar, label=lab, color=col)
    ax.axhline(0.80, ls="--", c="black", lw=1.5, label="AUC = 0.80")
    ax.axhline(0.5, ls=":", c="grey")
    ax.set_xticks(x); ax.set_xticklabels(list(settings.keys()), fontsize=12)
    ax.set_ylabel("ROC-AUC"); ax.set_ylim(0.5, 0.88)
    ax.legend(ncol=5, fontsize=11, loc="lower center", bbox_to_anchor=(0.5, 1.005))
    fig.suptitle("Refining SME to AUC > 0.80: trajectory-aggregated Multiband SME",
                 fontsize=16, y=1.10)
    save(fig, "figX1_progression_to_080")


# --------------------------------------------------- subtype performance
def figX_subtype_perf():
    df = pd.read_csv(TAB / "SUBTYPE_results.csv")
    contrasts = {"GEN_vs_FOCAL": "Epilepsy:\nGeneralized vs Focal",
                 "PNES_vs_SYNC": "Mimicker:\nPNES vs Syncope"}
    fig, ax = plt.subplots(figsize=(11, 6.5))
    x = np.arange(len(contrasts)); wbar = 0.27
    feats = ["mbpow", "mbconn", "mbvech"]
    featcol = {"mbpow": "#fdae61", "mbconn": "#3288bd", "mbvech": "#d53e4f"}
    for i, fk in enumerate(feats):
        vals, errs, ann = [], [], []
        for cn in contrasts:
            d = df[(df.contrast == cn) & (df.feature == fk)].sort_values("auc", ascending=False)
            r = d.iloc[0]
            vals.append(r["auc"]); ann.append(r)
        ax.bar(x + (i - 1) * wbar, vals, wbar, label=f"{fk}", color=featcol[fk])
        for xi, r in zip(x + (i - 1) * wbar, ann):
            pp = r.get("perm_p", np.nan)
            txt = f"AUC {r['auc']:.2f}\nBAcc {r['bal_acc']:.2f}"
            if pp == pp:
                txt += f"\np={pp:.3f}"
            ax.text(xi, r["auc"] + 0.01, txt, ha="center", va="bottom", fontsize=9)
    ax.axhline(0.5, ls="--", c="grey")
    ax.set_xticks(x); ax.set_xticklabels(list(contrasts.values()), fontsize=12)
    ax.set_ylabel("ROC-AUC (subject grouped CV)"); ax.set_ylim(0.4, 1.0)
    ax.legend(title="MB feature"); ax.set_title("Subtype classification within class")
    save(fig, "figX2_subtype_performance")


# --------------------------------------------------- subtype interpretability
def figX_subtype_topomaps():
    import mne
    info = montage_info()
    df = pd.read_csv(TAB / "SUBTYPE_interp.csv")
    contrasts = {"GEN_vs_FOCAL": "Generalized − Focal", "PNES_vs_SYNC": "PNES − Syncope"}
    fig, axes = plt.subplots(len(contrasts), len(BANDS),
                             figsize=(3.4 * len(BANDS), 3.4 * len(contrasts)))
    for ri, (cn, title) in enumerate(contrasts.items()):
        sub = df[df.contrast == cn]
        mat = sub.pivot_table(index="band", columns="channel", values="cohens_d")
        vlim = np.nanpercentile(np.abs(mat.values), 99)
        for ci, b in enumerate(BANDS):
            vals = np.array([mat.loc[b, ch] for ch in CH])
            ax = axes[ri, ci]
            im, _ = mne.viz.plot_topomap(vals, info, axes=ax, show=False,
                                         cmap="RdBu_r", vlim=(-vlim, vlim),
                                         contours=4, sensors=True)
            if ri == 0:
                ax.set_title(b, fontsize=13)
            if ci == 0:
                ax.set_ylabel(title, fontsize=12)
        plt.colorbar(im, ax=axes[ri, :].tolist(), fraction=0.012, pad=0.02,
                     label="Cohen's d")
    fig.suptitle("Band-power signatures distinguishing clinical subtypes", fontsize=16)
    save(fig, "figX3_subtype_topomaps")


# --------------------------------------------------- coarse-4 confusion
def figX_coarse4():
    with open(STORE / "predictions_subtype.pkl", "rb") as fh:
        pred = pickle.load(fh)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    for ax, fk in zip(axes, ["mbpow", "mbvech"]):
        key = f"ST|COARSE4|{fk}"
        if key not in pred:
            continue
        p = pred[key]
        labels = [c.replace("Epi: ", "").replace("Mim: ", "").replace("Psychogenic/", "")
                  for c in p["classes"]]
        cm = p["cm"].astype(float)
        cmn = cm / cm.sum(1, keepdims=True)
        sns.heatmap(cmn, annot=True, fmt=".2f", cmap="Blues", ax=ax,
                    xticklabels=labels, yticklabels=labels, vmin=0, vmax=1, cbar=False)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"4-way subtype ({fk}) — row-normalised")
    fig.suptitle("Exploratory 4-way subtype confusion (Generalized/Focal/PNES/Syncope)",
                 fontsize=15)
    save(fig, "figX4_coarse4_confusion")


def main():
    for fn in [figX_progression, figX_subtype_perf, figX_subtype_topomaps, figX_coarse4]:
        try:
            fn()
        except Exception as e:
            import traceback
            print(f"  [FAIL] {fn.__name__}: {e}"); traceback.print_exc()
    print("Refined/subtype figures in", FIG)


if __name__ == "__main__":
    main()
