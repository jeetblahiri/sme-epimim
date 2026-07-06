#!/usr/bin/env python3
"""
make_figures_rich.py - Interpretability + result figures for Multiband SME.
Writes results/figures/figR*.png(.pdf). Run after run_rich.py.
"""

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

from sme_epimim import aggregate as AG
from sme_epimim import data as D
from sme_epimim import evaluate as EV
from sme_epimim import interpret as IN
from sme_epimim import spectral as S

CACHE = D.HERE / "results" / "features"
TAB = D.HERE / "results" / "tables"
FIG = D.HERE / "results" / "figures"
CH = D.CHANNELS
BANDS = S.BAND_NAMES
BANDCOL = {"delta": "#5e4fa2", "theta": "#3288bd", "alpha": "#66c2a5",
           "beta": "#fdae61", "gamma": "#d53e4f"}


def save(fig, name, tight=True):
    if tight:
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


def pooled_mb(kind, agg="mean"):
    """Pooled subject-level MB features for both centers + metadata."""
    Xs, ys, cs, st = [], [], [], []
    for center in ["IHBAS", "MAX"]:
        cc = S.BandCache(center, CACHE)
        Xe = cc.features(kind, 1); ge = cc.groups
        go = sorted(np.unique(ge).tolist())
        Xg, gids = AG.aggregate_by_group(Xe, ge, agg, group_order=go)
        _, yg = AG.group_labels(ge, cc.y, go)
        rec = cc.recordings
        g2sub = {f"{center}::{s}": t for s, t in zip(rec["subject"], rec["subtype"].fillna(""))}
        g2cls = {f"{center}::{s}": c for s, c in zip(rec["subject"], rec["cls"])}
        Xs.append(Xg); ys.append(yg); cs.append(np.full(len(gids), center))
        st.append(np.array([IN.coarse_subtype(g2sub.get(g, ""), g2cls.get(g, "")) for g in gids]))
    return (np.vstack(Xs), np.concatenate(ys), np.concatenate(cs), np.concatenate(st))


# ---------------------------------------------------------------- fig R1
def figR_comparison():
    w = pd.read_csv(TAB / "RICH_within.csv")
    cp = pd.read_csv(TAB / "RICH_cross_pooled.csv")
    reps = ["BB-vech (baseline)", "MB-power", "MB-connectivity",
            "MB-full (conn+pow)", "MB-vech", "MB-logm (tangent)"]
    # collect best AUC per rep in each setting
    def best_within(center):
        d = w[w.center == center].groupby("rep")["auc_mean"].max()
        return d
    def best_cp(exp, scope=None):
        sub = cp[cp.exp == exp]
        if scope:
            sub = sub[sub.scope == scope]
        return sub.groupby("rep")["auc"].max()
    settings = {
        "IHBAS\n(within)": best_within("IHBAS"),
        "MAX\n(within)": best_within("MAX"),
        "Cross\nIHBAS→MAX": best_cp("cross", "IHBAS->MAX"),
        "Cross\nMAX→IHBAS": best_cp("cross", "MAX->IHBAS"),
        "Pooled\nheld-out": best_cp("heldout", "overall"),
        "Pooled\nCV": best_cp("pooledCV", "all"),
    }
    fig, ax = plt.subplots(figsize=(15, 7))
    x = np.arange(len(settings)); wbar = 0.13
    colors = {"BB-vech (baseline)": "#999999", "MB-power": "#66c2a5",
              "MB-connectivity": "#3288bd", "MB-full (conn+pow)": "#fdae61",
              "MB-vech": "#d53e4f", "MB-logm (tangent)": "#5e4fa2"}
    for i, rep in enumerate(reps):
        vals = [settings[s].get(rep, np.nan) for s in settings]
        ax.bar(x + (i - 2.5) * wbar, vals, wbar, label=rep, color=colors[rep])
    ax.axhline(0.5, ls="--", c="grey")
    ax.set_xticks(x); ax.set_xticklabels(list(settings.keys()), fontsize=12)
    ax.set_ylabel("ROC-AUC (best linear classifier)"); ax.set_ylim(0.5, 0.82)
    ax.legend(ncol=6, fontsize=10.5, loc="lower center", bbox_to_anchor=(0.5, 1.005))
    fig.suptitle("Multiband SME vs broadband SME-vech across all regimes",
                 fontsize=16, y=1.12)
    save(fig, "figR1_mbsme_comparison")


# ---------------------------------------------------------------- fig R2
def figR_band_importance():
    X, y, c, _ = pooled_mb("mbfull", "mean")
    clf = EV.make_classifiers()["LogReg-L1"]
    imp = IN.linear_importance(X, y, clf)
    layout = S.feature_layout("mbfull")
    conn_band = {b: 0.0 for b in BANDS}; pow_band = {b: 0.0 for b in BANDS}
    for w_, (b, r, col) in zip(imp, layout):
        if col == -1:
            pow_band[b] += w_
        else:
            conn_band[b] += w_
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    tot = sum(conn_band.values()) + sum(pow_band.values())
    ax = axes[0]
    bottom = np.zeros(len(BANDS))
    conn = np.array([conn_band[b] for b in BANDS]) / tot * 100
    powv = np.array([pow_band[b] for b in BANDS]) / tot * 100
    ax.bar(BANDS, conn, label="connectivity", color="#3288bd")
    ax.bar(BANDS, powv, bottom=conn, label="band power", color="#fdae61")
    for i, b in enumerate(BANDS):
        ax.text(i, conn[i] + powv[i] + 0.5, f"{conn[i]+powv[i]:.0f}%", ha="center")
    ax.set_ylabel("% of total |coef|"); ax.set_title("Importance by frequency band (MB-full, L1)")
    ax.legend()
    # band power vs connectivity overall split
    ax2 = axes[1]
    ax2.pie([sum(conn_band.values()), sum(pow_band.values())],
            labels=["connectivity", "band power"], autopct="%1.0f%%",
            colors=["#3288bd", "#fdae61"], startangle=90)
    ax2.set_title("Connectivity vs power share")
    save(fig, "figR2_band_importance")


# ---------------------------------------------------------------- fig R3
def figR_bandpower_topomaps():
    import mne
    info = montage_info()
    X, y, c, _ = pooled_mb("mbpow", "mean")   # (n, 5*19) band x channel log-power
    d = IN.cohens_d(X, y).reshape(len(BANDS), len(CH))   # band x channel
    vlim = np.nanpercentile(np.abs(d), 99)
    fig, axes = plt.subplots(1, len(BANDS), figsize=(4.5 * len(BANDS), 4.8))
    for k, b in enumerate(BANDS):
        im, _ = mne.viz.plot_topomap(d[k], info, axes=axes[k], show=False,
                                     cmap="RdBu_r", vlim=(-vlim, vlim),
                                     contours=4, sensors=True)
        axes[k].set_title(f"{b}", fontsize=14)
    fig.subplots_adjust(left=0.02, right=0.875, top=0.82, bottom=0.08, wspace=0.28)
    cax = fig.add_axes([0.91, 0.18, 0.016, 0.58])
    plt.colorbar(im, cax=cax, label="Cohen's d (Epi-Mim) log power")
    fig.suptitle("Band-power class effect size by scalp region (MB-SME)",
                 fontsize=16, y=0.96)
    save(fig, "figR3_bandpower_topomaps", tight=False)


# ---------------------------------------------------------------- fig R4
def figR_band_connectivity():
    X, y, c, _ = pooled_mb("mbconn", "mean")    # (n, 5*171) band x off-diag pairs
    d = IN.cohens_d(X, y)
    layout = S.feature_layout("mbconn")
    mats = {b: np.zeros((D.N_CHANNELS, D.N_CHANNELS)) for b in BANDS}
    for val, (b, r, col) in zip(d, layout):
        mats[b][r, col] = val; mats[b][col, r] = val
    vlim = np.nanpercentile(np.abs(d), 99)
    fig, axes = plt.subplots(1, len(BANDS), figsize=(5 * len(BANDS), 5.2))
    for k, b in enumerate(BANDS):
        sns.heatmap(mats[b], ax=axes[k], cmap="RdBu_r", center=0, vmin=-vlim, vmax=vlim,
                    xticklabels=CH, yticklabels=(CH if k == 0 else False), cbar=(k == len(BANDS) - 1))
        axes[k].set_title(f"{b}", fontsize=14); axes[k].tick_params(labelsize=6)
    fig.suptitle("Per-band connectivity class effect size (Cohen's d on correlation entries)", fontsize=15)
    save(fig, "figR4_band_connectivity")


def main():
    for fn in [figR_comparison, figR_band_importance, figR_bandpower_topomaps,
               figR_band_connectivity]:
        try:
            fn()
        except Exception as e:
            import traceback
            print(f"  [FAIL] {fn.__name__}: {e}"); traceback.print_exc()
    print("Rich figures in", FIG)


if __name__ == "__main__":
    main()
