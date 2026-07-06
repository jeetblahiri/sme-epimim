#!/usr/bin/env python3
"""
make_figures.py - All result and interpretability figures for the SME
Epilepsy-vs-Mimickers study. Reads results/store/predictions.pkl and the cached
covariances; writes results/figures/*.png (+ .pdf for the main ones).

Each figure is produced inside try/except so a single failure does not abort the
rest. Run after run_experiments.py.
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
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (ConfusionMatrixDisplay, confusion_matrix,
                             roc_curve)
from sklearn.calibration import calibration_curve
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="talk")

from sme_epimim import data as D
from sme_epimim import evaluate as EV
from sme_epimim import interpret as IN

ROOT = D.HERE
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
STORE = ROOT / "results" / "store"
FIG.mkdir(parents=True, exist_ok=True)
CH = D.CHANNELS

with open(STORE / "predictions.pkl", "rb") as fh:
    PRED = pickle.load(fh)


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


# ===========================================================================
def fig_representation_ablation():
    df = pd.read_csv(TAB / "E0_representation.csv")
    df = df[df.variant == "norm"]
    best = (df.sort_values("auc_mean", ascending=False)
              .groupby(["center", "kind", "p"], as_index=False).first())
    best["label"] = best["kind"] + " p" + best["p"].astype(str)
    order = ["pocr p1", "trace p5", "mp p5", "rowsum p2", "rowsum p3",
             "diag p1", "diag p2", "diag p3", "combined p3",
             "vech p1", "vech p2", "vech p3"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    for ax, center in zip(axes, ["IHBAS", "MAX"]):
        d = best[best.center == center].set_index("label").reindex(order).dropna(how="all")
        x = np.arange(len(d))
        ax.bar(x - 0.2, d["bal_acc_mean"], 0.4, yerr=d["bal_acc_std"],
               label="Balanced acc.", color="#3b6fb6", capsize=3)
        ax.bar(x + 0.2, d["auc_mean"], 0.4, yerr=d["auc_std"],
               label="ROC-AUC", color="#e08a1e", capsize=3)
        ax.axhline(0.5, ls="--", c="grey", lw=1)
        ax.set_xticks(x); ax.set_xticklabels(d.index, rotation=45, ha="right", fontsize=11)
        ax.set_title(f"{center} (within-center grouped CV)")
        ax.set_ylim(0.4, 0.85)
        # highlight vech bars
        for i, lab in enumerate(d.index):
            if str(lab).startswith("vech"):
                ax.axvspan(i - 0.45, i + 0.45, color="green", alpha=0.06)
    axes[0].set_ylabel("Score (mean ± s.d. over folds)")
    axes[0].legend(loc="upper left", fontsize=12)
    fig.suptitle("SME projection ablation: lossless vech dominates and beats POCR/CRA",
                 fontsize=16)
    save(fig, "fig01_representation_ablation")


def fig_p_ablation():
    df = pd.read_csv(TAB / "E0_representation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    for ax, center in zip(axes, ["IHBAS", "MAX"]):
        for kind, col in [("vech", "#2a7a2a"), ("diag", "#3b6fb6")]:
            d = df[(df.center == center) & (df.kind == kind) & (df.variant == "norm")
                   & (df.clf == "LDA-shrinkage")].sort_values("p")
            ax.errorbar(d["p"], d["bal_acc_mean"], yerr=d["bal_acc_std"],
                        marker="o", capsize=4, label=f"SME-{kind}", color=col)
        pocr = df[(df.center == center) & (df.kind == "pocr")
                  & (df.variant == "norm") & (df.clf == "LDA-shrinkage")]
        if len(pocr):
            ax.axhline(pocr["bal_acc_mean"].iloc[0], ls="--", c="red",
                       label="POCR/CRA")
        ax.axhline(0.5, ls=":", c="grey")
        ax.set_xlabel("moment order $p$"); ax.set_title(center)
        ax.set_xticks([1, 2, 3])
    axes[0].set_ylabel("Balanced accuracy")
    axes[0].legend()
    fig.suptitle("Moment-order ablation (LDA, meanstd aggregation)")
    save(fig, "fig02_p_ablation_curve")


def fig_aggregation_heatmap():
    df = pd.read_csv(TAB / "E0_aggregation.csv")
    df = df[(df.p == 2)]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, center in zip(axes, ["IHBAS", "MAX"]):
        d = df[df.center == center].pivot_table(index="agg", columns="clf",
                                                values="bal_acc_mean")
        sns.heatmap(d, annot=True, fmt=".3f", cmap="viridis", ax=ax,
                    vmin=0.5, vmax=0.75, cbar_kws={"label": "Balanced acc."})
        ax.set_title(f"{center}: vech p=2 aggregation × classifier")
        ax.set_xlabel(""); ax.set_ylabel("")
    save(fig, "fig03_aggregation_heatmap")


def fig_classifier_comparison():
    df = pd.read_csv(TAB / "E0_representation.csv")
    d = df[(df.kind == "vech") & (df.p == 2) & (df.variant == "norm")]
    fig, ax = plt.subplots(figsize=(11, 6))
    centers = ["IHBAS", "MAX"]; clfs = sorted(d.clf.unique())
    x = np.arange(len(clfs)); w = 0.38
    for i, c in enumerate(centers):
        dd = d[d.center == c].set_index("clf").reindex(clfs)
        ax.bar(x + (i - 0.5) * w, dd["auc_mean"], w, yerr=dd["auc_std"],
               capsize=3, label=c)
    ax.set_xticks(x); ax.set_xticklabels(clfs, rotation=20, ha="right")
    ax.axhline(0.5, ls="--", c="grey")
    ax.set_ylabel("ROC-AUC"); ax.set_title("Linear classifiers (SME-vech p=2, meanstd)")
    ax.legend()
    save(fig, "fig04_classifier_comparison")


# --- interpretability requiring a fitted model on pooled data ---
# Headline representation: SME-vech p=1 (the lossless covariance) is the best
# performer (higher moments add noise at gamma=N/T~0.015). p=1 also gives the
# most directly interpretable channel-pair coefficient map.
PRIMARY = dict(kind="vech", p=1, variant="norm", agg="mean")
HEAD = "vech|p1"  # config key fragment used to look up stored predictions


def _fit_pooled(clf_name="LogReg-L1"):
    d = IN.pooled_subject_features(**PRIMARY)
    imp = IN.linear_importance(d["X"], d["y"], EV.make_classifiers()[clf_name])
    return d, imp


def fig_coef_channelpair():
    d, imp = _fit_pooled("LogReg-L1")
    blocks = IN.split_vech_blocks(imp, PRIMARY["p"], PRIMARY["agg"])
    fig, axes = plt.subplots(1, PRIMARY["p"] + 1,
                             figsize=(7 * (PRIMARY["p"] + 1), 6.2),
                             gridspec_kw={"width_ratios": [1] * PRIMARY["p"] + [0.8]})
    for k in range(PRIMARY["p"]):
        M = IN.vech_to_symmetric(blocks[k])
        ax = axes[k]
        sns.heatmap(M, ax=ax, cmap="magma", xticklabels=CH, yticklabels=CH,
                    cbar_kws={"label": "|coef|"})
        ax.set_title(f"$|$coef$|$ on $C^{{{k+1}}}$ entries (order p={k+1})", fontsize=14)
        ax.tick_params(labelsize=8)
    # per-channel marginal (order 1)
    chimp = IN.channel_importance(blocks[0])
    ax = axes[-1]
    order = np.argsort(chimp)
    ax.barh(np.array(CH)[order], chimp[order], color="#3b6fb6")
    ax.set_title("Per-channel importance (p=1)")
    ax.tick_params(labelsize=10)
    fig.suptitle("SME-vech linear coefficients map to channel-pair covariance structure (L1, pooled)",
                 fontsize=15)
    save(fig, "fig05_coef_channelpair_heatmap")


def fig_topomaps():
    import mne
    info = montage_info()
    d, imp = _fit_pooled("LogReg-L1")
    blocks = IN.split_vech_blocks(imp, PRIMARY["p"], PRIMARY["agg"])
    # Cohen's d on covariance diagonal (per-channel variance, subject-mean, p=1)
    dd = IN.pooled_subject_features("diag", 1, PRIMARY["variant"], "mean")
    dcoh = IN.cohens_d(dd["X"], dd["y"])  # length 19
    panels = [("Importance |coef| C¹ (per channel)", IN.channel_importance(blocks[0])),
              ("Importance |coef| C² (per channel)", IN.channel_importance(blocks[1]) if PRIMARY["p"] > 1 else None),
              ("Cohen's d (channel variance, Epi−Mim)", dcoh)]
    panels = [(t, v) for t, v in panels if v is not None]
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 5.6))
    if len(panels) == 1:
        axes = [axes]
    for ax, (title, vals) in zip(axes, panels):
        vals = np.asarray(vals, dtype=float)
        cmap = "Reds" if "Importance" in title else "RdBu_r"
        vlim = (0, np.max(vals)) if "Importance" in title else (-np.max(np.abs(vals)), np.max(np.abs(vals)))
        im, _ = mne.viz.plot_topomap(vals, info, axes=ax, show=False, cmap=cmap,
                                     vlim=vlim, contours=4, sensors=True)
        ax.set_title(title, fontsize=13)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Scalp topographies of SME importance and class effect size", fontsize=15)
    save(fig, "fig06_topomap_importance")


def fig_moment_order_importance():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    P_ORD = 3  # show how importance distributes across moment orders 1..3
    for ax, clf_name in zip(axes, ["LogReg-L1", "LDA-shrinkage"]):
        d = IN.pooled_subject_features("vech", P_ORD, PRIMARY["variant"], "mean")
        imp = IN.linear_importance(d["X"], d["y"], EV.make_classifiers()[clf_name])
        blocks = IN.split_vech_blocks(imp, P_ORD, "mean")
        tot = np.array([b.sum() for b in blocks])
        frac = tot / tot.sum()
        ax.bar([f"p={k+1}" for k in range(len(frac))], frac * 100,
               color=["#3b6fb6", "#2a7a2a", "#e08a1e"][:len(frac)])
        for i, f in enumerate(frac):
            ax.text(i, f * 100 + 1, f"{f*100:.1f}%", ha="center")
        ax.set_ylabel("% of total |coef|"); ax.set_title(clf_name)
        ax.set_ylim(0, 100)
    fig.suptitle("Importance by moment order (pooled SME-vech p=2)")
    save(fig, "fig07_moment_order_importance")


def fig_effect_size_heatmap():
    d = IN.pooled_subject_features("vech", 1, PRIMARY["variant"], "mean")
    dcoh = IN.cohens_d(d["X"], d["y"])
    _, q = IN.mannwhitney_fdr(d["X"], d["y"])
    M = IN.vech_to_symmetric(dcoh)
    Q = IN.vech_to_symmetric((q < 0.05).astype(float))
    fig, axes = plt.subplots(1, 2, figsize=(17, 7))
    vlim = np.nanpercentile(np.abs(dcoh), 99)
    sns.heatmap(M, ax=axes[0], cmap="RdBu_r", center=0, vmin=-vlim, vmax=vlim,
                xticklabels=CH, yticklabels=CH, cbar_kws={"label": "Cohen's d (Epi−Mim)"})
    axes[0].set_title("Effect size of covariance entries (subject-mean, p=1)")
    sns.heatmap(Q, ax=axes[1], cmap="Greys", xticklabels=CH, yticklabels=CH,
                cbar=False)
    axes[1].set_title("BH-FDR significant covariance entries (q<0.05)")
    for ax in axes:
        ax.tick_params(labelsize=8)
    save(fig, "fig08_effect_size_heatmap")


def fig_top_features():
    d = IN.pooled_subject_features("vech", 1, PRIMARY["variant"], "mean")
    dcoh = IN.cohens_d(d["X"], d["y"])
    pvals, q = IN.mannwhitney_fdr(d["X"], d["y"])
    layout = []
    for r, c in zip(*np.triu_indices(D.N_CHANNELS)):
        layout.append(f"{CH[r]}–{CH[c]}" if r != c else f"{CH[r]} var")
    dfm = pd.DataFrame(dict(feature=layout, d=dcoh, q=q)).reindex()
    dfm["absd"] = dfm["d"].abs()
    top = dfm.sort_values("absd", ascending=False).head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 9))
    colors = ["#b62a2a" if v > 0 else "#2a5fb6" for v in top["d"]]
    ax.barh(top["feature"], top["d"], color=colors)
    for y, (_, row) in enumerate(top.iterrows()):
        if row["q"] < 0.05:
            ax.text(row["d"], y, " *", va="center",
                    ha="left" if row["d"] > 0 else "right", fontsize=14)
    ax.axvline(0, c="k", lw=0.8)
    ax.set_xlabel("Cohen's d  (Epileptic − Mimickers)")
    ax.set_title("Top-20 discriminative covariance features\n(* BH-FDR q<0.05; red=higher in epilepsy)")
    save(fig, "fig09_top_features")


def fig_mp_deviation():
    df = IN.mp_deviation_by_class(p_max=6, variant=PRIMARY["variant"])
    dcols = [f"delta_{k}" for k in range(1, 7)]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    for ax, center in zip(axes, ["IHBAS", "MAX"]):
        sub = df[df.center == center]
        for lab, name, col in [(1, "Epileptic", "#b62a2a"), (0, "Mimickers", "#2a5fb6")]:
            g = sub[sub.label == lab][dcols]
            mean = g.mean().values; sem = g.sem().values
            ax.errorbar(range(1, 7), mean, yerr=sem, marker="o", capsize=4,
                        label=name, color=col)
        ax.axhline(0, ls="--", c="grey")
        ax.set_xlabel("moment order $k$"); ax.set_title(center)
    axes[0].set_ylabel(r"MP deviation $\Delta_k=\mathrm{tr}(C^k)/N-m_k(\gamma)$")
    axes[0].legend()
    fig.suptitle("Marchenko–Pastur deviation by class (structured signal departs from noise null)")
    save(fig, "fig10_mp_deviation")


def fig_kurtosis_by_order():
    df = IN.kurtosis_by_order(p_max=6, variant=PRIMARY["variant"])
    summ = (df.groupby(["center", "label", "order"])["kurtosis"]
              .agg(["mean", "sem"]).reset_index())
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    for ax, center in zip(axes, ["IHBAS", "MAX"]):
        for lab, name, col in [(1, "Epileptic", "#b62a2a"), (0, "Mimickers", "#2a5fb6")]:
            g = summ[(summ.center == center) & (summ.label == lab)]
            ax.errorbar(g["order"], g["mean"], yerr=g["sem"], marker="o",
                        capsize=4, label=name, color=col)
        ax.set_xlabel("moment order $p$"); ax.set_title(center)
    axes[0].set_ylabel("Trajectory excess kurtosis (SME-diagonal)")
    axes[0].legend()
    fig.suptitle("Excess kurtosis of diagonal moments grows with order (walk-counting)")
    save(fig, "fig11_kurtosis_by_order")


def fig_embedding():
    d = IN.pooled_subject_features("vech", 1, PRIMARY["variant"], "meanstd")
    Xs = StandardScaler().fit_transform(d["X"])
    pca = PCA(n_components=2).fit(Xs); P = pca.transform(Xs)
    lda = LinearDiscriminantAnalysis().fit(Xs, d["y"]); L = lda.transform(Xs).ravel()
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    # PCA by class
    for lab, name, col in [(1, "Epileptic", "#b62a2a"), (0, "Mimickers", "#2a5fb6")]:
        m = d["y"] == lab
        axes[0].scatter(P[m, 0], P[m, 1], s=18, alpha=0.6, label=name, color=col)
    axes[0].set_title("PCA (color = class)")
    axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.0f}%)")
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.0f}%)")
    axes[0].legend()
    # PCA by center
    for c, col in [("IHBAS", "#1b9e77"), ("MAX", "#7570b3")]:
        m = d["center"] == c
        axes[1].scatter(P[m, 0], P[m, 1], s=18, alpha=0.6, label=c, color=col)
    axes[1].set_title("PCA (color = center → domain shift)")
    axes[1].set_xlabel("PC1"); axes[1].legend()
    # LDA 1D histogram by class
    for lab, name, col in [(1, "Epileptic", "#b62a2a"), (0, "Mimickers", "#2a5fb6")]:
        axes[2].hist(L[d["y"] == lab], bins=30, alpha=0.6, label=name, color=col)
    axes[2].set_title("LDA projection (in-sample separability)")
    axes[2].set_xlabel("LD1"); axes[2].legend()
    fig.suptitle("Subject-level SME embeddings: class separability and between-center shift")
    save(fig, "fig12_embedding")


def _roc(ax, cid, label, color):
    if cid not in PRED:
        return
    p = PRED[cid]
    if len(np.unique(p["y_true"])) < 2:
        return
    fpr, tpr, _ = roc_curve(p["y_true"], p["y_score"])
    from sklearn.metrics import auc as _auc
    ax.plot(fpr, tpr, color=color, lw=2, label=f"{label} (AUC={_auc(fpr,tpr):.2f})")


def fig_roc():
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.5))
    # within-center
    _roc(axes[0], "E0a|IHBAS|vech|p1|norm|meanstd|LDA-shrinkage", "IHBAS SME-vech", "#b62a2a")
    _roc(axes[0], "E0a|IHBAS|pocr|p1|norm|meanstd|LDA-shrinkage", "IHBAS POCR", "#e08a1e")
    _roc(axes[0], "E0a|MAX|vech|p1|norm|meanstd|LDA-shrinkage", "MAX SME-vech", "#2a5fb6")
    _roc(axes[0], "E0a|MAX|pocr|p1|norm|meanstd|LDA-shrinkage", "MAX POCR", "#1b9e77")
    axes[0].set_title("Within-center (grouped CV)")
    # cross-center
    _roc(axes[1], "E1|MAX->IHBAS|vech|p1|norm|meanstd|LDA-shrinkage", "MAX→IHBAS vech", "#b62a2a")
    _roc(axes[1], "E1|IHBAS->MAX|vech|p1|norm|meanstd|LDA-shrinkage", "IHBAS→MAX vech", "#2a5fb6")
    _roc(axes[1], "E1|MAX->IHBAS|pocr|p1|norm|meanstd|LDA-shrinkage", "MAX→IHBAS POCR", "#e08a1e")
    axes[1].set_title("Cross-center transfer")
    # pooled held-out
    _roc(axes[2], "E2ho|vech|p1|norm|meanstd|LDA-shrinkage", "Held-out SME-vech", "#b62a2a")
    _roc(axes[2], "E2ho|pocr|p1|norm|meanstd|LDA-shrinkage", "Held-out POCR", "#e08a1e")
    axes[2].set_title("Pooled → official held-out test")
    for ax in axes:
        ax.plot([0, 1], [0, 1], ls="--", c="grey")
        ax.set_xlabel("False positive rate"); ax.legend(fontsize=11)
    axes[0].set_ylabel("True positive rate")
    fig.suptitle("ROC curves: SME-vech vs POCR across evaluation regimes")
    save(fig, "fig13_roc_curves")


def fig_confusion():
    cid = "E2ho|vech|p1|norm|meanstd|LDA-shrinkage"
    if cid not in PRED:
        return
    p = PRED[cid]
    tc = p.get("test_center")
    panels = [("Held-out (overall)", np.ones(len(p["y_true"]), bool))]
    if tc is not None:
        panels += [("Held-out IHBAS", tc == "IHBAS"), ("Held-out MAX", tc == "MAX")]
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 5.5))
    if len(panels) == 1:
        axes = [axes]
    for ax, (title, m) in zip(axes, panels):
        cm = confusion_matrix(p["y_true"][m], p["y_pred"][m], labels=[0, 1])
        ConfusionMatrixDisplay(cm, display_labels=["Mimicker", "Epilepsy"]).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(title)
    fig.suptitle("Confusion matrices on the subject-disjoint held-out test (SME-vech p=2)")
    save(fig, "fig14_confusion_heldout")


def fig_subtype_breakdown():
    # Recompute the pooled subject-grouped CV (fast) so per-prediction groups
    # align with subtype labels.
    d = IN.pooled_subject_features("vech", 1, PRIMARY["variant"], "meanstd")
    g2coarse = {g: c for g, c in zip(d["groups"], d["coarse"])}
    res = EV.subject_cv(d["X"], d["y"], d["groups"],
                        EV.make_classifiers()["LDA-shrinkage"], 5, 2)
    coarse = np.array([g2coarse.get(g, "?") for g in res.groups])
    correct = (res.y_pred == res.y_true)
    rows = []
    for cg in np.unique(coarse):
        m = coarse == cg
        if m.sum() < 8:   # >=4 subjects x 2 repeats
            continue
        rows.append(dict(group=cg, acc=float(correct[m].mean()),
                         n=int(m.sum() // 2)))
    dfm = pd.DataFrame(rows).sort_values("acc")
    fig, ax = plt.subplots(figsize=(11, 6.5))
    colors = ["#b62a2a" if g.startswith("Epi") else "#2a5fb6" for g in dfm["group"]]
    ax.barh(dfm["group"], dfm["acc"], color=colors)
    for y, (_, r) in enumerate(dfm.iterrows()):
        ax.text(r["acc"] + 0.01, y, f"n={r['n']}", va="center", fontsize=11)
    ax.axvline(0.5, ls="--", c="grey")
    ax.set_xlim(0, 1.05); ax.set_xlabel("Per-subject recognition accuracy (pooled CV)")
    ax.set_title("Accuracy by clinical subtype (red=epilepsy, blue=mimicker)")
    save(fig, "fig15_subtype_breakdown")


def fig_calibration():
    fig, ax = plt.subplots(figsize=(7.5, 7))
    for cid, lab, col in [
        ("E2ho|vech|p1|norm|meanstd|LDA-shrinkage", "SME-vech", "#b62a2a"),
        ("E2ho|pocr|p1|norm|meanstd|LDA-shrinkage", "POCR", "#e08a1e")]:
        if cid not in PRED:
            continue
        p = PRED[cid]
        frac, mean = calibration_curve(p["y_true"], p["y_score"], n_bins=8,
                                       strategy="quantile")
        ax.plot(mean, frac, marker="o", label=lab, color=col)
    ax.plot([0, 1], [0, 1], ls="--", c="grey")
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed frequency")
    ax.set_title("Calibration on held-out test")
    ax.legend()
    save(fig, "fig16_calibration")


def main():
    for fn in [fig_representation_ablation, fig_p_ablation, fig_aggregation_heatmap,
               fig_classifier_comparison, fig_coef_channelpair, fig_topomaps,
               fig_moment_order_importance, fig_effect_size_heatmap, fig_top_features,
               fig_mp_deviation, fig_kurtosis_by_order, fig_embedding, fig_roc,
               fig_confusion, fig_subtype_breakdown, fig_calibration]:
        try:
            fn()
        except Exception as e:
            import traceback
            print(f"  [FAIL] {fn.__name__}: {e}")
            traceback.print_exc()
    print("Figures written to", FIG)


if __name__ == "__main__":
    main()
