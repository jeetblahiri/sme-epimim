#!/usr/bin/env python3
"""
make_figures_multiseed.py - Multi-seed stability figure + LaTeX stats tables.
Run after run_multiseed.py.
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

from sme_epimim import data as D

TAB = D.HERE / "results" / "tables"
TEX = TAB / "latex"
FIG = D.HERE / "results" / "figures"
TEX.mkdir(parents=True, exist_ok=True)

ORDER = ["orig SME (BB-vech)", "MB-SME (vech-meanstd)", "MB-power",
         "MB-vech-traj (refined)", "ENSEMBLE-traj"]
COL = {"orig SME (BB-vech)": "#999999", "MB-SME (vech-meanstd)": "#66c2a5",
       "MB-power": "#fdae61", "MB-vech-traj (refined)": "#d53e4f",
       "ENSEMBLE-traj": "#5e4fa2"}


def fig_stability():
    df = pd.read_csv(TAB / "MULTISEED_main.csv")
    df = df[df.clf == "LogReg-L2"]
    settings = [("IHBAS", "IHBAS (within CV)"), ("MAX", "MAX (within CV)"),
                ("POOLED", "Pooled (grouped CV)")]
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.5), sharey=True)
    for ax, (skey, title) in zip(axes, settings):
        d = df[df.setting == skey].set_index("rep").reindex(ORDER).dropna(how="all")
        x = np.arange(len(d))
        means = d["auc_mean"].values; sds = d["auc_sd"].values
        lo = d["auc_mean"].values - d["auc_min"].values
        hi = d["auc_max"].values - d["auc_mean"].values
        ax.bar(x, means, color=[COL[r] for r in d.index], alpha=0.85,
               yerr=sds, capsize=5, error_kw=dict(lw=2, ecolor="black"))
        # min-max whiskers (lighter)
        ax.errorbar(x, means, yerr=[lo, hi], fmt="none", ecolor="grey",
                    elinewidth=1, capsize=8, alpha=0.7)
        ax.axhline(0.80, ls="--", c="black", lw=1.5)
        ax.axhline(0.5, ls=":", c="grey")
        ax.set_xticks(x)
        ax.set_xticklabels([r.split(" (")[0].replace("MB-", "MB-\n") for r in d.index],
                           rotation=0, fontsize=10)
        ax.set_title(title); ax.set_ylim(0.5, 0.88)
        for xi, m in zip(x, means):
            ax.text(xi, 0.515, f"{m:.3f}", ha="center", fontsize=9)
    axes[0].set_ylabel("ROC-AUC across 10 seeds\n(bar=mean±s.d., grey whisker=min–max)")
    fig.suptitle("Multi-seed stability: AUC over 10 independent 5-fold partitions (LogReg-L2)",
                 fontsize=16)
    fig.tight_layout()
    fig.savefig(FIG / "figS1_multiseed_stability.png", dpi=150, bbox_inches="tight")
    fig.savefig(FIG / "figS1_multiseed_stability.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  wrote figS1_multiseed_stability")


def latex_main():
    df = pd.read_csv(TAB / "MULTISEED_main.csv")
    df = df[df.clf == "LogReg-L2"]
    lines = [r"\begin{table}[ht]", r"\centering",
             r"\caption{\label{tab:multiseed}Multi-seed stability (10 independent "
             r"subject-grouped 5-fold partitions, LogReg-L2). AUC reported as "
             r"mean$\pm$s.d.\ across seeds with [min, max] range.}",
             r"\begin{tabular}{lll}", r"\toprule",
             r"Setting & Representation & ROC-AUC (mean$\pm$sd) [min, max] \\", r"\midrule"]
    for skey in ["IHBAS", "MAX", "POOLED"]:
        d = df[df.setting == skey].set_index("rep").reindex(ORDER).dropna(how="all")
        for i, (rep, r) in enumerate(d.iterrows()):
            setlab = skey if i == 0 else ""
            name = rep.replace("_", "\\_")
            lines.append(f"{setlab} & {name} & "
                         f"{r['auc_mean']:.3f}$\\pm${r['auc_sd']:.3f} "
                         f"[{r['auc_min']:.3f}, {r['auc_max']:.3f}] \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    (TEX / "tab_multiseed.tex").write_text("\n".join(lines))
    print("  wrote latex/tab_multiseed.tex")


def latex_sig():
    df = pd.read_csv(TAB / "MULTISEED_significance.csv")
    df = df[df.clf == "LogReg-L2"]
    lines = [r"\begin{table}[ht]", r"\centering",
             r"\caption{\label{tab:multiseed_sig}Seed-level significance of the "
             r"refined model (MB-vech-traj) over baselines: mean $\Delta$AUC across "
             r"10 seeds, one-sided seed-paired Wilcoxon $p$ (refined $>$ baseline), "
             r"and the fraction of seeds with a significant DeLong test.}",
             r"\begin{tabular}{llrrr}", r"\toprule",
             r"Setting & Comparison & mean $\Delta$AUC & Wilcoxon $p$ & DeLong sig.\ frac. \\",
             r"\midrule"]
    for _, r in df.iterrows():
        comp = r["comparison"].replace("refined vs ", "vs ").replace("_", "\\_")
        lines.append(f"{r['setting']} & {comp} & {r['mean_dAUC']:+.3f} & "
                     f"{r['seedpaired_wilcoxon_p']:.4f} & {r['frac_seeds_DeLong_sig']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TEX / "tab_multiseed_sig.tex").write_text("\n".join(lines))
    print("  wrote latex/tab_multiseed_sig.tex")


def main():
    for fn in [fig_stability, latex_main, latex_sig]:
        try:
            fn()
        except Exception as e:
            import traceback; print(f"  [FAIL] {fn.__name__}: {e}"); traceback.print_exc()


if __name__ == "__main__":
    main()
