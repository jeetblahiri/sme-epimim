#!/usr/bin/env python3
"""Regenerate SME-vech vs POCR statistics from the saved predictions, covering
both the headline order p=1 and p=2. Overwrites results/tables/stats_vech_vs_pocr.csv."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from sme_epimim import data as D
from sme_epimim import evaluate as EV

STORE = D.HERE / "results" / "store"
TAB = D.HERE / "results" / "tables"
PRED = pickle.load(open(STORE / "predictions.pkl", "rb"))

rows = []
# Within-center grouped CV: Wilcoxon (folds) + DeLong (pooled CV preds)
for center in ["IHBAS", "MAX"]:
    for clf in ["LDA-shrinkage", "LogReg-L2"]:
        for p in [1, 2]:
            a = PRED.get(f"E0a|{center}|vech|p{p}|norm|meanstd|{clf}")
            b = PRED.get(f"E0a|{center}|pocr|p1|norm|meanstd|{clf}")
            if a is None or b is None:
                continue
            wba = EV.wilcoxon_folds(a["fold_balacc"], b["fold_balacc"])
            wau = EV.wilcoxon_folds(a["fold_auc"], b["fold_auc"])
            dl = EV.delong_test(a["y_true"], a["y_score"], b["y_score"])
            rows.append(dict(test="within_CV", center=center, clf=clf,
                             comp=f"vech_p{p} vs POCR (meanstd)",
                             wilcoxon_balacc_p=round(wba["pval"], 4),
                             delta_balacc=round(wba["delta"], 4),
                             wilcoxon_auc_p=round(wau["pval"], 4),
                             delong_auc_vech=round(dl["auc_a"], 4),
                             delong_auc_pocr=round(dl["auc_b"], 4),
                             delong_p=round(dl["pval"], 5)))

# Held-out: DeLong + McNemar (p=1, both aggregations)
for clf in ["LDA-shrinkage", "LogReg-L2", "LinearSVM"]:
    for agg in ["mean", "meanstd"]:
        for p in [1, 2]:
            a = PRED.get(f"E2ho|vech|p{p}|norm|{agg}|{clf}")
            b = PRED.get(f"E2ho|pocr|p1|norm|{agg}|{clf}")
            if a is None or b is None:
                continue
            dl = EV.delong_test(a["y_true"], a["y_score"], b["y_score"])
            mc = EV.mcnemar_test(a["y_true"], a["y_pred"], b["y_pred"])
            rows.append(dict(test="heldout", center="pooled", clf=clf,
                             comp=f"vech_p{p} vs POCR ({agg})",
                             delong_auc_vech=round(dl["auc_a"], 4),
                             delong_auc_pocr=round(dl["auc_b"], 4),
                             delong_p=round(dl["pval"], 5),
                             mcnemar_p=round(mc["pval"], 5),
                             mcnemar_n01=mc["n01"], mcnemar_n10=mc["n10"]))

# Permutation vs chance for headline held-out configs (p=1)
for clf in ["LDA-shrinkage", "LogReg-L2"]:
    pr = PRED.get(f"E2ho|vech|p1|norm|meanstd|{clf}")
    if pr is not None:
        pt = EV.permutation_test_metric(pr["y_true"], pr["y_score"], pr["y_pred"])
        rows.append(dict(test="permutation_vs_chance", center="pooled-heldout",
                         clf=clf, comp="vech_p1 balacc>chance",
                         delong_p=round(pt["pval"], 5),
                         delta_balacc=round(pt["observed"] - pt["null_mean"], 4)))

df = pd.DataFrame(rows)
df.to_csv(TAB / "stats_vech_vs_pocr.csv", index=False)
print(df.to_string(index=False))
