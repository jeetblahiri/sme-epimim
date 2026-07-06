#!/usr/bin/env python3
"""
run_experiments.py - Full Epilepsy-vs-Mimickers SME experiment matrix.

Produces (under results/):
  tables/E0_representation.csv   projection x order x variant x clf ablation
                                 (subject-level, meanstd aggregation, grouped CV)
  tables/E0_aggregation.csv      aggregation-strategy x clf study (vech p1/p2)
  tables/E0_epoch_vs_subject.csv epoch-level vs decision-aggregated subject metrics
  tables/E1_cross_center.csv     IHBAS<->MAX transfer (both variants, both clfs)
  tables/E2_pooled_heldout.csv   train both -> official held-out test (overall+per-center)
  tables/E2_pooled_cv.csv        pooled subject-grouped CV (both centers)
  tables/stats_*.csv             Wilcoxon / DeLong / McNemar / bootstrap / permutation
  store/predictions.pkl          pooled y/score/pred + fold arrays for every config
                                 (consumed by make_figures.py and the stats tables)

All classifiers are linear; all CV is subject-grouped and stratified.
"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sme_epimim import aggregate as AG
from sme_epimim import data as D
from sme_epimim import evaluate as EV
from sme_epimim import features as F

ROOT = D.HERE
CACHE = ROOT / "results" / "features"
TAB = ROOT / "results" / "tables"
STORE = ROOT / "results" / "store"
for d in (TAB, STORE):
    d.mkdir(parents=True, exist_ok=True)

N_SPLITS, N_REPEATS = 5, 2
CLFS = EV.make_classifiers()
PREDICTIONS: dict = {}   # config_id -> dict of arrays for figures/stats

# --------------------------------------------------------------------------
# Caches and memoised subject-aggregated matrices
# --------------------------------------------------------------------------
_COV: dict = {}
_SUBJ: dict = {}


def cov_cache(center: str, variant: str) -> F.CovCache:
    key = (center, variant)
    if key not in _COV:
        _COV[key] = F.CovCache(center, CACHE, variant=variant)
    return _COV[key]


def subject_matrix(center: str, kind: str, p: int, variant: str, agg: str):
    """Return (Xg, yg, gids, centers, splits) aggregated per subject for a center."""
    key = (center, kind, p, variant, agg)
    if key in _SUBJ:
        return _SUBJ[key]
    cc = cov_cache(center, variant)
    Xe = cc.features(kind, p)
    ge = cc.groups
    go = sorted(np.unique(ge).tolist())
    Xg, gids = AG.aggregate_by_group(Xe, ge, agg, group_order=go)
    _, yg = AG.group_labels(ge, cc.y, go)
    centers = AG.group_meta(ge, np.full(len(ge), center), go)
    splits = AG.group_meta(ge, cc.split, go)
    _SUBJ[key] = (Xg, yg, gids, centers, splits)
    return _SUBJ[key]


def epoch_matrix(center: str, kind: str, p: int, variant: str):
    cc = cov_cache(center, variant)
    return cc.features(kind, p), cc.y, cc.groups, cc.split


def store(cid: str, res: EV.CVResult, extra=None):
    PREDICTIONS[cid] = dict(
        y_true=res.y_true, y_score=res.y_score, y_pred=res.y_pred,
        groups=res.groups,
        fold_balacc=res.fold_array("bal_acc"),
        fold_auc=res.fold_array("auc"),
        fold_f1=res.fold_array("f1_macro"),
        **(extra or {}),
    )


def row_from_cv(res: EV.CVResult, **ident) -> dict:
    pooled = res.pooled()
    point, lo, hi = EV.bootstrap_ci_metric(res.y_true, res.y_score, res.y_pred, "bal_acc")
    r = dict(ident)
    for k in ("bal_acc", "auc", "f1_macro", "acc"):
        m, s = res.agg(k)
        r[f"{k}_mean"] = round(m, 4)
        r[f"{k}_std"] = round(s, 4)
    r["pooled_bal_acc"] = round(pooled["bal_acc"], 4)
    r["pooled_auc"] = round(pooled["auc"], 4)
    r["pooled_sens"] = round(pooled["sensitivity"], 4)
    r["pooled_spec"] = round(pooled["specificity"], 4)
    r["boot_balacc_lo"] = round(lo, 4)
    r["boot_balacc_hi"] = round(hi, 4)
    r["n"] = pooled["n"]
    return r


# ==========================================================================
# E0a  Representation ablation  (subject-level, agg=meanstd)
# ==========================================================================

def e0_representation():
    print("\n=== E0a representation ablation (subject-level, meanstd) ===")
    reps = [("pocr", 1), ("diag", 1), ("diag", 2), ("diag", 3),
            ("rowsum", 2), ("rowsum", 3), ("trace", 5), ("mp", 5),
            ("combined", 3), ("vech", 1), ("vech", 2), ("vech", 3)]
    rows = []
    for center in ["IHBAS", "MAX"]:
        for variant in ["norm", "raw"]:
            for kind, p in reps:
                Xg, yg, gids, _, _ = subject_matrix(center, kind, p, variant, "meanstd")
                for clfn, clf in CLFS.items():
                    res = EV.subject_cv(Xg, yg, gids, clf, N_SPLITS, N_REPEATS)
                    cid = f"E0a|{center}|{kind}|p{p}|{variant}|meanstd|{clfn}"
                    store(cid, res)
                    rows.append(row_from_cv(
                        res, exp="E0a", center=center, kind=kind, p=p,
                        variant=variant, agg="meanstd", clf=clfn, cid=cid))
                print(f"  {center}/{variant}/{kind}p{p} done")
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "E0_representation.csv", index=False)
    return df


# ==========================================================================
# E0b  Aggregation study (fix vech p=1 and p=2, norm)
# ==========================================================================

def e0_aggregation():
    print("\n=== E0b aggregation study (vech, norm) ===")
    rows = []
    for center in ["IHBAS", "MAX"]:
        for p in [1, 2]:
            for agg in AG.FEATURE_STRATEGIES:
                Xg, yg, gids, _, _ = subject_matrix(center, "vech", p, "norm", agg)
                for clfn, clf in CLFS.items():
                    res = EV.subject_cv(Xg, yg, gids, clf, N_SPLITS, N_REPEATS)
                    cid = f"E0b|{center}|vech|p{p}|norm|{agg}|{clfn}"
                    store(cid, res)
                    rows.append(row_from_cv(
                        res, exp="E0b", center=center, kind="vech", p=p,
                        variant="norm", agg=agg, clf=clfn, cid=cid))
            print(f"  {center}/vech p{p} aggregation done")
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "E0_aggregation.csv", index=False)
    return df


# ==========================================================================
# E0c  Epoch-level vs decision-aggregated subject metrics
# ==========================================================================

def e0_epoch_vs_subject():
    print("\n=== E0c epoch-level vs subject decision aggregation ===")
    reps = [("vech", 1), ("vech", 2), ("diag", 3), ("pocr", 1)]
    rows = []
    for center in ["IHBAS", "MAX"]:
        for kind, p in reps:
            Xe, ye, ge, _ = epoch_matrix(center, kind, p, "norm")
            for clfn in ["LogReg-L2", "LDA-shrinkage"]:
                out = EV.epoch_cv(Xe, ye, ge, CLFS[clfn], N_SPLITS, N_REPEATS,
                                  cap_train=150)
                for gran, res in out.items():
                    cid = f"E0c|{center}|{kind}|p{p}|norm|{gran}|{clfn}"
                    store(cid, res)
                    rows.append(row_from_cv(
                        res, exp="E0c", center=center, kind=kind, p=p,
                        variant="norm", granularity=gran, clf=clfn, cid=cid))
            print(f"  {center}/{kind}p{p} epoch+subject done")
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "E0_epoch_vs_subject.csv", index=False)
    return df


# ==========================================================================
# E1  Cross-center transfer
# ==========================================================================

def e1_cross_center():
    print("\n=== E1 cross-center transfer ===")
    reps = [("vech", 1), ("vech", 2), ("diag", 3), ("rowsum", 3), ("pocr", 1)]
    rows = []
    for kind, p in reps:
        for variant in ["norm", "raw"]:
            for agg in ["mean", "meanstd"]:
                Xi, yi, gi, *_ = subject_matrix("IHBAS", kind, p, variant, agg)
                Xm, ym, gm, *_ = subject_matrix("MAX", kind, p, variant, agg)
                for clfn in ["LogReg-L2", "LDA-shrinkage", "LinearSVM"]:
                    for direction, (Xtr, ytr, Xte, yte, gte) in {
                        "IHBAS->MAX": (Xi, yi, Xm, ym, gm),
                        "MAX->IHBAS": (Xm, ym, Xi, yi, gi),
                    }.items():
                        res = EV.fit_eval_subject(Xtr, ytr, Xte, yte, CLFS[clfn])
                        res.groups = gte
                        cid = f"E1|{direction}|{kind}|p{p}|{variant}|{agg}|{clfn}"
                        store(cid, res)
                        m = res.fold_metrics[0]
                        point, lo, hi = EV.bootstrap_ci_metric(
                            res.y_true, res.y_score, res.y_pred, "bal_acc")
                        rows.append(dict(
                            exp="E1", direction=direction, kind=kind, p=p,
                            variant=variant, agg=agg, clf=clfn,
                            bal_acc=round(m["bal_acc"], 4), auc=round(m["auc"], 4),
                            f1_macro=round(m["f1_macro"], 4),
                            sens=round(m["sensitivity"], 4),
                            spec=round(m["specificity"], 4),
                            boot_balacc_lo=round(lo, 4), boot_balacc_hi=round(hi, 4),
                            n=m["n"], cid=cid))
        print(f"  {kind}p{p} cross-center done")
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "E1_cross_center.csv", index=False)
    return df


# ==========================================================================
# E2  Pooled (both centers): held-out official test + pooled grouped CV
# ==========================================================================

def _pool(kind, p, variant, agg):
    """Concatenate subject matrices of both centers with metadata."""
    Xs, ys, gs, cs, sp = [], [], [], [], []
    for center in ["IHBAS", "MAX"]:
        Xg, yg, gid, cen, spl = subject_matrix(center, kind, p, variant, agg)
        Xs.append(Xg); ys.append(yg); gs.append(gid); cs.append(cen); sp.append(spl)
    return (np.vstack(Xs), np.concatenate(ys), np.concatenate(gs),
            np.concatenate(cs), np.concatenate(sp))


def e2_pooled():
    print("\n=== E2 pooled train-both + held-out test ===")
    reps = [("vech", 1), ("vech", 2), ("diag", 3), ("pocr", 1)]
    rows_ho, rows_cv = [], []
    for kind, p in reps:
        for variant in ["norm", "raw"]:
            for agg in ["mean", "meanstd"]:
                X, y, g, cen, spl = _pool(kind, p, variant, agg)
                tr = spl == "Train"; te = spl == "Test"
                for clfn in ["LogReg-L2", "LDA-shrinkage", "LinearSVM"]:
                    # ---- held-out official test (subject-disjoint) ----
                    res = EV.fit_eval_subject(X[tr], y[tr], X[te], y[te], CLFS[clfn])
                    res.groups = g[te]
                    cid = f"E2ho|{kind}|p{p}|{variant}|{agg}|{clfn}"
                    store(cid, res, extra=dict(test_center=cen[te]))
                    m = res.fold_metrics[0]
                    point, lo, hi = EV.bootstrap_ci_metric(
                        res.y_true, res.y_score, res.y_pred, "bal_acc")
                    base = dict(exp="E2ho", kind=kind, p=p, variant=variant,
                                agg=agg, clf=clfn, scope="overall",
                                bal_acc=round(m["bal_acc"], 4), auc=round(m["auc"], 4),
                                f1_macro=round(m["f1_macro"], 4),
                                sens=round(m["sensitivity"], 4),
                                spec=round(m["specificity"], 4),
                                boot_lo=round(lo, 4), boot_hi=round(hi, 4),
                                n=m["n"], cid=cid)
                    rows_ho.append(base)
                    # per-center breakdown on the held-out test
                    for c in ["IHBAS", "MAX"]:
                        mask = cen[te] == c
                        if mask.sum() == 0:
                            continue
                        mc = EV.compute_metrics(res.y_true[mask], res.y_score[mask],
                                                res.y_pred[mask])
                        rows_ho.append(dict(exp="E2ho", kind=kind, p=p, variant=variant,
                                            agg=agg, clf=clfn, scope=c,
                                            bal_acc=round(mc["bal_acc"], 4),
                                            auc=round(mc["auc"], 4),
                                            f1_macro=round(mc["f1_macro"], 4),
                                            sens=round(mc["sensitivity"], 4),
                                            spec=round(mc["specificity"], 4),
                                            boot_lo=np.nan, boot_hi=np.nan,
                                            n=mc["n"], cid=cid))
                    # ---- pooled subject-grouped CV (all subjects) ----
                    res_cv = EV.subject_cv(X, y, g, CLFS[clfn], N_SPLITS, N_REPEATS)
                    cid2 = f"E2cv|{kind}|p{p}|{variant}|{agg}|{clfn}"
                    store(cid2, res_cv)
                    rows_cv.append(row_from_cv(
                        res_cv, exp="E2cv", kind=kind, p=p, variant=variant,
                        agg=agg, clf=clfn, cid=cid2))
        print(f"  {kind}p{p} pooled done")
    pd.DataFrame(rows_ho).to_csv(TAB / "E2_pooled_heldout.csv", index=False)
    pd.DataFrame(rows_cv).to_csv(TAB / "E2_pooled_cv.csv", index=False)
    return rows_ho, rows_cv


# ==========================================================================
# Statistics: SME-vech vs POCR comparisons
# ==========================================================================

def statistics():
    print("\n=== Statistics: SME-vech vs POCR ===")
    rows = []
    # Wilcoxon across folds (within-center, meanstd, LDA): vech p2 vs pocr
    for center in ["IHBAS", "MAX"]:
        for clfn in ["LDA-shrinkage", "LogReg-L2"]:
            a = PREDICTIONS[f"E0a|{center}|vech|p2|norm|meanstd|{clfn}"]
            b = PREDICTIONS[f"E0a|{center}|pocr|p1|norm|meanstd|{clfn}"]
            w_ba = EV.wilcoxon_folds(a["fold_balacc"], b["fold_balacc"])
            w_auc = EV.wilcoxon_folds(a["fold_auc"], b["fold_auc"])
            dl = EV.delong_test(a["y_true"], a["y_score"], b["y_score"])
            rows.append(dict(test="within_CV", center=center, clf=clfn,
                             comp="vech_p2 vs POCR (meanstd)",
                             wilcoxon_balacc_p=round(w_ba["pval"], 4),
                             delta_balacc=round(w_ba["delta"], 4),
                             wilcoxon_auc_p=round(w_auc["pval"], 4),
                             delong_auc_a=round(dl["auc_a"], 4),
                             delong_auc_b=round(dl["auc_b"], 4),
                             delong_p=round(dl["pval"], 5)))
    # Held-out test: DeLong + McNemar vech vs pocr (meanstd, LDA)
    for clfn in ["LDA-shrinkage", "LogReg-L2"]:
        for agg in ["mean", "meanstd"]:
            a = PREDICTIONS.get(f"E2ho|vech|p2|norm|{agg}|{clfn}")
            b = PREDICTIONS.get(f"E2ho|pocr|p1|norm|{agg}|{clfn}")
            if a is None or b is None:
                continue
            dl = EV.delong_test(a["y_true"], a["y_score"], b["y_score"])
            mc = EV.mcnemar_test(a["y_true"], a["y_pred"], b["y_pred"])
            rows.append(dict(test="heldout", center="pooled", clf=clfn,
                             comp=f"vech_p2 vs POCR ({agg})",
                             wilcoxon_balacc_p=np.nan, delta_balacc=np.nan,
                             wilcoxon_auc_p=np.nan,
                             delong_auc_a=round(dl["auc_a"], 4),
                             delong_auc_b=round(dl["auc_b"], 4),
                             delong_p=round(dl["pval"], 5),
                             mcnemar_p=round(mc["pval"], 5),
                             mcnemar_n01=mc["n01"], mcnemar_n10=mc["n10"]))
    # Permutation test vs chance for the primary held-out config
    prim = PREDICTIONS.get("E2ho|vech|p2|norm|meanstd|LDA-shrinkage")
    if prim is not None:
        pt = EV.permutation_test_metric(prim["y_true"], prim["y_score"], prim["y_pred"])
        rows.append(dict(test="permutation_vs_chance", center="pooled-heldout",
                         clf="LDA-shrinkage", comp="vech_p2 balacc>chance",
                         delong_p=round(pt["pval"], 5),
                         delta_balacc=round(pt["observed"] - pt["null_mean"], 4)))
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "stats_vech_vs_pocr.csv", index=False)
    return df


# ==========================================================================
def main():
    e0_representation()
    e0_aggregation()
    e0_epoch_vs_subject()
    e1_cross_center()
    e2_pooled()
    statistics()
    with open(STORE / "predictions.pkl", "wb") as fh:
        pickle.dump(PREDICTIONS, fh)
    print(f"\nSaved {len(PREDICTIONS)} prediction stores -> {STORE/'predictions.pkl'}")
    print("All experiment tables written to", TAB)


if __name__ == "__main__":
    main()
