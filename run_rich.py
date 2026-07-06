#!/usr/bin/env python3
"""
run_rich.py - Multiband Spectral Moment Embedding (MB-SME) experiments.

Compares the enriched MB-SME representations against the broadband SME-vech
baseline, using the SAME subject-grouped CV / cross-center / pooled-held-out
protocols and the SAME linear classifiers as run_experiments.py.

Outputs:
  results/tables/RICH_within.csv        within-center CV (both centers)
  results/tables/RICH_cross_pooled.csv  cross-center transfer + pooled held-out + pooled CV
  results/tables/stats_rich.csv         MB-SME vs broadband baseline statistics
  results/store/predictions_rich.pkl    pooled preds/folds for figures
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
from sme_epimim import spectral as S

CACHE = D.HERE / "results" / "features"
TAB = D.HERE / "results" / "tables"
STORE = D.HERE / "results" / "store"
N_SPLITS, N_REPEATS = 5, 2
CLFS = {k: EV.make_classifiers()[k] for k in ["LogReg-L2", "LDA-shrinkage", "LinearSVM"]}
PRED = {}

# representations: (name, source, kind, p)  source in {"bb","mb"}
REPS = [
    ("BB-vech (baseline)", "bb", "vech", 1),
    ("MB-power",           "mb", "mbpow", 1),
    ("MB-connectivity",    "mb", "mbconn", 1),
    ("MB-full (conn+pow)", "mb", "mbfull", 1),
    ("MB-vech",            "mb", "mbvech", 1),
    ("MB-logm (tangent)",  "mb", "mblogm", 1),
]

_BB = {}
_MB = {}


def bb_cache(center):
    if center not in _BB:
        _BB[center] = F.CovCache(center, CACHE, variant="norm")
    return _BB[center]


def mb_cache(center):
    if center not in _MB:
        _MB[center] = S.BandCache(center, CACHE)
    return _MB[center]


def epoch_features(center, source, kind, p):
    if source == "bb":
        cc = bb_cache(center)
        return cc.features(kind, p), cc.y, cc.groups, cc.split
    cc = mb_cache(center)
    return cc.features(kind, p), cc.y, cc.groups, cc.split


_SUBJ = {}


def subject_matrix(center, source, kind, p, agg):
    key = (center, source, kind, p, agg)
    if key in _SUBJ:
        return _SUBJ[key]
    Xe, ye, ge, sp = epoch_features(center, source, kind, p)
    go = sorted(np.unique(ge).tolist())
    Xg, gids = AG.aggregate_by_group(Xe, ge, agg, group_order=go)
    _, yg = AG.group_labels(ge, ye, go)
    splits = AG.group_meta(ge, sp, go)
    cen = np.full(len(gids), center)
    _SUBJ[key] = (Xg, yg, gids, cen, splits)
    return _SUBJ[key]


def row(res, **ident):
    r = dict(ident)
    for k in ("bal_acc", "auc", "f1_macro"):
        m, s = res.agg(k)
        r[f"{k}_mean"] = round(m, 4); r[f"{k}_std"] = round(s, 4)
    p = res.pooled()
    r["pooled_auc"] = round(p["auc"], 4)
    r["pooled_sens"] = round(p["sensitivity"], 4)
    r["pooled_spec"] = round(p["specificity"], 4)
    return r


# ---------------------------------------------------------------- within-center
def within():
    print("=== RICH within-center ===")
    rows = []
    for center in ["IHBAS", "MAX"]:
        for name, src, kind, p in REPS:
            for agg in ["mean", "meanstd"]:
                Xg, yg, gids, _, _ = subject_matrix(center, src, kind, p, agg)
                for clfn, clf in CLFS.items():
                    res = EV.subject_cv(Xg, yg, gids, clf, N_SPLITS, N_REPEATS)
                    cid = f"RW|{center}|{name}|{agg}|{clfn}"
                    PRED[cid] = dict(y_true=res.y_true, y_score=res.y_score,
                                     y_pred=res.y_pred, groups=res.groups,
                                     fold_balacc=res.fold_array("bal_acc"),
                                     fold_auc=res.fold_array("auc"))
                    rows.append(row(res, center=center, rep=name, kind=kind,
                                    agg=agg, clf=clfn, dim=Xg.shape[1], cid=cid))
            print(f"  {center}/{name} done")
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "RICH_within.csv", index=False)
    return df


# --------------------------------------------------- cross-center + pooled
def pooled_subject(source, kind, p, agg):
    Xs, ys, gs, cs, ss = [], [], [], [], []
    for center in ["IHBAS", "MAX"]:
        Xg, yg, gid, cen, spl = subject_matrix(center, source, kind, p, agg)
        Xs.append(Xg); ys.append(yg); gs.append(gid); cs.append(cen); ss.append(spl)
    return (np.vstack(Xs), np.concatenate(ys), np.concatenate(gs),
            np.concatenate(cs), np.concatenate(ss))


def cross_and_pooled():
    print("=== RICH cross-center + pooled ===")
    rows = []
    for name, src, kind, p in REPS:
        for agg in ["mean", "meanstd"]:
            Xi, yi, gi, *_ = subject_matrix("IHBAS", src, kind, p, agg)
            Xm, ym, gm, *_ = subject_matrix("MAX", src, kind, p, agg)
            X, y, g, cen, spl = pooled_subject(src, kind, p, agg)
            tr, te = spl == "Train", spl == "Test"
            for clfn in ["LDA-shrinkage", "LogReg-L2"]:
                # cross-center
                for direction, (Xtr, ytr, Xte, yte, gte, cte) in {
                    "IHBAS->MAX": (Xi, yi, Xm, ym, gm, np.full(len(ym), "MAX")),
                    "MAX->IHBAS": (Xm, ym, Xi, yi, gi, np.full(len(yi), "IHBAS")),
                }.items():
                    r = EV.fit_eval_subject(Xtr, ytr, Xte, yte, CLFS[clfn])
                    m = r.fold_metrics[0]
                    rows.append(dict(exp="cross", scope=direction, rep=name, agg=agg,
                                     clf=clfn, bal_acc=round(m["bal_acc"], 4),
                                     auc=round(m["auc"], 4), n=m["n"]))
                # pooled held-out (overall + per center)
                r = EV.fit_eval_subject(X[tr], y[tr], X[te], y[te], CLFS[clfn])
                cid = f"HO|{name}|{agg}|{clfn}"
                PRED[cid] = dict(y_true=r.y_true, y_score=r.y_score, y_pred=r.y_pred,
                                 test_center=cen[te])
                m = r.fold_metrics[0]
                rows.append(dict(exp="heldout", scope="overall", rep=name, agg=agg,
                                 clf=clfn, bal_acc=round(m["bal_acc"], 4),
                                 auc=round(m["auc"], 4), n=m["n"], cid=cid))
                for c in ["IHBAS", "MAX"]:
                    mask = cen[te] == c
                    mc = EV.compute_metrics(r.y_true[mask], r.y_score[mask], r.y_pred[mask])
                    rows.append(dict(exp="heldout", scope=c, rep=name, agg=agg, clf=clfn,
                                     bal_acc=round(mc["bal_acc"], 4),
                                     auc=round(mc["auc"], 4), n=mc["n"]))
                # pooled grouped CV
                rcv = EV.subject_cv(X, y, g, CLFS[clfn], N_SPLITS, N_REPEATS)
                rows.append(dict(exp="pooledCV", scope="all", rep=name, agg=agg, clf=clfn,
                                 bal_acc=round(rcv.agg("bal_acc")[0], 4),
                                 auc=round(rcv.pooled()["auc"], 4), n=len(y)))
        print(f"  {name} done")
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "RICH_cross_pooled.csv", index=False)
    return df


# ----------------------------------------------------------------- statistics
def stats():
    print("=== RICH stats: MB-SME vs broadband baseline ===")
    rows = []
    for center in ["IHBAS", "MAX"]:
        base = PRED.get(f"RW|{center}|BB-vech (baseline)|meanstd|LDA-shrinkage")
        for name in ["MB-full (conn+pow)", "MB-connectivity", "MB-vech", "MB-logm (tangent)"]:
            a = PRED.get(f"RW|{center}|{name}|meanstd|LDA-shrinkage")
            if a is None or base is None:
                continue
            w = EV.wilcoxon_folds(a["fold_balacc"], base["fold_balacc"])
            dl = EV.delong_test(a["y_true"], a["y_score"], base["y_score"])
            rows.append(dict(center=center, comp=f"{name} vs BB-vech (meanstd,LDA)",
                             delta_balacc=round(w["delta"], 4),
                             wilcoxon_p=round(w["pval"], 4),
                             auc_mb=round(dl["auc_a"], 4), auc_bb=round(dl["auc_b"], 4),
                             delong_p=round(dl["pval"], 5)))
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "stats_rich.csv", index=False)
    print(df.to_string(index=False))
    return df


def main():
    within()
    cross_and_pooled()
    stats()
    with open(STORE / "predictions_rich.pkl", "wb") as fh:
        pickle.dump(PRED, fh)
    print("Saved", len(PRED), "stores. Tables in", TAB)


if __name__ == "__main__":
    main()
