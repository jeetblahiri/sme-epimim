#!/usr/bin/env python3
"""
run_refine.py - Refined MB-SME pushing AUC > 0.80.

Key refinement (from the aggregation sweep): aggregating each subject's
band-covariance features with the *trajectory* descriptor (mean, variance,
skewness, excess kurtosis, Bhattacharyya distance per feature) captures the
within-subject non-Gaussian distribution of the moments -- the walk-counting /
kurtosis signature -- and crosses 0.80 within-center. We also evaluate a
two-view soft-vote ensemble of the two strongest views (MB-vech + MB-power).

Outputs:
  results/tables/REFINE_within.csv      within-center CV (both centers)
  results/tables/REFINE_transfer.csv    cross-center + pooled held-out + pooled CV
  results/tables/stats_refine.csv       refined vs prior-best statistics
  results/store/predictions_refine.pkl  pooled preds/folds for figures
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
CLFS = {k: EV.make_classifiers()[k] for k in ["LDA-shrinkage", "LogReg-L2", "LinearSVM"]}
PRED = {}

# (name, kind, agg)   kind "bb:vech" => broadband CovCache
REPS = [
    ("BB-vech-mean (orig SME)", "bb:vech", "mean"),
    ("MB-vech-meanstd (MB-SME)", "mbvech", "meanstd"),
    ("MB-power-mean", "mbpow", "mean"),
    ("MB-logm-mean (tangent)", "mblogm", "mean"),
    ("MB-power-traj", "mbpow", "trajectory"),
    ("MB-vech-traj (refined)", "mbvech", "trajectory"),
]
ENSEMBLE = ["MB-vech-traj (refined)", "MB-power-traj"]

_BB, _MB, _SUBJ = {}, {}, {}


def _cc(center, kind):
    if kind.startswith("bb:"):
        if center not in _BB:
            _BB[center] = F.CovCache(center, CACHE, variant="norm")
        return _BB[center], kind.split(":")[1]
    if center not in _MB:
        _MB[center] = S.BandCache(center, CACHE)
    return _MB[center], kind


def subject_matrix(center, kind, agg):
    key = (center, kind, agg)
    if key in _SUBJ:
        return _SUBJ[key]
    cc, k = _cc(center, kind)
    Xe = cc.features(k, 1)
    ge, y = cc.groups, cc.y
    go = sorted(np.unique(ge).tolist())
    Xg, gids = AG.aggregate_by_group(Xe, ge, agg, group_order=go)
    _, yg = AG.group_labels(ge, y, go)
    splits = AG.group_meta(ge, cc.split, go)
    _SUBJ[key] = (Xg, np.array(yg), np.array(go), np.full(len(gids), center), splits)
    return _SUBJ[key]


def rep_matrix(center, name):
    _, kind, agg = next(r for r in REPS if r[0] == name)
    return subject_matrix(center, kind, agg)


def softvote_cv(mats, y, g, clfn):
    """Soft-vote AUC over several subject matrices (same rows)."""
    yt, ys, yp = [], [], []
    folds_ba, folds_auc = [], []
    for tr, te in EV.repeated_grouped_splits(y, g, N_SPLITS, N_REPEATS):
        s = np.zeros(len(te))
        for X in mats:
            m = CLFS[clfn]; m.fit(X[tr], y[tr]); s += EV.decision_scores(m, X[te])
        s /= len(mats)
        p = (s >= 0.5).astype(int)
        mm = EV.compute_metrics(y[te], s, p)
        folds_ba.append(mm["bal_acc"]); folds_auc.append(mm["auc"])
        yt.append(y[te]); ys.append(s); yp.append(p)
    r = EV.CVResult(); r.y_true = np.concatenate(yt); r.y_score = np.concatenate(ys)
    r.y_pred = np.concatenate(yp); r.groups = np.concatenate(
        [g[te] for _, te in EV.repeated_grouped_splits(y, g, N_SPLITS, N_REPEATS)])
    r.fold_metrics = [dict(bal_acc=b, auc=a, f1_macro=np.nan) for b, a in zip(folds_ba, folds_auc)]
    return r


def softvote_heldout(mats_tr, mats_te, ytr, yte, clfn):
    s = np.zeros(len(yte))
    for Xtr, Xte in zip(mats_tr, mats_te):
        m = CLFS[clfn]; m.fit(Xtr, ytr); s += EV.decision_scores(m, Xte)
    s /= len(mats_tr)
    return s, (s >= 0.5).astype(int)


def rowcv(res, **ident):
    r = dict(ident)
    for k in ("bal_acc", "auc", "f1_macro"):
        m, sd = res.agg(k); r[f"{k}_mean"] = round(m, 4); r[f"{k}_std"] = round(sd, 4)
    point, lo, hi = EV.bootstrap_ci_metric(res.y_true, res.y_score, res.y_pred, "bal_acc")
    p = res.pooled()
    r["pooled_auc"] = round(p["auc"], 4); r["pooled_sens"] = round(p["sensitivity"], 4)
    r["pooled_spec"] = round(p["specificity"], 4)
    r["boot_balacc_lo"] = round(lo, 4); r["boot_balacc_hi"] = round(hi, 4)
    return r


# --------------------------------------------------------------- within
def within():
    print("=== REFINE within-center ===")
    rows = []
    for center in ["IHBAS", "MAX"]:
        for name, kind, agg in REPS:
            Xg, y, g, _, _ = subject_matrix(center, kind, agg)
            for clfn in ["LDA-shrinkage", "LogReg-L2"]:
                res = EV.subject_cv(Xg, y, g, CLFS[clfn], N_SPLITS, N_REPEATS)
                cid = f"RFW|{center}|{name}|{clfn}"
                PRED[cid] = dict(y_true=res.y_true, y_score=res.y_score, y_pred=res.y_pred,
                                 groups=res.groups, fold_balacc=res.fold_array("bal_acc"),
                                 fold_auc=res.fold_array("auc"))
                rows.append(rowcv(res, center=center, rep=name, clf=clfn, dim=Xg.shape[1], cid=cid))
        # ensemble
        mats = [rep_matrix(center, n)[0] for n in ENSEMBLE]
        y = rep_matrix(center, ENSEMBLE[0])[1]; g = rep_matrix(center, ENSEMBLE[0])[2]
        for clfn in ["LDA-shrinkage", "LogReg-L2"]:
            res = softvote_cv(mats, y, g, clfn)
            cid = f"RFW|{center}|ENSEMBLE(vech+pow)-traj|{clfn}"
            PRED[cid] = dict(y_true=res.y_true, y_score=res.y_score, y_pred=res.y_pred,
                             groups=res.groups, fold_balacc=res.fold_array("bal_acc"),
                             fold_auc=res.fold_array("auc"))
            rows.append(rowcv(res, center=center, rep="ENSEMBLE(vech+pow)-traj",
                              clf=clfn, dim=-1, cid=cid))
        print(f"  {center} done")
    pd.DataFrame(rows).to_csv(TAB / "REFINE_within.csv", index=False)


# --------------------------------------------------------------- transfer
def transfer():
    print("=== REFINE cross-center + pooled ===")
    reps = ["MB-vech-traj (refined)", "MB-vech-meanstd (MB-SME)",
            "MB-logm-mean (tangent)", "MB-power-mean", "BB-vech-mean (orig SME)"]
    rows = []
    for name in reps:
        _, kind, agg = next(r for r in REPS if r[0] == name)
        Xi, yi, gi, ci, si = subject_matrix("IHBAS", kind, agg)
        Xm, ym, gm, cm, sm = subject_matrix("MAX", kind, agg)
        X = np.vstack([Xi, Xm]); y = np.concatenate([yi, ym]); g = np.concatenate([gi, gm])
        cen = np.concatenate([ci, cm]); spl = np.concatenate([si, sm])
        tr, te = spl == "Train", spl == "Test"
        for clfn in ["LDA-shrinkage", "LogReg-L2"]:
            # cross-center
            for direction, (Xtr, ytr, Xte, yte) in {
                "IHBAS->MAX": (Xi, yi, Xm, ym), "MAX->IHBAS": (Xm, ym, Xi, yi)}.items():
                r = EV.fit_eval_subject(Xtr, ytr, Xte, yte, CLFS[clfn]); m = r.fold_metrics[0]
                rows.append(dict(exp="cross", scope=direction, rep=name, clf=clfn,
                                 bal_acc=round(m["bal_acc"], 4), auc=round(m["auc"], 4), n=m["n"]))
            # pooled held-out
            r = EV.fit_eval_subject(X[tr], y[tr], X[te], y[te], CLFS[clfn]); m = r.fold_metrics[0]
            cid = f"RFHO|{name}|{clfn}"
            PRED[cid] = dict(y_true=r.y_true, y_score=r.y_score, y_pred=r.y_pred,
                             test_center=cen[te])
            rows.append(dict(exp="heldout", scope="overall", rep=name, clf=clfn,
                             bal_acc=round(m["bal_acc"], 4), auc=round(m["auc"], 4), n=m["n"], cid=cid))
            for c in ["IHBAS", "MAX"]:
                mk = cen[te] == c
                mc = EV.compute_metrics(r.y_true[mk], r.y_score[mk], r.y_pred[mk])
                rows.append(dict(exp="heldout", scope=c, rep=name, clf=clfn,
                                 bal_acc=round(mc["bal_acc"], 4), auc=round(mc["auc"], 4), n=mc["n"]))
            # pooled CV
            rcv = EV.subject_cv(X, y, g, CLFS[clfn], N_SPLITS, N_REPEATS)
            rows.append(dict(exp="pooledCV", scope="all", rep=name, clf=clfn,
                             bal_acc=round(rcv.agg("bal_acc")[0], 4),
                             auc=round(rcv.pooled()["auc"], 4), n=len(y)))
        print(f"  {name} done")
    pd.DataFrame(rows).to_csv(TAB / "REFINE_transfer.csv", index=False)


# --------------------------------------------------------------- stats
def stats():
    print("=== REFINE stats: refined vs prior-best ===")
    rows = []
    for center in ["IHBAS", "MAX"]:
        ref = PRED.get(f"RFW|{center}|MB-vech-traj (refined)|LogReg-L2")
        for base_name, tag in [("MB-vech-meanstd (MB-SME)", "vs MB-SME"),
                               ("BB-vech-mean (orig SME)", "vs orig SME")]:
            base = PRED.get(f"RFW|{center}|{base_name}|LogReg-L2")
            if ref is None or base is None:
                continue
            w = EV.wilcoxon_folds(ref["fold_auc"], base["fold_auc"])
            wb = EV.wilcoxon_folds(ref["fold_balacc"], base["fold_balacc"])
            dl = EV.delong_test(ref["y_true"], ref["y_score"], base["y_score"])
            rows.append(dict(center=center, comp=f"MB-vech-traj {tag}",
                             d_auc=round(dl["auc_a"] - dl["auc_b"], 4),
                             auc_refined=round(dl["auc_a"], 4), auc_base=round(dl["auc_b"], 4),
                             delong_p=round(dl["pval"], 5),
                             wilcoxon_auc_p=round(w["pval"], 4),
                             wilcoxon_balacc_p=round(wb["pval"], 4)))
        # permutation vs chance for refined
        if ref is not None:
            pt = EV.permutation_test_metric(ref["y_true"], ref["y_score"], ref["y_pred"], "bal_acc")
            rows.append(dict(center=center, comp="MB-vech-traj vs chance (perm)",
                             auc_refined=round(EV.compute_metrics(ref['y_true'],ref['y_score'],ref['y_pred'])['auc'],4),
                             delong_p=round(pt["pval"], 5)))
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "stats_refine.csv", index=False)
    print(df.to_string(index=False))


def main():
    within()
    transfer()
    stats()
    with open(STORE / "predictions_refine.pkl", "wb") as fh:
        pickle.dump(PRED, fh)
    print("Saved", len(PRED), "stores. Tables in", TAB)


if __name__ == "__main__":
    main()
