#!/usr/bin/env python3
"""
run_clinical.py - Clinical-grade reporting and confound probes for SME.

(1) Operating points: train-fold-selected thresholds (Youden / high-sensitivity /
    high-specificity) applied to held-out folds -> sensitivity, specificity,
    PPV, NPV (at cohort and clinical prevalences) with bootstrap CIs; plus
    decision-curve analysis (net benefit vs treat-all / treat-none).
(2) Leave-one-center-out transfer with threshold recalibration AND unsupervised
    feature recalibration (refit the scaler on the unlabelled target) to
    decompose whether the cross-center failure is a threshold or a
    feature-distribution problem.
(3) Subtype-concentration confound probe: per-subtype recognition + mean
    P(epilepsy), and a drop-the-easy-subtype sensitivity analysis (does AUC
    collapse when PNES, or generalized epilepsy, is removed?).

Headline model: refined MB-vech trajectory + LogReg-L2 (predict_proba).
Outputs: results/tables/CLINICAL_*.csv, results/store/predictions_clinical.pkl
"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, balanced_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sme_epimim import aggregate as AG
from sme_epimim import data as D
from sme_epimim import evaluate as EV
from sme_epimim import interpret as IN
from sme_epimim import spectral as S

CACHE = D.HERE / "results" / "features"
TAB = D.HERE / "results" / "tables"
STORE = D.HERE / "results" / "store"
SEED = 42
PRED = {}

_MB, _SUBJ = {}, {}


def mbcache(center):
    _MB.setdefault(center, S.BandCache(center, CACHE))
    return _MB[center]


def subj(center, kind, agg):
    key = (center, kind, agg)
    if key in _SUBJ:
        return _SUBJ[key]
    cc = mbcache(center); ge, y = cc.groups, cc.y
    go = sorted(np.unique(ge).tolist())
    Xg, gids = AG.aggregate_by_group(cc.features(kind, 1), ge, agg, group_order=go)
    _, yg = AG.group_labels(ge, y, go)
    # coarse subtype per subject
    rec = cc.recordings
    g2sub = {f"{center}::{s}": t for s, t in zip(rec["subject"], rec["subtype"].fillna(""))}
    g2cls = {f"{center}::{s}": cl for s, cl in zip(rec["subject"], rec["cls"])}
    coarse = np.array([IN.coarse_subtype(g2sub.get(g, ""), g2cls.get(g, "")) for g in go])
    _SUBJ[key] = (Xg, np.array(yg), np.array(go), coarse)
    return _SUBJ[key]


def pooled(kind, agg):
    Xs, ys, gs, cs, cen = [], [], [], [], []
    for c in ["IHBAS", "MAX"]:
        X, y, g, co = subj(c, kind, agg)
        Xs.append(X); ys.append(y); gs.append(g); cs.append(co); cen.append(np.full(len(g), c))
    return (np.vstack(Xs), np.concatenate(ys), np.concatenate(gs),
            np.concatenate(cs), np.concatenate(cen))


def logreg():
    return Pipeline([("sc", StandardScaler()),
                     ("clf", LogisticRegression(penalty="l2", C=1.0, class_weight="balanced",
                                                max_iter=5000, random_state=SEED))])


# ---- metric helpers ----
def sens_spec_ppv_npv(y, pred):
    tp = int(np.sum((pred == 1) & (y == 1))); fn = int(np.sum((pred == 0) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0))); fp = int(np.sum((pred == 1) & (y == 0)))
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    ppv = tp / (tp + fp) if tp + fp else np.nan
    npv = tn / (tn + fn) if tn + fn else np.nan
    return sens, spec, ppv, npv


def ppv_npv_at_prev(sens, spec, prev):
    ppv = sens * prev / (sens * prev + (1 - spec) * (1 - prev) + 1e-12)
    npv = spec * (1 - prev) / (spec * (1 - prev) + (1 - sens) * prev + 1e-12)
    return ppv, npv


def threshold_on_train(yt, pt, rule):
    fpr, tpr, thr = roc_curve(yt, pt)
    if rule == "youden":
        return thr[np.argmax(tpr - fpr)]
    if rule == "sens90":
        ok = np.where(tpr >= 0.90)[0]
        return thr[ok[0]] if len(ok) else thr[-1]
    if rule == "spec90":
        ok = np.where((1 - fpr) >= 0.90)[0]
        return thr[ok[-1]] if len(ok) else thr[0]
    return 0.5


# ============================================================ Analysis 1
def analysis1_operating_points():
    print("=== Analysis 1: operating points + DCA ===")
    rows, dca_rows = [], []
    for setting, builder in [("IHBAS", lambda: subj("IHBAS", "mbvech", "trajectory")[:3]),
                             ("MAX", lambda: subj("MAX", "mbvech", "trajectory")[:3]),
                             ("POOLED", lambda: pooled("mbvech", "trajectory")[:3])]:
        X, y, g = builder()
        prev = float(np.mean(y))
        # collect OOF probabilities + per-rule test predictions
        oof_y, oof_p = [], []
        rule_pred = {r: ([], []) for r in ["youden", "sens90", "spec90"]}
        for tr, te in EV.repeated_grouped_splits(y, g, 5, 2, SEED):
            # Platt-calibrated probabilities (the raw L2-LogReg probs on 4750-d
            # trajectory features saturate; calibration restores a usable
            # sensitivity/specificity trade-off and valid decision curves).
            clf = CalibratedClassifierCV(logreg(), method="sigmoid", cv=3)
            clf.fit(X[tr], y[tr])
            ptr = clf.predict_proba(X[tr])[:, 1]; pte = clf.predict_proba(X[te])[:, 1]
            oof_y.append(y[te]); oof_p.append(pte)
            for r in rule_pred:
                t = threshold_on_train(y[tr], ptr, r)
                rule_pred[r][0].append(y[te]); rule_pred[r][1].append((pte >= t).astype(int))
        oof_y = np.concatenate(oof_y); oof_p = np.concatenate(oof_p)
        auc = roc_auc_score(oof_y, oof_p)
        PRED[f"clin1|{setting}"] = dict(y=oof_y, p=oof_p, prev=prev)
        for r in rule_pred:
            yy = np.concatenate(rule_pred[r][0]); pp = np.concatenate(rule_pred[r][1])
            sens, spec, ppv, npv = sens_spec_ppv_npv(yy, pp)
            # bootstrap CI on sens/spec
            rng = np.random.default_rng(SEED); bs_sens, bs_spec = [], []
            for _ in range(1000):
                idx = rng.integers(0, len(yy), len(yy))
                s1, s2, _, _ = sens_spec_ppv_npv(yy[idx], pp[idx]); bs_sens.append(s1); bs_spec.append(s2)
            ppv70, npv70 = ppv_npv_at_prev(sens, spec, 0.70)
            rows.append(dict(setting=setting, rule=r, auc=round(auc, 3), prevalence=round(prev, 2),
                             sensitivity=round(sens, 3), specificity=round(spec, 3),
                             sens_lo=round(np.nanpercentile(bs_sens, 2.5), 3),
                             sens_hi=round(np.nanpercentile(bs_sens, 97.5), 3),
                             spec_lo=round(np.nanpercentile(bs_spec, 2.5), 3),
                             spec_hi=round(np.nanpercentile(bs_spec, 97.5), 3),
                             PPV_cohort=round(ppv, 3), NPV_cohort=round(npv, 3),
                             PPV_prev70=round(ppv70, 3), NPV_prev70=round(npv70, 3)))
        # decision curve
        for pt in np.round(np.arange(0.05, 0.66, 0.05), 2):
            pred = (oof_p >= pt).astype(int); n = len(oof_y)
            tp = np.sum((pred == 1) & (oof_y == 1)); fp = np.sum((pred == 1) & (oof_y == 0))
            nb_model = tp / n - (fp / n) * (pt / (1 - pt))
            nb_all = prev - (1 - prev) * (pt / (1 - pt))
            dca_rows.append(dict(setting=setting, pt=pt, nb_model=round(nb_model, 4),
                                 nb_all=round(nb_all, 4), nb_none=0.0))
        print(f"  {setting}: AUC={auc:.3f}, prev={prev:.2f}")
    pd.DataFrame(rows).to_csv(TAB / "CLINICAL_operating_points.csv", index=False)
    pd.DataFrame(dca_rows).to_csv(TAB / "CLINICAL_dca.csv", index=False)


# ============================================================ Analysis 2
def analysis2_loco_calibration():
    print("=== Analysis 2: LOCO + threshold/feature recalibration ===")
    rows = []
    for rep, (kind, agg) in [("MB-vech-meanstd", ("mbvech", "meanstd")),
                             ("MB-vech-traj", ("mbvech", "trajectory"))]:
        Xi, yi, gi, _ = subj("IHBAS", kind, agg)
        Xm, ym, gm, _ = subj("MAX", kind, agg)
        for direction, (Xs, ys, Xt, yt) in {
            "IHBAS->MAX": (Xi, yi, Xm, ym), "MAX->IHBAS": (Xm, ym, Xi, yi)}.items():
            # source-trained pipeline (source scaler)
            clf = logreg(); clf.fit(Xs, ys)
            p_naive = clf.predict_proba(Xt)[:, 1]
            auc_naive = roc_auc_score(yt, p_naive)
            ba_naive = balanced_accuracy_score(yt, (p_naive >= 0.5).astype(int))
            # threshold recalibration (oracle: best balacc threshold on target)
            fpr, tpr, thr = roc_curve(yt, p_naive)
            t_or = thr[np.argmax(tpr - fpr)]
            ba_threshcal = balanced_accuracy_score(yt, (p_naive >= t_or).astype(int))
            # feature recalibration: refit scaler on TARGET (unlabelled), reuse source LR weights
            sc_t = StandardScaler().fit(Xt)
            lr = clf.named_steps["clf"]
            Xt_re = sc_t.transform(Xt)
            score_re = Xt_re @ lr.coef_.ravel() + lr.intercept_[0]
            p_featcal = 1 / (1 + np.exp(-score_re))
            auc_featcal = roc_auc_score(yt, p_featcal)
            ba_featcal = balanced_accuracy_score(yt, (p_featcal >= 0.5).astype(int))
            fpr2, tpr2, thr2 = roc_curve(yt, p_featcal)
            t2 = thr2[np.argmax(tpr2 - fpr2)]
            ba_featcal_thr = balanced_accuracy_score(yt, (p_featcal >= t2).astype(int))
            rows.append(dict(rep=rep, direction=direction,
                             AUC_naive=round(auc_naive, 3), BAcc_naive_t0p5=round(ba_naive, 3),
                             BAcc_threshcal=round(ba_threshcal, 3),
                             AUC_featurecal=round(auc_featcal, 3),
                             BAcc_featurecal_t0p5=round(ba_featcal, 3),
                             BAcc_featurecal_threshcal=round(ba_featcal_thr, 3)))
        print(f"  {rep} done")
    pd.DataFrame(rows).to_csv(TAB / "CLINICAL_loco_calibration.csv", index=False)


# ============================================================ Analysis 3
def analysis3_subtype_confound():
    print("=== Analysis 3: subtype-concentration confound probe ===")
    X, y, g, coarse, cen = pooled("mbvech", "trajectory")
    # OOF P(epilepsy) on the full main task
    oof_p = np.full(len(y), np.nan)
    for tr, te in EV.repeated_grouped_splits(y, g, 5, 1, SEED):  # 1 repeat -> one prob/subject
        clf = logreg(); clf.fit(X[tr], y[tr])
        oof_p[te] = clf.predict_proba(X[te])[:, 1]
    # per-subtype breakdown
    rows = []
    for cg in sorted(np.unique(coarse)):
        m = (coarse == cg) & np.isfinite(oof_p)
        if m.sum() < 5:
            continue
        ys = y[m]; ps = oof_p[m]
        # recognition: epilepsy -> fraction predicted epi (>=0.5); mimicker -> fraction predicted mim
        if ys[0] == 1:
            recog = float(np.mean(ps >= 0.5))
        else:
            recog = float(np.mean(ps < 0.5))
        rows.append(dict(subtype=cg, n=int(m.sum()), mean_P_epilepsy=round(float(ps.mean()), 3),
                         recognition=round(recog, 3)))
    pd.DataFrame(rows).to_csv(TAB / "CLINICAL_subtype_breakdown.csv", index=False)

    # drop-the-easy-subtype sensitivity analysis (restricted to subtype-matched subjects)
    matched = np.array([c not in ("", "Epi: Other/Unspecified", "Mim: Other/Unspecified") for c in coarse])
    excl_rows = []
    def auc_excluding(drop):
        keep = matched & ~np.isin(coarse, drop)
        Xk, yk, gk = X[keep], y[keep], g[keep]
        if len(np.unique(yk)) < 2:
            return np.nan, 0
        yt_all, ps_all = [], []
        for tr, te in EV.repeated_grouped_splits(yk, gk, 5, 2, SEED):
            clf = logreg(); clf.fit(Xk[tr], yk[tr]); ps_all.append(clf.predict_proba(Xk[te])[:, 1]); yt_all.append(yk[te])
        return roc_auc_score(np.concatenate(yt_all), np.concatenate(ps_all)), int(keep.sum())
    for label, drop in [("matched (all subtypes)", []),
                        ("drop PNES", ["Mim: Psychogenic/PNES"]),
                        ("drop Generalized epi", ["Epi: Generalized", "Epi: JME"]),
                        ("drop PNES + Generalized", ["Mim: Psychogenic/PNES", "Epi: Generalized", "Epi: JME"])]:
        a, n = auc_excluding(drop)
        excl_rows.append(dict(scenario=label, n_subjects=n, auc=round(a, 3) if a == a else np.nan))
        print(f"  {label}: AUC={a:.3f} (n={n})")
    pd.DataFrame(excl_rows).to_csv(TAB / "CLINICAL_subtype_exclusion.csv", index=False)
    PRED["clin3"] = dict(subtype=coarse, oof_p=oof_p, y=y)


def main():
    analysis1_operating_points()
    analysis2_loco_calibration()
    analysis3_subtype_confound()
    with open(STORE / "predictions_clinical.pkl", "wb") as fh:
        pickle.dump(PRED, fh)
    print("Clinical tables written to", TAB)


if __name__ == "__main__":
    main()
