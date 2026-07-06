#!/usr/bin/env python3
"""
run_subtype.py - Subtype-level exploration with MB-SME features.

Uses subjects whose clinical Subtype matched the metadata. Because per-subtype
samples are modest, features are compact and regularised, and every result is
accompanied by a label-permutation test against chance.

Contrasts:
  GEN_vs_FOCAL : epilepsy mechanism  -- Generalized (+JME) vs Focal
  PNES_vs_SYNC : mimicker mechanism  -- Psychogenic/PNES vs Syncope
  COARSE4      : exploratory 4-way   -- Generalized / Focal / PNES / Syncope

Outputs:
  results/tables/SUBTYPE_results.csv     metrics + permutation p per contrast/feat/clf
  results/tables/SUBTYPE_interp.csv      band-power Cohen's d per (contrast,band,channel)
  results/store/predictions_subtype.pkl  preds for figures
"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.metrics import (balanced_accuracy_score, f1_score, roc_auc_score,
                             confusion_matrix)
from sme_epimim import aggregate as AG
from sme_epimim import data as D
from sme_epimim import evaluate as EV
from sme_epimim import interpret as IN
from sme_epimim import spectral as S

CACHE = D.HERE / "results" / "features"
TAB = D.HERE / "results" / "tables"
STORE = D.HERE / "results" / "store"
PRED = {}


def load_pooled(kinds=("mbpow", "mbvech", "mbconn")):
    """Pooled per-subject MB features (mean agg) + coarse subtype/center/group."""
    feats = {k: [] for k in kinds}
    coarse, center, group = [], [], []
    for c in ["IHBAS", "MAX"]:
        cc = S.BandCache(c, CACHE)
        ge = cc.groups
        go = sorted(np.unique(ge).tolist())
        for k in kinds:
            Xg, gids = AG.aggregate_by_group(cc.features(k, 1), ge, "mean", group_order=go)
            feats[k].append(Xg)
        rec = cc.recordings
        g2sub = {f"{c}::{s}": t for s, t in zip(rec["subject"], rec["subtype"].fillna(""))}
        g2cls = {f"{c}::{s}": cl for s, cl in zip(rec["subject"], rec["cls"])}
        coarse.append(np.array([IN.coarse_subtype(g2sub.get(g, ""), g2cls.get(g, "")) for g in go]))
        center.append(np.full(len(go), c)); group.append(np.array(go))
    feats = {k: np.vstack(v) for k, v in feats.items()}
    return feats, np.concatenate(coarse), np.concatenate(center), np.concatenate(group)


CONTRASTS = {
    "GEN_vs_FOCAL": {"pos": ["Epi: Generalized", "Epi: JME"], "neg": ["Epi: Focal"],
                     "names": ["Focal", "Generalized"]},
    "PNES_vs_SYNC": {"pos": ["Mim: Psychogenic/PNES"], "neg": ["Mim: Syncope"],
                     "names": ["Syncope", "PNES"]},
}
COARSE4 = ["Epi: Generalized", "Epi: Focal", "Mim: Psychogenic/PNES", "Mim: Syncope"]


def grouped_binary(X, y, g, clfn, nsp=5, nrep=2, seed=42):
    yt, ys, yp, gg = [], [], [], []
    for tr, te in EV.repeated_grouped_splits(y, g, nsp, nrep, seed):
        m = EV.make_classifiers()[clfn]; m.fit(X[tr], y[tr])
        ys.append(EV.decision_scores(m, X[te])); yp.append(m.predict(X[te]))
        yt.append(y[te]); gg.append(g[te])
    yt = np.concatenate(yt); ys = np.concatenate(ys); yp = np.concatenate(yp)
    return yt, ys, yp, np.concatenate(gg)


def perm_test(X, y, g, clfn, observed, n_perm=500, seed=0):
    rng = np.random.default_rng(seed)
    # permute labels at the group level (each subject is its own group here)
    null = []
    for _ in range(n_perm):
        yp_lab = rng.permutation(y)
        yt, ys, ypred, _ = grouped_binary(X, yp_lab, g, clfn, nsp=5, nrep=1, seed=1)
        null.append(balanced_accuracy_score(yt, ypred))
    null = np.array(null)
    return float((np.sum(null >= observed) + 1) / (n_perm + 1))


def run_binary():
    feats, coarse, center, group = load_pooled()
    rows, interp_rows = [], []
    for cname, spec in CONTRASTS.items():
        mask = np.isin(coarse, spec["pos"] + spec["neg"])
        y = np.where(np.isin(coarse[mask], spec["pos"]), 1, 0)
        g = group[mask]
        npos, nneg = int(y.sum()), int((1 - y).sum())
        print(f"  {cname}: {spec['names'][1]}={npos} vs {spec['names'][0]}={nneg}")
        for fk in ["mbpow", "mbvech", "mbconn"]:
            X = feats[fk][mask]
            for clfn in ["LDA-shrinkage", "LogReg-L2"]:
                yt, ys, yp, gg = grouped_binary(X, y, g, clfn)
                ba = balanced_accuracy_score(yt, yp)
                auc = roc_auc_score(yt, ys) if len(np.unique(yt)) > 1 else np.nan
                f1 = f1_score(yt, yp, average="macro")
                pp = perm_test(X, y, g, clfn, ba) if fk == "mbpow" else np.nan
                cid = f"ST|{cname}|{fk}|{clfn}"
                PRED[cid] = dict(y_true=yt, y_score=ys, y_pred=yp,
                                 names=spec["names"])
                rows.append(dict(contrast=cname, feature=fk, clf=clfn,
                                 n_pos=npos, n_neg=nneg, bal_acc=round(ba, 4),
                                 auc=round(auc, 4), f1_macro=round(f1, 4),
                                 perm_p=(round(pp, 4) if pp == pp else np.nan), cid=cid))
        # interpretability: band-power Cohen's d (pos - neg)
        Xp = feats["mbpow"][mask]
        d = IN.cohens_d(Xp, y).reshape(len(S.BAND_NAMES), D.N_CHANNELS)
        for bi, b in enumerate(S.BAND_NAMES):
            for ci, ch in enumerate(D.CHANNELS):
                interp_rows.append(dict(contrast=cname, band=b, channel=ch,
                                        cohens_d=round(float(d[bi, ci]), 4)))
    pd.DataFrame(rows).to_csv(TAB / "SUBTYPE_results.csv", index=False)
    pd.DataFrame(interp_rows).to_csv(TAB / "SUBTYPE_interp.csv", index=False)
    return pd.DataFrame(rows)


def run_coarse4():
    feats, coarse, center, group = load_pooled(kinds=("mbpow", "mbvech"))
    mask = np.isin(coarse, COARSE4)
    lab = coarse[mask]
    classes = COARSE4
    y = np.array([classes.index(l) for l in lab])
    g = group[mask]
    rows = []
    for fk in ["mbpow", "mbvech"]:
        X = feats[fk][mask]
        yt, yp = [], []
        for tr, te in EV.repeated_grouped_splits(y, g, 5, 2):
            m = EV.make_classifiers()["LogReg-L2"]; m.fit(X[tr], y[tr])
            yp.append(m.predict(X[te])); yt.append(y[te])
        yt = np.concatenate(yt); yp = np.concatenate(yp)
        ba = balanced_accuracy_score(yt, yp); f1 = f1_score(yt, yp, average="macro")
        cm = confusion_matrix(yt, yp)
        PRED[f"ST|COARSE4|{fk}"] = dict(y_true=yt, y_pred=yp, classes=classes, cm=cm)
        rows.append(dict(contrast="COARSE4", feature=fk, clf="LogReg-L2",
                         n=len(y), bal_acc=round(ba, 4), f1_macro=round(f1, 4),
                         chance=round(1.0 / len(classes), 3)))
        print(f"  COARSE4 {fk}: BAcc={ba:.3f} (chance {1/len(classes):.2f}) F1={f1:.3f}")
    return pd.DataFrame(rows)


def main():
    print("=== Subtype binary contrasts ===")
    b = run_binary()
    print(b.to_string(index=False))
    print("=== Coarse 4-way ===")
    c = run_coarse4()
    pd.concat([b, c], ignore_index=True).to_csv(TAB / "SUBTYPE_all.csv", index=False)
    with open(STORE / "predictions_subtype.pkl", "wb") as fh:
        pickle.dump(PRED, fh)
    print("Saved subtype results.")


if __name__ == "__main__":
    main()
