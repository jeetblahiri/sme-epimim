#!/usr/bin/env python3
"""
run_transfer_diag.py - Diagnose WHY cross-center transfer is poor.

Tests, per subject-level feature view:
  (A) center separability  - can a linear model tell IHBAS from MAX? (covariate shift)
  (B) amplitude/scale shift - per-center distribution of band log-power
  (C) concept vs covariate shift - cosine similarity of the standardized
      class-difference direction (mean_epi - mean_mim) between centers. High cosine =>
      the epilepsy-vs-mimicker contrast is the SAME physical thing in both centers
      (transferable in principle; the failure is a domain offset). Low cosine =>
      genuine concept shift.
  (D) epoch-count confound - does n_epochs differ by center/class and correlate with
      the within-center model score? (trajectory stats depend on epoch count)
"""

from __future__ import annotations
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sme_epimim import aggregate as AG, data as D, evaluate as EV, spectral as S

CACHE = D.HERE / "results" / "features"; TAB = D.HERE / "results" / "tables"
_MB = {}
def mb(c):
    _MB.setdefault(c, S.BandCache(c, CACHE)); return _MB[c]

def subj(center, kind, agg="mean"):
    cc = mb(center); ge, y = cc.groups, cc.y; go = sorted(np.unique(ge).tolist())
    Xg, gids = AG.aggregate_by_group(cc.features(kind, 1), ge, agg, group_order=go)
    _, yg = AG.group_labels(ge, y, go)
    nep = np.array([int((ge == g).sum()) for g in go])
    return np.nan_to_num(Xg), np.array(yg), np.array(go), nep

print("=== (A) center separability (predict IHBAS vs MAX) ===")
for kind in ["mbpow", "mbconn", "mbvech"]:
    Xi, yi, gi, _ = subj("IHBAS", kind); Xm, ym, gm, _ = subj("MAX", kind)
    X = np.vstack([Xi, Xm]); yc = np.r_[np.zeros(len(Xi)), np.ones(len(Xm))]
    g = np.r_[gi, gm]
    yt, ys = [], []
    for tr, te in EV.repeated_grouped_splits(yc, g, 5, 1, 0):
        m = EV.make_classifiers()["LogReg-L2"]; m.fit(X[tr], yc[tr])
        ys.append(EV.decision_scores(m, X[te])); yt.append(yc[te])
    print(f"  {kind:7s} center-AUC = {roc_auc_score(np.concatenate(yt), np.concatenate(ys)):.3f}  (1.0 = centers fully separable)")

print("\n=== (B) amplitude/scale shift (band log-power, mean over subjects) ===")
Xi, yi, *_ = subj("IHBAS", "mbpow"); Xm, ym, *_ = subj("MAX", "mbpow")
for bi, b in enumerate(S.BAND_NAMES):
    col = bi * D.N_CHANNELS + np.arange(D.N_CHANNELS)
    print(f"  {b:6s} IHBAS={Xi[:,col].mean():+.2f}  MAX={Xm[:,col].mean():+.2f}  diff={Xm[:,col].mean()-Xi[:,col].mean():+.2f}")

print("\n=== (C) class-difference DIRECTION: cosine(IHBAS, MAX) ===")
print("    (high => same epilepsy-vs-mimicker contrast in both centers)")
for kind in ["mbpow", "mbconn", "mbvech"]:
    Xi, yi, *_ = subj("IHBAS", kind); Xm, ym, *_ = subj("MAX", kind)
    # standardize each center to its own scale, then class-difference direction
    si = StandardScaler().fit(Xi); sm = StandardScaler().fit(Xm)
    Zi, Zm = si.transform(Xi), sm.transform(Xm)
    di = Zi[yi == 1].mean(0) - Zi[yi == 0].mean(0)
    dm = Zm[ym == 1].mean(0) - Zm[ym == 0].mean(0)
    cos = float(di @ dm / (np.linalg.norm(di) * np.linalg.norm(dm) + 1e-12))
    # also raw-feature direction cosine (no per-center standardization)
    di2 = Xi[yi == 1].mean(0) - Xi[yi == 0].mean(0); dm2 = Xm[ym == 1].mean(0) - Xm[ym == 0].mean(0)
    cos2 = float(di2 @ dm2 / (np.linalg.norm(di2) * np.linalg.norm(dm2) + 1e-12))
    print(f"  {kind:7s} cosine(std)={cos:+.3f}  cosine(raw)={cos2:+.3f}")

print("\n=== (D) epoch-count confound ===")
for center in ["IHBAS", "MAX"]:
    _, y, g, nep = subj(center, "mbpow")
    me, mm = nep[y == 1].mean(), nep[y == 0].mean()
    u = stats.mannwhitneyu(nep[y == 1], nep[y == 0]).pvalue
    print(f"  {center}: epochs/subj  epilepsy={me:.0f}  mimicker={mm:.0f}  (MWU p={u:.3f})")
