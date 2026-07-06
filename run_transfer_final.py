#!/usr/bin/env python3
"""
run_transfer_final.py - Confirm the transferable biomarker with standard classifiers.

Fix: relative band power (gain-invariant spectral shape) + a low-variance linear
classifier that does not over-adapt to the source within-class scatter
(shrunken centroid / diagonal-LDA / strongly regularised logistic). Reports
cross-center transfer (both directions) and the within-center cost, vs the prior
multi-center biomarker (0.723/0.790 within; 0.725 cross).
"""
from __future__ import annotations
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sme_epimim import aggregate as AG, data as D, evaluate as EV, spectral as S

CACHE = D.HERE / "results" / "features"; TAB = D.HERE / "results" / "tables"
BANDS = S.BAND_NAMES
BOOT_N = 10000
BOOT_SEED = 20260701
_MB = {}
def mb(c):
    _MB.setdefault(c, S.BandCache(c, CACHE)); return _MB[c]

def rel_band_power(center):
    cc = mb(center); cov = cc._to_cov(); ge = cc.groups; go = sorted(np.unique(ge).tolist())
    P = np.stack([np.clip(np.diagonal(cov[b], axis1=1, axis2=2), 1e-12, None) for b in BANDS], axis=2)
    Xe = np.log((P / P.sum(2, keepdims=True))).reshape(len(P), -1)
    rows = [Xe[ge == g].mean(0) for g in go]
    _, yg = AG.group_labels(ge, cc.y, go)
    return np.nan_to_num(np.array(rows)), np.array(yg), np.array(go)

class MeanDiff:
    """Shrunken-centroid linear classifier: score = x . (mu1 - mu0)."""
    def fit(self, X, y): self.w = X[y == 1].mean(0) - X[y == 0].mean(0); return self
    def decision_function(self, X): return X @ self.w

def score(clf, X):
    if hasattr(clf, "predict_proba"): return clf.predict_proba(X)[:, 1]
    return clf.decision_function(X)

def bootstrap_auc_ci(y, s, n_boot=BOOT_N, seed=BOOT_SEED):
    """Stratified subject bootstrap CI for one held-out target cohort."""
    y = np.asarray(y); s = np.asarray(s)
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    vals = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        ix = np.concatenate([
            rng.choice(pos, len(pos), replace=True),
            rng.choice(neg, len(neg), replace=True),
        ])
        vals[i] = roc_auc_score(y[ix], s[ix])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), vals

CLFS = {
    "MeanDiff": lambda: MeanDiff(),
    "LDA-diag(shr=1)": lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage=1.0),
    "LDA-shr(auto)": lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    "LogReg-C0.02": lambda: LogisticRegression(C=0.02, class_weight="balanced", max_iter=5000),
    "LogReg-C1": lambda: LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000),
}
F = {c: rel_band_power(c) for c in ["IHBAS", "MAX"]}
DIRS = {"IHBAS->MAX": ("IHBAS", "MAX"), "MAX->IHBAS": ("MAX", "IHBAS")}

print("=== CROSS-CENTER (relative band power, target z-scored, unsupervised) ===")
print(f"  {'classifier':18s} {'I->M':>6} {'M->I':>6} {'mean':>6}")
cross = {}
ci_rows = []
for clfn, mk in CLFS.items():
    aucs = {}
    boot = {}
    for direction, (src, tgt) in DIRS.items():
        Xs, ys, _ = F[src]; Xt, yt, _ = F[tgt]
        scs = StandardScaler().fit(Xs); sct = StandardScaler().fit(Xt)
        clf = mk(); clf.fit(scs.transform(Xs), ys)
        target_score = score(clf, sct.transform(Xt))
        aucs[direction] = roc_auc_score(yt, target_score)
        lo, hi, b = bootstrap_auc_ci(yt, target_score, seed=BOOT_SEED + len(ci_rows))
        boot[direction] = b
        ci_rows.append({
            "classifier": clfn,
            "direction": direction,
            "auc": aucs[direction],
            "ci_lo": lo,
            "ci_hi": hi,
            "n": len(yt),
        })
    mean_boot = 0.5 * (boot["IHBAS->MAX"] + boot["MAX->IHBAS"])
    ci_rows.append({
        "classifier": clfn,
        "direction": "mean",
        "auc": float(np.mean(list(aucs.values()))),
        "ci_lo": float(np.percentile(mean_boot, 2.5)),
        "ci_hi": float(np.percentile(mean_boot, 97.5)),
        "n": sum(len(F[c][1]) for c in ["IHBAS", "MAX"]),
    })
    cross[clfn] = aucs
    print(f"  {clfn:18s} {aucs['IHBAS->MAX']:6.3f} {aucs['MAX->IHBAS']:6.3f} "
          f"{np.mean(list(aucs.values())):6.3f}")

print("\n=== WITHIN-CENTER (relative band power, 5x2 grouped CV) ===")
print(f"  {'classifier':18s} {'IHBAS':>7} {'MAX':>7}")
for clfn, mk in CLFS.items():
    out = {}
    for center in ["IHBAS", "MAX"]:
        X, y, g = F[center]
        yt_all, ys_all = [], []
        for tr, te in EV.repeated_grouped_splits(y, g, 5, 2, 42):
            sc = StandardScaler().fit(X[tr]); clf = mk(); clf.fit(sc.transform(X[tr]), y[tr])
            ys_all.append(score(clf, sc.transform(X[te]))); yt_all.append(y[te])
        out[center] = roc_auc_score(np.concatenate(yt_all), np.concatenate(ys_all))
    print(f"  {clfn:18s} {out['IHBAS']:7.3f} {out['MAX']:7.3f}")

# multi-seed stability for the chosen transferable config (MeanDiff, rel-power)
print("\n=== cross-center stability over 10 seeds (subsampled folds not needed; deterministic) ===")
print("  MeanDiff cross-center is deterministic (no fold randomness); AUCs above are exact.")

pd.DataFrame([{"classifier": k, **v, "mean": float(np.mean(list(v.values())))}
              for k, v in cross.items()]).to_csv(TAB / "TRANSFER_final.csv", index=False)
pd.DataFrame(ci_rows).to_csv(TAB / "TRANSFER_final_ci.csv", index=False)
print("\nPrior multi-center biomarker (Lahiri 2026): cross-center 0.725; within 0.723/0.790.")
print(f"Bootstrap AUC confidence intervals written to {TAB / 'TRANSFER_final_ci.csv'}.")
