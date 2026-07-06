#!/usr/bin/env python3
"""make_figure_transfer.py - Diagnosis + fix figure for cross-center transfer."""
from __future__ import annotations
import warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, seaborn as sns
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sns.set_theme(style="whitegrid", context="talk")
from sme_epimim import aggregate as AG, data as D, evaluate as EV, spectral as S

CACHE = D.HERE / "results" / "features"; FIG = D.HERE / "results" / "figures"; TAB = D.HERE / "results" / "tables"
BANDS = S.BAND_NAMES; _MB = {}
def mb(c):
    _MB.setdefault(c, S.BandCache(c, CACHE)); return _MB[c]
def feat(center, kind):
    cc = mb(center); ge = cc.groups; go = sorted(np.unique(ge).tolist())
    if kind == "relpow":
        cov = cc._to_cov()
        P = np.stack([np.clip(np.diagonal(cov[b], axis1=1, axis2=2), 1e-12, None) for b in BANDS], axis=2)
        Xe = np.log(P / P.sum(2, keepdims=True)).reshape(len(P), -1)
    else:
        Xe = cc.features(kind, 1)
    Xg = np.nan_to_num(np.array([Xe[ge == g].mean(0) for g in go]))
    _, yg = AG.group_labels(ge, cc.y, go)
    return Xg, np.array(yg)

def cos_dir(kind):
    Xi, yi = feat("IHBAS", kind); Xm, ym = feat("MAX", kind)
    si = StandardScaler().fit(Xi); sm = StandardScaler().fit(Xm)
    Zi, Zm = si.transform(Xi), sm.transform(Xm)
    di = Zi[yi == 1].mean(0) - Zi[yi == 0].mean(0); dm = Zm[ym == 1].mean(0) - Zm[ym == 0].mean(0)
    return float(di @ dm / (np.linalg.norm(di) * np.linalg.norm(dm)))

def cross_auc(kind, C):
    a = []
    for src, tgt in [("IHBAS", "MAX"), ("MAX", "IHBAS")]:
        Xs, ys = feat(src, kind); Xt, yt = feat(tgt, kind)
        ss = StandardScaler().fit(Xs); st = StandardScaler().fit(Xt)
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(ss.transform(Xs), ys)
        a.append(roc_auc_score(yt, m.predict_proba(st.transform(Xt))[:, 1]))
    return np.mean(a)

# Panel A data: shared-direction cosine + center separability
views = {"band power\n(rel.)": "relpow", "band power\n(abs.)": "mbpow",
         "connectivity": "mbconn", "covariance\n(vech)": "mbvech"}
cosines = {k: cos_dir(v) for k, v in views.items()}

# Panel B data: cross-center AUC vs regularization for relative band power
Cs = [1.0, 0.3, 0.1, 0.05, 0.02, 0.01, 0.005]
auc_rel = [cross_auc("relpow", C) for C in Cs]
auc_conn = cross_auc("mbconn", 1.0)
auc_vech = cross_auc("mbvech", 1.0)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
# A
ax = axes[0]
ks = list(cosines.keys()); vs = [cosines[k] for k in ks]
cols = ["#2a7a2a" if v > 0.7 else "#b62a2a" for v in vs]
ax.bar(range(len(ks)), vs, color=cols)
ax.axhline(0, c="k", lw=0.8); ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks, fontsize=11)
ax.set_ylabel("cosine of class-difference\ndirection  (IHBAS vs MAX)"); ax.set_ylim(-0.1, 1.0)
for i, v in enumerate(vs): ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=12)
ax.set_title("Why transfer fails: only the spectral-shape\ncontrast is shared across centres")
# B
ax = axes[1]
ax.plot([1/c for c in Cs], auc_rel, "-o", color="#2a7a2a", lw=2.5, label="relative band power (logistic)")
ax.axhline(0.735, ls="-", c="#2a7a2a", lw=1, alpha=0.4)
ax.axhline(0.725, ls="--", c="black", lw=1.5, label="prior multi-centre biomarker (0.725)")
ax.axhline(auc_conn, ls=":", c="#b62a2a", label=f"connectivity (0.{int(auc_conn*1000)})")
ax.set_xscale("log"); ax.set_xlabel("regularisation strength  $1/C$  (more shrinkage $\\rightarrow$)")
ax.set_ylabel("cross-centre AUC (mean of both directions)")
ax.set_ylim(0.6, 0.78); ax.legend(fontsize=11, loc="lower right")
ax.set_title("Fixing transfer: shrink the discriminant onto\nthe shared spectral-shape direction")
fig.suptitle("Cross-centre transfer: diagnosis and fix", fontsize=16)
fig.tight_layout()
fig.savefig(FIG / "figT1_transfer_diagnosis_fix.png", dpi=150, bbox_inches="tight")
fig.savefig(FIG / "figT1_transfer_diagnosis_fix.pdf", bbox_inches="tight")
print("wrote figT1_transfer_diagnosis_fix")
pd.DataFrame({"inv_C": [1/c for c in Cs], "C": Cs, "cross_auc_relpow": auc_rel}).to_csv(
    TAB / "TRANSFER_csweep.csv", index=False)
print("cosines:", {k: round(v,3) for k,v in cosines.items()})
print("rel-power cross-AUC by C:", [round(a,3) for a in auc_rel])
