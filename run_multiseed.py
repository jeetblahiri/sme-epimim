#!/usr/bin/env python3
"""
run_multiseed.py - Multi-seed stability and significance for the SME ladder.

For SEEDS independent master seeds, each defining a fresh subject-grouped
5-fold partition, we evaluate the full representation ladder (original SME ->
MB-SME -> MB-power -> refined MB-vech-traj -> trajectory ensemble) within each
center and pooled, and the subtype contrasts. We report:

  * across-seed AUC / balanced-accuracy distribution (mean, sd, min, max, 95%
    percentile band) -- shows the >0.80 claim is not a single-seed artifact;
  * a seed-paired Wilcoxon signed-rank test that refined > baseline holds
    across seeds (paired by seed);
  * the fraction of seeds in which DeLong (refined vs baseline) is significant.

Outputs:
  results/tables/MULTISEED_main.csv
  results/tables/MULTISEED_significance.csv
  results/tables/MULTISEED_subtype.csv
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sme_epimim import aggregate as AG
from sme_epimim import data as D
from sme_epimim import evaluate as EV
from sme_epimim import features as F
from sme_epimim import interpret as IN
from sme_epimim import spectral as S

CACHE = D.HERE / "results" / "features"
TAB = D.HERE / "results" / "tables"
SEEDS = list(range(10))            # 10 independent master seeds
N_SPLITS = 5                       # one 5-fold partition per seed (n_repeats=1)
CLFS = {k: EV.make_classifiers()[k] for k in ["LDA-shrinkage", "LogReg-L2"]}
# Main ladder uses LogReg-L2 (fast on the 4750-d trajectory features and the
# strongest classifier for trajectory aggregation). LDA cross-classifier
# robustness is documented at the primary seed in run_refine.py. Subtype
# contrasts (low-dimensional) use both classifiers.
MAIN_CLFS = ["LogReg-L2"]

REPS = [   # (name, kind, agg)   kind "bb:vech" -> broadband CovCache
    ("orig SME (BB-vech)", "bb:vech", "mean"),
    ("MB-SME (vech-meanstd)", "mbvech", "meanstd"),
    ("MB-power", "mbpow", "mean"),
    ("MB-vech-traj (refined)", "mbvech", "trajectory"),
]
ENS = [("mbvech", "trajectory"), ("mbpow", "trajectory")]  # trajectory ensemble

_BB, _MB, _SUBJ = {}, {}, {}


def _cc(center, kind):
    if kind.startswith("bb:"):
        _BB.setdefault(center, F.CovCache(center, CACHE, variant="norm"))
        return _BB[center], kind.split(":")[1]
    _MB.setdefault(center, S.BandCache(center, CACHE))
    return _MB[center], kind


def subj(center, kind, agg):
    key = (center, kind, agg)
    if key in _SUBJ:
        return _SUBJ[key]
    cc, k = _cc(center, kind)
    ge, y = cc.groups, cc.y
    go = sorted(np.unique(ge).tolist())
    Xg, gids = AG.aggregate_by_group(cc.features(k, 1), ge, agg, group_order=go)
    _, yg = AG.group_labels(ge, y, go)
    _SUBJ[key] = (Xg, np.array(yg), np.array(go))
    return _SUBJ[key]


def cv_once(X, y, g, clfn, seed):
    """One seeded 5-fold grouped CV -> pooled (y_true, y_score, y_pred)."""
    yt, ys, yp = [], [], []
    for tr, te in EV.repeated_grouped_splits(y, g, N_SPLITS, 1, seed):
        m = CLFS[clfn]; m.fit(X[tr], y[tr])
        ys.append(EV.decision_scores(m, X[te])); yp.append(m.predict(X[te])); yt.append(y[te])
    return np.concatenate(yt), np.concatenate(ys), np.concatenate(yp)


def cv_ensemble(mats, y, g, clfn, seed):
    yt, ys, yp = [], [], []
    for tr, te in EV.repeated_grouped_splits(y, g, N_SPLITS, 1, seed):
        s = np.zeros(len(te))
        for X in mats:
            m = CLFS[clfn]; m.fit(X[tr], y[tr]); s += EV.decision_scores(m, X[te])
        s /= len(mats)
        ys.append(s); yp.append((s >= 0.5).astype(int)); yt.append(y[te])
    return np.concatenate(yt), np.concatenate(ys), np.concatenate(yp)


def summarize(name, setting, clfn, aucs, baccs):
    a = np.array(aucs); b = np.array(baccs)
    return dict(setting=setting, rep=name, clf=clfn, n_seeds=len(a),
                auc_mean=round(a.mean(), 4), auc_sd=round(a.std(ddof=1), 4),
                auc_min=round(a.min(), 4), auc_max=round(a.max(), 4),
                auc_lo=round(np.percentile(a, 2.5), 4), auc_hi=round(np.percentile(a, 97.5), 4),
                bacc_mean=round(b.mean(), 4), bacc_sd=round(b.std(ddof=1), 4))


def main():
    main_rows, sig_rows = [], []
    settings = {"IHBAS": ["IHBAS"], "MAX": ["MAX"], "POOLED": ["IHBAS", "MAX"]}
    for setting, centers in settings.items():
        # build per-rep matrices (pooled = stacked) once
        repdata = {}
        for name, kind, agg in REPS:
            mats = [subj(c, kind, agg) for c in centers]
            X = np.vstack([m[0] for m in mats]); y = np.concatenate([m[1] for m in mats])
            g = np.concatenate([m[2] for m in mats])
            repdata[name] = (X, y, g)
        ens_mats = [np.vstack([subj(c, k, a)[0] for c in centers]) for k, a in ENS]
        yE = np.concatenate([subj(c, ENS[0][0], ENS[0][1])[1] for c in centers])
        gE = np.concatenate([subj(c, ENS[0][0], ENS[0][1])[2] for c in centers])

        # per-seed predictions store (for DeLong), keyed by (rep, clf)
        perseed = {}
        for clfn in MAIN_CLFS:
            for name, _, _ in REPS:
                X, y, g = repdata[name]
                aucs, baccs, preds = [], [], []
                for sd in SEEDS:
                    yt, ys, yp = cv_once(X, y, g, clfn, sd)
                    aucs.append(roc_auc_score(yt, ys)); baccs.append(balanced_accuracy_score(yt, yp))
                    preds.append((yt, ys))
                main_rows.append(summarize(name, setting, clfn, aucs, baccs))
                perseed[(name, clfn)] = (aucs, preds)
            # ensemble
            aucs, baccs, preds = [], [], []
            for sd in SEEDS:
                yt, ys, yp = cv_ensemble(ens_mats, yE, gE, clfn, sd)
                aucs.append(roc_auc_score(yt, ys)); baccs.append(balanced_accuracy_score(yt, yp))
                preds.append((yt, ys))
            main_rows.append(summarize("ENSEMBLE-traj", setting, clfn, aucs, baccs))
            perseed[("ENSEMBLE-traj", clfn)] = (aucs, preds)

            # significance: refined vs baselines, seed-paired + per-seed DeLong
            ref_name = "MB-vech-traj (refined)"
            for base in ["MB-SME (vech-meanstd)", "orig SME (BB-vech)"]:
                ra, rp = perseed[(ref_name, clfn)]
                ba, bp = perseed[(base, clfn)]
                d = np.array(ra) - np.array(ba)
                # seed-paired one-sided Wilcoxon that refined > baseline
                try:
                    wp = stats.wilcoxon(ra, ba, alternative="greater").pvalue
                except Exception:
                    wp = np.nan
                delong_p = []
                for (yt_r, ys_r), (yt_b, ys_b) in zip(rp, bp):
                    delong_p.append(EV.delong_test(yt_r, ys_r, ys_b)["pval"])
                delong_p = np.array(delong_p)
                sig_rows.append(dict(setting=setting, clf=clfn,
                                     comparison=f"refined vs {base}",
                                     mean_dAUC=round(float(d.mean()), 4),
                                     dAUC_min=round(float(d.min()), 4),
                                     seedpaired_wilcoxon_p=round(float(wp), 5),
                                     frac_seeds_DeLong_sig=round(float(np.mean(delong_p < 0.05)), 2),
                                     median_DeLong_p=round(float(np.median(delong_p)), 5)))
        print(f"  {setting} done")

    pd.DataFrame(main_rows).to_csv(TAB / "MULTISEED_main.csv", index=False)
    pd.DataFrame(sig_rows).to_csv(TAB / "MULTISEED_significance.csv", index=False)

    # ---------------- subtype contrasts across seeds ----------------
    feats, coarse, center, group = _load_subtype()
    sub_rows = []
    contrasts = {"GEN_vs_FOCAL": (["Epi: Generalized", "Epi: JME"], ["Epi: Focal"]),
                 "PNES_vs_SYNC": (["Mim: Psychogenic/PNES"], ["Mim: Syncope"])}
    for cn, (pos, neg) in contrasts.items():
        mask = np.isin(coarse, pos + neg)
        y = np.where(np.isin(coarse[mask], pos), 1, 0); g = group[mask]
        for fk in ["mbpow", "mbconn", "mbvech"]:
            X = feats[fk][mask]
            for clfn in ["LDA-shrinkage", "LogReg-L2"]:
                aucs, baccs = [], []
                for sd in SEEDS:
                    yt, ys, yp = cv_once(X, y, g, clfn, sd)
                    aucs.append(roc_auc_score(yt, ys)); baccs.append(balanced_accuracy_score(yt, yp))
                a = np.array(aucs); b = np.array(baccs)
                sub_rows.append(dict(contrast=cn, feature=fk, clf=clfn, n_pos=int(y.sum()),
                                     n_neg=int((1 - y).sum()), n_seeds=len(a),
                                     auc_mean=round(a.mean(), 4), auc_sd=round(a.std(ddof=1), 4),
                                     auc_min=round(a.min(), 4), auc_max=round(a.max(), 4),
                                     bacc_mean=round(b.mean(), 4)))
        print(f"  subtype {cn} done")
    pd.DataFrame(sub_rows).to_csv(TAB / "MULTISEED_subtype.csv", index=False)
    print("Multi-seed tables written to", TAB)


def _load_subtype():
    feats = {k: [] for k in ["mbpow", "mbconn", "mbvech"]}
    coarse, center, group = [], [], []
    for c in ["IHBAS", "MAX"]:
        cc = S.BandCache(c, CACHE); ge = cc.groups; go = sorted(np.unique(ge).tolist())
        for k in feats:
            Xg, gids = AG.aggregate_by_group(cc.features(k, 1), ge, "mean", group_order=go)
            feats[k].append(Xg)
        rec = cc.recordings
        g2sub = {f"{c}::{s}": t for s, t in zip(rec["subject"], rec["subtype"].fillna(""))}
        g2cls = {f"{c}::{s}": cl for s, cl in zip(rec["subject"], rec["cls"])}
        coarse.append(np.array([IN.coarse_subtype(g2sub.get(g, ""), g2cls.get(g, "")) for g in go]))
        center.append(np.full(len(go), c)); group.append(np.array(go))
    return ({k: np.vstack(v) for k, v in feats.items()},
            np.concatenate(coarse), np.concatenate(center), np.concatenate(group))


if __name__ == "__main__":
    main()
