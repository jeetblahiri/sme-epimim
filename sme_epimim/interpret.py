"""
interpret.py - Interpretability computations for SME Epilepsy-vs-Mimickers.

All functions operate on the cached covariances (results/features) and return
plain numpy / pandas objects so make_figures.py can plot them and the writeup
can quote exact numbers.

Provides:
  pooled_subject_features  : subject-level matrix for both centers + metadata
  linear_importance        : |standardised coef| of a linear model
  vech_to_symmetric        : map a 190-vector onto a 19x19 channel-pair matrix
  channel_importance       : marginal per-channel importance from a vech block
  cohens_d / mannwhitney_fdr : per-feature effect sizes and FDR-corrected tests
  mp_deviation_by_class    : Marchenko-Pastur deviation Delta_k per class
  kurtosis_by_order        : trajectory excess kurtosis of diagonal moments
  coarse_subtype           : map clinical subtype string -> coarse group
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sme_core as core  # noqa: E402
from sme_epimim import aggregate as AG  # noqa: E402
from sme_epimim import data as D  # noqa: E402
from sme_epimim import features as F  # noqa: E402

CACHE = D.HERE / "results" / "features"
CHANNELS = D.CHANNELS
N = D.N_CHANNELS
_TRIU = np.triu_indices(N)


# ---------------------------------------------------------------------------
# Subtype mapping
# ---------------------------------------------------------------------------

def coarse_subtype(subtype: str, cls: str) -> str:
    """Map a raw clinical subtype string to a coarse interpretable group."""
    s = (subtype or "").upper()
    if cls == "Epileptic":
        if "FOCAL" in s and "GENERAL" in s:
            return "Epi: Combined"
        if "FOCAL" in s:
            return "Epi: Focal"
        if "JME" in s:
            return "Epi: JME"
        if "GENERAL" in s or "GTCS" in s:
            return "Epi: Generalized"
        return "Epi: Other/Unspecified"
    # Mimickers
    if any(k in s for k in ["PNES", "PNED", "PSEUDO", "DISSOCIAT", "PSYCHOGENIC", "SD ("]):
        return "Mim: Psychogenic/PNES"
    if any(k in s for k in ["SYNCOP", "VASOVAGAL", "NEUROCARDIO", "CARDIAC"]):
        return "Mim: Syncope"
    if "TIA" in s:
        return "Mim: TIA"
    return "Mim: Other/Unspecified"


# ---------------------------------------------------------------------------
# Subject feature assembly (pooled across centers)
# ---------------------------------------------------------------------------

def pooled_subject_features(kind: str, p: int, variant: str = "norm",
                            agg: str = "mean"):
    """
    Build pooled subject-level features for both centers.

    Returns a dict with X, y, groups, center, split, subtype, coarse.
    """
    Xs, ys, gs, cs, sp, st, co = [], [], [], [], [], [], []
    for center in ["IHBAS", "MAX"]:
        cc = F.CovCache(center, CACHE, variant=variant)
        Xe = cc.features(kind, p)
        ge = cc.groups
        go = sorted(np.unique(ge).tolist())
        Xg, gids = AG.aggregate_by_group(Xe, ge, agg, group_order=go)
        _, yg = AG.group_labels(ge, cc.y, go)
        rec = cc.recordings
        g2sub = {f"{center}::{s}": t for s, t in zip(rec["subject"], rec["subtype"].fillna(""))}
        g2cls = {f"{center}::{s}": c for s, c in zip(rec["subject"], rec["cls"])}
        g2spl = {f"{center}::{s}": v for s, v in zip(rec["subject"], rec["split"])}
        Xs.append(Xg); ys.append(yg); gs.append(gids)
        cs.append(np.full(len(gids), center))
        sp.append(np.array([g2spl.get(g, "") for g in gids]))
        st.append(np.array([str(g2sub.get(g, "")) for g in gids]))
        co.append(np.array([coarse_subtype(g2sub.get(g, ""), g2cls.get(g, "")) for g in gids]))
    return dict(X=np.vstack(Xs), y=np.concatenate(ys), groups=np.concatenate(gs),
                center=np.concatenate(cs), split=np.concatenate(sp),
                subtype=np.concatenate(st), coarse=np.concatenate(co))


# ---------------------------------------------------------------------------
# Linear-model importance
# ---------------------------------------------------------------------------

def linear_importance(X: np.ndarray, y: np.ndarray, clf) -> np.ndarray:
    """Fit a (Pipeline) linear model and return |coef| in standardised space."""
    clf.fit(X, y)
    est = clf.named_steps["clf"] if hasattr(clf, "named_steps") else clf
    coef = np.asarray(est.coef_).ravel()
    return np.abs(coef)


def vech_to_symmetric(vec190: np.ndarray) -> np.ndarray:
    """Map a 190-vector (one moment-order block of a vech feature) to 19x19."""
    M = np.zeros((N, N))
    M[_TRIU] = vec190
    M = M + M.T
    di = np.arange(N)
    M[di, di] *= 0.5
    return M


def split_vech_blocks(imp: np.ndarray, p: int, agg: str) -> List[np.ndarray]:
    """
    Split a vech-feature importance vector into per-moment-order 190-blocks.

    For agg='mean' the layout is [order1(190)|order2(190)|...]. For agg='meanstd'
    the first half is the mean-block layout, second half the std-block; we sum
    the two halves elementwise so each order keeps a single 190 importance.
    """
    base = 190 * p
    if agg == "meanstd":
        imp = imp[:base] + imp[base:base + base]
    blocks = [imp[k * 190:(k + 1) * 190] for k in range(p)]
    return blocks


def channel_importance(block190: np.ndarray) -> np.ndarray:
    """Per-channel marginal importance = row-sum of the |coef| 19x19 matrix."""
    M = vech_to_symmetric(block190)
    return M.sum(axis=1)


# ---------------------------------------------------------------------------
# Effect sizes / univariate tests
# ---------------------------------------------------------------------------

def cohens_d(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-feature Cohen's d (class1 - class0), pooled-SD."""
    x1, x0 = X[y == 1], X[y == 0]
    m1, m0 = x1.mean(0), x0.mean(0)
    n1, n0 = len(x1), len(x0)
    sp = np.sqrt(((n1 - 1) * x1.var(0, ddof=1) + (n0 - 1) * x0.var(0, ddof=1))
                 / max(n1 + n0 - 2, 1))
    sp = np.where(sp < 1e-12, 1e-12, sp)
    return (m1 - m0) / sp


def mannwhitney_fdr(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-feature Mann-Whitney U p-values and BH-FDR q-values."""
    x1, x0 = X[y == 1], X[y == 0]
    pvals = np.array([stats.mannwhitneyu(x1[:, j], x0[:, j],
                                         alternative="two-sided").pvalue
                      for j in range(X.shape[1])])
    q = multipletests(pvals, method="fdr_bh")[1]
    return pvals, q


# ---------------------------------------------------------------------------
# Marchenko-Pastur deviation by class
# ---------------------------------------------------------------------------

def mp_deviation_by_class(p_max: int = 6, variant: str = "norm"
                          ) -> pd.DataFrame:
    """
    Mean Marchenko-Pastur deviation Delta_k per class and center.

    Per epoch Delta_k = tr(C^k)/N - m_k(gamma); averaged within subject, then
    summarised across subjects (mean and sem) by class x center.
    """
    rows = []
    for center in ["IHBAS", "MAX"]:
        cc = F.CovCache(center, CACHE, variant=variant)
        mp = cc.features("mp", p_max)            # (E, p_max)
        ge, ye = cc.groups, cc.y
        for g in np.unique(ge):
            m = ge == g
            row = dict(center=center, group=g, label=int(np.unique(ye[m])[0]))
            mean_mp = mp[m].mean(0)
            for k in range(p_max):
                row[f"delta_{k+1}"] = mean_mp[k]
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Trajectory kurtosis by moment order (walk-counting validation)
# ---------------------------------------------------------------------------

def kurtosis_by_order(p_max: int = 6, variant: str = "norm",
                      min_epochs: int = 8) -> pd.DataFrame:
    """
    Trajectory excess kurtosis of SME-diagonal components by class and order.

    For each subject with >= min_epochs epochs, compute the excess kurtosis of
    each diagonal-moment feature across its epochs, average over the 19 channels
    for each order, then return one row per (center, subject, order).
    """
    rows = []
    for center in ["IHBAS", "MAX"]:
        cc = F.CovCache(center, CACHE, variant=variant)
        diag = cc.features("diag", p_max)        # (E, 19*p_max)
        ge, ye = cc.groups, cc.y
        for g in np.unique(ge):
            m = ge == g
            if m.sum() < min_epochs:
                continue
            sub = diag[m]
            lab = int(np.unique(ye[m])[0])
            ku = stats.kurtosis(sub, axis=0, fisher=True)   # (19*p_max,)
            ku = ku.reshape(p_max, N)                        # order x channel
            for k in range(p_max):
                rows.append(dict(center=center, group=g, label=lab,
                                 order=k + 1, kurtosis=float(np.nanmean(ku[k]))))
    return pd.DataFrame(rows)
