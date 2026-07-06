"""
aggregate.py - Subject-level aggregation of epoch features.

A subject (group = center::subject_id) contributes many 10 s epochs. Clinical
decisions are per-subject, so we aggregate each subject's epoch feature matrix
(E_i x d) into a single vector by several strategies, then classify subjects.

Feature-level strategies (return a fixed-length vector per subject):
    mean      : mean over epochs                         (d)
    median    : median over epochs                       (d)
    std       : std over epochs (within-subject variability)  (d)
    meanstd   : mean || std                               (2d)
    trimmed   : 10% trimmed mean (outlier-robust)         (d)
    robust    : median || IQR(75-25)                      (2d)
    quantiles : q10 || q50 || q90                         (3d)
    trajectory: per-feature [mean,var,skew,kurt,BD]       (5d)   (sme_core.trajectory_stats)

Decision-level aggregation (epoch classifier -> subject vote / mean-prob) is
implemented in evaluate.py because it needs a fitted model.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sme_core as core  # noqa: E402

FEATURE_STRATEGIES = ["mean", "median", "std", "meanstd",
                      "trimmed", "robust", "quantiles", "trajectory"]


def _agg_one(X: np.ndarray, strategy: str) -> np.ndarray:
    """Aggregate one subject's (E x d) epoch matrix -> 1-D feature vector."""
    if X.shape[0] == 0:
        raise ValueError("empty epoch matrix")
    if strategy == "mean":
        return X.mean(axis=0)
    if strategy == "median":
        return np.median(X, axis=0)
    if strategy == "std":
        return X.std(axis=0)
    if strategy == "meanstd":
        return np.concatenate([X.mean(axis=0), X.std(axis=0)])
    if strategy == "trimmed":
        return stats.trim_mean(X, 0.1, axis=0)
    if strategy == "robust":
        q25, q75 = np.percentile(X, [25, 75], axis=0)
        return np.concatenate([np.median(X, axis=0), q75 - q25])
    if strategy == "quantiles":
        q10, q50, q90 = np.percentile(X, [10, 50, 90], axis=0)
        return np.concatenate([q10, q50, q90])
    if strategy == "trajectory":
        # sme_core.trajectory_stats handles <4 epochs by zero-padding.
        return core.trajectory_stats(X, include_bd=True)
    raise ValueError(f"unknown strategy {strategy!r}")


def aggregate_by_group(X: np.ndarray, groups: np.ndarray, strategy: str,
                       group_order: List[str] | None = None
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Aggregate epoch features per subject group.

    Returns (Xg, group_ids) where Xg is (n_groups, d_agg) in the order of
    group_order (or sorted unique groups).
    """
    if group_order is None:
        group_order = sorted(np.unique(groups).tolist())
    idx_by_group: Dict[str, np.ndarray] = {}
    order = np.argsort(groups, kind="stable")
    sg = groups[order]
    bounds = np.searchsorted(sg, group_order, side="left")
    bounds_r = np.searchsorted(sg, group_order, side="right")
    for g, lo, hi in zip(group_order, bounds, bounds_r):
        idx_by_group[g] = order[lo:hi]

    rows = [_agg_one(X[idx_by_group[g]], strategy) for g in group_order]
    Xg = np.asarray(rows, dtype=np.float64)
    # higher-order stats (skewness/kurtosis/BD on near-degenerate features) can
    # produce NaN/inf; sanitise so downstream linear models are well-defined.
    Xg = np.nan_to_num(Xg, nan=0.0, posinf=0.0, neginf=0.0)
    return Xg, np.asarray(group_order)


def group_labels(groups: np.ndarray, y: np.ndarray,
                 group_order: List[str] | None = None
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """Return (group_ids, label) taking the (unique) label of each group."""
    if group_order is None:
        group_order = sorted(np.unique(groups).tolist())
    lab = []
    for g in group_order:
        yl = np.unique(y[groups == g])
        lab.append(int(yl[0]))
    return np.asarray(group_order), np.asarray(lab)


def group_meta(groups: np.ndarray, meta_values: np.ndarray,
               group_order: List[str] | None = None) -> np.ndarray:
    """First metadata value (e.g. center, split) per group, in group_order."""
    if group_order is None:
        group_order = sorted(np.unique(groups).tolist())
    return np.asarray([meta_values[groups == g][0] for g in group_order])
