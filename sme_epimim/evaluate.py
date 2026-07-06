"""
evaluate.py - Linear classifiers, grouped CV protocols, metrics, statistics.

Only *linear* classifiers are used (project constraint). Two classification
granularities are supported:

  epoch-level : classify each 10 s epoch; subject decisions are then formed by
                aggregating epoch scores (mean-probability or majority vote).
  subject-level: classify a single aggregated vector per subject (aggregate.py).

CV is always subject-grouped and stratified (RepeatedStratifiedGroupKFold) so a
subject never appears in both train and test. Standardisation is fit inside each
training fold (sklearn Pipeline). Feature-level aggregation is a per-subject
operation (no cross-subject fitting), so aggregated subject matrices may be
built once and split by row.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Linear classifiers (all StandardScaler-prefixed)
# ---------------------------------------------------------------------------

def make_classifiers() -> Dict[str, Pipeline]:
    """Return the suite of linear classifiers used throughout."""
    def pipe(clf):
        return Pipeline([("sc", StandardScaler()), ("clf", clf)])

    return {
        "LogReg-L2": pipe(LogisticRegression(
            penalty="l2", C=1.0, class_weight="balanced",
            max_iter=5000, random_state=RANDOM_STATE)),
        "LogReg-L1": pipe(LogisticRegression(
            penalty="l1", C=1.0, solver="liblinear", class_weight="balanced",
            max_iter=5000, random_state=RANDOM_STATE)),
        "LinearSVM": pipe(LinearSVC(
            C=1.0, class_weight="balanced", max_iter=20000,
            random_state=RANDOM_STATE)),
        "LDA-shrinkage": pipe(LinearDiscriminantAnalysis(
            solver="lsqr", shrinkage="auto")),
        "RidgeClf": pipe(RidgeClassifier(
            alpha=1.0, class_weight="balanced", random_state=RANDOM_STATE)),
    }


def decision_scores(clf, X: np.ndarray) -> np.ndarray:
    """
    Return a monotone class-1 score in [0,1] where possible.

    predict_proba[:,1] if available; otherwise a min-max-normalised
    decision_function (per call) so it can be aggregated/AUC'd.
    """
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    d = clf.decision_function(X)
    d = np.asarray(d, dtype=float).ravel()
    lo, hi = d.min(), d.max()
    return (d - lo) / (hi - lo) if hi > lo else np.full_like(d, 0.5)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y: np.ndarray, score: np.ndarray,
                    pred: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Binary metrics. Positive class = 1 (Epileptic)."""
    if pred is None:
        pred = (score >= 0.5).astype(int)
    out = {
        "acc": float(accuracy_score(y, pred)),
        "bal_acc": float(balanced_accuracy_score(y, pred)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
    }
    try:
        out["auc"] = float(roc_auc_score(y, score)) if len(np.unique(y)) > 1 else np.nan
    except Exception:
        out["auc"] = np.nan
    try:
        out["ap"] = float(average_precision_score(y, score)) if len(np.unique(y)) > 1 else np.nan
    except Exception:
        out["ap"] = np.nan
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    out["sensitivity"] = float(tp / (tp + fn)) if (tp + fn) else np.nan
    out["specificity"] = float(tn / (tn + fp)) if (tn + fp) else np.nan
    out["n"] = int(len(y))
    return out


# ---------------------------------------------------------------------------
# Splitters
# ---------------------------------------------------------------------------

def repeated_grouped_splits(y: np.ndarray, groups: np.ndarray,
                            n_splits: int = 5, n_repeats: int = 2,
                            seed: int = RANDOM_STATE):
    """
    Yield (train_idx, test_idx) for RepeatedStratifiedGroupKFold.

    y, groups are subject-level here (one row per subject) for subject-level CV,
    or epoch-level for epoch CV (groups = subject of each epoch).
    """
    for r in range(n_repeats):
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                    random_state=seed + r)
        for tr, te in sgkf.split(np.zeros(len(y)), y, groups):
            yield tr, te


# ---------------------------------------------------------------------------
# Subject-level CV (feature aggregation done outside; rows = subjects)
# ---------------------------------------------------------------------------

@dataclass
class CVResult:
    fold_metrics: List[Dict[str, float]] = field(default_factory=list)
    y_true: np.ndarray = None
    y_score: np.ndarray = None
    y_pred: np.ndarray = None
    groups: np.ndarray = None
    extra: dict = field(default_factory=dict)

    def agg(self, key: str) -> Tuple[float, float]:
        v = np.array([m[key] for m in self.fold_metrics], dtype=float)
        return float(np.nanmean(v)), float(np.nanstd(v))

    def fold_array(self, key: str) -> np.ndarray:
        return np.array([m[key] for m in self.fold_metrics], dtype=float)

    def pooled(self) -> Dict[str, float]:
        return compute_metrics(self.y_true, self.y_score, self.y_pred)


def subject_cv(Xg: np.ndarray, yg: np.ndarray, gids: np.ndarray, clf,
               n_splits: int = 5, n_repeats: int = 2,
               seed: int = RANDOM_STATE) -> CVResult:
    """Grouped stratified CV over subject-aggregated rows."""
    res = CVResult()
    yt, ys, yp, gg = [], [], [], []
    for tr, te in repeated_grouped_splits(yg, gids, n_splits, n_repeats, seed):
        clf.fit(Xg[tr], yg[tr])
        s = decision_scores(clf, Xg[te])
        p = clf.predict(Xg[te])
        res.fold_metrics.append(compute_metrics(yg[te], s, p))
        yt.append(yg[te]); ys.append(s); yp.append(p); gg.append(gids[te])
    res.y_true = np.concatenate(yt); res.y_score = np.concatenate(ys)
    res.y_pred = np.concatenate(yp)
    res.groups = np.concatenate(gg)   # aligned to predictions (one row per test instance)
    return res


# ---------------------------------------------------------------------------
# Epoch-level CV with subject decision aggregation
# ---------------------------------------------------------------------------

def _aggregate_epoch_scores(score: np.ndarray, pred: np.ndarray,
                            groups: np.ndarray, y: np.ndarray
                            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Collapse epoch scores/preds to subjects.

    Returns (gids, y_subj, mean_prob, vote_frac) where mean_prob is the mean
    class-1 score per subject and vote_frac is the fraction of epochs predicted 1.
    """
    gids = np.unique(groups)
    y_subj, mean_prob, vote_frac = [], [], []
    for g in gids:
        m = groups == g
        y_subj.append(int(np.unique(y[m])[0]))
        mean_prob.append(float(score[m].mean()))
        vote_frac.append(float(pred[m].mean()))
    return gids, np.array(y_subj), np.array(mean_prob), np.array(vote_frac)


def epoch_cv(Xe: np.ndarray, ye: np.ndarray, ge: np.ndarray, clf,
             n_splits: int = 5, n_repeats: int = 2,
             seed: int = RANDOM_STATE,
             cap_train: Optional[int] = None) -> Dict[str, CVResult]:
    """
    Grouped CV at epoch level; produce epoch metrics and two subject-level
    decision aggregations (mean-probability, majority-vote).

    Returns {"epoch": CVResult, "subj_meanprob": CVResult, "subj_vote": CVResult}.
    cap_train : optionally subsample epochs per subject within each training fold.
    """
    rng = np.random.default_rng(seed)
    ep = CVResult(); sp = CVResult(); vt = CVResult()
    ep_t, ep_s, ep_p = [], [], []
    sp_t, sp_s, sp_p = [], [], []
    vt_t, vt_s, vt_p = [], [], []

    for tr, te in repeated_grouped_splits(ye, ge, n_splits, n_repeats, seed):
        tr_idx = tr
        if cap_train is not None:
            keep = []
            for g in np.unique(ge[tr]):
                gi = tr[ge[tr] == g]
                if len(gi) > cap_train:
                    gi = rng.choice(gi, cap_train, replace=False)
                keep.append(gi)
            tr_idx = np.concatenate(keep)
        clf.fit(Xe[tr_idx], ye[tr_idx])
        s = decision_scores(clf, Xe[te])
        p = clf.predict(Xe[te])
        ep.fold_metrics.append(compute_metrics(ye[te], s, p))
        ep_t.append(ye[te]); ep_s.append(s); ep_p.append(p)

        gids, ysub, mp, vf = _aggregate_epoch_scores(s, p, ge[te], ye[te])
        sp.fold_metrics.append(compute_metrics(ysub, mp))
        vt.fold_metrics.append(compute_metrics(ysub, vf))
        sp_t.append(ysub); sp_s.append(mp); sp_p.append((mp >= 0.5).astype(int))
        vt_t.append(ysub); vt_s.append(vf); vt_p.append((vf >= 0.5).astype(int))

    ep.y_true = np.concatenate(ep_t); ep.y_score = np.concatenate(ep_s); ep.y_pred = np.concatenate(ep_p)
    sp.y_true = np.concatenate(sp_t); sp.y_score = np.concatenate(sp_s); sp.y_pred = np.concatenate(sp_p)
    vt.y_true = np.concatenate(vt_t); vt.y_score = np.concatenate(vt_s); vt.y_pred = np.concatenate(vt_p)
    return {"epoch": ep, "subj_meanprob": sp, "subj_vote": vt}


# ---------------------------------------------------------------------------
# Train-on-A / test-on-B (cross-center; held-out test)
# ---------------------------------------------------------------------------

def fit_eval_subject(Xtr, ytr, Xte, yte, clf) -> CVResult:
    """Fit on train subjects, evaluate on test subjects (single split)."""
    clf.fit(Xtr, ytr)
    s = decision_scores(clf, Xte); p = clf.predict(Xte)
    res = CVResult()
    res.fold_metrics.append(compute_metrics(yte, s, p))
    res.y_true, res.y_score, res.y_pred = yte, s, p
    return res


def fit_eval_epoch(Xtr_e, ytr_e, Xte_e, yte_e, gte_e, clf) -> Dict[str, CVResult]:
    """Fit epoch model on train epochs; evaluate epoch + subject aggregations."""
    clf.fit(Xtr_e, ytr_e)
    s = decision_scores(clf, Xte_e); p = clf.predict(Xte_e)
    ep = CVResult(); ep.fold_metrics.append(compute_metrics(yte_e, s, p))
    ep.y_true, ep.y_score, ep.y_pred = yte_e, s, p
    gids, ysub, mp, vf = _aggregate_epoch_scores(s, p, gte_e, yte_e)
    sp = CVResult(); sp.fold_metrics.append(compute_metrics(ysub, mp))
    sp.y_true, sp.y_score, sp.y_pred = ysub, mp, (mp >= 0.5).astype(int)
    sp.groups = gids
    vt = CVResult(); vt.fold_metrics.append(compute_metrics(ysub, vf))
    vt.y_true, vt.y_score, vt.y_pred = ysub, vf, (vf >= 0.5).astype(int)
    vt.groups = gids
    return {"epoch": ep, "subj_meanprob": sp, "subj_vote": vt}


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def bootstrap_ci_metric(y: np.ndarray, score: np.ndarray, pred: np.ndarray,
                        metric: str = "bal_acc", n_boot: int = 1000,
                        alpha: float = 0.05, seed: int = RANDOM_STATE
                        ) -> Tuple[float, float, float]:
    """
    Bootstrap CI (resample units) for a chosen metric.

    bal_acc is fully vectorised across resamples (fast); other metrics fall back
    to a per-resample loop.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y); pred = np.asarray(pred); score = np.asarray(score)
    n = len(y)
    point = compute_metrics(y, score, pred)[metric]
    if n == 0:
        return point, np.nan, np.nan

    if metric == "bal_acc":
        pos_v = (y == 1); corr_v = (pred == y)
        chunk = max(1, int(5e6 // max(n, 1)))   # bound memory of index matrix
        vals_list = []
        done = 0
        while done < n_boot:
            b = min(chunk, n_boot - done)
            B = rng.integers(0, n, size=(b, n))
            pos = pos_v[B]; corr = corr_v[B]
            p = pos.sum(1); ng = (~pos).sum(1)
            tp = (corr & pos).sum(1); tn = (corr & ~pos).sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                sens = np.where(p > 0, tp / p, np.nan)
                spec = np.where(ng > 0, tn / ng, np.nan)
            vals_list.append(0.5 * (sens + spec))
            done += b
        vals = np.concatenate(vals_list)
        vals = vals[np.isfinite(vals)]
    else:
        vals = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            if len(np.unique(y[idx])) < 2:
                continue
            vals.append(compute_metrics(y[idx], score[idx], pred[idx])[metric])
        vals = np.array(vals)
    if len(vals) == 0:
        return point, np.nan, np.nan
    return (point, float(np.percentile(vals, 100 * alpha / 2)),
            float(np.percentile(vals, 100 * (1 - alpha / 2))))


def wilcoxon_folds(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """Two-sided Wilcoxon signed-rank on paired fold metrics (a vs b)."""
    n = min(len(a), len(b)); a, b = a[:n], b[:n]
    if n < 3 or np.allclose(a, b):
        return dict(stat=np.nan, pval=np.nan, sig=False, delta=float(np.mean(a) - np.mean(b)))
    try:
        st, pv = stats.wilcoxon(a, b, alternative="two-sided")
    except Exception:
        st, pv = np.nan, np.nan
    return dict(stat=float(st), pval=float(pv), sig=bool(pv < 0.05),
                delta=float(np.mean(a) - np.mean(b)))


def mcnemar_test(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, float]:
    """McNemar test on paired subject predictions (correct/incorrect)."""
    ca = (pred_a == y); cb = (pred_b == y)
    n01 = int(np.sum(~ca & cb)); n10 = int(np.sum(ca & ~cb))
    if n01 + n10 == 0:
        return dict(n01=n01, n10=n10, stat=np.nan, pval=1.0)
    # exact binomial (robust for small samples)
    k = min(n01, n10)
    pv = float(stats.binomtest(k, n01 + n10, 0.5).pvalue)
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    return dict(n01=n01, n10=n10, stat=float(stat), pval=pv)


# ----- DeLong test for two correlated ROC AUCs -----

def _compute_midrank(x: np.ndarray) -> np.ndarray:
    J = np.argsort(x); Z = x[J]; N = len(x)
    T = np.zeros(N); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N); T2[J] = T
    return T2


def _fast_delong(scores: np.ndarray, y: np.ndarray):
    """Fast DeLong covariance for multiple correlated predictors.
    scores: (k_predictors, n). y: binary labels."""
    order = np.argsort(-y)  # positives first
    y = y[order]; scores = scores[:, order]
    m = int(np.sum(y == 1)); n = len(y) - m
    pos = scores[:, :m]; neg = scores[:, m:]
    k = scores.shape[0]
    tx = np.array([_compute_midrank(pos[r]) for r in range(k)])
    ty = np.array([_compute_midrank(neg[r]) for r in range(k)])
    tz = np.array([_compute_midrank(scores[r]) for r in range(k)])
    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1) / 2) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    sx = np.cov(v01); sy = np.cov(v10)
    sx = np.atleast_2d(sx); sy = np.atleast_2d(sy)
    cov = sx / m + sy / n
    return aucs, cov


def delong_test(y: np.ndarray, score_a: np.ndarray, score_b: np.ndarray) -> Dict[str, float]:
    """Two-sided DeLong test for AUC(a) == AUC(b) on the same samples."""
    y = np.asarray(y);
    if len(np.unique(y)) < 2:
        return dict(auc_a=np.nan, auc_b=np.nan, pval=np.nan)
    scores = np.vstack([score_a, score_b])
    aucs, cov = _fast_delong(scores, y)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        pv = 1.0 if aucs[0] == aucs[1] else np.nan
        z = np.nan
    else:
        z = (aucs[0] - aucs[1]) / np.sqrt(var)
        pv = float(2 * stats.norm.sf(abs(z)))
    return dict(auc_a=float(aucs[0]), auc_b=float(aucs[1]), z=float(z), pval=pv)


def permutation_test_metric(y, score, pred, metric="bal_acc",
                            n_perm=2000, seed=RANDOM_STATE) -> Dict[str, float]:
    """Label-permutation test for a metric being above chance."""
    rng = np.random.default_rng(seed)
    obs = compute_metrics(y, score, pred)[metric]
    null = []
    for _ in range(n_perm):
        yp = rng.permutation(y)
        null.append(compute_metrics(yp, score, pred)[metric])
    null = np.array(null)
    pv = float((np.sum(null >= obs) + 1) / (n_perm + 1))
    return dict(observed=obs, null_mean=float(null.mean()), pval=pv)
