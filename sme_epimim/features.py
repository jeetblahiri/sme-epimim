"""
features.py - Per-epoch Spectral Moment Embedding feature extraction.

Strategy
--------
For every 10 s epoch we compute the 19x19 channel covariance and cache it in
``vech`` form (the 190 upper-triangle entries) in two variants:

  * ``raw``  : C = X_c^T X_c /(T-1) + eps * (tr/N) I             (sme_core.compute_cov)
  * ``norm`` : trace-normalised  C_n = C * N / tr(C)             (amplitude-invariant)

Trace-normalisation maps the average eigenvalue to 1, removing the global
amplitude scale. Because IHBAS and MAX differ in recording amplitude, the
normalised covariance is the natural input for cross-center transfer, while the
raw covariance retains absolute power (useful within a center).

All SME projections are *derived* from the cached covariance on demand
(``featurize``), so the cache stays small (190 floats/epoch/variant) and any
projection / moment order can be evaluated without re-reading the EEG.

Projections (faithful to sme_core / sme_paper.tex):
  diag      : [diag(C^1) .. diag(C^p)]              -> 19p   (closed k-walks per channel)
  rowsum    : [C^1 1 .. C^p 1]                       -> 19p   (total outgoing coupling)
  vech      : [vech(C^1) .. vech(C^p)]               -> 190p  (lossless)
  trace     : [tr(C^k)/N , k=1..p]                   -> p     (ESD power sums)
  mp        : [tr(C^k)/N - m_k(gamma)]               -> p     (Marchenko-Pastur deviation)
  combined  : diag || rowsum                          -> 38p
  pocr      : POCR angular coords + Bhattacharyya     -> 19    (Panwar 2019 baseline)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sme_core as core  # noqa: E402
from sme_epimim import data as D  # noqa: E402

EPS = 1e-6
N = D.N_CHANNELS  # 19
_TRIU = np.triu_indices(N)
_VECH_LEN = _TRIU[0].size  # 190


# ---------------------------------------------------------------------------
# Batched covariance
# ---------------------------------------------------------------------------

def batched_cov(A: np.ndarray, reg: float = EPS) -> np.ndarray:
    """
    Regularised covariance for a batch of epochs.

    A : (n_epochs, 19, 1250)  channels x time.
    Returns (n_epochs, 19, 19) matching sme_core.compute_cov exactly
    (eps scaled by tr(C)/N).
    """
    A = A.astype(np.float64, copy=False)
    Ac = A - A.mean(axis=2, keepdims=True)              # center across time
    T = max(A.shape[2] - 1, 1)
    C = np.einsum("nct,ndt->ncd", Ac, Ac) / T           # (n,19,19)
    tr = np.trace(C, axis1=1, axis2=2) / N               # (n,)
    scale = np.clip(tr, 1e-10, None)
    C += reg * scale[:, None, None] * np.eye(N)[None]
    return C


def trace_normalize(C: np.ndarray) -> np.ndarray:
    """C -> C * N / tr(C); average eigenvalue becomes 1 (amplitude-invariant)."""
    tr = np.trace(C, axis1=1, axis2=2)                   # (n,)
    tr = np.clip(tr, 1e-12, None)
    return C * (N / tr)[:, None, None]


def cov_to_vech(C: np.ndarray) -> np.ndarray:
    """(n,19,19) -> (n,190) upper triangle (row-major)."""
    return C[:, _TRIU[0], _TRIU[1]]


def vech_to_cov(v: np.ndarray) -> np.ndarray:
    """(n,190) -> (n,19,19) symmetric."""
    n = v.shape[0]
    C = np.zeros((n, N, N), dtype=v.dtype)
    C[:, _TRIU[0], _TRIU[1]] = v
    C = C + np.transpose(C, (0, 2, 1))
    # diagonal was double-counted
    diag = np.arange(N)
    C[:, diag, diag] *= 0.5
    return C


# ---------------------------------------------------------------------------
# Batched matrix powers + projections
# ---------------------------------------------------------------------------

def _matrix_powers_batch(C: np.ndarray, p: int) -> List[np.ndarray]:
    """[C, C^2, ..., C^p] for a batch C (n,19,19)."""
    out = [C]
    Ck = C
    for _ in range(1, p):
        Ck = np.matmul(Ck, C)
        out.append(Ck)
    return out


def featurize(C: np.ndarray, kind: str, p: int) -> np.ndarray:
    """
    Derive an SME feature matrix (n_epochs, d) from a batch of covariances.

    kind in {diag, rowsum, vech, trace, mp, combined, pocr}.
    """
    if kind == "pocr":
        return _pocr_batch(C)

    powers = _matrix_powers_batch(C, p)
    diag_idx = np.arange(N)

    if kind == "diag":
        return np.concatenate([Ck[:, diag_idx, diag_idx] for Ck in powers], axis=1)
    if kind == "rowsum":
        return np.concatenate([Ck.sum(axis=2) for Ck in powers], axis=1)
    if kind == "vech":
        return np.concatenate([Ck[:, _TRIU[0], _TRIU[1]] for Ck in powers], axis=1)
    if kind == "trace":
        return np.stack([np.trace(Ck, axis1=1, axis2=2) / N for Ck in powers], axis=1)
    if kind == "combined":
        d = np.concatenate([Ck[:, diag_idx, diag_idx] for Ck in powers], axis=1)
        r = np.concatenate([Ck.sum(axis=2) for Ck in powers], axis=1)
        return np.concatenate([d, r], axis=1)
    if kind == "mp":
        T = D.SEG_SAMPLES
        gamma = min(N / T, 0.99)
        mp = np.array([core._mp_moment(k, gamma) for k in range(1, p + 1)])
        tr = np.stack([np.trace(Ck, axis1=1, axis2=2) / N for Ck in powers], axis=1)
        return tr - mp[None, :]
    raise ValueError(f"unknown kind {kind!r}")


def _pocr_batch(C: np.ndarray) -> np.ndarray:
    """POCR feature vector per epoch via sme_core.pocr_features (loops eigh)."""
    return np.stack([core.pocr_features(C[i]) for i in range(C.shape[0])], axis=0)


def feature_layout(kind: str, p: int) -> List[Tuple[int, int, int]]:
    """
    Return per-feature provenance triples (order_k, row, col) for a feature
    vector of (kind, p). Used by interpretability to map coefficients back to
    (moment order, channel/channel-pair). For trace/mp, (k,-1,-1).
    """
    layout: List[Tuple[int, int, int]] = []
    if kind == "diag":
        for k in range(1, p + 1):
            for j in range(N):
                layout.append((k, j, j))
    elif kind == "rowsum":
        for k in range(1, p + 1):
            for j in range(N):
                layout.append((k, j, -1))
    elif kind == "vech":
        for k in range(1, p + 1):
            for r, c in zip(_TRIU[0], _TRIU[1]):
                layout.append((k, int(r), int(c)))
    elif kind in ("trace", "mp"):
        for k in range(1, p + 1):
            layout.append((k, -1, -1))
    elif kind == "combined":
        for k in range(1, p + 1):
            for j in range(N):
                layout.append((k, j, j))
        for k in range(1, p + 1):
            for j in range(N):
                layout.append((k, j, -1))
    elif kind == "pocr":
        for j in range(N):
            layout.append((1, j, -1))
    return layout


# ---------------------------------------------------------------------------
# Extraction / caching
# ---------------------------------------------------------------------------

def extract_center(center: str, df_center, cache_dir: Path,
                   max_epochs: int | None = None, seed: int = 42) -> Path:
    """
    Extract and cache per-epoch covariance (vech, raw + norm) for one center.

    Saves <cache_dir>/<center>_cov.npz with:
        vech_raw  (E,190) float32
        vech_norm (E,190) float32
        rec       (E,) int32   -> row index into the (reset) df_center
    and <cache_dir>/<center>_recordings.csv (recording table, same row order).

    max_epochs : optional per-recording cap (random subsample, seeded) to bound
                 compute and per-recording dominance. None keeps all epochs.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    df_center = df_center.reset_index(drop=True)
    rng = np.random.default_rng(seed)

    vech_raw_all, vech_norm_all, rec_all, kept_counts = [], [], [], []
    for ridx, row in df_center.iterrows():
        A = D.load_epochs(row["path"])                  # (n,19,1250)
        n = A.shape[0]
        if max_epochs is not None and n > max_epochs:
            sel = np.sort(rng.choice(n, max_epochs, replace=False))
            A = A[sel]
            n = max_epochs
        C = batched_cov(A)
        Cn = trace_normalize(C)
        vech_raw_all.append(cov_to_vech(C).astype(np.float32))
        vech_norm_all.append(cov_to_vech(Cn).astype(np.float32))
        rec_all.append(np.full(n, ridx, dtype=np.int32))
        kept_counts.append(n)
        if (ridx + 1) % 25 == 0 or ridx + 1 == len(df_center):
            print(f"   [{center}] {ridx+1}/{len(df_center)} recordings, "
                  f"{sum(kept_counts)} epochs", flush=True)

    vech_raw = np.concatenate(vech_raw_all, axis=0)
    vech_norm = np.concatenate(vech_norm_all, axis=0)
    rec = np.concatenate(rec_all, axis=0)

    df_center = df_center.copy()
    df_center["n_epochs_kept"] = kept_counts
    out_npz = cache_dir / f"{center}_cov.npz"
    np.savez_compressed(out_npz, vech_raw=vech_raw, vech_norm=vech_norm, rec=rec)
    df_center.to_csv(cache_dir / f"{center}_recordings.csv", index=False)
    print(f"   [{center}] saved {out_npz.name}: epochs={len(rec)} "
          f"vech={vech_raw.shape}", flush=True)
    return out_npz


class CovCache:
    """Loads a cached center and serves derived feature matrices."""

    def __init__(self, center: str, cache_dir: Path, variant: str = "norm"):
        import pandas as pd
        z = np.load(cache_dir / f"{center}_cov.npz")
        self.center = center
        self.variant = variant
        self.vech = z["vech_raw" if variant == "raw" else "vech_norm"]
        self.rec = z["rec"]
        self.recordings = pd.read_csv(cache_dir / f"{center}_recordings.csv")
        self._cov = None

    @property
    def cov(self) -> np.ndarray:
        if self._cov is None:
            self._cov = vech_to_cov(self.vech.astype(np.float64))
        return self._cov

    def features(self, kind: str, p: int) -> np.ndarray:
        return featurize(self.cov, kind, p).astype(np.float32)

    # convenience accessors aligned to epochs
    @property
    def y(self) -> np.ndarray:
        return self.recordings["label"].to_numpy()[self.rec]

    @property
    def groups(self) -> np.ndarray:
        return self.recordings["group"].to_numpy()[self.rec]

    @property
    def split(self) -> np.ndarray:
        return self.recordings["split"].to_numpy()[self.rec]

    @property
    def rec_label(self) -> np.ndarray:
        return self.recordings["label"].to_numpy()

    @property
    def rec_group(self) -> np.ndarray:
        return self.recordings["group"].to_numpy()


if __name__ == "__main__":
    df = D.build_index()
    cache = D.HERE / "results" / "features"
    cap = int(os.environ.get("MAX_EPOCHS", "300"))
    print(f"Extracting covariance cache (per-recording cap={cap}) ...")
    for center, g in df.groupby("center"):
        extract_center(center, g, cache, max_epochs=cap)
