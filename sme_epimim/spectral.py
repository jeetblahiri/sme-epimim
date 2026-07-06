"""
spectral.py - Multiband Spectral Moment Embedding (MB-SME).

Motivation (from the broadband experiments)
--------------------------------------------
Plain SME computes the moments of a single broadband covariance. Two findings
motivate an enrichment that stays inside the covariance-moment + linear-model
framework:

  * Off-diagonal channel-pair structure (`vech`) is what carries the signal,
    while higher moment orders `p` only amplify noise on the broadband
    covariance (gamma = N/T ~ 0.015). The information that higher `p` fails to
    add is *frequency*, not higher powers.
  * The between-center shift is amplitude-driven, so amplitude-invariant
    *connectivity* should be separated from band *power*.

MB-SME therefore resolves the covariance by frequency band. Because the
cross-spectral density partitions the covariance over frequency
(Parseval: C = sum_b C_b), MB-SME is a *strict refinement* of plain SME --
exactly as `vech` refines the diagonal. Each band covariance C_b is then
decomposed into:

  connectivity  R_b = D_b^{-1/2} C_b D_b^{-1/2}      (amplitude-invariant; vech)
  band power    log diag(C_b)                          (per-channel relative power)
  tangent       logm(C_b)  (vech)                       (Riemannian/log-Euclidean)

and the SME moment machinery (powers, trace moments) applies per band.

Band covariances are obtained from a single real FFT per epoch as the
band-summed cross-spectral matrix C_b = Re( X_b X_b^H ) / T, which is symmetric
PSD and equals the time-domain covariance when summed over all bands.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from sme_epimim import data as D

N = D.N_CHANNELS
SFREQ = D.SFREQ
SEG = D.SEG_SAMPLES
EPS = 1e-6
_TRIU = np.triu_indices(N)
_OFFDIAG = np.where(_TRIU[0] != _TRIU[1])          # indices into vech that are off-diagonal
_DIAGIX = np.arange(N)

# Canonical EEG bands within the 0.5-40 Hz passband.
BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta":  (13.0, 30.0),
    "gamma": (30.0, 40.0),
}
BAND_NAMES = list(BANDS)


# ---------------------------------------------------------------------------
# Band cross-spectral covariances via rFFT
# ---------------------------------------------------------------------------

def band_covariances(A: np.ndarray, reg: float = EPS
                     ) -> Dict[str, np.ndarray]:
    """
    Per-band cross-spectral covariance for a batch of epochs.

    A : (n_epochs, 19, T) channels x time.
    Returns {band: (n_epochs, 19, 19)} symmetric PSD (regularised).
    """
    A = A.astype(np.float64, copy=False)
    A = A - A.mean(axis=2, keepdims=True)               # remove DC per channel
    Xf = np.fft.rfft(A, axis=2)                          # (n,19,F) complex
    freqs = np.fft.rfftfreq(A.shape[2], d=1.0 / SFREQ)   # (F,)
    T = A.shape[2]
    out = {}
    for b, (lo, hi) in BANDS.items():
        idx = np.where((freqs >= lo) & (freqs < hi))[0]
        Xb = Xf[:, :, idx]                              # (n,19,Fb)
        # Parseval-scaled cross-spectral matrix: factor 2/T^2 because all band
        # bins are interior (0.5-40 Hz, away from DC and Nyquist), so summing
        # C_b over all bands reproduces the time-domain covariance exactly.
        csd = np.einsum("ncf,ndf->ncd", Xb, np.conj(Xb)).real * (2.0 / T**2)
        # symmetrise (numerical) and regularise
        csd = 0.5 * (csd + np.transpose(csd, (0, 2, 1)))
        tr = np.clip(np.trace(csd, axis1=1, axis2=2) / N, 1e-12, None)
        csd = csd + reg * tr[:, None, None] * np.eye(N)[None]
        out[b] = csd
    return out


# ---------------------------------------------------------------------------
# Per-band derived quantities (all per-epoch, no fitting -> leakage-free)
# ---------------------------------------------------------------------------

def _vech(C: np.ndarray) -> np.ndarray:
    return C[:, _TRIU[0], _TRIU[1]]


def trace_normalize(C: np.ndarray) -> np.ndarray:
    tr = np.clip(np.trace(C, axis1=1, axis2=2), 1e-12, None)
    return C * (N / tr)[:, None, None]


def correlation(C: np.ndarray) -> np.ndarray:
    """D^{-1/2} C D^{-1/2}: unit-diagonal connectivity (amplitude-invariant)."""
    d = np.clip(C[:, _DIAGIX, _DIAGIX], 1e-12, None)
    inv = 1.0 / np.sqrt(d)
    return C * inv[:, :, None] * inv[:, None, :]


def log_power(C: np.ndarray) -> np.ndarray:
    """log of per-channel band power = log diag(C)  -> (n,19)."""
    return np.log(np.clip(C[:, _DIAGIX, _DIAGIX], 1e-12, None))


def logm_sym(C: np.ndarray) -> np.ndarray:
    """Matrix log of a batch of SPD matrices via batched symmetric eigh."""
    w, V = np.linalg.eigh(C)
    w = np.clip(w, 1e-10, None)
    return (V * np.log(w)[:, None, :]) @ np.transpose(V, (0, 2, 1))


def matrix_powers(C: np.ndarray, p: int) -> List[np.ndarray]:
    out = [C]
    Ck = C
    for _ in range(1, p):
        Ck = np.matmul(Ck, C)
        out.append(Ck)
    return out


# ---------------------------------------------------------------------------
# Feature assembly
# ---------------------------------------------------------------------------
#   mbconn   : connectivity vech(R_b) off-diagonal, concatenated over bands
#   mbpow    : log band power per channel, concatenated over bands
#   mbfull   : mbconn || mbpow   (the power/connectivity decomposition)
#   mbvech   : vech(trace_norm(C_b)) over bands     (band covariance, lossless)
#   mblogm   : vech(logm(C_b)) over bands           (tangent / log-Euclidean)
#   mbtrace  : [tr(C_b^k)/N , k=1..p] over bands     (per-band spectral shape)

def featurize_bands(bandcov: Dict[str, np.ndarray], kind: str,
                    p: int = 1) -> np.ndarray:
    if kind == "mbconn":
        return np.concatenate([_vech(correlation(bandcov[b]))[:, _OFFDIAG[0]]
                               for b in BAND_NAMES], axis=1)
    if kind == "mbpow":
        return np.concatenate([log_power(bandcov[b]) for b in BAND_NAMES], axis=1)
    if kind == "mbfull":
        conn = np.concatenate([_vech(correlation(bandcov[b]))[:, _OFFDIAG[0]]
                               for b in BAND_NAMES], axis=1)
        pw = np.concatenate([log_power(bandcov[b]) for b in BAND_NAMES], axis=1)
        return np.concatenate([conn, pw], axis=1)
    if kind == "mbvech":
        return np.concatenate([_vech(trace_normalize(bandcov[b]))
                               for b in BAND_NAMES], axis=1)
    if kind == "mblogm":
        return np.concatenate([_vech(logm_sym(bandcov[b]))
                               for b in BAND_NAMES], axis=1)
    if kind == "mbtrace":
        parts = []
        for b in BAND_NAMES:
            powers = matrix_powers(bandcov[b], p)
            parts.append(np.stack([np.trace(Ck, axis1=1, axis2=2) / N
                                   for Ck in powers], axis=1))
        return np.concatenate(parts, axis=1)
    raise ValueError(f"unknown MB-SME kind {kind!r}")


def feature_layout(kind: str) -> List[Tuple[str, int, int]]:
    """Provenance (band, row, col) per feature, for interpretability.
    For mbpow, (band, channel, -1)."""
    layout: List[Tuple[str, int, int]] = []
    off_r = _TRIU[0][_OFFDIAG]
    off_c = _TRIU[1][_OFFDIAG]
    if kind in ("mbconn",):
        for b in BAND_NAMES:
            for r, c in zip(off_r, off_c):
                layout.append((b, int(r), int(c)))
    elif kind == "mbpow":
        for b in BAND_NAMES:
            for j in range(N):
                layout.append((b, j, -1))
    elif kind == "mbfull":
        for b in BAND_NAMES:
            for r, c in zip(off_r, off_c):
                layout.append((b, int(r), int(c)))
        for b in BAND_NAMES:
            for j in range(N):
                layout.append((b, j, -1))
    elif kind in ("mbvech", "mblogm"):
        for b in BAND_NAMES:
            for r, c in zip(_TRIU[0], _TRIU[1]):
                layout.append((b, int(r), int(c)))
    return layout


# ---------------------------------------------------------------------------
# Extraction / caching  (same epoch sampling as features.extract_center)
# ---------------------------------------------------------------------------

def extract_center(center: str, df_center, cache_dir: Path,
                   max_epochs: int | None = 300, seed: int = 42) -> Path:
    """
    Cache per-band vech covariances for one center.

    Saves <cache_dir>/<center>_bandcov.npz with band_<name> (E,190) float32 and
    rec (E,). The SAME per-recording cap + seed as features.extract_center is
    used so epoch sampling matches the broadband cache exactly.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    df_center = df_center.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    store = {b: [] for b in BAND_NAMES}
    rec_all, kept = [], []
    for ridx, row in df_center.iterrows():
        A = D.load_epochs(row["path"])
        n = A.shape[0]
        if max_epochs is not None and n > max_epochs:
            sel = np.sort(rng.choice(n, max_epochs, replace=False))
            A = A[sel]; n = max_epochs
        bc = band_covariances(A)
        for b in BAND_NAMES:
            store[b].append(_vech(bc[b]).astype(np.float32))
        rec_all.append(np.full(n, ridx, dtype=np.int32))
        kept.append(n)
        if (ridx + 1) % 25 == 0 or ridx + 1 == len(df_center):
            print(f"   [{center}] {ridx+1}/{len(df_center)} recs, "
                  f"{sum(kept)} epochs", flush=True)
    payload = {f"band_{b}": np.concatenate(store[b], axis=0) for b in BAND_NAMES}
    payload["rec"] = np.concatenate(rec_all, axis=0)
    out = cache_dir / f"{center}_bandcov.npz"
    np.savez_compressed(out, **payload)
    print(f"   [{center}] saved {out.name}: epochs={len(payload['rec'])}", flush=True)
    return out


class BandCache:
    """Loads cached band covariances and serves MB-SME feature matrices."""

    def __init__(self, center: str, cache_dir: Path):
        import pandas as pd
        z = np.load(cache_dir / f"{center}_bandcov.npz")
        self.center = center
        self.rec = z["rec"]
        self._vech = {b: z[f"band_{b}"] for b in BAND_NAMES}
        self._cov = None
        self.recordings = pd.read_csv(cache_dir / f"{center}_recordings.csv")

    def _to_cov(self):
        if self._cov is None:
            cov = {}
            for b in BAND_NAMES:
                v = self._vech[b].astype(np.float64)
                C = np.zeros((v.shape[0], N, N))
                C[:, _TRIU[0], _TRIU[1]] = v
                C = C + np.transpose(C, (0, 2, 1))
                C[:, _DIAGIX, _DIAGIX] *= 0.5
                cov[b] = C
            self._cov = cov
        return self._cov

    def features(self, kind: str, p: int = 1) -> np.ndarray:
        return featurize_bands(self._to_cov(), kind, p).astype(np.float32)

    @property
    def y(self):
        return self.recordings["label"].to_numpy()[self.rec]

    @property
    def groups(self):
        return self.recordings["group"].to_numpy()[self.rec]

    @property
    def split(self):
        return self.recordings["split"].to_numpy()[self.rec]


if __name__ == "__main__":
    df = D.build_index()
    cache = D.HERE / "results" / "features"
    print("Extracting MB-SME band covariances (FFT cross-spectral) ...")
    for center, g in df.groupby("center"):
        extract_center(center, g, cache, max_epochs=300, seed=42)
