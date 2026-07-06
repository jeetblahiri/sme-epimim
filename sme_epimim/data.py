"""
data.py - Dataset indexing and leakage-safe subject grouping.

The preprocessed datasets live in::

    preprocessed_ihbas/{Train,Test}/{Epileptic,Mimickers}/<stem>.npy
    preprocessed_max/{Train,Test}/{Epileptic,Mimickers}/<stem>.npy

Each .npy is float32 (N_epochs, 19, 1250)  (10 s @ 125 Hz, average-referenced).

Ground truth for the binary task is taken from the *folder structure*
(Center = which root, Class = Epileptic/Mimickers, Split = Train/Test). The
metadata CSV is used only to (a) recover the clinical Subtype where the
filename matches, and (b) collapse multi-session recordings onto a single
subject id so that subject-grouped CV never leaks a subject across folds.

Two data-integrity facts discovered during exploration and handled here:

  * MAX subject ``SKMS384809`` is labelled BOTH Epileptic and Mimickers (in the
    metadata and in the npy folders). Its label is irreconcilable, so every
    recording of this subject is dropped (``DROP_SUBJECTS``).
  * Several MAX subjects have multiple sessions whose stems are
    ``<subject_id><session digit>`` (e.g. SKDD5900531/2). These collapse onto
    the metadata subject id via ``subject_id_from_stem`` so they stay together.

No multi-session subject spans the Train/Test boundary, so the official splits
are subject-disjoint and safe to use as held-out test sets.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent.parent  # project root

CENTERS = {
    "IHBAS": HERE / "preprocessed_ihbas",
    "MAX": HERE / "preprocessed_max",
}
METADATA_CSV = HERE / "edf_subject_metadata_final.csv"

CLASSES = ["Mimickers", "Epileptic"]          # label index: Mimickers=0, Epileptic=1
CLASS_TO_LABEL = {"Mimickers": 0, "Epileptic": 1}
LABEL_TO_CLASS = {0: "Mimickers", 1: "Epileptic"}
SPLITS = ["Train", "Test"]

# Subjects whose class label is irreconcilably ambiguous -> dropped entirely.
DROP_SUBJECTS = {"SKMS384809"}

# The canonical 19-channel 10-20 montage order produced by the preprocessors.
CHANNELS = [
    "Fp1", "Fp2",
    "F7", "F3", "Fz", "F4", "F8",
    "T7", "C3", "Cz", "C4", "T8",
    "P7", "P3", "Pz", "P4", "P8",
    "O1", "O2",
]
N_CHANNELS = len(CHANNELS)
SFREQ = 125.0
SEG_SAMPLES = 1250


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------

def load_metadata() -> Dict[str, dict]:
    """Return {Subject_ID: row dict} from the metadata CSV (last row wins)."""
    meta: Dict[str, dict] = {}
    with open(METADATA_CSV, newline="") as fh:
        for row in csv.DictReader(fh):
            meta[row["Subject_ID"].strip()] = {k: (v or "").strip()
                                               for k, v in row.items()}
    return meta


def subject_id_from_stem(stem: str, meta_ids: set) -> str:
    """
    Map an npy filename stem to a leakage-safe subject id.

    If the stem is a known metadata subject id it is returned unchanged.
    Otherwise trailing digits are stripped one at a time; the first prefix that
    matches a metadata subject id is returned (collapsing multi-session stems
    such as ``SKDD5900531`` -> ``SKDD590053``). If no prefix matches, the stem
    is its own subject. Over-merging (the worst case for an unmatched stem) only
    reduces effective subject count; it never leaks a subject across folds.
    """
    if stem in meta_ids:
        return stem
    b = stem
    while len(b) > 3 and b[-1].isdigit():
        b = b[:-1]
        if b in meta_ids:
            return b
    return stem


# ---------------------------------------------------------------------------
# Recording index
# ---------------------------------------------------------------------------

@dataclass
class Recording:
    path: Path
    center: str
    split: str          # "Train" | "Test"
    cls: str            # "Epileptic" | "Mimickers"
    label: int          # 1 | 0
    stem: str           # npy filename stem (recording id)
    subject: str        # leakage-safe subject id
    subtype: str        # clinical subtype (or "" if unmatched)
    n_epochs: int


def build_index(centers: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Scan the preprocessed directories and return a recording-level DataFrame.

    Columns: path, center, split, cls, label, stem, subject, subtype, n_epochs,
             group (center::subject — unique subject key for grouped CV).
    """
    centers = centers or list(CENTERS)
    meta = load_metadata()
    meta_ids = set(meta)

    records: List[Recording] = []
    for center in centers:
        root = CENTERS[center]
        for split in SPLITS:
            for cls in CLASSES:
                d = root / split / cls
                if not d.exists():
                    continue
                for p in sorted(d.glob("*.npy")):
                    stem = p.stem
                    subject = subject_id_from_stem(stem, meta_ids)
                    if subject in DROP_SUBJECTS:
                        continue
                    arr = np.load(p, mmap_mode="r")
                    n_epochs = int(arr.shape[0])
                    if n_epochs == 0:
                        continue
                    subtype = meta.get(subject, {}).get("Subtype", "")
                    records.append(Recording(
                        path=p, center=center, split=split, cls=cls,
                        label=CLASS_TO_LABEL[cls], stem=stem, subject=subject,
                        subtype=subtype, n_epochs=n_epochs,
                    ))

    df = pd.DataFrame([r.__dict__ for r in records])
    df["path"] = df["path"].astype(str)
    # Unique subject key for grouped CV: a subject id can in principle recur
    # across centers, so namespace it by center.
    df["group"] = df["center"] + "::" + df["subject"]
    return df.reset_index(drop=True)


def summarize_index(df: pd.DataFrame) -> str:
    """Human-readable summary of the recording index."""
    lines = ["Recording index summary", "=" * 60]
    for center, g in df.groupby("center"):
        lines.append(f"\n[{center}]  recordings={len(g)}  "
                     f"subjects={g['group'].nunique()}  "
                     f"epochs={int(g['n_epochs'].sum())}")
        for split, gs in g.groupby("split"):
            byc = gs.groupby("cls").agg(rec=("stem", "size"),
                                        subj=("group", "nunique"),
                                        ep=("n_epochs", "sum"))
            for cls, row in byc.iterrows():
                lines.append(f"   {split:5s} {cls:10s} "
                             f"rec={int(row['rec']):4d} subj={int(row['subj']):4d} "
                             f"epochs={int(row['ep']):6d}")
        subt = (g["subtype"].replace("", np.nan).notna()).mean()
        lines.append(f"   subtype-matched: {subt*100:.0f}% of recordings")
    return "\n".join(lines)


def load_epochs(path: str) -> np.ndarray:
    """Load an (N_epochs, 19, 1250) float32 array for one recording."""
    return np.load(path).astype(np.float32)


if __name__ == "__main__":
    df = build_index()
    print(summarize_index(df))
    out = HERE / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "recording_index.csv", index=False)
    print(f"\nWrote {out / 'recording_index.csv'}")
