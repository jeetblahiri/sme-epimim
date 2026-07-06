"""
sme_epimim
==========
Spectral Moment Embedding (SME) applied to multi-center Epilepsy-vs-Mimickers
EEG classification.

Pipeline: per-epoch SME feature extraction -> (epoch-level | subject-level
aggregated) linear classification -> within-center, cross-center, and pooled
held-out evaluation with full statistics and interpretability.

Modules
-------
data      : dataset indexing, leakage-safe subject grouping, metadata join.
features  : epoch-level SME vectors (diag/rowsum/vech/trace/combined/MP) + POCR.
aggregate : subject-level aggregation strategies (feature- and decision-level).
evaluate  : linear classifiers, grouped CV, epoch+subject metrics, statistics.
interpret : interpretability computations and figures.
"""

__all__ = ["data", "features", "aggregate", "evaluate", "interpret"]
