"""ROC metrics of a membership score, without scikit-learn.

``score_attack`` reproduces ``sklearn.metrics.roc_curve`` (``drop_intermediate=True``)
and ``roc_auc_score`` operation for operation, so the bootstrapped CSVs match the
ones the source pipeline wrote with scikit-learn.
"""

from __future__ import annotations

import numpy as np

METRICS = ("AUC", "TPR@1%FPR", "TPR@5%FPR")


def _binary_clf_curve(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """False and true positive counts at every distinct threshold, highest score first."""
    order = np.argsort(scores, kind="mergesort")[::-1]
    scores = scores[order]
    labels = labels[order]
    distinct = np.where(np.diff(scores))[0]
    threshold_idxs = np.r_[distinct, labels.size - 1]
    tps = np.cumsum(labels * 1.0, dtype=np.float64)[threshold_idxs]
    fps = 1 + threshold_idxs - tps
    return fps, tps


def roc_curve(labels, scores) -> tuple[np.ndarray, np.ndarray]:
    """``(fpr, tpr)`` with collinear points dropped and the (0, 0) corner prepended."""
    labels = np.asarray(labels).ravel() == 1
    scores = np.asarray(scores, dtype=np.float64).ravel()
    fps, tps = _binary_clf_curve(labels, scores)
    if len(fps) > 2:
        keep = np.where(np.r_[True, np.logical_or(np.diff(fps, 2), np.diff(tps, 2)), True])[0]
        fps, tps = fps[keep], tps[keep]
    fps, tps = np.r_[0, fps], np.r_[0, tps]
    return fps / fps[-1], tps / tps[-1]


def score_attack(scores, labels) -> dict[str, float]:
    """AUC and the TPR at 1% and 5% FPR (fractions) of higher-is-member ``scores``."""
    labels = np.asarray(labels).ravel()
    if np.unique(labels).size != 2:
        raise ValueError("ROC metrics need both membership classes")
    fpr, tpr = roc_curve(labels, scores)
    return {
        "AUC": float(np.trapezoid(tpr, fpr)),
        "TPR@1%FPR": float(np.interp(0.01, fpr, tpr)),
        "TPR@5%FPR": float(np.interp(0.05, fpr, tpr)),
    }
