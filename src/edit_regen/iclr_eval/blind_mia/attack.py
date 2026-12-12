# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_curve
FPR_BUDGETS = (0.01, 0.05)
METRIC_NAMES = ('auc',) + tuple((f'tpr@{int(budget * 100)}%fpr' for budget in FPR_BUDGETS))

def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, fpr_budget: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    return float(tpr[fpr <= fpr_budget].max())
