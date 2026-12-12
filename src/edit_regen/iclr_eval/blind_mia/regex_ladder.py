# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from collections.abc import Callable, Sequence
import numpy as np
from sklearn.metrics import roc_auc_score
from ..benchmarks.ladder_rungs import LOOSE_BY_KIND, STRICT_BY_KIND, SUPPORTED_KINDS
from ..benchmarks.shapes import SAME_TYPE, is_placeholder, shape_verdict
from ..blind_mia.regen_slots import MAX_CANDIDATE_LENGTH, trim_candidate
from .attack import FPR_BUDGETS, METRIC_NAMES, tpr_at_fpr
PRESENT = 'present'
LOOSE = 'loose'
SHAPE = 'shape'
STRICT = 'strict'
RUNGS = (PRESENT, LOOSE, SHAPE, STRICT)
GOLD_PASS = 'gold_pass'
SURROGATE_PASS = 'surrogate_pass'
ADVANTAGE = 'advantage'
POINT_COLUMNS = (GOLD_PASS, SURROGATE_PASS, ADVANTAGE)
AUC = 'auc'
AUC_SE = 'auc_se'
CELL_METRIC_NAMES = (*METRIC_NAMES, AUC_SE)
RULE_AUC, RULE_AUC_SE = ('rule_auc', 'rule_auc_se')
RULE_METRIC_NAMES = (RULE_AUC, RULE_AUC_SE)

def _present(value: str) -> bool:
    return '\n' not in value and len(value) <= MAX_CANDIDATE_LENGTH and (not is_placeholder(value))

def _rung_predicates(kind: str) -> tuple[Callable[[str], bool], ...]:
    return (_present, LOOSE_BY_KIND[kind], lambda value: shape_verdict(value, kind) == SAME_TYPE, STRICT_BY_KIND[kind])

def ladder_score(value: str, kind: str) -> int | None:
    """Rungs passed before the first failure, 0..`MAX_SCORE`; None for a kind without rungs."""
    if kind not in SUPPORTED_KINDS:
        return None
    stripped = str(value).strip()
    candidate = trim_candidate(stripped)
    if not candidate or is_placeholder(stripped):
        return 0
    score = 0
    for predicate in _rung_predicates(kind):
        if not predicate(candidate):
            break
        score += 1
    return score

def rung_column(rung: str, column: str) -> str:
    """Column name of one operating point statistic, e.g. `strict_advantage`."""
    return f'{rung}_{column}'

def auc_standard_error(member_scores: Sequence[float], nonmember_scores: Sequence[float]) -> float:
    """The DeLong standard error of the ROC-AUC of two score pools; NaN when a side holds fewer than two values.

    A ladder score is one of five integers, so the two pools tie constantly and the Hanley-McNeil closed form, which
    assumes a continuous score, is the wrong approximation. DeLong's structural components take the ties at their
    half credit exactly: `v10` is, per member, the share of non-members it beats with a tie counting half and `v01`
    its mirror, the AUC is the mean of `v10`, and its variance is `var(v10) / n_members + var(v01) / n_nonmembers`.
    """
    members = np.sort(np.asarray(member_scores, dtype=float))
    nonmembers = np.sort(np.asarray(nonmember_scores, dtype=float))
    if min(len(members), len(nonmembers)) < 2:
        return float('nan')
    below = np.searchsorted(nonmembers, members, 'left') + np.searchsorted(nonmembers, members, 'right')
    at_or_below = np.searchsorted(members, nonmembers, 'left') + np.searchsorted(members, nonmembers, 'right')
    v10 = below / (2 * len(nonmembers))
    v01 = 1.0 - at_or_below / (2 * len(members))
    return float(np.sqrt(v10.var(ddof=1) / len(members) + v01.var(ddof=1) / len(nonmembers)))

def _attack_metrics(y: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """`CELL_METRIC_NAMES` of one score vector: AUC, TPR at the FPR budgets, and the AUC's standard error."""
    return {AUC: float(roc_auc_score(y, scores)), **{f'tpr@{int(budget * 100)}%fpr': tpr_at_fpr(y, scores, budget) for budget in FPR_BUDGETS}, AUC_SE: auc_standard_error(scores[y == 1], scores[y == 0])}

def cell_metrics(member_scores: Sequence[int], nonmember_scores: Sequence[int]) -> dict[str, float]:
    """AUC and TPR at the FPR budgets of the full ladder, then per rung k: the gold pass, surrogate pass and
    advantage of the hard rule at k, the AUC of that rule read on its own (`<rung>_rule_auc`, the advantage on the
    AUC scale), and the AUC / TPR of the adversary that stops at rung k."""
    members = np.asarray(member_scores, dtype=float)
    nonmembers = np.asarray(nonmember_scores, dtype=float)
    scores = np.concatenate([members, nonmembers])
    y = np.concatenate([np.ones(len(members), dtype=int), np.zeros(len(nonmembers), dtype=int)])
    metrics = _attack_metrics(y, scores)
    for level, rung in enumerate(RUNGS, start=1):
        gold_pass, surrogate_pass = (float((members >= level).mean()), float((nonmembers >= level).mean()))
        metrics[rung_column(rung, GOLD_PASS)] = gold_pass
        metrics[rung_column(rung, SURROGATE_PASS)] = surrogate_pass
        metrics[rung_column(rung, ADVANTAGE)] = gold_pass - surrogate_pass
        rule = _attack_metrics(y, (scores >= level).astype(float))
        metrics[rung_column(rung, RULE_AUC)] = rule[AUC]
        metrics[rung_column(rung, RULE_AUC_SE)] = rule[AUC_SE]
        for name, value in _attack_metrics(y, np.minimum(scores, level)).items():
            metrics[rung_column(rung, name)] = value
    return metrics
