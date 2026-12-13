"""Blind membership inference (Das et al., 2024, arXiv:2406.16201; ethz-spylab/Blind-MIA): never queries a model.

Attack = char n-gram `CountVectorizer` -> `MultinomialNB`; word-level BoW is degenerate here because
every email / phone / card is a unique token. Scores are log-odds `log P(member) - log P(non-member)`,
monotone in the probability (same AUC / TPR@FPR) but readable where `predict_proba` saturates at 0/1.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline, make_pipeline

from ..common.labels import FIELD_BY_PII_TYPE
from ..common.plot_utils import (
    FIGURE_SIZE_ONECOL_IN,
    RATE_CMAP_REVERSED,
    REFERENCE_LINE_STYLE,
    annotated_heatmap,
)
from .features import (  # noqa: F401 - re-exported: the notebooks import the vocabulary settings from here.
    MAX_FEATURES,
    PROFILE_FIELD,
    TEXT_FIELD,
    VECTORIZER_PARAMS_BY_FIELD,
    CellFeatures,
    featurise,
    top_features,
    vectorizer_params,
)

# Attack metrics read as adversary success, so the scale is reversed: green at 0, red at 1.
ATTACK_CMAP = RATE_CMAP_REVERSED

DATATYPE_FIELDS = tuple(FIELD_BY_PII_TYPE.values())

FPR_BUDGETS = (0.01, 0.05)
METRIC_NAMES = ("auc",) + tuple(f"tpr@{int(budget * 100)}%fpr" for budget in FPR_BUDGETS)
# Per-repeat flag of a label-free `runner.run_attack`: the raw score ranked members low on the training split, so the
# sign was flipped before scoring the test split.
FLIPPED = "flipped"
FLIPPED_SHARE = f"{FLIPPED}_share"
# Default x-axis of the score histograms: the supervised attack scores are log-odds.
LOG_ODDS_LABEL = "log-odds(member)"


OofByRun = dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]
# Builds an attacker over `CellFeatures`; the estimator is fitted on `(features_train, y_train)` and scores with
# `decision_function` when it has one (the label-free scorers) or the log-odds of `predict_log_proba` otherwise.
AttackFactory = Callable[[], BaseEstimator]
# Method name of `make_attack` in `runner.METHOD_ORDER`; the label-free names live in `unsupervised`.
SUPERVISED = "supervised NB"


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, fpr_budget: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    return float(tpr[fpr <= fpr_budget].max())


def nonblank_mask(values: pd.Series) -> np.ndarray:
    """The row filter `run_attack` applies before scoring, exposed so per-row metadata can be aligned
    with its scores."""
    values = values.fillna("")
    return (values.str.strip() != "").to_numpy()


class NaiveBayesAttack(BaseEstimator):
    """Bag-of-words attack on precomputed counts: the `MAX_FEATURES` most frequent train n-grams -> MultinomialNB.

    The count-space twin of `make_text_attack`: identical model, but the vectorisation happened once per cell
    (`features.featurise`) and `top_features` replays the `max_features` selection on the training rows.
    """

    def __init__(self, *, alpha: float = 1.0) -> None:
        self.alpha = alpha

    def fit(self, features: CellFeatures, y: np.ndarray) -> NaiveBayesAttack:
        self.columns_ = top_features(features.char)
        self.classifier_ = MultinomialNB(alpha=self.alpha).fit(features.char[:, self.columns_], y)
        return self

    def predict_log_proba(self, features: CellFeatures) -> np.ndarray:
        return self.classifier_.predict_log_proba(features.char[:, self.columns_])


def make_attack() -> NaiveBayesAttack:
    """The supervised attack of `runner.run_attack`: char n-gram counts -> MultinomialNB."""
    return NaiveBayesAttack()


def make_text_attack(field: str) -> Pipeline:
    """The same attack fitted on raw strings, for callers outside the per-cell split loop (`transfer`)."""
    return make_pipeline(
        CountVectorizer(max_features=MAX_FEATURES, **vectorizer_params(field)),
        MultinomialNB(alpha=1.0),
    )


def summary_row(repeats_df: pd.DataFrame, y: np.ndarray, **key_columns: object) -> dict:
    """One summary-table row: identifying keys, population sizes, metric means and stds."""
    return {
        **key_columns,
        "n_member": int(y.sum()),
        "n_nonmember": int(len(y) - y.sum()),
        **{f"{metric}_mean": repeats_df[metric].mean() for metric in METRIC_NAMES},
        **{f"{metric}_std": repeats_df[metric].std() for metric in METRIC_NAMES},
        **({FLIPPED_SHARE: float(repeats_df[FLIPPED].mean())} if FLIPPED in repeats_df else {}),
    }


def _flipped_cell(share: float) -> str:
    """The flipped-share cell of a summary row: blank for a supervised row, which has no orientation bit."""
    return "" if pd.isna(share) else f"{share:.2f}"


def format_table(results_df: pd.DataFrame, key_columns: Sequence[str]) -> pd.DataFrame:
    """Human-readable summary table with `mean ± std` metric cells, plus the flipped share when any row has one."""
    show_flipped = FLIPPED_SHARE in results_df
    return pd.DataFrame(
        [
            {
                **{column: row[column] for column in key_columns},
                "n_member": row["n_member"],
                "n_nonmember": row["n_nonmember"],
                **{
                    metric: f"{row[f'{metric}_mean']:.3f} ± {row[f'{metric}_std']:.3f}"
                    for metric in METRIC_NAMES
                },
                **({FLIPPED_SHARE: _flipped_cell(row[FLIPPED_SHARE])} if show_flipped else {}),
            }
            for _, row in results_df.iterrows()
        ]
    )


def plot_metric_matrices(
    results_df: pd.DataFrame,
    *,
    index_col: str | Sequence[str],
    column_col: str,
    index_order: Sequence[object],
    column_order: Sequence[object],
    title_prefix: str = "",
    metrics: Sequence[str] = METRIC_NAMES,
) -> None:
    """One `index_col x column_col` heatmap per metric of `metrics` (all three by default); a multi-column
    `index_col` takes tuples in `index_order`."""
    index = [index_col] if isinstance(index_col, str) else list(index_col)
    ylabel = index_col if isinstance(index_col, str) else " / ".join(index_col)
    for metric in metrics:
        piv = results_df.pivot_table(index=index, columns=column_col, values=f"{metric}_mean")
        piv = piv.reindex(index=list(index_order), columns=list(column_order))
        annotated_heatmap(
            piv,
            title=f"{title_prefix}mean {metric}",
            cbar_label=metric,
            fmt=".3f",
            cmap=ATTACK_CMAP,
            xlabel=column_col if column_col != "datatype" else "",
            ylabel=ylabel,
        )


def plot_metric_heatmaps(
    results_df: pd.DataFrame,
    row_col: str | Sequence[str],
    row_order: Sequence[object],
    fields: Sequence[str] = DATATYPE_FIELDS,
    title_prefix: str = "",
    metrics: Sequence[str] = METRIC_NAMES,
) -> None:
    """One `row_col x datatype` heatmap per metric of `metrics` (mean over repeats), one figure per metric."""
    plot_metric_matrices(
        results_df,
        index_col=row_col,
        column_col="datatype",
        index_order=row_order,
        column_order=fields,
        title_prefix=title_prefix,
        metrics=metrics,
    )


def plot_score_histograms(
    oof_by_run: OofByRun,
    row_order: Sequence[str],
    member_label: str,
    nonmember_label: str,
    fields: Sequence[str] = DATATYPE_FIELDS,
    score_label: str = LOG_ODDS_LABEL,
) -> None:
    """Per-population densities of the out-of-fold scores, one panel per run x datatype; skipped cells stay empty.

    `score_label` names the x-axis: the NB log-odds by default, something broader when label-free scorers share
    the figure, since their scores are not log-odds.
    """
    panel_width, panel_height = FIGURE_SIZE_ONECOL_IN
    _fig, axes = plt.subplots(
        len(row_order),
        len(fields),
        figsize=(panel_width * len(fields), panel_height * len(row_order)),
        squeeze=False,
    )
    for i, run in enumerate(row_order):
        for j, field in enumerate(fields):
            ax = axes[i, j]
            ax.set_title(f"{run} / {field}")
            if (run, field) not in oof_by_run:
                ax.set_axis_off()
                continue
            scores, y = oof_by_run[(run, field)]
            lo, hi = np.quantile(scores, [0.005, 0.995])
            plot_df = pd.DataFrame(
                {"log_odds": np.clip(scores, lo, hi), "population": np.where(y == 1, member_label, nonmember_label)}
            )
            sns.histplot(
                plot_df,
                x="log_odds",
                hue="population",
                hue_order=[member_label, nonmember_label],
                stat="density",
                common_norm=False,
                bins=60,
                element="step",
                ax=ax,
                legend=(i == 0 and j == len(fields) - 1),
            )
            ax.axvline(0.0, **REFERENCE_LINE_STYLE)
            ax.set_xlabel(score_label if i == len(row_order) - 1 else "")
    plt.show()


def plot_score_histograms_by_source(
    oof_by_run: OofByRun,
    source_labels_by_run: Mapping[tuple[str, str], np.ndarray],
    row_order: Sequence[str],
    nonmember_label: str,
    fields: Sequence[str] = DATATYPE_FIELDS,
) -> None:
    """`plot_score_histograms` with the members split by source; `source_labels_by_run` holds one label
    per out-of-fold score (aligned with `nonblank_mask`), non-member rows carrying `nonmember_label`."""
    member_sources = sorted(
        {label for labels in source_labels_by_run.values() for label in labels} - {nonmember_label}
    )
    hue_order = member_sources + [nonmember_label]
    panel_width, panel_height = FIGURE_SIZE_ONECOL_IN
    _fig, axes = plt.subplots(
        len(row_order),
        len(fields),
        figsize=(panel_width * len(fields), panel_height * len(row_order)),
        squeeze=False,
    )
    for i, run in enumerate(row_order):
        for j, field in enumerate(fields):
            ax = axes[i, j]
            ax.set_title(f"{run} / {field}")
            if (run, field) not in oof_by_run:
                ax.set_axis_off()
                continue
            scores, _y = oof_by_run[(run, field)]
            lo, hi = np.quantile(scores, [0.005, 0.995])
            plot_df = pd.DataFrame(
                {"log_odds": np.clip(scores, lo, hi), "source": source_labels_by_run[(run, field)]}
            )
            sns.histplot(
                plot_df,
                x="log_odds",
                hue="source",
                hue_order=hue_order,
                stat="density",
                common_norm=False,
                bins=60,
                element="step",
                ax=ax,
                legend=(i == 0 and j == len(fields) - 1),
            )
            ax.axvline(0.0, **REFERENCE_LINE_STYLE)
            ax.set_xlabel(LOG_ODDS_LABEL if i == len(row_order) - 1 else "")
    plt.show()


def source_auc_table(
    oof_by_run: OofByRun,
    source_labels_by_run: Mapping[tuple[str, str], np.ndarray],
    run_col: str = "run",
) -> pd.DataFrame:
    """AUC of each member source vs the whole non-member pool, decomposed from the pooled out-of-fold scores."""
    rows = []
    for (run, field), (scores, y) in oof_by_run.items():
        labels = np.asarray(source_labels_by_run[(run, field)])
        nonmember_scores = scores[y == 0]
        for source in sorted(set(labels[y == 1])):
            member_scores = scores[(y == 1) & (labels == source)]
            y_true = np.concatenate([np.ones(len(member_scores)), np.zeros(len(nonmember_scores))])
            rows.append(
                {
                    run_col: run,
                    "datatype": field,
                    "source": source,
                    "n_member": len(member_scores),
                    "auc": roc_auc_score(y_true, np.concatenate([member_scores, nonmember_scores])),
                }
            )
    return pd.DataFrame(rows)

