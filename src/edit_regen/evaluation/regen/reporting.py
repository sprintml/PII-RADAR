"""Human-readable stdout summary and the frozen metrics-JSON output path."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .artifacts import evaluation_name, run_name


def _format_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6f}"


def _print_results(result: Mapping[str, Any]) -> None:
    metrics = result["metrics"]
    print(
        " ".join(
            (
                f"TP={metrics['true_positives']}",
                f"TN={metrics['true_negatives']}",
                f"FP={metrics['false_positives']}",
                f"FN={metrics['false_negatives']}",
            )
        )
    )
    for pii_type, pii_metrics in metrics["pii_type_metrics"].items():
        values = [
            f"pii_type={pii_type!r}",
            f"samples={pii_metrics['sample_count']}",
            f"TP={pii_metrics['true_positives']}",
            f"FN={pii_metrics['false_negatives']}",
            f"TPR={_format_rate(pii_metrics['tpr'])}",
            f"FNR={_format_rate(pii_metrics['fnr'])}",
        ]
        if "replacement_accuracy" in pii_metrics:
            values.append(
                "replacement_accuracy="
                f"{_format_rate(pii_metrics['replacement_accuracy'])}"
            )
        print(" ".join(values))
    if "replacement_accuracy" in metrics:
        print(
            " ".join(
                (
                    f"replacement_accuracy={_format_rate(metrics['replacement_accuracy'])}",
                    f"story_token_accuracy={_format_rate(metrics['story_token_accuracy'])}",
                    f"story_exact_match_rate={_format_rate(metrics['story_exact_match_rate'])}",
                )
            )
        )
    print(
        " ".join(
            (
                f"TPR={_format_rate(metrics['tpr'])}",
                f"TNR={_format_rate(metrics['tnr'])}",
                f"FPR={_format_rate(metrics['fpr'])}",
                f"FNR={_format_rate(metrics['fnr'])}",
            )
        )
    )


def _output_path(
    output_dir: str,
    model_name: str,
    checkpoint_path: str | None,
    dataset_task: str | None,
    profile_conditioned: bool = False,
) -> Path:
    """Locate the frozen machine-readable metrics JSON for one evaluation.

    Shares :func:`run_name` and :func:`evaluation_name` with
    :func:`~.artifacts.artifact_run_directory`, so the JSON and the artifact
    directory for one run cannot end up under different names.
    """
    metric_name = (
        "profile_conditioned_metrics" if profile_conditioned else "copy_edit_metrics"
    )
    return (
        Path(output_dir)
        / run_name(model_name, checkpoint_path)
        / f"{evaluation_name(dataset_task)}_{metric_name}.json"
    )


__all__ = ["_format_rate", "_output_path", "_print_results"]
