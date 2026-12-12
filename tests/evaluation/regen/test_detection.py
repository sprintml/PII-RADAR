"""Which copy thresholds a detection task records."""

from src.edit_regen.evaluation.regen.detection import _resolve_thresholds


def test_every_task_records_the_grid_and_always_holds_the_fixed_threshold():
    """Recording a curve on a holdout is not selecting a threshold on it."""
    assert _resolve_thresholds(thresholds=(0.25, 0.75), selection=None) == (0.25, 0.5, 0.75)
    selection = {
        "dataset": {"task": "ai4privacy_pii_masking_300k_english_validation"},
        "thresholds": [{"copy_threshold": 0.35, "recall": 0.6, "fpr": 0.02, "f1": 0.7}],
    }
    assert _resolve_thresholds(thresholds=(0.9,), selection=selection) == (0.35, 0.5, 0.9)
