import torch

from src.edit_regen.evaluation.regen import CopyEditMetrics, _output_path


def test_copy_edit_metrics_are_internally_consistent():
    metrics = CopyEditMetrics()
    metrics.update(
        predicted_copy=torch.tensor([[True, False, False, True]]),
        copy_mask=torch.tensor([[True, True, False, False]]),
        edit_mask=torch.tensor([[False, False, True, True]]),
    )
    result = metrics.to_dict()
    assert result["sample_count"] == 1
    assert result["token_count"] == 4
    assert result["true_positives"] + result["false_negatives"] == result["edit_count"]
    assert result["true_negatives"] + result["false_positives"] == result["copy_count"]
    assert result["tpr"] == 0.5
    assert result["tnr"] == 0.5


def test_each_evaluation_task_has_a_distinct_output_path(tmp_path):
    checkpoint = "models/smoke/run/regen_state.pt"
    fresh = _output_path(str(tmp_path), "model", checkpoint, None)
    remote = _output_path(str(tmp_path), "model", checkpoint, "remote_task")
    assert fresh.name == "fresh_synthetic_copy_edit_metrics.json"
    assert remote.name == "remote_task_copy_edit_metrics.json"
    assert fresh != remote
