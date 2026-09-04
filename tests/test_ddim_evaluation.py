import torch

from src.edit_regen.evaluation.ddim import _representation_metrics


def test_representation_metrics_match_identical_cohorts():
    generator = torch.Generator().manual_seed(17)
    values = torch.randn(64, 8, generator=generator)

    metrics = _representation_metrics(values, values.clone(), seed=31, projections=16)

    assert metrics["samples"] == 64
    assert metrics["dimensions"] == 8
    assert metrics["finite_sample_rate"] == 1.0
    assert metrics["normalized_mean_drift"] == 0.0
    assert metrics["diagonal_std_error"] == 0.0
    assert metrics["sliced_wasserstein_128"] == 0.0
    assert metrics["reference_sha256"] == metrics["generated_sha256"]
