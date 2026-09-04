import math

import pytest
import torch

from src.edit_regen.evaluation import (
    PosteriorDiagnosticsAccumulator,
    ReconstructionAccumulator,
    deterministic_standard_normal,
    mean_token_cross_entropy,
    pack_profile_targets,
    posterior_diagnostics,
)


def test_row_keyed_standard_normal_is_batching_invariant():
    whole = deterministic_standard_normal(
        [10, 11, 12, 13],
        2,
        6,
        base_seed=91731,
        stream="test",
    )
    split = torch.cat(
        [
            deterministic_standard_normal(
                [10, 11], 2, 6, base_seed=91731, stream="test"
            ),
            deterministic_standard_normal(
                [12, 13], 2, 6, base_seed=91731, stream="test"
            ),
        ]
    )
    assert torch.equal(whole, split)


def test_reconstruction_accumulator_reports_exact_profile_metrics():
    input_ids = torch.tensor([[1, 2, 3], [4, 5, 0]])
    attention_mask = torch.tensor([[1, 1, 1], [1, 1, 0]])
    roles = torch.tensor([[1, 2, 0], [1, 2, 0]])
    field_ids = torch.tensor([[0, 0, -1], [0, 0, -1]])
    targets = pack_profile_targets(input_ids, attention_mask, roles, field_ids)

    logits = torch.full((2, 3, 8), -100.0)
    for row, length in enumerate(targets.lengths.tolist()):
        for position in range(length):
            logits[row, position, input_ids[row, position]] = 100.0

    accumulator = ReconstructionAccumulator(mode="test")
    accumulator.update(logits, targets, [20, 21])
    metrics = accumulator.finalize()

    assert metrics["profiles"] == 2
    assert metrics["full_exact_count"] == 2
    assert metrics["value_exact_count"] == 2
    assert metrics["prediction_hash_profiles"] == 2
    assert metrics["overall_accuracy"] == 1.0
    assert metrics["value_accuracy"] == 1.0


def _imperfect_reconstruction_batch():
    """Return targets and logits whose argmax is right on some tokens only."""
    input_ids = torch.tensor([[1, 2, 3], [4, 5, 0]])
    attention_mask = torch.tensor([[1, 1, 1], [1, 1, 0]])
    roles = torch.tensor([[1, 2, 0], [1, 2, 0]])
    field_ids = torch.tensor([[0, 1, -1], [0, 1, -1]])
    targets = pack_profile_targets(input_ids, attention_mask, roles, field_ids)
    generator = torch.Generator().manual_seed(11)
    logits = torch.randn((2, 3, 8), generator=generator)
    # Force a partial match so accuracy, exact rates, and EOS all differ.
    logits[0, 0, 1] = 50.0
    logits[1, 1, 7] = 50.0
    return targets, logits


def test_update_from_predictions_matches_the_logit_path():
    targets, logits = _imperfect_reconstruction_batch()

    from_logits = ReconstructionAccumulator(mode="test")
    from_logits.update(logits, targets, [20, 21])

    token = mean_token_cross_entropy(logits, targets)
    from_predictions = ReconstructionAccumulator(mode="test")
    from_predictions.update_from_predictions(
        logits.float().argmax(dim=-1),
        targets,
        [20, 21],
        token_loss_sum=float(token.token_sum),
    )

    assert from_logits.finalize() == from_predictions.finalize()


def test_update_from_predictions_rejects_a_shape_mismatch():
    targets, logits = _imperfect_reconstruction_batch()
    accumulator = ReconstructionAccumulator(mode="test")
    with pytest.raises(ValueError, match="packed target shape"):
        accumulator.update_from_predictions(
            logits.argmax(dim=-1)[:, :-1],
            targets,
            [20, 21],
            token_loss_sum=0.0,
        )


def test_posterior_diagnostics_recovers_a_standard_normal_cohort():
    generator = torch.Generator().manual_seed(7)
    mean = torch.randn((4096, 16), generator=generator, dtype=torch.float64)
    log_variance = torch.zeros((4096, 16), dtype=torch.float64)

    scalars, coordinates = posterior_diagnostics(mean, log_variance)

    assert scalars["profiles"] == 4096
    assert scalars["latent_dim"] == 16
    assert len(coordinates) == 16
    # Unit-variance posteriors with standard-normal means: KL per coordinate is
    # 0.5 * mu^2, so KL per profile approaches width / 2.
    assert scalars["kl_per_profile_mean"] == pytest.approx(8.0, rel=0.1)
    assert scalars["posterior_std_mean"] == pytest.approx(1.0)
    # Var(mu) + E[sigma^2] == 1 + 1 for this construction.
    assert scalars["aggregate_variance_mean"] == pytest.approx(2.0, rel=0.05)
    assert scalars["active_dimensions_variance_of_mu"] == 16


def test_posterior_diagnostics_is_zero_for_a_collapsed_posterior():
    mean = torch.zeros((32, 8), dtype=torch.float64)
    log_variance = torch.zeros((32, 8), dtype=torch.float64)

    scalars, _ = posterior_diagnostics(mean, log_variance)

    assert scalars["kl_per_profile_mean"] == pytest.approx(0.0)
    assert scalars["kl_per_dimension"] == pytest.approx(0.0)
    assert scalars["aggregate_variance_mean"] == pytest.approx(1.0)
    assert scalars["active_dimensions_variance_of_mu"] == 0
    assert scalars["active_dimensions_coordinate_kl"] == 0


def test_posterior_accumulator_is_chunking_invariant():
    generator = torch.Generator().manual_seed(3)
    mean = torch.randn((64, 5), generator=generator, dtype=torch.float64)
    log_variance = torch.randn((64, 5), generator=generator, dtype=torch.float64)

    whole, whole_coordinates = posterior_diagnostics(mean, log_variance)

    chunked = PosteriorDiagnosticsAccumulator(5)
    for start in range(0, 64, 7):
        chunked.update(mean[start : start + 7], log_variance[start : start + 7])
    chunked_scalars, chunked_coordinates = chunked.finalize()

    for key, value in whole.items():
        assert chunked_scalars[key] == pytest.approx(value, abs=1e-9), key
    for expected, actual in zip(whole_coordinates, chunked_coordinates, strict=True):
        for key, value in expected.items():
            assert actual[key] == pytest.approx(value, abs=1e-9), key


def test_posterior_diagnostics_rejects_an_empty_cohort():
    with pytest.raises(ValueError, match="at least one profile"):
        posterior_diagnostics(
            torch.zeros((0, 4), dtype=torch.float64),
            torch.zeros((0, 4), dtype=torch.float64),
        )


def test_posterior_diagnostics_kl_matches_the_closed_form():
    mean = torch.tensor([[1.0, -2.0]], dtype=torch.float64)
    log_variance = torch.tensor([[math.log(4.0), math.log(0.25)]], dtype=torch.float64)

    scalars, coordinates = posterior_diagnostics(mean, log_variance)

    expected = [
        0.5 * (1.0 + 4.0 - 1.0 - math.log(4.0)),
        0.5 * (4.0 + 0.25 - 1.0 - math.log(0.25)),
    ]
    assert coordinates[0]["coordinate_kl"] == pytest.approx(expected[0])
    assert coordinates[1]["coordinate_kl"] == pytest.approx(expected[1])
    assert scalars["kl_per_profile_mean"] == pytest.approx(sum(expected))
