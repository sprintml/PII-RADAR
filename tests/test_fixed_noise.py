import json

import pytest
import torch

from src.edit_regen.config import args_from_config, compose_config, experiment_name
from src.edit_regen.models.fixed_noise import (
    apply_fixed_empirical_noise,
    fixed_noise_scale_for_step,
    load_fixed_noise_statistics,
)


def test_fixed_noise_ramp_has_exact_endpoints_and_holds():
    assert fixed_noise_scale_for_step(
        0, target_scale=0.03, ramp_steps=284
    ) == 0.0
    assert fixed_noise_scale_for_step(
        283, target_scale=0.03, ramp_steps=284
    ) == pytest.approx(0.03)
    assert fixed_noise_scale_for_step(
        10_000, target_scale=0.03, ramp_steps=284
    ) == pytest.approx(0.03)


def test_fixed_noise_arithmetic_is_fp32_and_deterministic_with_epsilon():
    encoded = torch.tensor([[[1.0, 2.0]]], dtype=torch.bfloat16)
    std = torch.tensor([0.5, 2.0])
    epsilon = torch.tensor([[[2.0, -1.0]]])

    clean = apply_fixed_empirical_noise(encoded, std, scale=0.0)
    noisy = apply_fixed_empirical_noise(
        encoded, std, scale=0.25, epsilon=epsilon
    )

    assert clean.dtype is torch.float32
    assert torch.equal(clean, encoded.float())
    assert torch.equal(noisy, torch.tensor([[[1.25, 1.5]]]))


def test_fixed_noise_statistics_json_is_strictly_validated(tmp_path):
    path = tmp_path / "statistics.json"
    path.write_text(
        json.dumps(
            {
                "profile_count": 50,
                "coordinate_mean": [1.0, 2.0],
                "coordinate_std": [0.5, 1.5],
            }
        ),
        encoding="utf-8",
    )
    statistics = load_fixed_noise_statistics(path, expected_dimension=2)
    assert statistics.profile_count == 50
    assert torch.equal(statistics.coordinate_std, torch.tensor([0.5, 1.5]))


def test_fixed_noise_stack_composes_as_resumable_full_run():
    config = compose_config(overrides=["preset=profile_reconstruction/fixed_noise"])
    model, data, training = args_from_config(config)

    assert experiment_name(config) == (
        "modernbert_pretrained_qwen_bidi_lora_fixed_noise_10ep"
    )
    assert model.pretrained_ckpt_path.endswith(
        "modernbert_pretrained_qwen_bidi_lora_full_10ep/model.pth"
    )
    assert data.num_samples is None
    assert training.trainer_class == "FixedNoiseProfileEncodingTrainer"
    assert training.num_train_epochs == pytest.approx(10)
    assert training.max_steps == -1
    assert training.global_train_batch_size == 1024
    assert training.fixed_noise_scale == pytest.approx(0.03)
    assert training.fixed_noise_ramp_steps == 284
    assert training.resume_from_checkpoint is True
