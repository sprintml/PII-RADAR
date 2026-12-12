"""Turning a composed config into the argument dataclasses: defaults, overrides, trainer class, validation."""

import json

import pytest

from src.edit_regen.config import (
    TextDataArguments,
    TextModelArguments,
    TextTrainingArguments,
    args_from_config,
    compose_config,
    parse_args,
    save_args,
)
from tests.config.helpers import TEXT


def test_the_recipe_materializes_its_documented_arguments():
    model, data, training = args_from_config(compose_config(overrides=[TEXT]))
    assert model.model_name_or_path == "Qwen/Qwen3-0.6B"
    assert model.llm_name == "text_profile_conditioned_regen_qwen3"
    assert model.attn_implementation == "sdpa"
    assert data.tasks == ["template_profile_multilingual_train", "template_profile_multilingual_ip_train"]
    assert training.learning_rate == pytest.approx(1e-4)
    assert training.lr_scheduler_type == "cosine"
    # global_train_batch_size 128 over one rank of 8.
    assert training.gradient_accumulation_steps == 16
    assert training.trainer_class == "ProfileConditionedReGenTrainer"
    assert training.train_sampling_strategy == "group_by_length"


def test_command_line_overrides_take_precedence_over_the_preset(tmp_path):
    config = compose_config(
        overrides=[
            TEXT,
            f"trainer.output_dir={tmp_path}",
            "trainer.learning_rate=0.5",
            "data.eval_num_samples=512",
            "trainer.report_to=none",
        ]
    )
    _, data, training = parse_args(config, save_config=False)
    assert training.learning_rate == pytest.approx(0.5)
    assert data.eval_num_samples == 512
    assert training.output_dir == str(tmp_path)


@pytest.mark.parametrize("trainer_class", ["Trainer", "ReGenTrainer"])
def test_explicit_trainer_class_bypasses_automatic_inference(trainer_class):
    config = compose_config(overrides=[TEXT, f"trainer.trainer_class={trainer_class}"])
    _, _, training = args_from_config(config)
    assert training.trainer_class == trainer_class


def test_unknown_trainer_class_is_rejected():
    config = compose_config(overrides=[TEXT, "trainer.trainer_class=UnknownTrainer"])
    with pytest.raises(ValueError, match="Unknown trainer_class"):
        args_from_config(config)


def test_automatic_trainer_class_uses_standard_trainer_for_non_regen_model():
    # The ReGen recipe leaves trainer_class on `auto`.
    config = compose_config(overrides=[TEXT, "model.architecture.llm_name=qwen3"])
    _, _, training = args_from_config(config)
    assert training.trainer_class == "Trainer"


@pytest.mark.parametrize(
    ("override", "expected_path"),
    [
        ("num_train_epochs=5", "trainer.num_train_epochs"),
        ("max_steps=100", "trainer.max_steps"),
        ("eval_num_samples=10", "data.eval_num_samples"),
        ("lerning_rate=1e-5", "trainer.learning_rate"),
        ("upsample_factor=4", "model.architecture.upsample_factor"),
    ],
)
def test_root_level_override_is_rejected_with_the_right_path(override, expected_path):
    config = compose_config(overrides=[TEXT, f"+{override}"])
    with pytest.raises(ValueError) as error:
        args_from_config(config)
    message = str(error.value)
    assert override.split("=")[0] in message
    assert expected_path in message


def test_saved_args_record_the_model_and_training_arguments(tmp_path):
    model = TextModelArguments(model_name_or_path="model", llm_name="smol")
    data = TextDataArguments(tasks="task")
    training = TextTrainingArguments(output_dir=str(tmp_path), report_to="none")
    payload = json.loads(save_args(model, data, training).read_text())
    assert payload["model_args"]["llm_name"] == "smol"
    assert payload["training_args"]["output_dir"] == str(tmp_path)


def test_a_negative_loss_weight_is_rejected(tmp_path):
    training = TextTrainingArguments(output_dir=str(tmp_path), report_to="none")
    training.lambda_copy = -1
    with pytest.raises(ValueError, match="lambda_copy"):
        training.validate_regen_loss_weights()


def test_global_batch_size_tracks_world_size(monkeypatch, tmp_path):
    # global_train_batch_size=128 over 16 ranks of 8 needs no accumulation.
    monkeypatch.setenv("WORLD_SIZE", "16")
    config = compose_config(
        overrides=[TEXT, f"trainer.output_dir={tmp_path}", "trainer.report_to=none"]
    )
    _, _, training = args_from_config(config)
    assert training.gradient_accumulation_steps == 1

    monkeypatch.setenv("WORLD_SIZE", "3")
    with pytest.raises(ValueError, match="must be divisible"):
        args_from_config(config)
