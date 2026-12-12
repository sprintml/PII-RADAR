"""The ReGen recipe preset and the trainability selection it composes."""

import pytest

from src.edit_regen.config import (
    TrainableComponentsConfig,
    args_from_config,
    component_configs_from_config,
    compose_config,
)
from src.edit_regen.data.registry import TASKS
from tests.support.regen import LORAS_HEADS


def test_lora_and_full_decoder_are_mutually_exclusive():
    selection = TrainableComponentsConfig(components=("loras", "full_decoder"))
    with pytest.raises(ValueError, match="mutually exclusive"):
        selection.validate()


def test_regen_new_better_preset_is_the_lora_recipe_with_the_profile_in_the_row(bf16_capable):
    """The single-pass CTC recipe with the profile in input_ids, so no encoder,
    projector or reconstruction adapter: rank-64 decoder LoRAs and both heads,
    trained on the default mixture with its IP top-up."""
    config = compose_config(overrides=["preset=regen_new_better"])
    assert config.experiment_name == "regen_new_better"
    assert config.model.architecture.name == "text_profile_conditioned_regen"
    assert config.model.architecture.llm_name == "text_profile_conditioned_regen_qwen3"
    assert "encoder" not in config.model and "projector" not in config.model
    assert config.data.tasks == ["template_profile_multilingual_train",
                                 "template_profile_multilingual_ip_train"]
    assert config.data.eval_tasks == ["template_profile_multilingual_validation"]
    assert config.data.ip_eval_tasks == ["template_profile_multilingual_ip_validation"]
    assert tuple(config.model.trainable.components) == LORAS_HEADS
    assert (config.model.lora.rank, config.model.lora.alpha) == (64, 64.0)
    assert config.trainer.name == "base"

    model_args, _, training = args_from_config(config)
    assert model_args.upsample_factor == 10
    assert training.trainer_class == "ProfileConditionedReGenTrainer"
    assert training.output_dir == "outputs/regen/regen_new_better"
    assert training.lr_scheduler_type == "cosine"
    assert training.replacement_eval_steps == 1000
    assert (training.lambda_copy, training.lambda_edit, training.lambda_token) == (0.1, 2.0, 1.0)

    components = component_configs_from_config(config)
    assert components["decoder_lora_config"].rank == 64
    assert tuple(components["trainable_components_config"].components) == LORAS_HEADS

    for task in (*config.data.tasks, *config.data.eval_tasks, *config.data.ip_eval_tasks):
        assert TASKS[task]["_target_"].endswith(".CachedTextProfileTemplateDataset")
        assert "--language all" in TASKS[task]["precompute_command"]
