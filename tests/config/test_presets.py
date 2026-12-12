"""Preset composition: every shipped preset, orthogonal group swaps and optional component groups."""

import pytest

from src.edit_regen.config import (
    args_from_config,
    compose_config,
    component_configs_from_config,
    experiment_name,
)
from tests.config.helpers import PRESETS, TEXT


@pytest.mark.parametrize("preset", PRESETS)
def test_every_preset_composes_and_materializes(preset):
    config = compose_config(overrides=[f"preset={preset}"])
    model, data, training = args_from_config(config)
    assert model.llm_name
    assert data.tasks
    assert training.trainer_class != "auto"
    assert experiment_name(config)


def test_orthogonal_groups_compose_on_top_of_a_preset():
    config = compose_config(
        overrides=[
            TEXT,
            "data=upsample3",
            "trainer.learning_rate=1e-5",
        ]
    )
    _, data, training = args_from_config(config)
    # The preset names its run explicitly; a data-group swap must not rename it.
    assert experiment_name(config) == "regen_new_better"
    assert data.tasks == ["template_profile_multilingual_upsample3_train",
                          "template_profile_multilingual_ip_upsample3_train"]
    assert training.learning_rate == pytest.approx(1e-5)
    assert training.trainer_class == "ProfileConditionedReGenTrainer"


def test_the_recipe_carries_only_the_decoder_component_groups():
    # The text-conditioned ReGen keeps only the decoder groups: rank-64 LoRAs
    # and both heads.
    text = component_configs_from_config(compose_config(overrides=[TEXT]))
    assert set(text) == {"decoder_lora_config", "trainable_components_config"}
    assert text["decoder_lora_config"].rank == 64
    assert tuple(text["trainable_components_config"].components) == (
        "loras",
        "copy_gate",
        "frame_expand",
    )


def test_a_dense_decoder_run_may_drop_the_lora_section():
    """It injects no adapters, so its component config carries none."""
    dense = component_configs_from_config(compose_config(overrides=[
        TEXT, "~model.lora", "model.trainable.components=[full_decoder,copy_gate,frame_expand]"]))
    assert dense["decoder_lora_config"] is None
