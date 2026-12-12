"""`ProfileConditionedRadarTrainer`: the optimizer it builds around each PII-RADAR model."""

from types import SimpleNamespace

import pytest

from src.radar.trainer.profile_conditioned_radar import ProfileConditionedRadarTrainer
from tests.support.radar import non_conditioned_model, text_profile_model


@pytest.mark.parametrize("build_model", [non_conditioned_model, text_profile_model])
def test_the_optimizer_has_exactly_the_head_groups(build_model):
    trainer = object.__new__(ProfileConditionedRadarTrainer)
    trainer.model = build_model()
    trainer.optimizer = None
    trainer.args = SimpleNamespace(
        decoder_lora_learning_rate=3e-4, decoder_lora_weight_decay=0.01,
        copy_gate_learning_rate=None, copy_gate_weight_decay=0.0,
        frame_expand_learning_rate=None, frame_expand_weight_decay=0.0,
        full_decoder_learning_rate=None, full_decoder_weight_decay=0.01,
        learning_rate=1e-4,
        adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-8,
    )
    optimizer = ProfileConditionedRadarTrainer.create_optimizer(trainer)
    assert {group["name"] for group in optimizer.param_groups} == {
        "decoder_lora", "copy_gate", "frame_expand"
    }
