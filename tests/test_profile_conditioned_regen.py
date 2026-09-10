import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch import nn
from transformers import PreTrainedTokenizerFast, Qwen3Config

from src.edit_regen.config import (
    TrainableComponentsConfig,
    args_from_config,
    compose_config,
)
from src.edit_regen.data.collator import ProfileConditionedRegenDataCollator
from src.edit_regen.models.lora import (
    inject_qwen_attention_lora,
    merge_qwen_attention_lora,
)
from src.edit_regen.models.regen import ProfileConditionedQwen3RegenLM


def _tokenizer(padding_side):
    backend = Tokenizer(
        WordLevel({"[PAD]": 0, "[UNK]": 1, "a": 2, "b": 3, "c": 4})
    )
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
    )
    tokenizer.padding_side = padding_side
    return tokenizer


def _qwen_config():
    return Qwen3Config(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=16,
        tie_word_embeddings=True,
        use_cache=False,
    )


def test_regen_presets_share_the_stack_and_differ_in_objective():
    base = compose_config(overrides=["preset=regen/base"])
    ce = compose_config(overrides=["preset=regen/ce"])
    ctc = compose_config(overrides=["preset=regen/ctc"])
    for config in (base, ce, ctc):
        assert config.model.architecture.llm_name == "profile_conditioned_regen_qwen3"
        assert config.model.trainable.components == ["loras", "copy_gate"]
        assert config.model.encoder.pooling == "windowed_mean"
        assert config.model.encoder.decoder_is_causal is False
        assert config.trainer.name == "replacement"
    assert base.model.architecture.replacement_objective is None
    assert ce.model.architecture.replacement_objective == "ce"
    assert ctc.model.architecture.replacement_objective == "ctc"
    assert ce.experiment_name != ctc.experiment_name


def test_conditioned_stack_materializes_training_arguments():
    conditioned = compose_config(config_name="evaluate", overrides=["preset=regen/ctc"])
    _, _, training = args_from_config(conditioned)
    assert training.trainer_class == "ProfileConditionedReGenTrainer"
    assert training.global_train_batch_size == 128
    assert training.per_device_train_batch_size == 8
    assert training.prediction_logging_steps is None
    assert training.replacement_eval_steps == 100
    assert training.field_balanced_replacement_loss is False

    enabled = compose_config(
        config_name="evaluate",
        overrides=[
            "preset=regen/ctc",
            "trainer.field_balanced_replacement_loss=true",
        ],
    )
    _, _, training = args_from_config(enabled)
    assert training.field_balanced_replacement_loss is True


def test_lora_and_full_decoder_are_mutually_exclusive():
    selection = TrainableComponentsConfig(components=("loras", "full_decoder"))
    try:
        selection.validate()
    except ValueError as error:
        assert "mutually exclusive" in str(error)
    else:
        raise AssertionError("Expected incompatible trainability to be rejected")


def test_conditioned_collator_pads_story_and_profile_independently():
    collator = ProfileConditionedRegenDataCollator(
        tokenizer=_tokenizer("left"),
        encoder_tokenizer=_tokenizer("right"),
        mlm=False,
    )
    batch = collator(
        [
            {
                "input_ids": [2, 3],
                "labels": [9, 3],
                "pii_positions": {"name": [1]},
                "encoder_input_ids": [2, 3, 4],
            },
            {
                "input_ids": [4],
                "labels": [9],
                "pii_positions": {"email": [0]},
                "encoder_input_ids": [3],
            },
        ]
    )
    assert batch["input_ids"].tolist() == [[2, 3], [0, 4]]
    assert batch["encoder_input_ids"].tolist() == [[2, 3, 4], [3, 0, 0]]
    assert batch["encoder_attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert batch["labels"].tolist() == [[9, 3], [-100, 9]]
    assert batch["other_fields"]["replacement_field_ids"] == [[-1, 0], [-1, 1]]


def test_profile_prefix_is_removed_from_story_outputs():
    class Encoder(nn.Module):
        output_slots = 1

        def forward(self, input_ids, attention_mask=None):
            return input_ids.float().unsqueeze(1)

    class Projector(nn.Module):
        def forward(self, values):
            return torch.cat((values, values), dim=-1)

    model = ProfileConditionedQwen3RegenLM(_qwen_config()).eval()
    model.encoder = Encoder()
    model.projector = Projector()
    model.trainable_components = ("copy_gate",)
    story = torch.tensor([[0, 2, 3], [4, 2, 3]])
    story_mask = torch.tensor([[0, 1, 1], [1, 1, 1]])
    first = model.forward_backbone(
        input_ids=story,
        attention_mask=story_mask,
        encoder_input_ids=torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]]),
    )
    changed = model.forward_backbone(
        input_ids=story,
        attention_mask=story_mask,
        encoder_input_ids=torch.tensor([[4, 3, 2, 1], [4, 3, 2, 1]]),
    )
    assert first.shape == (2, 3, 8)
    assert not torch.allclose(first, changed)


def test_explicit_profile_code_matches_encoder_path():
    class Encoder(nn.Module):
        output_dim = 4
        output_slots = 1

        def forward(self, input_ids, attention_mask=None):
            del attention_mask
            return input_ids.float().unsqueeze(1)

    class Projector(nn.Module):
        def forward(self, values):
            return torch.cat((values, values), dim=-1)

    model = ProfileConditionedQwen3RegenLM(_qwen_config()).eval()
    model.encoder = Encoder()
    model.projector = Projector()
    model.trainable_components = ("copy_gate",)
    story = torch.tensor([[2, 3, 4]])
    encoder_input_ids = torch.tensor([[1, 2, 3, 4]])
    encoded = model.forward_backbone(
        input_ids=story,
        encoder_input_ids=encoder_input_ids,
    )
    explicit = model.forward_backbone(
        input_ids=story,
        profile_code=model.encoder(encoder_input_ids),
    )
    torch.testing.assert_close(encoded, explicit)


def test_explicit_profile_code_is_mutually_exclusive_with_encoder_inputs():
    model = ProfileConditionedQwen3RegenLM(_qwen_config()).eval()
    model.encoder = nn.Identity()
    model.encoder.output_dim = 4
    model.encoder.output_slots = 1
    model.projector = nn.Identity()
    model.trainable_components = ("copy_gate",)
    try:
        model.forward_backbone(
            input_ids=torch.tensor([[2, 3, 4]]),
            encoder_input_ids=torch.tensor([[1, 2, 3, 4]]),
            profile_code=torch.zeros(1, 1, 4),
        )
    except ValueError as error:
        assert "either encoder_input_ids or profile_code" in str(error)
    else:
        raise AssertionError("Expected mutually exclusive profile inputs to fail")


def test_merging_native_lora_preserves_qwen_outputs():
    torch.manual_seed(3)
    model = ProfileConditionedQwen3RegenLM(_qwen_config()).eval()
    model.encoder = nn.Identity()
    model.encoder.output_dim = 8
    model.encoder.output_slots = 1
    model.projector = nn.Identity()
    model.trainable_components = ("copy_gate",)
    inject_qwen_attention_lora(model, rank=2, alpha=2, expected_layers=1)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(".lora_B"):
                parameter.normal_(std=0.01)
    inputs = torch.tensor([[2, 3, 4]])
    profile_code = torch.zeros(1, 1, 8)
    before = model.forward_backbone(input_ids=inputs, profile_code=profile_code)
    merge_qwen_attention_lora(model)
    after = model.forward_backbone(input_ids=inputs, profile_code=profile_code)
    torch.testing.assert_close(before, after, rtol=2e-5, atol=2e-5)
    assert not any(name.endswith((".lora_A", ".lora_B")) for name, _ in model.named_parameters())
