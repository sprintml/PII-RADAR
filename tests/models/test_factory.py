"""Model and tokenizer selection: the registry and `load_model_and_tokenizer`."""

import pytest
import torch

from src.radar import models
from src.radar.config import (
    DecoderLoRAConfig,
    TextModelArguments,
    TextTrainingArguments,
    TrainableComponentsConfig,
)
from src.radar.models.radar import (
    NonConditionedQwen3RadarLM,
    TextProfileConditionedQwen3RadarLM,
)
from tests.support.qwen import tiny_qwen_config

# A tiny decoder wide enough for three heads of four dimensions.
RADAR_CONFIG = dict(
    vocab_size=64, hidden_size=12, intermediate_size=24, num_attention_heads=3
)


class FakeAutoTokenizer:
    pad_token_id = None
    eos_token_id = 2
    copy_token_id = 99

    @classmethod
    def from_pretrained(cls, source, **kwargs):
        return cls()


class FakeAutoModel(torch.nn.Module):
    """Records how `load_model_and_tokenizer` called `from_pretrained`."""

    kwargs = None

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    @classmethod
    def from_pretrained(cls, source, **kwargs):
        cls.kwargs = kwargs
        return cls()


class FakeRadarTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    copy_token_id = 9
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self):
        self.vocab = {f"base-{index}": index for index in range(10)}

    @classmethod
    def from_pretrained(cls, source, **kwargs):
        return cls()

    def get_vocab(self):
        return dict(self.vocab)

    def __len__(self):
        return max(self.vocab.values()) + 1


def fake_radar_loader(model_class):
    """A stand-in for the registry's model class that builds a tiny random decoder."""

    class Loader:
        @classmethod
        def from_pretrained(cls, source, **kwargs):
            return model_class(tiny_qwen_config(**RADAR_CONFIG))

    return Loader


@pytest.mark.parametrize(
    ("llm_name", "model_class", "names"),
    [
        (
            "non_conditioned_radar_qwen3",
            NonConditionedQwen3RadarLM,
            models.NON_CONDITIONED_RADAR_LLM_NAMES,
        ),
        (
            "text_profile_conditioned_radar_qwen3",
            TextProfileConditionedQwen3RadarLM,
            models.TEXT_PROFILE_CONDITIONED_RADAR_LLM_NAMES,
        ),
    ],
)
def test_each_radar_architecture_is_registered_with_the_radar_tokenizer(
    llm_name, model_class, names
):
    assert models.model_to_llm_for_causal_cls[llm_name] is model_class
    assert models.model_to_tokenizer[llm_name] is models.RadarTokenizer
    assert names == {llm_name}


def test_only_the_two_radar_architectures_are_registered():
    assert not any(
        name.startswith(("radar_", "profile_conditioned_radar_", "profile_encoding_"))
        for name in models.model_to_llm_for_causal_cls
    )


@pytest.mark.parametrize(
    ("llm_name", "model_class", "checkpoint_type"),
    [
        pytest.param(
            "non_conditioned_radar_qwen3",
            NonConditionedQwen3RadarLM,
            "non_conditioned_radar",
            id="non-conditioned",
        ),
        pytest.param(
            "text_profile_conditioned_radar_qwen3",
            TextProfileConditionedQwen3RadarLM,
            "text_profile_conditioned_radar",
            id="text-conditioned",
        ),
    ],
)
def test_radar_models_build_without_a_stack_from_the_tokenizers_special_tokens(
    monkeypatch, tmp_path, llm_name, model_class, checkpoint_type
):
    """The heads sit on the bare decoder; PAD becomes the slot token, EOS the profile separator."""
    monkeypatch.setitem(models.model_to_tokenizer, llm_name, FakeRadarTokenizer)
    monkeypatch.setitem(models.model_to_llm_for_causal_cls, llm_name, fake_radar_loader(model_class))
    model, tokenizer = models.load_model_and_tokenizer(
        TextModelArguments(model_name_or_path="fake", llm_name=llm_name),
        TextTrainingArguments(output_dir=str(tmp_path), report_to="none"),
        decoder_lora_config=DecoderLoRAConfig(rank=2),
        trainable_components_config=TrainableComponentsConfig(
            components=("loras", "copy_gate", "frame_expand")
        ),
    )
    assert isinstance(model, model_class)
    assert not hasattr(model, "encoder") and not hasattr(model, "projector")
    assert model.copy_token_id == 9 and model.slot_token_id == tokenizer.pad_token_id == 0
    assert model.trainable_components == ("loras", "copy_gate", "frame_expand")
    assert model.checkpoint_metadata()["checkpoint_type"] == checkpoint_type
    if model_class is TextProfileConditionedQwen3RadarLM:
        assert model.profile_prefix is True
        assert model.profile_separator_id == tokenizer.eos_token_id == 1


def test_public_auto_model_selection_and_v5_dtype(bf16_capable, monkeypatch, tmp_path):
    for name in (
        "causal_lm",
        "default_olmo2",
        "default_llama32",
        "default_gemma",
        "default_falcon",
        "smol",
    ):
        assert models.model_to_llm_for_causal_cls[name] is models.AutoModelForCausalLM
    monkeypatch.setitem(models.model_to_tokenizer, "smol", FakeAutoTokenizer)
    monkeypatch.setitem(models.model_to_llm_for_causal_cls, "smol", FakeAutoModel)
    model_args = TextModelArguments(model_name_or_path="fake", llm_name="smol")
    training_args = TextTrainingArguments(output_dir=str(tmp_path), bf16=True, report_to="none")
    model, tokenizer = models.load_model_and_tokenizer(model_args, training_args)
    assert tokenizer.pad_token_id == tokenizer.eos_token_id
    assert FakeAutoModel.kwargs["dtype"] is torch.bfloat16
    assert FakeAutoModel.kwargs["attn_implementation"] == "sdpa"
    assert model.copy_token_id == 99
