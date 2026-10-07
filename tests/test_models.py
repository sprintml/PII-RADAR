import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from src.edit_regen import models
from src.edit_regen.config import TextModelArguments, TextTrainingArguments
from src.edit_regen.models.regen import (
    NonConditionedQwen3RegenLM,
    TextProfileConditionedQwen3RegenLM,
)


class FakeTokenizer:
    pad_token_id = None
    eos_token_id = 2
    copy_token_id = 99

    @classmethod
    def from_pretrained(cls, source, **kwargs):
        cls.source = source
        cls.kwargs = kwargs
        return cls()


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    @classmethod
    def from_pretrained(cls, source, **kwargs):
        cls.source = source
        cls.kwargs = kwargs
        return cls()


class FakeProfileTokenizer:
    pad_token_id = None
    eos_token_id = 2
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self):
        self.vocab = {f"base-{index}": index for index in range(10)}

    @classmethod
    def from_pretrained(cls, source, **kwargs):
        del source, kwargs
        return cls()

    def get_vocab(self):
        return dict(self.vocab)

    def __len__(self):
        return max(self.vocab.values()) + 1


def test_only_the_two_regen_architectures_are_registered():
    assert not any(
        name.startswith(("regen_", "profile_conditioned_regen_", "profile_encoding_"))
        for name in models.model_to_llm_for_causal_cls
    )
    # The unconditioned ablation: its own architecture, the ReGen tokenizer.
    assert (
        models.model_to_llm_for_causal_cls["non_conditioned_regen_qwen3"]
        is NonConditionedQwen3RegenLM
    )
    assert models.model_to_tokenizer["non_conditioned_regen_qwen3"] is models.RegenTokenizer
    assert models.NON_CONDITIONED_REGEN_LLM_NAMES == {"non_conditioned_regen_qwen3"}
    # So is the text-conditioned variant: the profile rides in the decoder's tokens.
    assert (
        models.model_to_llm_for_causal_cls["text_profile_conditioned_regen_qwen3"]
        is TextProfileConditionedQwen3RegenLM
    )
    assert (
        models.model_to_tokenizer["text_profile_conditioned_regen_qwen3"]
        is models.RegenTokenizer
    )
    assert models.TEXT_PROFILE_CONDITIONED_REGEN_LLM_NAMES == {
        "text_profile_conditioned_regen_qwen3"
    }


class FakeRegenTokenizer(FakeProfileTokenizer):
    pad_token_id = 0
    eos_token_id = 1
    copy_token_id = 9


class FakeNonConditionedRegen:
    @classmethod
    def from_pretrained(cls, source, **kwargs):
        del cls, source, kwargs
        return NonConditionedQwen3RegenLM(
            Qwen3Config(
                vocab_size=64, hidden_size=12, intermediate_size=24,
                num_hidden_layers=1, num_attention_heads=3, num_key_value_heads=1,
                head_dim=4, max_position_embeddings=32, tie_word_embeddings=True,
                use_cache=False,
            )
        )


def test_non_conditioned_regen_builds_without_a_stack_and_refuses_an_initialization(
    monkeypatch, tmp_path
):
    """The heads sit on the bare decoder; there is no profile stack."""
    from src.edit_regen.config import DecoderLoRAConfig, TrainableComponentsConfig

    monkeypatch.setitem(
        models.model_to_tokenizer, "non_conditioned_regen_qwen3", FakeRegenTokenizer
    )
    monkeypatch.setitem(
        models.model_to_llm_for_causal_cls,
        "non_conditioned_regen_qwen3",
        FakeNonConditionedRegen,
    )
    training_args = TextTrainingArguments(output_dir=str(tmp_path), report_to="none")
    components = {
        "decoder_lora_config": DecoderLoRAConfig(rank=2),
        "trainable_components_config": TrainableComponentsConfig(
            components=("loras", "copy_gate", "frame_expand")
        ),
    }
    model, tokenizer = models.load_model_and_tokenizer(
        TextModelArguments(model_name_or_path="fake", llm_name="non_conditioned_regen_qwen3"),
        training_args,
        **components,
    )
    assert isinstance(model, NonConditionedQwen3RegenLM)
    assert not hasattr(model, "encoder") and not hasattr(model, "projector")
    assert model.copy_token_id == 9 and model.slot_token_id == tokenizer.pad_token_id == 0
    assert model.trainable_components == ("loras", "copy_gate", "frame_expand")
    assert model.checkpoint_metadata()["checkpoint_type"] == "non_conditioned_regen"

class FakeTextProfileRegen(FakeNonConditionedRegen):
    @classmethod
    def from_pretrained(cls, source, **kwargs):
        del source, kwargs
        return TextProfileConditionedQwen3RegenLM(
            FakeNonConditionedRegen.from_pretrained("fake").config
        )


def test_text_conditioned_regen_builds_without_a_stack_and_reads_eos_as_the_separator(
    monkeypatch, tmp_path
):
    from src.edit_regen.config import DecoderLoRAConfig, TrainableComponentsConfig

    monkeypatch.setitem(
        models.model_to_tokenizer, "text_profile_conditioned_regen_qwen3", FakeRegenTokenizer
    )
    monkeypatch.setitem(
        models.model_to_llm_for_causal_cls,
        "text_profile_conditioned_regen_qwen3",
        FakeTextProfileRegen,
    )
    training_args = TextTrainingArguments(output_dir=str(tmp_path), report_to="none")
    components = {
        "decoder_lora_config": DecoderLoRAConfig(rank=2),
        "trainable_components_config": TrainableComponentsConfig(
            components=("loras", "copy_gate", "frame_expand")
        ),
    }
    model, tokenizer = models.load_model_and_tokenizer(
        TextModelArguments(
            model_name_or_path="fake", llm_name="text_profile_conditioned_regen_qwen3"
        ),
        training_args,
        **components,
    )
    assert isinstance(model, TextProfileConditionedQwen3RegenLM)
    assert model.profile_prefix is True
    assert not hasattr(model, "encoder") and not hasattr(model, "projector")
    assert model.profile_separator_id == tokenizer.eos_token_id == 1
    assert model.slot_token_id == tokenizer.pad_token_id == 0
    assert model.trainable_components == ("loras", "copy_gate", "frame_expand")
    assert model.checkpoint_metadata()["checkpoint_type"] == "text_profile_conditioned_regen"

def test_public_auto_model_selection_and_v5_dtype(monkeypatch, tmp_path):
    for name in (
        "causal_lm",
        "default_olmo2",
        "default_llama32",
        "default_gemma",
        "default_falcon",
        "smol",
    ):
        assert models.model_to_llm_for_causal_cls[name] is models.AutoModelForCausalLM
    monkeypatch.setitem(models.model_to_tokenizer, "smol", FakeTokenizer)
    monkeypatch.setitem(models.model_to_llm_for_causal_cls, "smol", FakeModel)
    model_args = TextModelArguments(model_name_or_path="fake", llm_name="smol")
    training_args = TextTrainingArguments(
        output_dir=str(tmp_path), bf16=True, report_to="none"
    )
    model, tokenizer = models.load_model_and_tokenizer(model_args, training_args)
    assert tokenizer.pad_token_id == tokenizer.eos_token_id
    assert FakeModel.kwargs["dtype"] is torch.bfloat16
    assert FakeModel.kwargs["attn_implementation"] == "sdpa"
    assert model.copy_token_id == 99


def test_model_checkpoint_uses_one_filename_and_requires_matching_keys(tmp_path):
    model = FakeModel()
    checkpoint = models.save_model_checkpoint(model, tmp_path)
    assert checkpoint == tmp_path / "model.pth"
    assert models.resolve_model_checkpoint(tmp_path) == checkpoint
    assert models.load_model_checkpoint(model, tmp_path) == checkpoint

    old_name = tmp_path / "regen_state.pt"
    torch.save(model.state_dict(), old_name)
    with pytest.raises(ValueError, match="model.pth"):
        models.load_model_checkpoint(model, old_name)

    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    torch.save({"unrelated": torch.ones(1)}, bad_dir / "model.pth")
    with pytest.raises(ValueError, match="No checkpoint keys"):
        models.load_model_checkpoint(model, bad_dir)


def test_regen_qwen_uses_bidirectional_attention_with_padding(tmp_path):
    """A future token must influence an earlier state in a padded batch."""
    torch.manual_seed(7)
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=16,
        use_cache=False,
    )
    causal_model = Qwen3ForCausalLM(config).eval()
    causal_model.save_pretrained(tmp_path)
    regen_model = NonConditionedQwen3RegenLM.from_pretrained(
        tmp_path,
        attn_implementation="sdpa",
    ).eval()
    regen_model.trainable_components = ("copy_gate",)
    regen_model.slot_token_id = 0

    first_input = torch.tensor([[0, 1, 2, 3, 4]])
    changed_future = torch.tensor([[0, 1, 2, 3, 5]])
    attention_mask = torch.tensor([[0, 1, 1, 1, 1]])

    with torch.no_grad():
        causal_first = causal_model.model(
            input_ids=first_input,
            attention_mask=attention_mask,
        ).last_hidden_state
        causal_changed = causal_model.model(
            input_ids=changed_future,
            attention_mask=attention_mask,
        ).last_hidden_state
        regen_first = regen_model.forward_backbone(
            input_ids=first_input, attention_mask=attention_mask
        )
        regen_changed = regen_model.forward_backbone(
            input_ids=changed_future, attention_mask=attention_mask
        )

    # Position 1 cannot see position 4 in causal Qwen, but it must in ReGen.
    torch.testing.assert_close(causal_first[:, 1], causal_changed[:, 1])
    assert not torch.allclose(regen_first[:, 1], regen_changed[:, 1])
    assert regen_model.config.is_causal is False
    assert all(
        module.is_causal is False
        for module in regen_model.modules()
        if hasattr(module, "is_causal")
    )


def test_regen_qwen_causal_mode_is_the_stock_mask_and_survives_left_padding(tmp_path):
    """The causal ablation: what the stock decoder computes, padding included.

    A left-padded row must read exactly what it reads unpadded, no later token
    may reach an earlier state, and the padding -- which under a causal mask
    attends to nothing at all -- must stay finite, since the losses' graph-
    connected zeros sum over every position.
    """
    torch.manual_seed(7)
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=16,
        use_cache=False,
    )
    stock = Qwen3ForCausalLM(config).eval()
    stock.save_pretrained(tmp_path)
    regen = NonConditionedQwen3RegenLM.from_pretrained(
        tmp_path, attn_implementation="sdpa"
    ).eval()
    regen._set_attention_mode("causal")
    assert regen.attention_mode == "causal" and regen.config.is_causal is True
    assert all(
        module.is_causal is True for module in regen.modules() if hasattr(module, "is_causal")
    )

    row = torch.tensor([[1, 2, 3, 4]])
    padded = torch.tensor([[0, 0, 1, 2, 3, 4], [0, 5, 6, 7, 8, 9]])
    mask = torch.tensor([[0, 0, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1]])
    changed = padded.clone()
    changed[0, -1] = 9
    with torch.no_grad():
        expected = stock.model(input_ids=row).last_hidden_state
        alone = regen.forward_backbone(input_ids=row, attention_mask=torch.ones_like(row))
        states = regen.forward_backbone(input_ids=padded, attention_mask=mask)
        moved = regen.forward_backbone(input_ids=changed, attention_mask=mask)
    torch.testing.assert_close(alone, expected)
    assert torch.isfinite(states).all()
    torch.testing.assert_close(states[0, 2:], expected[0], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(moved[0, 2:5], states[0, 2:5])
    assert not torch.allclose(moved[0, 5], states[0, 5])

    regen._set_attention_mode("bidirectional")
    with torch.no_grad():
        bidirectional = regen.forward_backbone(input_ids=padded, attention_mask=mask)
        bidirectional_moved = regen.forward_backbone(input_ids=changed, attention_mask=mask)
    assert not torch.allclose(bidirectional[0, 2], bidirectional_moved[0, 2])
    with pytest.raises(ValueError, match="attention_mode"):
        regen._set_attention_mode("sliding")
