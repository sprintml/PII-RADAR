import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from src.edit_regen import models
from src.edit_regen.config import (
    ProfileEncoderConfig,
    ProfileProjectorConfig,
    ProfileVAEConfig,
    TextModelArguments,
    TextTrainingArguments,
)
from src.edit_regen.data.contracts import PROFILE_SERIALIZATION
from src.edit_regen.models.regen import (
    NonConditionedQwen3RegenLM,
    TextProfileConditionedQwen3RegenLM,
    ProfileConditionedQwen3RegenLM,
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


class FakeProfileModel:
    @classmethod
    def from_pretrained(cls, source, **kwargs):
        del cls, source
        model = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=64,
                hidden_size=12,
                intermediate_size=24,
                num_hidden_layers=1,
                num_attention_heads=3,
                num_key_value_heads=1,
                head_dim=4,
                max_position_embeddings=32,
                tie_word_embeddings=True,
                use_cache=False,
            )
        )
        dtype = kwargs.get("dtype")
        return model.to(dtype=dtype) if dtype is not None else model


def test_only_the_profile_conditioned_regen_is_registered():
    assert (
        models.model_to_llm_for_causal_cls["profile_conditioned_regen_qwen3"]
        is ProfileConditionedQwen3RegenLM
    )
    assert (
        models.model_to_tokenizer["profile_conditioned_regen_qwen3"]
        is models.RegenTokenizer
    )
    assert not any(
        name.startswith("regen_") for name in models.model_to_llm_for_causal_cls
    )
    # The unconditioned ablation is the same family: its own architecture,
    # the same tokenizer.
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
    """No ModernBERT, no projector, no encoder tokenizer: the heads sit on the
    bare decoder, and a reconstruction adapter has nothing to initialize."""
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
    assert model.encoder_tokenizer is None
    assert not hasattr(model, "encoder") and not hasattr(model, "projector")
    assert model.copy_token_id == 9 and model.slot_token_id == tokenizer.pad_token_id == 0
    assert model.trainable_components == ("loras", "copy_gate", "frame_expand")
    assert model.checkpoint_metadata()["checkpoint_type"] == "non_conditioned_regen"

    with pytest.raises(ValueError, match="nothing to initialize"):
        models.load_model_and_tokenizer(
            TextModelArguments(
                model_name_or_path="fake",
                llm_name="non_conditioned_regen_qwen3",
                initialization_ckpt_path="outputs/profile_reconstruction/10M_vae_fin/model.pth",
            ),
            training_args,
            **components,
        )
    with pytest.raises(ValueError, match="profile_encoder/profile_projector settings"):
        models.load_model_and_tokenizer(
            TextModelArguments(model_name_or_path="fake", llm_name="non_conditioned_regen_qwen3"),
            training_args,
            profile_encoder_config=ProfileEncoderConfig(
                hidden_dim=8, depth=1, num_attention_heads=2, feedforward_dim=16,
                max_position_embeddings=16,
            ),
            profile_projector_config=ProfileProjectorConfig(intermediate_dim=10),
            **components,
        )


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
    assert model.encoder_tokenizer is None and model.profile_prefix is True
    assert not hasattr(model, "encoder") and not hasattr(model, "projector")
    assert model.profile_separator_id == tokenizer.eos_token_id == 1
    assert model.slot_token_id == tokenizer.pad_token_id == 0
    assert model.trainable_components == ("loras", "copy_gate", "frame_expand")
    assert model.checkpoint_metadata()["checkpoint_type"] == "text_profile_conditioned_regen"

    with pytest.raises(ValueError, match="nothing to initialize"):
        models.load_model_and_tokenizer(
            TextModelArguments(
                model_name_or_path="fake",
                llm_name="text_profile_conditioned_regen_qwen3",
                initialization_ckpt_path="outputs/profile_reconstruction/10M_vae_fin/model.pth",
            ),
            training_args,
            **components,
        )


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


def test_profile_model_factory_keeps_tokenizer_unchanged_and_builds_stack(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setitem(
        models.model_to_tokenizer,
        "profile_encoding_qwen3",
        FakeProfileTokenizer,
    )
    monkeypatch.setitem(
        models.model_to_llm_for_causal_cls,
        "profile_encoding_qwen3",
        FakeProfileModel,
    )
    model_args = TextModelArguments(
        model_name_or_path="fake-profile",
        llm_name="profile_encoding_qwen3",
    )
    training_args = TextTrainingArguments(
        output_dir=str(tmp_path),
        bf16=True,
        report_to="none",
    )

    model, tokenizer = models.load_model_and_tokenizer(
        model_args,
        training_args,
        profile_encoder_config=ProfileEncoderConfig(
            hidden_dim=8,
            depth=1,
            num_attention_heads=2,
            feedforward_dim=16,
            max_position_embeddings=16,
        ),
        profile_projector_config=ProfileProjectorConfig(intermediate_dim=10),
    )

    assert isinstance(model, models.ProfileEncoderDecoder)
    assert len(tokenizer) == 10
    assert model.profile_serialization == PROFILE_SERIALIZATION
    assert not hasattr(model, "profile_token_mapping")
    assert not hasattr(model, "profile_token_ids")
    assert model.decoder.config.is_causal is False
    assert model.decoder.training is False
    assert {
        parameter.dtype
        for parameter in model.decoder.parameters()
        if parameter.is_floating_point()
    } == {torch.bfloat16}
    assert all(
        parameter.dtype is torch.float32
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def test_profile_model_factory_builds_variational_stack(monkeypatch, tmp_path):
    monkeypatch.setitem(
        models.model_to_tokenizer,
        "profile_encoding_qwen3",
        FakeProfileTokenizer,
    )
    monkeypatch.setitem(
        models.model_to_llm_for_causal_cls,
        "profile_encoding_qwen3",
        FakeProfileModel,
    )
    model_args = TextModelArguments(
        model_name_or_path="fake-profile",
        llm_name="profile_encoding_qwen3",
    )
    training_args = TextTrainingArguments(
        output_dir=str(tmp_path),
        trainer_class="VAEProfileEncodingTrainer",
        bf16=True,
        report_to="none",
    )

    model, _ = models.load_model_and_tokenizer(
        model_args,
        training_args,
        profile_encoder_config=ProfileEncoderConfig(
            hidden_dim=8,
            depth=1,
            num_attention_heads=2,
            feedforward_dim=16,
            max_position_embeddings=16,
        ),
        profile_projector_config=ProfileProjectorConfig(intermediate_dim=10),
        profile_vae_config=ProfileVAEConfig(intermediate_dim=12),
    )

    assert isinstance(model, models.VariationalProfileEncoderDecoder)
    assert model.posterior.input_dim == 8
    assert all(
        parameter.dtype is torch.float32
        for parameter in model.parameters()
        if parameter.requires_grad
    )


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
    regen_model = ProfileConditionedQwen3RegenLM.from_pretrained(
        tmp_path,
        attn_implementation="sdpa",
    ).eval()

    class FixedProfile(torch.nn.Module):
        output_slots = 1
        output_dim = 16

        def forward(self, input_ids, attention_mask=None):
            return torch.zeros(input_ids.shape[0], 1, 16)

    regen_model.encoder = FixedProfile()
    regen_model.projector = torch.nn.Identity()
    regen_model.trainable_components = ("copy_gate",)
    regen_model.slot_token_id = 0
    profile_code = torch.zeros(1, 1, 16)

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
            input_ids=first_input,
            attention_mask=attention_mask,
            profile_code=profile_code,
        )
        regen_changed = regen_model.forward_backbone(
            input_ids=changed_future,
            attention_mask=attention_mask,
            profile_code=profile_code,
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


def test_conditioned_regen_needs_an_initialization_unless_it_trains_its_own_stack():
    """fresh_loras always imports; a trained checkpoint never needs to; otherwise
    only a run training both encoder and projector builds the stack from scratch."""
    from src.edit_regen.models.factory import initialization_required

    scratch = TextModelArguments(
        model_name_or_path="qwen", llm_name="profile_conditioned_regen_qwen3"
    )
    assert initialization_required(scratch, ("loras", "copy_gate", "frame_expand"))
    assert initialization_required(scratch, ("encoder", "loras", "frame_expand"))
    assert not initialization_required(scratch, ("encoder", "projector", "loras", "frame_expand"))
    assert not initialization_required(
        scratch, ("encoder", "posterior", "projector", "loras", "frame_expand")
    )
    trained = TextModelArguments(
        model_name_or_path="qwen",
        llm_name="profile_conditioned_regen_qwen3",
        pretrained_ckpt_path="outputs/profile_reconstruction/10M_ctc_vae/model.pth",
    )
    assert not initialization_required(trained, ("loras", "copy_gate", "frame_expand"))
    assert initialization_required(trained, ("fresh_loras", "copy_gate", "frame_expand"))
