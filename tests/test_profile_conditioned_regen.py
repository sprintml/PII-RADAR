from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch import nn
from transformers import PreTrainedTokenizerFast, Qwen3Config

from src.edit_regen.config import (
    DecoderLoRAConfig,
    ProfileProjectorConfig,
    ProfileVAEConfig,
    TrainableComponentsConfig,
    args_from_config,
    component_configs_from_config,
    compose_config,
)
from src.edit_regen.data.collator import ProfileConditionedRegenDataCollator
from src.edit_regen.models.checkpoints import (
    load_model_checkpoint,
    save_model_checkpoint,
)
from src.edit_regen.models.lora import (
    inject_qwen_attention_lora,
    merge_qwen_attention_lora,
)
from src.edit_regen.models.regen import (
    NonConditionedQwen3RegenLM,
    ProfileConditionedQwen3RegenLM,
    RegenLMOutput,
    TextProfileConditionedQwen3RegenLM,
)
from src.edit_regen.trainer.profile_conditioned_regen import (
    ProfileConditionedReGenTrainer,
)
from tests.test_deterministic_profile_ddim import _fresh_modernbert_encoder
from tests.test_modernbert_profile_encoder import _profile_config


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


def test_regen_preset_is_the_single_pass_ctc_recipe():
    config = compose_config(overrides=["preset=regen/base"])
    assert config.model.architecture.name == "profile_conditioned_regen"
    assert config.model.encoder.pooling == "windowed_mean"
    assert config.trainer.name == "base"
    assert config.experiment_name == "regen"
    assert config.model.architecture.upsample_factor == 2
    for key in ("replacement_objective", "replacement_canvas_slots"):
        assert key not in config.model.architecture


def test_conditioned_stack_materializes_training_arguments():
    conditioned = compose_config(config_name="evaluate", overrides=["preset=regen/base"])
    model_args, _, training = args_from_config(conditioned)
    assert training.trainer_class == "ProfileConditionedReGenTrainer"
    assert training.global_train_batch_size == 128
    assert training.per_device_train_batch_size == 8
    assert training.gradient_checkpointing is True
    assert training.prediction_logging_steps is None
    assert training.replacement_eval_steps == 100
    assert model_args.upsample_factor == 2

    wider = compose_config(
        config_name="evaluate",
        overrides=["preset=regen/base", "model.architecture.upsample_factor=3"],
    )
    model_args, _, _ = args_from_config(wider)
    assert model_args.upsample_factor == 3


def test_replacement_warmup_preset_trains_the_replacement_head_alone():
    """Profile pairs, CTC term only, LoRAs + frame_expand, per-field validation."""
    config = compose_config(overrides=["preset=regen/replacement_warmup"])
    assert config.experiment_name == "regen_replacement_warmup"
    assert config.data.tasks == ["replacement_warmup_train"]
    assert config.data.eval_tasks == ["replacement_warmup_validation"]
    assert list(config.model.trainable.components) == ["loras", "frame_expand"]
    _, _, training = args_from_config(
        compose_config(config_name="evaluate", overrides=["preset=regen/replacement_warmup"])
    )
    assert (training.lambda_copy, training.lambda_edit, training.lambda_token) == (0.0, 0.0, 1.0)
    assert training.replacement_validation == "warmup"
    assert training.replacement_eval_steps == 100
    assert training.replacement_eval_samples == 100
    assert training.replacement_format_inventories == [
        "data/format_inventory/ten_m_ours_1m.json",
        "data/format_inventory/ten_m_mockaroo_1m.json",
    ]
    assert training.gradient_checkpointing is False
    assert training.per_device_train_batch_size == 32

    # The base recipe keeps the detection validation and the full head set.
    base = compose_config(config_name="evaluate", overrides=["preset=regen/base"])
    _, _, base_training = args_from_config(base)
    assert base_training.replacement_validation == "detection"
    assert base_training.replacement_format_inventories is None


def test_init_warmed_up_is_the_base_recipe_restored_from_the_warmup():
    config = compose_config(overrides=["preset=regen/init_warmed_up"])
    base = compose_config(overrides=["preset=regen/base"])
    assert config.experiment_name == "regen_init_warmed_up"
    assert config.model.architecture.pretrained_ckpt_path == (
        "outputs/regen/regen_replacement_warmup/model.pth"
    )
    assert config.model.architecture.initialization_ckpt_path == (
        base.model.architecture.initialization_ckpt_path
    )
    assert list(config.model.trainable.components) == ["loras", "copy_gate", "frame_expand"]
    assert config.data.tasks == base.data.tasks
    assert config.trainer.name == "base"


def test_replacement_validation_kind_is_validated():
    with pytest.raises(ValueError, match="replacement_validation"):
        args_from_config(compose_config(
            config_name="evaluate",
            overrides=["preset=regen/base", "trainer.replacement_validation=gate"],
        ))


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
    assert "edit_spans" not in batch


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
    model._attach_frame_expansion(2, 0)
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
    # One state per source token; the CTC frames come from expanding them.
    assert first.shape == (2, 3, 8)
    assert model.expand_frames(first[0]).shape == (3 * model.upsample_factor, 8)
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
    model.slot_token_id = 0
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
    model.slot_token_id = 0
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
    model.slot_token_id = 0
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


def _lora_regen_model(components):
    """A one-layer conditioned ReGen with imported, already-trained adapters."""
    model = ProfileConditionedQwen3RegenLM(_qwen_config()).eval()
    model.encoder = nn.Identity()
    model.encoder.output_dim = 8
    model.encoder.output_slots = 1
    model.projector = nn.Identity()
    model.trainable_components = components
    model.lora_merged = False
    model.prior_lora_merged = False
    model.initialization_ancestry = {"source_sha256": "a" * 64}
    model._attach_frame_expansion(2, 0)
    model.decoder_lora_inventory = inject_qwen_attention_lora(
        model, rank=2, alpha=2, expected_layers=1
    )
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(".lora_B"):
                parameter.normal_(std=0.01)
    return model


def test_fresh_loras_merges_the_prior_stage_and_restarts_from_zero():
    """The decoder keeps the imported update; the new adapters start at zero.

    That is the whole point of the stage: the reconstruction LoRA becomes part
    of the frozen weights, so this run's adapters begin at an exact zero update
    instead of inheriting a direction they would have to unlearn first.
    """
    torch.manual_seed(5)
    model = _lora_regen_model(("fresh_loras", "copy_gate", "frame_expand"))
    inputs = torch.tensor([[2, 3, 4]])
    profile_code = torch.zeros(1, 1, 8)
    before = model.forward_backbone(input_ids=inputs, profile_code=profile_code)

    model.finalize_trainability()

    after = model.forward_backbone(input_ids=inputs, profile_code=profile_code)
    torch.testing.assert_close(before, after, rtol=2e-5, atol=2e-5)
    updates = [
        value for name, value in model.named_parameters() if name.endswith(".lora_B")
    ]
    assert updates and all(torch.count_nonzero(value).item() == 0 for value in updates)
    assert model.prior_lora_merged and not model.lora_merged
    assert model._decoder_state() == "merged_prior_explicit_lora"
    trainable = {
        name for name, value in model.named_parameters() if value.requires_grad
    }
    assert trainable and all(
        name.endswith((".lora_A", ".lora_B"))
        or name.startswith(("copy_gate.", "frame_expand."))
        for name in trainable
    )


def test_fresh_loras_refuses_to_run_without_a_prior_stage():
    """Nothing to materialize means the fresh adapters would sit on raw Qwen."""
    model = _lora_regen_model(("fresh_loras", "copy_gate", "frame_expand"))
    model.initialization_ancestry = {}
    try:
        model.finalize_trainability()
    except RuntimeError as error:
        assert "no prior stage to merge" in str(error)
    else:
        raise AssertionError("Expected fresh_loras without an import to fail")


def test_a_fresh_lora_checkpoint_is_refused_on_a_different_prior_stage():
    """The merged base is not in the state dict, so its source must be checked."""
    model = _lora_regen_model(("fresh_loras", "copy_gate", "frame_expand"))
    model.finalize_trainability()
    metadata = {
        "checkpoint_type": "profile_conditioned_regen",
        "format_version": 2,
        "decoder_state": "merged_prior_explicit_lora",
        "initialization_ancestry": {"source_sha256": "a" * 64},
    }
    model.prepare_checkpoint_load(metadata)

    metadata["initialization_ancestry"] = {"source_sha256": "b" * 64}
    try:
        model.prepare_checkpoint_load(metadata)
    except ValueError as error:
        assert "merged LoRA" in str(error)
    else:
        raise AssertionError("Expected a foreign prior stage to be refused")


def test_fresh_loras_is_its_own_group_and_excludes_the_other_treatments():
    config = compose_config(
        overrides=["preset=regen/base", "model/trainable=fresh_loras_heads"]
    )
    assert tuple(config.model.trainable.components) == (
        "fresh_loras",
        "copy_gate",
        "frame_expand",
    )
    for clash in (("loras", "fresh_loras"), ("fresh_loras", "full_decoder")):
        try:
            TrainableComponentsConfig(components=clash).validate()
        except ValueError as error:
            assert "mutually exclusive" in str(error)
        else:
            raise AssertionError(f"Expected {clash} to be refused")


def test_fresh_loras_detection_restarts_the_adapters_and_leaves_the_frames_alone():
    """Detection from a zero update: the merge is replayed, frame_expand is not.

    The stage trains the gate on restarted adapters, so the decoder must keep
    the imported update while the adapters begin at zero -- and the frame
    expansion, which no loss reaches here, must stay at its identities and out
    of the optimizer.
    """
    torch.manual_seed(5)
    config = compose_config(
        overrides=[
            "preset=regen/detection",
            "model/trainable=fresh_loras_copy_gate",
        ]
    )
    components = tuple(config.model.trainable.components)
    assert components == ("fresh_loras", "copy_gate")
    _, _, training = args_from_config(config)
    assert training.lambda_token == 0.0

    model = _lora_regen_model(components)
    inputs = torch.tensor([[2, 3, 4]])
    profile_code = torch.zeros(1, 1, 8)
    before = model.forward_backbone(input_ids=inputs, profile_code=profile_code)
    identities = model.frame_expand.weight.detach().clone()

    model.finalize_trainability()

    after = model.forward_backbone(input_ids=inputs, profile_code=profile_code)
    torch.testing.assert_close(before, after, rtol=2e-5, atol=2e-5)
    updates = [
        value for name, value in model.named_parameters() if name.endswith(".lora_B")
    ]
    assert updates and all(torch.count_nonzero(value).item() == 0 for value in updates)
    assert model.prior_lora_merged and not model.lora_merged
    assert model._decoder_state() == "merged_prior_explicit_lora"
    assert not model.frame_expand.weight.requires_grad
    assert torch.equal(model.frame_expand.weight, identities)


def test_conditioned_optimizer_gives_every_head_its_own_group():
    """Both ReGen heads are trained, so both need a classified parameter group.

    ``create_optimizer`` refuses to guess: an unclassified trainable parameter
    aborts the run rather than silently inheriting the decoder's schedule.
    """
    model = ProfileConditionedQwen3RegenLM(_qwen_config())
    model.encoder = nn.Identity()
    model.projector = nn.Identity()
    model.trainable_components = ("loras", "copy_gate", "frame_expand")
    model._attach_frame_expansion(2, 0)
    inject_qwen_attention_lora(model, rank=2, alpha=2, expected_layers=1)
    model.finalize_trainability()

    trainer = object.__new__(ProfileConditionedReGenTrainer)
    trainer.model = model
    trainer.optimizer = None
    trainer.args = SimpleNamespace(
        encoder_learning_rate=None,
        projector_learning_rate=None,
        decoder_lora_learning_rate=3e-4,
        encoder_weight_decay=0.01,
        decoder_lora_weight_decay=0.01,
        copy_gate_learning_rate=None,
        copy_gate_weight_decay=0.0,
        frame_expand_learning_rate=2e-4,
        frame_expand_weight_decay=0.0,
        full_decoder_learning_rate=None,
        full_decoder_weight_decay=0.01,
        posterior_learning_rate=1e-4,
        posterior_weight_decay=0.01,
        learning_rate=1e-3,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
    )

    optimizer = ProfileConditionedReGenTrainer.create_optimizer(trainer)

    groups = {group["name"]: group for group in optimizer.param_groups}
    assert set(groups) == {"decoder_lora", "copy_gate", "frame_expand"}
    assert groups["frame_expand"]["lr"] == 2e-4
    assert groups["frame_expand"]["params"] == [model.frame_expand.weight]
    assert groups["copy_gate"]["lr"] == 1e-3


# --------------------------------------------------------------------------
# The CTC reconstruction presets: the stack from scratch, on the profile pairs.
# --------------------------------------------------------------------------

CTC_AE_COMPONENTS = ("encoder", "projector", "loras", "frame_expand")
CTC_VAE_COMPONENTS = ("encoder", "posterior", "projector", "loras", "frame_expand")
LORAS_HEADS = ("loras", "copy_gate", "frame_expand")
FULL_DECODER_HEADS = ("full_decoder", "copy_gate", "frame_expand")


@pytest.mark.parametrize(
    "preset, variational",
    [("profile_reconstruction/ctc_ae", False), ("profile_reconstruction/ctc_vae", True)],
)
def test_ctc_reconstruction_presets_train_the_stack_from_scratch_on_the_pairs(
    preset, variational
):
    """The (V)AE trained on the objective it serves: [latent | source profile] in,
    CTC on the value spans out, per-profile like the CE VAE, no canvas, no import."""
    config = compose_config(overrides=[f"preset={preset}"])
    assert config.model.architecture.name == "profile_conditioned_regen"
    # One mean slot since e449b07 ("adjust cfg for new ae"), windowed_mean before.
    assert config.model.encoder.pooling == "mean"
    assert config.data.tasks == ["replacement_warmup_train"]
    assert config.data.eval_tasks == ["replacement_warmup_validation"]
    assert tuple(config.model.trainable.components) == (
        CTC_VAE_COMPONENTS if variational else CTC_AE_COMPONENTS
    )
    assert ("vae" in config.model) is variational
    assert config.trainer.name == ("ctc_vae" if variational else "ctc_ae")

    model_args, _, training = args_from_config(config)
    assert model_args.initialization_ckpt_path is None
    assert model_args.pretrained_ckpt_path is None
    assert model_args.upsample_factor == 2
    assert training.trainer_class == "ProfileConditionedReGenTrainer"
    assert training.output_dir == f"outputs/profile_reconstruction/{config.experiment_name}"
    assert (training.lambda_copy, training.lambda_edit, training.lambda_token) == (0.0, 0.0, 1.0)
    assert training.replacement_loss_reduction == "profiles"
    assert training.replacement_validation == "warmup"
    assert (training.replacement_eval_steps, training.replacement_eval_samples) == (100, 100)
    assert len(training.replacement_format_inventories) == 2
    # The VAE campaign's schedule and the autoencoder recipe's learning rates
    # (the rates of the original VAE campaign again since 8d9cc76).
    assert training.num_train_epochs == 10
    assert training.save_strategy == "epoch"
    assert training.global_train_batch_size == 256
    assert training.per_device_train_batch_size == 32
    assert training.encoder_learning_rate == pytest.approx(5e-5)
    assert training.projector_learning_rate == pytest.approx(1e-3)
    assert training.decoder_lora_learning_rate == pytest.approx(3e-4)
    assert training.frame_expand_learning_rate is None and training.learning_rate == pytest.approx(1e-4)
    assert training.gradient_checkpointing is False
    if variational:
        assert training.posterior_learning_rate == pytest.approx(1e-4)
        assert training.vae_kl_warmup_ratio == pytest.approx(0.2)
        assert training.vae_kl_beta_max == pytest.approx(0.001)


def _ctc_model(components, *, variational, log_variance_init=0.0, finalize=True):
    """A conditioned ReGen on the tiny Qwen with a tiny ModernBERT, built from scratch."""
    model = ProfileConditionedQwen3RegenLM(_qwen_config())
    model.attach_profile_conditioning(
        encoder_model=_fresh_modernbert_encoder(),
        encoder_config=_profile_config("windowed_mean"),
        projector_config=ProfileProjectorConfig(intermediate_dim=10),
        decoder_lora_config=DecoderLoRAConfig(rank=2),
        trainable_config=TrainableComponentsConfig(components=components),
        base_model_name_or_path="tiny-qwen",
        qwen_revision=None,
        tokenizer_fingerprint="f" * 64,
        encoder_tokenizer_fingerprint="e" * 64,
        slot_token_id=0,
        vae_config=(
            ProfileVAEConfig(intermediate_dim=12, log_variance_init=log_variance_init)
            if variational
            else None
        ),
    )
    model.copy_token_id = 31
    if finalize:
        model.finalize_trainability()
    return model


def _pair_batch():
    return {
        "input_ids": torch.tensor([[0, 2, 3, 4]]),
        "attention_mask": torch.tensor([[0, 1, 1, 1]]),
        "encoder_input_ids": torch.tensor([[1, 4, 5, 6, 2]]),
        "encoder_attention_mask": torch.ones((1, 5), dtype=torch.long),
        "labels": torch.tensor([[-100, 31, 3, 31]]),
        "edit_spans": [[{"source_start": 1, "source_end": 2, "target_ids": [5, 6]}]],
    }


def test_ctc_vae_trains_its_posterior_on_samples_and_conditions_on_the_mean_otherwise():
    torch.manual_seed(1)
    model = _ctc_model(CTC_VAE_COMPONENTS, variational=True)
    assert model.posterior_trainable
    trainable = {name for name, value in model.named_parameters() if value.requires_grad}
    assert any(name.startswith("posterior.") for name in trainable)
    assert any(name.startswith("encoder.") for name in trainable)
    assert not any(name.startswith("copy_gate.") for name in trainable)

    batch = _pair_batch()
    model.train()
    first, second = model(**batch), model(**batch)
    assert isinstance(first, RegenLMOutput)
    # A unit posterior scale: two training passes condition on different samples.
    assert not torch.equal(first.copy_logits, second.copy_logits)
    assert torch.isfinite(first.kl_loss) and first.kl_loss > 0
    assert first.posterior_std.item() == pytest.approx(1.0, abs=1e-3)
    assert first.target_tokens == 2
    (first.token_loss + first.kl_loss).backward()
    assert model.posterior.mean_projector[-1].weight.grad.abs().sum() > 0
    assert model.encoder.model.get_input_embeddings().weight.grad is not None
    assert model.frame_expand.weight.grad is not None

    model.eval()
    with torch.no_grad():
        outputs = [model(**batch) for _ in range(2)]
    torch.testing.assert_close(outputs[0].copy_logits, outputs[1].copy_logits)
    assert outputs[0].kl_loss is not None  # still reported, beta_max applies


def test_ctc_ae_has_no_posterior_and_reports_no_kl():
    torch.manual_seed(2)
    model = _ctc_model(CTC_AE_COMPONENTS, variational=False)
    assert not hasattr(model, "posterior") and not model.posterior_trainable
    outputs = model(**_pair_batch())
    assert outputs.kl_loss is None and outputs.posterior_std is None
    assert torch.isfinite(outputs.token_loss)
    assert model.checkpoint_metadata()["format_version"] == 2


def test_a_trainable_posterior_needs_a_vae_config():
    with pytest.raises(ValueError, match="model/vae"):
        _ctc_model(CTC_VAE_COMPONENTS, variational=False)
    orphan = _lora_regen_model(("posterior", "loras"))
    with pytest.raises(ValueError, match="model/vae"):
        orphan.finalize_trainability()


def test_ctc_optimizer_gives_the_posterior_its_own_group():
    model = _ctc_model(CTC_VAE_COMPONENTS, variational=True)
    trainer = object.__new__(ProfileConditionedReGenTrainer)
    trainer.model = model
    trainer.optimizer = None
    trainer.args = SimpleNamespace(
        encoder_learning_rate=1e-6, encoder_weight_decay=0.01,
        projector_learning_rate=3e-4,
        decoder_lora_learning_rate=1e-4, decoder_lora_weight_decay=0.01,
        copy_gate_learning_rate=None, copy_gate_weight_decay=0.0,
        frame_expand_learning_rate=None, frame_expand_weight_decay=0.0,
        full_decoder_learning_rate=None, full_decoder_weight_decay=0.01,
        posterior_learning_rate=2e-4, posterior_weight_decay=0.02,
        learning_rate=1e-4, adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-8,
    )
    optimizer = ProfileConditionedReGenTrainer.create_optimizer(trainer)
    groups = {group["name"]: group for group in optimizer.param_groups}
    assert set(groups) == {"encoder", "posterior", "projector", "decoder_lora", "frame_expand"}
    assert groups["posterior"]["lr"] == 2e-4 and groups["posterior"]["weight_decay"] == 0.02
    assert set(map(id, groups["posterior"]["params"])) == set(map(id, model.posterior.parameters()))


@pytest.mark.parametrize("variational", [True, False], ids=["ctc_vae", "ctc_ae"])
def test_ctc_reconstruction_checkpoint_restores_into_the_regen_base_trainable_set(
    tmp_path, variational
):
    """The handoff: `preset=regen/base model.architecture.pretrained_ckpt_path=<ctc run>`.

    The regen model is built without model/vae; a v3 checkpoint attaches the
    posterior frozen at load time, a v2 one attaches none, and both condition
    on the same latent the CTC stage evaluated with.
    """
    torch.manual_seed(3)
    source = _ctc_model(
        CTC_VAE_COMPONENTS if variational else CTC_AE_COMPONENTS, variational=variational
    )
    checkpoint = save_model_checkpoint(source, tmp_path)
    metadata = source.checkpoint_metadata()
    assert metadata["format_version"] == (3 if variational else 2)
    if variational:
        assert metadata["conditioning"] == "posterior_mean"
        assert metadata["posterior_topology"] == source.posterior.topology(4)
        assert metadata["posterior_topology"]["slots"] == 4

    # The frozen Qwen base is not part of the checkpoint (production reloads it
    # from the hub), so the same seed gives both sides the same tiny base; every
    # other component is restored from the checkpoint.
    torch.manual_seed(3)
    target = _ctc_model(LORAS_HEADS, variational=False)
    load_model_checkpoint(target, checkpoint)
    assert hasattr(target, "posterior") is variational
    if variational:
        assert not target.posterior_trainable
        assert not any(value.requires_grad for value in target.posterior.parameters())
    trainable = {name for name, value in target.named_parameters() if value.requires_grad}
    assert trainable and all(
        name.endswith((".lora_A", ".lora_B")) or name.startswith(("copy_gate.", "frame_expand."))
        for name in trainable
    )

    source.eval(), target.eval()
    inputs = {k: v for k, v in _pair_batch().items() if k not in {"labels", "edit_spans"}}
    with torch.no_grad():
        torch.testing.assert_close(
            source.forward_backbone(**inputs), target.forward_backbone(**inputs)
        )


def test_full_decoder_folds_a_trained_lora_checkpoint_before_training_the_dense_weights(
    tmp_path,
):
    """The warmup extended to full fine-tuning: `preset=regen/init_warmed_up
    model/trainable=full_decoder_heads`.

    The factory restores an explicit-LoRA checkpoint before the fold, so the
    trained adapters -- not fresh zeros -- become part of the dense weights, the
    way `preset=regen/base` folds the reconstruction import. The dense run's own
    checkpoint restores after the fold, as a resume or an evaluation builds it.
    """
    from src.edit_regen.models.factory import trained_adapters_fold

    torch.manual_seed(3)
    source = _ctc_model(LORAS_HEADS, variational=False)
    with torch.no_grad():
        for name, parameter in source.named_parameters():
            if name.endswith(".lora_B"):
                parameter.normal_(std=0.01)
    warmup = save_model_checkpoint(source, tmp_path / "warmup")
    assert source.checkpoint_metadata()["decoder_state"] == "explicit_lora"
    assert trained_adapters_fold(SimpleNamespace(pretrained_ckpt_path=str(warmup)), FULL_DECODER_HEADS)
    assert not trained_adapters_fold(SimpleNamespace(pretrained_ckpt_path=str(warmup)), LORAS_HEADS)
    assert not trained_adapters_fold(SimpleNamespace(pretrained_ckpt_path=None), FULL_DECODER_HEADS)

    torch.manual_seed(3)
    target = _ctc_model(FULL_DECODER_HEADS, variational=False, finalize=False)
    load_model_checkpoint(target, warmup)
    target.finalize_trainability()
    assert target._decoder_state() == "merged_full"
    assert not any(name.endswith((".lora_A", ".lora_B")) for name, _ in target.named_parameters())
    trainable = {name for name, value in target.named_parameters() if value.requires_grad}
    assert any(name.startswith("model.layers.") for name in trainable)
    assert not any(name.startswith(("encoder.", "projector.")) for name in trainable)

    source.eval(), target.eval()
    inputs = {k: v for k, v in _pair_batch().items() if k not in {"labels", "edit_spans"}}
    with torch.no_grad():
        torch.testing.assert_close(
            source.forward_backbone(**inputs), target.forward_backbone(**inputs), rtol=2e-5, atol=2e-5
        )

    dense = save_model_checkpoint(target, tmp_path / "dense")
    assert not trained_adapters_fold(SimpleNamespace(pretrained_ckpt_path=str(dense)), FULL_DECODER_HEADS)
    torch.manual_seed(3)
    resumed = _ctc_model(FULL_DECODER_HEADS, variational=False)
    load_model_checkpoint(resumed, dense)
    resumed.eval()
    with torch.no_grad():
        torch.testing.assert_close(target.forward_backbone(**inputs), resumed.forward_backbone(**inputs))


# --------------------------------------------------------------------------
# The non-conditioned ablation: the same heads and objective, no profile stack.
# --------------------------------------------------------------------------


def test_naive_ctc_preset_is_the_base_recipe_without_a_profile_stack():
    """Same v4 template data, objective and trainables as regen/base; no encoder,
    projector, prefix or reconstruction adapter."""
    config = compose_config(overrides=["preset=regen/naive_ctc"])
    assert config.experiment_name == "regen_naive_ctc"
    assert config.model.architecture.name == "non_conditioned_regen"
    assert config.model.architecture.llm_name == "non_conditioned_regen_qwen3"
    assert "encoder" not in config.model and "projector" not in config.model
    assert "initialization_ckpt_path" not in config.model.architecture
    assert config.data.tasks == ["template_profile_ignore_personas_v4_train"]
    assert config.data.eval_tasks == ["template_profile_ignore_personas_v4_validation"]
    assert tuple(config.model.trainable.components) == LORAS_HEADS
    assert config.model.lora.rank == 64
    assert config.trainer.name == "base"

    model_args, _, training = args_from_config(config)
    assert model_args.initialization_ckpt_path is None
    assert model_args.upsample_factor == 2
    assert training.trainer_class == "ProfileConditionedReGenTrainer"
    assert training.output_dir == "outputs/regen/regen_naive_ctc"
    assert (training.lambda_copy, training.lambda_edit, training.lambda_token) == (0.1, 0.1, 1.0)
    assert training.replacement_validation == "detection"

    components = component_configs_from_config(config)
    assert components["profile_encoder_config"] is None
    assert components["profile_projector_config"] is None
    assert components["profile_vae_config"] is None
    assert components["decoder_lora_config"].rank == 64
    assert tuple(components["trainable_components_config"].components) == LORAS_HEADS


def _naive_model(components=LORAS_HEADS):
    model = NonConditionedQwen3RegenLM(_qwen_config())
    model.attach_regen_heads(
        decoder_lora_config=DecoderLoRAConfig(rank=2),
        trainable_config=TrainableComponentsConfig(components=components),
        base_model_name_or_path="tiny-qwen",
        qwen_revision=None,
        tokenizer_fingerprint="f" * 64,
        slot_token_id=0,
    )
    model.copy_token_id = 31
    model.finalize_trainability()
    return model


def _document_batch():
    return {k: v for k, v in _pair_batch().items() if not k.startswith("encoder_")}


def test_non_conditioned_regen_reads_the_document_alone():
    torch.manual_seed(2)
    model = _naive_model()
    assert model.encoder_tokenizer is None
    assert not hasattr(model, "encoder") and not hasattr(model, "projector")
    trainable = {name for name, value in model.named_parameters() if value.requires_grad}
    assert trainable and all(
        name.endswith((".lora_A", ".lora_B")) or name.startswith(("copy_gate.", "frame_expand."))
        for name in trainable
    )

    batch = _document_batch()
    model.train()
    output = model(**batch)
    assert isinstance(output, RegenLMOutput)
    assert output.copy_logits.shape == batch["input_ids"].shape
    assert output.target_tokens == 2 and output.kl_loss is None
    (output.copy_loss + output.edit_loss + output.token_loss).backward()
    assert model.frame_expand.weight.grad is not None
    assert model.copy_gate.weight.grad is not None

    model.eval()
    with torch.no_grad():
        states = model.forward_backbone(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        )
        # No prefix: one state per source token, straight off the decoder with
        # the conditioned pass's position convention (cumsum of the mask).
        assert states.shape == (*batch["input_ids"].shape, model.config.hidden_size)
        positions = batch["attention_mask"].cumsum(dim=1) - 1
        positions.masked_fill_(~batch["attention_mask"].bool(), 0)
        direct = model.get_decoder()(
            inputs_embeds=model.get_input_embeddings()(batch["input_ids"]),
            attention_mask=batch["attention_mask"],
            position_ids=positions,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
        torch.testing.assert_close(states, direct)
        # Left padding is invisible to the valid tokens.
        unpadded = model.forward_backbone(
            input_ids=batch["input_ids"][:, 1:], attention_mask=batch["attention_mask"][:, 1:]
        )
        torch.testing.assert_close(states[:, 1:], unpadded, rtol=1e-4, atol=1e-5)

        generation = model.generate(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        )
    assert generation.edit_mask.shape == batch["input_ids"].shape
    assert len(generation.sequences) == 1


def test_non_conditioned_regen_refuses_profile_inputs_and_stack_components():
    model = _naive_model()
    with pytest.raises(ValueError, match="conditions on nothing"):
        model(**_pair_batch())
    with pytest.raises(ValueError, match="conditions on nothing"):
        model.forward_backbone(input_ids=torch.tensor([[2, 3]]), profile_code=torch.zeros(1, 1, 8))
    with pytest.raises(RuntimeError, match="no profile stack"):
        model.attach_profile_conditioning(encoder_model=None)
    for components in (
        ("encoder", "loras", "frame_expand"),
        ("posterior", "loras", "copy_gate", "frame_expand"),
        ("fresh_loras", "copy_gate", "frame_expand"),
    ):
        with pytest.raises(ValueError, match="need a profile stack"):
            _naive_model(components)


def test_non_conditioned_optimizer_has_exactly_the_head_groups():
    model = _naive_model()
    trainer = object.__new__(ProfileConditionedReGenTrainer)
    trainer.model = model
    trainer.optimizer = None
    trainer.args = SimpleNamespace(
        encoder_learning_rate=None, projector_learning_rate=None,
        decoder_lora_learning_rate=3e-4, encoder_weight_decay=0.01,
        decoder_lora_weight_decay=0.01, copy_gate_learning_rate=None,
        copy_gate_weight_decay=0.0, frame_expand_learning_rate=None,
        frame_expand_weight_decay=0.0, full_decoder_learning_rate=None,
        full_decoder_weight_decay=0.01, posterior_learning_rate=1e-4,
        posterior_weight_decay=0.01, learning_rate=1e-4,
        adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-8,
    )
    optimizer = ProfileConditionedReGenTrainer.create_optimizer(trainer)
    groups = {group["name"] for group in optimizer.param_groups}
    assert groups == {"decoder_lora", "copy_gate", "frame_expand"}


def test_non_conditioned_checkpoint_round_trips_and_never_crosses_the_conditioned_one(tmp_path):
    torch.manual_seed(4)
    source = _naive_model()
    metadata = source.checkpoint_metadata()
    assert metadata["checkpoint_type"] == "non_conditioned_regen"
    assert metadata["format_version"] == 1
    assert not any(key.startswith(("encoder", "projector", "posterior")) for key in metadata)
    assert "conditioning" not in metadata
    checkpoint = save_model_checkpoint(source, tmp_path / "naive")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert len(saved["metadata"]["state_dict_sha256"]) == 64
    assert all(
        name.startswith(("copy_gate.", "frame_expand.")) or name.endswith((".lora_A", ".lora_B"))
        for name in saved["state_dict"]
    )

    torch.manual_seed(4)
    target = _naive_model()
    load_model_checkpoint(target, checkpoint)
    inputs = {k: v for k, v in _document_batch().items() if k not in {"labels", "edit_spans"}}
    source.eval(), target.eval()
    with torch.no_grad():
        torch.testing.assert_close(
            source.forward_backbone(**inputs), target.forward_backbone(**inputs)
        )

    # A conditioned model refuses the naive checkpoint, and the naive model
    # refuses a conditioned one, before any weight is touched.
    conditioned = _ctc_model(LORAS_HEADS, variational=False)
    with pytest.raises(ValueError, match="does not match the selected model"):
        load_model_checkpoint(conditioned, checkpoint)
    conditioned_checkpoint = save_model_checkpoint(conditioned, tmp_path / "conditioned")
    with pytest.raises(ValueError, match="restores only non_conditioned_regen"):
        load_model_checkpoint(_naive_model(), conditioned_checkpoint)


# --------------------------------------------------------------------------
# The text-conditioned variant: the profile as tokens of the row, before the document.
# --------------------------------------------------------------------------

# The tiny vocabulary's EOS stand-in; PAD is 0.
SEPARATOR = 1


def test_text_profile_ctc_preset_is_the_base_recipe_with_the_profile_in_the_row():
    """Same objective and trainables as regen/base; the profile rides in input_ids,
    so no encoder, projector or reconstruction adapter, and its own cache."""
    from src.edit_regen.data.registry import TASKS

    config = compose_config(overrides=["preset=regen/text_profile_ctc"])
    assert config.experiment_name == "regen_text_profile_ctc"
    assert config.model.architecture.name == "text_profile_conditioned_regen"
    assert config.model.architecture.llm_name == "text_profile_conditioned_regen_qwen3"
    assert "encoder" not in config.model and "projector" not in config.model
    assert "initialization_ckpt_path" not in config.model.architecture
    assert config.data.tasks == ["template_profile_ignore_personas_v4_text_profile_train"]
    assert config.data.eval_tasks == [
        "template_profile_ignore_personas_v4_text_profile_validation"
    ]
    # The text-conditioned run fine-tunes the dense decoder: with no adapters
    # to inject, the preset carries no LoRA group at all.
    assert tuple(config.model.trainable.components) == FULL_DECODER_HEADS
    assert "lora" not in config.model
    assert config.trainer.name == "base"

    model_args, _, training = args_from_config(config)
    assert model_args.initialization_ckpt_path is None
    assert model_args.upsample_factor == 2
    assert training.trainer_class == "ProfileConditionedReGenTrainer"
    assert training.output_dir == "outputs/regen/regen_text_profile_ctc"
    assert (training.lambda_copy, training.lambda_edit, training.lambda_token) == (0.1, 0.1, 1.0)
    assert training.replacement_validation == "detection"

    components = component_configs_from_config(config)
    assert components["profile_encoder_config"] is None
    assert components["profile_projector_config"] is None
    assert components["decoder_lora_config"] is None
    assert (
        tuple(components["trainable_components_config"].components)
        == FULL_DECODER_HEADS
    )

    for task in (*config.data.tasks, *config.data.eval_tasks):
        assert TASKS[task]["_target_"].endswith(".CachedTextProfileTemplateDataset")
        assert "--ignore-personas --text-profile" in TASKS[task]["precompute_command"]


def _text_model(components=LORAS_HEADS, separator=SEPARATOR):
    model = TextProfileConditionedQwen3RegenLM(_qwen_config())
    model.attach_regen_heads(
        decoder_lora_config=DecoderLoRAConfig(rank=2),
        trainable_config=TrainableComponentsConfig(components=components),
        base_model_name_or_path="tiny-qwen",
        qwen_revision=None,
        tokenizer_fingerprint="f" * 64,
        slot_token_id=0,
        profile_separator_id=separator,
    )
    model.copy_token_id = 31
    model.finalize_trainability()
    return model


def test_a_stack_free_regen_attaches_full_decoder_without_a_lora_group():
    """`full_decoder` injects no adapters, so the run carries no LoRA group:
    the preset names none and the attach must not demand one. Every other
    trainability selection does inject them and still does."""
    model = TextProfileConditionedQwen3RegenLM(_qwen_config())
    model.attach_regen_heads(
        decoder_lora_config=None,
        trainable_config=TrainableComponentsConfig(components=FULL_DECODER_HEADS),
        base_model_name_or_path="tiny-qwen",
        qwen_revision=None,
        tokenizer_fingerprint="f" * 64,
        slot_token_id=0,
        profile_separator_id=SEPARATOR,
    )
    model.copy_token_id = 31
    model.finalize_trainability()
    assert model.decoder_lora_inventory is None
    assert model.checkpoint_metadata()["lora_topology"] is None
    assert model.checkpoint_metadata()["decoder_state"] == "merged_full"
    trainable = {name for name, value in model.named_parameters() if value.requires_grad}
    assert trainable and not any(name.endswith((".lora_A", ".lora_B")) for name in trainable)

    bare = NonConditionedQwen3RegenLM(_qwen_config())
    with pytest.raises(ValueError, match="decoder_lora configuration group"):
        bare.attach_regen_heads(
            decoder_lora_config=None,
            trainable_config=TrainableComponentsConfig(components=LORAS_HEADS),
            base_model_name_or_path="tiny-qwen",
            qwen_revision=None,
            tokenizer_fingerprint="f" * 64,
            slot_token_id=0,
        )


def _text_batch():
    """Two left-padded rows of ``[profile, EOS, document, EOS]``.

    Row 0: profile ``[4, 5]``, document ``[2, 3, 6]``; row 1: profile ``[6]``,
    document ``[3, 2]``. Labels ignore the profile; labels, spans and positions
    are in document coordinates.
    """
    return {
        "input_ids": torch.tensor([[4, 5, 1, 2, 3, 6, 1], [0, 0, 6, 1, 3, 2, 1]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1, 1]]),
        "labels": torch.tensor([
            [-100, -100, -100, 31, 3, 31, 31],
            [-100, -100, -100, -100, 3, 31, 31],
        ]),
        "edit_spans": [
            [{"source_start": 1, "source_end": 2, "target_ids": [5, 6], "pii_type": "name"}],
            [{"source_start": 0, "source_end": 1, "target_ids": [4], "pii_type": "email"}],
        ],
    }


TEXT_DOCUMENT = [[False] * 3 + [True] * 4, [False] * 4 + [True] * 3]


def test_text_conditioned_regen_reads_the_document_after_the_profile():
    torch.manual_seed(3)
    model = _text_model()
    assert model.encoder_tokenizer is None and model.profile_prefix is True
    assert model.profile_separator_id == SEPARATOR
    assert not hasattr(model, "encoder") and not hasattr(model, "projector")
    trainable = {name for name, value in model.named_parameters() if value.requires_grad}
    assert trainable and all(
        name.endswith((".lora_A", ".lora_B")) or name.startswith(("copy_gate.", "frame_expand."))
        for name in trainable
    )

    batch = _text_batch()
    document = model.document_mask(batch["input_ids"], batch["attention_mask"])
    assert document.tolist() == TEXT_DOCUMENT

    model.train()
    output = model(**batch)
    assert isinstance(output, RegenLMOutput)
    assert output.copy_logits.shape == batch["input_ids"].shape
    assert output.target_tokens == 3 and output.kl_loss is None
    # The gate confusion covers the document tokens only: 4 + 3.
    assert int(output.counts.sum()) == 7
    (output.copy_loss + output.edit_loss + output.token_loss).backward()
    assert model.frame_expand.weight.grad is not None
    assert model.copy_gate.weight.grad is not None

    model.eval()
    with torch.no_grad():
        states = model.forward_backbone(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        )
        # The whole row goes through the decoder once, one state per token,
        # with the conditioned pass's position convention.
        positions = batch["attention_mask"].cumsum(dim=1) - 1
        positions.masked_fill_(~batch["attention_mask"].bool(), 0)
        direct = model.get_decoder()(
            inputs_embeds=model.get_input_embeddings()(batch["input_ids"]),
            attention_mask=batch["attention_mask"],
            position_ids=positions,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
        torch.testing.assert_close(states, direct)
        # Left padding is invisible; the profile is not.
        unpadded = model.forward_backbone(
            input_ids=batch["input_ids"][1:, 2:], attention_mask=batch["attention_mask"][1:, 2:]
        )
        torch.testing.assert_close(states[1:, 2:], unpadded, rtol=1e-4, atol=1e-5)
        other_profile = batch["input_ids"].clone()
        other_profile[0, 0] = 6
        moved = model.forward_backbone(
            input_ids=other_profile, attention_mask=batch["attention_mask"]
        )
        assert not torch.allclose(moved[0, 3:], states[0, 3:])

        nothing = model.generate(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
            copy_threshold=0.0,
        )
        everything = model.generate(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
            copy_threshold=1.0,
        )
    # generate returns the document alone and never marks the profile.
    assert nothing.edit_mask.shape == batch["input_ids"].shape
    assert not nothing.edit_mask.any()
    assert nothing.sequences == [[2, 3, 6, 1], [3, 2, 1]]
    assert everything.edit_mask.tolist() == TEXT_DOCUMENT
    assert len(everything.sequences) == 2


def test_text_conditioned_regen_refuses_rows_without_a_profile_and_stack_inputs():
    model = _text_model()
    batch = _text_batch()
    without_separator = batch["input_ids"].clone()
    without_separator[without_separator == SEPARATOR] = 2
    with pytest.raises(ValueError, match="closed by EOS"):
        model.document_mask(without_separator, batch["attention_mask"])
    # A document-only row ends in EOS and has nothing after it: never scored silently.
    with pytest.raises(ValueError, match="no document after its EOS"):
        model.generate(input_ids=torch.tensor([[2, 3, 1]]))
    with pytest.raises(ValueError, match="reads the profile from input_ids"):
        model(**batch, encoder_input_ids=torch.tensor([[1, 4], [1, 4]]))
    with pytest.raises(ValueError, match="reads the profile from input_ids"):
        model.forward_backbone(input_ids=batch["input_ids"], profile_code=torch.zeros(2, 1, 8))
    with pytest.raises(RuntimeError, match="no profile stack"):
        model.attach_profile_conditioning(encoder_model=None)
    for components in (
        ("encoder", "loras", "frame_expand"),
        ("fresh_loras", "copy_gate", "frame_expand"),
    ):
        with pytest.raises(ValueError, match="need a profile stack"):
            _text_model(components)
    with pytest.raises(ValueError, match="differ from PAD"):
        _text_model(separator=0)
    with pytest.raises(ValueError, match="existing token"):
        _text_model(separator=32)


def test_text_conditioned_optimizer_has_exactly_the_head_groups():
    trainer = object.__new__(ProfileConditionedReGenTrainer)
    trainer.model = _text_model()
    trainer.optimizer = None
    trainer.args = SimpleNamespace(
        encoder_learning_rate=None, projector_learning_rate=None,
        decoder_lora_learning_rate=3e-4, encoder_weight_decay=0.01,
        decoder_lora_weight_decay=0.01, copy_gate_learning_rate=None,
        copy_gate_weight_decay=0.0, frame_expand_learning_rate=None,
        frame_expand_weight_decay=0.0, full_decoder_learning_rate=None,
        full_decoder_weight_decay=0.01, posterior_learning_rate=1e-4,
        posterior_weight_decay=0.01, learning_rate=1e-4,
        adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-8,
    )
    optimizer = ProfileConditionedReGenTrainer.create_optimizer(trainer)
    assert {group["name"] for group in optimizer.param_groups} == {
        "decoder_lora", "copy_gate", "frame_expand"
    }


def test_span_evaluators_measure_the_text_conditioned_document():
    """Gold spans resolve against the document mask, and the regeneration
    length counter measures the document, not the row."""
    from src.edit_regen.evaluation.regen.replacement import (
        evaluate_gold_span_replacement,
        evaluate_regeneration_model,
    )

    torch.manual_seed(6)
    model = _text_model()
    batch = _text_batch()
    # Row 0's target is one token longer than its document; row 1's is not.
    batch["other_fields"] = {"target_input_ids": [[2, 5, 6, 6, 1], [4, 2, 1]]}

    def collator(items):
        return batch

    collator.tokenizer = SimpleNamespace(decode=lambda ids: " ".join(map(str, ids)))
    diagnostic = evaluate_gold_span_replacement(
        model=model, dataset=[None, None], collator=collator, device="cpu",
        num_samples=2, batch_size=2,
    )
    assert diagnostic["spans"] == 2 and diagnostic["target_tokens"] == 3
    # Both spans differ from their source, read at the document's columns.
    assert diagnostic["per_field"]["name"]["changed_spans"] == 1
    assert diagnostic["per_field"]["email"]["changed_spans"] == 1
    regeneration = evaluate_regeneration_model(
        model=model, dataset=[None, None], collator=collator, device="cpu",
        batch_size=2, num_samples=2, copy_threshold=0.0,
    )
    assert regeneration["sample_count"] == 2
    assert regeneration["source_target_length_mismatch_count"] == 1
    assert regeneration["predicted_token_count"] == 7


def test_text_conditioned_checkpoint_round_trips_and_never_crosses_the_other_regens(tmp_path):
    torch.manual_seed(5)
    source = _text_model()
    metadata = source.checkpoint_metadata()
    assert metadata["checkpoint_type"] == "text_profile_conditioned_regen"
    assert metadata["format_version"] == 1
    assert metadata["profile_separator_id"] == SEPARATOR
    assert metadata["input_layout"] == "text-profile-prefix-v1"
    assert not any(key.startswith(("encoder", "projector", "posterior")) for key in metadata)
    checkpoint = save_model_checkpoint(source, tmp_path / "text")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert len(saved["metadata"]["state_dict_sha256"]) == 64
    assert all(
        name.startswith(("copy_gate.", "frame_expand.")) or name.endswith((".lora_A", ".lora_B"))
        for name in saved["state_dict"]
    )

    torch.manual_seed(5)
    target = _text_model()
    load_model_checkpoint(target, checkpoint)
    inputs = {k: v for k, v in _text_batch().items() if k in {"input_ids", "attention_mask"}}
    source.eval(), target.eval()
    with torch.no_grad():
        torch.testing.assert_close(
            source.forward_backbone(**inputs), target.forward_backbone(**inputs)
        )

    # Neither of the other two ReGens restores it, nor it theirs.
    with pytest.raises(ValueError, match="restores only non_conditioned_regen"):
        load_model_checkpoint(_naive_model(), checkpoint)
    with pytest.raises(ValueError, match="does not match the selected model"):
        load_model_checkpoint(_ctc_model(LORAS_HEADS, variational=False), checkpoint)
    naive_checkpoint = save_model_checkpoint(_naive_model(), tmp_path / "naive")
    with pytest.raises(ValueError, match="restores only text_profile_conditioned_regen"):
        load_model_checkpoint(_text_model(), naive_checkpoint)


def test_dense_text_checkpoint_restores_whatever_lora_it_was_merged_from(tmp_path):
    """``merged_full`` is dense on both sides, so the adapter topology an older
    full_decoder build injected and folded before training (recorded as
    ``lora_topology``) is provenance; the current build records ``None``.
    An ``explicit_lora`` checkpoint keeps the strict comparison."""
    torch.manual_seed(6)
    source = _text_model(FULL_DECODER_HEADS)
    assert source.checkpoint_metadata()["lora_topology"] is None
    checkpoint = save_model_checkpoint(source, tmp_path / "dense")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert payload["metadata"]["decoder_state"] == "merged_full"
    payload["metadata"]["lora_topology"] = {
        "rank": 64, "alpha": 64.0, "dropout": 0.0,
        "targets": ["q_proj", "k_proj", "v_proj", "o_proj"], "modules": 8,
    }
    torch.save(payload, checkpoint)

    torch.manual_seed(7)
    target = _text_model(FULL_DECODER_HEADS)
    load_model_checkpoint(target, checkpoint)
    inputs = {k: v for k, v in _text_batch().items() if k in {"input_ids", "attention_mask"}}
    source.eval(), target.eval()
    with torch.no_grad():
        torch.testing.assert_close(
            source.forward_backbone(**inputs), target.forward_backbone(**inputs)
        )

    adapters = save_model_checkpoint(_text_model(), tmp_path / "adapters")
    payload = torch.load(adapters, map_location="cpu", weights_only=True)
    payload["metadata"]["lora_topology"]["rank"] = 3
    torch.save(payload, adapters)
    with pytest.raises(ValueError, match="lora_topology"):
        load_model_checkpoint(_text_model(), adapters)
