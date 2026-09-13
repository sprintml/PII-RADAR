from types import SimpleNamespace

import pytest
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
from src.edit_regen.trainer.profile_conditioned_regen import (
    ProfileConditionedReGenTrainer,
)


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
