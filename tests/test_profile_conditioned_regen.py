from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config

from src.edit_regen.config import (
    DecoderLoRAConfig,
    TrainableComponentsConfig,
    args_from_config,
    component_configs_from_config,
    compose_config,
)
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
    RegenLMOutput,
    TextProfileConditionedQwen3RegenLM,
)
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


def test_lora_and_full_decoder_are_mutually_exclusive():
    selection = TrainableComponentsConfig(components=("loras", "full_decoder"))
    try:
        selection.validate()
    except ValueError as error:
        assert "mutually exclusive" in str(error)
    else:
        raise AssertionError("Expected incompatible trainability to be rejected")


def test_merging_native_lora_preserves_qwen_outputs():
    torch.manual_seed(3)
    model = NonConditionedQwen3RegenLM(_qwen_config()).eval()
    model.trainable_components = ("copy_gate",)
    model.slot_token_id = 0
    inject_qwen_attention_lora(model, rank=2, alpha=2, expected_layers=1)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(".lora_B"):
                parameter.normal_(std=0.01)
    inputs = torch.tensor([[2, 3, 4]])
    before = model.forward_backbone(input_ids=inputs)
    merge_qwen_attention_lora(model)
    after = model.forward_backbone(input_ids=inputs)
    torch.testing.assert_close(before, after, rtol=2e-5, atol=2e-5)
    assert not any(name.endswith((".lora_A", ".lora_B")) for name, _ in model.named_parameters())


LORAS_HEADS = ("loras", "copy_gate", "frame_expand")
FULL_DECODER_HEADS = ("full_decoder", "copy_gate", "frame_expand")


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
    return {
        "input_ids": torch.tensor([[0, 2, 3, 4]]),
        "attention_mask": torch.tensor([[0, 1, 1, 1]]),
        "labels": torch.tensor([[-100, 31, 3, 31]]),
        "edit_spans": [[{"source_start": 1, "source_end": 2, "target_ids": [5, 6]}]],
    }


def test_non_conditioned_regen_reads_the_document_alone():
    torch.manual_seed(2)
    model = _naive_model()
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
    assert output.target_tokens == 2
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


def test_non_conditioned_regen_refuses_stack_components():
    for components in (
        ("encoder", "loras", "frame_expand"),
        ("posterior", "loras", "copy_gate", "frame_expand"),
        ("fresh_loras", "copy_gate", "frame_expand"),
    ):
        with pytest.raises(ValueError, match="Unknown trainable components"):
            _naive_model(components)


def test_non_conditioned_optimizer_has_exactly_the_head_groups():
    model = _naive_model()
    trainer = object.__new__(ProfileConditionedReGenTrainer)
    trainer.model = model
    trainer.optimizer = None
    trainer.args = SimpleNamespace(
        decoder_lora_learning_rate=3e-4, decoder_lora_weight_decay=0.01,
        copy_gate_learning_rate=None, copy_gate_weight_decay=0.0,
        frame_expand_learning_rate=None, frame_expand_weight_decay=0.0,
        full_decoder_learning_rate=None, full_decoder_weight_decay=0.01,
        learning_rate=1e-4,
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

    # The text-conditioned model refuses the naive checkpoint, and the naive
    # model refuses a text-conditioned one, before any weight is touched.
    with pytest.raises(ValueError, match="restores only text_profile_conditioned_regen"):
        load_model_checkpoint(_text_model(), checkpoint)
    text_checkpoint = save_model_checkpoint(_text_model(), tmp_path / "text")
    with pytest.raises(ValueError, match="restores only non_conditioned_regen"):
        load_model_checkpoint(_naive_model(), text_checkpoint)


# --------------------------------------------------------------------------
# The text-conditioned variant: the profile as tokens of the row, before the document.
# --------------------------------------------------------------------------

# The tiny vocabulary's EOS stand-in; PAD is 0.
SEPARATOR = 1


def test_regen_new_better_preset_is_the_lora_recipe_with_the_profile_in_the_row():
    """The single-pass CTC recipe with the profile in input_ids, so no encoder,
    projector or reconstruction adapter: rank-64 decoder LoRAs and both heads,
    trained on the default mixture with its IP top-up."""
    from src.edit_regen.data.registry import TASKS

    config = compose_config(overrides=["preset=regen/regen_new_better"])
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
    assert model.profile_prefix is True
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
    assert output.target_tokens == 3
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


def test_text_conditioned_regen_refuses_rows_without_a_profile_and_stack_components():
    model = _text_model()
    batch = _text_batch()
    without_separator = batch["input_ids"].clone()
    without_separator[without_separator == SEPARATOR] = 2
    with pytest.raises(ValueError, match="closed by EOS"):
        model.document_mask(without_separator, batch["attention_mask"])
    # A document-only row ends in EOS and has nothing after it: never scored silently.
    with pytest.raises(ValueError, match="no document after its EOS"):
        model.generate(input_ids=torch.tensor([[2, 3, 1]]))
    for components in (
        ("encoder", "loras", "frame_expand"),
        ("fresh_loras", "copy_gate", "frame_expand"),
    ):
        with pytest.raises(ValueError, match="Unknown trainable components"):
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
        decoder_lora_learning_rate=3e-4, decoder_lora_weight_decay=0.01,
        copy_gate_learning_rate=None, copy_gate_weight_decay=0.0,
        frame_expand_learning_rate=None, frame_expand_weight_decay=0.0,
        full_decoder_learning_rate=None, full_decoder_weight_decay=0.01,
        learning_rate=1e-4,
        adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-8,
    )
    optimizer = ProfileConditionedReGenTrainer.create_optimizer(trainer)
    assert {group["name"] for group in optimizer.param_groups} == {
        "decoder_lora", "copy_gate", "frame_expand"
    }


def test_gold_span_diagnostic_measures_the_text_conditioned_document():
    """Gold spans resolve against the document mask, not the whole row."""
    from src.edit_regen.trainer.replacement_callbacks import (
        evaluate_gold_span_replacement,
    )

    torch.manual_seed(6)
    model = _text_model()
    batch = _text_batch()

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

    # The non-conditioned ReGen does not restore it, nor it the other's.
    with pytest.raises(ValueError, match="restores only non_conditioned_regen"):
        load_model_checkpoint(_naive_model(), checkpoint)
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


def test_the_ip_diagnostic_is_the_ip_spans_token_error_rate_over_the_whole_set():
    """`IP_token_error_rate` reads the IP spans alone, and every row of the set."""
    from src.edit_regen.trainer.replacement_callbacks import (
        evaluate_gold_span_replacement,
        ip_replacement_diagnostic,
    )

    torch.manual_seed(6)
    model = _text_model()
    batch = _text_batch()
    batch["edit_spans"][1][0]["pii_type"] = "ip_address"

    def collator(items):
        assert len(items) == 2
        return batch

    collator.tokenizer = SimpleNamespace(decode=lambda ids: " ".join(map(str, ids)))
    ip = ip_replacement_diagnostic(model=model, dataset=[None, None], collator=collator,
                                   device="cpu", batch_size=2)
    torch.manual_seed(6)
    full = evaluate_gold_span_replacement(
        model=_text_model(), dataset=[None, None], collator=collator, device="cpu",
        num_samples=2, batch_size=2)
    tally = full["per_field"]["ip_address"]
    assert (ip["documents"], ip["spans"], ip["target_tokens"]) == (2, 1, 1)
    assert ip["edit_distance"] == tally["edit_distance"]
    assert ip["token_error_rate"] == pytest.approx(tally["edit_distance"] / 1)
    assert sum(t["edit_distance"] for t in full["per_field"].values()) == full["edit_distance"]
    # The same decode, per field, for every type the set edits.
    assert set(ip["per_field"]) == set(full["per_field"])
    assert ip["per_field"]["ip_address"]["token_error_rate"] == pytest.approx(
        ip["token_error_rate"])


def _ablation_model(**setting):
    model = TextProfileConditionedQwen3RegenLM(_qwen_config())
    model.attach_regen_heads(
        decoder_lora_config=DecoderLoRAConfig(rank=2),
        trainable_config=TrainableComponentsConfig(components=LORAS_HEADS),
        base_model_name_or_path="tiny-qwen",
        qwen_revision=None,
        tokenizer_fingerprint="f" * 64,
        slot_token_id=0,
        profile_separator_id=SEPARATOR,
        **setting,
    )
    model.copy_token_id = 31
    model.finalize_trainability()
    return model


def test_the_recipe_records_the_attention_and_objective_every_shipped_checkpoint_has():
    """Defaults are what checkpoints from before these knobs record, so they still load."""
    metadata = _ablation_model().checkpoint_metadata()
    assert metadata["qwen_attention_mode"] == "bidirectional"
    assert metadata["objective"] == "single-pass-expanded-ctc-v1"


@pytest.mark.parametrize(
    ("setting", "key", "recorded"),
    [
        ({"attention_mode": "causal"}, "qwen_attention_mode", "causal"),
        (
            {"replacement_objective": "left_to_right_ce"},
            "objective",
            "single-pass-expanded-left-to-right-ce-v1",
        ),
    ],
)
def test_an_ablation_checkpoint_restores_only_into_its_own_ablation(
    tmp_path, setting, key, recorded
):
    torch.manual_seed(9)
    ablation = _ablation_model(**setting)
    assert ablation.checkpoint_metadata()[key] == recorded
    checkpoint = save_model_checkpoint(ablation, tmp_path / "ablation")
    load_model_checkpoint(_ablation_model(**setting), checkpoint)
    with pytest.raises(ValueError, match=key):
        load_model_checkpoint(_ablation_model(), checkpoint)
    recipe = save_model_checkpoint(_ablation_model(), tmp_path / "recipe")
    with pytest.raises(ValueError, match=key):
        load_model_checkpoint(_ablation_model(**setting), recipe)


def test_a_several_profile_checkpoint_restores_only_at_its_own_prefix_count(tmp_path):
    """One profile records nothing new, so every earlier checkpoint keeps its identity."""
    torch.manual_seed(9)
    assert "prefix_profiles" not in _ablation_model().checkpoint_metadata()
    four = _ablation_model(prefix_profiles=4)
    assert four.prefix_profiles == 4
    assert four.checkpoint_metadata()["prefix_profiles"] == 4
    checkpoint = save_model_checkpoint(four, tmp_path / "four")
    load_model_checkpoint(_ablation_model(prefix_profiles=4), checkpoint)
    with pytest.raises(ValueError, match="prefix profile"):
        load_model_checkpoint(_ablation_model(), checkpoint)
    recipe = save_model_checkpoint(_ablation_model(), tmp_path / "recipe")
    with pytest.raises(ValueError, match="prefix profile"):
        load_model_checkpoint(_ablation_model(prefix_profiles=4), recipe)


def test_a_causal_text_conditioned_regen_still_scores_the_document_alone():
    torch.manual_seed(10)
    model = _ablation_model(attention_mode="causal")
    batch = _text_batch()
    output = model(**batch)
    assert torch.isfinite(output.copy_loss + output.edit_loss + output.token_loss)
    assert int(output.counts.sum()) == 7
    model.eval()
    with torch.no_grad():
        states = model.forward_backbone(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        )
        later = batch["input_ids"].clone()
        later[0, -1] = 4
        moved = model.forward_backbone(input_ids=later, attention_mask=batch["attention_mask"])
    # The profile still reaches the document; the document's end reaches nothing before it.
    torch.testing.assert_close(moved[0, :-1], states[0, :-1])


def test_the_gold_span_diagnostic_reads_and_names_the_left_to_right_objective():
    from src.edit_regen.models.regen import read_left_to_right
    from src.edit_regen.trainer.replacement_callbacks import (
        evaluate_gold_span_replacement,
    )

    torch.manual_seed(6)
    model = _ablation_model(replacement_objective="left_to_right_ce")
    batch = _text_batch()

    def collator(items):
        return batch

    collator.tokenizer = SimpleNamespace(decode=lambda ids: " ".join(map(str, ids)))
    diagnostic = evaluate_gold_span_replacement(
        model=model, dataset=[None, None], collator=collator, device="cpu",
        num_samples=2, batch_size=2,
    )
    assert "ce_loss" in diagnostic and "ctc_loss" not in diagnostic
    assert diagnostic["ce_loss"] > 0
    # Decoded the left-to-right way: whatever the frames hold up to the first PAD.
    model.eval()
    with torch.no_grad():
        hidden = model.forward_backbone(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        )
        document = model.document_mask(batch["input_ids"], batch["attention_mask"])
        start, end = model.span_bounds(document[0], 1, 2)
        frames = model.get_output_embeddings()(model.expand_frames(hidden[0, start:end]))
    expected = read_left_to_right(frames.argmax(-1).tolist(), 0)
    assert diagnostic["examples"][0]["prediction"] == " ".join(map(str, expected))
