import pytest
import torch
import torch.nn.functional as F
from types import SimpleNamespace
from transformers import ModernBertConfig, ModernBertModel, Qwen3Config, Qwen3ForCausalLM

from src.edit_regen.config import (
    DecoderLoRAConfig,
    ProfileEncoderConfig,
    ProfileProjectorConfig,
    ProfileQFormerConfig,
    ProfileVAEConfig,
)
from src.edit_regen.models import (
    ProfileEncoderDecoder,
    VariationalProfileEncoderDecoder,
    load_model_checkpoint,
    save_model_checkpoint,
    warm_start_model_checkpoint,
    warm_start_variational_model_checkpoint,
)
from src.edit_regen.trainer.profile_encoding import ProfileEncodingTrainer


def _model(
    *,
    freeze_embedding=True,
    decoder_is_causal=False,
    decoder_dtype=torch.float32,
    lora_rank=0,
):
    decoder = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=32,
            hidden_size=12,
            intermediate_size=24,
            num_hidden_layers=1,
            num_attention_heads=3,
            num_key_value_heads=1,
            head_dim=4,
            max_position_embeddings=16,
            use_cache=False,
            tie_word_embeddings=True,
        )
    )
    decoder.to(dtype=decoder_dtype)
    return ProfileEncoderDecoder(
        decoder=decoder,
        encoder_config=ProfileEncoderConfig(
            hidden_dim=8,
            depth=1,
            num_attention_heads=2,
            feedforward_dim=16,
            dropout=0.0,
            max_position_embeddings=8,
            freeze_embedding=freeze_embedding,
            decoder_is_causal=decoder_is_causal,
        ),
        projector_config=ProfileProjectorConfig(intermediate_dim=10),
        decoder_lora_config=DecoderLoRAConfig(rank=lora_rank),
        base_model_name_or_path="tiny-qwen",
        tokenizer_fingerprint="fingerprint",
        profile_serialization="plain-key-value-v1",
    )


def _batch():
    input_ids = torch.tensor([[30, 2, 3, 0], [31, 4, 0, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    labels = input_ids.masked_fill(~attention_mask.bool(), -100)
    return input_ids, attention_mask, labels


def _vae_model(*, decoder_is_causal=False):
    decoder = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=32,
            hidden_size=12,
            intermediate_size=24,
            num_hidden_layers=1,
            num_attention_heads=3,
            num_key_value_heads=1,
            head_dim=4,
            max_position_embeddings=16,
            use_cache=False,
            tie_word_embeddings=True,
        )
    )
    return VariationalProfileEncoderDecoder(
        decoder=decoder,
        encoder_config=ProfileEncoderConfig(
            hidden_dim=8,
            depth=1,
            num_attention_heads=2,
            feedforward_dim=16,
            dropout=0.0,
            max_position_embeddings=8,
            decoder_is_causal=decoder_is_causal,
        ),
        projector_config=ProfileProjectorConfig(intermediate_dim=10),
        vae_config=ProfileVAEConfig(intermediate_dim=12),
        decoder_lora_config=DecoderLoRAConfig(),
        base_model_name_or_path="tiny-qwen",
        tokenizer_fingerprint="fingerprint",
        profile_serialization="plain-key-value-v1",
    )


def _modern_vae_model(*, qformer=False, pooling="mean"):
    decoder = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=32,
            hidden_size=12,
            intermediate_size=24,
            num_hidden_layers=1,
            num_attention_heads=3,
            num_key_value_heads=1,
            head_dim=4,
            max_position_embeddings=16,
            use_cache=False,
            tie_word_embeddings=True,
        )
    )
    encoder_model = ModernBertModel(
        ModernBertConfig(
            vocab_size=64,
            hidden_size=768,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=12,
            max_position_embeddings=32,
            local_attention=8,
            layer_types=["full_attention", "sliding_attention"],
            classifier_pooling="mean",
            pad_token_id=0,
            cls_token_id=1,
            sep_token_id=2,
        )
    )
    kind = "modernbert_qformer" if qformer else "modernbert"
    return VariationalProfileEncoderDecoder(
        decoder=decoder,
        encoder_config=ProfileEncoderConfig(
            kind=kind,
            hidden_dim=768,
            depth=22,
            num_attention_heads=12,
            feedforward_dim=1152,
            dropout=0.0,
            max_position_embeddings=8192,
            pretrained=False,
            pooling="qformer" if qformer else pooling,
        ),
        projector_config=ProfileProjectorConfig(intermediate_dim=10),
        vae_config=ProfileVAEConfig(intermediate_dim=12),
        encoder_model=encoder_model,
        qformer_config=(
            ProfileQFormerConfig(num_query_tokens=4, intermediate_dim=768)
            if qformer
            else None
        ),
        decoder_lora_config=DecoderLoRAConfig(),
        base_model_name_or_path="tiny-qwen",
        tokenizer_fingerprint="fingerprint",
        profile_serialization="plain-key-value-v1",
    )


def test_profile_stack_shapes_loss_and_frozen_decoder_gradients():
    torch.manual_seed(13)
    model = _model().train()
    input_ids, attention_mask, labels = _batch()

    encoded = model.encode(input_ids, attention_mask)
    projected = model.project(encoded)
    decoded = model.decode(projected, attention_mask.sum(dim=1))
    outputs = model(input_ids, attention_mask, labels=labels)

    assert encoded.shape == (2, 1, 8)
    assert projected.shape == (2, 1, 12)
    assert decoded.logits.shape == (2, 4, 32)
    assert decoded.prediction_mask.tolist() == [[True, True, True], [True, True, False]]
    assert outputs.logits.shape == decoded.logits.shape
    assert torch.isfinite(outputs.logits).all()
    assert torch.isfinite(outputs.loss)
    assert model.decoder.training is False
    assert model.config.is_causal is False

    outputs.loss.backward()
    assert model.canvas_embedding.grad is not None
    assert all(parameter.grad is None for parameter in model.decoder.parameters())
    assert all(
        parameter.grad is not None
        for parameter in model.projector.parameters()
    )


@pytest.mark.parametrize("num_items_in_batch", [None, 5, torch.tensor(5.0)])
def test_profile_loss_matches_the_causal_lm_loss_it_replaces(num_items_in_batch):
    torch.manual_seed(29)
    model = _model().eval()
    input_ids, attention_mask, labels = _batch()

    outputs = model(
        input_ids,
        attention_mask,
        labels=labels,
        num_items_in_batch=num_items_in_batch,
    )

    packed_labels = torch.tensor([[30, 2, 3], [31, 4, -100]])
    expanded_labels = torch.cat(
        (packed_labels.new_full((2, 1), -100), packed_labels),
        dim=1,
    )
    expected = model.decoder.loss_function(
        logits=outputs.logits,
        labels=expanded_labels,
        vocab_size=outputs.logits.shape[-1],
        num_items_in_batch=num_items_in_batch,
    )

    torch.testing.assert_close(outputs.loss, expected)
    # The per-token view is the same cross entropy before reduction.
    supervised = packed_labels.ne(-100)
    token_nll = outputs.reconstruction_token_nll
    assert token_nll.shape == packed_labels.shape
    assert not token_nll.requires_grad
    assert bool(token_nll[~supervised].eq(0.0).all())
    denominator = 5 if num_items_in_batch is not None else int(supervised.sum())
    torch.testing.assert_close(
        token_nll.sum() / denominator,
        outputs.loss.detach(),
    )
    assert "reconstruction_token_nll" in model.config.keys_to_ignore_at_inference


def test_profile_stack_accepts_independent_encoder_inputs():
    model = _model().eval()
    input_ids, attention_mask, labels = _batch()
    encoder_ids = torch.tensor([[1, 2], [3, 4]])
    encoder_mask = torch.ones_like(encoder_ids)

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        encoder_input_ids=encoder_ids,
        encoder_attention_mask=encoder_mask,
        labels=labels,
    )

    assert outputs.logits.shape == (2, 4, 32)
    assert torch.isfinite(outputs.loss)


def test_profile_adapter_is_fp32_while_frozen_decoder_remains_bf16():
    torch.manual_seed(14)
    model = _model(decoder_dtype=torch.bfloat16).train()
    input_ids, attention_mask, labels = _batch()

    assert {
        parameter.dtype
        for parameter in model.decoder.parameters()
        if parameter.is_floating_point()
    } == {torch.bfloat16}
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    assert trainable
    assert all(parameter.dtype is torch.float32 for parameter in trainable)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        encoded = model.encode(input_ids, attention_mask)
        projected = model.project(encoded)
        outputs = model(input_ids, attention_mask, labels=labels)
    assert encoded.dtype is torch.float32
    assert projected.dtype is torch.float32
    assert outputs.logits.dtype is torch.bfloat16

    outputs.loss.backward()
    assert all(
        parameter.grad is not None and parameter.grad.dtype is torch.float32
        for parameter in trainable
    )


@pytest.mark.parametrize("decoder_is_causal", [False, True])
def test_profile_decoder_configures_qwen_attention_mode(decoder_is_causal):
    torch.manual_seed(15)
    model = _model(decoder_is_causal=decoder_is_causal).eval()
    backbone = model.decoder.get_decoder()
    inputs = torch.randn(1, 4, model.embedding_dim)
    changed_inputs = inputs.clone()
    changed_inputs[:, -1].add_(10.0)
    attention_mask = torch.ones(1, 4, dtype=torch.bool)
    position_ids = torch.arange(4).unsqueeze(0)

    with torch.no_grad():
        original = backbone(
            inputs_embeds=inputs,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
        ).last_hidden_state
        changed = backbone(
            inputs_embeds=changed_inputs,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
        ).last_hidden_state

    assert model.config.is_causal is decoder_is_causal
    assert all(
        module.is_causal is decoder_is_causal
        for module in model.decoder.modules()
        if hasattr(module, "is_causal")
    )
    if decoder_is_causal:
        torch.testing.assert_close(original[:, :-1], changed[:, :-1])
    else:
        assert not torch.allclose(original[:, :-1], changed[:, :-1])


def test_profile_stack_is_invariant_to_padding_side():
    torch.manual_seed(17)
    model = _model().eval()
    right_ids = torch.tensor([[30, 2, 3, 0, 0]])
    right_mask = torch.tensor([[1, 1, 1, 0, 0]])
    left_ids = torch.tensor([[0, 0, 30, 2, 3]])
    left_mask = torch.tensor([[0, 0, 1, 1, 1]])

    with torch.no_grad():
        right = model(right_ids, right_mask).logits
        left = model(left_ids, left_mask).logits

    torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-6)


def test_profile_logits_use_only_the_frozen_decoder_output_rows():
    torch.manual_seed(19)
    model = _model().eval()
    hidden = torch.randn(2, 3, model.embedding_dim)
    output_layer = model.get_output_embeddings()
    frozen_logits = F.linear(hidden, output_layer.weight.detach())

    logits = model._dense_logits(hidden)

    torch.testing.assert_close(logits, frozen_logits)


def test_profile_adapter_checkpoint_round_trip_and_identity(tmp_path):
    torch.manual_seed(23)
    source = _model()
    with torch.no_grad():
        source.canvas_embedding.add_(2.0)
    checkpoint = save_model_checkpoint(source, tmp_path)
    payload = torch.load(checkpoint, weights_only=True)

    assert payload["metadata"]["checkpoint_type"] == (
        "profile_encoder_decoder_adapter"
    )
    assert payload["metadata"]["base_model_name_or_path"] == "tiny-qwen"
    assert payload["metadata"]["decoder_is_causal"] is False
    assert payload["metadata"]["format_version"] == 5
    assert payload["metadata"]["profile_serialization"] == "plain-key-value-v1"
    assert payload["metadata"]["trainable_dtype"] == "float32"
    assert payload["metadata"]["encoder_kind"] == "scratch"
    assert payload["metadata"]["qwen_attention_mode"] == "bidirectional"
    assert payload["metadata"]["component_hashes"]
    assert payload["state_dict"]
    assert not any(key.startswith("decoder.") for key in payload["state_dict"])

    torch.manual_seed(29)
    restored = _model()
    load_model_checkpoint(restored, checkpoint)
    for name, value in source.checkpoint_state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value)

    restored.base_model_name_or_path = "different-qwen"
    with pytest.raises(ValueError, match="metadata does not match"):
        load_model_checkpoint(restored, checkpoint)


def test_profile_adapter_checkpoint_requires_matching_decoder_attention(tmp_path):
    checkpoint = save_model_checkpoint(
        _model(decoder_is_causal=True),
        tmp_path,
    )

    with pytest.raises(ValueError, match="decoder_is_causal"):
        load_model_checkpoint(_model(decoder_is_causal=False), checkpoint)


def test_marker_based_profile_adapter_checkpoint_is_rejected(tmp_path):
    checkpoint = save_model_checkpoint(_model(), tmp_path)
    payload = torch.load(checkpoint, weights_only=True)
    payload["metadata"]["format_version"] = 1
    del payload["metadata"]["profile_serialization"]
    payload["metadata"]["profile_token_mapping"] = {"[A]": 30}
    torch.save(payload, checkpoint)

    with pytest.raises(ValueError, match="Unsupported profile adapter"):
        load_model_checkpoint(_model(), checkpoint)


def test_legacy_v3_profile_adapter_remains_loadable(tmp_path):
    source = _model()
    checkpoint = save_model_checkpoint(source, tmp_path)
    payload = torch.load(checkpoint, weights_only=True)
    payload["metadata"] = {
        key: payload["metadata"][key]
        for key in (
            "checkpoint_type",
            "base_model_name_or_path",
            "tokenizer_fingerprint",
            "profile_serialization",
            "trainable_dtype",
            "decoder_is_causal",
        )
    }
    payload["metadata"]["format_version"] = 3
    torch.save(payload, checkpoint)

    restored = _model()
    load_model_checkpoint(restored, checkpoint)
    for name, value in source.checkpoint_state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value)


def test_v4_component_hash_tampering_is_rejected(tmp_path):
    checkpoint = save_model_checkpoint(_model(), tmp_path)
    payload = torch.load(checkpoint, weights_only=True)
    payload["state_dict"]["canvas_embedding"].add_(1.0)
    torch.save(payload, checkpoint)

    with pytest.raises(ValueError, match="component hashes"):
        load_model_checkpoint(_model(), checkpoint)


def test_selective_warm_start_allows_attention_change_and_omits_lora(tmp_path):
    source = _model(decoder_is_causal=True)
    with torch.no_grad():
        source.canvas_embedding.add_(3.0)
    checkpoint = save_model_checkpoint(source, tmp_path)
    destination = _model(decoder_is_causal=False, lora_rank=8)
    lora_before = {
        name: value.detach().clone()
        for name, value in destination.named_parameters()
        if name.endswith(".lora_A") or name.endswith(".lora_B")
    }

    ancestry = warm_start_model_checkpoint(destination, checkpoint)

    assert ancestry["source_attention_mode"] == "causal"
    assert ancestry["lora_transferred"] is False
    for name, value in source.checkpoint_state_dict().items():
        if name.startswith(("encoder.", "projector.")) or name == "canvas_embedding":
            torch.testing.assert_close(destination.state_dict()[name], value)
    for name, value in lora_before.items():
        torch.testing.assert_close(dict(destination.named_parameters())[name], value)


def test_profile_optimizer_uses_explicit_component_groups():
    trainer = object.__new__(ProfileEncodingTrainer)
    trainer.model = _model(lora_rank=8)
    trainer.optimizer = None
    trainer.args = SimpleNamespace(
        encoder_learning_rate=5e-5,
        projector_learning_rate=1e-3,
        decoder_lora_learning_rate=3e-4,
        encoder_weight_decay=0.01,
        decoder_lora_weight_decay=0.01,
        learning_rate=1e-3,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
    )

    optimizer = ProfileEncodingTrainer.create_optimizer(trainer)

    assert [group["name"] for group in optimizer.param_groups] == [
        "encoder",
        "projector_canvas",
        "decoder_lora",
    ]
    assert [group["lr"] for group in optimizer.param_groups] == [5e-5, 1e-3, 3e-4]
    assert [group["weight_decay"] for group in optimizer.param_groups] == [
        0.01,
        0.0,
        0.01,
    ]


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"output_lengths": [0]}, "positive"),
        ({"output_lengths": [16]}, "exceeds"),
    ],
)
def test_profile_decode_rejects_invalid_lengths(kwargs, error):
    model = _model()
    projected = torch.zeros(1, 1, model.embedding_dim)
    with pytest.raises(ValueError, match=error):
        model.decode(projected, **kwargs)


def test_profile_decoder_prepends_multiple_slots_and_aligns_targets():
    model = _model().eval()
    projected = torch.randn(2, 4, model.embedding_dim)
    lengths = torch.tensor([3, 2])

    decoded = model.decode(projected, lengths)

    assert decoded.logits.shape == (2, 7, 32)
    assert decoded.prefix_length == 4
    assert decoded.target_logits.shape == (2, 3, 32)
    torch.testing.assert_close(decoded.target_logits, decoded.logits[:, 3:6])


def test_vae_heads_initialize_to_identity_mean_and_small_std():
    torch.manual_seed(101)
    model = _vae_model().eval()
    input_ids, attention_mask, _ = _batch()

    encoded = model.encode(input_ids, attention_mask)
    posterior = model.encode_posterior(input_ids, attention_mask)

    torch.testing.assert_close(posterior.mean, encoded, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        posterior.log_variance,
        torch.full_like(encoded, -10.0),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        posterior.standard_deviation,
        torch.full_like(encoded, torch.exp(torch.tensor(-5.0))),
    )
    torch.testing.assert_close(posterior.latent, posterior.mean)


def test_vae_training_samples_and_evaluation_uses_mean():
    torch.manual_seed(103)
    model = _vae_model()
    input_ids, attention_mask, _ = _batch()

    model.train()
    first = model.encode_posterior(input_ids, attention_mask)
    second = model.encode_posterior(input_ids, attention_mask)
    assert not torch.equal(first.latent, second.latent)

    model.eval()
    mean_first = model.encode_posterior(input_ids, attention_mask)
    mean_second = model.encode_posterior(input_ids, attention_mask)
    torch.testing.assert_close(mean_first.latent, mean_first.mean)
    torch.testing.assert_close(mean_first.latent, mean_second.latent)


def test_vae_loss_is_token_summed_negative_elbo():
    torch.manual_seed(107)
    model = _vae_model().train()
    input_ids, attention_mask, labels = _batch()
    epsilon = torch.zeros(2, 1, 8)

    outputs = model(
        input_ids,
        attention_mask,
        labels=labels,
        epsilon=epsilon,
        kl_beta=0.25,
    )

    packed_labels = torch.tensor([[30, 2, 3], [31, 4, -100]])
    safe_labels = packed_labels.masked_fill(packed_labels.eq(-100), 0)
    token_nll = F.cross_entropy(
        outputs.logits[:, :-1].float().reshape(-1, 32),
        safe_labels.reshape(-1),
        reduction="none",
    ).reshape_as(packed_labels)
    token_nll *= packed_labels.ne(-100)
    expected_reconstruction = token_nll.sum(dim=1).mean()

    torch.testing.assert_close(outputs.reconstruction_loss, expected_reconstruction)
    # Reporting splits the reconstruction term per target token.
    torch.testing.assert_close(outputs.reconstruction_token_nll, token_nll)
    assert not outputs.reconstruction_token_nll.requires_grad
    assert "reconstruction_token_nll" in model.config.keys_to_ignore_at_inference
    torch.testing.assert_close(
        outputs.negative_elbo,
        expected_reconstruction + outputs.kl_loss,
    )
    torch.testing.assert_close(
        outputs.loss,
        expected_reconstruction + 0.25 * outputs.kl_loss,
    )
    assert outputs.posterior_mean.shape == (2, 1, 8)
    assert outputs.posterior_log_variance.shape == (2, 1, 8)
    assert torch.isfinite(outputs.posterior_mean).all()
    assert torch.isfinite(outputs.posterior_log_variance).all()
    assert {
        "posterior_mean",
        "posterior_log_variance",
    }.issubset(model.config.keys_to_ignore_at_inference)
    outputs.loss.backward()
    assert all(parameter.grad is not None for parameter in model.posterior.parameters())
    assert all(parameter.grad is None for parameter in model.decoder.parameters())


def test_vae_default_beta_weights_loss_and_preserves_unweighted_elbo():
    model = _vae_model().eval()
    input_ids, attention_mask, labels = _batch()

    outputs = model(input_ids, attention_mask, labels=labels)

    assert outputs.kl_beta.item() == pytest.approx(0.001)
    torch.testing.assert_close(
        outputs.loss,
        outputs.reconstruction_loss + 0.001 * outputs.kl_loss,
    )
    torch.testing.assert_close(
        outputs.negative_elbo,
        outputs.reconstruction_loss + outputs.kl_loss,
    )


def test_vae_checkpoint_and_deterministic_warm_start(tmp_path):
    torch.manual_seed(113)
    vae = _vae_model()
    with torch.no_grad():
        vae.posterior.mean_projector[-1].bias.add_(0.5)
    checkpoint = save_model_checkpoint(vae, tmp_path / "vae")
    payload = torch.load(checkpoint, weights_only=True)
    restored = _vae_model()
    load_model_checkpoint(restored, checkpoint)

    assert payload["metadata"]["checkpoint_type"] == (
        "variational_profile_encoder_decoder_adapter"
    )
    assert "posterior" in payload["metadata"]["component_hashes"]
    for name, value in vae.checkpoint_state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value)

    deterministic = _model()
    deterministic_checkpoint = save_model_checkpoint(
        deterministic,
        tmp_path / "deterministic",
    )
    destination = _vae_model()
    posterior_before = {
        name: value.detach().clone()
        for name, value in destination.posterior.state_dict().items()
    }
    ancestry = warm_start_variational_model_checkpoint(
        destination,
        deterministic_checkpoint,
    )

    assert ancestry["posterior_initialized_fresh"] is True
    for name, value in posterior_before.items():
        torch.testing.assert_close(destination.posterior.state_dict()[name], value)
    with pytest.raises(ValueError, match="topology does not match"):
        warm_start_variational_model_checkpoint(
            _vae_model(decoder_is_causal=True),
            deterministic_checkpoint,
        )


def test_qformer_vae_selectively_warm_starts_from_one_slot_vae(tmp_path):
    torch.manual_seed(127)
    source = _modern_vae_model(qformer=False)
    checkpoint = save_model_checkpoint(source, tmp_path / "source")
    destination = _modern_vae_model(qformer=True)
    fresh_qformer = {
        name: value.detach().clone()
        for name, value in destination.encoder.qformer.state_dict().items()
    }

    ancestry = warm_start_variational_model_checkpoint(destination, checkpoint)

    assert ancestry["operation"] == "variational_to_qformer_warm_start"
    assert ancestry["qformer_initialized_fresh"] is True
    assert destination.output_slots == 4
    for name, value in fresh_qformer.items():
        torch.testing.assert_close(destination.encoder.qformer.state_dict()[name], value)
    source_state = source.state_dict()
    destination_state = destination.state_dict()
    for name in destination.checkpoint_state_dict():
        if name.startswith("encoder.model.") or name.startswith(
            ("posterior.", "projector.")
        ) or name == "canvas_embedding":
            torch.testing.assert_close(destination_state[name], source_state[name])


def test_vae_optimizer_uses_a_dedicated_posterior_group():
    trainer = object.__new__(ProfileEncodingTrainer)
    trainer.model = _vae_model()
    trainer.optimizer = None
    trainer.args = SimpleNamespace(
        encoder_learning_rate=5e-5,
        posterior_learning_rate=1e-4,
        projector_learning_rate=1e-3,
        decoder_lora_learning_rate=3e-4,
        encoder_weight_decay=0.01,
        posterior_weight_decay=0.01,
        decoder_lora_weight_decay=0.01,
        learning_rate=1e-3,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
    )

    optimizer = ProfileEncodingTrainer.create_optimizer(trainer)

    assert [group["name"] for group in optimizer.param_groups] == [
        "encoder",
        "posterior",
        "projector_canvas",
    ]
    assert [group["lr"] for group in optimizer.param_groups] == [
        5e-5,
        1e-4,
        1e-3,
    ]


def test_profile_optimizer_uses_a_dedicated_qformer_group():
    trainer = object.__new__(ProfileEncodingTrainer)
    trainer.model = _modern_vae_model(qformer=True)
    trainer.optimizer = None
    trainer.args = SimpleNamespace(
        encoder_learning_rate=5e-5,
        qformer_learning_rate=1e-3,
        posterior_learning_rate=1e-4,
        projector_learning_rate=1e-3,
        decoder_lora_learning_rate=3e-4,
        encoder_weight_decay=0.01,
        qformer_weight_decay=0.02,
        posterior_weight_decay=0.01,
        decoder_lora_weight_decay=0.01,
        learning_rate=1e-3,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
    )

    optimizer = ProfileEncodingTrainer.create_optimizer(trainer)

    assert [group["name"] for group in optimizer.param_groups] == [
        "encoder",
        "qformer",
        "posterior",
        "projector_canvas",
    ]
    assert [group["lr"] for group in optimizer.param_groups] == [
        5e-5,
        1e-3,
        1e-4,
        1e-3,
    ]
    assert [group["weight_decay"] for group in optimizer.param_groups] == [
        0.01,
        0.02,
        0.01,
        0.0,
    ]

    all_params = dict(trainer.model.named_parameters())
    qformer_names = {
        name for name in all_params if name.startswith("encoder.qformer.")
    }
    encoder_group = next(
        group for group in optimizer.param_groups if group["name"] == "encoder"
    )
    qformer_group = next(
        group for group in optimizer.param_groups if group["name"] == "qformer"
    )
    assert len(qformer_group["params"]) == len(qformer_names)
    encoder_param_ids = {id(p) for p in encoder_group["params"]}
    assert all(id(p) not in encoder_param_ids for p in qformer_group["params"])
