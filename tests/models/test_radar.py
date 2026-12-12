"""The PII-RADAR decoders on a real tiny Qwen3: attention modes, document layout, trainability."""

import pytest
import torch
from transformers import Qwen3ForCausalLM

from src.radar.models.radar import (
    NonConditionedQwen3RadarLM,
    RadarLMOutput,
)
from tests.support.radar import (
    COPY_TOKEN,
    FULL_DECODER_HEADS,
    LORAS_HEADS,
    SEPARATOR,
    TEXT_DOCUMENT,
    document_batch,
    model_inputs,
    non_conditioned_model,
    text_batch,
    text_profile_model,
)
from tests.support.qwen import small_qwen_config, tiny_qwen_config


def trainable_names(model):
    return {name for name, value in model.named_parameters() if value.requires_grad}


def assert_only_adapters_and_heads_train(model):
    trainable = trainable_names(model)
    assert trainable and all(
        name.endswith((".lora_A", ".lora_B")) or name.startswith(("copy_gate.", "frame_expand."))
        for name in trainable
    )


def assert_states_are_one_plain_decoder_pass(model, batch):
    """One state per token, off the bare decoder, with the cumsum-of-the-mask positions."""
    states = model.forward_backbone(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
    )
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
    return states


def test_radar_qwen_uses_bidirectional_attention_with_padding(tmp_path):
    """A future token must influence an earlier state in a padded batch."""
    torch.manual_seed(7)
    config = small_qwen_config(num_hidden_layers=1, tie_word_embeddings=True)
    causal_model = Qwen3ForCausalLM(config).eval()
    causal_model.save_pretrained(tmp_path)
    radar_model = NonConditionedQwen3RadarLM.from_pretrained(
        tmp_path, attn_implementation="sdpa"
    ).eval()
    radar_model.trainable_components = ("copy_gate",)
    radar_model.slot_token_id = 0

    first_input = torch.tensor([[0, 1, 2, 3, 4]])
    changed_future = torch.tensor([[0, 1, 2, 3, 5]])
    attention_mask = torch.tensor([[0, 1, 1, 1, 1]])

    with torch.no_grad():
        causal_first = causal_model.model(
            input_ids=first_input, attention_mask=attention_mask
        ).last_hidden_state
        causal_changed = causal_model.model(
            input_ids=changed_future, attention_mask=attention_mask
        ).last_hidden_state
        radar_first = radar_model.forward_backbone(
            input_ids=first_input, attention_mask=attention_mask
        )
        radar_changed = radar_model.forward_backbone(
            input_ids=changed_future, attention_mask=attention_mask
        )

    # Position 1 cannot see position 4 in causal Qwen, but it must in PII-RADAR.
    torch.testing.assert_close(causal_first[:, 1], causal_changed[:, 1])
    assert not torch.allclose(radar_first[:, 1], radar_changed[:, 1])
    assert radar_model.config.is_causal is False
    assert all(
        module.is_causal is False
        for module in radar_model.modules()
        if hasattr(module, "is_causal")
    )


def test_radar_qwen_causal_mode_is_the_stock_mask_and_survives_left_padding(tmp_path):
    """The causal ablation: what the stock decoder computes, padding included.

    A left-padded row must read exactly what it reads unpadded, no later token
    may reach an earlier state, and the padding -- which under a causal mask
    attends to nothing at all -- must stay finite, since the losses' graph-
    connected zeros sum over every position.
    """
    torch.manual_seed(7)
    stock = Qwen3ForCausalLM(small_qwen_config(tie_word_embeddings=True)).eval()
    stock.save_pretrained(tmp_path)
    radar = NonConditionedQwen3RadarLM.from_pretrained(
        tmp_path, attn_implementation="sdpa"
    ).eval()
    radar._set_attention_mode("causal")
    assert radar.attention_mode == "causal" and radar.config.is_causal is True
    assert all(
        module.is_causal is True for module in radar.modules() if hasattr(module, "is_causal")
    )

    row = torch.tensor([[1, 2, 3, 4]])
    padded = torch.tensor([[0, 0, 1, 2, 3, 4], [0, 5, 6, 7, 8, 9]])
    mask = torch.tensor([[0, 0, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1]])
    changed = padded.clone()
    changed[0, -1] = 9
    with torch.no_grad():
        expected = stock.model(input_ids=row).last_hidden_state
        alone = radar.forward_backbone(input_ids=row, attention_mask=torch.ones_like(row))
        states = radar.forward_backbone(input_ids=padded, attention_mask=mask)
        moved = radar.forward_backbone(input_ids=changed, attention_mask=mask)
    torch.testing.assert_close(alone, expected)
    assert torch.isfinite(states).all()
    torch.testing.assert_close(states[0, 2:], expected[0], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(moved[0, 2:5], states[0, 2:5])
    assert not torch.allclose(moved[0, 5], states[0, 5])

    radar._set_attention_mode("bidirectional")
    with torch.no_grad():
        bidirectional = radar.forward_backbone(input_ids=padded, attention_mask=mask)
        bidirectional_moved = radar.forward_backbone(input_ids=changed, attention_mask=mask)
    assert not torch.allclose(bidirectional[0, 2], bidirectional_moved[0, 2])
    with pytest.raises(ValueError, match="attention_mode"):
        radar._set_attention_mode("sliding")


def test_real_backbone_reads_one_position_per_token():
    torch.manual_seed(5)
    model = NonConditionedQwen3RadarLM(tiny_qwen_config()).eval()
    model.trainable_components = ("copy_gate",)
    model.copy_token_id = COPY_TOKEN
    model._attach_frame_expansion(2, 0)

    story = torch.tensor([[0, 2, 3, 4]])
    mask = torch.tensor([[0, 1, 1, 1]])
    hidden = model.forward_backbone(input_ids=story, attention_mask=mask)
    # One state per source token, and each expands into upsample_factor frames.
    assert hidden.shape == (1, 4, 8)
    assert model.expand_frames(hidden[0, 1:3]).shape == (4, 8)

    outputs = model(
        input_ids=story,
        attention_mask=mask,
        labels=torch.tensor([[-100, COPY_TOKEN, 3, COPY_TOKEN]]),
        edit_spans=[[{"source_start": 1, "source_end": 2, "target_ids": [5, 6]}]],
    )
    assert isinstance(outputs, RadarLMOutput)
    assert outputs.target_tokens == 2
    assert torch.isfinite(outputs.token_loss)
    assert (model.upsample_factor, model.slot_token_id) == (2, 0)


def test_non_conditioned_radar_reads_the_document_alone():
    torch.manual_seed(2)
    model = non_conditioned_model()
    assert not hasattr(model, "encoder") and not hasattr(model, "projector")
    assert_only_adapters_and_heads_train(model)

    batch = document_batch()
    model.train()
    output = model(**batch)
    assert isinstance(output, RadarLMOutput)
    assert output.copy_logits.shape == batch["input_ids"].shape
    assert output.target_tokens == 2
    (output.copy_loss + output.edit_loss + output.token_loss).backward()
    assert model.frame_expand.weight.grad is not None
    assert model.copy_gate.weight.grad is not None

    model.eval()
    with torch.no_grad():
        states = assert_states_are_one_plain_decoder_pass(model, batch)
        # Left padding is invisible to the valid tokens.
        unpadded = model.forward_backbone(
            input_ids=batch["input_ids"][:, 1:], attention_mask=batch["attention_mask"][:, 1:]
        )
        torch.testing.assert_close(states[:, 1:], unpadded, rtol=1e-4, atol=1e-5)
        generation = model.generate(**model_inputs(batch))
    assert generation.edit_mask.shape == batch["input_ids"].shape
    assert len(generation.sequences) == 1


def test_text_conditioned_radar_reads_the_document_after_the_profile():
    torch.manual_seed(3)
    model = text_profile_model()
    assert model.profile_prefix is True
    assert model.profile_separator_id == SEPARATOR
    assert not hasattr(model, "encoder") and not hasattr(model, "projector")
    assert_only_adapters_and_heads_train(model)

    batch = text_batch()
    document = model.document_mask(batch["input_ids"], batch["attention_mask"])
    assert document.tolist() == TEXT_DOCUMENT

    model.train()
    output = model(**batch)
    assert isinstance(output, RadarLMOutput)
    assert output.copy_logits.shape == batch["input_ids"].shape
    assert output.target_tokens == 3
    # The gate confusion covers the document tokens only: 4 + 3.
    assert int(output.counts.sum()) == 7
    (output.copy_loss + output.edit_loss + output.token_loss).backward()
    assert model.frame_expand.weight.grad is not None
    assert model.copy_gate.weight.grad is not None

    model.eval()
    with torch.no_grad():
        # The whole row goes through the decoder once, one state per token.
        states = assert_states_are_one_plain_decoder_pass(model, batch)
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

        nothing = model.generate(**model_inputs(batch), copy_threshold=0.0)
        everything = model.generate(**model_inputs(batch), copy_threshold=1.0)
    # generate returns the document alone and never marks the profile.
    assert nothing.edit_mask.shape == batch["input_ids"].shape
    assert not nothing.edit_mask.any()
    assert nothing.sequences == [[2, 3, 6, 1], [3, 2, 1]]
    assert everything.edit_mask.tolist() == TEXT_DOCUMENT
    assert len(everything.sequences) == 2


def test_a_causal_text_conditioned_radar_still_scores_the_document_alone():
    torch.manual_seed(10)
    model = text_profile_model(attention_mode="causal")
    batch = text_batch()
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


@pytest.mark.parametrize("builder", [non_conditioned_model, text_profile_model])
@pytest.mark.parametrize(
    "components",
    [
        ("encoder", "loras", "frame_expand"),
        ("posterior", "loras", "copy_gate", "frame_expand"),
        ("fresh_loras", "copy_gate", "frame_expand"),
    ],
    ids=["encoder", "posterior", "fresh_loras"],
)
def test_radar_models_refuse_stack_components(builder, components):
    with pytest.raises(ValueError, match="Unknown trainable components"):
        builder(components)


def test_text_conditioned_radar_refuses_rows_without_a_profile():
    model = text_profile_model()
    batch = text_batch()
    without_separator = batch["input_ids"].clone()
    without_separator[without_separator == SEPARATOR] = 2
    with pytest.raises(ValueError, match="closed by EOS"):
        model.document_mask(without_separator, batch["attention_mask"])
    # A document-only row ends in EOS and has nothing after it: never scored silently.
    with pytest.raises(ValueError, match="no document after its EOS"):
        model.generate(input_ids=torch.tensor([[2, 3, 1]]))


@pytest.mark.parametrize(
    ("separator", "message"),
    [(0, "differ from PAD"), (32, "existing token")],
    ids=["pad", "out-of-vocabulary"],
)
def test_text_conditioned_radar_refuses_an_impossible_separator(separator, message):
    with pytest.raises(ValueError, match=message):
        text_profile_model(separator=separator)


def test_a_stack_free_radar_attaches_full_decoder_without_a_lora_group():
    """`full_decoder` injects no adapters, so the run carries no LoRA group:
    the preset names none and the attach must not demand one. Every other
    trainability selection does inject them and still does."""
    model = text_profile_model(FULL_DECODER_HEADS, lora_rank=None)
    assert model.decoder_lora_inventory is None
    assert model.checkpoint_metadata()["lora_topology"] is None
    assert model.checkpoint_metadata()["decoder_state"] == "merged_full"
    trainable = trainable_names(model)
    assert trainable and not any(name.endswith((".lora_A", ".lora_B")) for name in trainable)

    with pytest.raises(ValueError, match="decoder_lora configuration group"):
        non_conditioned_model(LORAS_HEADS, lora_rank=None)

