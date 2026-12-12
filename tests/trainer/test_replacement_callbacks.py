"""The in-loop replacement validation: cadence, thresholds and the gold-span diagnostics."""

from types import SimpleNamespace

import pytest
import torch

from src.edit_regen.models.objectives import read_left_to_right
from src.edit_regen.trainer.replacement_callbacks import (
    ReplacementValidationCallback,
    evaluate_gold_span_replacement,
    ip_replacement_diagnostic,
)
from tests.support.regen import constant_collator, text_batch, text_profile_model


def validation_callback(every=100, samples=512, paired_dataset=object()):
    return ReplacementValidationCallback(
        SimpleNamespace(), paired_dataset=paired_dataset, every=every, samples=samples
    )


def gold_span_diagnostic(model, batch):
    return evaluate_gold_span_replacement(
        model=model, dataset=[None, None], collator=constant_collator(batch), device="cpu",
        num_samples=2, batch_size=2,
    )


@pytest.mark.parametrize("setting", [dict(every=0), dict(samples=0)])
def test_callback_rejects_impossible_cadence(setting):
    with pytest.raises(ValueError, match="positive"):
        validation_callback(**setting)


def test_the_first_validation_runs_before_any_update_and_then_on_the_cadence():
    callback = validation_callback(every=100, samples=8, paired_dataset=None)
    steps = []

    def validate(args, state):
        steps.append(state.global_step)
        return {"best_f1": 0.0, "bad_gate_count": 0, "bad_replacement_count": 0,
                "last_health": None, "quality_warnings": []}

    callback._validate = validate
    args, control = SimpleNamespace(device="cpu"), SimpleNamespace()
    for step in (0, 1, 2, 100, 150, 200):
        state = SimpleNamespace(global_step=step)
        if step == 0:
            callback.on_train_begin(args, state, control)
        else:
            callback.on_step_end(args, state, control)
    callback.on_train_end(args, SimpleNamespace(global_step=230), control)
    assert steps == [0, 100, 200, 230]


def test_gold_span_diagnostic_measures_the_text_conditioned_document():
    """Gold spans resolve against the document mask, not the whole row."""
    torch.manual_seed(6)
    diagnostic = gold_span_diagnostic(text_profile_model(), text_batch())
    assert diagnostic["spans"] == 2 and diagnostic["target_tokens"] == 3
    # Both spans differ from their source, read at the document's columns.
    assert diagnostic["per_field"]["name"]["changed_spans"] == 1
    assert diagnostic["per_field"]["email"]["changed_spans"] == 1


def test_the_ip_diagnostic_is_the_ip_spans_token_error_rate_over_the_whole_set():
    """`IP_token_error_rate` reads the IP spans alone, and every row of the set."""
    torch.manual_seed(6)
    model = text_profile_model()
    batch = text_batch()
    batch["edit_spans"][1][0]["pii_type"] = "ip_address"

    ip = ip_replacement_diagnostic(
        model=model, dataset=[None, None], collator=constant_collator(batch),
        device="cpu", batch_size=2,
    )
    torch.manual_seed(6)
    full = gold_span_diagnostic(text_profile_model(), batch)
    tally = full["per_field"]["ip_address"]
    assert (ip["documents"], ip["spans"], ip["target_tokens"]) == (2, 1, 1)
    assert ip["edit_distance"] == tally["edit_distance"]
    assert ip["token_error_rate"] == pytest.approx(tally["edit_distance"] / 1)
    assert sum(t["edit_distance"] for t in full["per_field"].values()) == full["edit_distance"]
    # The same decode, per field, for every type the set edits.
    assert set(ip["per_field"]) == set(full["per_field"])
    assert ip["per_field"]["ip_address"]["token_error_rate"] == pytest.approx(
        ip["token_error_rate"]
    )


def test_the_gold_span_diagnostic_reads_and_names_the_left_to_right_objective():
    torch.manual_seed(6)
    model = text_profile_model(replacement_objective="left_to_right_ce")
    batch = text_batch()
    diagnostic = gold_span_diagnostic(model, batch)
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
