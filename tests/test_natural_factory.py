"""Route the variable-length replacement contract; refuse aligned CE on it.

The natural-document caches keep detection labels and replacement targets in
separate columns. Feeding them to an aligned trainer would silently supervise
source tokens, so the mismatch raises in both directions.
"""

from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from torch.utils.data import ConcatDataset
from transformers import PreTrainedTokenizerFast

from src.edit_regen.data import factory
from src.edit_regen.data.collator import ReplacementRegenDataCollator


class _PairedRows:
    requires_variable_length_objective = True

    def __init__(self, required_slots=39):
        self.required_slots = required_slots
        self.sequence_lengths = (10, 20)
        self.validated = []

    def __len__(self):
        return 2

    def validate_canvas_capacity(self, canvas_slots, objective):
        self.validated.append((canvas_slots, objective))
        required = self.required_slots + (objective == "ce")
        if required > canvas_slots:
            raise RuntimeError(
                f"needs up to {required} {objective} slots; configured {canvas_slots}"
            )

    def expanded_sequence_lengths(self, canvas_slots):
        return tuple(length + canvas_slots for length in self.sequence_lengths)


class _AlignedRows:
    def __len__(self):
        return 1


def _tokenizer():
    backend = Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1, "a": 2}))
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]"
    )


def _install(monkeypatch, dataset):
    monkeypatch.setattr(
        factory, "build_dataset", lambda *args, **kwargs: ConcatDataset([dataset])
    )


def test_aligned_factory_rejects_variable_length_target_contract(monkeypatch):
    _install(monkeypatch, _PairedRows())
    with pytest.raises(ValueError, match="variable-length replacement targets"):
        factory.build_data_bundle(
            SimpleNamespace(), tokenizer=object(), mode=factory.DataMode.REGEN
        )


def test_replacement_mode_requires_the_variable_length_contract(monkeypatch):
    _install(monkeypatch, _AlignedRows())
    with pytest.raises(ValueError, match="natural_500k"):
        factory.build_data_bundle(
            SimpleNamespace(),
            tokenizer=object(),
            mode=factory.DataMode.REPLACEMENT_REGEN,
            encoder_tokenizer=object(),
            replacement_objective="ctc",
        )


def test_replacement_mode_requires_a_configured_objective(monkeypatch):
    _install(monkeypatch, _PairedRows())
    with pytest.raises(ValueError, match="replacement_objective"):
        factory.build_data_bundle(
            SimpleNamespace(),
            tokenizer=object(),
            mode=factory.DataMode.REPLACEMENT_REGEN,
            encoder_tokenizer=object(),
        )


def test_replacement_mode_checks_capacity_and_regroups_on_the_canvas_length(
    monkeypatch,
):
    rows = _PairedRows()
    _install(monkeypatch, rows)
    tokenizer = _tokenizer()
    bundle = factory.build_data_bundle(
        SimpleNamespace(),
        tokenizer=tokenizer,
        mode=factory.DataMode.REPLACEMENT_REGEN,
        encoder_tokenizer=tokenizer,
        replacement_objective="ce",
        replacement_canvas_slots=64,
    )
    assert isinstance(bundle.collator, ReplacementRegenDataCollator)
    assert rows.validated == [(64, "ce")]
    # The sampler must bin on the longer second pass, not the source length.
    assert rows.sequence_lengths == (74, 84)


@pytest.mark.parametrize("objective, slots", [("ctc", 32), ("ce", 39)])
def test_insufficient_canvas_capacity_raises_rather_than_dropping_rows(
    monkeypatch, objective, slots
):
    _install(monkeypatch, _PairedRows())
    with pytest.raises(RuntimeError, match="configured"):
        factory.build_data_bundle(
            SimpleNamespace(),
            tokenizer=object(),
            mode=factory.DataMode.REPLACEMENT_REGEN,
            encoder_tokenizer=object(),
            replacement_objective=objective,
            replacement_canvas_slots=slots,
        )
