"""Route the variable-length replacement contract; refuse it outside ReGen.

The natural-document caches keep detection labels and replacement targets in
separate columns and record the widest upsample factor any edit needs. Only
profile-conditioned ReGen consumes them, and it must upsample at least as much.
"""

from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from torch.utils.data import ConcatDataset
from transformers import PreTrainedTokenizerFast

from src.edit_regen.data import factory
from src.edit_regen.data.collator import ProfileConditionedRegenDataCollator


class _PairedRows:
    carries_edit_spans = True

    def __init__(self, required_factor=2):
        self.required_factor = required_factor
        self.sequence_lengths = (10, 20)
        self.validated = []

    def __len__(self):
        return 2

    def validate_upsample_factor(self, upsample_factor):
        self.validated.append(upsample_factor)
        if self.required_factor > upsample_factor:
            raise RuntimeError(
                f"needs upsample_factor >= {self.required_factor}; configured {upsample_factor}"
            )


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


def test_unconditioned_factory_rejects_variable_length_target_contract(monkeypatch):
    _install(monkeypatch, _PairedRows())
    with pytest.raises(ValueError, match="variable-length replacement targets"):
        factory.build_data_bundle(
            SimpleNamespace(), tokenizer=object(), mode=factory.DataMode.REGEN
        )


def test_conditioned_mode_checks_the_cache_against_the_model_factor(monkeypatch):
    rows = _PairedRows()
    _install(monkeypatch, rows)
    tokenizer = _tokenizer()
    bundle = factory.build_data_bundle(
        SimpleNamespace(),
        tokenizer=tokenizer,
        mode=factory.DataMode.PROFILE_CONDITIONED_REGEN,
        encoder_tokenizer=tokenizer,
        upsample_factor=2,
    )
    assert isinstance(bundle.collator, ProfileConditionedRegenDataCollator)
    assert rows.validated == [2]


def test_insufficient_upsample_factor_raises_rather_than_dropping_rows(monkeypatch):
    _install(monkeypatch, _PairedRows(required_factor=3))
    with pytest.raises(RuntimeError, match="configured 2"):
        factory.build_data_bundle(
            SimpleNamespace(),
            tokenizer=object(),
            mode=factory.DataMode.PROFILE_CONDITIONED_REGEN,
            encoder_tokenizer=object(),
            upsample_factor=2,
        )


def test_detection_benchmarks_need_no_capacity_check(monkeypatch):
    _install(monkeypatch, _AlignedRows())
    tokenizer = _tokenizer()
    bundle = factory.build_data_bundle(
        SimpleNamespace(),
        tokenizer=tokenizer,
        mode=factory.DataMode.PROFILE_CONDITIONED_REGEN,
        encoder_tokenizer=tokenizer,
        upsample_factor=2,
    )
    assert isinstance(bundle.collator, ProfileConditionedRegenDataCollator)


def test_conditioned_mode_without_an_encoder_tokenizer_is_the_non_conditioned_regen(monkeypatch):
    """The naive ReGen trains on the same paired caches; the bundle still checks
    the capacity bound and its collator emits no encoder keys."""
    rows = _PairedRows()
    _install(monkeypatch, rows)
    bundle = factory.build_data_bundle(
        SimpleNamespace(),
        tokenizer=_tokenizer(),
        mode=factory.DataMode.PROFILE_CONDITIONED_REGEN,
        upsample_factor=2,
    )
    assert isinstance(bundle.collator, ProfileConditionedRegenDataCollator)
    assert bundle.collator.encoder_tokenizer is None
    assert rows.validated == [2]
    batch = bundle.collator(
        [{"input_ids": [2], "labels": [2], "encoder_input_ids": [2], "edit_spans": []}]
    )
    assert set(batch) == {"input_ids", "attention_mask", "labels", "edit_spans"}
