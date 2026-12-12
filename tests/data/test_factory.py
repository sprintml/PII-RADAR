"""Task selection and the data bundle each mode builds (`data.factory`).

The natural-document caches keep detection labels and replacement targets in
separate columns and record the widest upsample factor any edit needs. Only
profile-conditioned ReGen consumes them, and it must upsample at least as much;
the unconditioned mode refuses the variable-length replacement contract.
"""

from types import SimpleNamespace

import pytest
from torch.utils.data import ConcatDataset

from src.edit_regen.data import factory
from src.edit_regen.data.collator import ProfileConditionedRegenDataCollator
from src.edit_regen.data.factory import DataBundle, DataMode, build_data_bundle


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


@pytest.fixture
def install_dataset(monkeypatch):
    """Make `build_dataset` return the given dataset wrapped as the factory expects."""

    def install(dataset):
        monkeypatch.setattr(
            factory, "build_dataset", lambda *args, **kwargs: ConcatDataset([dataset])
        )

    return install


def test_task_names_reject_duplicates_and_unknowns(monkeypatch):
    monkeypatch.setattr(factory, "TASKS", {"known": {}})
    with pytest.raises(ValueError, match="Duplicate"):
        factory.task_names(SimpleNamespace(tasks="known,known"))
    with pytest.raises(KeyError, match="missing"):
        factory.task_names(SimpleNamespace(tasks="missing"))


def test_data_mode_builds_an_explicit_bundle(monkeypatch, ab_tokenizer):
    sentinel = object()
    monkeypatch.setattr(
        "src.edit_regen.data.factory.build_dataset", lambda *args, **kwargs: sentinel
    )
    bundle = build_data_bundle(
        SimpleNamespace(tasks=["unused"]),
        ab_tokenizer,
        mode=DataMode.REGEN,
        catalog={},
    )
    assert isinstance(bundle, DataBundle)
    assert bundle.dataset is sentinel
    assert type(bundle.collator).__name__ == "RegenTextDocumentDataCollator"


def test_unconditioned_factory_rejects_variable_length_target_contract(install_dataset):
    install_dataset(_PairedRows())
    with pytest.raises(ValueError, match="variable-length replacement targets"):
        build_data_bundle(SimpleNamespace(), tokenizer=object(), mode=DataMode.REGEN)


def test_conditioned_mode_checks_the_cache_and_collates_labels_and_spans(
    install_dataset, ab_tokenizer
):
    """The bundle checks the capacity bound and its collator emits exactly the
    model inputs plus the ragged spans."""
    rows = _PairedRows()
    install_dataset(rows)
    bundle = build_data_bundle(
        SimpleNamespace(),
        tokenizer=ab_tokenizer,
        mode=DataMode.PROFILE_CONDITIONED_REGEN,
        upsample_factor=2,
    )
    assert isinstance(bundle.collator, ProfileConditionedRegenDataCollator)
    assert rows.validated == [2]
    batch = bundle.collator([{"input_ids": [2], "labels": [2], "edit_spans": []}])
    assert set(batch) == {"input_ids", "attention_mask", "labels", "edit_spans"}


def test_insufficient_upsample_factor_raises_rather_than_dropping_rows(install_dataset):
    install_dataset(_PairedRows(required_factor=3))
    with pytest.raises(RuntimeError, match="configured 2"):
        build_data_bundle(
            SimpleNamespace(),
            tokenizer=object(),
            mode=DataMode.PROFILE_CONDITIONED_REGEN,
            upsample_factor=2,
        )


def test_detection_benchmarks_need_no_capacity_check(install_dataset, ab_tokenizer):
    install_dataset(_AlignedRows())
    bundle = build_data_bundle(
        SimpleNamespace(),
        tokenizer=ab_tokenizer,
        mode=DataMode.PROFILE_CONDITIONED_REGEN,
        upsample_factor=2,
    )
    assert isinstance(bundle.collator, ProfileConditionedRegenDataCollator)
