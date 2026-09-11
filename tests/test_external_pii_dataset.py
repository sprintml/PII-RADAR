"""Guard rails for the shared external-PII evaluation dataset base.

`evaluate_configured_regen` reads some dataset metadata with a *filtering* loop
(`if value not in (None, [], ())`) and the conditioning keys with a *defaulting*
`getattr`. Hoisting either conditioning attribute, or `source_record_count`,
into `ExternalPIIEvalDataset` would therefore silently rewrite the frozen
Privasis metrics JSON. These tests pin that.
"""

import pytest

from src.edit_regen.data.contracts import TEN_M_PROFILE_SCHEMA
from src.edit_regen.data.external_pii import ExternalPIIEvalDataset
from src.edit_regen.data.pii_masking import AI4PrivacyEvalDataset
from src.edit_regen.data.pii_positions import token_positions_for_spans
from src.edit_regen.data.profiles.evaluation import PrivasisEvalDataset
from src.edit_regen.data.spy import SPYEvalDataset

_SUBCLASSES = (AI4PrivacyEvalDataset, PrivasisEvalDataset, SPYEvalDataset)


@pytest.mark.parametrize("dataset_class", _SUBCLASSES)
def test_every_external_pii_dataset_shares_the_base(dataset_class):
    assert issubclass(dataset_class, ExternalPIIEvalDataset)
    # The base owns tokenization, alignment, profile encoding and __getitem__.
    for name in ("_tokenize", "_draw_profile", "__getitem__"):
        assert getattr(dataset_class, name) is getattr(ExternalPIIEvalDataset, name)
    # Only record resolution is per-dataset.
    assert dataset_class._resolve_record is not ExternalPIIEvalDataset._resolve_record


def test_the_base_does_not_shadow_the_privasis_metadata_defaults():
    """The Privasis metrics JSON relies on `getattr` falling back."""
    assert not hasattr(ExternalPIIEvalDataset, "pii_types")
    assert not hasattr(ExternalPIIEvalDataset, "source_record_count")
    assert not hasattr(PrivasisEvalDataset, "pii_types")
    assert not hasattr(PrivasisEvalDataset, "source_record_count")
    assert getattr(PrivasisEvalDataset, "annotation_source", None) is None
    # Every external corpus is conditioned on a drawn 10M profile, so all three
    # advertise that schema rather than each reporting its own.
    assert (
        PrivasisEvalDataset.conditioning_profile_serialization
        == TEN_M_PROFILE_SCHEMA.serialization
    )
    assert (
        PrivasisEvalDataset.conditioning_profile_fields == TEN_M_PROFILE_SCHEMA.keys
    )


@pytest.mark.parametrize("dataset_class", _SUBCLASSES)
def test_same_value_targets_is_advertised(dataset_class):
    """Detection corpora target their own source tokens; the manifest says so."""
    assert dataset_class.same_value_targets is True


@pytest.mark.parametrize("dataset_class", _SUBCLASSES)
def test_a_document_with_nothing_to_rewrite_is_an_evaluation_record(dataset_class):
    """No corpus drops the documents a false-positive rate is measured on."""
    assert dataset_class.require_tokenized_pii is False


@pytest.mark.parametrize("dataset_class", _SUBCLASSES)
def test_record_kind_reads_only_located_spans(dataset_class):
    """An attribute that never occurs literally leaves nothing to rewrite."""
    assert dataset_class.record_kind({}) == "no_pii"
    # Keys with empty position lists are annotations with no located span.
    assert dataset_class.record_kind({"GIVEN_NAME": [], "TIME": []}) == "no_pii"
    assert dataset_class.record_kind({"TIME": [(0, 4)]}) == "untargeted_only"
    assert dataset_class.record_kind(
        {"TIME": [(0, 4)], "GIVEN_NAME": [(5, 9)]}
    ) == "targeted"


def test_span_alignment_keeps_the_annotation_vocabulary():
    offsets = [(0, 4), (4, 8), (8, 12), (12, 16)]
    spans = {"name": [(5, 9)], "email": [(0, 2)]}
    assert token_positions_for_spans(offsets, spans) == {"name": [1, 2], "email": [0]}
    # A key with no span survives as an empty list rather than disappearing.
    assert token_positions_for_spans(offsets, {"name": []}) == {"name": []}
