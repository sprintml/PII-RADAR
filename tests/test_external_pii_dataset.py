"""Guard rails for the shared external-PII evaluation dataset base.

`evaluate_configured_regen` reads some dataset metadata with a *filtering* loop
(`if value not in (None, [], ())`) and the conditioning keys with a *defaulting*
`getattr`. Hoisting either conditioning attribute, or `source_record_count`,
into `ExternalPIIEvalDataset` would therefore silently rewrite the frozen
Privasis metrics JSON. These tests pin that.
"""

import pytest

from src.edit_regen.data.contracts import PROFILE_KEYS, PROFILE_SERIALIZATION
from src.edit_regen.data.external_pii import ExternalPIIEvalDataset
from src.edit_regen.data.pii_masking import AI4PrivacyEvalDataset
from src.edit_regen.data.pii_positions import (
    PII_KEYS,
    token_positions_for_pii_spans,
    token_positions_for_spans,
)
from src.edit_regen.data.profiles.evaluation import PrivasisEvalDataset
from src.edit_regen.data.spy import SPYEvalDataset

_SUBCLASSES = (AI4PrivacyEvalDataset, PrivasisEvalDataset, SPYEvalDataset)


@pytest.mark.parametrize("dataset_class", _SUBCLASSES)
def test_every_external_pii_dataset_shares_the_base(dataset_class):
    assert issubclass(dataset_class, ExternalPIIEvalDataset)
    # The base owns tokenization, alignment, profile encoding and __getitem__.
    for name in ("_tokenize", "_encode_profile_text", "__getitem__"):
        assert getattr(dataset_class, name) is getattr(ExternalPIIEvalDataset, name)
    # Only record resolution is per-dataset.
    assert dataset_class._resolve_record is not ExternalPIIEvalDataset._resolve_record


def test_the_base_does_not_shadow_the_privasis_metadata_defaults():
    """The Privasis metrics JSON relies on `getattr` falling back."""
    assert not hasattr(ExternalPIIEvalDataset, "conditioning_profile_fields")
    assert not hasattr(ExternalPIIEvalDataset, "pii_types")
    assert not hasattr(ExternalPIIEvalDataset, "source_record_count")
    assert not hasattr(PrivasisEvalDataset, "conditioning_profile_fields")
    assert not hasattr(PrivasisEvalDataset, "pii_types")
    assert not hasattr(PrivasisEvalDataset, "source_record_count")
    # Privasis reported `plain-key-value-v1` from the caller's default before the
    # refactor; declaring it on the base means it must now be set explicitly.
    assert (
        PrivasisEvalDataset.conditioning_profile_serialization
        == PROFILE_SERIALIZATION
    )
    assert getattr(PrivasisEvalDataset, "annotation_source", None) is None
    assert (
        list(getattr(PrivasisEvalDataset, "conditioning_profile_fields", PROFILE_KEYS))
        == list(PROFILE_KEYS)
    )


@pytest.mark.parametrize("dataset_class", _SUBCLASSES)
def test_same_value_targets_is_advertised(dataset_class):
    """Detection corpora target their own source tokens; the manifest says so."""
    assert dataset_class.same_value_targets is True


def test_privasis_keeps_unmatched_attributes_as_empty_position_lists():
    assert PrivasisEvalDataset.require_tokenized_pii is False
    assert AI4PrivacyEvalDataset.require_tokenized_pii is True
    assert SPYEvalDataset.require_tokenized_pii is True


def test_generic_span_alignment_matches_the_synthetic_helper():
    offsets = [(0, 4), (4, 8), (8, 12), (12, 16)]
    spans = {"name": [(5, 9)], "email": [(0, 2)]}
    generic = token_positions_for_spans(offsets, spans)
    assert generic == {"name": [1, 2], "email": [0]}
    # A key with no span survives as an empty list rather than disappearing.
    assert token_positions_for_spans(offsets, {"name": []}) == {"name": []}
    # The synthetic wrapper still projects onto the fixed PII_KEYS vocabulary.
    projected = token_positions_for_pii_spans(offsets, spans)
    assert set(projected) == set(PII_KEYS)
    assert projected["name"] == [1, 2]
