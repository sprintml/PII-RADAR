"""Guard rails for the shared external-PII evaluation dataset base.

The detection phases record dataset provenance with a `hasattr` loop over a
fixed field list, so an attribute the base class declares appears in every
corpus's metrics JSON whether or not the corpus has a value for it. Hoisting
`source_record_count` into `ExternalPIIEvalDataset` would therefore silently
rewrite the Privasis metrics JSON. These tests pin that.
"""

from pathlib import Path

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
    """The Privasis metrics JSON relies on the base declaring no value."""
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
def test_a_document_with_nothing_to_rewrite_is_an_evaluation_record(dataset_class):
    """No corpus drops the documents a false-positive rate is measured on."""
    assert dataset_class.require_tokenized_pii is False


@pytest.mark.parametrize("dataset_class", _SUBCLASSES)
def test_record_kind_reads_only_located_spans(dataset_class):
    """An attribute that never occurs literally leaves nothing to rewrite."""
    dataset = object.__new__(dataset_class)
    assert dataset.record_kind({}) == "no_pii"
    # Keys with empty position lists are annotations with no located span.
    assert dataset.record_kind({"GIVEN_NAME": [], "TIME": []}) == "no_pii"
    assert dataset.record_kind({"TIME": [(0, 4)]}) == "untargeted_only"
    assert dataset.record_kind(
        {"TIME": [(0, 4)], "GIVEN_NAME": [(5, 9)]}
    ) == "targeted"


@pytest.mark.parametrize("dataset_class", _SUBCLASSES)
def test_the_runs_mixture_decides_what_is_an_edit(dataset_class):
    """A benchmaxx run's own edits are targeted, never off-target."""
    dataset = object.__new__(dataset_class)
    assert dataset.mixture == "v7"
    for pii_type in ("USERNAME", "URL", "OCCUPATION", "EMPLOYER", "GENERIC_ID",
                     "ACCOUNT_NUMBER", "IBAN"):
        assert dataset.targeted_field(pii_type) is None
    assert dataset.record_kind({"USERNAME": [(0, 4)]}) == "untargeted_only"
    dataset.mixture = "benchmaxx"
    assert dataset.targeted_field("USERNAME") == "username"
    assert dataset.targeted_field("IBAN") == dataset.targeted_field("ACCOUNT_NUMBER") == "iban"
    assert dataset.targeted_field("ORGANIZATION") is None
    assert dataset.record_kind({"USERNAME": [(0, 4)]}) == "targeted"


def test_each_mixture_has_its_own_cohort_in_its_own_schema():
    """Same identities, each stating every field its mixture's model reads."""
    import json

    from src.edit_regen.data.contracts import MIXTURES
    from src.edit_regen.data.external_pii import CONDITIONING_PROFILES_PATHS

    assert set(CONDITIONING_PROFILES_PATHS) == set(MIXTURES)
    cohorts = {name: json.loads(Path(path).read_text())
               for name, path in CONDITIONING_PROFILES_PATHS.items()}
    for name, cohort in cohorts.items():
        assert cohort["schema"] == MIXTURES[name].schema.name
        assert tuple(cohort["keys"]) == MIXTURES[name].schema.keys
    v7, benchmaxx = cohorts["v7"]["profiles"], cohorts["benchmaxx"]["profiles"]
    assert [p["source_id"] for p in v7] == [p["source_id"] for p in benchmaxx]
    # Every v7 field is unchanged; only the six new ones are added.
    assert all({key: new[key] for key in old} == old and len(new) == len(old) + 6
               for old, new in zip(v7, benchmaxx, strict=True))
    assert all(profile["username"] and profile["generic_id"] for profile in benchmaxx)


def test_span_alignment_keeps_the_annotation_vocabulary():
    offsets = [(0, 4), (4, 8), (8, 12), (12, 16)]
    spans = {"name": [(5, 9)], "email": [(0, 2)]}
    assert token_positions_for_spans(offsets, spans) == {"name": [1, 2], "email": [0]}
    # A key with no span survives as an empty list rather than disappearing.
    assert token_positions_for_spans(offsets, {"name": []}) == {"name": []}
