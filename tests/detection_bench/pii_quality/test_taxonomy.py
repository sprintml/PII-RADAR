"""Taxonomy coverage and region resolution."""

import pytest

from src.detection_bench.openpii_corpus.constants import ADDRESS_LABEL, TARGET_LABELS, UNIFIED_NAME_LABEL
from src.detection_bench.pii_quality.regions import candidate_regions, normalize_region, region_for
from src.detection_bench.pii_quality.registry import VALIDATOR_BY_KIND, list_validated_kinds
from src.detection_bench.pii_quality.taxonomy import (
    CHECKABLE_KINDS,
    CONSENSUS_KINDS,
    UNCHECKABLE_KINDS,
    Kind,
    kind_for,
)


@pytest.mark.parametrize("label", [*TARGET_LABELS, UNIFIED_NAME_LABEL, ADDRESS_LABEL])
def test_every_gold_corpus_label_maps_to_a_kind(label):
    assert kind_for("corpora", label) is not Kind.UNCHECKABLE


def test_every_kind_belongs_to_exactly_one_bucket():
    buckets = (CHECKABLE_KINDS, CONSENSUS_KINDS, UNCHECKABLE_KINDS)
    for kind in Kind:
        memberships = sum(kind in bucket for bucket in buckets)
        assert memberships == 1, f"{kind} is in {memberships} buckets"


def test_every_checkable_kind_has_a_registered_validator():
    list_validated_kinds()  # populates the registry
    missing = sorted(str(k) for k in CHECKABLE_KINDS if k not in VALIDATOR_BY_KIND)
    assert not missing, f"no validator for {missing}"


def test_unmapped_labels_become_uncheckable_and_are_recorded():
    warned: set[str] = set()
    assert kind_for("corpora", "SOMETHING_NEW", warned=warned) is Kind.UNCHECKABLE
    assert "corpora:SOMETHING_NEW" in warned


def test_kind_lookup_is_case_insensitive():
    assert kind_for("nemotron", "FIRST_NAME") is Kind.PERSON_NAME
    assert kind_for("corpora", "email") is Kind.EMAIL


@pytest.mark.parametrize(
    "value, expected",
    [("us", "US"), ("en_US", "US"), ("fr-FR", "FR"), ("US", "US"), ("", None), ("english", None), (None, None)],
)
def test_normalize_region(value, expected):
    assert normalize_region(value) == expected


def test_region_priority_prefers_explicit_over_inferred():
    assert region_for(region="GB", locale="en_US", language="fr") == "GB"
    assert region_for(locale="en_US", language="fr") == "US"
    assert region_for(language="fr") == "FR"
    # A country named in the record outranks the language default.
    assert region_for(country_values=("Poland",), language="fr") == "PL"
    assert region_for(country_values=("finland",)) == "FI"
    assert region_for(country_values=("Freedonia",), language="fr") == "FR"


def test_english_does_not_pin_a_region():
    """`en` spans US, GB, CA, AU and IN in these corpora, so it must resolve to nothing."""
    assert region_for(language="en") is None


def test_candidate_regions_are_ordered_and_deduplicated():
    regions = candidate_regions("GB", language="en")
    assert regions[0] == "GB"
    assert len(regions) == len(set(regions))
