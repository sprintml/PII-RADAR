"""Scrubber scope: the pinned label sets and the claim derivation."""

import pytest

from src.detection_bench.benchmarks.labels import GT_KIND_BY_MASK_LABEL, PII_KINDS, UNTYPED_MASK_LABELS
from src.detection_bench.benchmarks.scope import (
    ANONYMIZER_KINDS,
    KINDS_BY_REWRITER,
    MASK_LABELS_BY_SCRUBBER,
    NARROW_MASK_LABELS,
    PRIVACY_FILTER_KINDS,
    PRIVASIS_CLEANER_KINDS,
    RADAR_BENCHMAXX_KINDS,
    RADAR_KINDS,
    _f1,
    claimed_kinds,
    in_scope,
)
from src.detection_bench.common.plot_utils import FANCY_NAMES
from src.detection_bench.common.scrubber_names import RADAR_ABLATION_TAGS
from src.detection_bench.pii_quality.taxonomy import Kind

KIND_NAMES = frozenset(kind.name for kind in Kind)


# --- Pinned scopes ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("scrubber", "module_name", "attr", "labels_are_values"),
    [
        ("presidio", "presidio_detector", "DEFAULT_PRESIDIO_ENTITIES", False),
        ("piiranha", "piiranha_detector", "DEFAULT_PIIRANHA_LABEL_MAPPING", True),
        ("pplx", "pplx_detector", "DEFAULT_PPLX_LABEL_MAPPING", True),
        ("openpipe", "openpipe_detector", "DEFAULT_OPENPIPE_LABEL_MAPPING", True),
        ("openpipe_radar", "openpipe_detector", "DEFAULT_OPENPIPE_LABEL_MAPPING", True),
        ("privacy_filter", "privacy_filter_detector", "DEFAULT_PRIVACY_FILTER_LABEL_MAPPING", True),
        ("gemma4_e4b", "prompted_llm", "MASK_LABELS", False),
        ("qwen38_27b", "prompted_llm", "MASK_LABELS", False),
    ],
)
def test_pinned_mask_labels_match_the_detector_label_maps(scrubber, module_name, attr, labels_are_values):
    module = pytest.importorskip(f"src.detection_bench.pii_detect.{module_name}")
    vocabulary = getattr(module, attr)
    labels = set(vocabulary.values()) if labels_are_values else set(vocabulary)
    assert MASK_LABELS_BY_SCRUBBER[scrubber] == labels


def test_privacy_filter_claims_the_model_card_coverage():
    """Its promise is the coverage the OPF model card states (6.1), not what its shared mask labels imply."""
    claimed = claimed_kinds("privacy_filter")
    assert claimed == PRIVACY_FILTER_KINDS
    # The mask tokens it writes stay the shared ones, whatever its claim is.
    assert "PERSON" in MASK_LABELS_BY_SCRUBBER["privacy_filter"]
    # `private_person` covers usernames and handles, `account_number` every document number, `private_url` IPs.
    assert {"USERNAME", "IPV4", "IPV6"} <= claimed
    assert {"CREDIT_CARD", "SSN", "NATIONAL_ID", "TAX_ID", "PASSPORT", "DRIVER_LICENSE", "IBAN"} <= claimed
    # `private_address` is "a specific location": a country is not one.
    assert "COUNTRY" not in claimed
    assert {"ADDRESS", "STREET", "CITY", "ZIPCODE", "BUILDING_NUMBER"} <= claimed
    # The shared names stay narrow for the scrubbers that mean them narrowly.
    assert not in_scope("presidio", "USERNAME"), "presidio's PERSON is names only"
    assert in_scope("presidio", "COUNTRY"), "presidio's LOCATION does include countries"
    assert not in_scope("piiranha", "PASSPORT"), "piiranha's ACCOUNT_NUMBER is bank accounts only"


def test_pinned_scrubadub_labels_match_the_loaded_en_us_detectors():
    module = pytest.importorskip("src.detection_bench.pii_detect.scrubadub_detector")
    assert MASK_LABELS_BY_SCRUBBER["scrubadub"] == set(module.ScrubadubDetector().supported_entities)


def test_openpipe_radar_keeps_every_tag_faker_can_surrogate():
    module = pytest.importorskip("src.detection_bench.pii_detect.openpipe_detector")
    faker_tags = {tag.upper() for tag in module.FAKER_CATEGORIES}
    assert set(module.DEFAULT_OPENPIPE_LABEL_MAPPING) <= faker_tags


def test_every_scrubber_the_notebook_shows_has_a_scope():
    for scrubber in FANCY_NAMES:
        assert claimed_kinds(scrubber), scrubber


def test_every_pinned_mask_label_has_an_equivalence_entry():
    for scrubber, labels in MASK_LABELS_BY_SCRUBBER.items():
        # An untyped catch-all (`UNKNOWN`) masks the value without naming a class, so it has no entry.
        assert labels - UNTYPED_MASK_LABELS <= GT_KIND_BY_MASK_LABEL.keys(), scrubber
    assert NARROW_MASK_LABELS <= GT_KIND_BY_MASK_LABEL.keys()


def test_prompt_scopes_name_real_gold_labels():
    from src.detection_bench.benchmarks.labels import PASSTHROUGH_GOLD_LABELS

    for kinds in KINDS_BY_REWRITER.values():
        assert kinds <= KIND_NAMES | PASSTHROUGH_GOLD_LABELS


# --- Claim derivation ------------------------------------------------------------------------------------


def test_presidio_variant_folds_onto_presidio():
    assert claimed_kinds("presidio_t07") == claimed_kinds("presidio")


def test_masker_claims_follow_the_equivalence_table():
    assert in_scope("presidio", "CITY") and in_scope("presidio", "DOB")  # LOCATION, DATE_TIME
    assert not in_scope("presidio", "USERNAME") and not in_scope("presidio", "OCCUPATION")
    assert not in_scope("scrubadub", "PERSON_NAME"), "scrubadub is names-blind"
    assert in_scope("openpipe", "ORGANIZATION") and not in_scope("piiranha", "ORGANIZATION")


def test_narrow_recogniser_does_not_claim_the_catch_all_kind():
    assert "GENERIC_ID" in GT_KIND_BY_MASK_LABEL["MEDICAL_LICENSE"]
    assert not in_scope("presidio", "GENERIC_ID")


def test_rewriter_claims_come_from_the_prompt():
    assert claimed_kinds("anonymizer_4b") == ANONYMIZER_KINDS
    assert claimed_kinds("privasis_cleaner") == PRIVASIS_CLEANER_KINDS
    assert not in_scope("anonymizer_4b", "COUNTRY"), "the prompt keeps countries"
    assert not in_scope("privasis_cleaner", "DATE") and in_scope("privasis_cleaner", "DOB")
    for scrubber in KINDS_BY_REWRITER:
        assert not in_scope(scrubber, "OTHER_EVENT") and not in_scope(scrubber, "OCCUPATION")


def test_radar_ablations_claim_the_profile_schema():
    # Every `abl_*` revision trains on the recipe's profile schema, the unconditioned run included.
    assert all(claimed_kinds(tag) == RADAR_KINDS for tag in RADAR_ABLATION_TAGS)
    assert claimed_kinds("radar_ckpts_7810") == claimed_kinds("pii_radar") == RADAR_KINDS


def test_new_radar_revisions_claim_their_profile_schema():
    assert claimed_kinds("pii_radar_multipersonal") == claimed_kinds("radar_qwen3_4b_full") == RADAR_KINDS
    # The quantized runs of the 4B export load the same trained tensors, so they claim the same schema.
    assert claimed_kinds("radar_qwen3_4b_full_int8") == claimed_kinds("radar_qwen3_4b_full_nf4") == RADAR_KINDS
    assert claimed_kinds("radar_benchmaxx_v2pool") == claimed_kinds("radar_benchmaxx_stop7810") == RADAR_BENCHMAXX_KINDS
    assert RADAR_KINDS < RADAR_BENCHMAXX_KINDS and in_scope("radar_benchmaxx_v2pool", "URL")
    assert frozenset(PII_KINDS) <= RADAR_BENCHMAXX_KINDS, "benchmaxx claims every PII type"


def test_unknown_scrubber_raises():
    with pytest.raises(KeyError):
        claimed_kinds("never_registered")


def test_f1_is_undefined_without_precision_or_recall():
    assert _f1(0.8, 0.75) == pytest.approx(2 * 0.8 * 0.75 / (0.8 + 0.75))
    assert all(_f1(*pair) != _f1(*pair) for pair in ((float("nan"), 0.5), (0.5, float("nan")), (0.0, 0.0)))
