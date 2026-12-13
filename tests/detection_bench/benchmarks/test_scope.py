"""Scrubber scope: the pinned label sets, the claim derivation and the in-scope metrics."""

import pytest

from src.detection_bench.benchmarks.eval import (
    ALIGNED_TRACK,
    FULL,
    MISSED,
    PARTIAL,
    PRIMARY_TRACK,
    VALUE_TRACK,
    join_key,
)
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
    SCOPE_SOURCE_MODEL_CARD,
    claimed_kinds,
    claimed_mask_labels,
    claims_matrix,
    in_benchmark_scope,
    in_scope,
    out_of_scope_labels,
    scope_frame,
    scope_label_frame,
    scope_source,
    scoped_precision,
    scoped_recall,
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
    assert claimed == PRIVACY_FILTER_KINDS and scope_source("privacy_filter") == SCOPE_SOURCE_MODEL_CARD
    # The mask tokens it writes stay the shared ones, whatever its claim is.
    assert "PERSON" in claimed_mask_labels("privacy_filter")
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
    assert claimed_mask_labels("presidio_t07") == MASK_LABELS_BY_SCRUBBER["presidio"]


def test_masker_claims_follow_the_equivalence_table():
    assert in_scope("presidio", "CITY") and in_scope("presidio", "DOB")  # LOCATION, DATE_TIME
    assert not in_scope("presidio", "USERNAME") and not in_scope("presidio", "OCCUPATION")
    assert not in_scope("scrubadub", "PERSON_NAME"), "scrubadub is names-blind"
    assert in_scope("openpipe", "ORGANIZATION") and not in_scope("piiranha", "ORGANIZATION")


def test_narrow_recogniser_does_not_claim_the_catch_all_kind():
    assert "GENERIC_ID" in GT_KIND_BY_MASK_LABEL["MEDICAL_LICENSE"]
    assert not in_scope("presidio", "GENERIC_ID")


def test_rewriter_claims_come_from_the_prompt():
    assert claimed_mask_labels("anonymizer_4b") == frozenset()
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


def test_claims_matrix_shape_and_values():
    matrix = claims_matrix(["EMAIL", "OCCUPATION"], ["scrubadub", "presidio"])
    assert matrix.shape == (2, 2)
    assert bool(matrix.loc["EMAIL", "scrubadub"]) and not bool(matrix.loc["OCCUPATION", "presidio"])


def test_benchmark_scope_excludes_typed_labels_the_benchmark_never_annotates():
    spy_labels = frozenset({"URL", "ADDRESS", "EMAIL", "PERSON_NAME", "USERNAME", "PHONE", "GENERIC_ID"})
    assert in_benchmark_scope("LOCATION", spy_labels)
    assert not in_benchmark_scope("DATE_TIME", spy_labels)
    assert in_benchmark_scope("UNKNOWN", spy_labels) and in_benchmark_scope("REPLACEMENT", spy_labels)


# --- Metrics over a span_eval dict -----------------------------------------------------------------------


def _span_eval() -> dict:
    """A presidio-shaped file: 4 EMAIL spans (3 full), 4 OCCUPATION spans (all missed), masks with a stray DATE_TIME."""
    outcomes = {
        join_key(ALIGNED_TRACK, "EMAIL", FULL): 3,
        join_key(ALIGNED_TRACK, "EMAIL", PARTIAL): 1,
        join_key(ALIGNED_TRACK, "OCCUPATION", MISSED): 4,
    }
    for track in (VALUE_TRACK, PRIMARY_TRACK):
        outcomes.update({key.replace(ALIGNED_TRACK, track, 1): count for key, count in outcomes.copy().items()
                         if key.startswith(ALIGNED_TRACK)})
    return {
        "span_outcomes": outcomes,
        "mask_confusion": {
            join_key("EMAIL_ADDRESS", "EMAIL"): 4,
            join_key("EMAIL_ADDRESS", "NONE"): 1,
            join_key("DATE_TIME", "NONE"): 5,
            join_key("PERSON", "IGNORED"): 2,
        },
        "ledger_confusion": {},
    }


def test_scoped_recall_counts_only_claimed_labels():
    recall = scoped_recall(_span_eval(), "presidio")
    assert recall["n"] == 8 and recall["in_scope_n"] == 4
    assert recall["in_scope_share"] == 0.5
    assert recall["recall_strict"] == 3 / 8
    assert recall["recall_strict_in_scope"] == 3 / 4
    assert recall["recall_lenient_in_scope"] == 1.0


def test_scoped_precision_drops_labels_outside_the_benchmark_vocabulary():
    precision = scoped_precision(_span_eval())
    assert precision["precision_source"] == "masks"
    assert (precision["tp"], precision["fp"], precision["excluded"]) == (4, 1, 5)
    assert precision["precision"] == 4 / 10
    assert precision["precision_in_scope"] == 4 / 5
    assert precision["excluded_share"] == 0.5


def _result(scrubber: str) -> dict:
    return {
        "benchmark": "spy_legal",
        "dataset": "spy",
        "data_type": "legal",
        "scrubber": scrubber,
        "file": f"documents.{scrubber}.jsonl",
        "span_eval": _span_eval(),
    }


def test_scope_frame_pairs_in_scope_precision_with_in_scope_recall():
    frame = scope_frame([_result("presidio_t07")])
    row = frame.iloc[0]
    assert row.base_scrubber == "presidio" and row.scope_source == "mask labels"
    assert row.in_scope_share == 0.5 and row.recall_gain == pytest.approx(3 / 4 - 3 / 8)
    assert row.precision_in_scope == pytest.approx(0.8) and row.detections_excluded_share == 0.5
    assert row.f1_in_scope == pytest.approx(2 * 0.8 * 0.75 / (0.8 + 0.75))
    assert row.benchmark_labels == 2 and row.claimed_labels_present == 1


def test_scope_label_frame_flags_claims_per_label():
    frame = scope_label_frame([_result("scrubadub")])
    by_label = frame.set_index("label")
    assert bool(by_label.loc["EMAIL", "claimed"]) and not bool(by_label.loc["OCCUPATION", "claimed"])
    assert by_label.loc["OCCUPATION", "recall_strict"] == 0.0


def test_out_of_scope_labels_lists_the_unclaimed_support():
    assert out_of_scope_labels(_span_eval(), "presidio") == [("OCCUPATION", 4)]
    assert out_of_scope_labels(_span_eval(), "anonymizer_4b") == [("OCCUPATION", 4)]
