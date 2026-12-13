"""Faker surrogates applied to a masker's `[MASKED_*]` output."""

from __future__ import annotations

import json

import pytest

from src.detection_bench.benchmarks.radar import FAKER_REPLACEMENTS_COLUMN, ledger_of, parse_ledger
from src.detection_bench.benchmarks.scope import MASK_LABELS_BY_SCRUBBER
from src.detection_bench.faker_radar.categories import (
    EXTRA_CATEGORIES,
    FAKER_CATEGORY_BY_MASK_LABEL,
    UNTYPED_MASK_LABELS,
    build_generator,
    faker_category,
)
from src.detection_bench.faker_radar.replace import (
    REPLACEMENTS_COLUMN,
    MaskAlignmentError,
    document_seed,
    faker_scrubber_name,
    recover_masked_spans,
    replace_masks,
    replace_records,
    reset_generator,
)
from src.detection_bench.pii_detect.base import PIIDetection
from src.detection_bench.pii_detect.masking_utils import mask_text_with_detections

MASKERS = ("presidio", "piiranha", "pplx", "scrubadub", "privacy_filter", "openpipe")


@pytest.fixture
def generator():
    """One extended generator, reset per test so surrogate memory never leaks between them."""
    built = build_generator()
    reset_generator(built, document_seed("test"))
    return built


def test_every_masker_label_has_a_faker_category() -> None:
    """A label without a category would surrogate as a literal `REPLACED_DATA_*` marker in the prose."""
    emitted = set().union(*(MASK_LABELS_BY_SCRUBBER[masker] for masker in MASKERS))
    assert not emitted - set(FAKER_CATEGORY_BY_MASK_LABEL) - UNTYPED_MASK_LABELS


def test_no_category_is_mapped_that_no_masker_emits() -> None:
    emitted = set().union(*(MASK_LABELS_BY_SCRUBBER[masker] for masker in MASKERS))
    assert not set(FAKER_CATEGORY_BY_MASK_LABEL) - emitted


def test_extended_generator_has_a_bucket_for_every_mapped_category(generator) -> None:
    """`get_fake_value` indexes `memory[category]` first, so a missing bucket raises KeyError."""
    for category in (*FAKER_CATEGORY_BY_MASK_LABEL.values(), *EXTRA_CATEGORIES):
        assert category in generator.memory


@pytest.mark.parametrize("category", EXTRA_CATEGORIES)
def test_extra_categories_generate_values(generator, category: str) -> None:
    assert generator.get_fake_value(category, "original")


def test_recovers_the_values_a_real_masking_hid() -> None:
    """The round trip against `mask_text_with_detections`, the function that wrote the scrubbed files."""
    text = "Ada Lovelace wrote to ada@example.com from 10.0.0.7 on 2020-01-02."
    detections = (
        PIIDetection(pii_type="PERSON", value="Ada Lovelace", start=0, end=12, score=1.0, detector_name="t"),
        PIIDetection(pii_type="EMAIL_ADDRESS", value="ada@example.com", start=22, end=37, score=1.0, detector_name="t"),
        PIIDetection(pii_type="IP_ADDRESS", value="10.0.0.7", start=43, end=51, score=1.0, detector_name="t"),
        PIIDetection(pii_type="DATE_TIME", value="2020-01-02", start=55, end=65, score=1.0, detector_name="t"),
    )
    masked = mask_text_with_detections(text, detections)
    assert recover_masked_spans(text, masked) == (
        ("PERSON", "Ada Lovelace"),
        ("EMAIL_ADDRESS", "ada@example.com"),
        ("IP_ADDRESS", "10.0.0.7"),
        ("DATE_TIME", "2020-01-02"),
    )


def test_a_trailing_run_that_recurs_does_not_truncate_the_value() -> None:
    """Regression: a lone `.` after the tag also occurs inside the e-mail, so a leftmost-only anchor
    would recover `a@b` and drop `.com` from the output."""
    text = "Write to a@b.com."
    masked = "Write to [MASKED_EMAIL_ADDRESS]."
    assert recover_masked_spans(text, masked) == (("EMAIL_ADDRESS", "a@b.com"),)


def test_whitespace_inside_a_span_survives_the_swap(generator) -> None:
    """Piiranha's spans often take the leading space; dropping it would run words together."""
    text = "born on 02-11-2005 in Rome"
    masked = "born on[MASKED_DATE_OF_BIRTH] in Rome"
    faked, replacements = replace_masks(text, masked, generator)
    assert faked.startswith("born on ")
    assert replacements[0].original == "02-11-2005"
    assert replacements[0].replacement.startswith(" ")


def test_one_value_gets_one_surrogate_within_a_document(generator) -> None:
    text = "Ada met Ada and Bob."
    masked = "[MASKED_PERSON] met [MASKED_PERSON] and [MASKED_PERSON]."
    _, replacements = replace_masks(text, masked, generator)
    first, second, third = (replacement.replacement for replacement in replacements)
    assert first == second
    assert third != first


def test_resetting_the_generator_forgets_the_previous_document(generator) -> None:
    text, masked = "Ada wrote.", "[MASKED_PERSON] wrote."
    _, first = replace_masks(text, masked, generator)
    reset_generator(generator, document_seed("other"))
    _, second = replace_masks(text, masked, generator)
    assert first[0].replacement != second[0].replacement


def test_the_same_seed_reproduces_the_same_surrogates() -> None:
    text, masked = "Ada wrote to a@b.com.", "[MASKED_PERSON] wrote to [MASKED_EMAIL_ADDRESS]."
    outputs = []
    for _ in range(2):
        generator = build_generator()
        reset_generator(generator, document_seed("doc-1"))
        outputs.append(replace_masks(text, masked, generator)[0])
    assert outputs[0] == outputs[1]


def test_an_untyped_mask_still_gets_a_value(generator) -> None:
    """Scrubadub's catch-all names no kind, so it falls back to `pii_redaction`'s generic generator."""
    assert faker_category("UNKNOWN") is None
    faked, replacements = replace_masks("secret sauce here", "[MASKED_UNKNOWN] here", generator)
    assert "[MASKED_UNKNOWN]" not in faked
    assert replacements[0].replacement


def test_adjacent_tags_still_produce_two_values(generator) -> None:
    """With no literal run between them the gap cannot be split, but neither tag may survive."""
    faked, replacements = replace_masks("Ada Lovelace!", "[MASKED_PERSON][MASKED_PERSON]!", generator)
    assert "[MASKED_" not in faked
    assert len(replacements) == 2


def test_prose_the_original_does_not_contain_is_rejected(generator) -> None:
    """Only maskers can be surrogated: a rewriter that both rewrites and emits a tag would otherwise
    have its unrelated prose mined for values."""
    with pytest.raises(MaskAlignmentError):
        replace_masks("Ada wrote to a@b.com.", "A person [MASKED_PERSON] sent mail.", generator)


def test_text_without_tags_is_returned_unchanged(generator) -> None:
    assert replace_masks("nothing here", "nothing here", generator) == ("nothing here", ())


def test_ledger_entries_are_readable_by_the_radar_parser(generator) -> None:
    """The column reuses `openpipe_replacements`' entry shape so the eval reads it unchanged."""
    record = {"user_id": "u1", "text": "Ada wrote.", "scrubbed_text": "[MASKED_PERSON] wrote."}
    (result,) = replace_records(iter([record]), generator)
    entries = parse_ledger(result[REPLACEMENTS_COLUMN])
    assert entries == [("Ada", json.loads(result[REPLACEMENTS_COLUMN])[0]["replacement"], "PERSON")]


def test_replace_records_keeps_the_other_columns(generator) -> None:
    record = {"user_id": "u1", "template": "[NAME] wrote.", "text": "Ada wrote.", "scrubbed_text": "[MASKED_PERSON] wrote."}
    (result,) = replace_records(iter([record]), generator)
    assert result["user_id"] == "u1"
    assert result["template"] == "[NAME] wrote."
    assert "[MASKED_PERSON]" not in result["scrubbed_text"]


def test_faker_scrubber_name() -> None:
    assert faker_scrubber_name("presidio") == "presidio_faker"


def test_the_eval_reads_the_column_this_package_writes() -> None:
    """`benchmarks.radar` names the column so the eval workers never import this module's deps."""
    assert FAKER_REPLACEMENTS_COLUMN == REPLACEMENTS_COLUMN


def test_ledger_of_finds_the_faker_column(generator) -> None:
    record = {"user_id": "u1", "text": "Ada wrote.", "scrubbed_text": "[MASKED_PERSON] wrote."}
    (result,) = replace_records(iter([record]), generator)
    assert ledger_of(result) is not None
