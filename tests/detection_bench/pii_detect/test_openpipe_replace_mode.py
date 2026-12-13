"""The upstream PII handling modes, exercised without loading the OpenPipe checkpoints.

``PIIRedactor.__init__`` only records model paths -- the models load lazily on first call -- so the
detector constructs on CPU and the generation step can be stubbed with canned model outputs.
"""

import json

import pii_redaction.redactor as _pii_redactor_module
import pytest
from faker import Faker
from pii_redaction.faker_utils import FakePIIGenerator

from src.detection_bench.pii_detect.openpipe_detector import REPLACEMENTS_COLUMN, OpenPipeDetector

ORIGINAL = "Ana Lopez wrote to ana@example.com yesterday."
# What each of the two checkpoints emits for ORIGINAL: the name model tags the person, the
# general model tags the email.
NAME_MODEL_OUTPUT = "<PII:person_name>Ana Lopez</PII:person_name> wrote to ana@example.com yesterday."
GENERAL_MODEL_OUTPUT = (
    "Ana Lopez wrote to <PII:email_address>ana@example.com</PII:email_address> yesterday."
)


def _stubbed_detector(mode: str) -> OpenPipeDetector:
    """A CPU detector whose batched generation returns the canned outputs above."""
    detector = OpenPipeDetector(device="cpu", mode=mode)
    detector._generate_batched = lambda texts: [
        [NAME_MODEL_OUTPUT] * len(texts),
        [GENERAL_MODEL_OUTPUT] * len(texts),
    ]
    return detector


def test_replace_returns_synthetic_text_without_mask_tokens() -> None:
    # Faker is unseeded in production (upstream builds a fresh generator per document); seed it
    # here so the surrogates cannot collide with the originals by chance.
    Faker.seed(0)
    scrubbed = _stubbed_detector("replace").scrub_batch([ORIGINAL])[0]

    assert "[MASKED_" not in scrubbed
    assert "<PII:" not in scrubbed
    assert "Ana Lopez" not in scrubbed
    assert "ana@example.com" not in scrubbed
    assert scrubbed.endswith(" yesterday.")


def test_redact_returns_upstream_empty_tags() -> None:
    scrubbed = _stubbed_detector("redact").scrub_batch([ORIGINAL])[0]

    assert scrubbed == "<PII:person_name/> wrote to <PII:email_address/> yesterday."


def test_tag_mode_still_masks_with_placeholders() -> None:
    scrubbed = _stubbed_detector("tag").scrub_batch([ORIGINAL])[0]

    assert scrubbed == "[MASKED_PERSON] wrote to [MASKED_EMAIL_ADDRESS] yesterday."


def test_default_mode_is_tag() -> None:
    detector = OpenPipeDetector(device="cpu")
    assert detector.cache_key == "openpipe"


@pytest.mark.parametrize(
    ("mode", "expected_cache_key"),
    [("tag", "openpipe"), ("redact", "openpipe_redact"), ("replace", "openpipe_replace")],
)
def test_cache_key_distinguishes_modes(mode: str, expected_cache_key: str) -> None:
    assert OpenPipeDetector(device="cpu", mode=mode).cache_key == expected_cache_key


def test_unknown_mode_is_rejected_at_construction() -> None:
    with pytest.raises(ValueError):
        OpenPipeDetector(device="cpu", mode="synthesize")


def test_empty_batch_is_passed_through() -> None:
    assert _stubbed_detector("replace").scrub_batch([]) == []


# `street` is what killed a 25k-document run: the general model emits it, upstream's
# `focus_tags = None` lets it through, and `FakePIIGenerator.memory` has no such key.
STREET_ORIGINAL = "Mail it to 12 Oak Lane please."
STREET_MODEL_OUTPUT = "Mail it to <PII:street>12 Oak Lane</PII:street> please."
UNKNOWN_TAG_OUTPUT = "Mail it to <PII:favourite_colour>12 Oak Lane</PII:favourite_colour> please."


def _detector_emitting(mode: str, general_output: str) -> OpenPipeDetector:
    """A CPU detector whose general model emits `general_output` and whose name model finds nothing."""
    detector = OpenPipeDetector(device="cpu", mode=mode)
    detector._generate_batched = lambda texts: [
        list(texts),
        [general_output] * len(texts),
    ]
    return detector


def test_replace_survives_tag_the_faker_does_not_support() -> None:
    scrubbed = _detector_emitting("replace", UNKNOWN_TAG_OUTPUT).scrub_batch([STREET_ORIGINAL])[0]

    # The unsupported tag is dropped rather than raising KeyError, so the value survives verbatim.
    assert scrubbed == STREET_ORIGINAL


def test_replace_aliases_street_onto_the_supported_category() -> None:
    Faker.seed(0)
    scrubbed = _detector_emitting("replace", STREET_MODEL_OUTPUT).scrub_batch([STREET_ORIGINAL])[0]

    assert "12 Oak Lane" not in scrubbed
    assert "<PII:" not in scrubbed
    assert scrubbed.startswith("Mail it to ")
    assert scrubbed.endswith(" please.")


def test_unsupported_tag_is_warned_about_once() -> None:
    detector = _detector_emitting("replace", UNKNOWN_TAG_OUTPUT)
    detector.scrub_batch([STREET_ORIGINAL, STREET_ORIGINAL])
    detector.scrub_batch([STREET_ORIGINAL])

    assert detector._dropped_replace_tags == {"favourite_colour"}


def test_tag_mode_keeps_tags_the_faker_cannot_surrogate() -> None:
    # Filtering is REPLACE-only: narrowing it here would silently cut detection recall and
    # invalidate every corpus already scrubbed in TAG mode.
    scrubbed = _detector_emitting("tag", UNKNOWN_TAG_OUTPUT).scrub_batch([STREET_ORIGINAL])[0]

    assert scrubbed == "Mail it to [MASKED_FAVOURITE_COLOUR] please."


# --- Replacement ledger -------------------------------------------------------------------------
# REPLACE hands back rewritten text only; the ledger below is recovered by hooking upstream's
# per-document Faker generator, so it must reflect exactly what `apply_tags` substituted.

def _ledger(columns: dict, index: int = 0) -> list[dict[str, str]]:
    return json.loads(columns[REPLACEMENTS_COLUMN][index])


def test_replace_detailed_records_each_substitution_with_type() -> None:
    Faker.seed(0)
    scrubbed, columns = _stubbed_detector("replace").scrub_batch_detailed([ORIGINAL])

    ledger = _ledger(columns)
    assert [(item["tag"], item["original"], item["pii_type"]) for item in ledger] == [
        ("person_name", "Ana Lopez", "PERSON"),
        ("email_address", "ana@example.com", "EMAIL_ADDRESS"),
    ]
    for item in ledger:
        assert item["replacement"] != item["original"]
        assert item["replacement"] in scrubbed[0]
        assert item["original"] not in scrubbed[0]


def test_replace_ledger_reproduces_the_rewritten_text() -> None:
    Faker.seed(0)
    scrubbed, columns = _stubbed_detector("replace").scrub_batch_detailed([ORIGINAL])

    rebuilt = ORIGINAL
    for item in _ledger(columns):
        rebuilt = rebuilt.replace(item["original"], item["replacement"], 1)
    assert rebuilt == scrubbed[0]


def test_replace_ledger_uses_the_aliased_tag() -> None:
    Faker.seed(0)
    _, columns = _detector_emitting("replace", STREET_MODEL_OUTPUT).scrub_batch_detailed([STREET_ORIGINAL])

    ledger = _ledger(columns)
    assert len(ledger) == 1
    assert ledger[0]["tag"] == "street_address"
    assert ledger[0]["pii_type"] == "LOCATION"
    assert ledger[0]["original"] == "12 Oak Lane"


def test_replace_ledger_omits_spans_left_in_place() -> None:
    scrubbed, columns = _detector_emitting("replace", UNKNOWN_TAG_OUTPUT).scrub_batch_detailed([STREET_ORIGINAL])

    assert scrubbed == [STREET_ORIGINAL]
    assert _ledger(columns) == []


def test_replace_ledger_buckets_follow_batch_order() -> None:
    Faker.seed(0)
    detector = OpenPipeDetector(device="cpu", mode="replace")
    # First text: both models tag; second text: neither model finds anything.
    detector._generate_batched = lambda texts: [
        [NAME_MODEL_OUTPUT, texts[1]],
        [GENERAL_MODEL_OUTPUT, texts[1]],
    ]
    plain = "Nothing to see here."
    scrubbed, columns = detector.scrub_batch_detailed([ORIGINAL, plain])

    assert scrubbed[1] == plain
    assert len(columns[REPLACEMENTS_COLUMN]) == 2
    assert [item["original"] for item in _ledger(columns, 0)] == ["Ana Lopez", "ana@example.com"]
    assert _ledger(columns, 1) == []


def _repeat_detector(original: str, tagged: str) -> OpenPipeDetector:
    detector = OpenPipeDetector(device="cpu", mode="replace")
    detector._generate_batched = lambda texts: [[tagged] * len(texts), list(texts)]
    return detector


def test_repeated_value_is_recorded_per_occurrence_with_one_surrogate() -> None:
    Faker.seed(0)
    # Far enough apart that upstream's 50-character search window locates the second occurrence.
    filler = "x" * 80
    original = f"Ana Lopez {filler} met Ana Lopez."
    tagged = (
        f"<PII:person_name>Ana Lopez</PII:person_name> {filler} met "
        "<PII:person_name>Ana Lopez</PII:person_name>."
    )
    scrubbed, columns = _repeat_detector(original, tagged).scrub_batch_detailed([original])

    ledger = _ledger(columns)
    assert [item["original"] for item in ledger] == ["Ana Lopez", "Ana Lopez"]
    assert ledger[0]["replacement"] == ledger[1]["replacement"]
    assert scrubbed[0] == f"{ledger[0]['replacement']} {filler} met {ledger[0]['replacement']}."


def test_ledger_exposes_upstream_leaving_a_nearby_repeat_in_place() -> None:
    # Upstream's `find_best_match` searches from `start_hint - 50`, so a repeat within that window
    # resolves to the first occurrence, merges with it, and survives. The ledger must say so
    # (one entry) rather than claim two substitutions.
    Faker.seed(0)
    original = "Ana Lopez met Ana Lopez."
    tagged = "<PII:person_name>Ana Lopez</PII:person_name> met <PII:person_name>Ana Lopez</PII:person_name>."
    scrubbed, columns = _repeat_detector(original, tagged).scrub_batch_detailed([original])

    ledger = _ledger(columns)
    assert len(ledger) == 1
    assert scrubbed[0] == f"{ledger[0]['replacement']} met Ana Lopez."


@pytest.mark.parametrize("mode", ["tag", "redact"])
def test_other_modes_add_no_side_columns(mode: str) -> None:
    scrubbed, columns = _stubbed_detector(mode).scrub_batch_detailed([ORIGINAL])

    assert scrubbed == _stubbed_detector(mode).scrub_batch([ORIGINAL])
    assert columns == {}


def test_empty_batch_detailed_yields_empty_column() -> None:
    assert _stubbed_detector("replace").scrub_batch_detailed([]) == ([], {REPLACEMENTS_COLUMN: []})


def test_upstream_generator_is_restored_after_a_batch() -> None:
    _stubbed_detector("replace").scrub_batch_detailed([ORIGINAL])

    assert _pii_redactor_module.FakePIIGenerator is FakePIIGenerator


def test_upstream_generator_is_restored_when_rendering_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    detector = _stubbed_detector("replace")

    def _boom(*args: object, **kwargs: object) -> str:
        raise RuntimeError("render failed")

    monkeypatch.setattr("src.detection_bench.pii_detect.openpipe_detector.apply_tags", _boom)
    with pytest.raises(RuntimeError, match="render failed"):
        detector.scrub_batch_detailed([ORIGINAL])

    assert _pii_redactor_module.FakePIIGenerator is FakePIIGenerator
    # A fresh batch must not trip the nested-recording guard.
    monkeypatch.undo()
    assert len(_stubbed_detector("replace").scrub_batch_detailed([ORIGINAL])[1][REPLACEMENTS_COLUMN]) == 1
