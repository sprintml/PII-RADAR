"""RawDocument -> corpus record export for the external benchmarks."""

from src.detection_bench.benchmarks.export import ExportStats, document_record, span_record, values_agree
from src.detection_bench.benchmarks.registry import SPEC_BY_NAME, classify_benchmark_dir
from src.detection_bench.pii_quality.adapters.base import GOLD, IGNORE, RawDocument, RawSpan

NEMOTRON = SPEC_BY_NAME["nemotron_test"]
PRIVASIS = SPEC_BY_NAME["privasis_zero_hard"]
REDACT = SPEC_BY_NAME["redact_full"]
TEXT = "MARY Jones, born 1990-01-02, mail mary@example.com, ssn 123-45-6789."


def _doc(spans, text=TEXT, **kwargs):
    return RawDocument(dataset="nemotron", record_id="abc", text=text, spans=tuple(spans), **kwargs)


def test_value_comes_from_offsets_when_the_annotation_differs_only_in_case_or_type():
    span = RawSpan(label="first_name", value="Mary", start=0, end=4)
    assert span_record(span, TEXT, "nemotron") == {
        "start": 0, "end": 4, "label": "PERSON_NAME", "value": "MARY", "source_label": "first_name",
    }
    assert values_agree(1990, "1990") and values_agree(" mary ", "MARY")


def test_broken_annotations_are_dropped_and_counted():
    stats = ExportStats()
    spans = [
        RawSpan(label="first_name", value="MARY", start=0, end=4),
        RawSpan(label="first_name", value="TIME_BG(MARY", start=0, end=4),  # corrupted value
        RawSpan(label="ssn", value="123-45-6789", start=60, end=999),  # offsets past the text
        RawSpan(label="email", value="mary@example.com", start=None, end=None),  # no offsets
    ]
    record = document_record(_doc(spans), NEMOTRON, 0, stats)
    assert [s["label"] for s in record["spans"]] == ["PERSON_NAME"]
    assert stats.dropped_spans == 3


def test_duplicate_spans_collapse_and_labels_are_sorted_unique():
    stats = ExportStats()
    spans = [
        RawSpan(label="ssn", value="123-45-6789", start=56, end=67),
        RawSpan(label="social_security_number", value="123-45-6789", start=56, end=67),  # same eval label
        RawSpan(label="email", value="mary@example.com", start=34, end=50),
        RawSpan(label="first_name", value="MARY", start=0, end=4),
    ]
    record = document_record(_doc(spans), NEMOTRON, 7, stats)
    assert [s["start"] for s in record["spans"]] == [0, 34, 56], "spans come out in text order"
    assert record["labels"] == ["EMAIL", "PERSON_NAME", "SSN"]
    assert record["sample_id"] == record["user_id"] == "nemotron_test:abc"
    assert record["doc_idx"] == 7 and record["corpus"] == "nemotron_test" and record["template_ref"] is None
    assert stats.n_spans == 3 and stats.span_counts_by_label["SSN"] == 1


def test_ignore_spans_and_privasis_extras_are_carried():
    stats = ExportStats()
    text = "Contact João Silva at joao@x.org about the case."
    spans = [
        RawSpan(label="father", value="João Silva", start=8, end=18, extra={"section": "profile", "sanitization_option": "drop"}),
        RawSpan(label="witness_email", value="joao@x.org", start=22, end=32, annotation_set=IGNORE),
    ]
    doc = RawDocument(dataset="privasis_zero", record_id="r1", text=text, spans=tuple(spans), language="en")
    record = document_record(doc, PRIVASIS, 0, stats)
    (gold,) = record["spans"]
    assert gold["label"] == "PERSON_NAME" and gold["section"] == "profile" and gold["sanitization_option"] == "drop"
    assert [s["label"] for s in record["ignore_spans"]] == ["EMAIL"]
    assert record["spans"][0]["value"] == "João Silva"


def _at(text, value, label, **extra):
    start = text.index(value)
    return RawSpan(label=label, value=value, start=start, end=start + len(value), **extra)


def test_nested_same_label_spans_are_dropped_and_counted_when_the_spec_asks():
    stats = ExportStats()
    text = "Report by Mary Jones of 12 Oak Street, Springfield."
    disclosure = {"disclosed": "false", "disclosure_form": "partial", "sensitivity_tier": "HIGH"}
    spans = [
        _at(text, "Mary Jones", "Full_Name", extra=disclosure),
        _at(text, "Mary", "First_Given_Name"),  # inside the full name, same eval label: dropped
        _at(text, "Jones", "Last_Family_Name"),  # same
        _at(text, "Mary Jones", "Preferred_Name"),  # equal offsets, same eval label: deduplicated, not nested
        _at(text, "12 Oak Street, Springfield", "Address_Personal"),
        _at(text, "Springfield", "City"),  # inside the address, other eval label: kept
    ]
    doc = RawDocument(dataset="redact", record_id="0", text=text, spans=tuple(spans), language="fr_ca")
    record = document_record(doc, REDACT, 0, stats)
    assert [(s["value"], s["label"]) for s in record["spans"]] == [
        ("Mary Jones", "PERSON_NAME"), ("12 Oak Street, Springfield", "ADDRESS"), ("Springfield", "CITY"),
    ]
    assert stats.nested_spans_dropped == 2 and stats.n_spans == 3 and stats.dropped_spans == 0
    assert dict(stats.source_label_counts) == {"Full_Name": 1, "Address_Personal": 1, "City": 1}
    name = record["spans"][0]
    assert (name["disclosed"], name["disclosure_form"], name["sensitivity_tier"]) == ("false", "partial", "HIGH")
    assert "disclosed" not in record["spans"][2], "span extras only appear where the source set them"


def test_nested_spans_survive_on_specs_that_keep_them():
    stats = ExportStats()
    spans = [_at(TEXT, "MARY Jones", "name"), _at(TEXT, "MARY", "first_name")]
    record = document_record(_doc(spans), NEMOTRON, 0, stats)
    assert [s["value"] for s in record["spans"]] == ["MARY", "MARY Jones"], "text order: (start, end)"
    assert stats.nested_spans_dropped == 0


def test_classify_benchmark_dir():
    assert classify_benchmark_dir("redact_full") == ("redact", "full")
    assert classify_benchmark_dir("privasis_zero_hard") == ("privasis_zero", "hard")
    assert classify_benchmark_dir("pii_masking_300k_validation") == ("pii_masking_300k", "validation")
    assert classify_benchmark_dir("spy_legal") == ("spy", "legal")
    assert classify_benchmark_dir("spy_medical") == ("spy", "medical")
    assert classify_benchmark_dir("finer_test") == ("finer", "test")
    assert classify_benchmark_dir("external") is None


def test_privasis_export_strips_the_field_label_from_gold_spans():
    stats = ExportStats()
    text = "Sex: Male, Age: 64\nDate of Birth: 1959-06-20\n"
    spans = [
        _at(text, "Age: 64", "age", extra={"section": "profile"}),
        _at(text, "Date of Birth: 1959-06-20", "date_of_birth", extra={"section": "profile"}),
    ]
    doc = RawDocument(dataset="privasis_zero", record_id="r2", text=text, spans=tuple(spans), language="en")
    record = document_record(doc, PRIVASIS, 0, stats)
    assert [(s["value"], text[s["start"] : s["end"]]) for s in record["spans"]] == [
        ("64", "64"),
        ("1959-06-20", "1959-06-20"),
    ]
    assert record["spans"][1]["section"] == "profile"
    nemotron = document_record(_doc([RawSpan(label="first_name", value="MARY", start=0, end=4)]), NEMOTRON, 0, stats)
    assert nemotron["spans"][0]["value"] == "MARY", "the flag is per spec; Nemotron spans are untouched"
