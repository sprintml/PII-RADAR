"""Every gold span is re-anchored onto the PII value inside its annotated range before scoring."""

import json

import pytest

from src.detection_bench.benchmarks import eval as bench_eval
from src.detection_bench.benchmarks.eval import EVAL_VERSION, PRIMARY_TRACK, VALUE_TRACK
from src.detection_bench.benchmarks.gold_anchor import (
    MOVED,
    RELABELLED,
    RETIRED,
    UNCHANGED,
    UNEXTRACTED,
    anchor_record,
    anchor_record_spans,
    anchor_span,
    annotates_partial_disclosure,
    extract_value,
)
from src.detection_bench.pii_quality.taxonomy import Kind, kind_for


@pytest.mark.parametrize(
    ("label", "span_text", "value", "extracted"),
    [
        # Structured kinds: the extractor picks the value out of whatever surrounds it.
        ("AGE", "At 60", "60", True),
        ("AGE", "a 78-year-old devotee", "78", True),
        ("AGE", "31 añ", "31", True),
        ("AGE", "٢٢ سنة", "٢٢", True),
        ("AGE", "34 ปี", "34", True),
        ("AGE", "45", "45", True),
        ("AGE", "at the age of 81", "81", True),
        ("AGE", "Date of Birth: 1957-03-12 (Age 55)", "55", True),  # date pieces are not ages
        ("AGE", "My wife, who has been with me for 58 years", "58", True),
        ("DOB", "1957-03-12 (Age 55)", "1957-03-12", True),
        ("DOB", "a date of birth of May 21, 1957", "May 21, 1957", True),
        ("DOB", "30. Dezember 2000", "30. Dezember 2000", True),
        ("DOB", "His age (82)", "82", True),  # Privasis files ages under date_of_birth: the number, not a date
        ("DOB", "I am now 77 years old", "77", True),
        ("DOB", "two weeks ago", "two weeks ago", False),
        ("DATE", "1987.06.23.", "1987.06.23", True),
        ("DATE", "on September 19, 2016, at 14:27 PST", "September 19, 2016, at 14:27 PST", False),  # the time stays
        ("DATE", "Thu, 15 Nov 2023", "15 Nov 2023", True),
        ("EMAIL", "dewan.rahman84@gmail.com.", "dewan.rahman84@gmail.com", True),
        ("EMAIL", "(dr.janedoe@mail.org)", "dr.janedoe@mail.org", True),
        ("EMAIL", "aoife.o'connor@vitalcare.ie", "aoife.o'connor@vitalcare.ie", True),
        ("EMAIL", "my email hosie.abdullahi57@gmail.com", "hosie.abdullahi57@gmail.com", True),
        ("EMAIL", "k.weber+secure@techventures.de (PGP: 0xC8D45E67)", "k.weber+secure@techventures.de", True),
        ("EMAIL", '"beatriz..mendes"@techvision-pt.com', '"beatriz..mendes"@techvision-pt.com', True),
        ("EMAIL", 'MUQ@gmail.com"', "MUQ@gmail.com", True),
        ("PHONE", "01550.42659 ", "01550.42659", True),
        ("PHONE", "(408) 392-8715", "(408) 392-8715", True),
        ("PHONE", "+1-437-441-0301x1359", "+1-437-441-0301x1359", True),
        ("PHONE", "Tel: +49 (0) 30 1234567", "+49 (0) 30 1234567", True),
        ("PHONE", "20/967-3214", "20/967-3214", True),
        ("PHONE", "her personal mobile (+27 82 456 2398)", "+27 82 456 2398", True),
        ("PHONE", "1-800-FLOWERS", "1-800-FLOWERS", False),
        ("URL", "https://example.org/x).", "https://example.org/x", True),
        ("URL", "VK (https://vk.com/majken_vlkv)", "https://vk.com/majken_vlkv", True),
        ("URL", "Personal Website: https://www.aerolynsakurai.jp", "https://www.aerolynsakurai.jp", True),
        ("SSN", "SSN 123-45-6789", "123-45-6789", True),
        ("CREDIT_CARD", "card 5490 3479 1287 6543,", "5490 3479 1287 6543", True),
        ("IPV4", "IP 192.168.0.1.", "192.168.0.1", True),
        # A structured cut never splits a token.
        ("DOB", "May/46", "May/46", False),
        ("DOB", "1977-03-11T00:00:00", "1977-03-11T00:00:00", False),
        ("DATE", "September–October 2007", "September–October 2007", False),
        ("AGE", "saka75", "saka75", False),
        ("SSN", "492-62-8912D", "492-62-8912D", False),
        ("EMAIL", "katherinel@mabe92@gmail.com", "katherinel@mabe92@gmail.com", False),
        ("URL", "saje.mokhothu1944@gmail.com", "saje.mokhothu1944@gmail.com", False),
        # The word in front of an e-mail or URL hit may be part of the value.
        ("EMAIL", "eliadal bara@outlook.com", "eliadal bara@outlook.com", False),
        ("URL", "https://bluecrossblue shield.com", "https://bluecrossblue shield.com", False),
        # Digits left over after a structured cut mean the remainder was part of the value.
        ("DATE", "2024-01-15 08:34:22", "2024-01-15 08:34:22", False),
        ("DOB", "27e juni 2004", "27e juni 2004", False),
        ("DOB", "1978. május 23.", "1978. május 23.", False),
        ("DOB", "70 years, 7 months, 11 days", "70 years, 7 months, 11 days", False),
        ("DATE", "the next day at 13:30+03:00", "next day at 13:30+03:00", False),
        ("PHONE", "02-999-8888 ต่อ 204", "02-999-8888 ต่อ 204", False),
        ("PHONE", "+420 224 431 111, kl. 5423", "+420 224 431 111, kl. 5423", False),
        ("PHONE", "Contact: +962-6-462-9183 | dashaan1939@gmail.com", "Contact: +962-6-462-9183 | dashaan1939@gmail.com", False),
        ("CREDIT_CARD", "4825 3637 1199 0123 8911", "4825 3637 1199 0123 8911", False),
        ("PHONE", "+45 96 30 14 XX", "+45 96 30 14 XX", False),
        ("PHONE", "03 456 78 **", "03 456 78 **", False),
        ("PHONE", "🇺🇸 +1-347-882-4109", "+1-347-882-4109", True),
        # A year-less date is not an age; a bare number next to an age cue is.
        ("DATE", "26 mars", "26 mars", False),
        ("DATE", "Anfang Dez. 2022", "Dez. 2022", True),
        ("DOB", "6 months", "6 months", False),
        ("DOB", "7 PM", "7 PM", False),
        ("DOB", "Age: 89", "89", True),
        ("DOB", "28 Jahre alt", "28", True),
        # Names: honorifics off, particles, initials and suffixes kept.
        ("PERSON_NAME", "Dr. med. Stefan Weiß", "Stefan Weiß", False),
        ("PERSON_NAME", "Prof. Dr. Ayşe Karagöz", "Ayşe Karagöz", False),
        ("PERSON_NAME", "mr. J.P. van der Berg", "J.P. van der Berg", False),
        ("PERSON_NAME", "Mrs. Vernida Chikowore", "Vernida Chikowore", False),
        ("PERSON_NAME", "Erik Watkins Jr.", "Erik Watkins Jr.", False),
        ("PERSON_NAME", "Jane D.", "Jane D.", False),
        ("PERSON_NAME", "De Vries", "De Vries", False),
        ("PERSON_NAME", "Mary", "Mary", False),
        ("PERSON_NAME", "‘Makhotso Mokhothu", "Makhotso Mokhothu", False),
        ("PERSON_NAME", "'Solca'", "Solca", False),
        ("PERSON_NAME", "Ms. Uwimana's", "Uwimana's", False),
        ("PERSON_NAME", 'Joab"', "Joab", False),
        ("PERSON_NAME", '"Edebiyat ve Yankıları" (Literature and Its Echoes)', '"Edebiyat ve Yankıları" (Literature and Its Echoes)', False),
        ("PERSON_NAME", "...", "...", False),
        # Places, identifiers and organisations keep articles, letter codes, apostrophes and abbreviations.
        ("CITY", "The Hague", "The Hague", False),
        ("CITY", "Madrid,", "Madrid", False),
        ("CITY", "'s-Hertogenbosch", "'s-Hertogenbosch", False),
        ("STREET", "'t Harde", "'t Harde", False),
        ("ADDRESS", "146 County Rd 86,", "146 County Rd 86", False),
        ("ADDRESS", "1054 Budapest, Honvéd utca 17. 3/2.", "1054 Budapest, Honvéd utca 17. 3/2.", False),
        ("ADDRESS", "Kaiserswerther Str.", "Kaiserswerther Str.", False),
        ("LICENSE_PLATE", "AM 5321 J", "AM 5321 J", False),
        ("NATIONAL_ID", "AM 12345678901", "AM 12345678901", False),
        ("NATIONAL_ID", "PESEL 4201150XXXX", "PESEL 4201150XXXX", False),
        ("NATIONAL_ID", "***.456.789-**", "***.456.789-**", False),
        ("NATIONAL_ID", "***15-4***", "***15-4***", False),
        ("TAX_ID", "CZ78041****", "CZ78041****", False),
        ("IPV6", "2a02:4d60:1031:4c3f:85e1:1122:abcd::", "2a02:4d60:1031:4c3f:85e1:1122:abcd::", False),
        ("ORGANIZATION", "Harmony Products Inc.", "Harmony Products Inc.", False),
        ("ORGANIZATION", "Hartford Products Inc..", "Hartford Products Inc.", False),
        ("ORGANIZATION", "TeknoMarket A.Ş.", "TeknoMarket A.Ş.", False),
        ("ORGANIZATION", "OTP Bank Nyrt.", "OTP Bank Nyrt.", False),
        ("ORGANIZATION", "Marketing Innovations Kft.", "Marketing Innovations Kft.", False),
        ("ORGANIZATION", "The Boeing Company", "The Boeing Company", False),
        ("ORGANIZATION", "**TechNova Solutions**", "TechNova Solutions", False),
        ("ORGANIZATION", "ООО «СтройМонтаж»", "ООО «СтройМонтаж»", False),
        ("ORGANIZATION", "ЗАО 'Инфраструктура Плюс'", "ЗАО 'Инфраструктура Плюс'", False),
        ("PERSON_NAME", "Hylkén'", "Hylkén", False),
        ("CITY", "Barbaros Mah.", "Barbaros Mah.", False),
        ("CITY", "Липецкая обл.", "Липецкая обл.", False),
        ("OCCUPATION", "Dr.", "Dr.", False),
        ("OCCUPATION", "IT support", "IT support", False),
        ("TIME", "a quarter to four", "a quarter to four", False),
        ("GENDER", "male", "male", False),
        ("RELIGIOUS_BELIEF", "Müslüm...", "Müslüm", False),
        # Free-form secrets are never trimmed beyond whitespace; sentence buckets lose only edge punctuation.
        ("PASSWORD", "the cat!", "the cat!", False),
        ("OTHER_EVENT", "This booking is non-refundable.", "This booking is non-refundable", False),
        ("DATE", ",,,", ",,,", False),  # nothing would remain: the span stays as annotated
    ],
)
def test_extract_value_finds_the_value_inside_the_span(label, span_text, value, extracted):
    assert extract_value(label, span_text) == (value, extracted)
    assert value in span_text


def test_anchor_span_moves_the_offsets_and_keeps_the_axes():
    span = {"start": 10, "end": 15, "label": "AGE", "value": "At 60", "section": "profile"}
    assert anchor_span(span) == ({"start": 13, "end": 15, "label": "AGE", "value": "60", "section": "profile"}, True, False)
    clean = {"start": 0, "end": 4, "label": "PERSON_NAME", "value": "Mary"}
    anchored, moved, unextracted = anchor_span(clean)
    assert anchored is clean and not moved and not unextracted
    odd = {"start": 0, "end": 13, "label": "DOB", "value": "two weeks ago"}
    assert anchor_span(odd) == (odd, False, True)


def test_anchor_record_composes_with_the_privasis_prefix_strip_and_counts_changes():
    text = "Sex: Male, Age: 64. At 60 she moved."
    record = {
        "spans": [
            {"start": 11, "end": 18, "label": "AGE", "value": "Age: 64"},
            {"start": 20, "end": 25, "label": "AGE", "value": "At 60"},
            {"start": 5, "end": 9, "label": "GENDER", "value": "Male"},
        ]
    }
    assert [text[s["start"] : s["end"]] for s in record["spans"]] == [s["value"] for s in record["spans"]]
    anchored, changes = anchor_record(record, "privasis_zero_hard")
    assert [(s["start"], s["end"], s["value"]) for s in anchored["spans"]] == [(5, 9, "Male"), (16, 18, "64"), (23, 25, "60")]
    assert changes == {("AGE", MOVED): 2, ("GENDER", UNCHANGED): 1}
    # Without the prefix flag the extractor reaches the number on its own.
    assert [s["value"] for s in anchor_record_spans(record, "nemotron_test")["spans"]] == ["Male", "64", "60"]


def test_anchor_record_relabels_gold_from_the_source_label():
    """A 300k export labelled every DATE span DOB; the current taxonomy keeps only BOD there."""
    record = {
        "spans": [
            {"start": 0, "end": 10, "label": "DOB", "value": "1987-06-23", "source_label": "DATE"},
            {"start": 11, "end": 21, "label": "DOB", "value": "1961-02-01", "source_label": "BOD"},
            {"start": 22, "end": 30, "label": "DOB", "value": "1961-02-01"},
        ]
    }
    anchored, changes = anchor_record(record, "pii_masking_300k_validation")
    assert [s["label"] for s in anchored["spans"]] == ["DATE", "DOB", "DOB"]
    assert changes[("DATE", RELABELLED)] == 1 and sum(changes.values()) == 4
    assert kind_for("pii_masking_300k", "DATE") is Kind.DATE and kind_for("pii_masking_300k", "BOD") is Kind.DOB
    # The same span under a benchmark that already labelled its dates DATE, or one the registry does not know.
    nemotron = {"spans": [{"start": 0, "end": 10, "label": "DATE", "value": "1987-06-23", "source_label": "date"}]}
    assert anchor_record_spans(nemotron, "nemotron_test") is nemotron
    assert anchor_record_spans(record, "not_a_benchmark")["spans"][0]["label"] == "DOB"


def test_anchor_record_is_identity_on_clean_gold_and_dedupes_collapsed_spans():
    clean = {"spans": [{"start": 0, "end": 4, "label": "PERSON_NAME", "value": "Mary"}], "text": "Mary"}
    assert anchor_record_spans(clean, "nemotron_test") is clean
    assert anchor_record_spans({"spans": []}, "nemotron_test") == {"spans": []}
    collapsing = {
        "spans": [
            {"start": 0, "end": 5, "label": "AGE", "value": "At 60"},
            {"start": 3, "end": 5, "label": "AGE", "value": "60"},
        ]
    }
    anchored, changes = anchor_record(collapsing, "nemotron_test")
    assert anchored["spans"] == [{"start": 3, "end": 5, "label": "AGE", "value": "60"}]
    assert changes == {("AGE", MOVED): 1, ("AGE", UNCHANGED): 1}


def test_spans_without_offsets_are_kept_and_never_collapsed():
    record = {"spans": [{"label": "PERSON_NAME", "value": "Sam Lee"}, {"label": "PERSON_NAME", "value": "Sam Lee"}]}
    assert anchor_record_spans(record, "spy_legal") is record


def test_unextracted_is_counted_alongside_the_move():
    record = {"spans": [{"start": 0, "end": 22, "label": "DOB", "value": "born two weeks ago, ok"}]}
    _, changes = anchor_record(record, "nemotron_test")
    assert changes == {("DOB", MOVED): 1, ("DOB", UNEXTRACTED): 1}


def _file(tmp_path, scrubbed, *, benchmark="nemotron_test"):
    text = "Dear Mrs. Vernida Chikowore, at 60 you retire.\n"
    spans = [
        {"start": 5, "end": 27, "label": "PERSON_NAME", "value": "Mrs. Vernida Chikowore"},
        {"start": 29, "end": 34, "label": "AGE", "value": "at 60"},
    ]
    assert [text[s["start"] : s["end"]] for s in spans] == [s["value"] for s in spans]
    record = {"sample_id": "b:1", "user_id": "b:1", "text": text, "spans": spans, "ignore_spans": [], "scrubbed_text": scrubbed}
    path = tmp_path / benchmark / "documents.toy.jsonl"
    path.parent.mkdir()
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return path


def test_a_mask_over_the_value_alone_is_a_full_hit(tmp_path):
    masked = "Dear Mrs. [MASKED_PERSON_NAME], at [MASKED_AGE] you retire.\n"
    span_eval = bench_eval.evaluate_benchmark_file(_file(tmp_path, masked))["span_eval"]
    assert bench_eval.outcome_counts(span_eval, PRIMARY_TRACK) == {"PERSON_NAME": {"full": 1}, "AGE": {"full": 1}}
    assert span_eval["gold_anchor"] == {"PERSON_NAME|moved": 1, "AGE|moved": 1}


def test_a_surviving_value_behind_an_edited_lead_word_is_a_miss(tmp_path):
    rewritten = "Dear Vernida Chikowore, aged 60 you retire.\n"
    span_eval = bench_eval.evaluate_benchmark_file(_file(tmp_path, rewritten))["span_eval"]
    assert bench_eval.outcome_counts(span_eval, VALUE_TRACK) == {"PERSON_NAME": {"missed": 1}, "AGE": {"missed": 1}}


def test_gold_anchor_frame_reads_one_result_per_benchmark():
    results = [
        {"benchmark": "b", "span_eval": {"gold_anchor": {"AGE|moved": 3, "AGE|unchanged": 1, "DOB|unextracted": 2, "DOB|unchanged": 2}}},
        {"benchmark": "b", "span_eval": {"gold_anchor": {"AGE|moved": 3, "AGE|unchanged": 1}}},
    ]
    frame = bench_eval.gold_anchor_frame(results).set_index("label")
    assert frame.loc["AGE", ["n", "moved", "unextracted"]].tolist() == [4, 3, 0]
    assert frame.loc["AGE", "moved_share"] == pytest.approx(0.75)
    assert frame.loc["DOB", ["n", "moved", "unextracted"]].tolist() == [2, 0, 2]


@pytest.mark.parametrize(
    ("value", "partial"),
    [
        # REDACT annotates the bank's own redaction under CREDIT_CARD; none of these is a card number.
        ("HDFC ****4829", True),
        ("末尾4829", True),
        ("Visa se terminant par 4821", True),
        ("4821", True),
        ("**** **** **** 7291", True),
        ("5412-XXXX-XXXX-7891", True),
        ("หมายเลขท้าย 8974", True),
        # A card number stands inside these, however it is spelled or introduced.
        ("4532015112830366", False),
        ("4532 1234 5678 9012", False),
        ("Visa ending 4111-1111-1111-1142", False),
        ("3742 912345 67890", False),
        ("4l32-8l76-5l49-0023", False),  # REDACT's OCR noise: letter lookalikes still spell a full card
    ],
)
def test_annotates_partial_disclosure_reads_the_card_value(value, partial):
    assert annotates_partial_disclosure("CREDIT_CARD", value) is partial


def test_only_credit_card_spans_are_judged_for_partial_disclosure():
    # A masked phone tail still carries most of its digits, so it stays gold.
    assert not annotates_partial_disclosure("PHONE", "+45 96 30 14 XX")
    assert not annotates_partial_disclosure("NATIONAL_ID", "****4829")


def test_a_partial_card_span_is_retired_into_ignore_spans():
    record = {
        "spans": [
            {"start": 0, "end": 13, "label": "CREDIT_CARD", "value": "HDFC ****4829"},
            {"start": 20, "end": 36, "label": "CREDIT_CARD", "value": "4532015112830366"},
        ],
    }
    anchored, changes = anchor_record(record, "redact_full")
    assert [span["value"] for span in anchored["spans"]] == ["4532015112830366"]
    assert [span["value"] for span in anchored["ignore_spans"]] == ["HDFC ****4829"]
    assert changes == {("CREDIT_CARD", RETIRED): 1, ("CREDIT_CARD", UNCHANGED): 1}


def test_a_retired_span_leaves_the_denominator_without_costing_precision(tmp_path):
    text = "Card 4532015112830366, the other ends **** 4821 only.\n"
    spans = [
        {"start": 5, "end": 21, "label": "CREDIT_CARD", "value": "4532015112830366"},
        {"start": 38, "end": 47, "label": "CREDIT_CARD", "value": "**** 4821"},
    ]
    assert [text[s["start"] : s["end"]] for s in spans] == [s["value"] for s in spans]
    record = {"sample_id": "b:1", "user_id": "b:1", "text": text, "spans": spans, "ignore_spans": [],
              "scrubbed_text": "Card [MASKED_CREDIT_CARD], the other ends [MASKED_CREDIT_CARD] only.\n"}
    path = tmp_path / "redact_full" / "documents.toy.jsonl"
    path.parent.mkdir()
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    span_eval = bench_eval.evaluate_benchmark_file(path)["span_eval"]
    assert bench_eval.outcome_counts(span_eval, PRIMARY_TRACK) == {"CREDIT_CARD": {"full": 1}}
    assert span_eval["gold_anchor"] == {"CREDIT_CARD|unchanged": 1, "CREDIT_CARD|retired": 1}
    # The mask over the retired span is ignored, not charged: one detection, one true positive, no false positive.
    assert bench_eval.detection_prf(span_eval)["fp"] == 0


def test_gold_anchor_frame_reports_the_retired_spans_outside_n():
    results = [{"benchmark": "b", "span_eval": {"gold_anchor": {"CREDIT_CARD|unchanged": 1, "CREDIT_CARD|retired": 3}}}]
    row = bench_eval.gold_anchor_frame(results).set_index("label").loc["CREDIT_CARD"]
    assert row[["n", "retired", "non_pii"]].tolist() == [1, 3, 0]
    assert row["retired_share"] == pytest.approx(0.75)


def test_gold_anchor_frame_reports_the_non_pii_spans_outside_n():
    results = [{"benchmark": "b", "span_eval": {"gold_anchor": {"CITY|unchanged": 3, "CITY|non_pii": 1}}}]
    row = bench_eval.gold_anchor_frame(results).set_index("label").loc["CITY"]
    assert row[["n", "retired", "non_pii"]].tolist() == [3, 0, 1]
    assert row["non_pii_share"] == pytest.approx(0.25)


def test_eval_version_moved_past_the_prefix_only_rule():
    assert EVAL_VERSION >= 13
