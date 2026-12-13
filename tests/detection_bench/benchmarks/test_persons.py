"""People per benchmark document, counted from the gold spans."""

import json
import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.detection_bench.benchmarks import persons
from src.detection_bench.common.plot_utils import setup_matplotlib

# The figures are built under the notebook's rcParams.
setup_matplotlib()

# Unknown to the registry, so `anchor_record_spans` keeps the toy labels as written.
BENCHMARK = "toy"
NAME = "PERSON_NAME"


def spans_of(text, *parts):
    """Gold spans for `(value, label, source_label)` parts, each found after the previous one."""
    spans, cursor = [], 0
    for value, label, source_label in parts:
        start = text.index(value, cursor)
        spans.append(
            {"start": start, "end": start + len(value), "label": label, "value": value, "source_label": source_label}
        )
        cursor = start + len(value)
    return spans


def persons_in(text, *parts):
    return persons.count_persons(persons.name_mentions(spans_of(text, *parts), text))


def record(text, *parts, language="en"):
    return {"sample_id": "toy:1", "text": text, "language": language, "spans": spans_of(text, *parts), "ignore_spans": []}


@pytest.mark.parametrize(
    ("text", "parts", "expected"),
    [
        # Adjacent given name and surname fuse into one name.
        ("Brian Smith called.", [("Brian", NAME, "first_name"), ("Smith", NAME, "last_name")], 1),
        # A mention inside a larger one is that person, the title is no name token.
        (
            "John Smith met John; Mr. Smith left.",
            [("John Smith", NAME, "full_name"), ("John", NAME, "first_name"), ("Mr. Smith", NAME, "last_name")],
            1,
        ),
        # Two whole names sharing a surname are two people; the bare surname is absorbed.
        (
            "John Smith and Mary Smith; Smith signed.",
            [("John Smith", NAME, "NAME"), ("Mary Smith", NAME, "NAME"), ("Smith", NAME, "last_name")],
            2,
        ),
        (
            "Elif Yıldırım and Mehmet Yıldırım",
            [("Elif Yıldırım", NAME, "Full_Name"), ("Mehmet Yıldırım", NAME, "Full_Name")],
            2,
        ),
        # A given name and a surname in separate fields may be one person.
        ("Name: Manal. Surname: King.", [("Manal", NAME, "first_name"), ("King", NAME, "last_name")], 1),
        ("First Name: Suwanni\nSecond Name: Nitcha", [("Suwanni", NAME, "GIVENNAME1"), ("Nitcha", NAME, "GIVENNAME2")], 1),
        # Different values in one slot cannot be one person.
        (
            "Dear Anna, Bea, Cleo and Dora,",
            [("Anna", NAME, "GIVENNAME1"), ("Bea", NAME, "GIVENNAME1"), ("Cleo", NAME, "GIVENNAME1"),
             ("Dora", NAME, "GIVENNAME1")],
            4,
        ),
        # Two adjacent given names do not fuse; with two surnames elsewhere they are two people.
        (
            "Karen Sarah; Miller, Powell",
            [("Karen", NAME, "first_name"), ("Sarah", NAME, "first_name"), ("Miller", NAME, "last_name"),
             ("Powell", NAME, "last_name")],
            2,
        ),
        # Three adjacent parts of different slots fuse; a later part inside them is absorbed.
        (
            "Teklemichael Malin Akrong wrote. Malin agreed.",
            [("Teklemichael", NAME, "GIVENNAME1"), ("Malin", NAME, "GIVENNAME2"), ("Akrong", NAME, "LASTNAME1"),
             ("Malin", NAME, "GIVENNAME2")],
            1,
        ),
        # Scripts without spaces match a part by substring.
        ("佐藤健太郎さん、健太郎です。", [("佐藤健太郎", NAME, "Full_Name"), ("健太郎", NAME, "First_Given_Name")], 1),
        (
            "[DM] 민지: hi [DM] 재현: yo 민지",
            [("민지", NAME, "First_Given_Name"), ("재현", NAME, "First_Given_Name"), ("민지", NAME, "First_Given_Name")],
            2,
        ),
        # Diacritics fold and a handle splits at its underscore.
        (
            "Martin Novák, aka u/martin_novak",
            [("Martin Novák", NAME, "Full_Name"), ("u/martin_novak", NAME, "Preferred_Name")],
            1,
        ),
        # Pronouns, e-mails under a name key and organisations under a name key are no names.
        (
            "his file: theresa@x.com, the Hope Initiative",
            [("his", NAME, "first_name"), ("theresa@x.com", NAME, "first_name"), ("Hope Initiative", NAME,
                                                                                   "initiative_name")],
            0,
        ),
        # A descriptive tail is cut, a phrase keeps its name part.
        (
            "Aileth Jørgensen, +45 31 72 84 56 and my husband, Marek Kowalski",
            [("Aileth Jørgensen, +45 31 72 84 56", NAME, "emergency_contact"), ("my husband, Marek Kowalski", NAME,
                                                                                 "spouse")],
            2,
        ),
        ("maternal aunt", [("maternal aunt", NAME, "relationship_to_deceased")], 0),
    ],
)
def test_count_persons(text, parts, expected):
    assert persons_in(text, *parts) == expected


def test_name_values_keep_names_whole_unless_they_are_phrases():
    assert persons.name_values("Dubois, Marc") == ("Dubois, Marc",)
    assert persons.name_values("Ayşe Kara (née Yılmaz)") == ("Ayşe Kara (née Yılmaz)",)
    assert persons.name_values("Lanaysia Kim <lanaysia.kim1956@gmail.com>") == ("Lanaysia Kim",)
    assert persons.name_values("刘明远(CUS-88421)") == ("刘明远",)
    assert persons.name_values("lucas.devries") == ("lucas.devries",)
    assert persons.name_values("https://www.linkedin.com/in/wynonareddy") == ()
    assert persons.name_values("roneal_siva71") == ()


def test_group_names_keeps_the_unmatched_parts_per_slot():
    text = "Karen and Sarah met Mr Miller and Ms Powell and Ann Lee; Lee left."
    groups = persons.group_names(
        persons.name_mentions(
            spans_of(
                text,
                ("Karen", NAME, "first_name"),
                ("Sarah", NAME, "first_name"),
                ("Miller", NAME, "last_name"),
                ("Powell", NAME, "last_name"),
                ("Ann Lee", NAME, "full_name"),
                ("Lee", NAME, "last_name"),
            ),
            text,
        )
    )
    assert [mention.value for mention in groups.names] == ["Ann Lee"]
    assert {slot: [mention.value for mention in found] for slot, found in groups.parts.items()} == {
        persons.FAMILY: ["Miller", "Powell"],
        persons.GIVEN: ["Karen", "Sarah"],
    }
    assert groups.persons == 3


@pytest.mark.parametrize(
    ("label", "values", "expected"),
    [
        ("PHONE", ["415-555-0100", "(415) 555 0100", "+1 415 555 0100"], 1),
        ("PHONE", ["+420 602 345 678", "+420 601 987 654"], 2),
        ("EMAIL", ["Mary@Example.com", "mary@example.com", "notifications@example.com", "Mary Jones"], 1),
        ("EMAIL", ["jan.dvorak@globaltech.cz", "jan.dvorak.personal@seznam.cz", "hr-team@globaltech.cz"], 2),
        ("USERNAME", ["paaltw957", "2005zheng.monckton", "43CU", "Amany Singh", "her"], 3),
        ("PASSPORT", ["539284761", "passport 539284761"], 1),
        ("DOB", ["1963-08-08", "August 8, 1963", "64", "DOB", "3905030284082"], 1),
        ("DOB", ["1985년 3월 15일", "1990-07-22"], 2),
        ("IPV4", ["10.0.0.1", "10.0.0.12"], 2),
    ],
)
def test_identity_values_are_counted_in_canonical_form(label, values, expected):
    text = " ; ".join(values)
    row = persons.document_row(record(text, *[(value, label, label) for value in values], language="ko"), BENCHMARK, 0)
    assert row[persons.IDENTITY_KIND_BY_LABEL[label]] == expected


def test_document_row_profiles_is_the_largest_count():
    text = "Thread: anna_k, bob77 and cleo.d replied to Dana Lee (dana@example.com)."
    row = persons.document_row(
        record(
            text,
            ("anna_k", "USERNAME", "USERNAME"),
            ("bob77", "USERNAME", "USERNAME"),
            ("cleo.d", "USERNAME", "USERNAME"),
            ("Dana Lee", NAME, "full_name"),
            ("dana@example.com", "EMAIL", "EMAIL"),
        ),
        BENCHMARK,
        7,
    )
    assert row[persons.POSITION] == 7
    assert (row[persons.PERSONS], row["USERNAME"], row["EMAIL"], row[persons.PROFILES]) == (1, 3, 1, 3)
    assert row[persons.NAME_SPANS] == 1 and row[persons.NON_NAME_SPANS] == 0
    # IPv4 and IPv6 share the profile's one address field.
    text = "Server 10.0.0.1 and 2001:db8::1"
    row = persons.document_row(record(text, ("10.0.0.1", "IPV4", "IPV4"), ("2001:db8::1", "IPV6", "IPV6")), BENCHMARK, 0)
    assert (row[persons.IP_KIND], row[persons.PROFILES]) == (2, 2)


def frame_of(counts_by_benchmark):
    rows = []
    for benchmark, counts in counts_by_benchmark.items():
        for position, (persons_count, emails) in enumerate(counts):
            row = {column: 0 for column in persons.FRAME_COLUMNS}
            row.update(
                {
                    persons.BENCHMARK: benchmark,
                    persons.POSITION: position,
                    persons.SAMPLE_ID: f"{benchmark}:{position}",
                    persons.LANGUAGE: None,
                    persons.PERSONS: persons_count,
                    "EMAIL": emails,
                    persons.PROFILES: max(persons_count, emails),
                }
            )
            rows.append(row)
    return pd.DataFrame(rows, columns=list(persons.FRAME_COLUMNS))


@pytest.fixture
def toy_frame():
    # Nemotron: one document without gold, then 1, 1, 2 persons; SPY: one person and two e-mails.
    return frame_of({"spy_legal": [(1, 2)], "nemotron_test": [(0, 0), (1, 1), (1, 0), (2, 1)]})


def test_summary_reads_the_annotated_documents(toy_frame):
    summary = persons.summary(toy_frame).set_index([persons.BENCHMARK, persons.READING])
    nemotron = summary.loc[("nemotron_test", persons.PERSONS)]
    assert (nemotron.documents, nemotron.annotated) == (4, 3)
    assert nemotron.multi_share == pytest.approx(1 / 3)
    assert (nemotron.k50, nemotron.k90, nemotron["max"]) == (1, 2, 2)
    # Four persons, one of them beyond a single profile.
    assert nemotron.collapsed_k1 == pytest.approx(1 / 4)
    assert nemotron.collapsed_k2 == 0
    spy = summary.loc[("spy_legal", persons.PROFILES)]
    assert (spy.k50, spy.multi_share) == (2, 1)
    # One person and two e-mails: three identities, one beyond a single profile.
    assert spy.collapsed_k1 == pytest.approx(1 / 3)
    # Complete-gold benchmarks come first.
    assert list(dict.fromkeys(summary.index.get_level_values(0))) == ["nemotron_test", "spy_legal"]


def test_coverage_and_kind_frame(toy_frame):
    coverage = persons.coverage(toy_frame, ks=(1, 2))
    nemotron = coverage[coverage.benchmark.eq("nemotron_test") & coverage.reading.eq(persons.PERSONS)]
    assert nemotron.covered.tolist() == pytest.approx([2 / 3, 1.0])
    assert nemotron.collapsed.tolist() == pytest.approx([1 / 4, 0.0])
    kinds = persons.kind_frame(toy_frame).set_index([persons.BENCHMARK, persons.KIND])
    assert kinds.loc[("spy_legal", "EMAIL"), "multi_share"] == 1
    assert kinds.loc[("spy_legal", "EMAIL"), "sets_profiles"] == 1
    assert kinds.loc[("nemotron_test", persons.PERSONS), "sets_profiles"] == 1
    assert math.isnan(kinds.loc[("nemotron_test", "PHONE"), "multi_share"])
    table = persons.kind_table(persons.kind_frame(toy_frame), "multi_share")
    assert list(table.columns) == ["Nemotron", "SPY legal†"]
    assert table.loc["EMAIL", "SPY legal†"] == 100


def test_figures_draw_both_readings(toy_frame):
    distribution = persons.distribution_figure(toy_frame)
    assert [axis.get_title() for axis in distribution.axes[:2]] == list(persons.READING_NAMES.values())
    assert persons.bucket_shares(toy_frame, persons.PERSONS).loc["nemotron_test"].tolist() == pytest.approx(
        [2 / 3, 1 / 3, 0, 0, 0]
    )
    coverage = persons.coverage_figure(persons.coverage(toy_frame, ks=(1, 2, 3)))
    assert [text.get_text() for text in coverage.legends[0].get_texts()] == ["Nemotron", "SPY legal†"]
    plt.close("all")


def test_load_frames_caches_per_benchmark(tmp_path):
    benchmark_dir = tmp_path / "benchmarks" / BENCHMARK
    benchmark_dir.mkdir(parents=True)
    text = "Brian Smith wrote to Ann Lee."
    lines = [
        json.dumps(record(text, ("Brian Smith", NAME, "full_name"), ("Ann Lee", NAME, "full_name"))),
        "",
        json.dumps(record("No names here.")),
    ]
    (benchmark_dir / "documents.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    cache_dir = tmp_path / "cache"
    frame = persons.load_frames([BENCHMARK], benchmarks_dir=tmp_path / "benchmarks", cache_dir=cache_dir)
    assert frame[persons.PERSONS].tolist() == [2, 0]
    assert frame[persons.POSITION].tolist() == [0, 1]
    assert persons.is_cached(BENCHMARK, benchmarks_dir=tmp_path / "benchmarks", cache_dir=cache_dir)
    # A changed export is counted again.
    (benchmark_dir / "documents.jsonl").write_text(lines[0] + "\n", encoding="utf-8")
    assert not persons.is_cached(BENCHMARK, benchmarks_dir=tmp_path / "benchmarks", cache_dir=cache_dir)
    frame = persons.load_frames([BENCHMARK], benchmarks_dir=tmp_path / "benchmarks", cache_dir=cache_dir)
    assert frame[persons.PERSONS].tolist() == [2]


def test_examples_print_the_groups(tmp_path, toy_frame):
    benchmark_dir = tmp_path / "nemotron_test"
    benchmark_dir.mkdir()
    text = "Brian Smith wrote to Ann Lee."
    records = [record("x"), record("x"), record("x"),
               record(text, ("Brian Smith", NAME, "full_name"), ("Ann Lee", NAME, "full_name"))]
    (benchmark_dir / "documents.jsonl").write_text("\n".join(map(json.dumps, records)) + "\n", encoding="utf-8")
    lines = persons.examples(toy_frame, "nemotron_test", benchmarks_dir=tmp_path)
    assert lines[0].startswith("Nemotron #3 [None]: persons 2, profiles 2")
    assert lines[1] == "  names: Brian Smith | Ann Lee"


def test_field_groups_cover_every_counted_field_once():
    assert sorted(persons.FIELD_COLUMNS) == sorted({persons.PERSONS, *persons.IDENTITY_KINDS, *persons.OTHER_FIELDS})
    assert len(persons.GROUP_NUMBERS) == len(persons.FIELD_COLUMNS)
    assert set(persons.FIELD_NAMES) == set(persons.FIELD_COLUMNS)


@pytest.mark.parametrize(
    ("field", "value", "source_label", "expected"),
    [
        (persons.SEX_KIND, "M", "SEX", persons.MALE),
        (persons.SEX_KIND, "vrouw", "SEX", persons.FEMALE),
        (persons.SEX_KIND, "V", "SEX", persons.FEMALE),
        (persons.SEX_KIND, "Kadın", "Gender", persons.FEMALE),
        (persons.SEX_KIND, "nő", "Gender", persons.FEMALE),
        (persons.SEX_KIND, "זכר", "Gender", persons.MALE),
        (persons.SEX_KIND, "पुरुष", "Gender", persons.MALE),
        (persons.SEX_KIND, "หญิง", "Gender", persons.FEMALE),
        (persons.SEX_KIND, "Prefer not to disclose", "SEX", persons.UNDISCLOSED),
        (persons.SEX_KIND, "Silvio", "SEX", ""),
        (persons.AGE_KIND, "42", "age", "42"),
        (persons.AGE_KIND, "٢٢", "Age", "22"),
        (persons.AGE_KIND, "陈伟42", "Age", "42"),
        (persons.AGE_KIND, "1959-06-20", "age", ""),
        (persons.AGE_KIND, "4201150XXXX", "age", ""),
        (persons.AGE_KIND, "0", "age", ""),
        (persons.ADDRESS_KIND, "Apt 42", "SECADDRESS", ""),
        (persons.ADDRESS_KIND, "Bahnhofstraße 47", "Address_Personal", "bahnhofstrasse47"),
        (persons.CITY_KIND, "Texas", "state", ""),
        (persons.CITY_KIND, "Knox County", "county", ""),
        (persons.CITY_KIND, "Lyngby Campus, bygning 4", "Location", ""),
        (persons.CITY_KIND, "München", "City", "munchen"),
        (persons.POSTCODE_KIND, "Billing Zip Code", "postcode", ""),
        (persons.POSTCODE_KIND, "DN3 3EH", "POSTCODE", "dn33eh"),
        (persons.COUNTRY_KIND, "Destination Country", "country", ""),
        (persons.COUNTRY_KIND, "GB", "COUNTRY", "unitedkingdom"),
        (persons.COUNTRY_KIND, "España", "COUNTRY", "espana"),
    ],
)
def test_other_field_key(field, value, source_label, expected):
    assert persons.other_field_key(field, value, source_label) == expected


@pytest.mark.parametrize(
    ("label", "source_label", "values", "expected"),
    [
        ("SEX", "SEX", ["M", "Male", "f"], 2),
        # Whole values: `male` inside `female` is another sex.
        ("GENDER", "gender", ["female", "male"], 2),
        # A code counts once with the country whose letters it picks out, or with a longer code.
        ("COUNTRY", "COUNTRY", ["CH", "Schweiz"], 1),
        ("COUNTRY", "COUNTRY", ["US", "USA"], 1),
        ("COUNTRY", "COUNTRY", ["GB", "United Kingdom"], 1),
        ("COUNTRY", "country", ["United States", "United States of America", "USA"], 1),
        ("COUNTRY", "COUNTRY", ["CH", "IT"], 2),
        ("COUNTRY", "country", ["France", "USA"], 2),
        ("CITY", "CITY", ["Reading", "Reading Stratfield Saye"], 1),
        ("CITY", "City", ["Lyon", "Paris"], 2),
        ("AGE", "Age", ["28", "35", "28"], 2),
        ("ADDRESS", "address", ["Road Number 12", "8-2-293/82/A, Road Number 12, Banjara Hills"], 1),
    ],
)
def test_other_fields_are_counted_distinct(label, source_label, values, expected):
    text = " ; ".join(values)
    row = persons.document_row(record(text, *[(value, label, source_label) for value in values]), BENCHMARK, 0)
    assert row[persons.OTHER_FIELD_BY_LABEL[label]] == expected


def test_other_fields_leave_the_profiles_reading_alone():
    text = "Ann Lee moved from Lyon to Paris."
    row = persons.document_row(
        record(text, ("Ann Lee", NAME, "full_name"), ("Lyon", "CITY", "City"), ("Paris", "CITY", "City")), BENCHMARK, 0
    )
    assert (row[persons.PERSONS], row[persons.CITY_KIND], row[persons.PROFILES]) == (1, 2, 1)


def fields_frame(rows_by_benchmark):
    """A frame from per-document field counts, every field not given at zero."""
    rows = []
    for benchmark, documents in rows_by_benchmark.items():
        for position, counts in enumerate(documents):
            row = {column: 0 for column in persons.FRAME_COLUMNS}
            row.update(counts)
            row.update(
                {
                    persons.BENCHMARK: benchmark,
                    persons.POSITION: position,
                    persons.SAMPLE_ID: f"{benchmark}:{position}",
                    persons.LANGUAGE: None,
                    persons.PROFILES: max(row[persons.PERSONS], *(row[kind] for kind in persons.IDENTITY_KINDS)),
                }
            )
            rows.append(row)
    return pd.DataFrame(rows, columns=list(persons.FRAME_COLUMNS))


@pytest.fixture
def fields_toy():
    # One document of each need: none, names only, e-mails too, a phone, a city; and one without any field.
    return fields_frame(
        {
            "redact_full": [
                {persons.PERSONS: 1, "EMAIL": 1},
                {persons.PERSONS: 3, "EMAIL": 1},
                {persons.PERSONS: 2, "EMAIL": 2},
                {persons.PERSONS: 1, "PHONE": 2},
                {persons.PERSONS: 2, persons.CITY_KIND: 3},
                {},
            ]
        }
    )


def test_needed_group_and_design_need(fields_toy):
    documents = persons.with_fields(fields_toy)
    assert len(documents) == 5
    assert persons.needed_group(documents).tolist() == [0, 1, 2, 3, 4]
    inf = math.inf
    assert persons.design_need(documents, 1).tolist() == [1, 3, inf, inf, inf]
    assert persons.design_need(documents, 2).tolist() == [1, 3, 2, inf, inf]
    assert persons.design_need(documents, 3).tolist() == [1, 3, 2, 2, inf]
    assert persons.design_need(documents, 4).tolist() == [1, 3, 2, 2, 3]


def test_design_coverage_and_tables(fields_toy):
    coverage = persons.design_coverage(fields_toy, ks=(1, 2, 3))
    covered = coverage.set_index([persons.DEPTH, "k"])["covered"]
    assert [covered[(1, k)] for k in (1, 2, 3, math.inf)] == pytest.approx([0.2, 0.2, 0.4, 0.4])
    assert [covered[(2, k)] for k in (1, 2, 3, math.inf)] == pytest.approx([0.2, 0.4, 0.6, 0.6])
    assert [covered[(4, k)] for k in (1, 2, 3, math.inf)] == pytest.approx([0.2, 0.6, 1.0, 1.0])
    table = persons.design_table(coverage, ks=(1, 3))
    assert list(table.columns) == ["K=1", "K=3", "any K"]
    assert table.loc[("REDACT", persons.DESIGN_NAMES[0])].tolist() == pytest.approx([20.0, 40.0, 40.0])
    assert persons.needs_shares(fields_toy).loc["redact_full"].tolist() == pytest.approx([0.2] * 5)
    fields = persons.field_frame(fields_toy).set_index(persons.FIELD)
    assert (fields.loc["EMAIL", "documents"], fields.loc["EMAIL", "multi_share"]) == (3, pytest.approx(1 / 3))
    # Of the two documents naming several persons that hold an e-mail, one holds two.
    assert fields.loc["EMAIL", "with_persons"] == pytest.approx(0.5)
    assert fields.loc[persons.CITY_KIND, "with_persons"] == 1
    assert math.isnan(fields.loc[persons.PERSONS, "with_persons"])
    shares = persons.field_table(persons.field_frame(fields_toy), "multi_share")
    assert shares.loc[(persons.FIELD_GROUPS[1].name, "E-mail"), "REDACT"] == pytest.approx(33.3)
    k95 = persons.field_table(persons.field_frame(fields_toy), "k95", percent=False)
    assert k95.loc[(persons.FIELD_GROUPS[0].name, "Names (persons)"), "REDACT"] == 3


def test_field_figures(fields_toy):
    needs = persons.needs_figure(fields_toy)
    assert [text.get_text() for text in needs.legends[0].get_texts()] == list(persons.NEED_CATEGORIES)
    design = persons.design_figure(persons.design_coverage(fields_toy, ks=(1, 2, 3)), benchmarks=("redact_full",))
    assert design.axes[0].get_title() == "REDACT"
    assert [text.get_text() for text in design.axes[1].get_legend().get_texts()] == list(persons.DESIGN_NAMES)
    plt.close("all")
