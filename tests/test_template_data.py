"""Rendering contract of the template-profile cache.

Mapped placeholders become profile edits whichever persona the corpus
attributed them to; unmapped ones return to their template value and are
copied; the whole document is rendered, whatever its length; the addresses,
states and birth dates a document writes are drawn per document and shared by
both sides of the pair; and the cache loads through its own reader alone.
"""

import json
import random
import re
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from src.edit_regen.data.profiles.synthesis import gazetteer_path
from src.edit_regen.data.templates import (
    ALL_LANGUAGES,
    PREVIOUS_TEMPLATE_ALGORITHM,
    TEMPLATE_ALGORITHM,
    CachedTextProfileTemplateDataset,
    build_template_profile_cache,
    cache_directory_name,
)
from src.edit_regen.data.templates.addresses import (
    ADDRESS_SHAPES,
    address_groups,
    address_shape,
    address_shapes,
    compose_address,
    country_value,
    has_short_country,
    state_value,
)
from src.edit_regen.data.templates.dates import (
    NUMERIC_FORMATS,
    date_formats,
    english_ordinal,
    render_date,
)
from src.edit_regen.data.templates.insertion import IP_PLACEHOLDER, MIN_WORDS_FROM_PII, insert_ip_slot
from src.edit_regen.data.templates.planning import Slot, mapped_field, plan_template, required_fields
from src.edit_regen.data.templates.subdivisions import (
    SUBDIVISION_CODES,
    normalize_subdivision,
    short_subdivision,
    strip_subdivision_type,
)
from src.edit_regen.data.templates.values import slot_value

# Every profile a build draws goes through `resample_profile_city`, which reads
# the pinned GeoNames snapshot under the gitignored data/ tree.
needs_gazetteer = pytest.mark.skipif(
    not gazetteer_path().is_file(),
    reason=f"the pinned GeoNames snapshot is not at {gazetteer_path()}",
)


def _span(start, end, type_, value, persona=1, *, label=None):
    return dict(start=start, end=end, type=type_, source_label=label or type_, value=value,
                persona=persona)


def _kept(start, end, label, value, persona=1):
    return dict(start=start, end=end, label=label, value=value, persona=persona)


# --------------------------------------------------------------------------
# Planning
# --------------------------------------------------------------------------


def test_every_mapped_placeholder_is_an_edit_whoever_it_belongs_to():
    """Personas are not told apart: only unmapped types return to their value."""
    template = "Patient <FULL_NAME> saw Dr <FULL_NAME> at <TIME>."
    spans = [_span(8, 19, "FULL_NAME", "Ann Lee", 1),
             _span(27, 38, "FULL_NAME", "Bob Roy", 2),
             _span(42, 48, "TIME", "14:05", 1)]
    text, slots, counts = plan_template(template, spans, [])

    assert [slot.pii_type for slot in slots] == ["name", "name"]
    assert [slot.original for slot in slots] == ["Ann Lee", "Bob Roy"]
    assert counts["unmapped_TIME"] == 1
    assert text[slots[0].start:slots[0].end] == "<FULL_NAME>"
    assert text.endswith("at 14:05.")


def test_birth_cue_turns_a_date_into_a_date_of_birth():
    labelled = "Date of Birth: <DATE>"
    plain = "Appointment on <DATE>"
    span = dict(start=15, end=21, type="DATE", value="1/2/1980", persona=1)
    assert mapped_field(span, labelled) == "date_of_birth"
    assert mapped_field(dict(span, start=15, end=21), plain) is None


@pytest.mark.parametrize("language,label", [
    ("de", "Geburtsdatum: "), ("es", "Fecha de nacimiento: "), ("pl", "Data urodzenia: "),
    ("ja", "生年月日: "), ("el", "Ημερομηνία γέννησης: "), ("vi", "Ngày sinh: "),
])
def test_the_birth_cue_reads_the_documents_own_language(language, label):
    template = f"{label}<DATE>"
    start = template.index("<DATE>")
    span = dict(start=start, end=start + 6, type="DATE", value="1/2/1980", persona=1)
    assert mapped_field(span, template, language) == "date_of_birth"
    # A row with no language tries every vocabulary at once, so it fires too.
    assert mapped_field(span, template, None) == "date_of_birth"
    # An unrelated language's stems do not.
    assert mapped_field(span, template, "en") is None or language == "en"


def test_the_birth_cue_reads_after_the_date_and_the_line_above_a_bare_value():
    trailing = "<DATE> (date of birth)"
    above = "<birth_date>\n  <DATE>"
    for template in (trailing, above):
        start = template.index("<DATE>")
        span = dict(start=start, end=start + 6, type="DATE", value="1/2/1980", persona=1)
        assert mapped_field(span, template, "en") == "date_of_birth"


def test_a_building_number_and_a_street_are_two_slots_of_their_own():
    template = "<ADDRESS_BUILDINGNUM> <ADDRESS_STREET>"
    spans = [_span(0, 21, "ADDRESS_BUILDINGNUM", "12"),
             _span(22, 38, "ADDRESS_STREET", "High St")]
    _, slots, _ = plan_template(template, spans, [])
    assert [slot.pii_type for slot in slots] == ["building_number", "street"]
    assert required_fields("street") == ("address",)
    assert required_fields("building_number") == ("address",)


def test_a_bare_place_name_annotated_as_an_address_is_planned_as_a_city():
    template = "Lives in <ADDRESS>."
    spans = [_span(9, 18, "ADDRESS", "Manitowish")]
    _, slots, counts = plan_template(template, spans, [])
    assert [slot.pii_type for slot in slots] == ["city"]
    assert counts["address_subpart_as_city"] == 1
    # Anything with a digit, or more than two words, stays a whole address.
    _, whole, _ = plan_template(template, [_span(9, 18, "ADDRESS", "5 High St")], [])
    assert [slot.pii_type for slot in whole] == ["full_address"]


def test_kept_age_and_sex_become_slots():
    template = "Age: 46, Sex: F"
    kept = [_kept(5, 7, "AGE", "46"), _kept(14, 15, "SEX", "F")]
    _, slots, _ = plan_template(template, [], kept)
    assert [slot.pii_type for slot in slots] == ["age", "sex"]
    # A kept item the 10M schema has no field for is copy supervision.
    _, none, _ = plan_template(template, [], [_kept(0, 3, "TIME", "14:05")])
    assert none == []
    # Each corpus spells the IP label its own way; both are the one field.
    for label in ("IP_ADDRESS", "IPV4"):
        _, ip, _ = plan_template("IP: 10.0.0.1", [], [_kept(4, 12, label, "10.0.0.1")])
        assert [slot.pii_type for slot in ip] == ["ip_address"], label


# --------------------------------------------------------------------------
# Addresses and states
# --------------------------------------------------------------------------

BR_PROFILE = dict(
    profile_id="pr_0001", region="BR", given_name="Ana", last_name="Souza",
    address="Alameda Lagoa Real, 217, 46425-000, Lagoa Real, Brazil",
    city="Lagoa Real", state="Bahia", postcode="46425-000", country="Brazil",
    date_of_birth="1980-05-17", sex="female", age="45",
)


def test_the_profile_keeps_its_whole_address_and_the_template_cuts_the_parts():
    """The pool's address is left alone; the shape decides what reaches the text."""
    assert BR_PROFILE["address"].endswith("46425-000, Lagoa Real, Brazil")
    assert slot_value(BR_PROFILE, Slot(0, 1, "street", "High St")) == "Alameda Lagoa Real"
    assert slot_value(BR_PROFILE, Slot(0, 1, "building_number", "12")) == "217"
    assert compose_address(BR_PROFILE, "{street_line}") == "217 Alameda Lagoa Real"
    assert compose_address(BR_PROFILE, "{street} {building_number}") == "Alameda Lagoa Real 217"
    assert (compose_address(BR_PROFILE, "{street_line}, {postcode}, {city}, {country}")
            == "217 Alameda Lagoa Real, 46425-000, Lagoa Real, Brazil")
    # An `<ADDRESS_STREET>` whose original carried a number keeps that shape.
    assert slot_value(BR_PROFILE, Slot(0, 1, "street", "12 High St")) == "217 Alameda Lagoa Real"


def test_a_state_is_written_short_only_when_the_document_says_so():
    assert state_value(BR_PROFILE, shorten=False) == "Bahia"
    assert state_value(BR_PROFILE, shorten=True) == "BA"
    assert compose_address(BR_PROFILE, "{street_line}, {city}, {state} {postcode}",
                           shorten_state=True).endswith("Lagoa Real, BA 46425-000")
    # A state with no short form is written in full whatever the draw said.
    unknown = {**BR_PROFILE, "state": "Nowhere Land"}
    assert state_value(unknown, shorten=True) == "Nowhere Land"


def test_a_country_is_written_as_its_code_only_when_the_document_says_so():
    """The code is the row's own `region`, so nothing here can contradict it."""
    assert country_value(BR_PROFILE, shorten=False) == "Brazil"
    assert country_value(BR_PROFILE, shorten=True) == "BR"
    assert has_short_country(BR_PROFILE)
    assert compose_address(BR_PROFILE, "{street_line}, {postcode}, {city}, {country}",
                           shorten_country=True).endswith("Lagoa Real, BR")
    assert slot_value(BR_PROFILE, Slot(0, 1, "country", "Spain"),
                      shorten_country=True) == "BR"
    # A row that already writes the code has no shorter form to draw, so a
    # document holding it never counts as one that could have shortened.
    already = {**BR_PROFILE, "country": "BR"}
    assert not has_short_country(already)
    assert country_value(already, shorten=True) == "BR"
    # Neither has one whose region is not a country code.
    assert not has_short_country({**BR_PROFILE, "region": ""})


@pytest.mark.parametrize("region,name,expected", [
    ("US", "Texas", "TX"), ("AU", "New South Wales", "NSW"), ("DE", "Bayern", "BY"),
    ("DE", "Bavaria", "BY"), ("BR", "São Paulo", "SP"), ("BR", "Sao Paulo", "SP"),
    ("FR", "Île-de-France", "IDF"), ("PL", "Łódź Voivodeship", "LD"),
    ("GB", "England", "ENG"), ("SE", "Västra Götaland", "O"),
])
def test_official_codes_are_matched_accent_and_case_folded(region, name, expected):
    assert short_subdivision(region, name) == expected
    assert short_subdivision(region, name.upper()) == expected
    assert short_subdivision("ZZ", name) in (None, strip_subdivision_type(name))


@pytest.mark.parametrize("name,expected", [
    ("Provincie Noord-Brabant", "Noord-Brabant"), ("Kanton Zürich", "Zürich"),
    ("Region Hovedstaden", "Hovedstaden"), ("Canton de Genève", "Genève"),
    ("Co. Cork", "Cork"), ("Bahia", None),
])
def test_a_redundant_type_word_is_a_short_form_of_its_own(name, expected):
    assert strip_subdivision_type(name) == expected


def test_the_code_table_still_covers_the_pool_it_was_written_for():
    """A re-exported pool that renamed its states must not shorten silently."""
    shard = Path("/storage4/scronion/dataset_training/profiles/parquet/part-00000-of-00016.parquet")
    if not shard.is_file():
        pytest.skip(f"the pool shard is not at {shard}")
    table = pq.read_table(shard, columns=["region", "state"])
    seen = {(region, state) for region, state in
            zip(table["region"].to_pylist(), table["state"].to_pylist()) if state}
    covered = sum(1 for region, state in seen if short_subdivision(region, state))
    # The nine `ours` regions are the ones the table was written against; a
    # rename shows up here long before it shows up as a flat `state_shortened`.
    assert covered / len(seen) > 0.75, sorted(
        f"{region} {state}" for region, state in seen if not short_subdivision(region, state)
    )


def test_address_shape_is_drawn_once_and_shared_by_both_profiles():
    slots = [Slot(0, 5, "full_address", "12 High St")]
    other = {**BR_PROFILE, "profile_id": "pr_0002", "city": "Salvador",
             "address": "Rua Nova, 9, 40000-000, Salvador, Brazil",
             "postcode": "40000-000"}
    shapes = address_shapes(random.Random(7), slots, BR_PROFILE, other)
    assert shapes[0] in dict(ADDRESS_SHAPES)
    assert address_shapes(random.Random(7), slots, BR_PROFILE, other) == shapes


def test_one_shape_is_drawn_per_annotated_address_not_per_slot():
    """Privasis annotates one address in several surface variants."""
    slots = [Slot(0, 5, "full_address", "12 High St"),
             Slot(6, 11, "full_address", "12 High St, Apt 4, Leeds"),
             Slot(12, 17, "full_address", "9 Other Rd"),
             Slot(18, 23, "city", "Leeds")]
    groups = address_groups(slots)
    assert groups[0] == groups[1] and groups[2] not in (groups[0], None) and groups[3] is None
    shapes = address_shapes(random.Random(3), slots, BR_PROFILE)
    assert shapes[0] == shapes[1] and shapes[3] is None


def test_address_shapes_are_weighted_towards_the_bare_street():
    rng = random.Random(11)
    drawn = [address_shape(rng, BR_PROFILE) for _ in range(2000)]
    assert drawn.count("{street_line}") > drawn.count("{street_line}\n{postcode} {city}")


# --------------------------------------------------------------------------
# Birth-date formats
# --------------------------------------------------------------------------


def test_every_language_offers_the_six_numeric_layouts_and_ten_of_its_own():
    for language in ("en", "de", "fr", "es", "pl", "hu", "vi", "ja", "ko", "zz"):
        layouts = date_formats(language)
        assert len(layouts) == 16
        assert layouts[:6] == NUMERIC_FORMATS
        rendered = {render_date(17, 5, 1992, layout, language=language) for layout in layouts}
        assert len(rendered) > 8


@pytest.mark.parametrize("language,expected", [
    ("en", "17 May 1992"), ("de", "17. Mai 1992"), ("es", "17 de mayo de 1992"),
    ("pl", "17 maja 1992"), ("ja", "1992年5月17日"), ("ko", "1992년 5월 17일"),
    ("hu", "1992. május 17."), ("vi", "ngày 17 tháng 5 năm 1992"),
])
def test_a_localized_layout_names_the_month_in_the_documents_language(language, expected):
    assert render_date(17, 5, 1992, date_formats(language)[6], language=language) == expected


def test_english_ordinals_follow_the_last_digit_and_the_teens():
    assert [f"{n}{english_ordinal(n)}" for n in (1, 2, 3, 4, 11, 12, 13, 21, 22, 23, 31)] == [
        "1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "23rd", "31st"]


def test_a_date_slot_renders_the_drawn_layout_and_falls_back_verbatim():
    slot = Slot(0, 5, "date_of_birth", "1/2/1980")
    assert slot_value(BR_PROFILE, slot, date="17 May 1992") == "17 May 1992"
    # `date=None` is what the build passes when either side would not parse.
    assert slot_value(BR_PROFILE, slot) == "1980-05-17"


# --------------------------------------------------------------------------
# Output naming
# --------------------------------------------------------------------------


def test_the_cache_directory_names_only_the_options_that_differ():
    assert cache_directory_name().endswith("openpii_privasis_en_v7")
    assert cache_directory_name(language=ALL_LANGUAGES).endswith(
        "openpii_privasis_multilingual_v7")
    assert cache_directory_name(language=ALL_LANGUAGES, renders_per_document=4).endswith(
        "openpii_privasis_multilingual_v7_x4")
    assert cache_directory_name(upsample_factor=6, seed=7, limit_per_source=500).endswith(
        "openpii_privasis_en_v7_upsample6_seed7_limit500")
    assert cache_directory_name(sources=("openpii",), language="de").endswith("openpii_de_v7")


    assert cache_directory_name(language=ALL_LANGUAGES, insert_ip=True,
                                sample_documents=100_000).endswith(
        "openpii_privasis_multilingual_v7_ip_n100000")


# --------------------------------------------------------------------------
# IP insertion
# --------------------------------------------------------------------------


def _planned(template, types, language="en"):
    spans = []
    for type_ in types:
        start = template.index(f"<{type_}>", spans[-1]["end"] if spans else 0)
        spans.append(_span(start, start + len(type_) + 2, type_, "x"))
    text, slots, _ = plan_template(template, spans, [], language=language)
    return text, slots


def _insertions(text, slots, seeds=range(300)):
    for seed in seeds:
        yield insert_ip_slot(text, slots, rng=random.Random(seed))


def _word_gap(text, slots):
    """Words strictly between the IP slot and the nearest other slot."""
    words = [(match.start(), match.end()) for match in re.finditer(r"\S+", text)]
    ip = next(i for i, (a, b) in enumerate(words) if any(
        a <= slot.start < b for slot in slots if slot.pii_type == "ip_address"))
    others = [next(i for i, (a, b) in enumerate(words) if a <= slot.start < b)
              for slot in slots if slot.pii_type != "ip_address"]
    return min(abs(word - ip) - 1 for word in others)


def test_an_inserted_ip_is_one_more_slot_and_every_other_slot_still_holds_its_placeholder():
    text, slots = _planned("One two three four five six seven eight nine ten.\n"
                           "Name: <FULL_NAME>\nEmail: <EMAIL>\nCall <PHONE> today.",
                           ["FULL_NAME", "EMAIL", "PHONE"])
    for new_text, new_slots in _insertions(text, slots):
        assert [slot.pii_type for slot in new_slots].count("ip_address") == 1
        assert len(new_slots) == len(slots) + 1
        assert new_slots == sorted(new_slots, key=lambda slot: slot.start)
        kept = [slot for slot in new_slots if slot.pii_type != "ip_address"]
        assert [new_text[slot.start:slot.end] for slot in kept] == [
            text[slot.start:slot.end] for slot in slots]
        ip = next(slot for slot in new_slots if slot.pii_type == "ip_address")
        assert new_text[ip.start:ip.end] == IP_PLACEHOLDER
        assert _word_gap(new_text, new_slots) >= MIN_WORDS_FROM_PII


def test_the_ip_stands_in_front_of_a_word_five_words_clear_of_every_slot():
    words = [*(f"a{i}" for i in range(10)), "<PHONE>", *(f"b{i}" for i in range(12)),
             "<EMAIL>", *(f"c{i}" for i in range(10))]
    text, slots = _planned(" ".join(words), ["PHONE", "EMAIL"])
    positions = set()
    for new_text, new_slots in _insertions(text, slots):
        ip = next(slot for slot in new_slots if slot.pii_type == "ip_address")
        # Taking the placeholder and its space back out gives the template.
        assert new_text[:ip.start] + new_text[ip.end + 1:] == text
        assert new_text[ip.end] == " "
        assert ip.start == 0 or new_text[ip.start - 1].isspace()
        assert _word_gap(new_text, new_slots) >= MIN_WORDS_FROM_PII
        positions.add(ip.start)
    # The phone is word 10 and the email word 23: in front of a0..a5, b5..b7
    # (words 16..18) or c5..c9 (29..33) leaves five words on each side.
    starts = [match.start() for match in re.finditer(r"\S+", text)]
    assert positions == {starts[i] for i in (*range(6), 16, 17, 18, *range(29, 34))}
    dense, dense_slots = _planned("Please call <PHONE> or write to <EMAIL> before noon.",
                                  ["PHONE", "EMAIL"])
    with pytest.raises(ValueError):
        insert_ip_slot(dense, dense_slots, rng=random.Random(0))


# --------------------------------------------------------------------------
# End to end
# --------------------------------------------------------------------------

POOL_COLUMNS = ("profile_id", "region", "sex", "given_name", "last_name", "email",
                "date_of_birth", "age", "city", "state", "postcode", "country", "address",
                "national_id", "tax_id", "passport", "driver_license", "credit_card_number",
                "card_expiry", "cvv", "phone_number", "ip_address")
# Real subdivisions, so the state shortening has something to shorten.
BR_STATES = ("Bahia", "Minas Gerais", "Sao Paulo", "Parana")


def _profile(subset, index):
    city, country, postcode = f"City{index}", f"Country{index}", f"{10000 + index}"
    # The `profiles` subset states the whole address the pool writes; mockaroo
    # states `number street` and no tail at all.
    address = (f"Rua {index}, {index + 1}, {postcode}, {city}, {country}"
               if subset == "profiles" else f"{index + 1} Street {index}")
    return dict(
        profile_id=f"{subset[:2]}_{index:04d}", region="BR" if subset == "profiles" else "XX",
        sex=("male", "female", "non-binary")[index % 3],
        given_name=f"Given{index}", last_name=f"Last{index}", email=f"user{index}@example.org",
        date_of_birth=f"1980-01-{index % 28 + 1:02d}", age=str(20 + index), city=city,
        state=(BR_STATES[index % len(BR_STATES)] if subset == "profiles"
               else None if index % 2 else f"State{index}"),
        postcode=None if subset != "profiles" and index % 2 else postcode, country=country,
        address=address, national_id=f"NID{index:06d}", tax_id=f"TAX{index:06d}",
        passport=f"P{index:07d}", driver_license=f"DL{index:06d}",
        credit_card_number=f"4000{index:012d}", card_expiry="01/30", cvv="123",
        phone_number=f"+1 555 {index:04d}", ip_address=f"10.0.0.{index % 250}",
    )


def _write_pool(root, subset, count):
    rows = [_profile(subset, index) for index in range(count)]
    table = pa.Table.from_pylist(
        rows, schema=pa.schema([pa.field(name, pa.string()) for name in POOL_COLUMNS]))
    directory = root / subset / "parquet"
    directory.mkdir(parents=True)
    pq.write_table(table.slice(0, count // 2), directory / "part-00000.parquet")
    pq.write_table(table.slice(count // 2), directory / "part-00001.parquet")


def _write_templates(root, source, rows):
    schema = pa.schema([
        pa.field("source", pa.string()), pa.field("source_id", pa.string()),
        pa.field("row_idx", pa.int64()), pa.field("language", pa.string()),
        pa.field("script", pa.string()), pa.field("template", pa.string()),
        pa.field("spans", pa.list_(pa.struct([
            pa.field("start", pa.int32()), pa.field("end", pa.int32()),
            pa.field("type", pa.string()), pa.field("source_label", pa.string()),
            pa.field("value", pa.string()), pa.field("persona", pa.int16())]))),
        pa.field("kept_pii", pa.list_(pa.struct([
            pa.field("start", pa.int32()), pa.field("end", pa.int32()),
            pa.field("label", pa.string()), pa.field("value", pa.string()),
            pa.field("persona", pa.int16())]))),
        pa.field("unlocated", pa.list_(pa.struct([
            pa.field("key", pa.string()), pa.field("type", pa.string()),
            pa.field("value", pa.string())]))),
        pa.field("possible_leak", pa.bool_()), pa.field("n_masked", pa.int32()),
    ])
    directory = root / source / "parquet"
    directory.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), directory / "part-00000.parquet")


def _template_rows():
    long_body = "Notes: " + ("The quick brown fox jumps over the lazy dog. " * 300)
    form = ("Registration\nName: <FULL_NAME>\nDate of Birth: <DATE>\nAge: 46\nSex: F\n"
            "Address: <ADDRESS_BUILDINGNUM> <ADDRESS_STREET>, <ADDRESS_CITY> "
            "<ADDRESS_ZIPCODE>\nState: <ADDRESS_STATE>\nEmail: <EMAIL>\n"
            "Referee: <FULL_NAME>\n")
    form_spans = []
    for type_, value, persona in [("FULL_NAME", "Ann Lee", 1), ("DATE", "1/2/1980", 1),
                                  ("ADDRESS_BUILDINGNUM", "12", 1),
                                  ("ADDRESS_STREET", "High St", 1),
                                  ("ADDRESS_CITY", "Leeds", 1), ("ADDRESS_ZIPCODE", "LS1", 1),
                                  ("ADDRESS_STATE", "West Yorkshire", 1),
                                  ("EMAIL", "ann@x.org", 1), ("FULL_NAME", "Bob Roy", 2)]:
        start = form.index(f"<{type_}>", form_spans[-1]["end"] if form_spans else 0)
        form_spans.append(_span(start, start + len(type_) + 2, type_, value, persona))
    kept = [_kept(form.index("46"), form.index("46") + 2, "AGE", "46"),
            _kept(form.index("Sex: F") + 5, form.index("Sex: F") + 6, "SEX", "F")]

    def row(source, idx, template, spans, kept_pii=(), language="en", leak=False):
        return dict(source=source, source_id=f"{source}{idx}", row_idx=idx, language=language,
                    script="Latn", template=template, spans=spans, kept_pii=list(kept_pii),
                    unlocated=[], possible_leak=leak, n_masked=len(spans))

    rows = [row("openpii", 0, form, form_spans, kept)]
    # Long document, rendered whole.
    long_template = long_body + "Contact <FULL_NAME> at <PHONE>."
    start = long_template.index("<FULL_NAME>")
    rows.append(row("openpii", 1, long_template, [
        _span(start, start + 11, "FULL_NAME", "Ann Lee"),
        _span(long_template.index("<PHONE>"), long_template.index("<PHONE>") + 7,
              "PHONE", "555")]))
    # A document annotating nobody but a third party is still an edit here.
    rows.append(row("openpii", 2, "Referral from Dr <FULL_NAME>.",
                    [_span(17, 28, "FULL_NAME", "Bob Roy", 0)]))
    # No mapped PII at all: skipped. Wrong language / leak flag: filtered out.
    rows.append(row("openpii", 3, "Seen at <TIME>.", [_span(8, 14, "TIME", "14:05")]))
    rows.append(row("openpii", 4, "Nom: <FULL_NAME>", [_span(5, 16, "FULL_NAME", "Jean")],
                    language="fr"))
    rows.append(row("openpii", 5, "Name: <FULL_NAME>", [_span(6, 17, "FULL_NAME", "Ann Lee")],
                    leak=True))
    return rows


def _build(tmp_path, cache, **overrides):
    pool_root, templates_root = tmp_path / "pool", tmp_path / "templates"
    if not pool_root.exists():
        _write_pool(pool_root, "profiles", 40)
        _write_pool(pool_root, "mockaroo_profiles", 40)
        _write_templates(templates_root, "openpii", _template_rows())
    return build_template_profile_cache(
        cache_path=cache, templates_root=templates_root, sources=("openpii",),
        profile_root=pool_root, profile_cache=None, validation_size=4, split_seed=1,
        validation_percent=0, workers=1, chunk_size=2, **overrides,
    )


@needs_gazetteer
def test_build_and_load_miniature_cache(tmp_path):
    from src.edit_regen.config.arguments import QWEN_REPOSITORY, QWEN_REVISION
    from src.edit_regen.models.regen import RegenTokenizer

    cache = tmp_path / "cache"
    manifest = _build(tmp_path, cache)

    assert manifest["split_counts"] == {"train": 3, "validation": 0}
    assert manifest["skipped"] == {"no_mapped_pii": 1}
    assert manifest["upsample_factor"] == 10
    assert 1 <= manifest["max_required_upsample_factor"] <= 10
    assert manifest["filled"]["unmapped_TIME"] == 1
    assert manifest["statistics"]["train"]["max_source_tokens"] > 2500
    assert manifest["algorithm"] == TEMPLATE_ALGORITHM

    tokenizer = RegenTokenizer.from_pretrained(QWEN_REPOSITORY, revision=QWEN_REVISION,
                                               local_files_only=True)
    dataset = CachedTextProfileTemplateDataset(cache_path=cache, split="train",
                                               tokenizer=tokenizer)
    assert dataset.carries_edit_spans and dataset.profile_prefix
    assert len(dataset) == 3
    by_document = {row["document_id"]: row for row in (dataset[index] for index in range(3))}

    form = by_document["openpii:0:openpii0"]
    assert form["user_id"] != form["label_user_id"]
    assert {span["pii_type"] for span in form["char_spans"]} == {
        "name", "date_of_birth", "street", "building_number", "city", "postcode",
        "state", "email", "age", "sex"}
    # Both names are edits: this build tells no personas apart.
    assert "Referee: Bob Roy" not in form["source_text"]
    for row in by_document.values():
        # The profile prefix is masked out of the labels and closed by one EOS.
        assert row["labels"][:row["profile_length"]] == [-100] * row["profile_length"]
        assert row["input_ids"][row["profile_length"] - 1] == tokenizer.eos_token_id
        assert row["input_ids"].index(tokenizer.eos_token_id) == row["profile_length"] - 1
        document = row["input_ids"][row["profile_length"]:]
        spliced, cursor = [], 0
        for edit in row["edit_spans"]:
            spliced.extend(document[cursor:edit["source_start"]])
            spliced.extend(edit["target_ids"])
            cursor = edit["source_end"]
        spliced.extend(document[cursor:])
        assert spliced == row["target_input_ids"]


@needs_gazetteer
def test_the_profile_prefix_states_the_whole_address_the_document_cuts_from(tmp_path):
    cache = tmp_path / "cache"
    _build(tmp_path, cache)
    dataset = CachedTextProfileTemplateDataset(cache_path=cache, split="train")
    row = next(dataset[index] for index in range(len(dataset))
               if dataset[index]["document_id"] == "openpii:0:openpii0")
    from src.edit_regen.config.arguments import QWEN_REPOSITORY, QWEN_REVISION
    from src.edit_regen.models.regen import RegenTokenizer

    tokenizer = RegenTokenizer.from_pretrained(QWEN_REPOSITORY, revision=QWEN_REVISION,
                                               local_files_only=True)
    prefix = tokenizer.decode(row["input_ids"][:row["profile_length"] - 1])
    # `address:<street>, <number>, <postcode>, <city>, <country>` -- the pool's
    # own five parts, restated city and country included.
    address = prefix.split("address:")[1].split(";")[0]
    assert address.count(",") == 4


@needs_gazetteer
def test_a_document_writes_one_date_layout_on_both_sides_of_the_pair(tmp_path):
    cache = tmp_path / "cache"
    manifest = _build(tmp_path, cache)
    statistics = manifest["statistics"]["train"]
    assert statistics["date_slots"] == 1
    assert sum(value for key, value in statistics.items()
               if key.startswith("date_format_") and key != "date_format_fallback") == 1

    dataset = CachedTextProfileTemplateDataset(cache_path=cache, split="train")
    row = next(dataset[index] for index in range(len(dataset))
               if dataset[index]["document_id"] == "openpii:0:openpii0")
    span = next(span for span in row["char_spans"] if span["pii_type"] == "date_of_birth")
    source = row["source_text"][span["source_start"]:span["source_end"]]
    target = row["target_text"][span["target_start"]:span["target_end"]]
    # The pool writes every fixture date as `1980-01-NN`, so both sides differ
    # only in the day, and the one layout the document drew is the one layout
    # that reproduces each of them from its own day.
    assert source != target
    shared = [layout for layout in date_formats("en")
              if any(render_date(day, 1, 1980, layout, language="en") == source
                     for day in range(1, 29))
              and any(render_date(day, 1, 1980, layout, language="en") == target
                      for day in range(1, 29))]
    assert shared, (source, target)


@needs_gazetteer
def test_states_are_shortened_in_a_share_of_documents_and_counted(tmp_path):
    manifest = _build(tmp_path, tmp_path / "cache", renders_per_document=24)
    statistics = manifest["statistics"]["train"]
    assert statistics["state_slots"] >= 24
    # 40% of documents shorten; over 24 renders of the one stateful template
    # both outcomes have to show up, and neither may exceed the total.
    assert 0 < statistics["state_shortened"] < statistics["state_slots"]


@needs_gazetteer
def test_all_languages_renders_every_language_the_shards_carry(tmp_path):
    """`language=all` keeps the non-English rows the default build filters out."""
    manifest = _build(tmp_path, tmp_path / "cache", language=ALL_LANGUAGES)
    assert manifest["split_counts"] == {"train": 4, "validation": 0}
    assert manifest["templates"]["language"] == ALL_LANGUAGES
    statistics = manifest["statistics"]["train"]
    assert statistics["documents_language_en"] == 3
    assert statistics["documents_language_fr"] == 1
    # The manifest records the inventory of every language it actually wrote.
    assert set(manifest["templates"]["date_formats"]["by_language"]) == {"en", "fr"}

    dataset = CachedTextProfileTemplateDataset(cache_path=tmp_path / "cache", split="train")
    french = next(dataset[index] for index in range(len(dataset))
                  if dataset[index]["document_id"] == "openpii:4:openpii4")
    assert french["source_text"].startswith("Nom: ") and french["edit_spans"]


@needs_gazetteer
def test_renders_per_document_pairs_each_template_with_fresh_profiles(tmp_path):
    once = _build(tmp_path, tmp_path / "once", language=ALL_LANGUAGES)
    four = _build(tmp_path, tmp_path / "four", language=ALL_LANGUAGES, renders_per_document=4)
    assert four["split_counts"] == {split: 4 * count
                                    for split, count in once["split_counts"].items()}
    assert four["templates"]["renders_per_document"] == 4

    rows = {row["document_id"]: row for row in
            (CachedTextProfileTemplateDataset(cache_path=tmp_path / "four", split="train")[index]
             for index in range(four["split_counts"]["train"]))}
    single = {row["document_id"]: row for row in
              (CachedTextProfileTemplateDataset(cache_path=tmp_path / "once", split="train")[index]
               for index in range(once["split_counts"]["train"]))}
    for document_id, row in single.items():
        # The first render is the single-render build, seed for seed.
        assert rows[document_id]["label_profile_id"] == row["label_profile_id"]
        assert rows[document_id]["target_text"] == row["target_text"]
        renders = [rows[f"{document_id}#{replica}"] for replica in range(1, 4)]
        assert len({render["label_profile_id"] for render in renders} |
                   {row["label_profile_id"]}) == 4
    # A cache records its mixture, and a run naming another one is refused:
    # its benchmarks would score a taxonomy this cache never trained.
    from types import SimpleNamespace

    assert once["mixture"] == "v7"
    CachedTextProfileTemplateDataset(args=SimpleNamespace(mixture="v7"),
                                     cache_path=tmp_path / "once", split="train")
    with pytest.raises(RuntimeError, match="data.mixture='benchmaxx'"):
        CachedTextProfileTemplateDataset(args=SimpleNamespace(mixture="benchmaxx"),
                                         cache_path=tmp_path / "once", split="train")


@needs_gazetteer
def test_a_sampled_ip_build_renders_the_draw_with_one_ip_edit_per_document(tmp_path):
    manifest = _build(tmp_path, tmp_path / "ip", language=ALL_LANGUAGES, insert_ip=True,
                      sample_documents=3)
    sample = manifest["templates"]["sample_documents"]
    # Six rows, one flagged as a leak: five eligible, three drawn, and a drawn
    # row with no mapped PII is skipped rather than replaced.
    assert (sample["count"], sample["eligible"]) == (3, 5)
    assert "no label" in manifest["templates"]["ip_insertion"]["policy"]
    written = manifest["split_counts"]["train"]
    skipped = manifest["skipped"]
    assert written == 3 - skipped.get("no_mapped_pii", 0) - skipped.get("no_ip_position", 0)
    statistics = manifest["statistics"].get("train", {})
    assert statistics.get("ip_inserted", 0) == written
    dataset = CachedTextProfileTemplateDataset(cache_path=tmp_path / "ip", split="train")
    for index in range(len(dataset)):
        row = dataset[index]
        assert row["document_id"].endswith("+ip")
        assert [span["pii_type"] for span in row["char_spans"]].count("ip_address") == 1
        assert IP_PLACEHOLDER not in row["source_text"] + row["target_text"]
        # Span-level detection scoring reads one span per PII, and those spans
        # cover exactly the tokens `pii_positions` flattens.
        assert row["pii_spans"]["ip_address"]
        assert {pii_type: sorted({p for span in spans for p in span})
                for pii_type, spans in row["pii_spans"].items()} == {
            pii_type: sorted(set(positions))
            for pii_type, positions in row["pii_positions"].items()}
    # Without the insertion the same build writes no IP edit at all.
    plain = _build(tmp_path, tmp_path / "plain", language=ALL_LANGUAGES)
    assert plain["templates"]["ip_insertion"] is None
    assert "field_ip_address" not in plain["statistics"]["train"]


@needs_gazetteer
def test_the_position_cap_and_the_frame_budget_drop_documents(tmp_path):
    capped = _build(tmp_path, tmp_path / "capped", max_document_tokens=256)
    assert capped["skipped"]["document_too_long"] >= 1
    narrow = _build(tmp_path, tmp_path / "narrow", upsample_factor=1, max_document_tokens=0)
    assert narrow["skipped"]["replacement_too_long"] >= 1


@needs_gazetteer
def test_the_reader_refuses_every_other_generation(tmp_path):
    cache = tmp_path / "cache"
    _build(tmp_path, cache)
    recorded = json.loads((cache / "manifest.json").read_text())

    def with_algorithm(algorithm):
        (cache / "manifest.json").write_text(json.dumps({**recorded, "algorithm": algorithm}))
        return CachedTextProfileTemplateDataset(cache_path=cache, split="train")

    for algorithm in ("template-profile-text-prefix-v3", "template-profile-independent-spans-v6",
                      "template-profile-per-persona-v7", "natural-profile-independent-spans-v2"):
        with pytest.raises(RuntimeError, match="algorithm"):
            with_algorithm(algorithm)
    assert len(with_algorithm(TEMPLATE_ALGORITHM)) == 3
    # The mixture before the postal forms were widened shares this row layout
    # exactly, so it stays loadable as the control a comparison needs.
    assert len(with_algorithm(PREVIOUS_TEMPLATE_ALGORITHM)) == 3


def test_the_previous_mixture_is_selectable_but_never_the_default():
    """A run can ask for the v6 corpus; nothing composes it without asking."""
    tasks = yaml.safe_load(Path("config/tasks/template_profiles.yaml").read_text())
    for split in ("train", "validation"):
        entry = tasks[f"template_profile_multilingual_v6_{split}"]
        assert entry["cache_path"].endswith("openpii_privasis_multilingual_v6")
        assert entry["split"] == split
        # The current tasks of the same name must not have followed it back.
        assert tasks[f"template_profile_multilingual_{split}"]["cache_path"].endswith(
            "openpii_privasis_multilingual_v7")
    group = yaml.safe_load(
        Path("config/run/data/conditioned/templates_multilingual_v6.yaml").read_text())
    assert group["tasks"] == ["template_profile_multilingual_v6_train"]
    assert group["eval_tasks"] == ["template_profile_multilingual_v6_validation"]
    # No preset names it: reaching it takes `data/conditioned=templates_multilingual_v6`.
    for preset in Path("config/run/preset/regen").glob("*.yaml"):
        assert "templates_multilingual_v6" not in preset.read_text()


def _data_group_overrides(preset_path):
    """The `/data/conditioned` option each preset's defaults list names, if any."""
    defaults = yaml.safe_load(preset_path.read_text()).get("defaults", [])
    return [entry[key] for entry in defaults if isinstance(entry, dict)
            for key in entry if key.endswith("/data/conditioned")]


def test_the_ip_top_up_is_its_own_cache_and_only_its_group_trains_on_it():
    tasks = yaml.safe_load(Path("config/tasks/template_profiles.yaml").read_text())
    for split in ("train", "validation"):
        entry = tasks[f"template_profile_multilingual_ip_{split}"]
        assert entry["cache_path"].endswith("openpii_privasis_multilingual_v7_ip_n100000")
        assert "--insert-ip --sample-documents 100000" in entry["precompute_command"]
    group = yaml.safe_load(
        Path("config/run/data/conditioned/templates_multilingual_ip.yaml").read_text())
    assert group["tasks"] == ["template_profile_multilingual_train",
                              "template_profile_multilingual_ip_train"]
    assert group["eval_tasks"] == ["template_profile_multilingual_validation"]
    only = yaml.safe_load(
        Path("config/run/data/conditioned/templates_multilingual_ip_inserted.yaml").read_text())
    assert only["tasks"] == ["template_profile_multilingual_ip_train"]
    # The mixture plus the top-up is `ip_regen_lora`'s, trained from scratch; the
    # IP-inserted set alone is the fine-tuning preset's, which starts from a
    # trained checkpoint it must be given.
    by_preset = {path.stem: _data_group_overrides(path)
                 for path in Path("config/run/preset/regen").glob("*.yaml")}
    assert {name for name, groups in by_preset.items()
            if any(group.startswith("templates_multilingual_ip") for group in groups)} == {
        "text_profile_ctc_multilingual_lora_ip_finetune", "ip_regen_lora"}
    assert by_preset["ip_regen_lora"] == ["templates_multilingual_ip"]
    preset = yaml.safe_load(Path(
        "config/run/preset/regen/text_profile_ctc_multilingual_lora_ip_finetune.yaml"
    ).read_text())
    assert by_preset["text_profile_ctc_multilingual_lora_ip_finetune"] == [
        "templates_multilingual_ip_inserted"]
    # A fine-tune starts from a trained checkpoint; the preset names one.
    assert preset["model"]["architecture"]["pretrained_ckpt_path"]
    # Both IP groups score the top-up's own validation split: held-out
    # templates, with every PII an edit and one inserted IP each.
    for data in (group, only):
        assert data["ip_eval_tasks"] == ["template_profile_multilingual_ip_validation"]
    assert preset["trainer"]["learning_rate"] < 1e-4
    assert preset["trainer"]["decoder_lora_learning_rate"] < 3e-4


def test_the_cli_derives_the_output_name_and_records_its_arguments(monkeypatch):
    """One entrypoint builds every cache; its options name the directory."""
    from src.edit_regen.data.commands import precompute_template_profiles as command

    recorded: dict = {}

    def fake_build(**kwargs):
        recorded.update(kwargs)
        return {"statistics": {}, "max_required_upsample_factor": 1, "upsample_factor": 10,
                "skipped": {}}

    monkeypatch.setattr(command, "build_template_profile_cache", fake_build)
    monkeypatch.setattr(sys, "argv", ["precompute_template_profiles", "--workers", "8",
                                      "--language", "all", "--renders-per-document", "4"])
    command.main()
    assert recorded["cache_path"].endswith("openpii_privasis_multilingual_v7_x4")
    assert recorded["build_command"] == (
        "bash bash_scripts/regen/precompute_template_profiles.bash "
        "--workers 8 --language all --renders-per-document 4"
    )

    monkeypatch.setattr(sys, "argv", ["precompute_template_profiles", "--output", "cache dir"])
    command.main()
    assert recorded["cache_path"] == "cache dir"

    monkeypatch.setattr(sys, "argv", ["precompute_template_profiles", "--source", "bogus"])
    with pytest.raises(SystemExit):
        command.main()


@needs_gazetteer
def test_the_reader_can_cut_the_profile_prefix_for_the_unconditioned_ablation(tmp_path):
    """The same rows from the document on; only a model without the prefix reads them."""
    from types import SimpleNamespace

    from src.edit_regen.config.arguments import QWEN_REPOSITORY, QWEN_REVISION
    from src.edit_regen.data.factory import DataMode, build_data_bundle
    from src.edit_regen.models.regen import RegenTokenizer

    cache = tmp_path / "cache"
    _build(tmp_path, cache)
    with_prefix = CachedTextProfileTemplateDataset(cache_path=cache, split="train")
    without = CachedTextProfileTemplateDataset(cache_path=cache, split="train",
                                               profile_prefix=False)
    assert with_prefix.profile_prefix and not without.profile_prefix
    assert len(without) == len(with_prefix) == 3
    for index in range(len(without)):
        row, cut = with_prefix[index], without[index]
        start = row["profile_length"]
        assert cut["input_ids"] == row["input_ids"][start:]
        assert cut["labels"] == row["labels"][start:] and -100 not in cut["labels"]
        assert cut["length"] == len(cut["input_ids"]) == without.sequence_lengths[index]
        assert cut["profile_length"] == 0
        # Spans were in document coordinates all along, so they still splice.
        assert cut["edit_spans"] == row["edit_spans"]
        spliced, cursor = [], 0
        for edit in cut["edit_spans"]:
            spliced.extend(cut["input_ids"][cursor:edit["source_start"]])
            spliced.extend(edit["target_ids"])
            cursor = edit["source_end"]
        spliced.extend(cut["input_ids"][cursor:])
        assert spliced == cut["target_input_ids"]

    tokenizer = RegenTokenizer.from_pretrained(QWEN_REPOSITORY, revision=QWEN_REVISION,
                                               local_files_only=True)
    catalog = {"cut": {"_target_": "src.edit_regen.data.templates.CachedTextProfileTemplateDataset",
                       "cache_path": str(cache), "split": "train", "profile_prefix": False}}
    bundle = build_data_bundle(SimpleNamespace(tasks=["cut"]), tokenizer,
                               mode=DataMode.PROFILE_CONDITIONED_REGEN, catalog=catalog,
                               upsample_factor=10, profile_prefix=False)
    assert len(bundle.dataset) == 3
    with pytest.raises(ValueError, match="does not carry"):
        build_data_bundle(SimpleNamespace(tasks=["cut"]), tokenizer,
                          mode=DataMode.PROFILE_CONDITIONED_REGEN, catalog=catalog,
                          upsample_factor=10, profile_prefix=True)


def test_the_ablation_caches_are_the_mixture_at_another_factor_or_without_its_prefix():
    """Each ablation task names the cache its build writes, or the mixture's own."""
    tasks = yaml.safe_load(Path("config/tasks/template_profiles.yaml").read_text())
    for factor in (3, 5):
        for stem, flags in (("multilingual", dict(language="all")),
                            ("multilingual_ip", dict(language="all", insert_ip=True,
                                                     sample_documents=100000))):
            name = cache_directory_name(upsample_factor=factor, **flags)
            for split in ("train", "validation"):
                entry = tasks[f"template_profile_{stem}_upsample{factor}_{split}"]
                assert entry["cache_path"] == name and entry["split"] == split
                assert f"--upsample-factor {factor}" in entry["precompute_command"]
    for stem in ("multilingual", "multilingual_ip"):
        for split in ("train", "validation"):
            cut = tasks[f"template_profile_{stem}_no_profile_{split}"]
            full = tasks[f"template_profile_{stem}_{split}"]
            assert cut["profile_prefix"] is False
            assert {k: v for k, v in cut.items() if k != "profile_prefix"} == full


def test_benchmaxx_edits_the_v2_types_and_v7_still_copies_them():
    from src.edit_regen.data.contracts import BENCHMAXX_TAXONOMY_FIELDS
    from src.edit_regen.data.templates.planning import span_fields

    template = "<USERNAME> <URL> <OCCUPATION> <EMPLOYER> <GENERIC_ID> <IBAN> <ORGANIZATION>"
    values = ["jdoe", "https://a.b", "Nurse", "Acme", "EMP-1", "DE89", "City Bank"]
    spans, cursor = [], 0
    for token, value in zip(template.split(), values, strict=True):
        start = template.index(token, cursor)
        spans.append(_span(start, start + len(token), token[1:-1], value))
        cursor = start + len(token)
    _, slots, counts = plan_template(
        template, spans, [], fields=span_fields(BENCHMAXX_TAXONOMY_FIELDS))
    assert [slot.pii_type for slot in slots] == [
        "username", "url", "occupation", "employer", "generic_id", "iban"]
    assert counts["unmapped_ORGANIZATION"] == 1
    _, v7, v7_counts = plan_template(template, spans, [])
    assert v7 == [] and v7_counts["unmapped_USERNAME"] == 1


def test_benchmaxx_caches_name_themselves_and_refuse_v1_templates(tmp_path):
    from src.edit_regen.data.templates.build import require_template_version

    tasks = yaml.safe_load(Path("config/tasks/template_profiles.yaml").read_text())
    for split in ("train", "validation"):
        assert tasks[f"template_profile_multilingual_benchmaxx_{split}"]["cache_path"].endswith(
            Path(cache_directory_name(language=ALL_LANGUAGES, mixture="benchmaxx")).name)
        assert tasks[f"template_profile_multilingual_benchmaxx_ip_{split}"]["cache_path"].endswith(
            Path(cache_directory_name(language=ALL_LANGUAGES, mixture="benchmaxx",
                                      insert_ip=True, sample_documents=100000)).name)
    # The default mixture keeps its name.
    assert cache_directory_name(language=ALL_LANGUAGES).endswith(
        "openpii_privasis_multilingual_v7")
    for source, version in (("openpii", 2), ("privasis", None)):
        (tmp_path / source).mkdir()
        manifest = {} if version is None else {"template_version": version}
        (tmp_path / source / "manifest.json").write_text(json.dumps(manifest))
    require_template_version(tmp_path, ("openpii",), "benchmaxx")
    require_template_version(tmp_path, ("privasis",), "v7")
    with pytest.raises(ValueError, match="template_version 2"):
        require_template_version(tmp_path, ("openpii", "privasis"), "benchmaxx")


# --------------------------------------------------------------------------
# Several persons, several prefix profiles
# --------------------------------------------------------------------------


def test_order_personas_are_read_only_when_asked_and_an_unowned_slot_is_refused():
    from src.edit_regen.data.templates.planning import UnownedSlot

    template = "<FULL_NAME> wrote to <FULL_NAME> on <DATE>."
    spans = [_span(0, 11, "FULL_NAME", "Ann Lee", 1), _span(21, 32, "FULL_NAME", "Bob Roy", 2),
             _span(36, 42, "DATE", "1/2/2020", 0)]
    _, folded, _ = plan_template(template, spans, [])
    assert [slot.persona for slot in folded] == [1, 1]
    _, slots, counts = plan_template(template, spans, [], personas=True)
    assert [slot.persona for slot in slots] == [1, 2]
    # An event date is persona 0 and filled, never a slot.
    assert counts["unmapped_DATE"] == 1
    with pytest.raises(UnownedSlot):
        plan_template(template, [_span(0, 11, "FULL_NAME", "Ann Lee", 0)], [], personas=True)


def test_two_persons_addresses_never_share_a_layout_group():
    slots = [Slot(0, 5, "full_address", "12 High St", 1),
             Slot(6, 11, "full_address", "12 High St, Leeds", 2),
             Slot(12, 17, "full_address", "12 High St, Leeds", 2)]
    groups = address_groups(slots)
    assert groups[0] != groups[1] and groups[1] == groups[2]


def _person_twins():
    """Multiperson twins of the fixture rows: the form as two persons, plus a five-person row."""
    rows = {row["row_idx"]: dict(row) for row in _template_rows()}
    form = rows[0]
    # The referee is the second person; everything else is the first's.
    form["spans"] = [dict(span, persona=2 if span["value"] == "Bob Roy" else 1)
                     for span in form["spans"]]
    form["kept_pii"] = [dict(kept, persona=1) for kept in form["kept_pii"]]
    form["persons"] = 2
    template = "; ".join(f"<FULL_NAME> (<PHONE>)" for _ in range(5)) + "."
    spans, cursor = [], 0
    for person in range(1, 6):
        for type_, value in (("FULL_NAME", f"Name {person}"), ("PHONE", f"555-000{person}")):
            start = template.index(f"<{type_}>", cursor)
            spans.append(_span(start, start + len(type_) + 2, type_, value, person))
            cursor = start + len(type_) + 2
    five = dict(source="openpii", source_id="openpii6", row_idx=6, language="en",
                script="Latn", template=template, spans=spans, kept_pii=[], unlocated=[],
                possible_leak=False, n_masked=len(spans), persons=5)
    return [form, five]


def _build_persons(tmp_path, cache, **overrides):
    pool_root, templates_root = tmp_path / "pool", tmp_path / "templates"
    persons_root = tmp_path / "persons"
    if not pool_root.exists():
        _write_pool(pool_root, "profiles", 40)
        _write_pool(pool_root, "mockaroo_profiles", 40)
        twins = _person_twins()
        _write_templates(templates_root, "openpii",
                         _template_rows() + [{k: v for k, v in twins[1].items() if k != "persons"}])
        table = pa.Table.from_pylist(twins)
        (persons_root / "openpii" / "parquet").mkdir(parents=True)
        pq.write_table(table, persons_root / "openpii" / "parquet" / "part-00000.parquet")
    return build_template_profile_cache(
        cache_path=cache, templates_root=templates_root, sources=("openpii",),
        profile_root=pool_root, profile_cache=None, validation_size=4, split_seed=1,
        validation_percent=0, workers=1, chunk_size=2, persons_root=persons_root,
        prefix_profiles=4, **overrides,
    )


@needs_gazetteer
def test_each_person_renders_its_own_profile_and_the_prefix_always_holds_four(tmp_path):
    from src.edit_regen.config.arguments import QWEN_REPOSITORY, QWEN_REVISION
    from src.edit_regen.models.regen import RegenTokenizer

    cache = tmp_path / "cache"
    manifest = _build_persons(tmp_path, cache)
    assert manifest["prefix_profiles"] == 4
    assert manifest["split_counts"] == {"train": 4, "validation": 0}
    statistics = manifest["statistics"]["train"]
    assert (statistics["documents_persons_1"], statistics["documents_persons_2"],
            statistics["documents_persons_5plus"]) == (2, 1, 1)
    assert statistics["wrapped_documents"] == 1
    # Two one-person documents pad three positions each, the form two.
    assert statistics["distractor_profiles"] == 3 + 3 + 2
    assert statistics["persona_gaps"] == 0

    tokenizer = RegenTokenizer.from_pretrained(QWEN_REPOSITORY, revision=QWEN_REVISION,
                                               local_files_only=True)
    dataset = CachedTextProfileTemplateDataset(cache_path=cache, split="train")
    assert dataset.prefix_profiles == 4
    rows = {dataset[index]["document_id"]: dataset[index] for index in range(len(dataset))}
    for row in rows.values():
        prefix = tokenizer.decode(row["input_ids"][:row["profile_length"] - 1])
        assert prefix.count("\n") == 3
        assert row["input_ids"].index(tokenizer.eos_token_id) == row["profile_length"] - 1
        assert len(row["label_profile_id"].split("|")) == 4
        assert len(set(row["label_profile_id"].split("|") + row["input_profile_id"].split("|"))) \
            == 4 + len(row["input_profile_id"].split("|"))
        # Within a document every rendered value maps one to one.
        forward, backward = {}, {}
        for span in row["char_spans"]:
            source = row["source_text"][span["source_start"]:span["source_end"]]
            target = row["target_text"][span["target_start"]:span["target_end"]]
            assert forward.setdefault((span["pii_type"], source), target) == target
            assert backward.setdefault((span["pii_type"], target), source) == source

    form = rows["openpii:0:openpii0"]
    lines = tokenizer.decode(form["input_ids"][:form["profile_length"] - 1]).split("\n")
    names = [span for span in form["char_spans"] if span["pii_type"] == "name"]
    first, second = (form["target_text"][span["target_start"]:span["target_end"]]
                     for span in names)
    # The patient is the first line's person, the referee the second's.
    given, last = first.split(" ", 1)
    assert f"given_name:{given}" in lines[0] and f"last_name:{last}" in lines[0]
    given, last = second.split(" ", 1)
    assert f"given_name:{given}" in lines[1] and f"last_name:{last}" in lines[1]
    assert len(form["input_profile_id"].split("|")) == 2

    five = rows["openpii:6:openpii6"]
    targets = [five["target_text"][span["target_start"]:span["target_end"]]
               for span in five["char_spans"] if span["pii_type"] == "name"]
    # Person five wraps onto the first profile pair.
    assert len(set(targets[:4])) == 4 and targets[4] == targets[0]
    assert len(five["input_profile_id"].split("|")) == 4

    single = rows["openpii:1:openpii1"]
    assert len(single["input_profile_id"].split("|")) == 1


def test_a_multiperson_twin_must_be_a_row_of_its_template_shard(tmp_path):
    from src.edit_regen.data.templates.corpus import iter_template_chunks, template_shards

    templates_root, persons_root = tmp_path / "templates", tmp_path / "persons"
    _write_templates(templates_root, "openpii", _template_rows())
    (persons_root / "openpii" / "parquet").mkdir(parents=True)
    twin = _person_twins()[0]
    path = persons_root / "openpii" / "parquet" / "part-00000.parquet"
    pq.write_table(pa.Table.from_pylist([twin]), path)
    shards = {"openpii": template_shards(templates_root, "openpii")}
    rows = [row for _, chunk in iter_template_chunks(shards, language="en", chunk_size=8,
                                                      limit=None, persons_root=persons_root)
            for row in chunk]
    assert [row["persons"] for row in rows] == [2, 1, 1, 1]
    assert rows[0]["spans"][-1]["persona"] == 2

    pq.write_table(pa.Table.from_pylist([dict(twin, template=twin["template"] + "!")]), path)
    with pytest.raises(ValueError, match="template differs"):
        list(iter_template_chunks(shards, language="en", chunk_size=8, limit=None,
                                  persons_root=persons_root))
    pq.write_table(pa.Table.from_pylist([dict(twin, row_idx=99)]), path)
    with pytest.raises(ValueError, match="does not"):
        list(iter_template_chunks(shards, language="en", chunk_size=8, limit=None,
                                  persons_root=persons_root))


def test_the_persons_caches_name_themselves_and_their_tasks_agree():
    tasks = yaml.safe_load(Path("config/tasks/template_profiles.yaml").read_text())
    plain = cache_directory_name(language=ALL_LANGUAGES, persons=True, prefix_profiles=4)
    assert plain.endswith("openpii_privasis_multilingual_v7_persons_profiles4")
    ip = cache_directory_name(language=ALL_LANGUAGES, persons=True, prefix_profiles=4,
                              insert_ip=True, sample_documents=100000)
    assert ip.endswith("openpii_privasis_multilingual_v7_persons_profiles4_ip_n100000")
    for split in ("train", "validation"):
        for stem, name in (("persons", plain), ("persons_ip", ip)):
            entry = tasks[f"template_profile_multilingual_{stem}_{split}"]
            assert entry["cache_path"] == name and entry["split"] == split
            assert "--persons-root" in entry["precompute_command"]
            assert "--prefix-profiles 4" in entry["precompute_command"]
