"""Pairing contract of the template-profile cache.

Subject placeholders become profile edits; third-party and unmapped
placeholders return to their template value and are copied; the whole document
is rendered, whatever its length; the cache loads through the natural reader.
"""

import json
import random
import sys
from collections import Counter
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.edit_regen.data.natural import render_replacements
from src.edit_regen.data.profiles.synthesis import gazetteer_path
from src.edit_regen.data.templates import (
    ALL_LANGUAGES,
    BIRTH_CUE_STEMS,
    CachedTextProfileTemplateDataset,
    ADDRESS_SHAPES,
    address_groups,
    address_shape,
    address_shapes,
    CachedTemplateProfileDataset,
    Slot,
    build_template_profile_cache,
    mapped_field,
    plan_template,
    required_fields,
    slot_value,
)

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


def test_third_party_and_unmapped_placeholders_return_to_their_values():
    template = "Patient <FULL_NAME> saw Dr <FULL_NAME> at <TIME>."
    spans = [
        _span(8, 19, "FULL_NAME", "Ann Lee"),
        _span(27, 38, "FULL_NAME", "Bob Roy", persona=0),
        _span(42, 48, "TIME", "14:05", persona=1),
    ]
    text, slots, counts = plan_template(template, spans, [])
    assert text == "Patient <FULL_NAME> saw Dr Bob Roy at 14:05."
    assert slots == [Slot(8, 19, "name", "Ann Lee")]
    assert counts["third_party_mapped"] == 1
    assert counts["unmapped_TIME"] == 1


def test_birth_cue_turns_a_date_into_a_date_of_birth():
    template = "Name: <GIVEN_NAME>\nDate of Birth: <DATE>\nVisit: <DATE>"
    spans = [
        _span(6, 18, "GIVEN_NAME", "Ann"),
        _span(34, 40, "DATE", "01/02/1990"),
        _span(48, 54, "DATE", "01/02/2024"),
    ]
    text, slots, _ = plan_template(template, spans, [])
    assert [slot.pii_type for slot in slots] == ["given_name", "date_of_birth"]
    assert text.endswith("Visit: 01/02/2024")
    # Slot offsets are in the filled text, after the visit date was spliced in.
    assert text[slots[1].start:slots[1].end] == "<DATE>"


def test_the_birth_cue_reads_the_documents_own_language():
    """The multilingual cache promoted 0% of its non-English dates before this."""
    labelled = {
        "de": "Geburtsdatum: <DATE>",
        "fr": "Né(e) le <DATE>",
        "es": "Fecha de nacimiento: <DATE>",
        "pl": "Data ur. <DATE>",
        "el": "Ημερομηνία γέννησης: <DATE>",
        "bg": "Дата на раждане: <DATE>",
        "vi": "Ngày sinh: <DATE>",
        "ja": "生年月日: <DATE>",
        "ko": "생년월일: <DATE>",
        "zh": "出生日期: <DATE>",
        "hu": "Születési idő: <DATE>",
        "id": "Tanggal lahir yang tercatat: <DATE>",
    }
    for language, template in labelled.items():
        start = template.index("<DATE>")
        span = _span(start, start + 6, "DATE", "01/02/1970")
        _, slots, _ = plan_template(template, [span], [], language=language)
        assert [slot.pii_type for slot in slots] == ["date_of_birth"], language
        # A language's own stems only: a German label in a Polish document is
        # not what the corpus writes, and reading every language at once is the
        # fallback for a row that states none.
        _, other, _ = plan_template(template, [span], [], language="fi")
        assert [slot.pii_type for slot in other] == ([] if language != "fi" else
                                                     ["date_of_birth"]), language
        _, every, _ = plan_template(template, [span], [])
        assert [slot.pii_type for slot in every] == ["date_of_birth"], language

    # Every language of the multilingual cache has a table entry, and the
    # English abbreviation is added to all of them.
    assert len(BIRTH_CUE_STEMS) >= 30
    dob = "DOB: <DATE>"
    for language in BIRTH_CUE_STEMS:
        _, slots, _ = plan_template(dob, [_span(5, 11, "DATE", "01/02/1970")], [],
                                    language=language)
        assert [slot.pii_type for slot in slots] == ["date_of_birth"], language


def test_the_birth_cue_reads_after_the_date_and_the_line_above_a_bare_value():
    def promoted(template, language="en"):
        start = template.index("<DATE>")
        _, slots, _ = plan_template(template, [_span(start, start + 6, "DATE", "x")], [],
                                    language=language)
        return [slot.pii_type for slot in slots] == ["date_of_birth"]

    assert promoted("Signed <DATE> (date of birth)")
    assert promoted("<strong><DATE></strong>: Date of Birth")
    # A value alone on its line takes the label above it ...
    assert promoted("<birth_date>\n  <DATE>")
    assert promoted("Date of birth:\n<DATE>")
    # ... and a date with text of its own in front of it does not.
    assert not promoted("Date of birth: 01/01/1970\nAdmitted on <DATE>")
    assert not promoted("Appointment <DATE>")
    # The windows are bounded, so a label far up the same line cannot claim it.
    assert not promoted("Date of birth: " + "x" * 60 + " <DATE>")
    assert not promoted("Signed <DATE>" + " " * 30 + "(date of birth)")


def test_a_building_number_and_a_street_are_two_slots_of_their_own():
    """Merging them taught the gate that a street always carries a digit."""
    template = "At <ADDRESS_BUILDINGNUM> <ADDRESS_STREET>, <ADDRESS_CITY>. Unit <ADDRESS_BUILDINGNUM>."
    spans = [
        _span(3, 24, "ADDRESS_BUILDINGNUM", "12"),
        _span(25, 41, "ADDRESS_STREET", "High St"),
        _span(43, 57, "ADDRESS_CITY", "Leeds"),
        _span(64, 85, "ADDRESS_BUILDINGNUM", "7"),
    ]
    text, slots, counts = plan_template(template, spans, [])
    assert [slot.pii_type for slot in slots] == \
        ["building_number", "street", "city", "building_number"]
    assert text[slots[0].start:slots[0].end] == "<ADDRESS_BUILDINGNUM>"
    assert text[slots[1].start:slots[1].end] == "<ADDRESS_STREET>"
    assert [slot.original for slot in slots[:2]] == ["12", "High St"]
    # A standalone building number is now an edit too, so nothing is unmapped.
    assert not [key for key in counts if key.startswith("unmapped_")]
    # Both halves are cut out of the one `address` the profile states, so a
    # document with them asks the pool for no field it did not ask for before.
    assert required_fields("street") == ("address",)
    assert required_fields("building_number") == ("address",)


def test_a_bare_place_name_annotated_as_an_address_is_planned_as_a_city():
    """Privasis marks `Manitowish` ADDRESS; as a full_address it swallowed the
    institution name after it (`<5 Manitowish Street> Hospital`)."""
    template = "Referred to <ADDRESS> Hospital from <ADDRESS>."
    spans = [_span(12, 21, "ADDRESS", "Manitowish"),
             _span(36, 45, "ADDRESS", "12 High St, Leeds LS1 1AA")]
    _, slots, counts = plan_template(template, spans, [])
    assert [slot.pii_type for slot in slots] == ["city", "full_address"]
    assert counts["address_subpart_as_city"] == 1
    # Two words with no digit is still a place; anything with one is an address.
    assert mapped_field(_span(0, 1, "ADDRESS", "Sao Paulo"), "x") == "city"
    assert mapped_field(_span(0, 1, "ADDRESS", "5 Manitowish Street"), "x") == "full_address"
    assert mapped_field(_span(0, 1, "ADDRESS", "Rua do Carmo Velho"), "x") == "full_address"


def test_kept_age_and_sex_of_the_subject_become_slots():
    template = "Age: 46, Sex: Female, Age: 12"
    kept = [_kept(5, 7, "AGE", "46"), _kept(14, 20, "SEX", "Female"), _kept(27, 29, "AGE", "12", persona=2)]
    text, slots, _ = plan_template(template, [], kept)
    assert text == template
    assert [(slot.pii_type, slot.original) for slot in slots] == [("age", "46"), ("sex", "Female")]


def test_slot_values_compose_and_match_surface_form():
    profile = dict(given_name="Maria", last_name="Dias", address="Alameda Real, 217",
                   region="BR", postcode="46425-000", city="Lagoa Real", state="Bahia",
                   country="Brazil", sex="non-binary", age="69")
    assert slot_value(profile, Slot(0, 1, "name", "")) == "Maria Dias"
    address = Slot(0, 1, "full_address", "")
    # The region joins the parts; the pool wrote `street, number` for every
    # locale, and BR is one of the regions that writes the number first.
    assert slot_value(profile, address, "{street_line}, {postcode}, {city}, {country}") == \
        "217 Alameda Real, 46425-000, Lagoa Real, Brazil"
    assert slot_value(profile, address, "{street_line}") == "217 Alameda Real"
    assert slot_value(profile, address, "{street}") == "Alameda Real"
    assert slot_value(profile, address, "{building_number}, {street}") == "217, Alameda Real"
    assert slot_value(profile, address,
                      "{street_line}\n{city}, {state} {postcode}\n{country}") == \
        "217 Alameda Real\nLagoa Real, Bahia 46425-000\nBrazil"
    with pytest.raises(ValueError, match="shape"):
        slot_value(profile, address)
    # A bare street placeholder renders the street alone ...
    assert slot_value(profile, Slot(0, 1, "street", "High St")) == "Alameda Real"
    assert slot_value(profile, Slot(0, 1, "building_number", "12")) == "217"
    # ... unless the upstream annotation already covered the number, in which
    # case the document keeps the shape its author gave it.
    assert slot_value(profile, Slot(0, 1, "street", "12 High St")) == "217 Alameda Real"
    assert slot_value(profile, Slot(0, 1, "sex", "Female")) == "Non-binary"
    assert slot_value(profile, Slot(0, 1, "sex", "MALE")) == "NON-BINARY"
    assert slot_value(profile, Slot(0, 1, "sex", "M")) == "O"
    assert slot_value({**profile, "sex": "male"}, Slot(0, 1, "sex", "F")) == "M"
    assert required_fields("full_address") == ("address", "city", "country")
    assert required_fields("email") == ("email",)


def test_address_shape_is_drawn_once_and_shared_by_both_profiles():
    rich = dict(address="12 High St", region="GB", city="Leeds", state="West Yorkshire",
                postcode="LS1 1AA", country="United Kingdom")
    other = {**rich, "address": "9 Low Rd", "city": "Hull", "state": "East Riding",
             "postcode": "HU1 1AA", "country": "United Kingdom"}
    slots = [Slot(0, 1, "full_address", ""), Slot(2, 3, "email", ""),
             Slot(4, 5, "full_address", "")]
    shapes = address_shapes(random.Random(7), slots, rich, other)
    assert shapes[1] is None and shapes[0] is not None and shapes[2] is not None
    # One draw per slot, and both profiles render through the same one, so the
    # source and target addresses differ only in their values.
    for shape in (shapes[0], shapes[2]):
        assert slot_value(rich, slots[0], shape).count(",") == \
            slot_value(other, slots[0], shape).count(",")

    # A shape naming a field either profile leaves unstated is never drawn; the
    # street shapes need only `address`, which every full_address slot requires.
    thin = {**other, "state": None, "postcode": ""}
    drawn = {address_shape(random.Random(seed), rich, thin) for seed in range(200)}
    assert drawn <= {"{street_line}", "{street_line}, {city}", "{street}",
                     "{street} {building_number}", "{building_number}, {street}"}


def test_one_shape_is_drawn_per_annotated_address_not_per_slot():
    """Privasis annotates one address in several surface variants, often adjacent."""
    profile = dict(address="12 High St", region="GB", city="Leeds", state="West Yorkshire",
                   postcode="LS1 1AA", country="United Kingdom")
    slots = [Slot(0, 1, "full_address", "12 High St"),
             Slot(2, 3, "full_address", "12 High St, Apt 4, Leeds, LS1 1AA"),
             Slot(4, 5, "full_address", "12 high st"),
             Slot(6, 7, "full_address", "9 Low Rd"),
             Slot(8, 9, "email", "a@b.c")]
    # The first three are one address -- equal once punctuation and case are
    # flattened, or contained in one another -- and the fourth is another.
    groups = address_groups(slots)
    assert groups[0] == groups[1] == groups[2] != groups[3]
    assert groups[4] is None
    # An English Privasis record often writes its address in another script.
    amharic = [Slot(0, 1, "full_address", "አዲስ አበባ"), Slot(2, 3, "full_address", "አዲስ አበባ"),
               Slot(4, 5, "full_address", "ኢትዮጵያ")]
    assert address_groups(amharic) == [0, 0, 2]

    apart = 0
    for seed in range(200):
        shapes = address_shapes(random.Random(seed), slots, profile, profile)
        assert shapes[0] == shapes[1] == shapes[2]
        assert shapes[4] is None
        apart += shapes[3] != shapes[0]
    # The second address draws its own shape, so the two differ sometimes.
    assert 0 < apart < 200


def test_address_shapes_are_weighted_towards_the_bare_street():
    rich = dict(address="12 High St", region="GB", city="Leeds", state="West Yorkshire",
                postcode="LS1 1AA", country="United Kingdom")
    rng = random.Random(0)
    drawn = Counter(address_shape(rng, rich, rich) for _ in range(20_000))
    assert sum(weight for _, weight in ADDRESS_SHAPES) == pytest.approx(1.0)
    for shape, weight in ADDRESS_SHAPES:
        assert drawn[shape] / 20_000 == pytest.approx(weight, abs=0.02)


def test_render_after_plan_keeps_third_party_text_identical_on_both_sides():
    template = "<FULL_NAME> (<EMAIL>) met <FULL_NAME>."
    spans = [_span(0, 11, "FULL_NAME", "A B"), _span(13, 20, "EMAIL", "a@b.c"),
             _span(26, 37, "FULL_NAME", "C D", persona=0)]
    text, slots, _ = plan_template(template, spans, [])
    source, target, char_spans = render_replacements(text, [
        __import__("src.edit_regen.data.natural", fromlist=["Replacement"]).Replacement(
            slot.start, slot.end, slot.pii_type, "S" * (index + 1), "T" * (3 - index))
        for index, slot in enumerate(slots)
    ])
    assert source == "S (SS) met C D."
    assert target == "TTT (TT) met C D."
    assert [span["pii_type"] for span in char_spans] == ["name", "email"]


# --------------------------------------------------------------------------
# End to end on a miniature pool and template corpus
# --------------------------------------------------------------------------

POOL_COLUMNS = ("profile_id", "region", "sex", "given_name", "last_name", "email", "date_of_birth",
                "age", "city", "state", "postcode", "country", "address", "national_id", "tax_id",
                "passport", "driver_license", "credit_card_number", "card_expiry", "cvv",
                "phone_number", "ip_address")


def _profile(subset, index):
    city, country, postcode = f"City{index}", f"Country{index}", f"{10000 + index}"
    address = (f"Rua {index}, {index + 1}, {postcode}, {city}, {country}" if subset == "profiles"
               else f"{index + 1} Street {index}")
    return dict(
        profile_id=f"{subset[:2]}_{index:04d}", region="BR" if subset == "profiles" else "XX",
        sex=("male", "female", "non-binary")[index % 3],
        given_name=f"Given{index}", last_name=f"Last{index}", email=f"user{index}@example.org",
        date_of_birth=f"1980-01-{index % 28 + 1:02d}", age=str(20 + index), city=city,
        state=None if subset != "profiles" and index % 2 else f"State{index}",
        postcode=None if subset != "profiles" and index % 2 else postcode, country=country,
        address=address, national_id=f"NID{index:06d}", tax_id=f"TAX{index:06d}",
        passport=f"P{index:07d}", driver_license=f"DL{index:06d}", credit_card_number=f"4000{index:012d}",
        card_expiry="01/30", cvv="123", phone_number=f"+1 555 {index:04d}", ip_address=f"10.0.0.{index % 250}",
    )


def _formatted_profile(subset, index):
    """A pool row whose identifiers are written the way its subset writes them.

    The two subsets state a date of birth, a card and a passport in different
    formats on purpose: transferring a format is only observable when the two
    sides of a pair disagree about it.
    """
    profile = _profile(subset, index)
    if subset == "profiles":
        return {**profile, "date_of_birth": f"1980-01-{index % 28 + 1:02d}",
                "credit_card_number": f"4000{index:012d}", "passport": f"P{index:07d}",
                "phone_number": f"+55 11 9{index:04d}-0000"}
    return {**profile, "date_of_birth": f"01/{index % 28 + 1:02d}/1980",
            "credit_card_number": "-".join(f"4000{index:012d}"[start:start + 4]
                                           for start in range(0, 16, 4)),
            "passport": f"p{index:07d}", "phone_number": f"(555) {index:03d}-0000"}


def _write_pool(root, subset, count, profile=_profile):
    rows = [profile(subset, index) for index in range(count)]
    table = pa.Table.from_pylist(rows, schema=pa.schema([pa.field(name, pa.string()) for name in POOL_COLUMNS]))
    directory = root / subset / "parquet"
    directory.mkdir(parents=True)
    pq.write_table(table.slice(0, count // 2), directory / "part-00000.parquet")
    pq.write_table(table.slice(count // 2), directory / "part-00001.parquet")


def _write_templates(root, source, rows):
    schema = pa.schema([
        pa.field("source", pa.string()), pa.field("source_id", pa.string()), pa.field("row_idx", pa.int64()),
        pa.field("language", pa.string()), pa.field("script", pa.string()), pa.field("template", pa.string()),
        pa.field("spans", pa.list_(pa.struct([
            pa.field("start", pa.int32()), pa.field("end", pa.int32()), pa.field("type", pa.string()),
            pa.field("source_label", pa.string()), pa.field("value", pa.string()), pa.field("persona", pa.int16())]))),
        pa.field("kept_pii", pa.list_(pa.struct([
            pa.field("start", pa.int32()), pa.field("end", pa.int32()), pa.field("label", pa.string()),
            pa.field("value", pa.string()), pa.field("persona", pa.int16())]))),
        pa.field("unlocated", pa.list_(pa.struct([pa.field("key", pa.string()), pa.field("type", pa.string()),
                                                  pa.field("value", pa.string())]))),
        pa.field("possible_leak", pa.bool_()), pa.field("n_masked", pa.int32()),
    ])
    directory = root / source / "parquet"
    directory.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), directory / "part-00000.parquet")


def _template_rows():
    long_body = "Notes: " + ("The quick brown fox jumps over the lazy dog. " * 300)
    form = ("Registration\nName: <FULL_NAME>\nDate of Birth: <DATE>\nAge: 46\nSex: F\n"
            "Address: <ADDRESS_BUILDINGNUM> <ADDRESS_STREET>, <ADDRESS_CITY> <ADDRESS_ZIPCODE>\n"
            "Email: <EMAIL>\nReferee: <FULL_NAME>\n")
    form_spans = []
    for type_, value, persona in [("FULL_NAME", "Ann Lee", 1), ("DATE", "1/2/1980", 1),
                                  ("ADDRESS_BUILDINGNUM", "12", 1), ("ADDRESS_STREET", "High St", 1),
                                  ("ADDRESS_CITY", "Leeds", 1), ("ADDRESS_ZIPCODE", "LS1", 1),
                                  ("EMAIL", "ann@x.org", 1), ("FULL_NAME", "Bob Roy", 2)]:
        start = form.index(f"<{type_}>", form_spans[-1]["end"] if form_spans else 0)
        form_spans.append(_span(start, start + len(type_) + 2, type_, value, persona))
    kept = [_kept(form.index("46"), form.index("46") + 2, "AGE", "46"),
            _kept(form.index("Sex: F") + 5, form.index("Sex: F") + 6, "SEX", "F")]

    def row(source, idx, template, spans, kept_pii=(), language="en", leak=False):
        return dict(source=source, source_id=f"{source}{idx}", row_idx=idx, language=language, script="Latn",
                    template=template, spans=spans, kept_pii=list(kept_pii), unlocated=[],
                    possible_leak=leak, n_masked=len(spans))

    rows = [row("openpii", 0, form, form_spans, kept)]
    # Long document, rendered whole.
    long_template = long_body + "Contact <FULL_NAME> at <PHONE>."
    start = long_template.index("<FULL_NAME>")
    rows.append(row("openpii", 1, long_template, [
        _span(start, start + 11, "FULL_NAME", "Ann Lee"),
        _span(long_template.index("<PHONE>"), long_template.index("<PHONE>") + 7, "PHONE", "555")]))
    # Third-party-only document: copy supervision.
    rows.append(row("openpii", 2, "Referral from Dr <FULL_NAME>.", [_span(17, 28, "FULL_NAME", "Bob Roy", 0)]))
    # No mapped PII at all: skipped. Wrong language / leak flag: filtered out.
    rows.append(row("openpii", 3, "Seen at <TIME>.", [_span(8, 14, "TIME", "14:05")]))
    rows.append(row("openpii", 4, "Nom: <FULL_NAME>", [_span(5, 16, "FULL_NAME", "Jean")], language="fr"))
    rows.append(row("openpii", 5, "Name: <FULL_NAME>", [_span(6, 17, "FULL_NAME", "Ann Lee")], leak=True))
    return rows


def test_build_and_load_miniature_cache(tmp_path):
    from src.edit_regen.config.arguments import QWEN_REPOSITORY, QWEN_REVISION
    from src.edit_regen.models.regen import RegenTokenizer

    pool_root, templates_root, cache = tmp_path / "pool", tmp_path / "templates", tmp_path / "cache"
    _write_pool(pool_root, "profiles", 40)
    _write_pool(pool_root, "mockaroo_profiles", 40)
    _write_templates(templates_root, "openpii", _template_rows())

    manifest = build_template_profile_cache(
        cache_path=cache, templates_root=templates_root, sources=("openpii",),
        profile_root=pool_root, profile_cache=None, validation_size=4, split_seed=1,
        validation_percent=0, workers=1, chunk_size=2, upsample_factor=8,
        anglophone_profiles=0,
    )
    assert manifest["split_counts"] == {"train": 3, "validation": 0}
    assert manifest["skipped"] == {"no_mapped_pii": 1}
    assert manifest["upsample_factor"] == 8
    assert 1 <= manifest["max_required_upsample_factor"] <= 8
    assert manifest["filled"]["third_party_mapped"] == 2
    assert manifest["statistics"]["train"]["copy_only_documents"] == 1
    assert manifest["statistics"]["train"]["max_source_tokens"] > 2500

    tokenizer = RegenTokenizer.from_pretrained(QWEN_REPOSITORY, revision=QWEN_REVISION, local_files_only=True)
    dataset = CachedTemplateProfileDataset(cache_path=cache, split="train", tokenizer=tokenizer)
    assert dataset.carries_edit_spans
    assert len(dataset) == 3
    by_document = {row["document_id"]: row for row in (dataset[index] for index in range(3))}

    form = by_document["openpii:0:openpii0"]
    assert form["user_id"] != form["label_user_id"]
    types = {span["pii_type"] for span in form["char_spans"]}
    assert types == {"name", "date_of_birth", "street", "building_number", "city",
                     "postcode", "email", "age", "sex"}
    assert "Referee: Bob Roy" in form["source_text"] and "Referee: Bob Roy" in form["target_text"]
    for row in by_document.values():
        spliced, cursor = [], 0
        for edit in row["edit_spans"]:
            spliced.extend(row["input_ids"][cursor:edit["source_start"]])
            spliced.extend(edit["target_ids"])
            cursor = edit["source_end"]
        spliced.extend(row["input_ids"][cursor:])
        assert spliced == row["target_input_ids"]
    assert by_document["openpii:2:openpii2"]["edit_spans"] == []
    with (cache / "manifest.json").open() as handle:
        recorded = json.load(handle)
    assert recorded["algorithm"] == "template-profile-independent-spans-v6"

    # The earlier generations load through the same reader: each changed what
    # the documents say -- v4 the addresses, v5 the IP versions -- and not the
    # row layout or the upsampling contract, so a run can train on any of them.
    def with_algorithm(algorithm):
        (cache / "manifest.json").write_text(json.dumps({**recorded, "algorithm": algorithm}))
        return CachedTemplateProfileDataset(cache_path=cache, split="train")

    assert len(with_algorithm("template-profile-independent-spans-v3")) == 3
    assert len(with_algorithm("template-profile-independent-spans-v4")) == 3
    with pytest.raises(RuntimeError, match="algorithm"):
        with_algorithm("natural-profile-independent-spans-v2")
    with pytest.raises(RuntimeError, match="algorithm"):
        with_algorithm("template-profile-independent-spans-v2")


def test_all_languages_renders_every_language_the_shards_carry(tmp_path):
    """`language=all` keeps the non-English rows the default build filters out."""
    pool_root, templates_root, cache = tmp_path / "pool", tmp_path / "templates", tmp_path / "cache"
    _write_pool(pool_root, "profiles", 40)
    _write_pool(pool_root, "mockaroo_profiles", 40)
    _write_templates(templates_root, "openpii", _template_rows())

    manifest = build_template_profile_cache(
        cache_path=cache, templates_root=templates_root, sources=("openpii",),
        language=ALL_LANGUAGES, profile_root=pool_root, profile_cache=None,
        validation_size=4, split_seed=1, validation_percent=0, workers=1, chunk_size=2,
        upsample_factor=8, anglophone_profiles=0,
    )
    # The English build renders three of these rows; the French one joins them,
    # and the leaking row stays out whatever the language.
    assert manifest["split_counts"] == {"train": 4, "validation": 0}
    assert manifest["templates"]["language"] == ALL_LANGUAGES
    statistics = manifest["statistics"]["train"]
    assert statistics["documents_language_en"] == 3
    assert statistics["documents_language_fr"] == 1

    dataset = CachedTemplateProfileDataset(cache_path=cache, split="train")
    french = next(dataset[index] for index in range(len(dataset))
                  if dataset[index]["document_id"] == "openpii:4:openpii4")
    assert french["source_text"].startswith("Nom: ") and french["edit_spans"]


def test_renders_per_document_pairs_each_template_with_fresh_profiles(tmp_path):
    """Four renders are four independent draws against the same documents."""
    pool_root, templates_root = tmp_path / "pool", tmp_path / "templates"
    _write_pool(pool_root, "profiles", 40)
    _write_pool(pool_root, "mockaroo_profiles", 40)
    _write_templates(templates_root, "openpii", _template_rows())

    def build(cache, renders):
        return build_template_profile_cache(
            cache_path=cache, templates_root=templates_root, sources=("openpii",),
            language=ALL_LANGUAGES, profile_root=pool_root, profile_cache=None,
            validation_size=4, split_seed=1, validation_percent=0, workers=1, chunk_size=2,
            upsample_factor=8, anglophone_profiles=0, renders_per_document=renders,
        )

    once = build(tmp_path / "once", 1)
    four = build(tmp_path / "four", 4)
    assert four["split_counts"] == {split: 4 * count for split, count in once["split_counts"].items()}
    assert four["templates"]["renders_per_document"] == 4

    rows = {row["document_id"]: row for row in
            (CachedTemplateProfileDataset(cache_path=tmp_path / "four", split="train")[index]
             for index in range(four["split_counts"]["train"]))}
    single = {row["document_id"]: row for row in
              (CachedTemplateProfileDataset(cache_path=tmp_path / "once", split="train")[index]
               for index in range(once["split_counts"]["train"]))}
    for document_id, row in single.items():
        # The first render is the single-render build, seed for seed.
        assert rows[document_id]["label_profile_id"] == row["label_profile_id"]
        assert rows[document_id]["target_text"] == row["target_text"]
        renders = [rows[f"{document_id}#{replica}"] for replica in range(1, 4)]
        assert len({render["label_profile_id"] for render in renders} |
                   {row["label_profile_id"]}) == 4
        # The document is the same one, whatever identity it was rewritten to.
        assert {render["length"] > 0 for render in renders} == {True}


def test_generated_anglophone_profiles_are_drawn_alongside_the_pool(tmp_path):
    """The pool is 1.35% anglophone; the English benchmarks are ~100% UK/US."""
    pool_root, templates_root, cache = tmp_path / "pool", tmp_path / "templates", tmp_path / "cache"
    _write_pool(pool_root, "profiles", 40)
    _write_pool(pool_root, "mockaroo_profiles", 40)
    _write_templates(templates_root, "openpii", _template_rows())

    manifest = build_template_profile_cache(
        cache_path=cache, templates_root=templates_root, sources=("openpii",),
        profile_root=pool_root, profile_cache=None, validation_size=4, split_seed=1,
        validation_percent=0, workers=1, chunk_size=2, upsample_factor=8,
        anglophone_profiles=200,
    )
    generated = manifest["profiles"]["subsets"]["anglophone_profiles"]
    assert generated["record_count"] == 200
    assert generated["generator"] == "faker-anglophone-profiles-v1"
    # Generated rows are rewritten too -- they state a Faker city and IPv4 like
    # the pool does -- so their chain is the two rewrites every subset gets.
    assert generated["row_normalizer"] == \
        "city-population-weighted-v1+ip-address-v6-half-v1"
    # The pool's own subset records the render-time chain: the pool cache's
    # pruning plus the street resampling, then the shared city and IP rewrites.
    assert manifest["profiles"]["subsets"]["profiles"]["row_normalizer"] == (
        "address-street-number-v1+address-street-resampled-v1"
        "+city-population-weighted-v1+ip-address-v6-half-v1")

    statistics = manifest["statistics"]["train"]
    drawn = {key: value for key, value in statistics.items() if key.startswith("source_profiles_")}
    assert sum(drawn.values()) == statistics["documents"]
    assert drawn.get("source_profiles_anglophone_profiles", 0) >= 1

    dataset = CachedTemplateProfileDataset(cache_path=cache, split="train")
    rows = [dataset[index] for index in range(len(dataset))]
    assert any(row["user_id"].startswith("anglophone_profiles:ang_")
               or row["label_user_id"].startswith("anglophone_profiles:ang_") for row in rows)
    # No document keeps a street that is the pool row's own city.
    assert not any("Rua 0," in row["source_text"] for row in rows)


def test_position_cap_drops_documents_that_will_not_fit(tmp_path):
    pool_root, templates_root, cache = tmp_path / "pool", tmp_path / "templates", tmp_path / "cache"
    _write_pool(pool_root, "profiles", 40)
    _write_pool(pool_root, "mockaroo_profiles", 40)
    _write_templates(templates_root, "openpii", _template_rows())

    # The long document is ~2.7k source tokens; the form is short. The cap is
    # on source tokens now -- the frames a span expands into cost the backbone
    # no positions -- so a 2k bound keeps the form and drops the long one.
    manifest = build_template_profile_cache(
        cache_path=cache, templates_root=templates_root, sources=("openpii",),
        profile_root=pool_root, profile_cache=None, validation_size=4, split_seed=1,
        validation_percent=0, workers=1, chunk_size=2, upsample_factor=8,
        anglophone_profiles=0,
        max_document_tokens=2000,
    )
    assert manifest["split_counts"] == {"train": 2, "validation": 0}
    assert manifest["skipped"] == {"document_too_long": 1, "no_mapped_pii": 1}
    assert manifest["upsampling"]["max_document_tokens"] == 2000
    assert manifest["statistics"]["train"]["max_document_tokens"] <= 2000


def test_replacement_longer_than_the_factor_allows_is_rejected(tmp_path):
    pool_root, templates_root = tmp_path / "pool", tmp_path / "templates"
    _write_pool(pool_root, "profiles", 40)
    _write_pool(pool_root, "mockaroo_profiles", 40)
    _write_templates(templates_root, "openpii", _template_rows())

    def build(cache, upsample_factor):
        return build_template_profile_cache(
            cache_path=cache, templates_root=templates_root, sources=("openpii",),
            profile_root=pool_root, profile_cache=None, validation_size=4, split_seed=1,
            validation_percent=0, workers=1, chunk_size=2, upsample_factor=upsample_factor,
            anglophone_profiles=0,
        )

    # The miniature pool renders a composed `full_address` into a short slot,
    # so some edit needs more than one position per source token.
    generous = build(tmp_path / "generous", 8)
    widest = generous["max_required_upsample_factor"]
    assert widest > 1
    assert "replacement_too_long" not in generous["skipped"]

    tight = build(tmp_path / "tight", widest - 1)
    assert tight["upsample_factor"] == widest - 1
    assert tight["max_required_upsample_factor"] <= widest - 1
    assert tight["skipped"]["replacement_too_long"] >= 1
    assert tight["split_counts"]["train"] < generous["split_counts"]["train"]


def test_single_persona_build_keeps_only_the_templates_about_one_person(tmp_path):
    pool_root, templates_root, cache = tmp_path / "pool", tmp_path / "templates", tmp_path / "cache"
    _write_pool(pool_root, "profiles", 40)
    _write_pool(pool_root, "mockaroo_profiles", 40)
    _write_templates(templates_root, "openpii", _template_rows())

    manifest = build_template_profile_cache(
        cache_path=cache, templates_root=templates_root, sources=("openpii",),
        profile_root=pool_root, profile_cache=None, validation_size=4, split_seed=1,
        validation_percent=0, workers=1, chunk_size=2, upsample_factor=8,
        anglophone_profiles=0,
        single_persona=True,
    )
    # The form names a referee and the referral is a third party's entirely;
    # only the long document is about nobody but its subject.
    assert manifest["split_counts"] == {"train": 1, "validation": 0}
    assert manifest["skipped"] == {"no_mapped_pii": 1, "other_persona_pii": 2}
    assert manifest["templates"]["single_persona"] is True
    assert "third_party_mapped" not in manifest["filled"]
    assert manifest["statistics"]["train"].get("copy_only_documents", 0) == 0


def test_ignoring_personas_turns_every_mapped_placeholder_into_an_edit(tmp_path):
    row = _template_rows()[0]
    _, slots, counts = plan_template(row["template"], row["spans"], row["kept_pii"], subject=None)
    # Both the subject and the referee are named from the same profile.
    assert [slot.pii_type for slot in slots].count("name") == 2
    assert counts["third_party_mapped"] == 0

    pool_root, templates_root, cache = tmp_path / "pool", tmp_path / "templates", tmp_path / "cache"
    _write_pool(pool_root, "profiles", 40)
    _write_pool(pool_root, "mockaroo_profiles", 40)
    _write_templates(templates_root, "openpii", _template_rows())

    manifest = build_template_profile_cache(
        cache_path=cache, templates_root=templates_root, sources=("openpii",),
        profile_root=pool_root, profile_cache=None, validation_size=4, split_seed=1,
        validation_percent=0, workers=1, chunk_size=2, upsample_factor=8,
        anglophone_profiles=0,
        ignore_personas=True,
    )
    # The third-party referral is now an edit like the rest; nothing is copy-only.
    assert manifest["split_counts"] == {"train": 3, "validation": 0}
    assert manifest["skipped"] == {"no_mapped_pii": 1}
    assert manifest["templates"]["subject_persona"] is None
    assert "third_party_mapped" not in manifest["filled"]
    assert manifest["statistics"]["train"].get("copy_only_documents", 0) == 0


def test_natural_reader_refuses_a_template_cache_and_vice_versa(tmp_path):
    from src.edit_regen.data.natural import CachedNaturalProfileDataset

    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "manifest.json").write_text(json.dumps({
        "complete": True, "schema_version": 1, "algorithm": "template-profile-independent-spans-v5",
        "split_counts": {"train": 0}, "max_required_upsample_factor": 1,
    }))
    with pytest.raises(RuntimeError, match="algorithm"):
        CachedNaturalProfileDataset(cache_path=cache, split="train")


def test_the_cli_records_the_arguments_that_rebuild_the_cache(monkeypatch):
    """One entrypoint builds three caches; only its arguments tell them apart."""
    from src.edit_regen.data.commands import precompute_template_profiles as command

    recorded: dict = {}

    def fake_build(**kwargs):
        recorded.update(kwargs)
        return {"statistics": {}, "max_required_upsample_factor": 1, "upsample_factor": 2,
                "skipped": {}}

    monkeypatch.setattr(command, "build_template_profile_cache", fake_build)
    monkeypatch.setattr(sys, "argv", ["precompute_template_profiles", "--workers", "8",
                                      "--ignore-personas", "--text-profile", "--output", "cache dir"])
    command.main()

    assert recorded["ignore_personas"] is True
    assert recorded["text_profile"] is True
    assert recorded["build_command"] == (
        "bash bash_scripts/regen/precompute_template_profiles.bash "
        "--workers 8 --ignore-personas --text-profile --output 'cache dir'"
    )


def test_build_and_load_text_profile_cache(tmp_path):
    """The text-conditioned generation: the same documents as the plain build,
    each row prefixed with the target profile in Qwen tokens and EOS, labels
    ignoring the prefix, spans and positions still in document coordinates."""
    from src.edit_regen.config.arguments import QWEN_REPOSITORY, QWEN_REVISION
    from src.edit_regen.data.factory import DataMode, build_data_bundle
    from src.edit_regen.data.natural import CachedNaturalProfileDataset
    from src.edit_regen.models.regen import RegenTokenizer

    pool_root, templates_root = tmp_path / "pool", tmp_path / "templates"
    _write_pool(pool_root, "profiles", 40)
    _write_pool(pool_root, "mockaroo_profiles", 40)
    _write_templates(templates_root, "openpii", _template_rows())
    shared = dict(
        templates_root=templates_root, sources=("openpii",), profile_root=pool_root,
        profile_cache=None, validation_size=4, split_seed=1, validation_percent=0,
        workers=1, chunk_size=2, upsample_factor=8, anglophone_profiles=0,
        ignore_personas=True,
    )
    plain = build_template_profile_cache(cache_path=tmp_path / "plain", **shared)
    manifest = build_template_profile_cache(
        cache_path=tmp_path / "text", text_profile=True, **shared
    )
    assert manifest["split_counts"] == plain["split_counts"] == {"train": 3, "validation": 0}
    assert manifest["algorithm"] == "template-profile-text-prefix-v3"
    assert manifest["profile_tokenizer"] == "qwen"
    assert "encoder_tokenizer_fingerprint" not in manifest
    assert manifest["templates"]["text_profile"] is True
    assert manifest["statistics"]["train"]["profile_tokens"] > 0
    assert manifest["statistics"]["train"]["max_profile_tokens"] > 0

    tokenizer = RegenTokenizer.from_pretrained(
        QWEN_REPOSITORY, revision=QWEN_REVISION, local_files_only=True
    )
    assert manifest["profile_separator_id"] == tokenizer.eos_token_id
    text = CachedTextProfileTemplateDataset(
        cache_path=tmp_path / "text", split="train", tokenizer=tokenizer
    )
    reference = CachedTemplateProfileDataset(
        cache_path=tmp_path / "plain", split="train", tokenizer=tokenizer
    )
    assert text.profile_prefix and not getattr(reference, "profile_prefix", False)
    by_document = {row["document_id"]: row for row in (text[index] for index in range(3))}
    for index in range(3):
        plain_row = reference[index]
        row = by_document[plain_row["document_id"]]
        prefix = row["profile_length"]
        assert row["input_ids"][prefix - 1] == tokenizer.eos_token_id
        assert row["input_ids"][:prefix - 1] == tokenizer(
            tokenizer.decode(row["input_ids"][:prefix - 1]), add_special_tokens=False
        )["input_ids"]
        assert tokenizer.eos_token_id not in row["input_ids"][:prefix - 1]
        assert row["input_ids"][prefix:] == plain_row["input_ids"]
        assert row["labels"] == [-100] * prefix + plain_row["labels"]
        assert row["length"] == prefix + plain_row["length"] == len(row["input_ids"])
        assert row["edit_spans"] == plain_row["edit_spans"]
        assert row["pii_positions"] == plain_row["pii_positions"]
        assert row["target_input_ids"] == plain_row["target_input_ids"]
        assert "encoder_input_ids" not in row and "encoder_attention_mask" not in row
        # The profile is the label profile, rendered like the pool renders it.
        assert row["label_user_id"] == plain_row["label_user_id"]
        assert "given_name:" in tokenizer.decode(row["input_ids"][:prefix - 1])
        spliced, cursor = [], 0
        document = row["input_ids"][prefix:]
        for edit in row["edit_spans"]:
            spliced.extend(document[cursor:edit["source_start"]])
            spliced.extend(edit["target_ids"])
            cursor = edit["source_end"]
        spliced.extend(document[cursor:])
        assert spliced == row["target_input_ids"]

    # Each reader refuses the other generation's cache, and the bundle refuses
    # the pairing of a text cache with a model that reads the document alone.
    with pytest.raises(RuntimeError, match="algorithm"):
        CachedTemplateProfileDataset(cache_path=tmp_path / "text", split="train")
    with pytest.raises(RuntimeError, match="algorithm"):
        CachedNaturalProfileDataset(cache_path=tmp_path / "text", split="train")
    with pytest.raises(RuntimeError, match="algorithm"):
        CachedTextProfileTemplateDataset(cache_path=tmp_path / "plain", split="train")
    catalog = {
        "text": {"_target_": "src.edit_regen.data.templates.CachedTextProfileTemplateDataset",
                 "cache_path": str(tmp_path / "text"), "split": "train"},
        "plain": {"_target_": "src.edit_regen.data.templates.CachedTemplateProfileDataset",
                  "cache_path": str(tmp_path / "plain"), "split": "train"},
    }
    args = SimpleNamespace(tasks=["text"], num_samples=None, canvas_max_length=None)
    with pytest.raises(ValueError, match="carries the target profile inside input_ids"):
        build_data_bundle(args, tokenizer, mode=DataMode.PROFILE_CONDITIONED_REGEN,
                          catalog=catalog, upsample_factor=8)
    with pytest.raises(ValueError, match="does not carry the target profile"):
        build_data_bundle(SimpleNamespace(tasks=["plain"], num_samples=None, canvas_max_length=None),
                          tokenizer, mode=DataMode.PROFILE_CONDITIONED_REGEN,
                          catalog=catalog, upsample_factor=8, profile_prefix=True)
    bundle = build_data_bundle(args, tokenizer, mode=DataMode.PROFILE_CONDITIONED_REGEN,
                               catalog=catalog, upsample_factor=8, profile_prefix=True)
    batch = bundle.collator([text[0], text[1]])
    assert set(batch) >= {"input_ids", "attention_mask", "labels", "edit_spans"}
    assert not any(key.startswith("encoder_") for key in batch)
    assert (batch["labels"] == -100).sum() >= text[0]["profile_length"] + text[1]["profile_length"]


# --------------------------------------------------------------------------
# One pair of profiles per person
# --------------------------------------------------------------------------


def _per_persona_rows():
    """Two documents whose people the annotation tells apart in two ways.

    The OpenPII row numbers its two people and states a sex for each. The
    Privasis row marks its subject 1 and everybody else 0, so its four other
    people are only distinguishable by the attribute key each value was found
    under -- two mentions of the director under one role key, an operations
    commander under another, and a phone under a key that names no role at all.
    """
    case = ("Case\nPatient: <FULL_NAME>\nSex: F\nDate of Birth: <DATE>\n"
            "Card: <CREDIT_CARD>\nEmail: <EMAIL>\n"
            "Doctor: <FULL_NAME>\nSex: M\nPhone: <PHONE>\n")
    case_spans, case_kept = [], []
    for type_, value, persona, label in [
        ("FULL_NAME", "Ann Lee", 1, None), ("DATE", "1980-01-02", 1, None),
        ("CREDIT_CARD", "4000000000000001", 1, None), ("EMAIL", "ann@x.org", 1, None),
        ("FULL_NAME", "Bob Roy", 2, None), ("PHONE", "555 0100", 2, None),
    ]:
        start = case.index(f"<{type_}>", case_spans[-1]["end"] if case_spans else 0)
        case_spans.append(_span(start, start + len(type_) + 2, type_, value, persona, label=label))
    first_sex = case.index("Sex: F") + 5
    second_sex = case.index("Sex: M") + 5
    case_kept = [_kept(first_sex, first_sex + 1, "SEX", "F", 1),
                 _kept(second_sex, second_sex + 1, "SEX", "M", 2)]

    log = ("Mission log\nCommander: <FULL_NAME>\nContact: <EMAIL>\n"
           "Director: <FULL_NAME>\nDirector email: <EMAIL>\n"
           "Ops lead: <FULL_NAME>\nSigned: <FULL_NAME>\nHotline: <PHONE>\n")
    log_spans = []
    for type_, value, persona, label in [
        ("FULL_NAME", "Ann Lee", 1, "full_name"), ("EMAIL", "ann@x.org", 1, "email"),
        ("FULL_NAME", "Dana Ruiz", 0, "mission_director_name"),
        ("EMAIL", "d.ruiz@x.org", 0, "mission_director_email"),
        ("FULL_NAME", "Cal Mensah", 0, "operations_commander_name"),
        ("FULL_NAME", "Dana Ruiz", 0, "mission_director_name"),
        ("PHONE", "555 0199", 0, "phone_number"),
    ]:
        start = log.index(f"<{type_}>", log_spans[-1]["end"] if log_spans else 0)
        log_spans.append(_span(start, start + len(type_) + 2, type_, value, persona, label=label))

    def row(source, idx, template, spans, kept_pii=()):
        return dict(source=source, source_id=f"{source}{idx}", row_idx=idx, language="en",
                    script="Latn", template=template, spans=spans, kept_pii=list(kept_pii),
                    unlocated=[], possible_leak=False, n_masked=len(spans))

    return [row("openpii", 0, case, case_spans, case_kept)], \
        [row("privasis", 0, log, log_spans)]


@pytest.mark.parametrize("item, source, key", [
    # OpenPII numbers its personas, and so does Privasis' subject.
    ({"persona": 2, "source_label": "FULL_NAME", "value": "Bob Roy"}, "openpii", "persona:2"),
    ({"persona": 0, "source_label": "FULL_NAME", "value": "Bob Roy"}, "openpii", "persona:0"),
    ({"persona": 1, "source_label": "full_name", "value": "Ann Lee"}, "privasis", "persona:1"),
    # Privasis persona 0 is everybody else: a role prefix names the person, so
    # a name and an email under one role are one person.
    ({"persona": 0, "source_label": "mission_director_name", "value": "Dana Ruiz"},
     "privasis", "role:mission_director"),
    ({"persona": 0, "source_label": "mission_director_email", "value": "d.ruiz@x.org"},
     "privasis", "role:mission_director"),
    ({"persona": 0, "source_label": "Therapist Name", "value": "M Ko"}, "privasis", "role:therapist"),
    # A key with no role at all is one person per distinct value.
    ({"persona": 0, "source_label": "email_regex", "value": "A@B.org"}, "privasis", "value:a@b.org"),
    ({"persona": 0, "source_label": "city", "value": " Leeds  "}, "privasis", "value:leeds"),
    # A role that is only a role keeps it; a kept_pii item has no key at all.
    ({"persona": 0, "source_label": "spouse", "value": "Jo"}, "privasis", "role:spouse"),
    ({"persona": 0, "label": "SEX", "value": "F"}, "privasis", None),
])
def test_persona_key_names_the_person_an_annotation_belongs_to(item, source, key):
    from src.edit_regen.data.templates import persona_key

    assert persona_key(item, source) == key


def test_plan_template_numbers_the_people_the_document_distinguishes():
    from src.edit_regen.data.templates import plan_template as plan

    [case], [log] = _per_persona_rows()
    text, slots, _ = plan(case["template"], case["spans"], case["kept_pii"], source="openpii")
    assert text == case["template"]
    assert [(slot.pii_type, slot.persona) for slot in slots] == [
        ("name", 1), ("sex", 1), ("date_of_birth", 1), ("credit_card_number", 1),
        ("email", 1), ("name", 2), ("sex", 2), ("phone_number", 2)]

    _, slots, counts = plan(log["template"], log["spans"], log["kept_pii"], source="privasis")
    # The subject is 1; the rest are numbered by first appearance, and the two
    # mentions of the director are one person.
    assert [(slot.pii_type, slot.persona) for slot in slots] == [
        ("name", 1), ("email", 1), ("name", 2), ("email", 2), ("name", 3), ("name", 2),
        ("phone_number", 4)]
    assert counts["third_party_mapped"] == 0

    # Without a source it is the old reading: one person, or the subject only.
    _, merged, _ = plan(log["template"], log["spans"], log["kept_pii"], subject=None)
    assert {slot.persona for slot in merged} == {1}


def test_unattributable_kept_items_stay_in_both_documents():
    from src.edit_regen.data.templates import plan_template as plan

    template = "Age: 46, Sex: Female"
    kept = [_kept(5, 7, "AGE", "46", 0), _kept(14, 20, "SEX", "Female", 1)]
    _, slots, counts = plan(template, [], kept, source="privasis")
    # Privasis persona 0 states an age under no attribute key, so it belongs to
    # nobody the document names and is not rewritten.
    assert [(slot.pii_type, slot.persona) for slot in slots] == [("sex", 1)]
    assert counts["unattributed_kept"] == 1


def test_fill_slots_splices_a_value_and_re_offsets_what_is_left():
    from src.edit_regen.data.templates import fill_slots

    text = "A <ONE> B <TWO> C <THREE>"
    slots = [Slot(2, 7, "sex", "F", 1), Slot(10, 15, "email", "a@b.c", 1),
             Slot(18, 25, "name", "Ann Lee", 2)]
    filled, kept = fill_slots(text, slots, {0: "Female"})
    assert filled == "A Female B <TWO> C <THREE>"
    assert [(slot.pii_type, slot.persona) for slot in kept] == [("email", 1), ("name", 2)]
    assert filled[kept[0].start:kept[0].end] == "<TWO>"
    assert filled[kept[1].start:kept[1].end] == "<THREE>"
    assert fill_slots(text, slots, {})[0] == text


@pytest.mark.parametrize("value, expected", [
    ("male", "male"), ("M", "male"), ("m", "male"), ("Man", "male"), ("masculino", "male"),
    ("männlich", "male"), ("female", "female"), ("F", "female"), ("Woman", "female"),
    ("féminin", "female"), ("weiblich", "female"),
    ("Non-binary", "other"), ("genderqueer", "other"), ("Two-spirit", "other"), ("", "other"),
])
def test_sex_class_folds_the_spellings_into_three_classes(value, expected):
    from src.edit_regen.data.templates import sex_class

    assert sex_class(value) == expected


class _StubPool:
    """A few fixed profiles, in the shape ``ProfilePool`` hands out."""

    def __init__(self, profiles):
        self.profiles = list(profiles)
        self.draws = 0

    def sample(self, rng, split, required, *, exclude=None, match=None, attempts=1000):
        excluded = frozenset(() if exclude is None else
                             ((exclude,) if isinstance(exclude, str) else exclude))
        for _ in range(attempts):
            self.draws += 1
            identity, profile = self.profiles[rng.randrange(len(self.profiles))]
            if identity in excluded:
                continue
            if any(profile.get(field) in (None, "") for field in required):
                continue
            if match is not None and not match(profile):
                continue
            return identity, profile
        raise RuntimeError("no profile")


def _person(identity, sex, given, last, **fields):
    return identity, {"profile_id": identity.split(":", 1)[1], "region": "BR", "sex": sex,
                      "given_name": given, "last_name": last, "email": f"{given}@x.org",
                      **fields}


def _materialized(root, subset):
    """Write the subset's parquet out as the Arrow stream ``ProfilePool`` reads."""
    from src.edit_regen.data.contracts import TEN_M_PROFILE_SCHEMA
    from src.edit_regen.data.templates import materialize_pool

    destination = root / "materialized"
    destination.mkdir(exist_ok=True)
    return materialize_pool(root, (subset,), destination, TEN_M_PROFILE_SCHEMA.keys)[subset]["path"]


def test_profile_pool_sample_honours_a_row_predicate_and_an_exclude_set(tmp_path):
    """The sex classes are an open set, so "like this one" is a predicate."""
    from src.edit_regen.data.templates import ProfilePool, sex_class

    _write_pool(tmp_path, "profiles", 12)
    pool = ProfilePool({"profiles": _materialized(tmp_path, "profiles")},
                       validation_size=2, split_seed=1)
    rng = random.Random(0)
    everybody = {identity for identity, _ in
                 (pool.nth("train", index) for index in range(pool.split_size("train")))}
    women = {pool.sample(rng, "train", (),
                         match=lambda row: sex_class(row["sex"]) == "female")[0]
             for _ in range(40)}
    assert women and women < everybody
    assert all(sex_class(pool.row("profiles", int(identity.split("_")[1]))[1]["sex"]) == "female"
               for identity in women)
    excluded = set(sorted(everybody)[:2])
    rest = {pool.sample(rng, "train", (), exclude=excluded)[0] for _ in range(60)}
    assert rest and not rest & excluded
    # One identity still works, as the warmup cache calls it.
    one = min(everybody)
    assert one not in {pool.sample(rng, "train", (), exclude=one)[0] for _ in range(40)}
    with pytest.raises(RuntimeError, match="matching"):
        pool.sample(rng, "train", (), match=lambda row: False, attempts=5)


def test_sample_persona_pair_matches_sex_and_refuses_a_target_that_repeats_a_value():
    from src.edit_regen.data.templates import sample_persona_pair

    slots = [Slot(0, 1, "name", "Ann Lee", 1)]
    pool = _StubPool([
        _person("profiles:f1", "female", "Ann", "Lee"),
        _person("profiles:f2", "female", "Bea", "Roy"),
        _person("profiles:m1", "male", "Cal", "Diaz"),
        _person("profiles:o1", "non-binary", "Dee", "Sato"),
        _person("profiles:o2", "genderqueer", "Eli", "Mensah"),
    ])
    pair = sample_persona_pair(pool, random.Random(3), "train", slots, persona=1, sex="female",
                               exclude=(), shape_seed="s")
    assert {pair.source_identity, pair.target_identity} == {"profiles:f1", "profiles:f2"}
    assert pair.source_values != pair.target_values
    assert pair.counts["sex_class_female"] == 1 and pair.counts["sex_constrained_personas"] == 1

    # A document that states no sex still pairs like with like, and the classes
    # outside male and female are one open class rather than a value to match.
    pair = sample_persona_pair(pool, random.Random(3), "train", slots, persona=2, sex=None,
                               exclude={"profiles:f1", "profiles:f2", "profiles:m1"},
                               shape_seed="s")
    assert {pair.source_identity, pair.target_identity} == {"profiles:o1", "profiles:o2"}
    assert pair.counts["sex_class_other"] == 1 and "sex_constrained_personas" not in pair.counts

    # A class the pool cannot pair leaves no target at all.
    with pytest.raises(RuntimeError, match="profile"):
        sample_persona_pair(pool, random.Random(3), "train", slots, persona=3, sex="male",
                            exclude=(), shape_seed="s")


def test_sample_persona_pair_gives_up_when_every_target_repeats_the_source():
    from src.edit_regen.data.templates import sample_persona_pair

    slots = [Slot(0, 1, "last_name", "Lee", 1)]
    # Two people who share the value the slot renders: no target differs.
    pool = _StubPool([
        _person("profiles:a", "female", "Ann", "Lee"),
        _person("profiles:b", "female", "Bea", "Lee"),
    ])
    assert sample_persona_pair(pool, random.Random(1), "train", slots, persona=1, sex=None,
                               exclude=(), shape_seed="s", max_target_redraws=8) is None

    # One person with a different surname is enough, and the redraws are counted.
    pool.profiles.append(_person("profiles:c", "female", "Cal", "Diaz"))
    pair = sample_persona_pair(pool, random.Random(1), "train", slots, persona=1, sex=None,
                               exclude=(), shape_seed="s", max_target_redraws=32)
    assert pair is not None and pair.source_values != pair.target_values


def _per_persona_cache(tmp_path, **overrides):
    openpii_rows, privasis_rows = _per_persona_rows()
    pool_root, templates_root = tmp_path / "pool", tmp_path / "templates"
    if not pool_root.exists():
        _write_pool(pool_root, "profiles", 40, profile=_formatted_profile)
        _write_pool(pool_root, "mockaroo_profiles", 40, profile=_formatted_profile)
        _write_templates(templates_root, "openpii", openpii_rows)
        _write_templates(templates_root, "privasis", privasis_rows)
    return build_template_profile_cache(
        templates_root=templates_root, sources=("openpii", "privasis"), profile_root=pool_root,
        profile_cache=None, validation_size=4, split_seed=1, validation_percent=0,
        workers=1, chunk_size=2, upsample_factor=8, anglophone_profiles=0,
        per_persona=True, **overrides,
    )


def test_per_persona_build_gives_every_person_their_own_surrogate(tmp_path):
    from src.edit_regen.data.templates import CachedPerPersonaTemplateDataset

    cache = tmp_path / "cache"
    manifest = _per_persona_cache(tmp_path, cache_path=cache)
    assert manifest["algorithm"] == "template-profile-per-persona-v7"
    assert manifest["split_counts"] == {"train": 2, "validation": 0}
    assert manifest["templates"]["per_persona"] is True
    assert manifest["templates"]["subject_persona"] is None
    assert "third_party_mapped" not in manifest["filled"]
    statistics = manifest["statistics"]["train"]
    # Two people in the OpenPII case, four in the Privasis log.
    assert statistics["personas"] == 6
    assert statistics["multi_persona_documents"] == 2
    assert statistics["max_personas"] == 4
    assert statistics["sex_fills"] == 2
    assert statistics["sex_constrained_personas"] == 2
    assert statistics["sex_conflicts"] == 0
    assert statistics.get("copy_only_documents", 0) == 0

    dataset = CachedPerPersonaTemplateDataset(cache_path=cache, split="train")
    rows = {row["document_id"]: row for row in (dataset[index] for index in range(len(dataset)))}
    case = rows["openpii:0:openpii0"]
    log = rows["privasis:0:privasis0"]
    assert sorted({span["persona"] for span in case["char_spans"]}) == [1, 2]
    assert sorted({span["persona"] for span in log["char_spans"]}) == [1, 2, 3, 4]
    # The subject's pair is the row's pair, and it is one of the people drawn.
    assert case["user_id"] != case["label_user_id"]

    def values(row, key):
        return [row[f"{key}_text"][span[f"{key}_start"]:span[f"{key}_end"]]
                for span in row["char_spans"]]

    for row in (case, log):
        # Nobody in a document is anybody else, on either side of the pair.
        people = {}
        for span, source_value, target_value in zip(row["char_spans"], values(row, "source"),
                                                    values(row, "target")):
            if span["pii_type"] != "name":
                continue
            people.setdefault(span["persona"], set()).add((source_value, target_value))
        assert all(len(rendered) == 1 for rendered in people.values())
        rendered = [next(iter(value)) for value in people.values()]
        assert len({source for source, _ in rendered}) == len(people)
        assert len({target for _, target in rendered}) == len(people)

    # A sex annotation is text, not an edit: it reads the same on both sides.
    assert "Sex: F\n" in case["source_text"] and "Sex: F\n" in case["target_text"]
    assert "Sex: M\n" in case["source_text"] and "Sex: M\n" in case["target_text"]
    assert not any(span["pii_type"] == "sex" for span in case["char_spans"])
    # Two mentions of one person are one person: the same name, twice.
    director = [(source, target) for span, source, target
                in zip(log["char_spans"], values(log, "source"), values(log, "target"))
                if span["persona"] == 2 and span["pii_type"] == "name"]
    assert len(director) == 2 and director[0] == director[1]

    for row in rows.values():
        spliced, cursor = [], 0
        for edit in row["edit_spans"]:
            spliced.extend(row["input_ids"][cursor:edit["source_start"]])
            spliced.extend(edit["target_ids"])
            cursor = edit["source_end"]
        spliced.extend(row["input_ids"][cursor:])
        assert spliced == row["target_input_ids"]


def test_per_persona_targets_are_written_in_the_source_s_format(tmp_path):
    from src.edit_regen.data.formats import value_template
    from src.edit_regen.data.templates import (
        MAX_TARGET_REDRAWS,
        CachedPerPersonaTemplateDataset,
    )

    cache = tmp_path / "cache"
    manifest = _per_persona_cache(tmp_path, cache_path=cache)
    policy = manifest["templates"]["format_transfer"]
    assert "date_of_birth" in policy["fields"] and "email" not in policy["fields"]
    assert policy["slashed_date_orders"]["mockaroo_profiles"] == ["MDY"]
    assert manifest["templates"]["max_target_redraws"] == MAX_TARGET_REDRAWS
    assert manifest["templates"]["persona_policy"]["catchall_labels"]
    assert manifest["templates"]["sex_policy"]["classes"] == ["male", "female", "other"]
    statistics = manifest["statistics"]["train"]
    transferred = {key: value for key, value in statistics.items()
                   if key.startswith("format_transfer_") and key != "format_transfer_spans"}
    assert transferred and sum(transferred.values()) == statistics["format_transfer_spans"]

    # The two subsets of the miniature pool write a date and a card
    # differently, and a target drawn from either is written the source's way.
    dataset = CachedPerPersonaTemplateDataset(cache_path=cache, split="train")
    case = {row["document_id"]: row for row in (dataset[index]
                                                for index in range(len(dataset)))}["openpii:0:openpii0"]
    formatted = 0
    for span in case["char_spans"]:
        if span["pii_type"] not in ("date_of_birth", "credit_card_number"):
            continue
        formatted += 1
        source = case["source_text"][span["source_start"]:span["source_end"]]
        target = case["target_text"][span["target_start"]:span["target_end"]]
        assert value_template(source) == value_template(target), (span["pii_type"], source, target)
        assert source != target
    assert formatted == 2


def test_per_persona_readers_refuse_every_other_generation(tmp_path):
    from src.edit_regen.data.natural import CachedNaturalProfileDataset
    from src.edit_regen.data.templates import (
        CachedPerPersonaTemplateDataset,
        CachedPerPersonaTextProfileTemplateDataset,
    )

    cache = tmp_path / "cache"
    _per_persona_cache(tmp_path, cache_path=cache)
    with pytest.raises(RuntimeError, match="algorithm"):
        CachedTemplateProfileDataset(cache_path=cache, split="train")
    with pytest.raises(RuntimeError, match="algorithm"):
        CachedNaturalProfileDataset(cache_path=cache, split="train")
    with pytest.raises(RuntimeError, match="algorithm"):
        CachedPerPersonaTextProfileTemplateDataset(cache_path=cache, split="train")
    assert len(CachedPerPersonaTemplateDataset(cache_path=cache, split="train")) == 2


def test_per_persona_text_prefix_carries_every_target_before_one_eos(tmp_path):
    from src.edit_regen.config.arguments import QWEN_REPOSITORY, QWEN_REVISION
    from src.edit_regen.data.factory import DataMode, build_data_bundle
    from src.edit_regen.data.templates import (
        CachedPerPersonaTemplateDataset,
        CachedPerPersonaTextProfileTemplateDataset,
    )
    from src.edit_regen.models.regen import RegenTokenizer

    plain = _per_persona_cache(tmp_path, cache_path=tmp_path / "plain")
    manifest = _per_persona_cache(tmp_path, cache_path=tmp_path / "text", text_profile=True)
    assert manifest["algorithm"] == "template-profile-per-persona-text-prefix-v3"
    assert manifest["split_counts"] == plain["split_counts"]
    assert "encoder_tokenizer_fingerprint" not in manifest

    tokenizer = RegenTokenizer.from_pretrained(
        QWEN_REPOSITORY, revision=QWEN_REVISION, local_files_only=True
    )
    text = CachedPerPersonaTextProfileTemplateDataset(
        cache_path=tmp_path / "text", split="train", tokenizer=tokenizer
    )
    reference = CachedPerPersonaTemplateDataset(
        cache_path=tmp_path / "plain", split="train", tokenizer=tokenizer
    )
    assert text.profile_prefix
    by_document = {row["document_id"]: row for row in (text[index] for index in range(len(text)))}
    for index in range(len(reference)):
        plain_row = reference[index]
        row = by_document[plain_row["document_id"]]
        prefix = row["profile_length"]
        # One EOS closes the whole prefix, because the model splits the row on
        # its first EOS; the profiles are lines inside it.
        assert row["input_ids"][prefix - 1] == tokenizer.eos_token_id
        assert tokenizer.eos_token_id not in row["input_ids"][:prefix - 1]
        rendered = tokenizer.decode(row["input_ids"][:prefix - 1])
        personas = len({span["persona"] for span in plain_row["char_spans"]})
        assert rendered.count("given_name:") == personas
        assert rendered.split("\n")[0].startswith("region:")
        assert row["input_ids"][prefix:] == plain_row["input_ids"]
        assert row["labels"] == [-100] * prefix + plain_row["labels"]
        assert row["edit_spans"] == plain_row["edit_spans"]
        assert row["char_spans"] == plain_row["char_spans"]
        assert row["label_user_id"] == plain_row["label_user_id"]
        assert "encoder_input_ids" not in row

    catalog = {
        "text": {"_target_": "src.edit_regen.data.templates.CachedPerPersonaTextProfileTemplateDataset",
                 "cache_path": str(tmp_path / "text"), "split": "train"},
        "plain": {"_target_": "src.edit_regen.data.templates.CachedPerPersonaTemplateDataset",
                  "cache_path": str(tmp_path / "plain"), "split": "train"},
    }
    args = SimpleNamespace(tasks=["text"], num_samples=None, canvas_max_length=None)
    with pytest.raises(ValueError, match="carries the target profile inside input_ids"):
        build_data_bundle(args, tokenizer, mode=DataMode.PROFILE_CONDITIONED_REGEN,
                          catalog=catalog, upsample_factor=8)
    bundle = build_data_bundle(args, tokenizer, mode=DataMode.PROFILE_CONDITIONED_REGEN,
                               catalog=catalog, upsample_factor=8, profile_prefix=True)
    batch = bundle.collator([text[0], text[1]])
    assert set(batch) >= {"input_ids", "attention_mask", "labels", "edit_spans"}
    assert not any(key.startswith("encoder_") for key in batch)


def test_persona_policies_are_exclusive(tmp_path):
    with pytest.raises(ValueError, match="exclusive"):
        _per_persona_cache(tmp_path, cache_path=tmp_path / "cache", ignore_personas=True)


def test_the_cli_refuses_two_persona_policies_and_records_per_persona(monkeypatch):
    from src.edit_regen.data.commands import precompute_template_profiles as command

    recorded: dict = {}

    def fake_build(**kwargs):
        recorded.update(kwargs)
        return {"statistics": {}, "max_required_upsample_factor": 1, "upsample_factor": 2,
                "skipped": {}}

    monkeypatch.setattr(command, "build_template_profile_cache", fake_build)
    monkeypatch.setattr(sys, "argv", ["precompute_template_profiles", "--workers", "8",
                                      "--per-persona", "--output", "cache dir"])
    command.main()
    assert recorded["per_persona"] is True and recorded["ignore_personas"] is False
    assert recorded["build_command"] == (
        "bash bash_scripts/regen/precompute_template_profiles.bash "
        "--workers 8 --per-persona --output 'cache dir'"
    )

    monkeypatch.setattr(sys, "argv", ["precompute_template_profiles",
                                      "--per-persona", "--ignore-personas"])
    with pytest.raises(SystemExit):
        command.main()
