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
from src.edit_regen.data.templates import (
    CachedTextProfileTemplateDataset,
    ADDRESS_SHAPES,
    address_groups,
    address_shape,
    address_shapes,
    CachedTemplateProfileDataset,
    Slot,
    build_template_profile_cache,
    plan_template,
    required_fields,
    slot_value,
)


def _span(start, end, type_, value, persona=1):
    return dict(start=start, end=end, type=type_, source_label=type_, value=value, persona=persona)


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


def test_building_number_and_street_merge_into_one_address_slot():
    template = "At <ADDRESS_BUILDINGNUM> <ADDRESS_STREET>, <ADDRESS_CITY>. Unit <ADDRESS_BUILDINGNUM>."
    spans = [
        _span(3, 24, "ADDRESS_BUILDINGNUM", "12"),
        _span(25, 41, "ADDRESS_STREET", "High St"),
        _span(43, 57, "ADDRESS_CITY", "Leeds"),
        _span(64, 85, "ADDRESS_BUILDINGNUM", "7"),
    ]
    text, slots, counts = plan_template(template, spans, [])
    assert [slot.pii_type for slot in slots] == ["address", "city"]
    assert text[slots[0].start:slots[0].end] == "<ADDRESS_BUILDINGNUM> <ADDRESS_STREET>"
    # The merged slot keeps both annotated values, not the placeholder run.
    assert slots[0].original == "12 High St"
    # A lone building number has no pool field and stays verbatim.
    assert text.endswith("Unit 7.")
    assert counts["unmapped_ADDRESS_BUILDINGNUM"] == 1


def test_kept_age_and_sex_of_the_subject_become_slots():
    template = "Age: 46, Sex: Female, Age: 12"
    kept = [_kept(5, 7, "AGE", "46"), _kept(14, 20, "SEX", "Female"), _kept(27, 29, "AGE", "12", persona=2)]
    text, slots, _ = plan_template(template, [], kept)
    assert text == template
    assert [(slot.pii_type, slot.original) for slot in slots] == [("age", "46"), ("sex", "Female")]


def test_slot_values_compose_and_match_surface_form():
    profile = dict(given_name="Maria", last_name="Dias", address="Alameda Real, 217",
                   postcode="46425-000", city="Lagoa Real", state="Bahia", country="Brazil",
                   sex="non-binary", age="69")
    assert slot_value(profile, Slot(0, 1, "name", "")) == "Maria Dias"
    address = Slot(0, 1, "full_address", "")
    assert slot_value(profile, address, "{address}, {postcode}, {city}, {country}") == \
        "Alameda Real, 217, 46425-000, Lagoa Real, Brazil"
    assert slot_value(profile, address, "{address}") == "Alameda Real, 217"
    assert slot_value(profile, address, "{address}\n{city}, {state} {postcode}\n{country}") == \
        "Alameda Real, 217\nLagoa Real, Bahia 46425-000\nBrazil"
    with pytest.raises(ValueError, match="shape"):
        slot_value(profile, address)
    assert slot_value(profile, Slot(0, 1, "sex", "Female")) == "Non-binary"
    assert slot_value(profile, Slot(0, 1, "sex", "MALE")) == "NON-BINARY"
    assert slot_value(profile, Slot(0, 1, "sex", "M")) == "O"
    assert slot_value({**profile, "sex": "male"}, Slot(0, 1, "sex", "F")) == "M"
    assert required_fields("full_address") == ("address", "city", "country")
    assert required_fields("email") == ("email",)


def test_address_shape_is_drawn_once_and_shared_by_both_profiles():
    rich = dict(address="12 High St", city="Leeds", state="West Yorkshire",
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
    # bare street needs only `address`, which every full_address slot requires.
    thin = {**other, "state": None, "postcode": ""}
    drawn = {address_shape(random.Random(seed), rich, thin) for seed in range(200)}
    assert drawn <= {"{address}", "{address}, {city}"}


def test_one_shape_is_drawn_per_annotated_address_not_per_slot():
    """Privasis annotates one address in several surface variants, often adjacent."""
    profile = dict(address="12 High St", city="Leeds", state="West Yorkshire",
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
    rich = dict(address="12 High St", city="Leeds", state="West Yorkshire",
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


def _write_pool(root, subset, count):
    rows = [_profile(subset, index) for index in range(count)]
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
    assert types == {"name", "date_of_birth", "address", "city", "postcode", "email", "age", "sex"}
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
    assert recorded["algorithm"] == "template-profile-independent-spans-v4"

    # The v3 generation loads through the same reader: it changed what the
    # documents say, not the row layout or the upsampling contract, so a run
    # can train on either cache.
    def with_algorithm(algorithm):
        (cache / "manifest.json").write_text(json.dumps({**recorded, "algorithm": algorithm}))
        return CachedTemplateProfileDataset(cache_path=cache, split="train")

    assert len(with_algorithm("template-profile-independent-spans-v3")) == 3
    with pytest.raises(RuntimeError, match="algorithm"):
        with_algorithm("natural-profile-independent-spans-v2")
    with pytest.raises(RuntimeError, match="algorithm"):
        with_algorithm("template-profile-independent-spans-v2")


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
    assert generated["row_normalizer"] is None
    # The pool's own subset still records the render-time chain, which is the
    # pool cache's normalizer plus the street resampling.
    assert manifest["profiles"]["subsets"]["profiles"]["row_normalizer"] == \
        "address-street-number-v1+address-street-resampled-v1"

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
        "complete": True, "schema_version": 1, "algorithm": "template-profile-independent-spans-v4",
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
    assert manifest["algorithm"] == "template-profile-text-prefix-v1"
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
