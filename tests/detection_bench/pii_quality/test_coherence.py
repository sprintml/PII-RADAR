"""Region inference, cross-field corroboration, and the gazetteer lookups.

These three stages exist to turn UNCHECKED into a real verdict, so the tests that matter most are
the ones pinning what they are *not* allowed to do: infer a region from contradictory evidence,
report a defect on an uncorroborated value, or claim a verdict when the reference data is absent.
"""

from datetime import date

import numpy as np
import pytest

from src.detection_bench.pii_quality import gazetteers
from src.detection_bench.pii_quality.checks.identifiers import check_national_identifier, check_opaque_identifier
from src.detection_bench.pii_quality.checks.textlike import check_textlike
from src.detection_bench.pii_quality.coherence import corroborations, region_conflict
from src.detection_bench.pii_quality.regions import (
    SOURCE_IBAN,
    SOURCE_PHONE,
    SOURCE_REGION_COLUMN,
    SOURCE_ZIPCODE,
    infer_region,
    is_region_inferred,
    resolve_region,
)
from src.detection_bench.pii_quality.registry import validate_value
from src.detection_bench.pii_quality.taxonomy import Kind
from src.detection_bench.pii_quality.verdict import Status

REFERENCE_DATE = date(2026, 1, 1)

# A real Polish IBAN (mod-97 valid) and a real Polish mobile number, used as region evidence.
POLISH_IBAN = "PL61109010140000071219812874"
POLISH_PHONE = "+48 512 345 678"


def test_phone_country_code_names_the_region():
    assert infer_region(phone_values=[POLISH_PHONE]).region == "PL"
    assert infer_region(phone_values=[POLISH_PHONE]).source == SOURCE_PHONE


def test_a_national_number_names_nothing():
    """Without a `+` prefix the number could be from anywhere, so it must not pin a region."""
    assert infer_region(phone_values=["512 345 678"]).region is None


def test_iban_prefix_names_the_region_only_when_mod97_passes():
    assert infer_region(iban_values=[POLISH_IBAN]).region == "PL"
    assert infer_region(iban_values=["PL61109010140000071219812875"]).region is None


@pytest.mark.parametrize(
    "postcode, expected",
    [("EH7 4DR", "GB"), ("B0N 1X0", "CA"), ("00-950", "PL"), ("1012 AB", "NL"), ("80227", None)],
)
def test_only_distinctive_postcodes_name_a_region(postcode, expected):
    """`80227` is a US, German, French and Spanish postcode at once and so identifies nothing."""
    assert infer_region(zipcode_values=[postcode]).region == expected


def test_contradictory_signals_pin_no_region():
    """A French IBAN beside an Australian phone number describes nobody; guessing would be worse."""
    resolution = infer_region(phone_values=["+61 2 9374 4000"], iban_values=[POLISH_IBAN])
    assert resolution.region is None
    assert set(resolution.signals.values()) == {"AU", "PL"}


def test_a_stated_region_always_wins_over_inference():
    resolution = resolve_region(region="US", phone_values=[POLISH_PHONE])
    assert (resolution.region, resolution.source) == ("US", SOURCE_REGION_COLUMN)
    assert not resolution.is_inferred
    # The contradicting signal is still recorded, because that is the coherence finding.
    assert resolution.signals[SOURCE_PHONE] == "PL"


def test_inference_only_fills_records_that_resolved_to_nothing():
    """Every previously resolvable path must return exactly what it returned before."""
    assert resolve_region(locale="en_US", phone_values=[POLISH_PHONE]).region == "US"
    assert resolve_region(language="fr", phone_values=[POLISH_PHONE]).region == "FR"
    assert resolve_region(country_values=("Poland",), phone_values=["+61 2 9374 4000"]).region == "PL"


def test_a_failure_under_an_inferred_region_is_only_suspect(make_context):
    """If the deduction is wrong, so is the failure -- so it must never retire a span."""
    context = make_context(
        Kind.NATIONAL_ID, region="PL", region_source=SOURCE_PHONE, label="NATIONALID"
    )
    checks = check_national_identifier("44051401358", context)
    statuses = {c.name: c.status for c in checks}
    assert statuses["checksum"] is Status.SUSPECT
    assert is_region_inferred(SOURCE_PHONE)


def test_the_same_failure_under_a_stated_region_is_invalid(make_context):
    context = make_context(
        Kind.NATIONAL_ID, region="PL", region_source=SOURCE_REGION_COLUMN, label="NATIONALID"
    )
    statuses = {c.name: c.status for c in check_national_identifier("44051401358", context)}
    assert statuses["checksum"] is Status.INVALID


def test_a_postcode_never_confirms_the_region_it_produced(make_context):
    """Checking `EH7 4DR` against a GB pattern deduced from `EH7 4DR` proves nothing."""
    context = make_context(Kind.ZIPCODE, region="GB", region_source=SOURCE_ZIPCODE, label="ZIPCODE")
    verdict = validate_value("EH7 4DR", context)
    statuses = {c.name: c.status for c in verdict.checks}
    assert statuses["zip_region_format"] is Status.UNCHECKED


def test_region_conflict_reports_every_signal():
    finding = region_conflict("US", {SOURCE_PHONE: "PL", SOURCE_IBAN: "PL"})
    assert finding is not None
    name, evidence = finding
    assert name == "region_incoherent"
    assert evidence["resolved"] == "US"


def test_agreeing_signals_are_not_a_conflict():
    assert region_conflict("PL", {SOURCE_PHONE: "PL", SOURCE_IBAN: "PL"}) is None
    assert region_conflict(None, {}) is None


def test_a_name_reproduced_in_the_email_is_corroborated(make_context):
    context = make_context(
        Kind.PERSON_NAME,
        label="GIVENNAME",
        sibling_values={Kind.EMAIL: ("ada.lovelace@proton.me",)},
    )
    results = corroborations("Ada Lovelace", context)
    assert [c.name for c in results] == ["identity_corroborated"]
    assert results[0].status is Status.VALID


def test_corroboration_supersedes_the_deferral_placeholder(make_context):
    """The placeholder is UNCHECKED, which outranks VALID -- leaving it in would hide the evidence."""
    context = make_context(
        Kind.USERNAME, label="USERNAME", sibling_values={Kind.PERSON_NAME: ("Ada Lovelace",)}
    )
    verdict = validate_value("alovelace", context)
    assert verdict.status is Status.VALID
    assert "no_value_validator" not in {c.name for c in verdict.checks}


def test_an_uncorroborated_value_is_never_a_defect(make_context):
    """Real people have usernames unrelated to their names; absence of evidence is not a failure."""
    context = make_context(
        Kind.USERNAME, label="USERNAME", sibling_values={Kind.PERSON_NAME: ("Ada Lovelace",)}
    )
    verdict = validate_value("xX_dragon_Xx", context)
    assert verdict.status is Status.UNCHECKED
    assert corroborations("xX_dragon_Xx", context) == []


def test_short_tokens_do_not_corroborate(make_context):
    """`an` and `de` appear inside half the addresses in any corpus."""
    context = make_context(Kind.PERSON_NAME, label="NAME", sibling_values={Kind.EMAIL: ("an.de@x.com",)})
    assert corroborations("An De", context) == []


def test_an_address_component_is_corroborated_by_the_address(make_context):
    context = make_context(
        Kind.CITY, label="CITY", sibling_values={Kind.ADDRESS: ("12 Rue Lafitte, 75009 Paris",)}
    )
    assert [c.name for c in corroborations("Paris", context)] == ["component_of_address"]


def test_passport_matching_its_country_format_is_valid(make_context):
    context = make_context(Kind.PASSPORT, label="IDCARDNUM", region="PL", region_source="region")
    statuses = {c.name: c.status for c in check_opaque_identifier("AB1234567", context)}
    assert statuses["passport_national_format"] is Status.VALID
    assert "checksum_unavailable" not in statuses


def test_passport_not_matching_its_country_format_is_only_suspect(make_context):
    """Issuers revise their series; a mismatch is a doubt, never a fabricated defect."""
    context = make_context(Kind.PASSPORT, label="IDCARDNUM", region="PL", region_source="region")
    statuses = {c.name: c.status for c in check_opaque_identifier("123456789", context)}
    assert statuses["passport_national_format"] is Status.SUSPECT


def test_a_passport_format_mismatch_under_an_inferred_region_is_not_reported(make_context):
    """`XJ-4M2Q9Z8` is not a US passport, but `US` came from a phone prefix -- so we know nothing."""
    context = make_context(Kind.PASSPORT, label="IDCARDNUM", region="US", region_source=SOURCE_PHONE)
    statuses = {c.name: c.status for c in check_opaque_identifier("XJ-4M2Q9Z8", context)}
    assert "passport_national_format" not in statuses
    assert statuses["checksum_unavailable"] is Status.UNCHECKED


def test_a_passport_format_match_counts_even_under_an_inferred_region(make_context):
    """A value cannot land on a country's documented format by accident."""
    context = make_context(Kind.PASSPORT, label="IDCARDNUM", region="PL", region_source=SOURCE_PHONE)
    statuses = {c.name: c.status for c in check_opaque_identifier("AB1234567", context)}
    assert statuses["passport_national_format"] is Status.VALID


@pytest.mark.parametrize("value", ["Joanna Mountains", "Bernard Inlet", "Seth Path", "Andrew Lights"])
def test_the_street_lexicon_covers_the_postal_standard_not_just_the_common_words(value, make_context):
    """These are all USPS Publication 28 suffixes; a short hand-written list misses them."""
    context = make_context(Kind.STREET, label="STREET", language="en")
    statuses = {c.name: c.status for c in check_textlike(value, context)}
    assert statuses["street_type"] is Status.VALID


def test_passport_with_no_region_stays_unchecked(make_context):
    context = make_context(Kind.PASSPORT, label="IDCARDNUM")
    statuses = {c.name: c.status for c in check_opaque_identifier("AB1234567", context)}
    assert statuses["checksum_unavailable"] is Status.UNCHECKED


@pytest.fixture
def reference_dir(tmp_path, monkeypatch, isolate_reference_data):
    """A miniature gazetteer, so the lookups are testable without the 400 MB download.

    Depends on `isolate_reference_data` so it patches *after* the autouse isolation, not before it.
    """
    monkeypatch.setattr(gazetteers, "REFERENCE_DIR", tmp_path)
    monkeypatch.setattr(gazetteers, "POSTAL_DIR", tmp_path / "postal")
    gazetteers.load_set.cache_clear()
    gazetteers.postal_places.cache_clear()
    yield tmp_path
    gazetteers.load_set.cache_clear()
    gazetteers.postal_places.cache_clear()


def _write_set(directory, name, values):
    np.save(directory / f"{name}.npy", gazetteers.build_set(values))


def test_lookups_report_unchecked_when_the_reference_data_is_absent(reference_dir, make_context):
    """The pipeline must run identically on a machine that never fetched the gazetteers."""
    assert gazetteers.contains(gazetteers.CITIES, "Kraków") is None
    verdict = validate_value("Kraków", make_context(Kind.CITY, label="CITY"))
    assert verdict.status is Status.UNCHECKED


def test_a_known_city_is_valid_and_an_invented_one_is_suspect(reference_dir, make_context):
    _write_set(reference_dir, gazetteers.CITIES, ["Kraków", "Edinburgh"])
    assert validate_value("Krakow", make_context(Kind.CITY, label="CITY")).status is Status.VALID
    verdict = validate_value("North Melissaburgh", make_context(Kind.CITY, label="CITY"))
    assert verdict.status is Status.SUSPECT
    assert "city_known" in {c.name for c in verdict.checks}


def test_accents_and_case_do_not_decide_a_lookup(reference_dir):
    _write_set(reference_dir, gazetteers.CITIES, ["Genève"])
    assert gazetteers.contains(gazetteers.CITIES, "geneve") is True
    assert gazetteers.contains(gazetteers.CITIES, "GENÈVE") is True


@pytest.mark.parametrize("city", ["الرياض", "北京", "Москва", "Αθήνα", "서울"])
def test_non_latin_scripts_survive_folding(reference_dir, city):
    """Folding to `[0-9a-z]` empties them, which would fail every non-Latin lookup by construction."""
    assert gazetteers.fold(city) != ""
    _write_set(reference_dir, gazetteers.CITIES, [city])
    assert gazetteers.contains(gazetteers.CITIES, city) is True


def test_non_latin_values_corroborate(make_context):
    context = make_context(
        Kind.PERSON_NAME, label="NAME", sibling_values={Kind.USERNAME: ("Москва_2024",)}
    )
    assert [c.name for c in corroborations("Москва", context)] == ["identity_corroborated"]


def test_a_recognised_family_name_is_enough(reference_dir, make_context):
    _write_set(reference_dir, gazetteers.GIVEN_NAMES, ["Ada"])
    _write_set(reference_dir, gazetteers.FAMILY_NAMES, ["Lovelace"])
    context = make_context(Kind.PERSON_NAME, label="GIVENNAME")
    assert validate_value("Dr. Ada M. Lovelace", context).status is Status.VALID
    assert validate_value("Zzzq Vvvx", context).status is Status.SUSPECT


@pytest.mark.parametrize(
    "value, language, expected",
    [
        ("Rue Lafitte", "fr", Status.VALID),
        ("Maple Street", "en", Status.VALID),
        ("Broadway", "en", Status.SUSPECT),
        ("Broadway", "ja", Status.UNCHECKED),
    ],
)
def test_street_type_is_only_judged_in_a_language_we_have_a_lexicon_for(
    value, language, expected, make_context
):
    context = make_context(Kind.STREET, label="STREET", language=language)
    statuses = [c.status for c in check_textlike(value, context)]
    assert expected in statuses


def test_postcode_and_city_must_describe_the_same_place(reference_dir, make_context):
    postal = reference_dir / "postal"
    postal.mkdir()
    import gzip

    with gzip.open(postal / "GB.tsv.gz", "wt", encoding="utf-8") as handle:
        handle.write("eh7 4dr\tedinburgh\n")
    context = make_context(
        Kind.ZIPCODE, label="ZIPCODE", region="GB", region_source="region",
        sibling_values={Kind.CITY: ("Edinburgh",)},
    )
    assert validate_value("EH7 4DR", context).status is Status.VALID

    mismatched = make_context(
        Kind.ZIPCODE, label="ZIPCODE", region="GB", region_source="region",
        sibling_values={Kind.CITY: ("Glasgow",)},
    )
    verdict = validate_value("EH7 4DR", mismatched)
    assert verdict.status is Status.SUSPECT
    assert "postal_city_match" in {c.name for c in verdict.checks}


@pytest.mark.parametrize(
    "registry_code, value",
    [
        # GeoNames records the UK by outward code and Canada by forward sortation area, so the
        # value is finer-grained than the registry it is looked up in.
        ("eh7", "EH7 4DR"),
        ("b0n", "B0N 1X0"),
        # The US registry has no ZIP+4, so the four-digit extension has to fall away too.
        ("80227", "80227-3909"),
    ],
)
def test_a_coarser_registry_still_recognises_a_full_postcode(
    reference_dir, make_context, registry_code, value
):
    """Looking the value up verbatim would report almost every UK postcode as unregistered."""
    import gzip

    postal = reference_dir / "postal"
    postal.mkdir(exist_ok=True)
    with gzip.open(postal / "XX.tsv.gz", "wt", encoding="utf-8") as handle:
        handle.write(f"{registry_code}\tsomewhere\n")
    context = make_context(Kind.ZIPCODE, label="ZIPCODE", region="XX", region_source="region")
    statuses = {c.name: c.status for c in validate_value(value, context).checks}
    assert statuses["postal_registered"] is Status.VALID


def _gb_registry(reference_dir, row="eh7 4dr\tedinburgh\n"):
    import gzip

    postal = reference_dir / "postal"
    postal.mkdir(exist_ok=True)
    with gzip.open(postal / "GB.tsv.gz", "wt", encoding="utf-8") as handle:
        handle.write(row)


def test_an_empty_city_neither_agrees_nor_disagrees(reference_dir, make_context):
    """Comparing it would report a mismatch against every postcode on the record."""
    _gb_registry(reference_dir)
    context = make_context(
        Kind.ZIPCODE, label="ZIPCODE", region="GB", region_source="region",
        sibling_values={Kind.CITY: ("",)},
    )
    verdict = validate_value("EH7 4DR", context)
    assert verdict.status is Status.VALID
    assert "postal_city_match" not in {c.name for c in verdict.checks}


@pytest.mark.parametrize("city", ["Edinburgh", "Edinburgh City Centre", "edinburgh"])
def test_a_city_matches_a_registry_place_in_either_direction(reference_dir, make_context, city):
    """The registry names districts where records name cities, and sometimes the reverse."""
    _gb_registry(reference_dir)
    context = make_context(
        Kind.ZIPCODE, label="ZIPCODE", region="GB", region_source="region",
        sibling_values={Kind.CITY: (city,)},
    )
    assert validate_value("EH7 4DR", context).status is Status.VALID


def test_an_unregistered_postcode_is_suspect_not_invalid(reference_dir, make_context):
    """GeoNames postal coverage is partial for many countries, so absence is a doubt."""
    postal = reference_dir / "postal"
    postal.mkdir()
    import gzip

    with gzip.open(postal / "GB.tsv.gz", "wt", encoding="utf-8") as handle:
        handle.write("eh7 4dr\tedinburgh\n")
    context = make_context(Kind.ZIPCODE, label="ZIPCODE", region="GB", region_source="region")
    verdict = validate_value("EH9 9ZZ", context)
    assert verdict.status is Status.SUSPECT
    assert {c.name for c in verdict.checks if c.status is Status.SUSPECT} == {"postal_registered"}
