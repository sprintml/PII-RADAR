"""Government, tax and bank identifier checks."""

import random

import pytest

from src.detection_bench.pii_quality.checks.identifiers import STDNUM_MODULES_BY_KIND_REGION
from src.detection_bench.pii_quality.registry import validate_value
from src.detection_bench.pii_quality.taxonomy import Kind
from src.detection_bench.pii_quality.verdict import Status


@pytest.mark.parametrize(
    "value, region, expected_status",
    [
        ("536-90-4399", "US", Status.VALID),
        ("536 90 4399", "US", Status.VALID),
        # Area codes the SSA never issues.
        ("666-12-3456", "US", Status.INVALID),
        ("900-00-0000", "US", Status.INVALID),
        ("000-12-3456", "US", Status.INVALID),
        # The SSA promotional number from the 1938 wallet insert.
        ("078-05-1120", "US", Status.INVALID),
        # A real corpus value: ten digits is not an SSN at all.
        ("5239340685", "US", Status.INVALID),
    ],
)
def test_us_ssn(make_context, value, region, expected_status):
    assert validate_value(value, make_context(Kind.SSN, region=region)).status is expected_status


def test_ssn_without_a_region_is_unchecked_not_valid(make_context):
    """The core false-positive guard: no region means no verdict, never a free pass."""
    verdict = validate_value("536-90-4399", make_context(Kind.SSN))
    assert verdict.status is Status.UNCHECKED
    assert "checksum_unavailable" in {c.name for c in verdict.checks}


@pytest.mark.parametrize(
    "value, region, expected_status",
    [
        ("44051401359", "PL", Status.VALID),  # valid PESEL
        ("83010512345", "PL", Status.INVALID),  # checksum mismatch
        ("100000009", "NL", Status.VALID),  # valid BSN
        ("100000000", "NL", Status.INVALID),
    ],
)
def test_national_id_uses_the_region_module(make_context, value, region, expected_status):
    assert validate_value(value, make_context(Kind.NATIONAL_ID, region=region)).status is expected_status


def test_national_id_in_a_region_without_a_module_is_unchecked(make_context):
    """`stdnum` ships no GB national-insurance module, so GB IDs cannot be checksummed."""
    assert (Kind.NATIONAL_ID, "GB") not in STDNUM_MODULES_BY_KIND_REGION
    verdict = validate_value("QQ123456C", make_context(Kind.NATIONAL_ID, region="GB"))
    assert verdict.status is Status.UNCHECKED


def test_probed_module_table_contains_only_importable_modules():
    """Guards against a hand-written table drifting from what stdnum actually ships."""
    import importlib

    for (_, region), modules in STDNUM_MODULES_BY_KIND_REGION.items():
        for name in modules:
            assert importlib.import_module(f"stdnum.{region.lower()}.{name}")


@pytest.mark.parametrize(
    "value, expected_status",
    [
        ("GB82 WEST 12345698765432", Status.VALID),
        ("DE89 3704 0044 0532 0130 00", Status.VALID),
        ("GB82 WEST 12345698765433", Status.INVALID),
        ("not an iban", Status.INVALID),
    ],
)
def test_iban(make_context, value, expected_status):
    assert validate_value(value, make_context(Kind.IBAN)).status is expected_status


@pytest.mark.parametrize("kind", [Kind.PASSPORT, Kind.DRIVER_LICENSE, Kind.GENERIC_ID])
def test_opaque_identifiers_are_never_invalid_on_shape_alone(make_context, kind):
    """No public checksum exists for these, so a definitive failure would be a fabrication."""
    assert validate_value("DJ2358811", make_context(kind)).status is not Status.INVALID


def test_passport_that_is_not_icao_shaped_is_suspect(make_context):
    verdict = validate_value("PASSPORT-0000-1234-5678", make_context(Kind.PASSPORT))
    assert verdict.status is Status.SUSPECT


def test_module_accepts_survives_a_library_bug():
    """`stdnum.cn.ric` raises KeyError on some inputs; that must read as "not valid", not crash."""
    from stdnum.cn import ric

    from src.detection_bench.pii_quality.checks.identifiers import module_accepts

    # This value reaches the birthplace lookup and raises KeyError inside stdnum itself.
    assert module_accepts(ric, ("530321197607064111",)) is False


def test_discriminative_gate_excludes_format_only_validators():
    """Modules with a high base rate would inflate every dataset's score in the any-region sweep."""
    from src.detection_bench.pii_quality.checks.identifiers import DISCRIMINATIVE_MODULES

    assert "de.stnr" not in DISCRIMINATIVE_MODULES  # accepts ~41% of random digit strings
    assert "us.ssn" not in DISCRIMINATIVE_MODULES  # a range check, not a checksum
    assert DISCRIMINATIVE_MODULES  # but the gate must not empty the table either


@pytest.mark.parametrize("kind", [Kind.NATIONAL_ID, Kind.TAX_ID])
def test_any_region_sweep_rarely_accepts_a_random_digit_string(kind):
    """The property that matters is the sweep's *combined* false-positive rate, not any one module.

    Asking "is this a valid identifier in any of ~40 countries" is a multiple-comparisons problem:
    ungated, the TAX_ID sweep accepts 75% of random digit strings and would report almost every
    value VALID. Gated to discriminative modules it accepts under 5%.
    """
    from src.detection_bench.pii_quality.checks.identifiers import _any_region_checksum

    # Deterministic pseudo-random strings, distinct from the seed used to build the gate itself.
    rng = random.Random(12345)
    samples = ["".join(rng.choice("0123456789") for _ in range(rng.choice([9, 10, 11, 12]))) for _ in range(400)]
    accepted = sum(_any_region_checksum(s, kind).status is Status.VALID for s in samples)
    assert accepted / len(samples) < 0.05
