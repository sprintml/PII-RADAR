"""The status-combination rule, pinned so it cannot drift silently."""

import pytest

from src.detection_bench.pii_quality.taxonomy import Kind
from src.detection_bench.pii_quality.verdict import CheckResult, Status, Verdict, worst


@pytest.mark.parametrize(
    "statuses, expected",
    [
        ((), Status.UNCHECKED),
        ((Status.VALID,), Status.VALID),
        ((Status.VALID, Status.VALID), Status.VALID),
        ((Status.VALID, Status.UNCHECKED), Status.UNCHECKED),
        ((Status.VALID, Status.SUSPECT), Status.SUSPECT),
        ((Status.UNCHECKED, Status.SUSPECT), Status.SUSPECT),
        ((Status.VALID, Status.UNCHECKED, Status.SUSPECT, Status.INVALID), Status.INVALID),
        ((Status.INVALID, Status.VALID), Status.INVALID),
    ],
)
def test_worst_folds_statuses(statuses, expected):
    assert worst(statuses) is expected


def test_unchecked_outranks_valid_so_partial_verification_is_not_reported_as_clean():
    # A shape check passing while the real checksum is unavailable must not read as VALID.
    verdict = Verdict.from_checks(
        Kind.SSN,
        [CheckResult("identifier_format", Status.VALID), CheckResult("checksum_unavailable", Status.UNCHECKED)],
    )
    assert verdict.status is Status.UNCHECKED


def test_verdict_exposes_failed_and_suspect_check_names():
    verdict = Verdict.from_checks(
        Kind.CREDIT_CARD,
        [
            CheckResult("card_charset", Status.VALID),
            CheckResult("luhn", Status.INVALID, "checksum mismatch"),
            CheckResult("test_pan", Status.SUSPECT),
        ],
    )
    assert verdict.status is Status.INVALID
    assert verdict.failed_checks == ("luhn",)
    assert verdict.suspect_checks == ("test_pan",)


def test_as_dict_round_trips_detail_and_evidence():
    verdict = Verdict.from_checks(
        Kind.IPV4, [CheckResult("malformed_ipv4", Status.INVALID, "bad octet", {"octet": "521"})]
    )
    assert verdict.as_dict() == {
        "kind": "IPV4",
        "status": "invalid",
        "checks": [
            {"name": "malformed_ipv4", "status": "invalid", "detail": "bad octet", "evidence": {"octet": "521"}}
        ],
    }
