"""Email and telephone checks, offline by policy: no DNS, no MX lookup, no network at all."""

from __future__ import annotations

import re
from collections.abc import Sequence

import phonenumbers
import tldextract

from ...common.value_patterns import EMAIL_RE, MAX_PHONE_DIGITS, MIN_PHONE_DIGITS, normalize_text

from ..regions import candidate_regions
from ..registry import register
from ..taxonomy import Kind
from ..verdict import CheckResult, Status, ValueContext

# `suffix_list_urls=()` is mandatory: otherwise every shard fetches the Public Suffix List.
_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)


def registrable_suffix(host: str) -> str:
    """The Public Suffix List suffix of `host` (`co.uk` for `www.bbc.co.uk`), '' when unknown."""
    return _EXTRACT(host).suffix

# RFC 2606 / RFC 6761 reserved names, plus the placeholder domains generators reach for.
RESERVED_EMAIL_DOMAINS = frozenset(
    {"example.com", "example.net", "example.org", "email.com", "domain.com", "test.com", "mail.com"}
)
RESERVED_TLDS = frozenset({"test", "invalid", "localhost", "example", "local"})

MAX_EMAIL_LENGTH = 254
MAX_EMAIL_LOCAL_LENGTH = 64

# `EMAIL_RE` allows only ASCII in the local part, so an internationalized address (RFC 6531) is
# accepted on structure alone here while its domain is still checked in full.
_INTERNATIONAL_EMAIL_RE = re.compile(r"[^\s@]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
NON_DIGITS_RE = re.compile(r"[^0-9]")
# NANP numbers reserved for fiction (555-0100 through 555-0199).
FICTIONAL_NANP_RE = re.compile(r"^\+?1?[\s\-.]?\(?\d{3}\)?[\s\-.]?555[\s\-.]?01\d{2}$")


def check_public_suffix(host: str) -> CheckResult:
    """Whether a host ends in a real public suffix, using the bundled PSL snapshot."""
    lowered = host.strip().rstrip(".").lower()
    extracted = _EXTRACT(lowered)
    if not extracted.suffix:
        tld = lowered.rsplit(".", 1)[-1] if "." in lowered else lowered
        if tld in RESERVED_TLDS:
            return CheckResult("tld_known", Status.SUSPECT, f"reserved TLD .{tld}")
        return CheckResult("tld_known", Status.INVALID, f"unknown TLD .{tld}")
    return CheckResult("tld_known", Status.VALID, evidence={"suffix": extracted.suffix})


# An obfuscated address is judged on the address underneath, so `paul [at] outlook [dot] com` is as
# VALID as `paul@outlook.com`. The word forms must be whitespace-delimited, not merely
# word-bounded: `\bat\b` would also match the `at` inside `no-at-sign.com`.
AT_TOKEN_RE = re.compile(r"\s*(?:\[\s*at\s*\]|\(\s*at\s*\)|\{\s*at\s*\})\s*|\s+at\s+", re.IGNORECASE)
DOT_TOKEN_RE = re.compile(r"\s*(?:\[\s*dot\s*\]|\(\s*dot\s*\)|\{\s*dot\s*\})\s*|\s+dot\s+", re.IGNORECASE)
# Spacing introduced around the separators, e.g. `crossrebecca@example . com`.
SPACED_SEPARATOR_RE = re.compile(r"\s*([@.])\s*")


def deobfuscate_email(text: str) -> tuple[str, bool]:
    """The plain address recovered from an obfuscated rendering, and whether anything was rewritten."""
    recovered = DOT_TOKEN_RE.sub(".", AT_TOKEN_RE.sub("@", text))
    recovered = SPACED_SEPARATOR_RE.sub(r"\1", recovered).strip()
    return recovered, recovered != text


@register(Kind.EMAIL)
def check_email(value: str, context: ValueContext) -> Sequence[CheckResult]:
    text = normalize_text(value).strip()
    notes: list[CheckResult] = []
    if not EMAIL_RE.fullmatch(text):
        recovered, rewritten = deobfuscate_email(text)
        if rewritten and EMAIL_RE.fullmatch(recovered):
            notes.append(
                CheckResult(
                    "email_obfuscated",
                    Status.VALID,
                    "at/dot obfuscation; the underlying address is well-formed",
                    {"recovered": recovered},
                )
            )
            text = recovered
        elif _INTERNATIONAL_EMAIL_RE.fullmatch(text) and not text.rpartition("@")[0].isascii():
            notes.append(CheckResult("email_international", Status.VALID, "non-ASCII local part (RFC 6531)"))
        elif rewritten and _INTERNATIONAL_EMAIL_RE.fullmatch(recovered) and not recovered.rpartition("@")[0].isascii():
            notes.append(
                CheckResult("email_obfuscated", Status.VALID, "at/dot obfuscation", {"recovered": recovered})
            )
            notes.append(CheckResult("email_international", Status.VALID, "non-ASCII local part (RFC 6531)"))
            text = recovered
        else:
            return [CheckResult("email_syntax", Status.INVALID, "does not match an address pattern")]
    local, _, domain = text.rpartition("@")
    if (
        len(text) > MAX_EMAIL_LENGTH
        or len(local) > MAX_EMAIL_LOCAL_LENGTH
        or ".." in text
        or local.startswith(".")
        or local.endswith(".")
    ):
        return [CheckResult("email_syntax", Status.INVALID, "violates address length or dot rules")]

    checks = [CheckResult("email_syntax", Status.VALID), *notes]
    checks.append(check_public_suffix(domain))
    if domain.lower() in RESERVED_EMAIL_DOMAINS:
        checks.append(CheckResult("reserved_domain", Status.SUSPECT, domain.lower()))
    else:
        checks.append(CheckResult("reserved_domain", Status.VALID))
    return checks


def _parse_in(text: str, region: str | None) -> phonenumbers.PhoneNumber | None:
    try:
        return phonenumbers.parse(text, region)
    except phonenumbers.NumberParseException:
        return None


@register(Kind.PHONE)
def check_phone(value: str, context: ValueContext) -> Sequence[CheckResult]:
    text = normalize_text(value).strip()
    digits = NON_DIGITS_RE.sub("", text)
    if not MIN_PHONE_DIGITS <= len(digits) <= MAX_PHONE_DIGITS:
        return [CheckResult("phone_digits", Status.INVALID, f"{len(digits)} digits")]
    checks = [CheckResult("phone_digits", Status.VALID)]

    regions = candidate_regions(context.region, language=context.language)
    parsed_anywhere: phonenumbers.PhoneNumber | None = None
    for index, region in enumerate(regions):
        number = _parse_in(text, region)
        if number is None:
            continue
        parsed_anywhere = parsed_anywhere or number
        if not phonenumbers.is_valid_number(number):
            continue
        # A `+` country code overrides the region passed in, so report the number's own region.
        actual = phonenumbers.region_code_for_number(number) or region
        if context.region is None:
            checks.append(CheckResult("phone_valid", Status.VALID, evidence={"region": actual}))
        elif actual == context.region:
            checks.append(CheckResult("phone_valid", Status.VALID, evidence={"region": actual}))
        else:
            # A real number from another country is SUSPECT, never INVALID.
            checks.append(
                CheckResult(
                    "phone_valid",
                    Status.SUSPECT,
                    f"valid in {actual}, not in {context.region}",
                    {"region": actual, "row_region": context.region},
                )
            )
        checks.append(_fictional_check(text, number))
        return checks

    if parsed_anywhere is None:
        checks.append(CheckResult("phone_valid", Status.INVALID, "unparseable in every candidate region"))
        return checks
    # `is_possible_number_with_reason` returns a plain int, not an enum member.
    reason = phonenumbers.ValidationResult.to_string(phonenumbers.is_possible_number_with_reason(parsed_anywhere))
    checks.append(
        CheckResult(
            "phone_valid",
            Status.INVALID,
            str(reason).lower(),
            {"regions_tried": ",".join(regions)},
        )
    )
    return checks


def _fictional_check(text: str, number: phonenumbers.PhoneNumber) -> CheckResult:
    """Flag numbers reserved for fiction, which Privasis profiles use heavily."""
    if FICTIONAL_NANP_RE.match(text):
        return CheckResult("reserved_fictional", Status.SUSPECT, "NANP 555-01xx fiction range")
    if phonenumbers.number_type(number) is phonenumbers.PhoneNumberType.UNKNOWN:
        return CheckResult("reserved_fictional", Status.SUSPECT, "unassigned number type")
    return CheckResult("reserved_fictional", Status.VALID)
