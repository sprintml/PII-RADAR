"""Government, tax and bank identifier checks.

The `stdnum` module table is probed at import and misses are dropped; any value that cannot be
checked reports UNCHECKED rather than VALID.
"""

from __future__ import annotations

import importlib
import re
from collections.abc import Sequence
from types import MappingProxyType

from stdnum import iban, luhn
from stdnum.us import ssn as us_ssn

from ...common.value_patterns import IDENTIFIER_RE, normalize_text

from ..regions import is_region_inferred
from ..registry import register
from ..taxonomy import Kind
from ..verdict import CheckResult, Status, ValueContext

MIN_IDENTIFIER_DIGITS = 2
NON_ALNUM_RE = re.compile(r"[^0-9A-Za-z]")
# ICAO 9303 machine-readable passport numbers are 6-9 alphanumeric characters.
ICAO_PASSPORT_RE = re.compile(r"[A-Z0-9]{6,9}")

# Documented national passport-number formats. A match is positive evidence; a miss is only ever
# SUSPECT, because issuers revise their series and no public checksum exists.
PASSPORT_PATTERN_BY_REGION = MappingProxyType(
    {
        "US": re.compile(r"(?:[A-Z]\d{8}|\d{9})"),
        "GB": re.compile(r"\d{9}"),
        "DE": re.compile(r"[CFGHJKLMNPRTVWXYZ0-9]{9}"),
        "FR": re.compile(r"\d{2}[A-Z]{2}\d{5}"),
        "IT": re.compile(r"[A-Z]{2}\d{7}"),
        "ES": re.compile(r"[A-Z]{3}\d{6}"),
        "PL": re.compile(r"[A-Z]{2}\d{7}"),
        "NL": re.compile(r"[A-Z]{2}[A-Z0-9]{6}\d"),
        "BE": re.compile(r"[A-Z]{2}\d{6}"),
        "SE": re.compile(r"\d{8}"),
        "NO": re.compile(r"\d{8}"),
        "DK": re.compile(r"\d{9}"),
        "FI": re.compile(r"[A-Z]{2}\d{7}"),
        "PT": re.compile(r"[A-Z]{2}\d{6}"),
        "IE": re.compile(r"[A-Z]{2}\d{7}"),
        "CA": re.compile(r"[A-Z]{2}\d{6}"),
        "AU": re.compile(r"[A-Z]\d{7}"),
        "NZ": re.compile(r"[A-Z]{2}\d{6}"),
        "IN": re.compile(r"[A-Z]\d{7}"),
        "CN": re.compile(r"[EG][A-Z0-9]\d{7}"),
        "JP": re.compile(r"[A-Z]{2}\d{7}"),
        "KR": re.compile(r"[A-Z]\d{8}"),
        "BR": re.compile(r"[A-Z]{2}\d{6}"),
        "MX": re.compile(r"\d{9}"),
        "ZA": re.compile(r"[AMD]\d{8}"),
        "TR": re.compile(r"[A-Z]\d{8}"),
        "RU": re.compile(r"\d{9}"),
    }
)

# Only countries with one nationally defined license number. US, CA and AU are deliberately absent
# because their formats are per state or province.
DRIVER_LICENSE_PATTERN_BY_REGION = MappingProxyType(
    {
        "GB": re.compile(r"[A-Z9]{5}\d{6}[A-Z9]{2}\d[A-Z]{2}", re.IGNORECASE),
        "IE": re.compile(r"\d{9}"),
        "NL": re.compile(r"\d{10}"),
        "PL": re.compile(r"\d{5}/\d{2}/\d{4}"),
        "FR": re.compile(r"\d{12}"),
        "DE": re.compile(r"[A-Z0-9]{11}", re.IGNORECASE),
        "IT": re.compile(r"[A-Z]{2}\d{7}[A-Z]", re.IGNORECASE),
        "ES": re.compile(r"\d{8}[A-Z]", re.IGNORECASE),
        "SE": re.compile(r"\d{6}-?\d{4}"),
        "NO": re.compile(r"\d{11}"),
        "DK": re.compile(r"\d{8}"),
        "IN": re.compile(r"[A-Z]{2}\d{2} ?\d{11}", re.IGNORECASE),
        "BR": re.compile(r"\d{11}"),
        "ZA": re.compile(r"\d{12}"),
    }
)


def load_stdnum_module(module_name: str) -> object:
    """`stdnum.<module_name>`, e.g. `pl.pesel`."""
    return importlib.import_module(f"stdnum.{module_name}")


def _region_failure_status(source: str | None) -> Status:
    """INVALID when the record stated its region, SUSPECT when the region was inferred."""
    return Status.SUSPECT if is_region_inferred(source) else Status.INVALID

# Candidate `stdnum.<cc>.<module>` names per (kind, region). Probed below; misses are discarded.
_MODULE_CANDIDATES = {
    (Kind.NATIONAL_ID, "US"): ("ssn",),
    (Kind.NATIONAL_ID, "PL"): ("pesel",),
    (Kind.NATIONAL_ID, "DE"): ("idnr",),
    (Kind.NATIONAL_ID, "FR"): ("nir",),
    (Kind.NATIONAL_ID, "IT"): ("codicefiscale",),
    (Kind.NATIONAL_ID, "ES"): ("dni", "nie"),
    (Kind.NATIONAL_ID, "NL"): ("bsn",),
    (Kind.NATIONAL_ID, "BE"): ("nn",),
    (Kind.NATIONAL_ID, "SE"): ("personnummer",),
    (Kind.NATIONAL_ID, "NO"): ("fodselsnummer",),
    (Kind.NATIONAL_ID, "DK"): ("cpr",),
    (Kind.NATIONAL_ID, "FI"): ("hetu",),
    (Kind.NATIONAL_ID, "CZ"): ("rc",),
    (Kind.NATIONAL_ID, "SK"): ("rc",),
    (Kind.NATIONAL_ID, "RO"): ("cnp",),
    (Kind.NATIONAL_ID, "BG"): ("egn",),
    (Kind.NATIONAL_ID, "HR"): ("oib",),
    (Kind.NATIONAL_ID, "GR"): ("amka",),
    (Kind.NATIONAL_ID, "TR"): ("tckimlik",),
    (Kind.NATIONAL_ID, "KR"): ("rrn",),
    (Kind.NATIONAL_ID, "CN"): ("ric",),
    (Kind.NATIONAL_ID, "BR"): ("cpf",),
    (Kind.NATIONAL_ID, "MX"): ("curp",),
    (Kind.NATIONAL_ID, "ZA"): ("idnr",),
    (Kind.NATIONAL_ID, "IL"): ("idnr",),
    (Kind.NATIONAL_ID, "CA"): ("sin",),
    (Kind.NATIONAL_ID, "EE"): ("ik",),
    (Kind.NATIONAL_ID, "LT"): ("asmens",),
    (Kind.NATIONAL_ID, "PT"): ("cc",),
    (Kind.NATIONAL_ID, "IE"): ("pps",),
    (Kind.NATIONAL_ID, "AT"): ("vnr",),
    (Kind.SSN, "US"): ("ssn",),
    (Kind.SSN, "CA"): ("sin",),
    (Kind.SSN, "CH"): ("ssn",),
    (Kind.TAX_ID, "US"): ("ein", "itin"),
    (Kind.TAX_ID, "PL"): ("nip",),
    (Kind.TAX_ID, "DE"): ("stnr", "vat"),
    (Kind.TAX_ID, "FR"): ("nif", "tva"),
    (Kind.TAX_ID, "IT"): ("iva",),
    (Kind.TAX_ID, "ES"): ("nif", "cif"),
    (Kind.TAX_ID, "NL"): ("btw",),
    (Kind.TAX_ID, "PT"): ("nif",),
    (Kind.TAX_ID, "GB"): ("utr", "vat"),
    (Kind.TAX_ID, "BR"): ("cnpj",),
    (Kind.TAX_ID, "MX"): ("rfc",),
    (Kind.TAX_ID, "RU"): ("inn",),
    (Kind.TAX_ID, "AU"): ("tfn", "abn"),
    (Kind.TAX_ID, "ID"): ("npwp",),
    (Kind.TAX_ID, "VN"): ("mst",),
    (Kind.TAX_ID, "SE"): ("orgnr",),
    (Kind.TAX_ID, "DK"): ("cvr",),
    (Kind.TAX_ID, "FI"): ("ytunnus",),
    (Kind.TAX_ID, "GR"): ("vat",),
    (Kind.TAX_ID, "BE"): ("vat",),
    (Kind.TAX_ID, "AT"): ("uid",),
    (Kind.TAX_ID, "HU"): ("anum",),
    (Kind.TAX_ID, "CZ"): ("dic",),
    (Kind.TAX_ID, "SK"): ("dph",),
    (Kind.TAX_ID, "SI"): ("ddv",),
    (Kind.TAX_ID, "LV"): ("pvn",),
    (Kind.TAX_ID, "LT"): ("pvm",),
    (Kind.TAX_ID, "EE"): ("kmkr",),
    (Kind.TAX_ID, "RO"): ("cf",),
    (Kind.TAX_ID, "BG"): ("vat",),
    (Kind.TAX_ID, "JP"): ("cn",),
    (Kind.TAX_ID, "CN"): ("uscc",),
    (Kind.TAX_ID, "AR"): ("cuit",),
    (Kind.TAX_ID, "MY"): ("nric",),
    (Kind.TAX_ID, "TH"): ("moa",),
    (Kind.TAX_ID, "IL"): ("hp",),
}


def module_accepts(module: object, variants: Sequence[str]) -> bool:
    """Whether a `stdnum` module validates any spelling of the value; anything it raises reads as not valid."""
    for variant in variants:
        try:
            if module.is_valid(variant):
                return True
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            continue
    return False


def _probe_modules() -> MappingProxyType:
    """Import each candidate once; keep only the ones this `stdnum` release actually ships."""
    available: dict[tuple[Kind, str], tuple[str, ...]] = {}
    for (kind, region), names in _MODULE_CANDIDATES.items():
        found = []
        for name in names:
            try:
                load_stdnum_module(f"{region.lower()}.{name}")
            except ImportError:
                continue
            found.append(name)
        if found:
            available[(kind, region)] = tuple(found)
    return MappingProxyType(available)


STDNUM_MODULES_BY_KIND_REGION = _probe_modules()

# Fixed sample and seed, so every process and shard trusts the same modules for the any-region sweep.
_SPECIFICITY_SAMPLE_SEED = 0
_SPECIFICITY_SAMPLE_PER_LENGTH = 60
_SPECIFICITY_LENGTHS = (9, 10, 11)


def _discriminative_modules() -> frozenset[str]:
    """Modules that reject every random digit string.

    Range-checked modules such as `de.stnr` and `us.ssn` accept a large share of random digits and
    would mark almost anything VALID in the any-region sweep, so only checksummed modules join it.
    """
    import random

    rng = random.Random(_SPECIFICITY_SAMPLE_SEED)
    samples = [
        "".join(rng.choice("0123456789") for _ in range(length))
        for length in _SPECIFICITY_LENGTHS
        for _ in range(_SPECIFICITY_SAMPLE_PER_LENGTH)
    ]
    discriminative = set()
    for (_, region), names in STDNUM_MODULES_BY_KIND_REGION.items():
        for name in names:
            module = load_stdnum_module(f"{region.lower()}.{name}")
            if not module_accepts(module, samples):
                discriminative.add(f"{region.lower()}.{name}")
    return frozenset(discriminative)


DISCRIMINATIVE_MODULES = _discriminative_modules()


def _separator_variants(text: str) -> tuple[str, ...]:
    """The same identifier written with each separator convention, since each module strips only its own."""
    stripped = NON_ALNUM_RE.sub("", text)
    hyphenated = re.sub(r"[\s.]+", "-", text.strip())
    return tuple(dict.fromkeys((text, hyphenated, stripped)))


def _format_only(text: str) -> CheckResult:
    """Shape check for identifiers we cannot verify: enough to catch prose, not much else."""
    if IDENTIFIER_RE.fullmatch(text) and sum(c.isdigit() for c in text) >= MIN_IDENTIFIER_DIGITS:
        return CheckResult("identifier_format", Status.VALID)
    return CheckResult("identifier_format", Status.INVALID, "not identifier-shaped")


def _any_region_checksum(text: str, kind: Kind) -> CheckResult:
    """Whether the value is a valid identifier of this kind in any discriminative region.

    One-sided: a pass is VALID somewhere, a miss stays UNCHECKED because most countries ship no
    checksum module.
    """
    variants = _separator_variants(text)
    for (candidate_kind, candidate_region), modules in STDNUM_MODULES_BY_KIND_REGION.items():
        if candidate_kind is not kind:
            continue
        for name in modules:
            if f"{candidate_region.lower()}.{name}" not in DISCRIMINATIVE_MODULES:
                continue
            module = load_stdnum_module(f"{candidate_region.lower()}.{name}")
            if module_accepts(module, variants):
                return CheckResult(
                    "checksum_any_region",
                    Status.VALID,
                    f"valid {candidate_region} identifier",
                    {"region": candidate_region, "module": f"{candidate_region.lower()}.{name}"},
                )
    return CheckResult("checksum_unavailable", Status.UNCHECKED, "no region, and no module accepts it")


def _checksum_checks(text: str, kind: Kind, region: str | None, source: str | None = None) -> list[CheckResult]:
    """Run whichever national checksum modules apply, or explain why none did."""
    if region is None:
        return [_any_region_checksum(text, kind)]
    modules = STDNUM_MODULES_BY_KIND_REGION.get((kind, region))
    if not modules:
        return [_any_region_checksum(text, kind)]
    variants = _separator_variants(text)
    for name in modules:
        module = importlib.import_module(f"stdnum.{region.lower()}.{name}")
        if module_accepts(module, variants):
            return [
                CheckResult(
                    "checksum",
                    Status.VALID,
                    evidence={"module": f"{region.lower()}.{name}", "region_source": source or ""},
                )
            ]
    status = _region_failure_status(source)
    detail = f"fails {region} validation" + (f" (region inferred from {source})" if status is Status.SUSPECT else "")
    return [
        CheckResult("checksum", status, detail, {"modules": ",".join(modules), "region_source": source or ""})
    ]


@register(Kind.SSN)
def check_ssn(value: str, context: ValueContext) -> Sequence[CheckResult]:
    text = normalize_text(value).strip()
    checks = [_format_only(text)]
    if checks[0].status is Status.INVALID:
        return checks
    if context.region == "US":
        valid = module_accepts(us_ssn, _separator_variants(text))
        status = Status.VALID if valid else _region_failure_status(context.region_source)
        checks.append(CheckResult("checksum", status, "" if valid else "not a US SSN"))
        return checks
    # Deliberately no US fallback without a region: `us.ssn` is a range check, not a checksum.
    checks.extend(_checksum_checks(text, Kind.SSN, context.region, context.region_source))
    return checks


@register(Kind.NATIONAL_ID, Kind.TAX_ID)
def check_national_identifier(value: str, context: ValueContext) -> Sequence[CheckResult]:
    text = normalize_text(value).strip()
    checks = [_format_only(text)]
    if checks[0].status is Status.INVALID:
        return checks
    checks.extend(_checksum_checks(text, context.kind, context.region, context.region_source))
    return checks


_NATIONAL_FORMAT_BY_KIND = {
    Kind.PASSPORT: ("passport_national_format", PASSPORT_PATTERN_BY_REGION),
    Kind.DRIVER_LICENSE: ("license_national_format", DRIVER_LICENSE_PATTERN_BY_REGION),
}


def _national_format_check(text: str, context: ValueContext) -> CheckResult | None:
    """Match the value against the issuing country's documented number format.

    Never INVALID, since format lists go stale. Under an inferred region a mismatch is omitted
    entirely while a match still counts.
    """
    entry = _NATIONAL_FORMAT_BY_KIND.get(context.kind)
    if entry is None or context.region is None:
        return None
    name, table = entry
    pattern = table.get(context.region)
    if pattern is None:
        return None
    compact = text.strip() if context.kind is Kind.DRIVER_LICENSE else NON_ALNUM_RE.sub("", text).upper()
    if pattern.fullmatch(compact):
        return CheckResult(name, Status.VALID, evidence={"region": context.region})
    if is_region_inferred(context.region_source):
        return None
    return CheckResult(name, Status.SUSPECT, f"not the documented {context.region} format", {"region": context.region})


@register(Kind.PASSPORT, Kind.DRIVER_LICENSE, Kind.GENERIC_ID)
def check_opaque_identifier(value: str, context: ValueContext) -> Sequence[CheckResult]:
    """Format-only, since no public checksum exists for these kinds."""
    text = normalize_text(value).strip()
    checks = [_format_only(text)]
    if checks[0].status is Status.INVALID:
        return checks
    if context.kind is Kind.PASSPORT:
        compact = NON_ALNUM_RE.sub("", text).upper()
        status = Status.VALID if ICAO_PASSPORT_RE.fullmatch(compact) else Status.SUSPECT
        checks.append(CheckResult("icao_shape", status, "" if status is Status.VALID else "not ICAO 9303 shaped"))
    national = _national_format_check(text, context)
    if national is not None:
        checks.append(national)
        return checks
    checks.append(CheckResult("checksum_unavailable", Status.UNCHECKED, "no public checksum for this kind"))
    return checks


@register(Kind.IBAN)
def check_iban(value: str, context: ValueContext) -> Sequence[CheckResult]:
    text = NON_ALNUM_RE.sub("", normalize_text(value)).upper()
    valid = module_accepts(iban, (text,))
    return [
        CheckResult("iban_checksum", Status.VALID if valid else Status.INVALID, "" if valid else "mod-97 mismatch")
    ]


@register(Kind.ACCOUNT_NUMBER)
def check_account_number(value: str, context: ValueContext) -> Sequence[CheckResult]:
    """Bank account numbers have no universal format; only an IBAN-shaped one can be verified."""
    text = NON_ALNUM_RE.sub("", normalize_text(value)).upper()
    if len(text) > 4 and text[:2].isalpha() and text[2:4].isdigit():
        return list(check_iban(value, context))
    checks = [_format_only(normalize_text(value).strip())]
    if checks[0].status is Status.INVALID:
        return checks
    if text.isdigit() and luhn.is_valid(text):
        # Some account schemes are Luhn-protected, so a pass is weak positive evidence.
        checks.append(CheckResult("luhn", Status.VALID))
    else:
        checks.append(CheckResult("checksum_unavailable", Status.UNCHECKED, "no universal account format"))
    return checks
