"""Government, tax and bank identifier checks.

The `stdnum` module table is probed at import and misses are dropped; any value that cannot be
checked reports UNCHECKED rather than VALID.
"""

from __future__ import annotations

import importlib
import random
import re
from collections.abc import Sequence
from types import MappingProxyType

from stdnum import iban, luhn
from stdnum.us import ssn as us_ssn

from ...common.value_patterns import IDENTIFIER_RE, normalize_text

from ..regions import is_region_inferred, region_failure_status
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


def _module_name(region: str, name: str) -> str:
    """`("PL", "pesel")` -> `pl.pesel`."""
    return f"{region.lower()}.{name}"


def _candidates(kind: Kind, names_by_region: dict[str, str]) -> dict[tuple[Kind, str], tuple[str, ...]]:
    return {(kind, region): tuple(names.split()) for region, names in names_by_region.items()}


# Candidate `stdnum.<cc>.<module>` names per (kind, region), in the order they are tried. Probed below; misses are
# discarded.
_MODULE_CANDIDATES = {
    **_candidates(
        Kind.NATIONAL_ID,
        {
            "US": "ssn", "PL": "pesel", "DE": "idnr", "FR": "nir", "IT": "codicefiscale", "ES": "dni nie",
            "NL": "bsn", "BE": "nn", "SE": "personnummer", "NO": "fodselsnummer", "DK": "cpr", "FI": "hetu",
            "CZ": "rc", "SK": "rc", "RO": "cnp", "BG": "egn", "HR": "oib", "GR": "amka", "TR": "tckimlik",
            "KR": "rrn", "CN": "ric", "BR": "cpf", "MX": "curp", "ZA": "idnr", "IL": "idnr", "CA": "sin",
            "EE": "ik", "LT": "asmens", "PT": "cc", "IE": "pps", "AT": "vnr",
        },
    ),
    **_candidates(Kind.SSN, {"US": "ssn", "CA": "sin", "CH": "ssn"}),
    **_candidates(
        Kind.TAX_ID,
        {
            "US": "ein itin", "PL": "nip", "DE": "stnr vat", "FR": "nif tva", "IT": "iva", "ES": "nif cif",
            "NL": "btw", "PT": "nif", "GB": "utr vat", "BR": "cnpj", "MX": "rfc", "RU": "inn", "AU": "tfn abn",
            "ID": "npwp", "VN": "mst", "SE": "orgnr", "DK": "cvr", "FI": "ytunnus", "GR": "vat", "BE": "vat",
            "AT": "uid", "HU": "anum", "CZ": "dic", "SK": "dph", "SI": "ddv", "LV": "pvn", "LT": "pvm",
            "EE": "kmkr", "RO": "cf", "BG": "vat", "JP": "cn", "CN": "uscc", "AR": "cuit", "MY": "nric",
            "TH": "moa", "IL": "hp",
        },
    ),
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


def _ships(module_name: str) -> bool:
    try:
        load_stdnum_module(module_name)
    except ImportError:
        return False
    return True


# Only the candidates this `stdnum` release actually ships.
STDNUM_MODULES_BY_KIND_REGION = MappingProxyType(
    {
        key: found
        for key, names in _MODULE_CANDIDATES.items()
        if (found := tuple(name for name in names if _ships(_module_name(key[1], name))))
    }
)


def _discriminative_modules() -> frozenset[str]:
    """Modules that reject every random digit string of a fixed sample.

    Range-checked modules such as `de.stnr` and `us.ssn` accept a large share of random digits and
    would mark almost anything VALID in the any-region sweep, so only checksummed modules join it. The
    fixed sample and seed make every process and shard trust the same modules.
    """
    rng = random.Random(0)
    samples = ["".join(rng.choice("0123456789") for _ in range(length)) for length in (9, 10, 11) for _ in range(60)]
    return frozenset(
        _module_name(region, name)
        for (_, region), names in STDNUM_MODULES_BY_KIND_REGION.items()
        for name in names
        if not module_accepts(load_stdnum_module(_module_name(region, name)), samples)
    )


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
    """VALID when some discriminative region's module accepts the value; a miss stays UNCHECKED, because most
    countries ship no checksum module."""
    variants = _separator_variants(text)
    for (candidate_kind, region), names in STDNUM_MODULES_BY_KIND_REGION.items():
        if candidate_kind is not kind:
            continue
        for module_name in (_module_name(region, name) for name in names):
            if module_name in DISCRIMINATIVE_MODULES and module_accepts(load_stdnum_module(module_name), variants):
                return CheckResult(
                    "checksum_any_region",
                    Status.VALID,
                    f"valid {region} identifier",
                    {"region": region, "module": module_name},
                )
    return CheckResult("checksum_unavailable", Status.UNCHECKED, "no region, and no module accepts it")


def _checksum_check(text: str, kind: Kind, region: str | None, source: str | None) -> CheckResult:
    """Run whichever national checksum modules apply, or explain why none did."""
    modules = STDNUM_MODULES_BY_KIND_REGION.get((kind, region)) if region is not None else None
    if not modules:
        return _any_region_checksum(text, kind)
    variants = _separator_variants(text)
    for name in modules:
        if module_accepts(load_stdnum_module(_module_name(region, name)), variants):
            return CheckResult(
                "checksum", Status.VALID, evidence={"module": _module_name(region, name), "region_source": source or ""}
            )
    status = region_failure_status(source)
    detail = f"fails {region} validation" + (f" (region inferred from {source})" if status is Status.SUSPECT else "")
    return CheckResult("checksum", status, detail, {"modules": ",".join(modules), "region_source": source or ""})


@register(Kind.SSN)
def check_ssn(value: str, context: ValueContext) -> Sequence[CheckResult]:
    text = normalize_text(value).strip()
    shape = _format_only(text)
    if shape.status is Status.INVALID:
        return [shape]
    if context.region == "US":
        valid = module_accepts(us_ssn, _separator_variants(text))
        status = Status.VALID if valid else region_failure_status(context.region_source)
        return [shape, CheckResult("checksum", status, "" if valid else "not a US SSN")]
    # Deliberately no US fallback without a region: `us.ssn` is a range check, not a checksum.
    return [shape, _checksum_check(text, Kind.SSN, context.region, context.region_source)]


@register(Kind.NATIONAL_ID, Kind.TAX_ID)
def check_national_identifier(value: str, context: ValueContext) -> Sequence[CheckResult]:
    text = normalize_text(value).strip()
    shape = _format_only(text)
    if shape.status is Status.INVALID:
        return [shape]
    return [shape, _checksum_check(text, context.kind, context.region, context.region_source)]


_NATIONAL_FORMAT_BY_KIND = {
    Kind.PASSPORT: ("passport_national_format", PASSPORT_PATTERN_BY_REGION),
    Kind.DRIVER_LICENSE: ("license_national_format", DRIVER_LICENSE_PATTERN_BY_REGION),
}


def _national_format_check(text: str, context: ValueContext) -> CheckResult | None:
    """Match the value against the issuing country's documented number format.

    Never INVALID, since format lists go stale. Under an inferred region a mismatch is omitted
    entirely while a match still counts.
    """
    name, table = _NATIONAL_FORMAT_BY_KIND.get(context.kind, (None, {}))
    pattern = table.get(context.region) if context.region is not None else None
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
        valid = ICAO_PASSPORT_RE.fullmatch(NON_ALNUM_RE.sub("", text).upper())
        status, detail = (Status.VALID, "") if valid else (Status.SUSPECT, "not ICAO 9303 shaped")
        checks.append(CheckResult("icao_shape", status, detail))
    national = _national_format_check(text, context)
    checks.append(
        national
        if national is not None
        else CheckResult("checksum_unavailable", Status.UNCHECKED, "no public checksum for this kind")
    )
    return checks


@register(Kind.IBAN)
def check_iban(value: str, context: ValueContext) -> Sequence[CheckResult]:
    valid = module_accepts(iban, (NON_ALNUM_RE.sub("", normalize_text(value)).upper(),))
    return [CheckResult("iban_checksum", Status.VALID if valid else Status.INVALID, "" if valid else "mod-97 mismatch")]


@register(Kind.ACCOUNT_NUMBER)
def check_account_number(value: str, context: ValueContext) -> Sequence[CheckResult]:
    """Bank account numbers have no universal format; only an IBAN-shaped one can be verified."""
    text = NON_ALNUM_RE.sub("", normalize_text(value)).upper()
    if len(text) > 4 and text[:2].isalpha() and text[2:4].isdigit():
        return list(check_iban(value, context))
    shape = _format_only(normalize_text(value).strip())
    if shape.status is Status.INVALID:
        return [shape]
    if text.isdigit() and luhn.is_valid(text):
        # Some account schemes are Luhn-protected, so a pass is weak positive evidence.
        return [shape, CheckResult("luhn", Status.VALID)]
    return [shape, CheckResult("checksum_unavailable", Status.UNCHECKED, "no universal account format")]
