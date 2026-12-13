"""Privy protocol traces (JSON, SQL, XML, HTML) -> template rows, typed by the Faker provider behind each slot.

Privy (`beki/privy`, MIT) fills OpenAPI payload templates with Faker values. Its `entity_type` labels are not usable
as PII labels: e-mails, phone numbers, IBANs and URLs come labeled `O`. The `masked` text names the provider of
every slot instead (`{{email}}`, `{{first_name_female}}`), in text order, so a slot's type is read from its provider.
Everything outside a slot (keys, SQL, markup, literals) is template text and stays verbatim.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from types import MappingProxyType

from . import types as tt
from .render import RawSpan, TemplateRow, render_spans

SOURCE_PRIVY = "privy"
PROVIDER_RE = re.compile(r"\{\{(\w+)\}\}")
REJECT_PROVIDER_MISMATCH = "provider_mismatch"

# Faker providers whose value is a person's PII in the template vocabulary.
TYPE_BY_PRIVY_PROVIDER: Mapping[str, str] = MappingProxyType({
    **dict.fromkeys(("name", "name_male", "name_female", "name_nonbinary", "person"), tt.FULL_NAME),
    **dict.fromkeys(("first_name", "first_name_male", "first_name_female", "first_name_nonbinary"), tt.GIVEN_NAME),
    **dict.fromkeys(("last_name", "last_name_male", "last_name_female", "last_name_nonbinary"), tt.SURNAME),
    **dict.fromkeys(("email", "free_email", "company_email", "ascii_email", "ascii_free_email", "ascii_company_email",
                     "safe_email"), tt.EMAIL),
    **dict.fromkeys(("phone_number", "cellphone_number", "msisdn"), tt.PHONE),
    "address": tt.ADDRESS, "street_address": tt.ADDRESS_STREET, "street_name": tt.ADDRESS_STREET,
    "building_number": tt.ADDRESS_BUILDINGNUM, "secondary_address": tt.ADDRESS_BUILDINGNUM, "city": tt.ADDRESS_CITY,
    "state": tt.ADDRESS_STATE, "state_abbr": tt.ADDRESS_STATE, "postcode": tt.ADDRESS_ZIPCODE,
    "zipcode": tt.ADDRESS_ZIPCODE, "country": tt.ADDRESS_COUNTRY, "date_of_birth": tt.DOB, "date": tt.DATE,
    "ssn": tt.NATIONAL_ID, "itin": tt.TAX_ID, "ein": tt.TAX_ID, "passport": tt.PASSPORT, "passport_number": tt.PASSPORT,
    "driver_license": tt.DRIVER_LICENSE, "credit_card_number": tt.CREDIT_CARD, "iban": tt.IBAN,
    "bban": tt.ACCOUNT_NUMBER, "user_name": tt.USERNAME, "url": tt.URL, "company": tt.ORGANIZATION,
    "organization": tt.ORGANIZATION, "job": tt.OCCUPATION,
})
PRIVY_GIVEN_PROVIDERS = frozenset(name for name, type_ in TYPE_BY_PRIVY_PROVIDER.items() if type_ == tt.GIVEN_NAME)
PRIVY_SURNAME_PROVIDERS = frozenset(name for name, type_ in TYPE_BY_PRIVY_PROVIDER.items() if type_ == tt.SURNAME)
# Providers whose value is not a person's PII in the scored taxonomy, kept verbatim under a label. Device identifiers
# are outside the scored taxonomy, and a profile's generic ID would not have their shape.
KEPT_LABEL_BY_PRIVY_PROVIDER: Mapping[str, str] = MappingProxyType({
    **dict.fromkeys(("prefix", "prefix_male", "prefix_female", "prefix_nonbinary", "suffix"), "TITLE"),
    "age": tt.KEPT_AGE, "gender": tt.KEPT_SEX, "religion": "RELIGION",
    **dict.fromkeys(("nationality", "nation_plural", "nation_man", "nation_woman"), tt.KEPT_NATIONALITY),
    **dict.fromkeys(("ip_address", "ipv4", "ipv6", "ipv4_private", "ipv4_public"), tt.KEPT_IP_ADDRESS),
    "password": "PASSWORD", "swift": "SWIFT_BIC", "swift8": "SWIFT_BIC", "swift11": "SWIFT_BIC",
    "aba": "ROUTING_NUMBER", "credit_card_security_code": "CVV", "credit_card_expire": "CARD_EXPIRY",
    "date_time": "DATE_TIME", "iso8601": "DATE_TIME", "license_plate": "LICENSE_PLATE", "api_key": "API_KEY",
    "imei": "IMEI", "mac_address": "MAC_ADDRESS", "coordinate": "GEO_COORDINATES", "latitude": "GEO_COORDINATES",
    "longitude": "GEO_COORDINATES",
})
# Generated values that are no PII at all (random strings, numbers, flags, codes, public places and companies):
# plain template text.
PRIVY_PLAIN_PROVIDERS = frozenset(
    "string random_number random_int pyint pyfloat boolean pybool uuid4 currency_code currency_name airport_icao "
    "airport_iata airport_name airline country_code color sha1 domain_name month month_name day_of_week day_of_month "
    "year time color_name word sentence text".split()
)


def unwrap_bytes_repr(text: str) -> tuple[str, int] | None:
    """`(text, shift)` with a `b'...'` repr unwrapped, offsets moving by `shift`; None when the body holds escapes.

    Privy writes its XML traces as the Python repr of their bytes. Without a backslash in the body the repr is the
    text itself, two characters in; with one, the upstream offsets count escape sequences and cannot be mapped.
    """
    if len(text) < 3 or text[0] != "b" or text[1] not in ("'", '"') or text[-1] != text[1]:
        return text, 0
    body = text[2:-1]
    return None if "\\" in body else (body, -2)


def slot_kind(provider: str) -> tuple[str, bool] | None:
    """`(type or kept label, kept)` of a provider's value; None for a value that is plain text."""
    if provider in PRIVY_PLAIN_PROVIDERS:
        return None
    if provider in TYPE_BY_PRIVY_PROVIDER:
        return TYPE_BY_PRIVY_PROVIDER[provider], False
    return KEPT_LABEL_BY_PRIVY_PROVIDER.get(provider, f"PRIVY_{provider.upper()}"), True


def provider_spans(record: Mapping[str, object]) -> list[tuple[str, Mapping[str, object]]] | str:
    """Each upstream span with the provider of its slot, in text order, or a rejection code."""
    providers = PROVIDER_RE.findall(str(record.get("masked") or ""))
    spans = sorted(record.get("spans") or (), key=lambda span: int(span["start_position"]))  # type: ignore[union-attr]
    if len(providers) != len(spans):
        return REJECT_PROVIDER_MISMATCH
    return list(zip(providers, spans))


def templatize_privy(row: Mapping[str, object], row_idx: int) -> TemplateRow | str:
    """One Privy record (as `privy_prepare` writes it) to a template row, or a rejection code."""
    unwrapped = unwrap_bytes_repr(str(row["full_text"]))
    if unwrapped is None:
        return "bytes_repr_escape"
    text, shift = unwrapped
    paired = provider_spans(row)
    if isinstance(paired, str):
        return paired
    spans: list[RawSpan] = []
    for provider, span in paired:
        value = str(span["entity_value"])
        start, end = int(span["start_position"]) + shift, int(span["end_position"]) + shift
        if not value:
            continue
        if not 0 <= start < end <= len(text) or text[start:end] != value:
            return "offset_mismatch"
        if slot_kind(provider) is not None:
            spans.append(RawSpan(start, end, provider, 0))
    if any(later.start < earlier.end for earlier, later in zip(spans, spans[1:])):
        return "overlap"
    # Plain-text providers never became spans, so every label here has a kind.
    rendered = render_spans(text, spans, lambda label: slot_kind(label) or (label, True),
                            given_labels=PRIVY_GIVEN_PROVIDERS, surname_labels=PRIVY_SURNAME_PROVIDERS)
    return TemplateRow(SOURCE_PRIVY, str(row_idx), row_idx, "en", "Latn", **rendered)
