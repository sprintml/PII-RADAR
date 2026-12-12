"""Privy protocol traces (JSON, SQL, XML, HTML) -> template rows, typed by the Faker provider behind each slot.

Privy (`beki/privy`, MIT) fills OpenAPI payload templates with Faker values. Its `entity_type` labels are not usable
as PII labels: e-mails, phone numbers, IBANs and URLs come labelled `O`. The `masked` text names the provider of
every slot instead (`{{email}}`, `{{first_name_female}}`), in text order, so a slot's type is read from its provider.
Everything outside a slot (keys, SQL, markup, literals) is template text and stays verbatim.
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import IO

from .openpii import RawSpan, merge_name_parts
from .render import Slot, TemplateRow, render
from .types import (
    ACCOUNT_NUMBER,
    ADDRESS,
    ADDRESS_BUILDINGNUM,
    ADDRESS_CITY,
    ADDRESS_COUNTRY,
    ADDRESS_STATE,
    ADDRESS_STREET,
    ADDRESS_ZIPCODE,
    CREDIT_CARD,
    DATE,
    DOB,
    DRIVER_LICENSE,
    EMAIL,
    FULL_NAME,
    GIVEN_NAME,
    IBAN,
    KEPT_AGE,
    KEPT_API_KEY,
    KEPT_CARD_EXPIRY,
    KEPT_CVV,
    KEPT_DATE_TIME,
    KEPT_GEO_COORDINATES,
    KEPT_IMEI,
    KEPT_IP_ADDRESS,
    KEPT_LICENSE_PLATE,
    KEPT_MAC_ADDRESS,
    KEPT_NATIONALITY,
    KEPT_PASSWORD,
    KEPT_RELIGION,
    KEPT_ROUTING_NUMBER,
    KEPT_SEX,
    KEPT_SWIFT_BIC,
    KEPT_TITLE,
    MERGED_NAME_LABEL,
    NATIONAL_ID,
    OCCUPATION,
    ORGANIZATION,
    PASSPORT,
    PHONE,
    SURNAME,
    TAX_ID,
    URL,
    USERNAME,
)

SOURCE_PRIVY = "privy"
LANGUAGE = "en"
SCRIPT = "Latn"
PERSONA = 0
PROVIDER_RE = re.compile(r"\{\{(\w+)\}\}")
BYTES_REPR_QUOTES = ("'", '"')
JSON_CHUNK_CHARS = 1 << 22
# The record fields `prepare` keeps; `tokens` / `tags` (Privy's own tokenisation) are dropped.
KEPT_RECORD_FIELDS = ("full_text", "masked", "spans", "template_id")

REJECT_PROVIDER_MISMATCH = "provider_mismatch"
REJECT_BYTES_ESCAPE = "bytes_repr_escape"
REJECT_OFFSET_MISMATCH = "offset_mismatch"
REJECT_OVERLAP = "overlap"

# Faker providers whose value is a person's PII in the template vocabulary.
TYPE_BY_PRIVY_PROVIDER: Mapping[str, str] = MappingProxyType(
    {
        "name": FULL_NAME,
        "name_male": FULL_NAME,
        "name_female": FULL_NAME,
        "name_nonbinary": FULL_NAME,
        "person": FULL_NAME,
        "first_name": GIVEN_NAME,
        "first_name_male": GIVEN_NAME,
        "first_name_female": GIVEN_NAME,
        "first_name_nonbinary": GIVEN_NAME,
        "last_name": SURNAME,
        "last_name_male": SURNAME,
        "last_name_female": SURNAME,
        "last_name_nonbinary": SURNAME,
        "email": EMAIL,
        "free_email": EMAIL,
        "company_email": EMAIL,
        "ascii_email": EMAIL,
        "ascii_free_email": EMAIL,
        "ascii_company_email": EMAIL,
        "safe_email": EMAIL,
        "phone_number": PHONE,
        "cellphone_number": PHONE,
        "msisdn": PHONE,
        "address": ADDRESS,
        "street_address": ADDRESS_STREET,
        "street_name": ADDRESS_STREET,
        "building_number": ADDRESS_BUILDINGNUM,
        "secondary_address": ADDRESS_BUILDINGNUM,
        "city": ADDRESS_CITY,
        "state": ADDRESS_STATE,
        "state_abbr": ADDRESS_STATE,
        "postcode": ADDRESS_ZIPCODE,
        "zipcode": ADDRESS_ZIPCODE,
        "country": ADDRESS_COUNTRY,
        "date_of_birth": DOB,
        "date": DATE,
        "ssn": NATIONAL_ID,
        "itin": TAX_ID,
        "ein": TAX_ID,
        "passport": PASSPORT,
        "passport_number": PASSPORT,
        "driver_license": DRIVER_LICENSE,
        "credit_card_number": CREDIT_CARD,
        "iban": IBAN,
        "bban": ACCOUNT_NUMBER,
        "user_name": USERNAME,
        "url": URL,
        "company": ORGANIZATION,
        "organization": ORGANIZATION,
        "job": OCCUPATION,
    }
)
# Providers whose value is not a person's PII in the scored taxonomy, kept verbatim under a label.
KEPT_LABEL_BY_PRIVY_PROVIDER: Mapping[str, str] = MappingProxyType(
    {
        "prefix": KEPT_TITLE,
        "prefix_male": KEPT_TITLE,
        "prefix_female": KEPT_TITLE,
        "prefix_nonbinary": KEPT_TITLE,
        "suffix": KEPT_TITLE,
        "age": KEPT_AGE,
        "gender": KEPT_SEX,
        "religion": KEPT_RELIGION,
        "nationality": KEPT_NATIONALITY,
        "nation_plural": KEPT_NATIONALITY,
        "nation_man": KEPT_NATIONALITY,
        "nation_woman": KEPT_NATIONALITY,
        "ip_address": KEPT_IP_ADDRESS,
        "ipv4": KEPT_IP_ADDRESS,
        "ipv6": KEPT_IP_ADDRESS,
        "ipv4_private": KEPT_IP_ADDRESS,
        "ipv4_public": KEPT_IP_ADDRESS,
        "password": KEPT_PASSWORD,
        "swift": KEPT_SWIFT_BIC,
        "swift8": KEPT_SWIFT_BIC,
        "swift11": KEPT_SWIFT_BIC,
        "aba": KEPT_ROUTING_NUMBER,
        "credit_card_security_code": KEPT_CVV,
        "credit_card_expire": KEPT_CARD_EXPIRY,
        "date_time": KEPT_DATE_TIME,
        "iso8601": KEPT_DATE_TIME,
        "license_plate": KEPT_LICENSE_PLATE,
        "api_key": KEPT_API_KEY,
        # Device identifiers: outside the scored taxonomy, and a profile's generic ID would not have their shape.
        "imei": KEPT_IMEI,
        "mac_address": KEPT_MAC_ADDRESS,
        "coordinate": KEPT_GEO_COORDINATES,
        "latitude": KEPT_GEO_COORDINATES,
        "longitude": KEPT_GEO_COORDINATES,
    }
)
# Generated values that are no PII at all (random strings, numbers, flags, codes, public places and companies):
# plain template text.
PRIVY_PLAIN_PROVIDERS = frozenset(
    {
        "string",
        "random_number",
        "random_int",
        "pyint",
        "pyfloat",
        "boolean",
        "pybool",
        "uuid4",
        "currency_code",
        "currency_name",
        "airport_icao",
        "airport_iata",
        "airport_name",
        "airline",
        "country_code",
        "color",
        "sha1",
        "domain_name",
        "month",
        "month_name",
        "day_of_week",
        "day_of_month",
        "year",
        "time",
        "color_name",
        "word",
        "sentence",
        "text",
    }
)
PRIVY_GIVEN_PROVIDERS = frozenset(name for name, type_name in TYPE_BY_PRIVY_PROVIDER.items() if type_name == GIVEN_NAME)
PRIVY_SURNAME_PROVIDERS = frozenset(name for name, type_name in TYPE_BY_PRIVY_PROVIDER.items() if type_name == SURNAME)
UNKNOWN_PROVIDER_PREFIX = "PRIVY_"


def iter_json_array(stream: IO[str], chunk_chars: int = JSON_CHUNK_CHARS) -> Iterator[object]:
    """The items of one top-level JSON array, decoded incrementally from a text stream."""
    decoder = json.JSONDecoder()
    buffer = ""
    position = 0

    def fill() -> bool:
        nonlocal buffer, position
        chunk = stream.read(chunk_chars)
        if not chunk:
            return False
        buffer = buffer[position:] + chunk
        position = 0
        return True

    def skip(separators: str) -> bool:
        """Advance past whitespace and `separators`; False at the end of the stream."""
        nonlocal position
        while True:
            while position < len(buffer) and (buffer[position].isspace() or buffer[position] in separators):
                position += 1
            if position < len(buffer):
                return True
            if not fill():
                return False

    if not skip(""):
        return
    if buffer[position] != "[":
        raise ValueError(f"expected a JSON array, found {buffer[position]!r}")
    position += 1
    while True:
        if not skip(","):
            raise ValueError("unterminated JSON array")
        if buffer[position] == "]":
            return
        try:
            item, end = decoder.raw_decode(buffer, position)
        except json.JSONDecodeError:
            # The item runs past the buffer: read on and decode it again.
            if not fill():
                raise
            continue
        if end == len(buffer) and fill():
            # A number cut at the buffer's end decodes as a shorter one: decode it again with more text.
            continue
        yield item
        position = end


def compact_record(record: Mapping[str, object]) -> dict[str, object]:
    """The fields the adapter reads, dropping Privy's tokens and tags."""
    return {name: record.get(name) for name in KEPT_RECORD_FIELDS}


def unwrap_bytes_repr(text: str) -> tuple[str, int] | None:
    """`(text, shift)` with a `b'...'` repr unwrapped, offsets moving by `shift`; None when the body holds escapes.

    Privy writes its XML traces as the Python repr of their bytes. Without a backslash in the body the repr is the
    text itself, two characters in; with one, the upstream offsets count escape sequences and cannot be mapped.
    """
    if len(text) < 3 or text[0] != "b" or text[1] not in BYTES_REPR_QUOTES or text[-1] != text[1]:
        return text, 0
    body = text[2:-1]
    if "\\" in body:
        return None
    return body, -2


def slot_kind(provider: str) -> tuple[str, bool] | None:
    """`(type or kept label, kept)` of a provider's value; None for a value that is plain text."""
    if provider in PRIVY_PLAIN_PROVIDERS:
        return None
    type_name = TYPE_BY_PRIVY_PROVIDER.get(provider)
    if type_name is not None:
        return type_name, False
    return KEPT_LABEL_BY_PRIVY_PROVIDER.get(provider, f"{UNKNOWN_PROVIDER_PREFIX}{provider.upper()}"), True


def provider_spans(record: Mapping[str, object]) -> list[tuple[str, Mapping[str, object]]] | str:
    """Each upstream span with the provider of its slot, in text order, or a rejection code."""
    providers = PROVIDER_RE.findall(str(record.get("masked") or ""))
    spans = sorted(record.get("spans") or (), key=lambda span: int(span["start_position"]))  # type: ignore[union-attr]
    if len(providers) != len(spans):
        return REJECT_PROVIDER_MISMATCH
    return list(zip(providers, spans))


def templatize_privy(row: Mapping[str, object], row_idx: int) -> TemplateRow | str:
    """One Privy record (as `prepare` writes it) to a template row, or a rejection code."""
    unwrapped = unwrap_bytes_repr(str(row["full_text"]))
    if unwrapped is None:
        return REJECT_BYTES_ESCAPE
    text, shift = unwrapped
    paired = provider_spans(row)
    if isinstance(paired, str):
        return paired
    raw_spans: list[RawSpan] = []
    for provider, span in paired:
        value = str(span["entity_value"])
        start, end = int(span["start_position"]) + shift, int(span["end_position"]) + shift
        if not value:
            continue
        if not 0 <= start < end <= len(text) or text[start:end] != value:
            return REJECT_OFFSET_MISMATCH
        if slot_kind(provider) is not None:
            raw_spans.append(RawSpan(start=start, end=end, label=provider, persona=PERSONA))
    if any(later.start < earlier.end for earlier, later in zip(raw_spans, raw_spans[1:])):
        return REJECT_OVERLAP
    merged = merge_name_parts(text, raw_spans, given_labels=PRIVY_GIVEN_PROVIDERS,
                              surname_labels=PRIVY_SURNAME_PROVIDERS)
    rendered = render(text, [_slot_for(span) for span in merged])
    return TemplateRow(
        source=SOURCE_PRIVY,
        source_id=str(row_idx),
        row_idx=row_idx,
        language=LANGUAGE,
        script=SCRIPT,
        template=rendered.template,
        spans=rendered.spans,
        kept_pii=rendered.kept_pii,
    )


def _slot_for(span: RawSpan) -> Slot:
    if span.label == MERGED_NAME_LABEL:
        return Slot(start=span.start, end=span.end, type=FULL_NAME, source_label=span.label, persona=span.persona)
    type_name, kept = slot_kind(span.label) or (span.label, True)
    return Slot(start=span.start, end=span.end, type=type_name, source_label=span.label, persona=span.persona,
                kept=kept)


def census(records: Iterable[Mapping[str, object]]) -> dict[str, object]:
    """Provider counts (with Privy's own label for each) and the share of repr-wrapped and escaped texts."""
    providers: Counter[str] = Counter()
    labels_by_provider: dict[str, Counter[str]] = {}
    n_records = n_bytes_repr = n_escaped = n_mismatch = 0
    for record in records:
        n_records += 1
        unwrapped = unwrap_bytes_repr(str(record.get("full_text") or ""))
        n_escaped += unwrapped is None
        n_bytes_repr += unwrapped is None or unwrapped[1] != 0
        paired = provider_spans(record)
        if isinstance(paired, str):
            n_mismatch += 1
            continue
        for provider, span in paired:
            providers[provider] += 1
            labels_by_provider.setdefault(provider, Counter())[str(span["entity_type"])] += 1
    return {
        "n_records": n_records,
        "n_bytes_repr": n_bytes_repr,
        "n_bytes_repr_escaped": n_escaped,
        "n_provider_mismatch": n_mismatch,
        "providers": {
            name: {"n": n, "privy_labels": dict(labels_by_provider[name].most_common(3)), "kind": slot_kind(name)}
            for name, n in providers.most_common()
        },
    }


def prepare_jsonl(zip_path: Path, member: str, target: Path) -> dict[str, object]:
    """Stream one split's JSON array out of the dataset zip into `target` as JSONL; return the split's census."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f"{target.name}.partial")
    with zipfile.ZipFile(zip_path) as archive, archive.open(member) as raw, \
            partial.open("w", encoding="utf-8") as sink:
        stream = io.TextIOWrapper(raw, encoding="utf-8")

        def written() -> Iterator[dict[str, object]]:
            for record in iter_json_array(stream):
                compact = compact_record(record)  # type: ignore[arg-type]
                sink.write(json.dumps(compact, ensure_ascii=False) + "\n")
                yield compact

        summary = census(written())
    partial.replace(target)
    return summary
