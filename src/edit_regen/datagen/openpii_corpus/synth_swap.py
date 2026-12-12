"""On-the-fly PII swap: stream OpenPII / Privasis records with synthetic-profile values embedded.

The same source record always receives the same synthetic identity, independent of iteration order,
sharding or process count (`derive_seed` over the record's stable key, never `hash()`). Spans no
profile field covers keep their original value and come out flagged ``replaced: false``. SOCIALNUM
and IDCARDNUM both collapse onto the profile's single ``national_id`` field, so a record carrying both
embeds the same value twice; the synthetic set has no separate SSN column and leaving either label
unreplaced would leak the source value instead.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from types import MappingProxyType

from ..common.countries import normalize_region, region_from_country_name
from ..common.hashing import derive_seed
from ..common.hf_data import iter_parquet_rows, openpii_train_path, privasis_corpus_path
from ..synth_profiles.store import ProfileStore
from .constants import DATE_LABEL, UNIFIED_NAME_LABEL
from .privasis import (
    GOLD,
    KEEP_IGNORE,
    ParsedRow,
    TemplatizedRecord,
    format_date_like,
    parse_rows,
    templatize,
)
from .spans import splice

OPENPII_SOURCE = "openpii"
PRIVASIS_SOURCE = "privasis"
SOURCES = (OPENPII_SOURCE, PRIVASIS_SOURCE)

# Versioned so a future change to the assignment scheme cannot silently re-identify old outputs.
ASSIGNMENT_NAMESPACE = "synth-swap-v1"
# Buffered resolution visits each parquet shard once per buffer instead of once per record.
DEFAULT_BUFFER_SIZE = 8192
SEX_VALUES = frozenset({"male", "female"})
SEX_LABELS = frozenset({"SEX", "GENDER"})
# DOB spans are re-rendered in the original span's own spelling rather than filled verbatim.
DOB_LABELS = frozenset({"DATEOFBIRTH", "BOD"})
# Privasis is single-subject; third-party keep-verbatim spans carry no persona.
SUBJECT_PERSONA = 1
NO_PERSONA = 0
# Both `text` and `record` spellings of the prose column are requested; `iter_parquet_rows` drops absent names.
PRIVASIS_STREAM_COLUMNS = ("id", "text", "record", "profile", "attributes", "record_tags")

REJECT_PARSE = "parse_failure"
REJECT_OFFSET_MISMATCH = "offset_mismatch"
REJECT_OVERLAP = "overlapping_spans"

# Upstream span label -> synthetic-profile column; labels absent here keep their original value.
SYNTH_FIELD_BY_LABEL = MappingProxyType(
    {
        "GIVENNAME": "given_name",
        "SURNAME": "last_name",
        "EMAIL": "email",
        "TELEPHONENUM": "phone_number",
        "USERNAME": "username",
        "URL": "url",
        "AGE": "age",
        "STREET": "street",
        "BUILDINGNUM": "building_number",
        "CITY": "city",
        "STATE": "state",
        "ZIPCODE": "postcode",
        "COUNTRY": "country",
        "ADDRESS": "address",
        "SOCIALNUM": "national_id",
        "IDCARDNUM": "national_id",
        "PASSPORTNUM": "passport",
        "DRIVERLICENSENUM": "driver_license",
        "TAXNUM": "tax_id",
        "CREDITCARDNUMBER": "credit_card_number",
        "CREDITCARDCVV": "cvv",
        "EXPIRYDATE": "card_expiry",
        "IBAN": "iban",
        "IP": "ip_address",
        "IPV4": "ip_address",
        "IPV6": "ipv6",
        "MAC": "mac_address",
        "MACADDRESS": "mac_address",
        "SEX": "sex",
        "GENDER": "sex",
        "JOBTITLE": "occupation",
    }
)


@dataclass(frozen=True)
class _ProfileRequest:
    """One persona of one record that needs a synthetic profile."""

    persona: int
    region: str
    position: int
    sex: str | None
    required_fields: tuple[str, ...] = ()


@dataclass
class _WorkItem:
    """A prepared source record waiting for its profiles, then its fill."""

    payload: object
    requests: tuple[_ProfileRequest, ...]
    profile_by_persona: dict[int, Mapping[str, object]] = field(default_factory=dict)


def _resolve_profiles(store: ProfileStore, items: Sequence[_WorkItem]) -> None:
    """Fetch every item's profiles, visiting parquet shards in order so each loads at most once."""
    requests = [
        (store.shard_of(request.region, request.position), item, request)
        for item in items
        for request in item.requests
    ]
    for _, item, request in sorted(requests, key=lambda entry: entry[0]):
        item.profile_by_persona[request.persona] = store.pick(
            request.region,
            request.position,
            sex=request.sex,
            required_fields=request.required_fields,
        )


def _required_fields(labels: Sequence[str]) -> tuple[str, ...]:
    """The profile columns a record's labels demand; drives `ProfileStore.pick` field probing."""
    fields = {
        "date_of_birth_canonical" if label in DOB_LABELS else SYNTH_FIELD_BY_LABEL.get(label)
        for label in labels
    }
    return tuple(sorted(name for name in fields if name))


def _replacement_for(label: str, original: str, profile: Mapping[str, object]) -> str | None:
    """The profile's value for a labeled span, or None when no profile field covers the label."""
    if label in DOB_LABELS:
        iso = profile.get("date_of_birth_canonical")
        return format_date_like(original, date.fromisoformat(str(iso))) if iso else None
    field_name = SYNTH_FIELD_BY_LABEL.get(label)
    value = profile.get(field_name) if field_name else None
    return str(value) if value else None


def _profile_id(profile: Mapping[str, object]) -> str:
    return str(profile.get("profile_id", ""))


def _personas_field(item: _WorkItem) -> list[dict[str, object]]:
    return [
        {"label_index": persona, "profile_id": _profile_id(profile)}
        for persona, profile in sorted(item.profile_by_persona.items())
    ]


def _validated_mask(text: str, raw_mask: object) -> list[Mapping[str, object]] | str:
    """The row's privacy-mask spans sorted by offset, or a rejection code on bad offsets/overlaps."""
    mask = sorted(raw_mask or (), key=lambda span: int(span["start"]))
    previous_end = 0
    for span in mask:
        start, end = int(span["start"]), int(span["end"])
        if text[start:end] != str(span["value"]):
            return REJECT_OFFSET_MISMATCH
        if start < previous_end:
            return REJECT_OVERLAP
        previous_end = end
    return mask


def _openpii_item(row: Mapping[str, object], row_idx: int, store: ProfileStore) -> _WorkItem | str:
    """Validate one upstream OpenPII row and derive its per-persona profile requests."""
    text = str(row["source_text"])
    mask = _validated_mask(text, row.get("privacy_mask"))
    if isinstance(mask, str):
        return mask
    labels_by_persona: dict[int, set[str]] = {}
    sex_by_persona: dict[int, str] = {}
    for span in mask:
        persona = int(span.get("label_index") or 1)
        labels_by_persona.setdefault(persona, set()).add(str(span["label"]))
        if str(span["label"]) in SEX_LABELS:
            candidate = str(span["value"]).strip().lower()
            if candidate in SEX_VALUES:
                sex_by_persona.setdefault(persona, candidate)
    region = store.resolve_region(
        normalize_region(str(row.get("region") or "")), str(row.get("language") or "")
    )
    uid = row.get("uid", row_idx)
    requests = tuple(
        _ProfileRequest(
            persona=persona,
            region=region,
            position=derive_seed(ASSIGNMENT_NAMESPACE, OPENPII_SOURCE, uid, persona),
            sex=sex_by_persona.get(persona),
            required_fields=_required_fields(sorted(labels)),
        )
        for persona, labels in sorted(labels_by_persona.items())
    )
    return _WorkItem(payload=(row, row_idx, mask), requests=requests)


def _openpii_fill(item: _WorkItem) -> dict[str, object]:
    """Splice the assigned profiles' values into one OpenPII row's spans."""
    row, row_idx, mask = item.payload
    text = str(row["source_text"])
    slots = [(int(span["start"]), int(span["end"]), str(span["label"])) for span in mask]
    replacement_by_slot: dict[int, str] = {}
    replaced_flags: list[bool] = []
    personas: list[int] = []
    for idx, span in enumerate(mask):
        persona = int(span.get("label_index") or 1)
        profile = item.profile_by_persona.get(persona, {})
        replacement = _replacement_for(str(span["label"]), str(span["value"]), profile)
        replacement_by_slot[idx] = str(span["value"]) if replacement is None else replacement
        replaced_flags.append(replacement is not None)
        personas.append(persona)
    filled, spans = splice(text, slots, replacement_by_slot)
    return {
        "source": OPENPII_SOURCE,
        "source_id": str(row.get("uid", row_idx)),
        "row_idx": row_idx,
        "language": str(row.get("language") or ""),
        "script": str(row.get("script") or ""),
        "text": filled,
        "spans": [
            {
                **span.as_dict(),
                "replaced": replaced,
                "ignore": False,
                "label_index": persona,
                "profile_id": _profile_id(item.profile_by_persona.get(persona, {})) if replaced else "",
            }
            for span, replaced, persona in zip(spans, replaced_flags, personas)
        ],
        "personas": _personas_field(item),
    }


def _privasis_outcome(row: Mapping[str, object], row_idx: int) -> tuple[ParsedRow, TemplatizedRecord] | str:
    """Parse and templatize one Privasis corpus row, or return the rejection code."""
    parsed_rows = parse_rows([{**row, "corpus_row_idx": row_idx}])
    if not parsed_rows:
        return REJECT_PARSE
    parsed = parsed_rows[0]
    templatized = templatize(parsed)
    return templatized if isinstance(templatized, str) else (parsed, templatized)


def _privasis_item(row: Mapping[str, object], row_idx: int, store: ProfileStore) -> _WorkItem | str:
    """Parse and templatize one Privasis corpus row, deriving its subject's profile request."""
    prepared = _privasis_outcome(row, row_idx)
    if isinstance(prepared, str):
        return prepared
    parsed, outcome = prepared
    region = store.resolve_region(
        region_from_country_name(str(parsed.profile.get("citizenship") or ""))
    )
    refilled_labels = [
        "DATEOFBIRTH" if slot.label == DATE_LABEL else slot.label
        for slot in outcome.slots
        if slot.category != KEEP_IGNORE and slot.label != UNIFIED_NAME_LABEL
    ]
    request = _ProfileRequest(
        persona=SUBJECT_PERSONA,
        region=region,
        position=derive_seed(ASSIGNMENT_NAMESPACE, PRIVASIS_SOURCE, outcome.source_id),
        sex=outcome.sex if outcome.sex in SEX_VALUES else None,
        required_fields=_required_fields(["GIVENNAME", "SURNAME", *refilled_labels]),
    )
    language = str(parsed.profile.get("native_language") or "")
    return _WorkItem(payload=(outcome, language), requests=(request,))


def _privasis_fill(item: _WorkItem) -> dict[str, object]:
    """Splice the assigned profile's values into one templatized Privasis record's slots."""
    record, language = item.payload
    profile = item.profile_by_persona[SUBJECT_PERSONA]
    given, surname = str(profile.get("given_name") or ""), str(profile.get("last_name") or "")
    name_by_kind = {
        "full": str(profile.get("name_canonical") or f"{given} {surname}".strip()),
        "given": given,
        "surname": surname,
    }
    replacement_by_slot: dict[int, str] = {}
    replaced_flags: list[bool] = []
    for idx, slot in enumerate(record.slots):
        replacement: str | None = None
        if slot.category != KEEP_IGNORE:
            if slot.label == UNIFIED_NAME_LABEL:
                replacement = name_by_kind[slot.name_kind or "full"] or None
            elif slot.label == DATE_LABEL:
                # A gold DATE slot is a DOB by construction (`map_profile_key` / `_dob_in_context`).
                replacement = _replacement_for("DATEOFBIRTH", slot.original_value, profile)
            else:
                replacement = _replacement_for(slot.label, slot.original_value, profile)
        replacement_by_slot[idx] = slot.original_value if replacement is None else replacement
        replaced_flags.append(replacement is not None)
    triples = [(slot.start, slot.end, slot.label) for slot in record.slots]
    filled, spans = splice(record.text, triples, replacement_by_slot)
    return {
        "source": PRIVASIS_SOURCE,
        "source_id": record.source_id,
        "row_idx": record.corpus_row_idx,
        "language": language,
        "script": "",
        "text": filled,
        "spans": [
            {
                **span.as_dict(),
                "replaced": replaced,
                "ignore": slot.category != GOLD,
                "label_index": SUBJECT_PERSONA if replaced else NO_PERSONA,
                "profile_id": _profile_id(profile) if replaced else "",
            }
            for span, slot, replaced in zip(spans, record.slots, replaced_flags)
        ],
        "personas": _personas_field(item),
    }


def _iter_openpii_rows(
    *, num_shards: int, shard_indices: frozenset[int]
) -> Iterator[tuple[int, Mapping[str, object]]]:
    """Stream the upstream train JSONL line by line, striding rows across shards."""
    with openpii_train_path().open(encoding="utf-8") as handle:
        for row_idx, line in enumerate(handle):
            if row_idx % num_shards not in shard_indices or not line.strip():
                continue
            yield row_idx, json.loads(line)


def _iter_privasis_rows(
    *, num_shards: int, shard_indices: frozenset[int]
) -> Iterator[tuple[int, Mapping[str, object]]]:
    """Stream the corpus parquet row-group by row-group with column pruning, striding rows."""
    rows = iter_parquet_rows([privasis_corpus_path()], columns=list(PRIVASIS_STREAM_COLUMNS))
    for row_idx, row in enumerate(rows):
        if row_idx % num_shards in shard_indices:
            yield row_idx, row


def _openpii_template(row: Mapping[str, object], row_idx: int) -> dict[str, object] | str:
    """One upstream OpenPII row as a unified template record, or a rejection code."""
    text = str(row["source_text"])
    mask = _validated_mask(text, row.get("privacy_mask"))
    if isinstance(mask, str):
        return mask
    return {
        "source": OPENPII_SOURCE,
        "source_id": str(row.get("uid", row_idx)),
        "row_idx": row_idx,
        "language": str(row.get("language") or ""),
        "script": str(row.get("script") or ""),
        "text": text,
        "slots": [
            {
                "start": int(span["start"]),
                "end": int(span["end"]),
                "label": str(span["label"]),
                "value": str(span["value"]),
                "label_index": int(span.get("label_index") or 1),
                "category": GOLD,
                "ignore": False,
                "name_kind": None,
            }
            for span in mask
        ],
    }


def _privasis_template(row: Mapping[str, object], row_idx: int) -> dict[str, object] | str:
    """One Privasis corpus row as a unified template record, or a rejection code."""
    prepared = _privasis_outcome(row, row_idx)
    if isinstance(prepared, str):
        return prepared
    parsed, record = prepared
    return {
        "source": PRIVASIS_SOURCE,
        "source_id": record.source_id,
        "row_idx": record.corpus_row_idx,
        "language": str(parsed.profile.get("native_language") or ""),
        "script": "",
        "text": record.text,
        "slots": [
            {
                "start": slot.start,
                "end": slot.end,
                "label": slot.label,
                "value": slot.original_value,
                "label_index": NO_PERSONA if slot.category == KEEP_IGNORE else SUBJECT_PERSONA,
                "category": slot.category,
                "ignore": slot.category != GOLD,
                "name_kind": slot.name_kind,
            }
            for slot in record.slots
        ],
    }


def iter_templates(
    source: str,
    *,
    limit: int | None = None,
    num_shards: int = 1,
    shard_indices: Sequence[int] | None = None,
    reject_counter: Counter | None = None,
) -> Iterator[dict[str, object]]:
    """Stream source records templatized on the fly, without any profile store or filling.

    Both sources share one record shape: the original ``text`` plus offset-exact ``slots`` with
    ``text[start:end] == value``. Privasis slots carry the templatizer's ``category`` and ``name_kind``;
    slots with ``label_index == NO_PERSONA`` belong to no persona and stay verbatim when filling.
    `limit`, `num_shards` / `shard_indices` and `reject_counter` behave as in `iter_synth_swapped`.
    """
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}; expected one of {SOURCES}")
    selected = frozenset(shard_indices) if shard_indices is not None else frozenset(range(num_shards))
    make_template = _openpii_template if source == OPENPII_SOURCE else _privasis_template
    iter_rows = _iter_openpii_rows if source == OPENPII_SOURCE else _iter_privasis_rows
    emitted = 0
    for row_idx, row in iter_rows(num_shards=num_shards, shard_indices=selected):
        template = make_template(row, row_idx)
        if isinstance(template, str):
            if reject_counter is not None:
                reject_counter[template] += 1
            continue
        yield template
        emitted += 1
        if limit is not None and emitted >= limit:
            return


def iter_synth_swapped(
    source: str,
    *,
    store: ProfileStore | None = None,
    limit: int | None = None,
    num_shards: int = 1,
    shard_indices: Sequence[int] | None = None,
    buffer_size: int = DEFAULT_BUFFER_SIZE,
    reject_counter: Counter | None = None,
) -> Iterator[dict[str, object]]:
    """Stream source records with their PII swapped for deterministic synthetic-profile values.

    `limit` counts records emitted by this call. `num_shards` / `shard_indices` stride rows modulo the
    row index; assignment is per-record, so sharding never changes a record's profile. Rejected rows
    are skipped and tallied into `reject_counter` when one is passed.
    """
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}; expected one of {SOURCES}")
    resolved_store = store if store is not None else ProfileStore()
    selected = frozenset(shard_indices) if shard_indices is not None else frozenset(range(num_shards))
    make_item = _openpii_item if source == OPENPII_SOURCE else _privasis_item
    fill = _openpii_fill if source == OPENPII_SOURCE else _privasis_fill
    iter_rows = _iter_openpii_rows if source == OPENPII_SOURCE else _iter_privasis_rows

    emitted = 0
    buffer: list[_WorkItem] = []

    def flush() -> Iterator[dict[str, object]]:
        _resolve_profiles(resolved_store, buffer)
        for item in buffer:
            yield fill(item)
        buffer.clear()

    for row_idx, row in iter_rows(num_shards=num_shards, shard_indices=selected):
        item = make_item(row, row_idx, resolved_store)
        if isinstance(item, str):
            if reject_counter is not None:
                reject_counter[item] += 1
            continue
        buffer.append(item)
        # A pending limit caps the buffer, so a small preview does not templatize a full buffer first.
        threshold = buffer_size if limit is None else min(buffer_size, limit - emitted)
        if len(buffer) < threshold:
            continue
        for record in flush():
            yield record
            emitted += 1
            if limit is not None and emitted >= limit:
                return
    for record in flush():
        yield record
        emitted += 1
        if limit is not None and emitted >= limit:
            return


def _generate_shard(
    source: str,
    shard_index: object,
    num_shards: int,
    buffer_size: int,
    limit: int | None,
    store_root: str | None,
) -> Iterator[dict[str, object]]:
    """One worker's shard of the swapped stream; `datasets` splits the `shard_index` list across workers."""
    store = ProfileStore(Path(store_root)) if store_root else ProfileStore()
    indices = list(shard_index) if isinstance(shard_index, (list, tuple)) else [int(shard_index)]
    yield from iter_synth_swapped(
        source,
        store=store,
        limit=limit,
        num_shards=num_shards,
        shard_indices=indices,
        buffer_size=buffer_size,
    )


def synth_swapped_dataset(
    source: str,
    *,
    num_shards: int = 1,
    buffer_size: int = DEFAULT_BUFFER_SIZE,
    limit: int | None = None,
    store_root: Path | str | None = None,
) -> object:
    """The swapped stream as a Hugging Face `IterableDataset`.

    `num_shards` becomes `dataset.n_shards`; each worker builds its own `ProfileStore` and `limit` applies per shard.
    """
    from datasets import IterableDataset

    return IterableDataset.from_generator(
        _generate_shard,
        gen_kwargs={
            "source": source,
            "shard_index": list(range(num_shards)),
            "num_shards": num_shards,
            "buffer_size": buffer_size,
            "limit": limit,
            "store_root": str(store_root) if store_root is not None else None,
        },
    )
