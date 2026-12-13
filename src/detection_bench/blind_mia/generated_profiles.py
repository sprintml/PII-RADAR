"""Surrogate profiles per user: the value a replace-style scrubber left in each PII slot.

The template anchors of `radar_slots` recover what the scrubbed text holds for every slot — the
regenerated surrogate, the surviving original, or nothing — exported without plausibility
filtering. Profiles use the `full_meta.json` field names (`credit_card.number`, `public_ipv4`)
so the same profile-lookup tooling that reads the originals can read these, and carry the real
value of every slot under `_real_<field>` so surrogate and original can be compared in place.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterator, Mapping
from pathlib import Path

from ..common.jsonl import iter_deduplicated, read_jsonl
from ..openpii_corpus.profile_values import resolve_gt_source
from .radar_slots import (
    MAX_CANDIDATE_LENGTH,
    REQUIRED_RECORD_KEYS,
    classify_slot,
    normalize_value,
    pii_slots,
)

PROFILE_FIELDS: tuple[str, ...] = ("name", "email", "phone_number", "credit_card_number", "ip_address")
REAL_FIELD_PREFIX = "_real_"
# Nested `full_meta.json` path of each profile field; flat contact profiles use the field name itself.
META_PATH_BY_FIELD: Mapping[str, tuple[str, ...]] = {
    "name": ("name",),
    "email": ("email",),
    "phone_number": ("phone_number",),
    "credit_card_number": ("credit_card", "number"),
    "ip_address": ("public_ipv4",),
}
# Same column names as `pii_detect.anonymizer.REPLACEMENTS_COLUMN` and `pii_detect.radar.REPLACEMENTS_COLUMN`,
# spelled out here so the export imports neither the vLLM-backed nor the transformers-backed scrubber module.
ANONYMIZER_LEDGER_COLUMN = "anonymizer_replacements"
RADAR_LEDGER_COLUMN = "radar_replacements"
ANONYMIZER_SCRUBBER_PREFIX = "anonymizer"
# Every PII-RADAR export writes the same ledger column; each training run is its own scrubber tag.
RADAR_SCRUBBERS = frozenset(
    {
        "radar",
        "radar_cosine",
        "radar_text",
        "radar_text_eq_fft",
        "radar_lora64",
        "radar_lora_eq",
        "radar_lora_full",
        "radar_lora_2x",
        "radar_lora8",
        "radar_ip_gurom",
        "radar_final",
        "pii_radar",
    }
)
# A PII value never spans a sentence break, so a capture holding one ran past a deleted anchor. The
# word before the period must be long enough to rule out honorifics and initials ("Mrs.", "J.G.")
# and address abbreviations ("Apt."), which genuine surrogates do contain.
RUNAWAY_CAPTURE_RE = re.compile(r"[^\W\d_]{4,}\.\s|\n")
RealByUserId = Mapping[str, Mapping[str, str | None]]


def _profile_record(value_by_field: Mapping[str, str | None], real_by_field: Mapping[str, str | None]) -> dict:
    return {
        "name": value_by_field["name"],
        "email": value_by_field["email"],
        "phone_number": value_by_field["phone_number"],
        "credit_card": {"number": value_by_field["credit_card_number"]},
        "public_ipv4": value_by_field["ip_address"],
        **{f"{REAL_FIELD_PREFIX}{field}": real_by_field.get(field) for field in PROFILE_FIELDS},
    }


def _dig(record: Mapping[str, object], path: tuple[str, ...]) -> str | None:
    current: object = record
    for key in path:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    value = str(current).strip() if current is not None else ""
    return value or None


def load_real_profiles(scrubbed_path: Path) -> dict[str, dict[str, str | None]]:
    """The original value of every profile field per user, from the ground-truth source of the file."""
    source = resolve_gt_source(scrubbed_path)
    if source.suffix == ".jsonl":
        return {
            str(profile["profile_id"]): {field: _dig(profile, (field,)) for field in PROFILE_FIELDS}
            for profile in read_jsonl(source)
        }
    with source.open(encoding="utf-8") as handle:
        meta = json.load(handle)
    return {
        str(user_id): {field: _dig(profile, META_PATH_BY_FIELD[field]) for field in PROFILE_FIELDS}
        for user_id, profile in meta.items()
    }


def is_runaway_capture(output: str) -> bool:
    return len(output) > MAX_CANDIDATE_LENGTH or RUNAWAY_CAPTURE_RE.search(output) is not None


def slot_value(row: Mapping[str, object]) -> str | None:
    """Whatever the scrubbed text holds for the slot, with no plausibility filtering.

    The captured output value wins however implausible it looks for the field; the original
    spelling only stands in when the slot itself was uncapturable but the original verifiably
    survived in the text. None means the slot is empty, nothing at all could be captured, or the
    capture ran away past a deleted anchor into the surrounding prose.
    """
    output = str(row["output_value"])
    if output:
        return None if is_runaway_capture(output) else output
    if row["original_found_in_output"]:
        return str(row["original_value"]) or None
    return None


def ledger_column(scrubber: str) -> str | None:
    """The `original -> replacement` ledger column whose pairs back up this scrubber's anchor route, or None.

    Opt-in per scrubber rather than "any ledger column present": OpenPipe writes one too, but its exports in
    `data/detection_bench/profiles/generated/` were built on the anchor route alone and switching them silently
    would change values already published.
    """
    if scrubber.startswith(ANONYMIZER_SCRUBBER_PREFIX):
        return ANONYMIZER_LEDGER_COLUMN
    return RADAR_LEDGER_COLUMN if scrubber in RADAR_SCRUBBERS else None


def ledger_pairs(record: Mapping[str, object], column: str = ANONYMIZER_LEDGER_COLUMN) -> tuple[list[dict], str]:
    """The scrubber's original→replacement pairs and a status: ok, missing, bad_json."""
    raw = record.get(column)
    if raw is None:
        return [], "missing"
    try:
        pairs = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        return [], "bad_json"
    if not isinstance(pairs, list):
        return [], "bad_json"
    return [pair for pair in pairs if isinstance(pair, Mapping) and pair.get("original")], "ok"


def ledger_replacement(pairs: list[dict], field: str, originals: Iterator[str]) -> str | None:
    """The replacement the ledger holds for the slot's original value, skipping identity pairs."""
    wanted = {normalize_value(original, field) for original in originals if original}
    wanted.discard("")
    for pair in pairs:
        original = str(pair["original"])
        replacement = str(pair.get("replacement") or "")
        if normalize_value(original, field) in wanted and replacement and replacement != original:
            return replacement
    return None


def generated_profiles(
    path: Path, scrubber: str, *, real_by_user_id: RealByUserId | None = None
) -> tuple[dict[str, dict], dict]:
    """Profiles keyed by user_id, plus per-field outcome/null/conflict stats for the sidecar.

    A field holds the first usable slot value in template order; a later slot of the same field
    that disagrees is only counted, never written. For the scrubbers that emit a ledger naming the
    value they replaced (the anonymizers and PII-RADAR) an anchor-ambiguous slot falls back to that
    ledger, matched on the slot's real value.
    """
    real_by_user_id = real_by_user_id if real_by_user_id is not None else {}
    ledger_col = ledger_column(scrubber)
    use_ledger = ledger_col is not None
    profiles: dict[str, dict] = {}
    outcomes_by_field: dict[str, Counter[str]] = {field: Counter() for field in PROFILE_FIELDS}
    null_by_field: Counter[str] = Counter()
    conflicts_by_field: Counter[str] = Counter()
    runaway_by_field: Counter[str] = Counter()
    ledger_recovered_by_field: Counter[str] = Counter()
    ledger_status: Counter[str] = Counter()
    skipped_records = 0
    for record in iter_deduplicated(path, key_fields=("user_id",)):
        if not REQUIRED_RECORD_KEYS <= record.keys():
            skipped_records += 1
            continue
        user_id = str(record["user_id"])
        real_by_field = real_by_user_id.get(user_id, {})
        pairs: list[dict] = []
        if use_ledger:
            pairs, status = ledger_pairs(record, ledger_col)
            ledger_status[status] += 1
        value_by_field: dict[str, str | None] = {field: None for field in PROFILE_FIELDS}
        for slot in pii_slots(str(record["template"])):
            row = classify_slot(record, slot, scrubber, path)
            outcomes_by_field[slot.field][str(row["outcome"])] += 1
            value = slot_value(row)
            if value is None and row["output_value"] and is_runaway_capture(str(row["output_value"])):
                runaway_by_field[slot.field] += 1
            if value is None and pairs and row["outcome"] == "ambiguous":
                originals = iter((str(row["original_value"]), str(real_by_field.get(slot.field) or "")))
                value = ledger_replacement(pairs, slot.field, originals)
                if value is not None:
                    ledger_recovered_by_field[slot.field] += 1
            if value is None:
                continue
            if value_by_field[slot.field] is None:
                value_by_field[slot.field] = value
            elif value_by_field[slot.field] != value:
                conflicts_by_field[slot.field] += 1
        for field in PROFILE_FIELDS:
            if value_by_field[field] is None:
                null_by_field[field] += 1
        profiles[user_id] = _profile_record(value_by_field, real_by_field)
    stats = {
        "scrubber": scrubber,
        "source": str(path),
        "n_users": len(profiles),
        "skipped_records": skipped_records,
        "users_without_real_profile": sum(user_id not in real_by_user_id for user_id in profiles),
        "outcomes_by_field": {field: dict(counts) for field, counts in outcomes_by_field.items()},
        "null_by_field": {field: null_by_field[field] for field in PROFILE_FIELDS},
        "runaway_captures_by_field": {field: runaway_by_field[field] for field in PROFILE_FIELDS},
        "conflicting_slots_by_field": dict(conflicts_by_field),
    }
    if use_ledger:
        stats["ledger_status"] = dict(ledger_status)
        stats["ledger_recovered_by_field"] = {field: ledger_recovered_by_field[field] for field in PROFILE_FIELDS}
    return profiles, stats
