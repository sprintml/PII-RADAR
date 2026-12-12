"""Turning the Mockaroo grade into an export policy.

A record is dropped when a core field is missing or not VALID; a non-core field that is not VALID
is nulled and counted while the record stays. Names must be present and not INVALID; a SUSPECT
name (a gazetteer miss) is recorded in `gazetteer_misses` rather than acted on. The card is judged
on its digits alone (charset, length, Luhn): Mockaroo issues defunct brands (Switch, Solo, Laser,
enRoute) whose prefixes the grader's brand table does not know, and a Luhn-valid card of a dead
brand is still a well-formed card. The IP is nulled rather than dropping the row, because the
enrichment regenerates it; 14% of Mockaroo's addresses are private or reserved.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import MappingProxyType

from .verdict import Status

DATASET = "mockaroo_profiles"

# Present and VALID, or the record goes.
CORE_VALID_FIELDS = (
    "email",
    "birthdate",
    "country",
    "city",
)
# Present and every check VALID except the ones listed, or the record goes: the issuer-prefix check
# only says whether the brand is a current one.
CORE_WELL_FORMED_FIELDS = ("credit_card_number",)
IGNORED_CHECKS_BY_FIELD: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {"credit_card_number": ("iin_brand_length",)}
)
CORE_FIELDS = (*CORE_VALID_FIELDS, *CORE_WELL_FORMED_FIELDS)
# Present and not INVALID; a gazetteer miss (SUSPECT) is recorded, not punished.
NAME_FIELDS = ("first_name", "last_name")
# Kept only when the grader said VALID; nulled otherwise, record kept.
VALID_OR_NULL_FIELDS = (
    "postal_code",
    "phone_number",
    "mobile_phone",
    "home_phone",
    "work_phone",
    "fax_number",
    "intl_phone",
    "other_phone",
    "voip_phone",
    "ssn",
    "ip_address",
)
# Passed through as-is: no authority exists, or misses are only recorded in `gazetteer_misses`.
PASSTHROUGH_FIELDS = (
    "gender",
    "address",
    "state",
    "job_title",
    "company_name",
    "bank_name",
    "password",
    "preferred_phone_type",
    "phone_extension",
)
# A second, independent postcode draw that contradicts `postal_code` on three rows in four.
DROPPED_COLUMNS = ("zipcode",)
GAZETTEER_FIELDS = ("first_name", "last_name", "job_title", "city")
# Two delivered profiles must not share any of these; `ip_address` and the phone are made unique by
# the enrichment, which regenerates a clash instead of dropping the row.
UNIQUE_FIELDS = ("email", "ssn", "credit_card_number")

REASON_FLAGGED = "flagged"
REASON_NULL = "null"
REASON_DUPLICATE = "duplicate"
VERDICT_GLOB = "verdicts.shard-*.jsonl"

OUTPUT_ID_FIELD = "profile_id"
OUTPUT_REGION_FIELD = "region"
OUTPUT_NULLED_FIELD = "nulled_fields"
OUTPUT_MISSES_FIELD = "gazetteer_misses"


def profile_id_for(row_id: str) -> str:
    return f"mock_{int(row_id):08d}"


def _well_formed(verdict: Mapping[str, object], ignored_checks: tuple[str, ...]) -> bool:
    """Whether every check the policy does not ignore passed; a verdict without checks is not well-formed."""
    checks = verdict.get("checks")
    if not isinstance(checks, list) or not checks:
        return False
    return all(
        check["status"] == Status.VALID.value for check in checks if check["name"] not in ignored_checks
    )


def export_status(verdict: Mapping[str, object]) -> str:
    """The status the export judges a verdict by: the grader's, or VALID for a well-formed core field."""
    ignored = IGNORED_CHECKS_BY_FIELD.get(str(verdict["label"]))
    if ignored is not None and _well_formed(verdict, ignored):
        return Status.VALID.value
    return str(verdict["status"])


def load_statuses(path: Path, *, dataset: str = DATASET) -> dict[str, dict[str, str]]:
    """`record_id -> {label: status}` for one verdict shard, with the grader's region under `region`."""
    statuses: dict[str, dict[str, str]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            verdict = json.loads(line)
            if verdict["dataset"] != dataset:
                raise ValueError(
                    f"{path} holds verdicts for {verdict['dataset']!r}, expected {dataset!r}"
                )
            record = statuses.setdefault(verdict["record_id"], {})
            record[verdict["label"]] = export_status(verdict)
            if verdict.get("region"):
                record[OUTPUT_REGION_FIELD] = verdict["region"]
    return statuses


def export_row(
    row: Mapping[str, str], status_by_label: Mapping[str, str]
) -> tuple[dict[str, object] | None, str | None]:
    """The cleaned output record, or the reason the row is dropped; core fields are judged first."""
    for name in CORE_FIELDS:
        if not row.get(name, "").strip():
            return None, f"{REASON_NULL}:{name}"
        if status_by_label.get(name) != Status.VALID.value:
            return None, f"{REASON_FLAGGED}:{name}"
    for name in NAME_FIELDS:
        if not row.get(name, "").strip():
            return None, f"{REASON_NULL}:{name}"
        if status_by_label.get(name) == Status.INVALID.value:
            return None, f"{REASON_FLAGGED}:{name}"

    output: dict[str, object] = {
        OUTPUT_ID_FIELD: profile_id_for(row["row_id"]),
        OUTPUT_REGION_FIELD: status_by_label.get(OUTPUT_REGION_FIELD),
    }
    for name in (*NAME_FIELDS, *CORE_FIELDS):
        output[name] = row[name].strip()
    nulled: list[str] = []
    for name in VALID_OR_NULL_FIELDS:
        value = row.get(name, "").strip()
        if value and status_by_label.get(name) == Status.VALID.value:
            output[name] = value
        else:
            output[name] = None
            if value:
                nulled.append(name)
    for name in PASSTHROUGH_FIELDS:
        output[name] = row.get(name, "").strip() or None
    output[OUTPUT_NULLED_FIELD] = nulled
    output[OUTPUT_MISSES_FIELD] = [
        name
        for name in GAZETTEER_FIELDS
        if status_by_label.get(name) == Status.SUSPECT.value
    ]
    return output, None


def dedupe(
    rows: Iterable[Mapping[str, object]],
) -> tuple[list[Mapping[str, object]], Counter[str]]:
    """First occurrence wins on every unique field; later clashes are counted per field."""
    seen: dict[str, set[object]] = {name: set() for name in UNIQUE_FIELDS}
    kept: list[Mapping[str, object]] = []
    reasons: Counter[str] = Counter()
    for row in rows:
        clash = next(
            (n for n in UNIQUE_FIELDS if row.get(n) and row.get(n) in seen[n]), None
        )
        if clash is not None:
            reasons[f"{REASON_DUPLICATE}:{clash}"] += 1
            continue
        for name in UNIQUE_FIELDS:
            if row.get(name):
                seen[name].add(row[name])
        kept.append(row)
    return kept, reasons


def export_rules() -> dict[str, object]:
    return {
        "core_valid_fields": list(CORE_VALID_FIELDS),
        "core_well_formed_fields": list(CORE_WELL_FORMED_FIELDS),
        "ignored_checks_by_field": {name: list(checks) for name, checks in IGNORED_CHECKS_BY_FIELD.items()},
        "name_fields_not_invalid": list(NAME_FIELDS),
        "valid_or_null_fields": list(VALID_OR_NULL_FIELDS),
        "passthrough_fields": list(PASSTHROUGH_FIELDS),
        "dropped_columns": list(DROPPED_COLUMNS),
        "gazetteer_fields": list(GAZETTEER_FIELDS),
        "unique_fields": list(UNIQUE_FIELDS),
    }
