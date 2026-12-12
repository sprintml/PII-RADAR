"""Grading every record with the validator that will grade the finished set.

Each record is turned into the same `RawDocument` the adapter would produce, validated, and
rejected if any span is INVALID. A failing record is rebuilt; after `MAX_REBUILD_ATTEMPTS` the
offending fields are nulled and counted, so a build never silently ships a defect or loops.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date

from ..pii_quality.adapters.base import RawDocument, RawSpan
from ..pii_quality.pipeline import validate_document
from ..pii_quality.verdict import Status

from .constants import DATASET_ID, KIND_BY_FIELD, PII_FIELDS
from .record import Profile
from .render import render_all

# The taxonomy key registered for this dataset in `pii_quality.taxonomy`.
TAXONOMY_KEY = DATASET_ID
MAX_REBUILD_ATTEMPTS = 3


@dataclass
class CheckOutcome:
    """What the gate found and what it did; `rendered` is the graded spelling, reused by the writer."""

    ok: bool
    invalid_fields: tuple[str, ...] = ()
    nulled_fields: tuple[str, ...] = ()
    attempts: int = 1
    status_counts: dict[str, int] = field(default_factory=dict)
    rendered: Mapping[str, object] | None = None


def to_raw_document(
    profile: Profile, *, seed: object = 0, rendered: Mapping[str, object] | None = None
) -> RawDocument:
    """The record as the quality pipeline sees it: the rendered values, with `region` and `locale` stated.

    Grading the canonical form would grade a string the set does not contain, and an inferred region
    caps a checksum failure at SUSPECT.
    """
    if rendered is None:
        rendered = render_all(
            profile.values, profile_id=profile.profile_id, region=profile.region, seed=seed
        )
    spans = tuple(
        RawSpan(label=name, value=str(value))
        for name in PII_FIELDS
        if (value := rendered.get(name)) not in (None, "")
    )
    return RawDocument(
        dataset=DATASET_ID,
        record_id=profile.profile_id,
        spans=spans,
        text=None,
        language=profile.language,
        script=profile.script,
        region=profile.region,
        locale=profile.locale,
    )


def check(profile: Profile, *, reference_date: date, seed: object = 0) -> CheckOutcome:
    """Validate one record and report which of its fields, if any, are defective."""
    rendered = render_all(
        profile.values, profile_id=profile.profile_id, region=profile.region, seed=seed
    )
    document = to_raw_document(profile, seed=seed, rendered=rendered)
    verdicts, _findings = validate_document(
        document,
        taxonomy_key=TAXONOMY_KEY,
        reference_date=reference_date,
        run_sweep=False,
    )
    counts: dict[str, int] = {}
    invalid: list[str] = []
    for verdict in verdicts:
        counts[verdict.status.value] = counts.get(verdict.status.value, 0) + 1
        if verdict.status is Status.INVALID:
            invalid.append(verdict.label)
    return CheckOutcome(
        ok=not invalid, invalid_fields=tuple(invalid), status_counts=counts, rendered=rendered
    )


def enforce(
    profile_factory,
    *,
    reference_date: date,
    seed: object = 0,
    max_attempts: int = MAX_REBUILD_ATTEMPTS,
) -> tuple[Profile, CheckOutcome]:
    """Build, validate, and rebuild until the record is clean or its bad fields are retired.

    `profile_factory(attempt)` must return a fresh record for each attempt.
    """
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be at least 1, got {max_attempts}")
    outcome = CheckOutcome(ok=False)
    profile: Profile | None = None
    for attempt in range(max_attempts):
        profile = profile_factory(attempt)
        outcome = check(profile, reference_date=reference_date, seed=seed)
        outcome.attempts = attempt + 1
        if outcome.ok:
            return profile, outcome
    if profile is None:
        raise RuntimeError("the record factory was never called")

    # Every attempt failed on the same fields, so the fields are retired rather than the record.
    nulled = outcome.invalid_fields
    for name in nulled:
        profile.values[name] = None
        profile.provenance[name] = "absent:failed_self_check"
    final = check(profile, reference_date=reference_date, seed=seed)
    final.attempts = max_attempts
    final.nulled_fields = nulled
    return profile, final


def unmapped_fields() -> tuple[str, ...]:
    """PII columns with no entry in `KIND_BY_FIELD` -- a schema edit that forgot the taxonomy."""
    return tuple(name for name in PII_FIELDS if name not in KIND_BY_FIELD)

