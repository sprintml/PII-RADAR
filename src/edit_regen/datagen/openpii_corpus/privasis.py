"""Privasis-Zero templatization and refill: turn generated records into span-annotated documents.

Each record's own attribute values are located by offset in its normalized text, turned into typed
slots, and refilled with a fresh persona's values; spans are emitted at splice time and the birthdate
is always re-derived from the persona's age. Slot categories: ``gold`` (persona PII, refilled, gold
span), ``refill_ignore`` (USERNAME / URL: refilled so the subject's handle does not leak, but only an
ignore span), ``keep_ignore`` (third-party or ambiguous values such as the profile ``date`` key: left
verbatim, ignore span).
"""

import json
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from types import MappingProxyType

import numpy as np
import typer

from ..common.dates import PRIVASIS_DATE_FORMATS as DATE_FORMATS
from ..common.jsonl import read_jsonl, write_jsonl
from ..common.text import MIN_UNANCHORED_LENGTH, find_all as locate_all  # noqa: F401
from .build import BuildResult
from .cleaning import clean_value, has_artifacts, normalize_text
from .constants import (
    ADDRESS_LABEL,
    AGE_LABEL,
    ARTIFACT_PATTERNS,
    DATE_LABEL,
    DEFAULT_MAX_AGE,
    DEFAULT_MIN_AGE,
    PRIVASIS_KEY_TO_LABEL,
    PRIVASIS_NAME_KEY_KIND,
    TARGET_LABELS,
    THIRD_PARTY_LABEL_BY_SUFFIX,
    UNIFIED_NAME_LABEL,
    UNIQUE_LABELS,
)
from .personas import (
    PersonaDraw,
    collides,
    draw_unique,
    id_label_for,
    random_birthdate,
    uniqueness_namespace,
)
from .spans import SUSPECT_PLACEHOLDER_RE, Span, splice

GOLD = "gold"
REFILL_IGNORE = "refill_ignore"
KEEP_IGNORE = "keep_ignore"

USERNAME_LABEL = "USERNAME"
URL_LABEL = "URL"
REFILL_IGNORE_KEY_TO_LABEL = {"user_handle": USERNAME_LABEL, "username": USERNAME_LABEL, "url": URL_LABEL}
# Values that spell the subject's own name inside them, and so must be located before the name itself;
# ADDRESS belongs here too, or "12 Nguyen Street" finds its surname already claimed as a NAME slot.
NAME_BEARING_LABELS = frozenset({"EMAIL", USERNAME_LABEL, URL_LABEL, ADDRESS_LABEL})
# When one (label, value) enters under several categories only the strongest runs; otherwise the ignore
# candidate claims every occurrence first and starves the authoritative gold candidate.
CATEGORY_RANK = {KEEP_IGNORE: 0, REFILL_IGNORE: 1, GOLD: 2}
# True-DOB keys only; the bare `date` key is sometimes a document date, so its hits stay verbatim ignore spans.
DOB_KEYS = frozenset({"date_of_birth", "dob", "birth_date", "birthdate"})
AMBIGUOUS_DATE_KEY = "date"
# Subject-owned event keys that duplicate profile identity and must not stay stale in the text.
EVENT_SUBJECT_KEYS = ("full_name", "date_of_birth", "age")

TARGET_LABEL_SET = frozenset(TARGET_LABELS)
MAX_AGE_CONTEXT_WINDOW = 24
DOB_CONTEXT_WINDOW = 40
DOB_CONTEXT_RE = re.compile(r"birth|dob|born|d\.o\.b", re.IGNORECASE)
MAX_VALUE_HITS = 8
DOCS_PER_PERSONA_DEFAULT = 5
# How many available records to scan when greedily picking the next document for a persona.
ASSIGNMENT_WINDOW = 512

REJECT_ARTIFACT = "artifact"
REJECT_NAME_MISSING = "name_missing"
REJECT_UNLOCATABLE = "unlocatable"
REJECT_AGE_AMBIGUOUS = "age_ambiguous"


@dataclass(frozen=True)
class Slot:
    """One located attribute occurrence in a record's normalized text."""

    start: int
    end: int
    label: str
    category: str
    name_kind: str | None = None
    original_value: str = ""

    def as_dict(self) -> dict[str, object]:
        return {
            "start": self.start, "end": self.end, "label": self.label, "category": self.category,
            "name_kind": self.name_kind, "original_value": self.original_value,
        }


@dataclass(frozen=True)
class Candidate:
    """One attribute value to look for in a record's text, with how it should be slotted."""

    label: str
    category: str
    kind: str | None
    value: str
    authoritative: bool


@dataclass(frozen=True)
class TemplatizedRecord:
    """A Privasis record with its PII occurrences turned into typed slots."""

    source_id: str
    corpus_row_idx: int
    text: str
    slots: tuple[Slot, ...]
    sex: str
    record_tags: tuple[str, ...]

    @property
    def gold_labels(self) -> frozenset[str]:
        return frozenset(s.label for s in self.slots if s.category == GOLD and s.label != UNIFIED_NAME_LABEL)

    def as_dict(self) -> dict[str, object]:
        return {
            "source_id": self.source_id, "corpus_row_idx": self.corpus_row_idx, "text": self.text,
            "slots": [slot.as_dict() for slot in self.slots], "sex": self.sex,
            "record_tags": list(self.record_tags),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "TemplatizedRecord":
        return cls(
            source_id=str(data["source_id"]),
            corpus_row_idx=int(data["corpus_row_idx"]),
            text=str(data["text"]),
            slots=tuple(Slot(**slot) for slot in data["slots"]),
            sex=str(data["sex"]),
            record_tags=tuple(data["record_tags"]),
        )


@dataclass(frozen=True)
class ParsedRow:
    """One Privasis corpus row with its nested JSON columns decoded."""

    source_id: str
    corpus_row_idx: int
    text: str
    profile: Mapping[str, object]
    attributes_profile: Mapping[str, object]
    attributes_event: Mapping[str, object]
    record_tags: tuple[str, ...]


def parse_rows(rows: Sequence[Mapping[str, object]]) -> list[ParsedRow]:
    """Decode the JSON-string `profile` / `attributes` columns once; malformed rows are skipped."""
    parsed: list[ParsedRow] = []
    for row in rows:
        try:
            profile = json.loads(str(row["profile"])).get("profile", {})
            attributes = json.loads(str(row["attributes"]))
        except (json.JSONDecodeError, KeyError, AttributeError):
            continue
        if not isinstance(profile, dict) or not isinstance(attributes, dict):
            continue
        parsed.append(ParsedRow(
            source_id=str(row.get("id", row.get("corpus_row_idx", len(parsed)))),
            corpus_row_idx=int(row.get("corpus_row_idx", -1)),
            text=str(row.get("text") or row.get("record") or ""),
            profile=profile,
            attributes_profile=attributes.get("profile", {}) or {},
            attributes_event=attributes.get("event", {}) or {},
            record_tags=tuple(row.get("record_tags") or ()),
        ))
    return parsed


def load_privasis_rows(path: Path) -> list[ParsedRow]:
    """Load a sampled Privasis JSON array and decode its nested columns."""
    with path.open(encoding="utf-8") as fh:
        return parse_rows(json.load(fh))


def map_profile_key(key: str, id_type: str) -> tuple[str, str, str | None] | None:
    """Map a profile-section key to `(label, category, name_kind)`; None if it never becomes a slot."""
    if key in PRIVASIS_NAME_KEY_KIND:
        return UNIFIED_NAME_LABEL, GOLD, PRIVASIS_NAME_KEY_KIND[key]
    if key == "id_number":
        return id_label_for(id_type), GOLD, None
    if key in DOB_KEYS:
        return DATE_LABEL, GOLD, None
    if key == AMBIGUOUS_DATE_KEY:
        return DATE_LABEL, KEEP_IGNORE, None
    if key in REFILL_IGNORE_KEY_TO_LABEL:
        return REFILL_IGNORE_KEY_TO_LABEL[key], REFILL_IGNORE, None
    label = PRIVASIS_KEY_TO_LABEL.get(key)
    if label is None:
        return None
    category = GOLD if label in TARGET_LABEL_SET or label == ADDRESS_LABEL else KEEP_IGNORE
    return label, category, None


def _age_in_context(text: str, start: int) -> bool:
    window = text[max(0, start - MAX_AGE_CONTEXT_WINDOW):start].lower()
    after = text[start:start + MAX_AGE_CONTEXT_WINDOW].lower()
    return "age" in window or "aged" in window or "years old" in after or "y/o" in after


def _dob_in_context(text: str, start: int) -> bool:
    return DOB_CONTEXT_RE.search(text[max(0, start - DOB_CONTEXT_WINDOW):start]) is not None


def templatize(parsed: ParsedRow) -> TemplatizedRecord | str:
    """Turn one parsed row into a templatized record, or a rejection-reason string."""
    text = normalize_text(parsed.text)
    if has_artifacts(text, ARTIFACT_PATTERNS) or SUSPECT_PLACEHOLDER_RE.search(text):
        return REJECT_ARTIFACT

    first_name = normalize_text(str(parsed.profile.get("first_name", ""))).strip()
    last_name = normalize_text(str(parsed.profile.get("last_name", ""))).strip()
    if not first_name or first_name not in text:
        return REJECT_NAME_MISSING
    sex = str(parsed.profile.get("sex", "")).strip().lower() or "other"
    id_type = str(parsed.attributes_profile.get("id_type") or parsed.profile.get("id_type") or "")

    # `attributes.profile` values are authoritative (placed in the text by construction); profile and
    # event keys are opportunistic extras. Every distinct value of a label is a candidate, or the
    # others stay spelled out in the emitted text with no span on them.
    candidates: list[Candidate] = []
    seen: set[tuple[str, str, str | None, str]] = set()

    def add(key: str, raw: object, authoritative: bool) -> None:
        mapped = map_profile_key(key, id_type)
        if mapped is None or raw in (None, ""):
            return
        value = normalize_text(str(raw)).strip()
        if not value or (*mapped, value) in seen:
            return
        seen.add((*mapped, value))
        label, category, kind = mapped
        candidates.append(Candidate(label, category, kind, value, authoritative))

    for key, raw in parsed.attributes_profile.items():
        add(key, raw, authoritative=True)
    for key, raw in parsed.profile.items():
        add(key, raw, authoritative=False)
    for key in EVENT_SUBJECT_KEYS:
        add(key, parsed.attributes_event.get(key), authoritative=False)
    # One candidate per (label, kind, value): strongest category wins, ties keep the earlier (more authoritative) one.
    best_by_key: dict[tuple[str, str | None, str], Candidate] = {}
    for candidate in candidates:
        dedupe_key = (candidate.label, candidate.kind, candidate.value)
        current = best_by_key.get(dedupe_key)
        if current is None or CATEGORY_RANK[candidate.category] > CATEGORY_RANK[current.category]:
            best_by_key[dedupe_key] = candidate
    candidates = list(best_by_key.values())
    # Name parts always run so standalone first- / last-name mentions become slots too.
    full_name = f"{first_name} {last_name}".strip()
    name_candidates: list[tuple[str, str | None]] = [(full_name, "full"), (first_name, "given")]
    if last_name:
        name_candidates.append((last_name, "surname"))

    claimed: list[tuple[int, int]] = []
    slots: list[Slot] = []

    def place(group: Sequence[Candidate]) -> str | None:
        """Turn each candidate's occurrences into slots; a rejection reason, or None on success."""
        for candidate in group:
            label, value = candidate.label, candidate.value
            if label == UNIFIED_NAME_LABEL:
                continue
            require_boundary = len(value) < MIN_UNANCHORED_LENGTH or value.isdigit()
            hits = locate_all(text, value, claimed, require_boundary)
            if label == AGE_LABEL:
                contextual = [hit for hit in hits if _age_in_context(text, hit[0])]
                if candidate.authoritative and hits and not contextual:
                    # Age digits appear only out of context: refilling corrupts, keeping contradicts the persona.
                    return REJECT_AGE_AMBIGUOUS
                hits = contextual
            if len(hits) > MAX_VALUE_HITS:
                return f"{REJECT_UNLOCATABLE}:{label}"
            if candidate.authoritative and candidate.category == GOLD and not hits:
                return f"{REJECT_UNLOCATABLE}:{label}"
            for start, end in hits:
                hit_category = candidate.category
                # A KEEP_IGNORE date hit whose context says birth/DOB is a DOB and must be refilled.
                if label == DATE_LABEL and hit_category == KEEP_IGNORE and _dob_in_context(text, start):
                    hit_category = GOLD
                slots.append(Slot(start, end, label, hit_category, candidate.kind, value))
                claimed.append((start, end))
        return None

    # Authoritative values first, then longest first, so a full phone number wins over an area-code
    # fragment and an authoritative `'79'` is not covered by the event's `'79 years old'`. Name-bearing
    # labels go before the names themselves, since `.` and `@` are legal name boundaries.
    ordered = sorted(
        candidates, key=lambda candidate: (candidate.authoritative, len(candidate.value)), reverse=True
    )
    rejection = place([c for c in ordered if c.label in NAME_BEARING_LABELS])
    if rejection is not None:
        return rejection

    for value, kind in name_candidates:
        for start, end in locate_all(text, value, claimed, require_boundary=True):
            slots.append(Slot(start, end, UNIFIED_NAME_LABEL, GOLD, kind, value))
            claimed.append((start, end))

    rejection = place([c for c in ordered if c.label not in NAME_BEARING_LABELS])
    if rejection is not None:
        return rejection

    # Third-party PII from the event section: located best-effort, kept verbatim, marked ignore.
    for key, raw in parsed.attributes_event.items():
        for suffix, label in THIRD_PARTY_LABEL_BY_SUFFIX.items():
            if not key.endswith(suffix) or raw in (None, ""):
                continue
            value = normalize_text(str(raw)).strip()
            if len(value) < MIN_UNANCHORED_LENGTH:
                continue
            for start, end in locate_all(text, value, claimed, require_boundary=value.isdigit()):
                slots.append(Slot(start, end, label, KEEP_IGNORE, None, value))
                claimed.append((start, end))
            break

    if not any(slot.label == UNIFIED_NAME_LABEL and slot.category == GOLD for slot in slots):
        return REJECT_NAME_MISSING
    return TemplatizedRecord(
        source_id=parsed.source_id,
        corpus_row_idx=parsed.corpus_row_idx,
        text=text,
        slots=tuple(sorted(slots, key=lambda s: s.start)),
        sex=sex,
        record_tags=parsed.record_tags,
    )


def harvest_value_pools(parsed_rows: Sequence[ParsedRow], language: str, script: str) -> dict[str, tuple[str, ...]]:
    """Cleaned, deduplicated, sorted per-label value pools drawn from the rows' own profiles."""
    raw: dict[str, set[str]] = {}

    def collect(label: str, value: object) -> None:
        if value in (None, ""):
            return
        cleaned = clean_value(label, value, language, script)
        if cleaned is not None:
            raw.setdefault(label, set()).add(cleaned)

    for parsed in parsed_rows:
        profile = parsed.profile
        collect("GIVENNAME", profile.get("first_name"))
        collect("SURNAME", profile.get("last_name"))
        collect("EMAIL", profile.get("email"))
        collect("TELEPHONENUM", profile.get("phone_number"))
        collect("PASSPORTNUM", profile.get("passport_number"))
        collect(AGE_LABEL, profile.get("age"))
        collect(USERNAME_LABEL, profile.get("user_handle"))
        collect(URL_LABEL, profile.get("url"))
        id_type = str(parsed.attributes_profile.get("id_type") or profile.get("id_type") or "")
        collect(id_label_for(id_type), profile.get("id_number"))
        for key, value in parsed.attributes_profile.items():
            if PRIVASIS_KEY_TO_LABEL.get(key) == ADDRESS_LABEL:
                collect(ADDRESS_LABEL, value)
    return {label: tuple(sorted(values)) for label, values in sorted(raw.items())}


# One regex fragment per directive `DATE_FORMATS` uses, so each component's original spelling can be inspected.
_DATE_DIRECTIVE_PATTERNS = MappingProxyType(
    {"%d": r"\d{1,2}", "%m": r"\d{1,2}", "%Y": r"\d{4}", "%B": r"[A-Za-z]+", "%b": r"[A-Za-z]+"}
)
_DATE_DIRECTIVE_RE = re.compile("|".join(re.escape(d) for d in _DATE_DIRECTIVE_PATTERNS))


def format_date_like(original: str, day: date) -> str:
    """Render `day` spelled the way `original` spells its date; ISO when unrecognized.

    Formats are tried first-format-wins (an ambiguous `03/04/1985` reads day-first). Padding is
    re-rendered per numeric component to the width the original wrote, not per string.
    """
    for fmt in DATE_FORMATS:
        try:
            datetime.strptime(original, fmt)
        except ValueError:
            continue
        pattern = _DATE_DIRECTIVE_RE.sub(
            lambda match: f"({_DATE_DIRECTIVE_PATTERNS[match.group(0)]})", re.escape(fmt)
        )
        matched = re.fullmatch(pattern, original)
        if matched is None:
            continue
        directives = _DATE_DIRECTIVE_RE.findall(fmt)
        # Padding is a habit of the writer, not of one component: a single one-digit day or month
        # switches the whole rendering to unpadded.
        unpadded_style = any(
            directive in ("%d", "%m") and matched.end(group) - matched.start(group) == 1
            for group, directive in enumerate(directives, start=1)
        )
        parts: list[str] = []
        cursor = 0
        for group, directive in enumerate(directives, start=1):
            start, end = matched.span(group)
            rendered = day.strftime(directive)
            if directive in ("%d", "%m") and unpadded_style:
                rendered = rendered.lstrip("0") or "0"
            parts.append(original[cursor:start] + rendered)
            cursor = end
        parts.append(original[cursor:])
        return "".join(parts)
    return day.isoformat()


@dataclass
class PrivasisPersonaBuilder:
    """Build coherent personas from parsed rows, resampling failed or colliding fields from the harvested pools.

    Each persona starts from one record-level profile, keeping its name <-> sex pairing.
    """

    pools: Mapping[str, Sequence[str]]
    reference_date: date
    language: str
    script: str
    used_by_label: dict[str, set[str]] = field(default_factory=dict)
    used_names: set[str] = field(default_factory=set)
    # Labels whose harvested pool ran out; records demanding them are skipped instead of crashing the build.
    exhausted_labels: set[str] = field(default_factory=set)

    def _unique(self, label: str, preferred: str | None, rng: np.random.Generator) -> str | None:
        used = self.used_by_label.setdefault(uniqueness_namespace(label), set())
        if preferred is not None and not collides(preferred, used):
            used.add(preferred)
            return preferred
        if label in self.exhausted_labels:
            return None
        candidates = self.pools.get(label)
        if not candidates:
            self.exhausted_labels.add(label)
            return None
        try:
            value = draw_unique(candidates, used, rng, label)
        except RuntimeError:
            self.exhausted_labels.add(label)
            return None
        used.add(value)
        return value

    def build(self, parsed: ParsedRow, rng: np.random.Generator) -> PersonaDraw | None:
        profile = parsed.profile
        given = clean_value("GIVENNAME", profile.get("first_name", ""), self.language, self.script)
        surname = clean_value("SURNAME", profile.get("last_name", ""), self.language, self.script)
        if given is None:
            return None
        surname_pool = self.pools.get("SURNAME", ())
        for _ in range(32):
            if surname is not None and f"{given} {surname}" not in self.used_names:
                break
            if not surname_pool:
                return None
            surname = str(surname_pool[int(rng.integers(len(surname_pool)))])
        else:
            return None
        full_name = f"{given} {surname}"
        self.used_names.add(full_name)

        sex = str(profile.get("sex", "")).strip().lower() or "other"
        age_raw = profile.get("age")
        age = int(age_raw) if str(age_raw).strip().isdigit() else None
        if age is None or not DEFAULT_MIN_AGE <= age <= DEFAULT_MAX_AGE:
            age_pool = [int(v) for v in self.pools.get(AGE_LABEL, ()) if DEFAULT_MIN_AGE <= int(v) <= DEFAULT_MAX_AGE]
            if not age_pool:
                return None
            age = age_pool[int(rng.integers(len(age_pool)))]
        birthdate = random_birthdate(age, rng, self.reference_date)

        value_by_label: dict[str, str] = {
            "GIVENNAME": given,
            "SURNAME": surname,
            UNIFIED_NAME_LABEL: full_name,
            AGE_LABEL: str(age),
            DATE_LABEL: birthdate.isoformat(),
        }
        id_type = str(parsed.attributes_profile.get("id_type") or profile.get("id_type") or "")
        preferred_by_label = {
            "EMAIL": clean_value("EMAIL", profile.get("email", ""), self.language, self.script),
            "TELEPHONENUM": clean_value("TELEPHONENUM", profile.get("phone_number", ""), self.language, self.script),
            "PASSPORTNUM": clean_value("PASSPORTNUM", profile.get("passport_number", ""), self.language, self.script),
            id_label_for(id_type): clean_value(
                id_label_for(id_type), profile.get("id_number", ""), self.language, self.script
            ),
        }
        for label, preferred in preferred_by_label.items():
            value = self._unique(label, preferred, rng)
            if value is not None:
                value_by_label[label] = value
        for label in (USERNAME_LABEL, URL_LABEL):
            candidates = self.pools.get(label)
            raw = normalize_text(str(profile.get("user_handle" if label == USERNAME_LABEL else "url", "") or "")).strip()
            if raw and " " not in raw and not has_artifacts(raw, ARTIFACT_PATTERNS):
                value_by_label[label] = raw
            elif candidates:
                value_by_label[label] = str(candidates[int(rng.integers(len(candidates)))])

        persona_profile: dict[str, object] = {
            "name": full_name, "sex": sex, "age": age, "birthdate": birthdate.isoformat(),
            **{label: value for label, value in value_by_label.items() if label not in ("GIVENNAME", "SURNAME")},
        }
        return PersonaDraw(user_id=f"privasis_{parsed.source_id[:16]}", profile=persona_profile,
                           value_by_label=value_by_label)

    def value_for(self, persona: PersonaDraw, label: str, rng: np.random.Generator) -> str | None:
        """The persona's fixed value for `label`, drawing (and pinning) one lazily when absent."""
        if label in persona.value_by_label:
            return persona.value_by_label[label]
        if label in UNIQUE_LABELS or label == ADDRESS_LABEL:
            value = self._unique(label, None, rng)
        else:
            candidates = self.pools.get(label)
            value = str(candidates[int(rng.integers(len(candidates)))]) if candidates else None
        if value is not None:
            persona.value_by_label[label] = value
            persona.profile[label] = value
        return value


def refill(
    record: TemplatizedRecord,
    persona: PersonaDraw,
    builder: PrivasisPersonaBuilder,
    rng: np.random.Generator,
) -> tuple[str, list[Span], list[Span]] | None:
    """Splice the persona's values into the record's slots; None if a needed value cannot be drawn."""
    replacement_by_slot: dict[int, str] = {}
    for idx, slot in enumerate(record.slots):
        if slot.category == KEEP_IGNORE:
            replacement_by_slot[idx] = slot.original_value
        elif slot.label == UNIFIED_NAME_LABEL:
            replacement_by_slot[idx] = {
                "full": persona.full_name,
                "given": persona.value_by_label["GIVENNAME"],
                "surname": persona.value_by_label["SURNAME"],
            }[slot.name_kind or "full"]
        elif slot.label == DATE_LABEL:
            birthdate = date.fromisoformat(persona.value_by_label[DATE_LABEL])
            replacement_by_slot[idx] = format_date_like(slot.original_value, birthdate)
        else:
            value = builder.value_for(persona, slot.label, rng)
            if value is None:
                return None
            replacement_by_slot[idx] = value

    triples = [(slot.start, slot.end, slot.label) for slot in record.slots]
    text, spans = splice(record.text, triples, replacement_by_slot)
    gold = [(span, slot) for span, slot in zip(spans, record.slots) if slot.category == GOLD]
    ignore = [span for span, slot in zip(spans, record.slots) if slot.category != GOLD]
    return text, merge_name_parts(text, gold), ignore


def merge_name_parts(text: str, gold: Sequence[tuple[Span, Slot]]) -> list[Span]:
    """Join a given-name slot to the surname slot written right after it on the same line; nothing else.

    Every name slot is already a whole located occurrence, so merging on whitespace adjacency alone
    would fuse two separate mentions of the same person into one span.
    """
    merged: list[Span] = []
    previous_kind: str | None = None
    for span, slot in sorted(gold, key=lambda pair: pair[0].start):
        gap = text[merged[-1].end:span.start] if merged else ""
        if (
            previous_kind == "given"
            and slot.name_kind == "surname"
            and slot.label == UNIFIED_NAME_LABEL
            and gap
            and gap.isspace()
            and "\n" not in gap
        ):
            start = merged.pop().start
            merged.append(Span(start=start, end=span.end, label=UNIFIED_NAME_LABEL, value=text[start:span.end]))
        else:
            merged.append(span)
        previous_kind = slot.name_kind
    return merged


def build_privasis_corpus(
    corpus_name: str,
    records: Sequence[TemplatizedRecord],
    parsed_rows: Sequence[ParsedRow],
    pools: Mapping[str, Sequence[str]],
    n_personas: int,
    docs_per_persona: int,
    rng: np.random.Generator,
    reference_date: date,
    language: str,
    script: str,
    profile_language: str = "en",
    profile_script: str = "Latn",
) -> BuildResult:
    """Assign each persona `docs_per_persona` sex-matched, globally single-use records and refill them.

    A label may recur across a persona's documents (always with the same value); record selection
    greedily maximizes the persona's label coverage.
    """
    result = BuildResult(corpus_name=corpus_name, source_name="privasis")
    builder = PrivasisPersonaBuilder(
        pools=pools, reference_date=reference_date, language=profile_language, script=profile_script
    )
    available_by_sex: dict[str, list[int]] = {}
    for idx, record in enumerate(records):
        available_by_sex.setdefault(record.sex, []).append(idx)
    # Swap-remove bookkeeping makes consuming a record O(1) instead of O(records) per persona.
    position_by_record: dict[int, int] = {
        idx: position
        for partition in available_by_sex.values()
        for position, idx in enumerate(partition)
    }

    def consume(sex: str, record_idx: int) -> None:
        partition = available_by_sex[sex]
        position = position_by_record.pop(record_idx)
        moved = partition.pop()
        if moved != record_idx:
            partition[position] = moved
            position_by_record[moved] = position

    order = rng.permutation(len(parsed_rows))
    seen_profiles: set[tuple[str, str]] = set()
    for parsed_idx in order:
        if len(result.persona_records) >= n_personas:
            break
        parsed = parsed_rows[int(parsed_idx)]
        profile_key = (
            str(parsed.profile.get("first_name", "")).lower() + " " + str(parsed.profile.get("last_name", "")).lower(),
            str(parsed.profile.get("email", "")).lower(),
        )
        if profile_key in seen_profiles:
            result.skipped += 1
            continue
        seen_profiles.add(profile_key)
        persona = builder.build(parsed, rng)
        if persona is None:
            result.skipped += 1
            continue
        sex = str(persona.profile["sex"])
        candidates = available_by_sex.get(sex, [])
        if len(candidates) < docs_per_persona:
            result.skipped += 1
            continue

        window_size = min(ASSIGNMENT_WINDOW, len(candidates))
        window = [candidates[int(i)] for i in rng.choice(len(candidates), size=window_size, replace=False)]
        # A record demanding an exhausted label the persona does not already carry could never be refilled.
        window = [
            idx for idx in window
            if not (records[idx].gold_labels & builder.exhausted_labels - persona.value_by_label.keys())
        ]
        picked: list[int] = []
        covered: set[str] = set()
        for _ in range(docs_per_persona):
            open_candidates = [idx for idx in window if idx not in picked]
            if not open_candidates:
                break
            gains = [len(records[idx].gold_labels - covered) for idx in open_candidates]
            best = max(gains)
            best_indices = [idx for idx, gain in zip(open_candidates, gains) if gain == best]
            choice = int(best_indices[int(rng.integers(len(best_indices)))])
            picked.append(choice)
            covered |= records[choice].gold_labels
        if len(picked) < docs_per_persona:
            result.skipped += 1
            continue

        documents: list[dict[str, object]] = []
        for doc_idx, record_idx in enumerate(picked):
            record = records[record_idx]
            filled = refill(record, persona, builder, rng)
            if filled is None:
                break
            text, gold_spans, ignore_spans = filled
            documents.append({
                "doc_idx": doc_idx,
                "language": language,
                "script": script,
                "template_ref": f"privasis:{record.corpus_row_idx}",
                "labels": sorted(record.gold_labels),
                "text": text,
                "spans": [span.as_dict() for span in gold_spans],
                "ignore_spans": [span.as_dict() for span in ignore_spans],
            })
        if len(documents) < docs_per_persona:
            result.skipped += 1
            continue
        for record_idx in picked:
            consume(sex, record_idx)

        persona_index = len(result.persona_records)
        covered_labels = sorted({label for doc in documents for label in doc["labels"]})
        result.persona_records.append({
            "person_id": persona_index,
            "user_id": persona.user_id,
            "corpus": corpus_name,
            "language": language,
            "script": script,
            "name": persona.full_name,
            "n_documents": len(documents),
            "covered_labels": covered_labels,
            "profile": persona.profile,
            "pii_by_label": {
                UNIFIED_NAME_LABEL: persona.full_name,
                **{
                    label: persona.value_by_label[label]
                    for label in covered_labels if label in persona.value_by_label
                },
            },
        })
        result.document_records.extend(
            {
                "sample_id": f"{corpus_name}:{persona.user_id}:{doc['doc_idx']:02d}",
                "user_id": persona.user_id,
                "person_id": persona_index,
                "corpus": corpus_name,
                "source": "privasis",
                **doc,
            }
            for doc in documents
        )
        result.personas_by_language[language] += 1
    if builder.exhausted_labels:
        typer.echo(f"harvested pools exhausted for: {sorted(builder.exhausted_labels)}")
    result.extra_metadata["exhausted_pool_labels"] = sorted(builder.exhausted_labels)
    return result


def write_templatized(records: Sequence[TemplatizedRecord], path: Path) -> None:
    """Write templatized records as JSONL."""
    write_jsonl((record.as_dict() for record in records), path)


def read_templatized(path: Path) -> Iterator[TemplatizedRecord]:
    """Read templatized records back from JSONL."""
    for row in read_jsonl(path):
        yield TemplatizedRecord.from_dict(row)


def templatize_all(parsed_rows: Sequence[ParsedRow]) -> tuple[list[TemplatizedRecord], dict[str, int]]:
    """Templatize every row, returning survivors and a rejection-reason histogram."""
    records: list[TemplatizedRecord] = []
    rejections: dict[str, int] = {}
    for parsed in parsed_rows:
        outcome = templatize(parsed)
        if isinstance(outcome, str):
            rejections[outcome] = rejections.get(outcome, 0) + 1
        else:
            records.append(outcome)
    if rejections:
        typer.echo(f"templatize rejections: {dict(sorted(rejections.items(), key=lambda kv: -kv[1]))}")
    return records, rejections
