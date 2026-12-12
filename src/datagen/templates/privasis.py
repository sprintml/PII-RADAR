"""Privasis-Zero rows -> template rows: attribute values located by search, every row exported.

The corpus carries no offsets, so each classified attribute value is searched in the normalized record
text. Unlike `openpii_corpus.privasis.templatize` nothing is rejected: what cannot be found is reported in
`unlocated`, and the row is flagged as a possible leak only when the miss is of a kind that can hide
behind a respelling (an id, phone, address, e-mail or birthdate; not a name that is simply absent).

Attribute values are LLM output with systematic quirks the matching absorbs (`spellings`): separators differ from
the record, a stray "1" often follows a separator, phones appear in national form, and diacritics drift. The values
searched for are collected by `privasis_candidates`.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache

from ..common.labels import ARTIFACT_PATTERNS
from ..common.text import find_all
from ..common.value_patterns import EMAIL_RE, has_artifacts, normalize_text
from ..openpii_corpus.privasis import age_in_context, dob_in_context, parse_rows
from .privasis_candidates import (
    ATTRIBUTE_SECTIONS,
    OTHER_PERSONA,
    Candidate,
    Diagnostics,
    collect_candidates,
)
from .render import Slot, TemplateRow, render
from .spellings import (
    MATCH_FOLD,
    ascii_view,
    date_variants,
    digit_pattern,
    flexible_pattern,
    phone_patterns,
    respelling_hits,
    unclaimed,
)
from .types import (
    ADDRESS,
    ADDRESS_TYPE_SET,
    ADDRESS_TYPES,
    CREDIT_CARD,
    DATE,
    DATE_TYPE_SET,
    DOB,
    DRIVER_LICENSE,
    EMAIL,
    FULL_NAME,
    GIVEN_NAME,
    KEPT_AGE,
    NAME_TYPE_SET,
    NATIONAL_ID,
    PASSPORT,
    PHONE,
    RESPELLED_KEPT_LABELS,
    RESPELLED_TYPES,
    SURNAME,
    TAX_ID,
    TEMPLATE_VERSION,
    TEMPLATE_VERSION_V2,
    TEMPLATE_VERSION_V3,
    promoted_type,
)

SOURCE_PRIVASIS = "privasis"
PRIVASIS_LANGUAGE = "en"
PRIVASIS_SCRIPT = "Latin"
EMAIL_SWEEP_LABEL = "email_regex"
# Values hit more often than this per row are tallied by key for review; they are still all masked.
MANY_HITS = 32
PARSE_FAILURE_KEY = "<parse>"
ID_TYPES = frozenset({NATIONAL_ID, PASSPORT, DRIVER_LICENSE, TAX_ID, CREDIT_CARD})
# Values that spell a name inside them; they are located before the names so `.` / `@` boundaries hold.
NAME_BEARING_TYPES = frozenset({EMAIL, ADDRESS})
NAME_ORDER = (FULL_NAME, GIVEN_NAME, SURNAME)
# Misses of these types may hide behind a respelling; a missing name or date is usually just absent.
LEAK_TYPES = frozenset({EMAIL, PHONE, DOB, *ID_TYPES, *ADDRESS_TYPES})

_YEAR_RE = re.compile(r"(?<!\d)(1[89]\d\d|20\d\d)(?!\d)")
_ADDRESS_SPLIT_RE = re.compile(r"[,;\n]+")
# A calling code written just before a phone slot that starts at the national number: `+1-415-742-9385`.
_CALLING_CODE_BEFORE_RE = re.compile(r"\+\d{1,3}[ .\-]?$")
CALLING_CODE_WINDOW = 5
MIN_ADDRESS_COMPONENT = 5












































































def _longest_first(candidates: Sequence[Candidate]) -> list[Candidate]:
    return sorted(candidates, key=lambda c: (-len(c.value), c.value))


def _phases(candidates: Sequence[Candidate]) -> tuple[list[list[Candidate]], list[Candidate]]:
    """Search order: name-bearing values, other listed types, names (full, given, surname); then kept kinds."""
    name_bearing = [c for c in candidates if c.masked and c.type in NAME_BEARING_TYPES]
    other_masked = [c for c in candidates if c.masked and c.type not in NAME_BEARING_TYPES and c.type not in NAME_TYPE_SET]
    names = [[c for c in candidates if c.type == name_type] for name_type in NAME_ORDER]
    # Kept kinds come last: a handle spelling the subject's full name must not shadow the name.
    kept = [c for c in candidates if not c.masked]
    masked_phases = [_longest_first(name_bearing), _longest_first(other_masked), *[_longest_first(g) for g in names]]
    return masked_phases, _longest_first(kept)


@dataclass
class Located:
    slots: list[Slot]
    unlocated: list[Candidate]
    hits_by_key: Counter[str]


@lru_cache(maxsize=100_000)
def _digit_bounded(value: str) -> re.Pattern[str]:
    """A date literal bounded by non-digits only, so `2022-09-08T14:27` still yields the date."""
    return re.compile(rf"(?<!\d){re.escape(value)}(?!\d)")


def _first_hits(view: str, patterns: Sequence[re.Pattern[str] | None], claimed: list[tuple[int, int]]) -> list[tuple[int, int]]:
    for pattern in patterns:
        if pattern is None:
            continue
        hits = unclaimed([match.span() for match in pattern.finditer(view)], claimed)
        if hits:
            return hits
    return []


def _fallback_hits(view: str, plain: str, candidate: Candidate, claimed: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Second-chance search for one candidate: `view` keeps diacritics, `plain` has them dropped."""
    if candidate.type == PHONE:
        return _first_hits(view, phone_patterns(candidate.value), claimed)
    if candidate.type in ID_TYPES:
        return _first_hits(view, [flexible_pattern(candidate.value, True), digit_pattern(candidate.value)], claimed)
    if candidate.type == EMAIL:
        return _first_hits(view, [flexible_pattern(candidate.value, True)], claimed)
    if candidate.type in DATE_TYPE_SET:
        for variant in date_variants(candidate.value):
            hits = find_all(view, variant, claimed, require_boundary=True)
            if hits:
                return hits
        return _first_hits(view, [digit_pattern(candidate.value)], claimed)
    if candidate.type in NAME_TYPE_SET:
        return find_all(plain, ascii_view(candidate.value), claimed, require_boundary=True)
    if candidate.type in ADDRESS_TYPE_SET:
        folded = ascii_view(candidate.value)
        hits = _first_hits(plain, [flexible_pattern(folded, False)], claimed)
        if hits or candidate.type != ADDRESS:
            return hits
        components = [
            part.strip(" .") for part in _ADDRESS_SPLIT_RE.split(folded)
            if len(part.strip(" .")) >= MIN_ADDRESS_COMPONENT and any(char.isalpha() for char in part)
        ]
        for component in sorted(components, key=len, reverse=True):
            hits.extend(find_all(plain, component, [*claimed, *hits], require_boundary=True))
        return hits
    return []


def _respelled(candidate: Candidate, birth_date_ids: set[int]) -> bool:
    """Whether v3 masks every spelling of the candidate: a listed number type, a bare `date` already read as a
    birth date, or a kept identifier rendered as a placeholder."""
    if candidate.masked:
        return candidate.type in RESPELLED_TYPES or id(candidate) in birth_date_ids
    return candidate.key_class.kept_label in RESPELLED_KEPT_LABELS


def _with_calling_codes(view: str, slots: Sequence[Slot]) -> list[Slot]:
    """PHONE slots that start at the national number right after a `+CC` prefix, widened over the prefix, so
    `+1-415-742-9385` found as its national form `415-742-9385` does not leave `+1-` behind."""
    widened: list[Slot] = []
    for slot in slots:
        if slot.kept or slot.type != PHONE or view.startswith("+", slot.start):
            widened.append(slot)
            continue
        window_start = max(0, slot.start - CALLING_CODE_WINDOW)
        match = _CALLING_CODE_BEFORE_RE.search(view[window_start:slot.start])
        start = window_start + match.start() if match else slot.start
        free = not any(other.start < slot.start and other.end > start for other in slots if other is not slot)
        glued = start > 0 and (view[start - 1].isalnum() or view[start - 1] == "+")
        widened.append(replace(slot, start=start) if match and free and not glued else slot)
    return widened


class _Locator:
    """The search state of one record: the regions claimed so far, the slots found there, and which candidates (by
    `id`) were located or read as a birth date."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.view = text.translate(MATCH_FOLD)
        self.plain = ascii_view(self.view)
        self.claimed: list[tuple[int, int]] = []
        self.slots: list[Slot] = []
        self.hits_by_key: Counter[str] = Counter()
        self.located_ids: set[int] = set()
        self.birth_date_ids: set[int] = set()

    def take(self, candidate: Candidate, hits: Sequence[tuple[int, int]], type_override: str | None = None) -> None:
        """Claim `hits` as slots of `candidate`; a bare `date` hit with a birth cue becomes a DOB."""
        for start, end in hits:
            self.claimed.append((start, end))
            if candidate.masked:
                type_name = type_override or candidate.type or ""
                if type_override is None and candidate.key_class.dob_by_context and dob_in_context(self.text, start):
                    type_name = DOB
                if type_name == DOB:
                    self.birth_date_ids.add(id(candidate))
                self.slots.append(Slot(start=start, end=end, type=type_name, source_label=candidate.key,
                                       persona=candidate.persona))
            else:
                self.slots.append(Slot(start=start, end=end, type=candidate.key_class.kept_label or "",
                                       source_label=candidate.key, persona=candidate.persona, kept=True))
        if hits:
            self.located_ids.add(id(candidate))
            self.hits_by_key[candidate.key] += len(hits)

    def _literal_hits(self, candidate: Candidate, claimed: list[tuple[int, int]]) -> list[tuple[int, int]]:
        if candidate.type in DATE_TYPE_SET:
            return _first_hits(self.view, [_digit_bounded(candidate.value)], claimed)
        return find_all(self.view, candidate.value, claimed, require_boundary=True)

    def search_masked(self, phase: Sequence[Candidate]) -> None:
        """Every literal of the phase, then the fallback search for the candidates still not located. A value found
        only inside regions already claimed (the same id under two keys) counts as located."""
        for candidate in phase:
            hits = self._literal_hits(candidate, self.claimed)
            self.take(candidate, hits)
            if not hits and self._literal_hits(candidate, []):
                self.located_ids.add(id(candidate))
        for candidate in [c for c in phase if id(c) not in self.located_ids]:
            hits = _fallback_hits(self.view, self.plain, candidate, self.claimed)
            self.take(candidate, hits)
            if not hits and _fallback_hits(self.view, self.plain, candidate, []):
                self.located_ids.add(id(candidate))

    def search_kept(self, kept: Sequence[Candidate]) -> None:
        """Literal search only; an age counts only where the text reads as one."""
        for candidate in kept:
            hits = find_all(self.view, candidate.value, self.claimed, require_boundary=True)
            if candidate.key_class.kept_label == KEPT_AGE:
                hits = [hit for hit in hits if age_in_context(self.text, hit[0])]
            self.take(candidate, hits)

    def sweep_emails(self) -> None:
        """Every e-mail address still unclaimed, whoever's it is."""
        for start, end in unclaimed([match.span() for match in EMAIL_RE.finditer(self.view)], self.claimed):
            self.claimed.append((start, end))
            self.slots.append(Slot(start=start, end=end, type=EMAIL, source_label=EMAIL_SWEEP_LABEL,
                                   persona=OTHER_PERSONA))

    def unlocated(self, candidates: Sequence[Candidate]) -> list[Candidate]:
        """The masked attribute values found nowhere: not themselves, not through a derived name part, and not as
        a whole word inside a masked slot."""
        located_parents = {c.parent for c in candidates if id(c) in self.located_ids and c.parent}
        located_texts = [self.plain[slot.start:slot.end] for slot in self.slots if not slot.kept]
        return [
            c for c in candidates
            if c.masked and not c.derived and c.section in ATTRIBUTE_SECTIONS and id(c) not in self.located_ids
            and c.value not in located_parents and not _covered(ascii_view(c.value), located_texts)
        ]

    def respell(self, candidates: Sequence[Candidate]) -> None:
        """v3: every other spelling of each number on the regions still unclaimed, then phone slots widened over
        their calling code."""
        for candidate in _longest_first([c for c in candidates if _respelled(c, self.birth_date_ids)]):
            # A bare `date` qualifies only once read as a birth date, so its other spellings are birth dates too.
            type_name = DOB if candidate.masked and candidate.type not in RESPELLED_TYPES else None
            search_type = type_name or candidate.type or str(candidate.key_class.kept_label)
            self.take(candidate, respelling_hits(self.view, candidate.value, search_type, self.claimed),
                      type_override=type_name)
        self.slots = _with_calling_codes(self.view, self.slots)


def locate(text: str, candidates: Sequence[Candidate], *, respell: bool = False) -> Located:
    """Find every occurrence of every candidate, claiming regions so nested values are consumed once.

    With `respell` (v3) a final pass adds every other spelling of each number (`RESPELLED_TYPES` and the kept
    identifier labels) on regions still unclaimed, after `unlocated` is fixed, so it only ever adds slots.
    """
    locator = _Locator(text)
    masked_phases, kept_phase = _phases(candidates)
    # Fallbacks run per phase so a respelled address still wins over the city literal searched later.
    for phase in masked_phases:
        locator.search_masked(phase)
    locator.search_kept(kept_phase)
    locator.sweep_emails()
    unlocated = locator.unlocated(candidates)
    if respell:
        locator.respell(candidates)
    return Located(slots=locator.slots, unlocated=unlocated, hits_by_key=locator.hits_by_key)


def _covered(value: str, located_texts: Sequence[str]) -> bool:
    """A value masked as a whole word inside a larger masked value (a city in an address) is not missing."""
    pattern = re.compile(rf"(?<![^\W_]){re.escape(value)}(?![^\W_])")
    return any(pattern.search(located) for located in located_texts)


def _is_leak(candidate: Candidate, view: str) -> bool:
    """Whether an unlocated candidate could still be hiding in the text under another spelling."""
    if candidate.type in LEAK_TYPES:
        return True
    if candidate.type == DATE:
        return any(year in view for year in _YEAR_RE.findall(candidate.value))
    return False


def promote(slot: Slot) -> Slot:
    """A kept slot whose label v2 masks, as a placeholder slot under the same key; any other slot unchanged."""
    type_name = promoted_type(slot.type, slot.source_label) if slot.kept else None
    return slot if type_name is None else replace(slot, type=type_name, kept=False)


def _leak_row(row: Mapping[str, object], row_idx: int, text: str) -> TemplateRow:
    return TemplateRow(
        source=SOURCE_PRIVASIS, source_id=str(row.get("id", row_idx)), row_idx=row_idx,
        language=PRIVASIS_LANGUAGE, script=PRIVASIS_SCRIPT, template=text,
        unlocated=({"key": PARSE_FAILURE_KEY, "type": "", "value": ""},), possible_leak=True,
    )


def templatize_privasis(
    row: Mapping[str, object], row_idx: int, *, version: int = TEMPLATE_VERSION
) -> tuple[TemplateRow, Diagnostics]:
    """One corpus row to a template row; never rejects, a JSON failure yields an unmasked flagged row.

    From v2 on, the kept labels in `PROMOTED_TYPE_BY_KEPT_LABEL` are rendered as placeholders (v1 keeps them
    verbatim); from v3 on, every spelling of a located number is masked and phone notes are cut before searching.
    """
    respell = version >= TEMPLATE_VERSION_V3
    promotes = version >= TEMPLATE_VERSION_V2
    diagnostics = Diagnostics()
    text = normalize_text(str(row.get("record") or ""))
    diagnostics.artifact = has_artifacts(text, ARTIFACT_PATTERNS)
    parsed_rows = parse_rows([{**row, "corpus_row_idx": row_idx}])
    if not parsed_rows:
        diagnostics.parse_failed = True
        return _leak_row(row, row_idx, text), diagnostics
    parsed = parsed_rows[0]
    candidates = collect_candidates(parsed, diagnostics, strip_notes=respell)
    located = locate(text, candidates, respell=respell)
    for key, hits in located.hits_by_key.items():
        if hits > MANY_HITS:
            diagnostics.many_hit_keys[key] += 1
    rendered = render(text, [promote(slot) for slot in located.slots] if promotes else located.slots)
    ordered = sorted(located.unlocated, key=lambda c: (c.key, c.value))
    view = text.translate(MATCH_FOLD)
    template_row = TemplateRow(
        source=SOURCE_PRIVASIS,
        source_id=parsed.source_id,
        row_idx=row_idx,
        language=PRIVASIS_LANGUAGE,
        script=PRIVASIS_SCRIPT,
        template=rendered.template,
        spans=rendered.spans,
        kept_pii=rendered.kept_pii,
        unlocated=tuple({"key": c.key, "type": c.type or "", "value": c.value} for c in ordered),
        possible_leak=any(_is_leak(c, view) for c in ordered),
    )
    return template_row, diagnostics
