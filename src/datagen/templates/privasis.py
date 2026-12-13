"""Privasis-Zero rows -> template rows: attribute values located by search, every row exported.

The corpus carries no offsets, so each classified attribute value (`privasis_candidates`) is searched in the
normalized record text. Unlike `openpii_corpus.privasis.templatize` nothing is rejected: what cannot be found is
reported in `unlocated`, and the row is flagged as a possible leak only when the miss is of a kind that can hide behind
a respelling (an id, phone, address, e-mail or birthdate; not a name that is simply absent). Attribute values are LLM
output with systematic quirks the matching absorbs (`spellings`).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import lru_cache

from ..common.labels import ARTIFACT_PATTERNS
from ..common.text import find_all
from ..common.value_patterns import EMAIL_RE, has_artifacts, normalize_text
from ..openpii_corpus.privasis import age_in_context, dob_in_context, parse_rows
from .privasis_candidates import ATTRIBUTE_SECTIONS, OTHER_PERSONA, Candidate, Diagnostics, collect_candidates
from .render import Slot, TemplateRow, render
from .spellings import (MATCH_FOLD, ascii_view, date_variants, digit_pattern, flexible_pattern, phone_patterns,
                        respelling_hits, unclaimed)
from .types import (ADDRESS, ADDRESS_TYPE_SET, ADDRESS_TYPES, CREDIT_CARD, DATE, DATE_TYPE_SET, DOB, DRIVER_LICENSE,
                    EMAIL, FULL_NAME, GIVEN_NAME, KEPT_AGE, NAME_TYPE_SET, NATIONAL_ID, PASSPORT, PHONE,
                    RESPELLED_KEPT_LABELS, RESPELLED_TYPES, SURNAME, TAX_ID, TEMPLATE_VERSION, TEMPLATE_VERSION_V2,
                    TEMPLATE_VERSION_V3, promoted_type)

SOURCE_PRIVASIS = "privasis"
PRIVASIS_LANGUAGE = "en"
PRIVASIS_SCRIPT = "Latin"
EMAIL_SWEEP_LABEL = "email_regex"
# Values hit more often than this per row are tallied by key for review; they are still all masked.
MANY_HITS = 32
ID_TYPES = frozenset({NATIONAL_ID, PASSPORT, DRIVER_LICENSE, TAX_ID, CREDIT_CARD})
# Values that spell a name inside them; they are located before the names so `.` / `@` boundaries hold.
NAME_BEARING_TYPES = frozenset({EMAIL, ADDRESS})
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


@lru_cache(maxsize=100_000)
def _digit_bounded(value: str) -> re.Pattern[str]:
    """A date literal bounded by non-digits only, so `2022-09-08T14:27` still yields the date."""
    return re.compile(rf"(?<!\d){re.escape(value)}(?!\d)")


def _first_hits(view: str, patterns: Sequence[re.Pattern[str] | None],
                claimed: list[tuple[int, int]]) -> list[tuple[int, int]]:
    for pattern in filter(None, patterns):
        if hits := unclaimed([match.span() for match in pattern.finditer(view)], claimed):
            return hits
    return []


def _fallback_hits(view: str, plain: str, candidate: Candidate,
                   claimed: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Second-chance search for one candidate: `view` keeps diacritics, `plain` has them dropped."""
    value = candidate.value
    if candidate.type == PHONE:
        return _first_hits(view, phone_patterns(value), claimed)
    if candidate.type in ID_TYPES:
        return _first_hits(view, [flexible_pattern(value, True), digit_pattern(value)], claimed)
    if candidate.type == EMAIL:
        return _first_hits(view, [flexible_pattern(value, True)], claimed)
    if candidate.type in DATE_TYPE_SET:
        for variant in date_variants(value):
            if hits := find_all(view, variant, claimed, require_boundary=True):
                return hits
        return _first_hits(view, [digit_pattern(value)], claimed)
    if candidate.type in NAME_TYPE_SET:
        return find_all(plain, ascii_view(value), claimed, require_boundary=True)
    if candidate.type not in ADDRESS_TYPE_SET:
        return []
    folded = ascii_view(value)
    hits = _first_hits(plain, [flexible_pattern(folded, False)], claimed)
    if hits or candidate.type != ADDRESS:
        return hits
    components = [part.strip(" .") for part in _ADDRESS_SPLIT_RE.split(folded)
                  if len(part.strip(" .")) >= MIN_ADDRESS_COMPONENT and any(char.isalpha() for char in part)]
    for component in sorted(components, key=len, reverse=True):
        hits.extend(find_all(plain, component, [*claimed, *hits], require_boundary=True))
    return hits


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


def _covered(value: str, located_texts: Sequence[str]) -> bool:
    """A value masked as a whole word inside a larger masked value (a city in an address) is not missing."""
    pattern = re.compile(rf"(?<![^\W_]){re.escape(value)}(?![^\W_])")
    return any(pattern.search(located) for located in located_texts)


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

    def locate(self, candidates: Sequence[Candidate], *, respell: bool) -> list[Candidate]:
        """Find every occurrence of every candidate, claiming regions so nested values are consumed once; returns
        the masked values found nowhere.

        Search order: name-bearing values, other listed types, names (full, given, surname), each phase with its own
        fallbacks so a respelled address still wins over the city literal searched later; then kept kinds, so a
        handle spelling the subject's full name cannot shadow the name; then every e-mail address still unclaimed.
        With `respell` (v3) a final pass adds every other spelling of each number (`RESPELLED_TYPES` and the kept
        identifier labels) on regions still unclaimed, after `unlocated` is fixed, so it only ever adds slots.
        """
        name_bearing = [c for c in candidates if c.masked and c.type in NAME_BEARING_TYPES]
        other = [c for c in candidates if c.masked and c.type not in NAME_BEARING_TYPES and c.type not in NAME_TYPE_SET]
        names = [[c for c in candidates if c.type == name_type] for name_type in (FULL_NAME, GIVEN_NAME, SURNAME)]
        for phase in (name_bearing, other, *names):
            self._search_masked(_longest_first(phase))
        for candidate in _longest_first([c for c in candidates if not c.masked]):
            hits = find_all(self.view, candidate.value, self.claimed, require_boundary=True)
            if candidate.key_class.kept_label == KEPT_AGE:
                hits = [hit for hit in hits if age_in_context(self.text, hit[0])]
            self._take(candidate, hits)
        for start, end in unclaimed([match.span() for match in EMAIL_RE.finditer(self.view)], self.claimed):
            self.claimed.append((start, end))
            self.slots.append(Slot(start, end, EMAIL, EMAIL_SWEEP_LABEL, OTHER_PERSONA))
        unlocated = self._unlocated(candidates)
        if respell:
            self._respell(candidates)
        return unlocated

    def _take(self, candidate: Candidate, hits: Sequence[tuple[int, int]], type_override: str | None = None) -> None:
        """Claim `hits` as slots of `candidate`; a bare `date` hit with a birth cue becomes a DOB."""
        for start, end in hits:
            self.claimed.append((start, end))
            if candidate.masked:
                type_name = type_override or candidate.type or ""
                if type_override is None and candidate.key_class.dob_by_context and dob_in_context(self.text, start):
                    type_name = DOB
                if type_name == DOB:
                    self.birth_date_ids.add(id(candidate))
                self.slots.append(Slot(start, end, type_name, candidate.key, candidate.persona))
            else:
                self.slots.append(Slot(start, end, candidate.key_class.kept_label or "", candidate.key,
                                       candidate.persona, kept=True))
        if hits:
            self.located_ids.add(id(candidate))
            self.hits_by_key[candidate.key] += len(hits)

    def _literal_hits(self, candidate: Candidate, claimed: list[tuple[int, int]]) -> list[tuple[int, int]]:
        if candidate.type in DATE_TYPE_SET:
            return _first_hits(self.view, [_digit_bounded(candidate.value)], claimed)
        return find_all(self.view, candidate.value, claimed, require_boundary=True)

    def _search_masked(self, phase: Sequence[Candidate]) -> None:
        """Every literal of the phase, then the fallback search for the candidates still not located. A value found
        only inside regions already claimed (the same id under two keys) counts as located."""
        for candidate in phase:
            hits = self._literal_hits(candidate, self.claimed)
            self._take(candidate, hits)
            if not hits and self._literal_hits(candidate, []):
                self.located_ids.add(id(candidate))
        for candidate in [c for c in phase if id(c) not in self.located_ids]:
            hits = _fallback_hits(self.view, self.plain, candidate, self.claimed)
            self._take(candidate, hits)
            if not hits and _fallback_hits(self.view, self.plain, candidate, []):
                self.located_ids.add(id(candidate))

    def _unlocated(self, candidates: Sequence[Candidate]) -> list[Candidate]:
        """The masked attribute values found nowhere: not themselves, not through a derived name part, and not as
        a whole word inside a masked slot."""
        located_parents = {c.parent for c in candidates if id(c) in self.located_ids and c.parent}
        located_texts = [self.plain[slot.start:slot.end] for slot in self.slots if not slot.kept]
        return [c for c in candidates
                if c.masked and not c.derived and c.section in ATTRIBUTE_SECTIONS and id(c) not in self.located_ids
                and c.value not in located_parents and not _covered(ascii_view(c.value), located_texts)]

    def _respell(self, candidates: Sequence[Candidate]) -> None:
        """v3: every other spelling of each number on the regions still unclaimed, then phone slots widened over
        their calling code. Respelled are the listed number types, a bare `date` already read as a birth date (so its
        other spellings are birth dates too), and the kept identifiers rendered as placeholders."""
        def respelled(c: Candidate) -> bool:
            if c.masked:
                return c.type in RESPELLED_TYPES or id(c) in self.birth_date_ids
            return c.key_class.kept_label in RESPELLED_KEPT_LABELS

        for candidate in _longest_first([c for c in candidates if respelled(c)]):
            type_name = DOB if candidate.masked and candidate.type not in RESPELLED_TYPES else None
            search_type = type_name or candidate.type or str(candidate.key_class.kept_label)
            self._take(candidate, respelling_hits(self.view, candidate.value, search_type, self.claimed),
                       type_override=type_name)
        self.slots = _with_calling_codes(self.view, self.slots)


def templatize_privasis(row: Mapping[str, object], row_idx: int, *,
                        version: int = TEMPLATE_VERSION) -> tuple[TemplateRow, Diagnostics]:
    """One corpus row to a template row; never rejects, a JSON failure yields an unmasked flagged row.

    From v2 on, the kept labels in `PROMOTED_TYPE_BY_KEPT_LABEL` are rendered as placeholders (v1 keeps them
    verbatim); from v3 on, every spelling of a located number is masked and phone notes are cut before searching.
    """
    diagnostics = Diagnostics()
    text = normalize_text(str(row.get("record") or ""))
    diagnostics.artifact = has_artifacts(text, ARTIFACT_PATTERNS)
    parsed_rows = parse_rows([{**row, "corpus_row_idx": row_idx}])
    if not parsed_rows:
        diagnostics.parse_failed = True
        unlocated = ({"key": "<parse>", "type": "", "value": ""},)
        return TemplateRow(SOURCE_PRIVASIS, str(row.get("id", row_idx)), row_idx, PRIVASIS_LANGUAGE, PRIVASIS_SCRIPT,
                           text, unlocated=unlocated, possible_leak=True), diagnostics
    respell = version >= TEMPLATE_VERSION_V3
    candidates = collect_candidates(parsed_rows[0], diagnostics, strip_notes=respell)
    locator = _Locator(text)
    unlocated = sorted(locator.locate(candidates, respell=respell), key=lambda c: (c.key, c.value))
    diagnostics.many_hit_keys.update(key for key, hits in locator.hits_by_key.items() if hits > MANY_HITS)
    slots = [_promoted(slot) for slot in locator.slots] if version >= TEMPLATE_VERSION_V2 else locator.slots
    view = text.translate(MATCH_FOLD)
    template_row = TemplateRow(
        SOURCE_PRIVASIS, parsed_rows[0].source_id, row_idx, PRIVASIS_LANGUAGE, PRIVASIS_SCRIPT, **render(text, slots),
        unlocated=tuple({"key": c.key, "type": c.type or "", "value": c.value} for c in unlocated),
        possible_leak=any(_is_leak(c, view) for c in unlocated),
    )
    return template_row, diagnostics


def _promoted(slot: Slot) -> Slot:
    """A kept slot whose label v2 masks, as a placeholder slot under the same key; any other slot unchanged."""
    type_name = promoted_type(slot.type, slot.source_label) if slot.kept else None
    return slot if type_name is None else replace(slot, type=type_name, kept=False)


def _is_leak(candidate: Candidate, view: str) -> bool:
    """Whether an unlocated candidate could still be hiding in the text under another spelling."""
    if candidate.type == DATE:
        return any(year in view for year in _YEAR_RE.findall(candidate.value))
    return candidate.type in LEAK_TYPES
