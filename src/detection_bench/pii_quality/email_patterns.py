"""How an e-mail address is built from a person's name: the shape of the name-to-address relation.

Given and family are decided by position (first and last token), not by metadata, so a shape is
measured by the same rule whatever produced the pair.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from ..common.text import NON_ALNUM_RE as _NON_ALNUM_RE, is_ascii_foldable as is_latin, strip_marks
from . import gazetteers

# Shapes, in the order they are tried. `given.family` and `family.given` stay distinct because the
# order separates a Western from an East Asian or Hungarian rendering.
GIVEN_FAMILY = "given.family"
FAMILY_GIVEN = "family.given"
INITIAL_FAMILY = "g.family"
FAMILY_INITIAL = "family.g"
GIVEN_INITIAL = "given.f"
INITIALS = "initials"
GIVEN_ONLY = "given_only"
FAMILY_ONLY = "family_only"
TRUNCATED = "truncated"
PARTIAL = "partial"
FOREIGN_NAME = "foreign_name"
CROSS_SCRIPT = "cross_script"
OPAQUE = "opaque"

_ALPHA_RUN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

# Two-character tokens (`Li`, `Ng`) are admitted, but below the anchored length only at one end of
# the local part, which keeps `li` from matching the middle of `williams`.
MIN_TOKEN_LENGTH = 2
ANCHORED_TOKEN_LENGTH = 3
# Shorter alphabetic runs (`sal`, `kim`) are meaningless as gazetteer evidence.
MIN_FOREIGN_RUN = 4
# A prefix shorter than this is not a recognisable truncation of anything.
MIN_TRUNCATION = 3
# Longest initial abbreviation accepted beside a family name: `l` in `lzhu`, `ld` in `ldzhu`.
MAX_INITIAL_RUN = 2

# Particles bind to the family name that follows them, so `Van Rembrandt` is one family token.
NAME_PARTICLES = frozenset(
    {
        "van", "von", "der", "den", "de", "del", "della", "di", "da", "do", "dos", "das", "du",
        "le", "la", "el", "al", "bin", "ibn", "ben", "abu", "ter", "ten", "op", "aan", "aus",
        "zu", "af", "av", "st", "mac", "mc", "o", "ap", "vander", "vanden",
    }
)

# One canonical romanization per letter; ambiguous spellings fall through to CROSS_SCRIPT.
_ROMAN_BY_CHAR = {
    **{c: r for c, r in zip("абвгдезийклмнопрстуфцы", "abvgdezijklmnoprstufcy")},
    "ё": "e", "ж": "zh", "х": "kh", "ч": "ch", "ш": "sh", "щ": "shch", "ъ": "", "ь": "",
    "э": "e", "ю": "yu", "я": "ya", "і": "i", "ї": "yi", "є": "ye", "ґ": "g", "ђ": "dj",
    "ј": "j", "љ": "lj", "њ": "nj", "ћ": "c", "џ": "dz",
    **{c: r for c, r in zip("αβγδεζηικλμνξοπρστυω", "avgdeziiklmnxoprstyo")},
    "θ": "th", "σ": "s", "ς": "s", "φ": "f", "χ": "ch", "ψ": "ps",
}


def romanize(text: str) -> str:
    """A best-effort Latin spelling of a Cyrillic or Greek string, or the text unchanged."""
    return "".join(_ROMAN_BY_CHAR.get(c, c) for c in text)


def fold(text: str) -> str:
    """Casefolded, accent-stripped, alphanumeric-only -- the form tokens are compared in."""
    return _NON_ALNUM_RE.sub("", strip_marks(text, ascii_fold=True))


def name_tokens(name: str) -> tuple[str, ...]:
    """The name's words, folded, in source order, with particles bound to the token that follows."""
    words = [w for w in gazetteers.fold(name).split() if w]
    bound: list[str] = []
    pending: list[str] = []
    for word in words:
        pending.append(word)
        if word not in NAME_PARTICLES:
            bound.append("".join(pending))
            pending = []
    if pending:
        bound.append("".join(pending))
    return tuple(t for t in bound if len(t) >= MIN_TOKEN_LENGTH)


def _find_free(haystack: str, needle: str, used: list[bool]) -> int | None:
    """First occurrence of `needle` not overlapping an already-claimed span."""
    start = haystack.find(needle)
    while start != -1:
        if not any(used[start : start + len(needle)]):
            return start
        start = haystack.find(needle, start + 1)
    return None


def _align(local: str, tokens: Sequence[str]) -> tuple[dict[int, int], list[bool]]:
    """Claim each name token's span in the folded local part.

    Longest token first: aligning `li` before `liying` would consume the `li` inside it.
    """
    used = [False] * len(local)
    position_by_index: dict[int, int] = {}
    for index in sorted(range(len(tokens)), key=lambda i: -len(tokens[i])):
        token = tokens[index]
        start = _find_free(local, token, used)
        if start is None:
            continue
        if len(token) < ANCHORED_TOKEN_LENGTH and start != 0 and start + len(token) != len(local):
            continue
        position_by_index[index] = start
        for offset in range(start, start + len(token)):
            used[offset] = True
    return position_by_index, used


def _initial_beside(local: str, used: Sequence[bool], span_start: int, span_end: int, initial: str) -> str | None:
    """Which side of a claimed span an initial abbreviation sits on: "before", "after", or None.

    A run of up to `MAX_INITIAL_RUN` letters rather than one (`ldzhu`, `jrsmith`), whose leading
    letter must still be the given name's own initial.
    """
    for size in range(1, MAX_INITIAL_RUN + 1):
        start = span_start - size
        if start == 0 and not any(used[start:span_start]) and local[start] == initial:
            return "before"
        end = span_end + size
        if end <= len(local) and not any(used[span_end:end]) and local[span_end] == initial:
            return "after"
    return None


def _truncation(local: str, tokens: Sequence[str]) -> bool:
    """Whether the local part opens with a recognisable prefix of one of the name's tokens."""
    return any(
        len(token) > MIN_TRUNCATION and local.startswith(token[:length])
        for token in tokens
        for length in range(MIN_TRUNCATION, len(token))
    )


def _names_someone_else(local: str) -> bool:
    """Whether the local part spells a real personal name that is not on this record."""
    for run in _ALPHA_RUN_RE.findall(local.casefold()):
        # The run is tested whole and with a leading initial stripped (`pstewart`).
        for candidate in (run, run[1:]):
            if len(candidate) < MIN_FOREIGN_RUN:
                continue
            if gazetteers.contains(gazetteers.GIVEN_NAMES, candidate) or gazetteers.contains(
                gazetteers.FAMILY_NAMES, candidate
            ):
                return True
    return False


def classify_shape(name: str, address: str) -> str:
    """Which name parts the address's local part carries, and in what order."""
    tokens = name_tokens(name)
    raw_local = address.rpartition("@")[0] or address
    local = fold(raw_local)
    if not tokens or not local:
        return OPAQUE
    positions, used = _align(local, tokens)
    cross_script = False
    if not positions and not is_latin(name) and is_latin(raw_local):
        romanized = name_tokens(romanize(gazetteers.fold(name)))
        retry_positions, retry_used = _align(local, romanized) if romanized else ({}, used)
        if retry_positions:
            tokens, positions, used = romanized, retry_positions, retry_used
        else:
            cross_script = True

    given, family = tokens[0], tokens[-1]
    given_at = positions.get(0)
    family_at = positions.get(len(tokens) - 1)
    single_token = len(tokens) == 1

    if given_at is not None and family_at is not None and not single_token:
        return GIVEN_FAMILY if given_at < family_at else FAMILY_GIVEN
    if family_at is not None and not single_token:
        side = _initial_beside(local, used, family_at, family_at + len(family), given[0])
        if side is not None:
            return INITIAL_FAMILY if side == "before" else FAMILY_INITIAL
        return FAMILY_ONLY
    if given_at is not None:
        if not single_token and _initial_beside(local, used, given_at, given_at + len(given), family[0]):
            return GIVEN_INITIAL
        return FAMILY_ONLY if single_token else GIVEN_ONLY

    initials = "".join(token[0] for token in tokens)
    if len(initials) > 1 and local.startswith(initials) and len(local.rstrip("0123456789")) == len(initials):
        return INITIALS
    if any(index in positions for index in range(1, len(tokens) - 1)):
        return PARTIAL
    if _truncation(local, tokens):
        return TRUNCATED
    if cross_script:
        # Alignment could not have succeeded, so FOREIGN_NAME or OPAQUE would judge the method.
        return CROSS_SCRIPT
    if _names_someone_else(raw_local):
        return FOREIGN_NAME
    return OPAQUE
