"""How an email address is built from a person's name, compared against a real-world reference.

A taxonomy for the name-to-address relation plus a divergence against the distribution measured
from real, self-published pairs. Nothing here ever produces a span status: an unusual shape is not
a defect in any one address, so it is reported as a share, never as a per-span verdict. Given and
family are decided by position (first and last token), not by metadata, on both sides of the
comparison, so a shape is measured by the identical rule in the reference and in the corpora.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import tldextract

from ..common.text import ASCII_FOLD_BY_CHAR, NON_ALNUM_RE as _NON_ALNUM_RE, is_ascii_foldable as is_latin, strip_marks  # noqa: F401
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

SHAPES = (
    GIVEN_FAMILY,
    FAMILY_GIVEN,
    INITIAL_FAMILY,
    FAMILY_INITIAL,
    GIVEN_INITIAL,
    INITIALS,
    GIVEN_ONLY,
    FAMILY_ONLY,
    TRUNCATED,
    PARTIAL,
    FOREIGN_NAME,
    CROSS_SCRIPT,
    OPAQUE,
)

FREEMAIL = "freemail"
ACADEMIC = "academic"
RESERVED = "reserved"
OTHER = "other"

_ALPHA_RUN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_DIGIT_RE = re.compile(r"\d")

# Two-character tokens (`Li`, `Ng`) are admitted, but below the anchored length only at one end of
# the local part, which keeps `li` from matching the middle of `williams`.
MIN_TOKEN_LENGTH = 2
ANCHORED_TOKEN_LENGTH = 3
# Shorter alphabetic runs (`sal`, `kim`) are meaningless as gazetteer evidence.
MIN_FOREIGN_RUN = 4
# A prefix shorter than this is not a recognizable truncation of anything.
MIN_TRUNCATION = 3
# Longest initial abbreviation accepted beside a family name: `l` in `lzhu`, `ld` in `ldzhu`.
MAX_INITIAL_RUN = 2

SEPARATOR_BY_CHAR = {".": "dot", "_": "underscore", "-": "hyphen"}

# Matched on the registrable label alone, so `hotmail.co.uk` and `hotmail.fr` share one entry.
FREEMAIL_LABELS = frozenset(
    {
        "gmail", "googlemail", "yahoo", "ymail", "rocketmail", "hotmail", "outlook", "live", "msn",
        "aol", "icloud", "me", "mac", "protonmail", "proton", "tutanota", "tuta", "gmx", "web",
        "mail", "email", "inbox", "fastmail", "hushmail", "zoho", "yandex", "rambler", "list",
        "bk", "ya", "ukr", "meta", "abv", "seznam", "centrum", "azet", "freemail", "citromail",
        "wp", "o2", "onet", "interia", "gazeta", "poczta", "libero", "virgilio", "alice", "tiscali",
        "orange", "wanadoo", "free", "laposte", "sfr", "bbox", "neuf", "bol", "uol", "terra",
        "globo", "ig", "t-online", "freenet", "arcor", "gmx-topmail", "bluewin", "sunrise",
        "telenet", "skynet", "ziggo", "hetnet", "kpnmail", "planet", "chello", "btinternet", "sky",
        "virginmedia", "ntlworld", "talktalk", "blueyonder", "comcast", "verizon", "att",
        "sbcglobal", "cox", "charter", "bellsouth", "earthlink", "juno", "163", "126", "qq", "sina",
        "sohu", "foxmail", "aliyun", "21cn", "naver", "daum", "hanmail", "nate", "rediffmail",
        "sify", "in", "docomo", "ezweb", "softbank", "nifty", "biglobe", "so-net", "excite",
        "goo", "mailfence", "posteo", "runbox", "disroot", "riseup", "pm", "hey", "gmx2",
    }
)

# Public suffixes that mark an academic address, separated out because PubMed is mostly academic.
_ACADEMIC_PREFIXES = ("edu.", "ac.")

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


@dataclass(frozen=True)
class Decoration:
    """How the local part is punctuated and padded, independent of which name parts it carries."""

    separator: str = "none"
    digits: str = "none"
    extra_alpha: bool = False

    def key(self) -> str:
        return f"sep={self.separator}|digits={self.digits}|extra={int(self.extra_alpha)}"

    @classmethod
    def from_key(cls, key: str) -> "Decoration":
        """Parse `sep=dot|digits=3-4|extra=1`, the form `key` writes."""
        fields = dict(part.split("=", 1) for part in key.split("|"))
        return cls(
            separator=fields.get("separator") or fields.get("sep", "none"),
            digits=fields.get("digits", "none"),
            extra_alpha=fields.get("extra", "0") == "1",
        )


@dataclass(frozen=True)
class Pattern:
    """The full classification of one (name, address) pair."""

    shape: str
    decoration: Decoration
    domain_class: str

    def cell(self, region: str) -> str:
        """The reference-table key this pair contributes to."""
        return f"{region}|{self.domain_class}|{self.shape}"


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


def local_part(address: str) -> str:
    """The raw local part, before folding, so separators and digits stay visible."""
    return address.rpartition("@")[0] or address


def domain_of(address: str) -> str:
    return address.rpartition("@")[2].strip().rstrip(".").lower()


_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)


def classify_domain(address: str) -> str:
    """Which population of addresses this one belongs to."""
    from .checks.contact import RESERVED_EMAIL_DOMAINS

    domain = domain_of(address)
    if not domain:
        return OTHER
    if domain in RESERVED_EMAIL_DOMAINS:
        return RESERVED
    extracted = _EXTRACT(domain)
    suffix = extracted.suffix
    if suffix == "edu" or suffix.startswith(_ACADEMIC_PREFIXES) or ".edu." in f".{suffix}.":
        return ACADEMIC
    if extracted.domain in FREEMAIL_LABELS:
        return FREEMAIL
    return OTHER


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
    """Whether the local part opens with a recognizable prefix of one of the name's tokens."""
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


@dataclass(frozen=True)
class _Alignment:
    """One pass of token matching, shared by every axis so the work is done once."""

    tokens: tuple[str, ...]
    raw_local: str
    local: str
    positions: Mapping[int, int]
    used: tuple[bool, ...]
    cross_script: bool


def _analyze(name: str, address: str) -> _Alignment:
    tokens = name_tokens(name)
    raw_local = local_part(address)
    local = fold(raw_local)
    positions: dict[int, int] = {}
    used = [False] * len(local)
    cross_script = False
    if tokens and local:
        positions, used = _align(local, tokens)
        if not positions and not is_latin(name) and is_latin(raw_local):
            romanized = name_tokens(romanize(gazetteers.fold(name)))
            retry_positions, retry_used = _align(local, romanized) if romanized else ({}, used)
            if retry_positions:
                tokens, positions, used = romanized, retry_positions, retry_used
            else:
                cross_script = True
    return _Alignment(tokens, raw_local, local, positions, tuple(used), cross_script)


def _shape(alignment: _Alignment) -> str:
    """Which name parts the address's local part carries, and in what order."""
    tokens, local, positions = alignment.tokens, alignment.local, alignment.positions
    used = list(alignment.used)
    if not tokens or not local:
        return OPAQUE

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
    if alignment.cross_script:
        # Alignment could not have succeeded, so FOREIGN_NAME or OPAQUE would judge the method.
        return CROSS_SCRIPT
    if _names_someone_else(alignment.raw_local):
        return FOREIGN_NAME
    return OPAQUE


def _decoration(alignment: _Alignment) -> Decoration:
    """Punctuation, digit padding, and whether anything in the local part is left unexplained."""
    raw_local = alignment.raw_local
    separators = {SEPARATOR_BY_CHAR[c] for c in raw_local if c in SEPARATOR_BY_CHAR}
    if not separators:
        separator = "none"
    elif len(separators) == 1:
        separator = next(iter(separators))
    else:
        separator = "mixed"

    n_digits = len(_DIGIT_RE.findall(raw_local))
    if n_digits == 0:
        digits = "none"
    elif n_digits <= 2:
        digits = "1-2"
    elif n_digits <= 4:
        # Four digits next to a name is usually a birth year, counted apart from a uniquifier.
        digits = "3-4"
    else:
        digits = "5+"

    leftover = "".join(
        c for c, claimed in zip(alignment.local, alignment.used) if not claimed and not c.isdigit()
    )
    extra = bool(alignment.positions) and len(leftover) > 1
    return Decoration(separator=separator, digits=digits, extra_alpha=extra)


def classify(name: str, address: str) -> Pattern:
    """The full classification of one pair."""
    alignment = _analyze(name, address)
    return Pattern(
        shape=_shape(alignment),
        decoration=_decoration(alignment),
        domain_class=classify_domain(address),
    )


def classify_shape(name: str, address: str) -> str:
    return _shape(_analyze(name, address))


def classify_decoration(name: str, address: str) -> Decoration:
    return _decoration(_analyze(name, address))


def jensen_shannon(left: Mapping[str, float], right: Mapping[str, float]) -> float:
    """Jensen-Shannon divergence in bits, bounded by 1.0 and finite when the supports differ."""
    left_total = sum(left.values())
    right_total = sum(right.values())
    if left_total <= 0 or right_total <= 0:
        return float("nan")
    keys = set(left) | set(right)
    divergence = 0.0
    for key in keys:
        p = left.get(key, 0.0) / left_total
        q = right.get(key, 0.0) / right_total
        mean = (p + q) / 2
        if p > 0:
            divergence += 0.5 * p * math.log2(p / mean)
        if q > 0:
            divergence += 0.5 * q * math.log2(q / mean)
    return max(0.0, divergence)


def support_coverage(observed: Mapping[str, float], reference: Mapping[str, float], *, floor: float = 0.01) -> float:
    """Share of the reference's shapes at or above `floor` that the observed distribution ever produces."""
    total = sum(reference.values())
    if total <= 0:
        return float("nan")
    meaningful = [k for k, v in reference.items() if v / total >= floor]
    if not meaningful:
        return float("nan")
    return sum(1 for k in meaningful if observed.get(k, 0)) / len(meaningful)


REFERENCE_NAME = "email_patterns.json"


def reference_path() -> Path:
    """Resolved on each call, so a test or a changed environment can redirect it."""
    return gazetteers.REFERENCE_DIR / REFERENCE_NAME


@lru_cache(maxsize=1)
def load_reference() -> Mapping[str, object] | None:
    """The measured real-world table, or None when it has not been built."""
    path = reference_path()
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def slice_shapes(counts: Mapping[str, int], region: str | None, domain_class: str | None) -> dict[str, float]:
    """Collapse a `region|domain_class|shape` table to a shape distribution; `None` pools over that axis."""
    shapes: dict[str, float] = {}
    for key, count in counts.items():
        key_region, _, rest = key.partition("|")
        key_class, _, key_shape = rest.partition("|")
        if region is not None and key_region != region:
            continue
        if domain_class is not None and key_class != domain_class:
            continue
        shapes[key_shape] = shapes.get(key_shape, 0.0) + count
    return shapes
