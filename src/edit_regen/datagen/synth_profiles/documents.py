"""Passport and driving-license numbers, which no public checksum covers.

Where `pii_quality` documents a country's format as a regular expression, a value is sampled from
that expression itself, so the generator and the format check cannot disagree; elsewhere the value
only has a plausible international shape and its provenance says so.
"""

from __future__ import annotations

import re

import numpy as np

from ..pii_quality.checks.identifiers import DRIVER_LICENSE_PATTERN_BY_REGION, PASSPORT_PATTERN_BY_REGION
from .constants import DIGITS, UPPER
from .identifiers import MAX_BODY_ATTEMPTS, is_identifier_shaped
from .rng import random_string

# ICAO 9303 machine-readable passport numbers: 6-9 alphanumeric characters.
ICAO_LENGTHS = (9, 8, 7)
# The shape-only driving-license fallback: one letter, then this many digits.
LICENSE_FALLBACK_DIGITS = 9


def passport_for(region: str, rng: np.random.Generator) -> tuple[str, str]:
    """A passport number and its provenance: the national pattern where documented, else ICAO 9303 shape."""
    found = _from_pattern(PASSPORT_PATTERN_BY_REGION.get(region), region, rng)
    if found is not None:
        return found
    length = ICAO_LENGTHS[int(rng.integers(0, len(ICAO_LENGTHS)))]
    letters = random_string(rng, UPPER, 2)
    digits = random_string(rng, DIGITS, length - 2)
    return f"{letters}{digits}", "icao_shape_only"


def driver_license_for(region: str, rng: np.random.Generator) -> tuple[str, str]:
    """A driving-license number and its provenance; documented formats are matched exactly, separators included."""
    found = _from_pattern(DRIVER_LICENSE_PATTERN_BY_REGION.get(region), region, rng)
    if found is not None:
        return found
    digits = random_string(rng, DIGITS, LICENSE_FALLBACK_DIGITS)
    letter = UPPER[int(rng.integers(0, len(UPPER)))]
    return f"{letter}{digits}", "format_only:no_pattern"


def _from_pattern(pattern: re.Pattern[str] | None, region: str, rng: np.random.Generator) -> tuple[str, str] | None:
    """A value sampled from the country's documented pattern, or None when it has none or no sample fits."""
    if pattern is None:
        return None
    for _ in range(MAX_BODY_ATTEMPTS):
        value = _sample_pattern(pattern.pattern, rng)
        if value and pattern.fullmatch(value) and is_identifier_shaped(value):
            return value, f"pattern:{region}"
    return None


def _sample_pattern(pattern_source: str, rng: np.random.Generator) -> str | None:
    """Expand a small regex vocabulary into a matching string, or None for an unsupported construct.

    Handles literals, `\\d`, `[...]`, `{n}` / `{m,n}`, `?` and non-capturing alternation. Optionals
    are emitted on a coin flip and `{m,n}` draws a count, so a country's population is not one shape.
    """
    out: list[str] = []
    index = 0
    source = pattern_source
    while index < len(source):
        char = source[index]
        if char == "(":
            close = _matching_paren(source, index)
            if close == -1:
                return None
            body = source[index + 1 : close]
            if body.startswith("?:"):
                body = body[2:]
            optional = close + 1 < len(source) and source[close + 1] == "?"
            index = close + 2 if optional else close + 1
            if optional and int(rng.integers(0, 2)) == 0:
                continue
            branches = _split_alternation(body)
            chosen = branches[int(rng.integers(0, len(branches)))]
            expanded = _sample_pattern(chosen, rng)
            if expanded is None:
                return None
            out.append(expanded)
            continue
        if char == "\\" and index + 1 < len(source) and source[index + 1] == "d":
            atom, index = DIGITS, index + 2
        elif char == "[":
            close = source.find("]", index)
            if close == -1:
                return None
            atom, index = _expand_class(source[index + 1 : close]), close + 1
            if not atom:
                return None
        elif char.isalnum() or char in " -/":
            atom, index = char, index + 1
        else:
            return None
        repeat = 1
        if index < len(source) and source[index] == "{":
            close = source.find("}", index)
            if close == -1:
                return None
            spec = source[index + 1 : close]
            if "," in spec:
                low, high = (int(part) for part in spec.split(",", 1))
                repeat = int(rng.integers(low, high + 1))
            else:
                repeat = int(spec)
            index = close + 1
        elif index < len(source) and source[index] == "?":
            repeat, index = int(rng.integers(0, 2)), index + 1
        for _ in range(repeat):
            out.append(atom if len(atom) == 1 else atom[int(rng.integers(0, len(atom)))])
    return "".join(out)


def _matching_paren(source: str, start: int) -> int:
    """Index of the `)` closing the group opened at `start`, or -1."""
    depth = 0
    for index in range(start, len(source)):
        if source[index] == "(":
            depth += 1
        elif source[index] == ")":
            depth -= 1
            if depth == 0:
                return index
    return -1


def _split_alternation(body: str) -> list[str]:
    """Top-level `|` branches, ignoring pipes inside nested groups or character classes."""
    branches: list[str] = []
    depth = 0
    in_class = False
    current: list[str] = []
    for char in body:
        if char == "[" and not in_class:
            in_class = True
        elif char == "]" and in_class:
            in_class = False
        elif char == "(" and not in_class:
            depth += 1
        elif char == ")" and not in_class:
            depth -= 1
        elif char == "|" and depth == 0 and not in_class:
            branches.append("".join(current))
            current = []
            continue
        current.append(char)
    branches.append("".join(current))
    return branches


def _expand_class(body: str) -> str:
    """Characters a bracket class matches; `^` negation is not supported and yields ''."""
    if body.startswith("^"):
        return ""
    chars: list[str] = []
    index = 0
    while index < len(body):
        if index + 2 < len(body) and body[index + 1] == "-":
            chars.extend(chr(code) for code in range(ord(body[index]), ord(body[index + 2]) + 1))
            index += 3
        else:
            chars.append(body[index])
            index += 1
    return "".join(chars)
