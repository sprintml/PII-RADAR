"""Check that a newer template build differs from an older one only in the ways its version allows.

Both builds read the same input with the same shard layout, so rows pair up in order, and both templates of a pair
must expand back to one text.

**v1 -> v2.**
- The source id, `unlocated` and `possible_leak` must match.
- Every v1 placeholder must reappear at the same source offsets with the same type.
- A v1 kept value of a promoted label must become a placeholder of its v2 type there; every other kept value must stay
  kept.
- Privasis organizations may turn into either EMPLOYER or ORGANIZATION, because v1 did not store the key; the v2 key
  must agree with the employer rule.

**v2 -> v3.**
- Every v2 placeholder must reappear unchanged, except for three phone repairs, which are tallied:
  - a slot widened over the `+CC` written just before it (`+52 1 <PHONE>`);
  - a slot trimmed to the number inside it, the cut-off text a note, a label or other words
    (`<PHONE> (central line) – reference …`, `Work: <PHONE>`);
  - a slot that was a fragment of a phone value's note, split at a comma inside it (`Mon-Fri)`, `07-09-2023)`):
    v2 placeholders with a letter, an unbalanced bracket or fewer than `MIN_PHONE_DIGITS` digits may disappear.
- Every kept value must stay kept. `unlocated` may only shrink outside PHONE and `possible_leak` only clear; PHONE
  entries may change, because v3 cuts the notes off phone values before searching them.
- A new placeholder must be of a respelled number type, or overlap text a phone repair freed (a name or date inside
  a note). A respelled one is tallied as a respelling when its `value_id` equals the id of a placeholder v2 already
  had, else as a value v2 never masked; a freed one is tallied by type.

Run it with `python -m src.edit_regen.datagen.commands.compare_template_versions`.
"""

from __future__ import annotations

import itertools
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .dataset import iter_rows
from .openpii import SOURCE_OPENPII
from .privasis_candidates import MIN_PHONE_DIGITS
from .types import (
    EMPLOYER,
    KEPT_ORGANIZATION,
    ORGANIZATION,
    PHONE,
    PROMOTED_TYPE_BY_KEPT_LABEL,
    RESPELLED_PLACEHOLDER_TYPES,
    TYPE_BY_OPENPII_LABEL,
    is_employer_key,
    placeholder,
)
from .value_ids import VALUE_ID_FIELD

MAX_EXAMPLES = 10

Located = tuple[int, int, str]
CALLING_CODE_RE = re.compile(r"\+\d[\d .\-]*")
# A cut tail holds something other than digits and number separators.
_NOT_NUMBER_RE = re.compile(r"[^\d\s.\-/+]")
_LETTER_RE = re.compile(r"[^\W\d_]")


def allowed_types(source: str, label: str) -> frozenset[str]:
    """The v2 placeholder types a v1 kept label may become; empty when the label must stay kept."""
    if source == SOURCE_OPENPII:
        type_name = TYPE_BY_OPENPII_LABEL.get(label)
        return frozenset({type_name}) if type_name else frozenset()
    type_name = PROMOTED_TYPE_BY_KEPT_LABEL.get(label)
    if type_name is None:
        return frozenset()
    return frozenset({EMPLOYER, ORGANIZATION}) if label == KEPT_ORGANIZATION else frozenset({type_name})


def source_view(
    row: Mapping[str, object],
) -> tuple[str, list[Located], list[Located], dict[Located, str], dict[Located, int]]:
    """The source text, placeholders and kept values of a row on source offsets, each placeholder's key, and each
    placeholder's `value_id` (v3 rows only)."""
    template = str(row["template"])
    items = [("span", item) for item in row["spans"]] + [("kept", item) for item in row["kept_pii"]]
    items.sort(key=lambda pair: pair[1]["start"])
    pieces: list[str] = []
    masked: list[Located] = []
    kept: list[Located] = []
    key_by_span: dict[Located, str] = {}
    value_id_by_span: dict[Located, int] = {}
    cursor = 0
    length = 0
    for kind, item in items:
        start, end = int(item["start"]), int(item["end"])
        pieces.append(template[cursor:start])
        length += start - cursor
        value = str(item["value"])
        located = (length, length + len(value), str(item["type"] if kind == "span" else item["label"]))
        if kind == "span":
            if template[start:end] != placeholder(str(item["type"])):
                raise ValueError(f"row {row['source_id']}: span {item} is not a placeholder")
            masked.append(located)
            key_by_span[located] = str(item["source_label"])
            if VALUE_ID_FIELD in item:
                value_id_by_span[located] = int(item[VALUE_ID_FIELD])
        else:
            kept.append(located)
        pieces.append(value)
        length += len(value)
        cursor = end
    pieces.append(template[cursor:])
    return "".join(pieces), masked, kept, key_by_span, value_id_by_span


def compare_rows(source: str, old: Mapping[str, object], new: Mapping[str, object], counts: Counter[str]) -> list[str]:
    """Problems with one pair of rows; tallies promoted values by v2 type into `counts`."""
    if old["source_id"] != new["source_id"]:
        return [f"row order differs: {old['source_id']} vs {new['source_id']}"]
    problems = []
    if old["possible_leak"] != new["possible_leak"] or old["unlocated"] != new["unlocated"]:
        problems.append(f"{new['source_id']}: possible_leak or unlocated changed")
    old_text, old_masked, old_kept, _, _ = source_view(old)
    new_text, new_masked, new_kept, key_by_span, _ = source_view(new)
    if old_text != new_text:
        return [*problems, f"{new['source_id']}: the two templates expand to different texts"]
    new_type_at = {(start, end): type_name for start, end, type_name in new_masked}
    for start, end, type_name in old_masked:
        if new_type_at.pop((start, end), None) != type_name:
            problems.append(f"{new['source_id']}: v1 placeholder {type_name} at {start}:{end} changed")
    still_kept = set(new_kept)
    for start, end, label in old_kept:
        allowed = allowed_types(source, label)
        if not allowed:
            if (start, end, label) not in still_kept:
                problems.append(f"{new['source_id']}: kept {label} at {start}:{end} is no longer kept")
            continue
        type_name = new_type_at.pop((start, end), None)
        if type_name not in allowed:
            problems.append(f"{new['source_id']}: kept {label} at {start}:{end} became {type_name}")
            continue
        counts[type_name] += 1
        if label == KEPT_ORGANIZATION and source != SOURCE_OPENPII:
            if (type_name == EMPLOYER) != is_employer_key(key_by_span[(start, end, type_name)]):
                problems.append(f"{new['source_id']}: {type_name} under key {key_by_span[(start, end, type_name)]!r}")
    problems.extend(f"{new['source_id']}: new placeholder {t} at {s}:{e}" for (s, e), t in new_type_at.items())
    return problems


def _unlocated_set(row: Mapping[str, object], *, phone: bool) -> set[tuple[tuple[str, object], ...]]:
    """The row's unlocated entries of type PHONE (`phone`) or of every other type."""
    return {tuple(sorted(dict(entry).items())) for entry in row["unlocated"]  # type: ignore[attr-defined]
            if (dict(entry)["type"] == PHONE) == phone}


def _repaired_phone(old_text: str, start: int, end: int, free: Mapping[tuple[int, int], str]) -> tuple[str, tuple[int, int]] | None:
    """The v3 phone slot a v2 phone slot became: widened over the `+CC` before it, or trimmed to the number inside."""
    for (new_start, new_end), type_name in free.items():
        if type_name != PHONE:
            continue
        if new_end == end and new_start < start and CALLING_CODE_RE.fullmatch(old_text[new_start:start]):
            return "phone_calling_code", (new_start, new_end)
        trimmed = old_text[start:new_start] + old_text[new_end:end]
        if start <= new_start and new_end <= end and trimmed and _NOT_NUMBER_RE.search(trimmed):
            return "phone_trim", (new_start, new_end)
    return None


def _phone_fragment(value: str) -> bool:
    """A v2 phone slot that held a piece of a note rather than a number."""
    unbalanced = value.count("(") != value.count(")")
    return bool(_LETTER_RE.search(value)) or unbalanced or sum(char.isdigit() for char in value) < MIN_PHONE_DIGITS


def compare_rows_v3(old: Mapping[str, object], new: Mapping[str, object], counts: Counter[str]) -> list[str]:
    """Problems with one v2 / v3 pair of rows; tallies the allowed differences into `counts`."""
    if old["source_id"] != new["source_id"]:
        return [f"row order differs: {old['source_id']} vs {new['source_id']}"]
    problems = []
    old_unlocated, new_unlocated = _unlocated_set(old, phone=False), _unlocated_set(new, phone=False)
    if not new_unlocated <= old_unlocated or (new["possible_leak"] and not old["possible_leak"]):
        problems.append(f"{new['source_id']}: unlocated grew or possible_leak was raised")
    old_phones, new_phones = _unlocated_set(old, phone=True), _unlocated_set(new, phone=True)
    counts["rows_fewer_unlocated"] += int(new_unlocated | new_phones < old_unlocated | old_phones)
    counts["rows_phone_unlocated_changed"] += int(new_phones != old_phones)
    old_text, old_masked, old_kept, _, _ = source_view(old)
    new_text, new_masked, new_kept, _, value_id_by_span = source_view(new)
    if old_text != new_text:
        return [*problems, f"{new['source_id']}: the two templates expand to different texts"]
    free = {(start, end): type_name for start, end, type_name in new_masked}
    kept_ids: set[int] = set()
    freed: list[tuple[int, int]] = []
    for start, end, type_name in old_masked:
        if free.get((start, end)) == type_name:
            matched = (start, end)
        else:
            repaired = _repaired_phone(old_text, start, end, free) if type_name == PHONE else None
            if repaired is None:
                if type_name == PHONE and _phone_fragment(old_text[start:end]):
                    counts["phone_fragment"] += 1
                    freed.append((start, end))
                    continue
                problems.append(f"{new['source_id']}: v2 placeholder {type_name} at {start}:{end} changed")
                continue
            reason, matched = repaired
            counts[reason] += 1
            if reason == "phone_trim":
                freed.extend([(start, matched[0]), (matched[1], end)])
        type_name = free.pop(matched)
        kept_ids.add(value_id_by_span[(*matched, type_name)])
    still_kept = set(new_kept)
    problems.extend(f"{new['source_id']}: kept {label} at {start}:{end} is no longer kept"
                    for start, end, label in old_kept if (start, end, label) not in still_kept)
    for (start, end), type_name in free.items():
        if type_name in RESPELLED_PLACEHOLDER_TYPES:
            kind = "respelling" if value_id_by_span[(start, end, type_name)] in kept_ids else "new_value"
            counts[f"{kind}:{type_name}"] += 1
        elif any(start < freed_end and freed_start < end for freed_start, freed_end in freed):
            counts[f"freed:{type_name}"] += 1
        else:
            problems.append(f"{new['source_id']}: new placeholder {type_name} at {start}:{end}")
    return problems


@dataclass
class Comparison:
    """Row pairs walked, the allowed differences tallied, every problem counted and the first `MAX_EXAMPLES` kept."""

    n_rows: int = 0
    n_problems: int = 0
    counts: Counter[str] = field(default_factory=Counter)
    problems: list[str] = field(default_factory=list)


def compare_builds(source: str, old_paths: Sequence[Path], new_paths: Sequence[Path], *, v3: bool) -> Comparison:
    """Walk both builds in lockstep under the v2 -> v3 rules (`v3`) or the v1 -> v2 ones."""
    result = Comparison()
    new_rows = itertools.chain.from_iterable(map(iter_rows, new_paths))
    for old in itertools.chain.from_iterable(map(iter_rows, old_paths)):
        new = next(new_rows, None)
        if new is None:
            result.problems.append("the new build has fewer rows")
            result.n_problems += 1
            break
        result.n_rows += 1
        found = compare_rows_v3(old, new, result.counts) if v3 else compare_rows(source, old, new, result.counts)
        result.n_problems += len(found)
        result.problems.extend(found[: max(0, MAX_EXAMPLES - len(result.problems))])
    if next(new_rows, None) is not None:
        result.problems.append("the new build has more rows")
        result.n_problems += 1
    return result
