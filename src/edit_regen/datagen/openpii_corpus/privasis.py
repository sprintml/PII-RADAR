"""Privasis-Zero corpus rows: JSON-column decoding and the context tests the template builder locates values with."""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

MAX_AGE_CONTEXT_WINDOW = 24
DOB_CONTEXT_WINDOW = 40
DOB_CONTEXT_RE = re.compile(r"birth|dob|born|d\.o\.b", re.IGNORECASE)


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


def age_in_context(text: str, start: int) -> bool:
    window = text[max(0, start - MAX_AGE_CONTEXT_WINDOW):start].lower()
    after = text[start:start + MAX_AGE_CONTEXT_WINDOW].lower()
    return "age" in window or "aged" in window or "years old" in after or "y/o" in after


def dob_in_context(text: str, start: int) -> bool:
    return DOB_CONTEXT_RE.search(text[max(0, start - DOB_CONTEXT_WINDOW):start]) is not None
