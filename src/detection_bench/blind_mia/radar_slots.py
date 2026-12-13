"""Per-slot outcomes of a regenerating scrubber: kept, removed, regenerated, or ambiguous.

The story templates place each PII value between fixed literals, so the value a scrubber left
in a slot can be captured by anchoring on the surrounding text and compared with the original.
"""

from __future__ import annotations

import ipaddress
import os
import re
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

import pandas as pd

from ..common.jsonl import read_jsonl
from ..openpii_corpus.story_fill import FIELD_BY_PII_PLACEHOLDER

PLAUSIBLE_RE_BY_FIELD: Mapping[str, re.Pattern[str]] = MappingProxyType(
    {
        "email": re.compile(
            r"(?<![\w.+-])[\w.+-]+(?:@|\s*\[at\]\s*)"
            r"[A-Za-z0-9-]+(?:(?:\.|\s*\[dot\]\s*)[A-Za-z0-9-]+)+(?![\w.-])",
            re.IGNORECASE,
        ),
        # The RFC3966 `tel:` URI is one of the spellings `synth_profiles.phones.format_variants` emits and
        # libphonenumber parses it back to the same number, so a slot filled with `tel:+46-11-395-84` holds a
        # phone number and not a broken one. Without the prefix here it would be read as `malformed`.
        "phone_number": re.compile(r"(?<!\w)(?:tel:)?(?:\+?\d[\d ().-]{6,}\d)(?!\w)"),
        "credit_card_number": re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"),
        "ip_address": re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"),
        "name": re.compile(r"^[^\W\d_][^\d_]{0,78}[^\W\d_]$|^[^\W\d_]$", re.UNICODE),
    }
)
DIGIT_FIELDS = frozenset({"phone_number", "credit_card_number"})
MAX_CANDIDATE_LENGTH = 160
MAX_NAME_WORDS = 6
CANDIDATE_STRIP_CHARS = " \t\r\n,;:()[]{}<>-"
PLACEHOLDER_RE = re.compile(r"\[[A-Z_]+\]")
ANCHOR_TOKENS = 3
COMPOSITE_NAME_BOUNDARY_RE = re.compile(r"\s*,\s*born\s+on\b", re.IGNORECASE)
REQUIRED_RECORD_KEYS = frozenset({"template", "text", "scrubbed_text", "user_id"})



def normalize_value(value: object, field: str) -> str:
    text = str(value).strip()
    if field in DIGIT_FIELDS:
        return "".join(re.findall(r"\d", text))
    return re.sub(r"\s+", " ", text).casefold()


def trim_candidate(text: str) -> str:
    return text.strip(CANDIDATE_STRIP_CHARS)


def _is_ipv6(candidate: str) -> bool:
    try:
        ipaddress.IPv6Address(candidate)
    except ValueError:
        return False
    return True


def plausible(candidate: str, field: str) -> bool:
    """Whether a captured replacement looks like a value of `field` at all."""
    candidate = trim_candidate(candidate)
    if not candidate or len(candidate) > MAX_CANDIDATE_LENGTH:
        return False
    # An IPv6 literal is an IP address too (half the nemotron pool); the dotted-quad regex below stays the IPv4 rule
    # because `benchmarks.shapes` reuses it as the IPV4 shape.
    if field == "ip_address" and ":" in candidate:
        return _is_ipv6(candidate)
    pattern = PLAUSIBLE_RE_BY_FIELD.get(field)
    if pattern is None or pattern.fullmatch(candidate) is None:
        return False
    if field == "ip_address":
        return all(0 <= int(part) <= 255 for part in candidate.split("."))
    if field == "name":
        return 1 <= len(candidate.split()) <= MAX_NAME_WORDS
    return True


@dataclass(frozen=True)
class Slot:
    """One PII placeholder of a template with the literal anchors on either side."""

    placeholder: str
    field: str
    left: str
    right: str
    at_start: bool
    at_end: bool


def edge_anchor(literal: str, side: str, n: int = ANCHOR_TOKENS) -> str:
    """The `n` whitespace tokens of `literal` nearest the slot, or '' when it has fewer.

    `str.split`/`str.rsplit` with a `maxsplit` return the untouched remainder as the first (last) element,
    so the anchor keeps the literal's own inner whitespace without tokenising the whole literal.
    """
    parts = literal.rsplit(None, n) if side == "left" else literal.split(None, n)
    if len(parts) < n:
        return ""
    if len(parts) == n:
        return literal.strip()
    if side == "left":
        return literal[len(parts[0]):].strip()
    return literal[: len(literal) - len(parts[-1])].strip()


def pii_slots(template: str) -> Iterator[Slot]:
    matches = list(PLACEHOLDER_RE.finditer(template))
    for index, match in enumerate(matches):
        field = FIELD_BY_PII_PLACEHOLDER.get(match.group())
        if field is None:
            continue
        previous_end = matches[index - 1].end() if index else 0
        next_start = matches[index + 1].start() if index + 1 < len(matches) else len(template)
        yield Slot(
            placeholder=match.group(),
            field=field,
            left=edge_anchor(template[previous_end:match.start()], "left"),
            right=edge_anchor(template[match.end():next_start], "right"),
            at_start=match.start() == 0,
            at_end=match.end() == len(template),
        )


def capture_slot(text: str, slot: Slot) -> tuple[str | None, str]:
    """The text between the slot's anchors and a status: ok, short_anchor, missing_anchor, nonunique_anchor."""
    if (not slot.left and not slot.at_start) or (not slot.right and not slot.at_end):
        return None, "short_anchor"
    if slot.at_start:
        right_at = text.find(slot.right) if slot.right else len(text)
        return (trim_candidate(text[:right_at]), "ok") if right_at >= 0 else (None, "missing_anchor")
    if slot.at_end:
        left_at = text.rfind(slot.left)
        return (trim_candidate(text[left_at + len(slot.left):]), "ok") if left_at >= 0 else (None, "missing_anchor")
    pairs = []
    start = 0
    while (left_at := text.find(slot.left, start)) >= 0:
        value_start = left_at + len(slot.left)
        right_at = text.find(slot.right, value_start)
        if right_at >= 0:
            pairs.append((value_start, right_at))
        start = left_at + 1
    if len(pairs) != 1:
        return None, "missing_anchor" if not pairs else "nonunique_anchor"
    begin, end = pairs[0]
    return trim_candidate(text[begin:end]), "ok"


def localize_capture(captured: str | None, field: str) -> tuple[str | None, str]:
    """Keep only the name of a composite `<name>, born on <date> in <place>` capture."""
    if captured is None:
        return None, "not_captured"
    if field != "name":
        return captured, "identity"
    boundary = COMPOSITE_NAME_BOUNDARY_RE.search(captured)
    if boundary is None:
        return captured, "identity"
    return trim_candidate(captured[: boundary.start()]), "before_born_on"


@lru_cache(maxsize=100_000)
def _original_pattern(value: str) -> re.Pattern[str]:
    return re.compile(r"(?<!\w)" + re.escape(value) + r"(?!\w)")


def contains_original(text: str, value: str | None) -> bool:
    """Exact, case-sensitive, word-bounded search on the raw text.

    Deliberately not `ValueMatcher`: it folds space/hyphen lookalikes and only guards alphanumeric
    edges, which flips a few privasis_cleaner slots; this keeps the audit metric as it was measured.
    """
    if not value or value not in text:
        return False
    return _original_pattern(value).search(text) is not None


def classify_slot(record: Mapping[str, object], slot: Slot, scrubber: str, source_path: Path) -> dict:
    original_capture, original_status = capture_slot(str(record["text"]), slot)
    output_capture, output_status = capture_slot(str(record["scrubbed_text"]), slot)
    value, original_localization = localize_capture(original_capture, slot.field)
    candidate, output_localization = localize_capture(output_capture, slot.field)
    # A localized name must not be compared with an unlocalized output, or the leak would be recreated.
    if original_localization == "before_born_on" and output_localization != "before_born_on":
        output_status = "missing_local_boundary"
    validation_passed = None
    original_found_in_output = original_status == "ok" and contains_original(str(record["scrubbed_text"]), value)
    if original_status != "ok":
        raw_outcome, outcome, confidence = "ambiguous", "ambiguous", "low"
        value = ""
    elif original_found_in_output:
        raw_outcome, outcome, confidence = "kept", "kept", "high"
    elif output_status != "ok":
        raw_outcome, outcome, confidence = "ambiguous", "ambiguous", "low"
    elif normalize_value(candidate or "", slot.field) == normalize_value(value or "", slot.field):
        raw_outcome, outcome, confidence = "kept", "kept", "high"
    elif not candidate:
        raw_outcome, outcome, confidence = "removed", "removed", "high"
    else:
        raw_outcome = "regenerated"
        validation_passed = plausible(candidate, slot.field)
        outcome = "regenerated" if validation_passed else "validation_failed"
        confidence = "high" if validation_passed else "low"
    return {
        "scrubber": scrubber,
        "dataset": record.get("corpus", source_path.stem.split(".")[0]),
        "language": record.get("language"),
        "sample_id": record.get("sample_id"),
        "user_id": str(record["user_id"]),
        "field": slot.field,
        "placeholder": slot.placeholder,
        "original_value": value or "",
        "output_value": candidate or "",
        "original_capture": original_capture or "",
        "output_capture": output_capture or "",
        "original_localization": original_localization,
        "output_localization": output_localization,
        "original_found_in_output": original_found_in_output,
        "raw_outcome": raw_outcome,
        "outcome": outcome,
        "validation_passed": validation_passed,
        "confidence": confidence,
        "original_status": original_status,
        "output_status": output_status,
        "left_anchor": slot.left,
        "right_anchor": slot.right,
        "source_path": str(source_path),
    }


def extract_file_outcomes(
    scrubber: str, path: Path, dataset_allowlist: Sequence[str] | None = None
) -> tuple[pd.DataFrame, dict]:
    """One row per (record, PII slot) of a single scrubbed file, plus its per-outcome counts."""
    rows: list[dict] = []
    counts: Counter[str] = Counter()
    source_path = Path(path)
    for record in read_jsonl(source_path):
        if not REQUIRED_RECORD_KEYS <= record.keys():
            counts["missing_contract"] += 1
            continue
        if dataset_allowlist is not None and record.get("corpus") not in dataset_allowlist:
            continue
        for slot in pii_slots(str(record["template"])):
            row = classify_slot(record, slot, scrubber, source_path)
            rows.append(row)
            counts[row["outcome"]] += 1
    return pd.DataFrame(rows), {"scrubber": scrubber, "path": str(source_path), **counts}


def extract_outcomes(
    files_df: pd.DataFrame, *, dataset_allowlist: Sequence[str] | None = None, workers: int | None = None
) -> tuple[pd.DataFrame, list[dict]]:
    """One row per (record, PII slot) over the `scrubber`/`path` file table, plus per-file counts.

    Files are independent, so they are classified in `workers` processes (default: one per file, capped
    at the CPU count); `workers=1` runs in-process. Frames come back per file and are concatenated once,
    which is far cheaper than one DataFrame from every row dict.
    """
    jobs = [(file_row.scrubber, Path(file_row.path), dataset_allowlist) for file_row in files_df.itertuples(index=False)]
    n_workers = min(len(jobs), workers or os.cpu_count() or 1)
    if n_workers <= 1:
        results = [extract_file_outcomes(*job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(extract_file_outcomes, *zip(*jobs)))
    frames = [frame for frame, _ in results if len(frame)]
    reports = [report for _, report in results]
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), reports
