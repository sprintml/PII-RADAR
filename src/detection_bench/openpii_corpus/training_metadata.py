"""Turn scrubbed story files into training metadata with verified redaction tags.

Every `[MASKED_X]` the scrubber wrote is judged against the profile's ground truth: a mask covering
a GT value becomes `[REDACTED_T]`, one covering nothing becomes `[FP_X]`, and a GT value still
present in the scrubbed text becomes `[UNREDACTED_T]`. Output files mirror `data/detection_bench/scrubbed/<dir>/`
under the metadata directory, one JSON array per scrubbed file.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from ..common.jsonl import read_jsonl, template_key
from .profile_values import (
    MASK_TOKEN_RE,
    TypedValue,
    gt_occurrences,
    load_gt_by_user_id,
    mask_spans_in_filled,
    record_user_id,
    resolve_gt_source,
    value_spans,
)

REDACTED_TOKEN_RE = re.compile(r"\[REDACTED_([A-Z_]+)\]")
UNREDACTED_TOKEN_RE = re.compile(r"\[UNREDACTED_([A-Z_]+)\]")
FP_TOKEN_RE = re.compile(r"\[FP_([A-Z_]+)\]")

DEFAULT_FOCUS_DIRS = ("external", "ours", "mock")
DEFAULT_WORKERS = 8


@dataclass(frozen=True)
class RedactionAudit:
    """What `to_redacted_sample` established about one record."""

    leaked_types: tuple[str, ...]
    fp_masks: int
    masks_verified: bool


def overlapping_pii_type(pii_spans: Sequence[tuple[str, int, int]], start: int, end: int) -> str | None:
    """The PII type whose occurrence overlaps `[start, end)` the most, or None."""
    best_type: str | None = None
    best_overlap = 0
    for pii_type, pii_start, pii_end in pii_spans:
        if pii_end <= start or pii_start >= end:
            continue
        overlap = min(end, pii_end) - max(start, pii_start)
        if overlap > best_overlap:
            best_type, best_overlap = pii_type, overlap
    return best_type


def to_redacted_sample(
    scrubbed_text: str, filled_text: str, gt_values: Sequence[TypedValue]
) -> tuple[str, RedactionAudit]:
    """Scrubbed text with verified masks tagged [REDACTED_*]/[FP_*] and leaks tagged [UNREDACTED_*].

    When the scrubbed text cannot be aligned back onto the filled text (replace-style rewrite), masks
    keep the scrubber's own label and the record is flagged unverified, never branded FP.
    """
    aligned_masks = mask_spans_in_filled(scrubbed_text, filled_text) if filled_text else None
    occurrences = gt_occurrences(filled_text, gt_values) if aligned_masks is not None else []
    fp_masks = 0
    replacements: list[tuple[int, int, str]] = []
    for index, match in enumerate(MASK_TOKEN_RE.finditer(scrubbed_text)):
        gt_type: str | None = None
        if aligned_masks is not None:
            _, start, end = aligned_masks[index]
            gt_type = overlapping_pii_type(occurrences, start, end)
            if gt_type is None:
                fp_masks += 1
                replacements.append((match.start(), match.end(), f"[FP_{match.group(1)}]"))
                continue
        replacements.append((match.start(), match.end(), f"[REDACTED_{gt_type or match.group(1)}]"))

    leaked_types: set[str] = set()
    for pii_type, value in gt_values:
        for start, end in value_spans(scrubbed_text, pii_type, value):
            leaked_types.add(pii_type)
            replacements.append((start, end, f"[UNREDACTED_{pii_type}]"))

    replacements.sort()
    out_parts: list[str] = []
    cursor = 0
    for start, end, token in replacements:
        # An overlapping match (a value inside an already-tagged span): the first one wins.
        if start < cursor:
            continue
        out_parts.append(scrubbed_text[cursor:start])
        out_parts.append(token)
        cursor = end
    out_parts.append(scrubbed_text[cursor:])
    audit = RedactionAudit(
        leaked_types=tuple(sorted(leaked_types)), fp_masks=fp_masks, masks_verified=aligned_masks is not None
    )
    return "".join(out_parts), audit


def metadata_out_path(scrubbed: Path, out_dir: Path) -> Path:
    """`<out_dir>/<dataset dir>/<split>.<scrubber>.json` for a scrubbed JSONL file."""
    return (Path(out_dir) / scrubbed.parent.name / scrubbed.name).with_suffix(".json")


def needs_rebuild(scrubbed: Path, out_dir: Path) -> bool:
    """Stale when older than the scrubbed input or the ground-truth profile source.

    The GT mtime matters too: the blind-MIA leftover cache keys on it and re-extracts after a profile regeneration.
    """
    out_path = metadata_out_path(scrubbed, out_dir)
    if not out_path.exists():
        return True
    source_mtime = max(scrubbed.stat().st_mtime, resolve_gt_source(scrubbed).stat().st_mtime)
    return out_path.stat().st_mtime < source_mtime


def convert_file(path: Path, out_dir: Path, *, dedup_templates: bool = True) -> dict:
    """Convert one scrubbed JSONL file; returns the per-file summary."""
    path = Path(path)
    out_path = metadata_out_path(path, out_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gt_by_user_id = load_gt_by_user_id(path)
    duplicate_records = 0
    missing_profiles = 0
    records_with_masks = 0
    records_with_unredacted = 0
    records_with_fp = 0
    unverifiable_mask_records = 0
    fp_mask_total = 0
    seen_templates: set[object] = set()
    mask_counts: Counter[str] = Counter()
    unredacted_counts: Counter[str] = Counter()
    fp_counts: Counter[str] = Counter()
    used_ids: list[str] = []
    out_records: list[dict] = []

    for line_no, record in enumerate(read_jsonl(path)):
        if dedup_templates:
            key = template_key(record)
            if key is not None:
                if key in seen_templates:
                    duplicate_records += 1
                    continue
                seen_templates.add(key)

        user_id = record_user_id(record, line_no)
        used_ids.append(user_id)
        masked_sample = record["scrubbed_text"]
        original_text = record.get("text") or ""
        entry = gt_by_user_id.get(user_id)
        if entry is None:
            missing_profiles += 1
        gt_values = tuple(entry["values"]) if entry else ()
        redacted_sample, audit = to_redacted_sample(masked_sample, original_text, gt_values)
        if not audit.masks_verified:
            unverifiable_mask_records += 1
        fp_mask_total += audit.fp_masks

        types_in_record = REDACTED_TOKEN_RE.findall(redacted_sample)
        mask_counts.update(types_in_record)
        if types_in_record:
            records_with_masks += 1
        unredacted_in_record = UNREDACTED_TOKEN_RE.findall(redacted_sample)
        unredacted_counts.update(unredacted_in_record)
        if unredacted_in_record:
            records_with_unredacted += 1
        fp_in_record = FP_TOKEN_RE.findall(redacted_sample)
        fp_counts.update(fp_in_record)
        if fp_in_record:
            records_with_fp += 1

        out_records.append(
            {
                "user_id": user_id,
                "template": record.get("template"),
                "original_text": original_text,
                "masked_sample": masked_sample,
                "text": redacted_sample,
                "leaked_types": list(audit.leaked_types),
                "fp_mask_count": audit.fp_masks,
            }
        )

    with out_path.open("w", encoding="utf-8") as out_handle:
        json.dump(out_records, out_handle, ensure_ascii=False, indent=4)

    return {
        "file": str(path),
        "out_file": str(out_path),
        "dataset_dir": path.parent.name,
        "split_scrubber": path.stem,
        "records": len(out_records),
        "dup_templates_skipped": duplicate_records,
        "missing_profiles": missing_profiles,
        "records_with_masks": records_with_masks,
        "records_with_unredacted": records_with_unredacted,
        "records_with_fp": records_with_fp,
        "unverifiable_mask_records": unverifiable_mask_records,
        "fp_masks": fp_mask_total,
        "used_ids": used_ids,
        "mask_counts": dict(mask_counts.most_common()),
        "unredacted_counts": dict(unredacted_counts.most_common()),
        "fp_counts": dict(fp_counts.most_common()),
    }


def convert_all(
    scrubbed_dir: Path,
    out_dir: Path,
    focus_dirs: Sequence[str] = DEFAULT_FOCUS_DIRS,
    *,
    workers: int = DEFAULT_WORKERS,
    dedup_templates: bool = True,
    skip_fresh: bool = True,
) -> list[dict]:
    """Convert every scrubbed file under the focus dirs that has a ground-truth source.

    Files without one are skipped with a warning; `skip_fresh` rebuilds only missing or stale metadata.
    """
    import sys

    candidates = sorted(p for d in focus_dirs for p in (Path(scrubbed_dir) / d).glob("*.jsonl"))
    paths: list[Path] = []
    for path in candidates:
        try:
            resolve_gt_source(path)
        except ValueError as exc:
            print(f"WARNING: skipping {path}: {exc}", file=sys.stderr)
            continue
        if skip_fresh and not needs_rebuild(path, out_dir):
            continue
        paths.append(path)
    print(f"{len(paths)} of {len(candidates)} scrubbed files need conversion", file=sys.stderr)
    if not paths:
        return []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(partial(convert_file, out_dir=Path(out_dir), dedup_templates=dedup_templates), paths))
