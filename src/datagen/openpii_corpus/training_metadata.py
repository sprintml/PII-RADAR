"""Turn scrubbed story files into training metadata with verified redaction tags.

Every `[MASKED_X]` the scrubber wrote is judged against the profile's ground truth: a mask covering a GT value becomes
`[REDACTED_T]`, one covering nothing becomes `[FP_X]`, and a GT value still present in the scrubbed text becomes
`[UNREDACTED_T]`. Output files mirror `data/scrubbed/<dir>/` under the metadata directory, one JSON array per file.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from ..common.jsonl import read_jsonl, template_key
from .profile_values import (
    MASK_TOKEN_RE, TypedValue, gt_occurrences, load_gt_by_user_id, mask_spans_in_filled, overlapping_pii_type,
    record_user_id, resolve_gt_source, value_spans,
)

TAG_RE_BY_KIND = {
    "masks": re.compile(r"\[REDACTED_([A-Z_]+)\]"),
    "unredacted": re.compile(r"\[UNREDACTED_([A-Z_]+)\]"),
    "fp": re.compile(r"\[FP_([A-Z_]+)\]"),
}
DEFAULT_FOCUS_DIRS = ("external", "ours", "mock")
DEFAULT_WORKERS = 8


def to_redacted_sample(
    scrubbed_text: str, filled_text: str, gt_values: Sequence[TypedValue]
) -> tuple[str, tuple[str, ...], int, bool]:
    """`(tagged text, leaked types, FP mask count, masks verified)` for one record.

    Verified masks become [REDACTED_*]/[FP_*] and leaks [UNREDACTED_*]. When the scrubbed text cannot be aligned back
    onto the filled text (replace-style rewrite), masks keep the scrubber's label and are flagged unverified, not FP.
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

    out_parts: list[str] = []
    cursor = 0
    for start, end, token in sorted(replacements):
        # An overlapping match (a value inside an already-tagged span): the first one wins.
        if start >= cursor:
            out_parts += [scrubbed_text[cursor:start], token]
            cursor = end
    out_parts.append(scrubbed_text[cursor:])
    return "".join(out_parts), tuple(sorted(leaked_types)), fp_masks, aligned_masks is not None


def metadata_out_path(scrubbed: Path, out_dir: Path) -> Path:
    """`<out_dir>/<dataset dir>/<split>.<scrubber>.json` for a scrubbed JSONL file."""
    return (Path(out_dir) / scrubbed.parent.name / scrubbed.name).with_suffix(".json")


def convert_file(path: Path, out_dir: Path, *, dedup_templates: bool = True) -> dict:
    """Convert one scrubbed JSONL file; returns the per-file summary."""
    out_path = metadata_out_path(path, out_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gt_by_user_id = load_gt_by_user_id(path)
    duplicate_records = missing_profiles = unverifiable_mask_records = fp_mask_total = 0
    seen_templates: set[object] = set()
    type_counts = {kind: Counter() for kind in TAG_RE_BY_KIND}
    records_with = dict.fromkeys(TAG_RE_BY_KIND, 0)
    used_ids: list[str] = []
    out_records: list[dict] = []

    for line_no, record in enumerate(read_jsonl(path)):
        if dedup_templates and (key := template_key(record)) is not None:
            if key in seen_templates:
                duplicate_records += 1
                continue
            seen_templates.add(key)
        user_id = record_user_id(record, line_no)
        used_ids.append(user_id)
        original_text = record.get("text") or ""
        gt_values = gt_by_user_id.get(user_id)
        missing_profiles += gt_values is None
        redacted, leaked_types, fp_masks, verified = to_redacted_sample(
            record["scrubbed_text"], original_text, gt_values or ()
        )
        unverifiable_mask_records += not verified
        fp_mask_total += fp_masks
        for kind, pattern in TAG_RE_BY_KIND.items():
            found = pattern.findall(redacted)
            type_counts[kind].update(found)
            records_with[kind] += bool(found)
        out_records.append({
            "user_id": user_id, "template": record.get("template"), "original_text": original_text,
            "masked_sample": record["scrubbed_text"], "text": redacted, "leaked_types": list(leaked_types),
            "fp_mask_count": fp_masks,
        })

    with out_path.open("w", encoding="utf-8") as out_handle:
        json.dump(out_records, out_handle, ensure_ascii=False, indent=4)
    return {
        "file": str(path), "out_file": str(out_path), "dataset_dir": path.parent.name, "split_scrubber": path.stem,
        "records": len(out_records), "dup_templates_skipped": duplicate_records, "missing_profiles": missing_profiles,
        "records_with_masks": records_with["masks"], "records_with_unredacted": records_with["unredacted"],
        "records_with_fp": records_with["fp"], "unverifiable_mask_records": unverifiable_mask_records,
        "fp_masks": fp_mask_total, "used_ids": used_ids,
        "mask_counts": dict(type_counts["masks"].most_common()),
        "unredacted_counts": dict(type_counts["unredacted"].most_common()),
        "fp_counts": dict(type_counts["fp"].most_common()),
    }


def convert_all(
    scrubbed_dir: Path, out_dir: Path, focus_dirs: Sequence[str] = DEFAULT_FOCUS_DIRS, *,
    workers: int = DEFAULT_WORKERS, dedup_templates: bool = True, skip_fresh: bool = True,
) -> list[dict]:
    """Convert every scrubbed file under the focus dirs that has a ground-truth source.

    Files without one are skipped with a warning; `skip_fresh` rebuilds only missing or stale metadata.
    """
    candidates = sorted(p for d in focus_dirs for p in (Path(scrubbed_dir) / d).glob("*.jsonl"))
    paths: list[Path] = []
    for path in candidates:
        try:
            gt_source = resolve_gt_source(path)
        except ValueError as exc:
            print(f"WARNING: skipping {path}: {exc}", file=sys.stderr)
            continue
        # Fresh unless older than the scrubbed input or the ground truth: the blind-MIA leftover cache keys on the GT
        # mtime and re-extracts after a profile regeneration.
        out_path = metadata_out_path(path, out_dir)
        if skip_fresh and out_path.exists():
            if out_path.stat().st_mtime >= max(path.stat().st_mtime, gt_source.stat().st_mtime):
                continue
        paths.append(path)
    print(f"{len(paths)} of {len(candidates)} scrubbed files need conversion", file=sys.stderr)
    if not paths:
        return []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(partial(convert_file, out_dir=Path(out_dir), dedup_templates=dedup_templates), paths))
