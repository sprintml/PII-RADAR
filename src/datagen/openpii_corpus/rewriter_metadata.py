"""Training metadata for the rewriting scrubbers: `(user_id, original story, output story)` per record.

Tagging `[MASKED_*]` tokens against the ground truth (`training_metadata`) means nothing for scrubbers that rewrite
prose in place (openpipe radar, privasis cleaner, the anonymizers). Their training view is the plain pair of stories,
keyed by the profile id, so a trainer can join back to `full_meta` / `ours_olmo` without the scrubber ledgers.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..common.jsonl import iter_deduplicated, read_jsonl
from ..common.paths import SCRUBBED_DIR, TRAINING_METADATA_DIR, split_scrubbed_stem
from ..common.scrubber_names import is_rewrite_scrubber
from .profile_values import record_user_id

DEFAULT_DATASET_DIR = "ours"
DEFAULT_SCRUBBERS: tuple[str, ...] = ("openpipe_radar", "privasis_cleaner", "anonymizer_1_7b", "anonymizer_4b")
DEFAULT_OUT_DIR = TRAINING_METADATA_DIR / "rewriters"


@dataclass(frozen=True)
class ConversionSummary:
    """What one scrubbed file turned into."""

    scrubbed_path: Path
    out_path: Path
    records: int
    unchanged_records: int
    dup_templates_skipped: int


def convert_file(scrubbed_path: Path, out_dir: Path, *, dedup_templates: bool = False) -> ConversionSummary:
    """Write `<out_dir>/<split>.<scrubber>.json`, the JSON array of training records for one scrubbed file.

    `dedup_templates` keeps the first record per template, as the mask-based builder does. Line numbers (the id
    fallback) are counted over the deduplicated stream, so they only match the file when no template repeats; every
    corpus this serves carries a real `user_id`, so the fallback is a last resort.
    """
    out_path = Path(out_dir) / scrubbed_path.with_suffix(".json").name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    reader = iter_deduplicated(scrubbed_path) if dedup_templates else read_jsonl(scrubbed_path)
    records = [
        {
            "user_id": record_user_id(record, line_no), "original_story": str(record.get("text") or ""),
            "output_story": str(record.get("scrubbed_text") or ""),
        }
        for line_no, record in enumerate(reader)
    ]
    total = sum(1 for _ in read_jsonl(scrubbed_path)) if dedup_templates else len(records)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(records, handle, ensure_ascii=False, indent=4)
    unchanged = sum(record["original_story"] == record["output_story"] for record in records)
    return ConversionSummary(scrubbed_path, out_path, len(records), unchanged, total - len(records))


def convert_all(
    scrubbed_dir: Path = SCRUBBED_DIR, out_dir: Path = DEFAULT_OUT_DIR, *, dataset_dir: str = DEFAULT_DATASET_DIR,
    scrubbers: Sequence[str] = DEFAULT_SCRUBBERS, splits: Sequence[str] | None = None, dedup_templates: bool = False,
) -> list[ConversionSummary]:
    """Convert the `<split>.<scrubber>.jsonl` files of the wanted rewriters (every split unless `splits` is given).

    Output names collide across dataset dirs only if their split names do.
    """
    for name in frozenset(scrubbers):
        if not is_rewrite_scrubber(name):
            print(f"WARNING: {name} is not a rewriting scrubber; its output carries [MASKED_*] tokens", file=sys.stderr)
    summaries: list[ConversionSummary] = []
    for path in sorted((Path(scrubbed_dir) / dataset_dir).glob("*.jsonl")):
        split, scrubber = split_scrubbed_stem(path)
        if scrubber in scrubbers and (not splits or split in splits):
            summaries.append(convert_file(path, out_dir, dedup_templates=dedup_templates))
    return summaries
