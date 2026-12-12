"""Training metadata for the rewriting scrubbers: `(user_id, original story, output story)` per record.

The mask-based `training_metadata` module tags every `[MASKED_*]` token against the profile ground truth,
which has no meaning for scrubbers that rewrite prose in place (openpipe regen, privasis cleaner, the
anonymizers). Their training view is the plain pair of stories, keyed by the profile id, so a trainer
can join back to `full_meta` / `ours_olmo` without carrying the scrubber ledgers along.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..common.jsonl import iter_deduplicated, read_jsonl
from ..common.paths import SCRUBBED_DIR, TRAINING_METADATA_DIR, split_scrubbed_stem
from ..common.scrubber_names import is_rewrite_scrubber
from .profile_values import record_user_id

USER_ID_KEY = "user_id"
ORIGINAL_STORY_KEY = "original_story"
OUTPUT_STORY_KEY = "output_story"
RECORD_KEYS = (USER_ID_KEY, ORIGINAL_STORY_KEY, OUTPUT_STORY_KEY)

SCRUBBED_ORIGINAL_KEY = "text"
SCRUBBED_OUTPUT_KEY = "scrubbed_text"

DEFAULT_DATASET_DIR = "ours"
DEFAULT_SCRUBBERS: tuple[str, ...] = ("openpipe_regen", "privasis_cleaner", "anonymizer_1_7b", "anonymizer_4b")
DEFAULT_OUT_DIR = TRAINING_METADATA_DIR / "rewriters"


@dataclass(frozen=True)
class ConversionSummary:
    """What one scrubbed file turned into."""

    scrubbed_path: Path
    out_path: Path
    records: int
    unchanged_records: int
    dup_templates_skipped: int


def to_training_record(record: Mapping[str, object], line_no: int) -> dict[str, str]:
    """The `dict[str, str]` training view of one scrubbed record."""
    return {
        USER_ID_KEY: record_user_id(record, line_no),
        ORIGINAL_STORY_KEY: str(record.get(SCRUBBED_ORIGINAL_KEY) or ""),
        OUTPUT_STORY_KEY: str(record.get(SCRUBBED_OUTPUT_KEY) or ""),
    }


def iter_training_records(scrubbed_path: Path, *, dedup_templates: bool = False) -> Iterator[dict[str, str]]:
    """Records in file order; `dedup_templates` keeps the first record per template, as the mask-based builder does.

    Line numbers (the id fallback) are counted over the deduplicated stream, so they only match the file when no
    template repeats; every corpus this serves carries a real `user_id`, so the fallback is a last resort.
    """
    reader = iter_deduplicated(scrubbed_path) if dedup_templates else read_jsonl(scrubbed_path)
    for line_no, record in enumerate(reader):
        yield to_training_record(record, line_no)


def metadata_out_path(scrubbed_path: Path, out_dir: Path) -> Path:
    """`<out_dir>/<split>.<scrubber>.json`, the same stem rule as the mask-based metadata."""
    return Path(out_dir) / scrubbed_path.with_suffix(".json").name


def convert_file(scrubbed_path: Path, out_dir: Path, *, dedup_templates: bool = False) -> ConversionSummary:
    """Write the JSON array of training records for one scrubbed file."""
    out_path = metadata_out_path(scrubbed_path, out_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records = list(iter_training_records(scrubbed_path, dedup_templates=dedup_templates))
    unchanged = sum(rec[ORIGINAL_STORY_KEY] == rec[OUTPUT_STORY_KEY] for rec in records)
    total = sum(1 for _ in read_jsonl(scrubbed_path)) if dedup_templates else len(records)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(records, handle, ensure_ascii=False, indent=4)
    return ConversionSummary(
        scrubbed_path=scrubbed_path,
        out_path=out_path,
        records=len(records),
        unchanged_records=unchanged,
        dup_templates_skipped=total - len(records),
    )


def scrubbed_files(
    scrubbed_dir: Path, dataset_dir: str, scrubbers: Sequence[str], *, splits: Sequence[str] | None = None
) -> list[Path]:
    """The `<split>.<scrubber>.jsonl` files of the wanted rewriters (every split unless `splits` is given), sorted."""
    wanted_scrubbers = frozenset(scrubbers)
    wanted_splits = frozenset(splits) if splits else None
    for name in wanted_scrubbers:
        if not is_rewrite_scrubber(name):
            print(f"WARNING: {name} is not a rewriting scrubber; its output carries [MASKED_*] tokens", file=sys.stderr)
    picked: list[Path] = []
    for path in sorted((Path(scrubbed_dir) / dataset_dir).glob("*.jsonl")):
        split, scrubber = split_scrubbed_stem(path)
        if scrubber in wanted_scrubbers and (wanted_splits is None or split in wanted_splits):
            picked.append(path)
    return picked


def convert_all(
    scrubbed_dir: Path = SCRUBBED_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    dataset_dir: str = DEFAULT_DATASET_DIR,
    scrubbers: Sequence[str] = DEFAULT_SCRUBBERS,
    splits: Sequence[str] | None = None,
    dedup_templates: bool = False,
) -> list[ConversionSummary]:
    """Convert every matching file; output names collide across dataset dirs only if their split names do."""
    return [
        convert_file(path, out_dir, dedup_templates=dedup_templates)
        for path in scrubbed_files(scrubbed_dir, dataset_dir, scrubbers, splits=splits)
    ]
