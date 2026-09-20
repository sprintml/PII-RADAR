"""AI4Privacy pii-masking-300k train rows -> `<TYPE>`-placeholder template shards.

The OpenPII and Privasis-Zero template shards under `dataset_templates/` were
produced outside this repository. This command writes a third corpus,
`ai4privacy`, in the identical eleven-column layout, so
:mod:`src.edit_regen.data.templates` reads it with `--source ai4privacy` and no
other change: every masked span becomes `<TYPE>` on exact offsets, every span
of a label the 10M schema has no field for stays verbatim in `kept_pii`, and
one splice keeps both sets of offsets true to the output text.

Three things about this corpus decide the rules below.

* Its labels number the *parts* of one name, not the people: `GIVENNAME1
  GIVENNAME2` is a first and a middle name, `LASTNAME1 LASTNAME2` a double
  surname. A whitespace-adjacent run of name parts is therefore one slot --
  `<FULL_NAME>` when it holds both kinds, `<GIVEN_NAME>` or `<SURNAME>` when it
  holds one -- so no rendered name reads `Given5 Given5`. `persona` is the
  constant 1; the build ignores it anyway.
* `SECADDRESS` (`Flat 494`, `Room 26`) is kept verbatim, not written as
  `<ADDRESS>`: the evaluation scores it as copy
  (:data:`~src.edit_regen.data.pii_masking.LABEL_TYPES`), and no existing
  template ever rewrote a unit designator into a whole address.
* The label map is that same evaluation map restricted to the template types,
  so what the model is trained to rewrite here and what it is scored on cannot
  drift apart; a test pins the two together.

Rows whose offsets do not reproduce their values (upstream placeholder leaks
such as `IDCARD_G(FX17650VR`) or overlap are rejected and counted per file.
Rows with an empty mask are written, as the OpenPII shards write theirs; the
build counts them as `skipped_no_mapped_pii`.

    huggingface-cli download ai4privacy/pii-masking-300k --repo-type dataset \\
        --revision <pinned> --include 'data/train/*'
    bash bash_scripts/regen/templatize_ai4privacy.bash
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from ..cache_utils import atomic_cache_directory, sha256_file, write_json
from ..pii_masking import DATASET_NAME, LABEL_TYPES, PINNED_REVISION

SOURCE = "ai4privacy"
SCRIPT = "Latn"
PERSONA = 1
DEFAULT_OUTPUT = "data/sources/dataset_templates/ai4privacy"
ENTRYPOINT = "bash bash_scripts/regen/templatize_ai4privacy.bash"
ROW_GROUP_SIZE = 2_000
# The train split, one shard each, in this order: `row_idx` runs over them.
TRAIN_FILES: tuple[tuple[str, str], ...] = (
    ("data/train/1english_openpii_30k.jsonl", "en"),
    ("data/train/dutch_openpii_28k.jsonl", "nl"),
    ("data/train/french_openpii_31k.jsonl", "fr"),
    ("data/train/german_openpii_30k.jsonl", "de"),
    ("data/train/italian_openpii_29k.jsonl", "it"),
    ("data/train/spanish_openpii_29k.jsonl", "es"),
)
# The corpus spells its languages out; the shards, the birth cue and the date
# inventory speak ISO 639-1.
LANGUAGE_CODES = {
    "English": "en", "Dutch": "nl", "French": "fr", "German": "de", "Italian": "it",
    "Spanish": "es",
}
PLACEHOLDER_FORMAT = "<{type}>"
TEMPLATE_TYPES = (
    "EMAIL", "PHONE", "FULL_NAME", "GIVEN_NAME", "SURNAME", "ADDRESS", "ADDRESS_STREET",
    "ADDRESS_BUILDINGNUM", "ADDRESS_CITY", "ADDRESS_STATE", "ADDRESS_ZIPCODE",
    "ADDRESS_COUNTRY", "DOB", "DATE", "CREDIT_CARD", "DRIVER_LICENSE", "TAX_ID",
    "NATIONAL_ID", "PASSPORT",
)
# Upstream label (digits stripped) -> template type; absent labels are kept.
TYPE_BY_LABEL: dict[str, str] = {
    "GIVENNAME": "GIVEN_NAME",
    "MIDDLENAME": "GIVEN_NAME",
    "LASTNAME": "SURNAME",
    "EMAIL": "EMAIL",
    "TEL": "PHONE",
    "STREET": "ADDRESS_STREET",
    "BUILDING": "ADDRESS_BUILDINGNUM",
    "CITY": "ADDRESS_CITY",
    "STATE": "ADDRESS_STATE",
    "POSTCODE": "ADDRESS_ZIPCODE",
    "COUNTRY": "ADDRESS_COUNTRY",
    "BOD": "DOB",
    "DATE": "DATE",
    "IDCARD": "NATIONAL_ID",
    "SOCIALNUMBER": "NATIONAL_ID",
    "TAXNUM": "TAX_ID",
    "PASSPORT": "PASSPORT",
    "DRIVERLICENSE": "DRIVER_LICENSE",
    "CREDITCARDNUMBER": "CREDIT_CARD",
}
GIVEN_LABELS = frozenset({"GIVENNAME", "MIDDLENAME"})
SURNAME_LABEL = "LASTNAME"
NAME_PART_LABELS = GIVEN_LABELS | {SURNAME_LABEL}
NAME_FUSION = ("whitespace-adjacent name parts on one line fuse into one slot whatever "
               "their digits: FULL_NAME with both kinds, GIVEN_NAME or SURNAME with one")

REJECT_MALFORMED = "malformed"
REJECT_OFFSET_MISMATCH = "offset_mismatch"
REJECT_OVERLAP = "overlapping_spans"
REJECT_LANGUAGE = "language_mismatch"

_LABEL_INDEX = re.compile(r"\d+$")
# A masking placeholder left in the source text, `[LASTNAME1_A]` or `[TIME]`.
LEAK_RE = re.compile(r"\[(?:" + "|".join(sorted(LABEL_TYPES)) + r")\d?(?:_[A-Z])?[\]\(]")


@dataclass(frozen=True)
class RawSpan:
    """One validated `privacy_mask` entry on source-text offsets, label as written."""

    start: int
    end: int
    label: str


@dataclass(frozen=True)
class Slot:
    """A located occurrence: a `<type>` placeholder, or kept verbatim under `type`."""

    start: int
    end: int
    type: str
    source_label: str
    kept: bool = False


def base_label(label: str) -> str:
    """`LASTNAME2` -> `LASTNAME`."""
    return _LABEL_INDEX.sub("", label)


def validated_spans(text: str, raw_mask: object) -> list[RawSpan] | str:
    """The mask sorted by offset, or the reason the row cannot be used."""
    if raw_mask is None:
        raw_mask = []
    if isinstance(raw_mask, (str, bytes)) or not isinstance(raw_mask, Sequence):
        return REJECT_MALFORMED
    spans: list[RawSpan] = []
    for entry in raw_mask:
        if not isinstance(entry, Mapping):
            return REJECT_MALFORMED
        start, end, label, value = (entry.get(key) for key in ("start", "end", "label", "value"))
        if (isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int)
                or not isinstance(end, int) or not 0 <= start < end <= len(text)
                or not isinstance(label, str) or not label.strip()):
            return REJECT_MALFORMED
        if not isinstance(value, str) or text[start:end] != value:
            return REJECT_OFFSET_MISMATCH
        spans.append(RawSpan(start=start, end=end, label=label.strip()))
    spans.sort(key=lambda span: (span.start, span.end))
    previous_end = 0
    for span in spans:
        if span.start < previous_end:
            return REJECT_OVERLAP
        previous_end = span.end
    return spans


def slot_for(span: RawSpan) -> Slot:
    base = base_label(span.label)
    type_name = TYPE_BY_LABEL.get(base)
    if type_name is None:
        return Slot(span.start, span.end, base, span.label, kept=True)
    return Slot(span.start, span.end, type_name, span.label)


def _inline_gap(text: str, start: int, end: int) -> bool:
    gap = text[start:end]
    return gap.isspace() and "\n" not in gap and "\r" not in gap


def _flush(run: Sequence[RawSpan]) -> list[Slot]:
    if len(run) <= 1:
        return [slot_for(span) for span in run]
    kinds = {base_label(span.label) for span in run}
    if kinds & GIVEN_LABELS and SURNAME_LABEL in kinds:
        type_name = "FULL_NAME"
    else:
        type_name = "SURNAME" if SURNAME_LABEL in kinds else "GIVEN_NAME"
    return [Slot(run[0].start, run[-1].end, type_name, "+".join(span.label for span in run))]


def merge_name_parts(text: str, spans: Sequence[RawSpan]) -> list[Slot]:
    """Fuse each run of adjacent name parts into one slot; other labels pass through."""
    slots: list[Slot] = []
    run: list[RawSpan] = []
    for span in spans:
        is_name = base_label(span.label) in NAME_PART_LABELS
        if is_name and run and _inline_gap(text, run[-1].end, span.start):
            run.append(span)
            continue
        slots.extend(_flush(run))
        run = [span] if is_name else []
        if not is_name:
            slots.append(slot_for(span))
    slots.extend(_flush(run))
    return slots


def render(text: str, slots: Sequence[Slot]) -> tuple[str, list[dict], list[dict]]:
    """One splice: placeholders for masked slots, verbatim text for kept ones."""
    parts: list[str] = []
    masked: list[dict] = []
    kept: list[dict] = []
    cursor = length = 0
    for slot in slots:
        value = text[slot.start:slot.end]
        replacement = value if slot.kept else PLACEHOLDER_FORMAT.format(type=slot.type)
        parts.append(text[cursor:slot.start])
        length += slot.start - cursor
        entry = {"start": length, "end": length + len(replacement)}
        if slot.kept:
            kept.append({**entry, "label": slot.type, "value": value, "persona": PERSONA})
        else:
            masked.append({**entry, "type": slot.type, "source_label": slot.source_label,
                           "value": value, "persona": PERSONA})
        parts.append(replacement)
        length += len(replacement)
        cursor = slot.end
    parts.append(text[cursor:])
    return "".join(parts), masked, kept


def templatize_row(row: Mapping[str, object], *, row_idx: int, language: str) -> dict | str:
    """One upstream row as a shard row, or the reason it was rejected."""
    text = row.get("source_text")
    if not isinstance(text, str) or not text:
        return REJECT_MALFORMED
    if LANGUAGE_CODES.get(str(row.get("language"))) != language:
        return REJECT_LANGUAGE
    spans = validated_spans(text, row.get("privacy_mask"))
    if isinstance(spans, str):
        return spans
    template, masked, kept = render(text, merge_name_parts(text, spans))
    return {
        "source": SOURCE,
        "source_id": f"{language}:{row.get('id', row_idx)}",
        "row_idx": row_idx,
        "language": language,
        "script": SCRIPT,
        "template": template,
        "spans": masked,
        "kept_pii": kept,
        "unlocated": [],
        "possible_leak": LEAK_RE.search(text) is not None,
        "n_masked": len(masked),
    }


def arrow_schema() -> pa.Schema:
    """The shard schema every template corpus is written with."""
    span = pa.struct([("start", pa.int32()), ("end", pa.int32()), ("type", pa.string()),
                      ("source_label", pa.string()), ("value", pa.string()),
                      ("persona", pa.int16())])
    kept = pa.struct([("start", pa.int32()), ("end", pa.int32()), ("label", pa.string()),
                      ("value", pa.string()), ("persona", pa.int16())])
    unlocated = pa.struct([("key", pa.string()), ("type", pa.string()), ("value", pa.string())])
    return pa.schema([
        ("source", pa.string()), ("source_id", pa.string()), ("row_idx", pa.int64()),
        ("language", pa.string()), ("script", pa.string()), ("template", pa.string()),
        ("spans", pa.list_(span)), ("kept_pii", pa.list_(kept)),
        ("unlocated", pa.list_(unlocated)), ("possible_leak", pa.bool_()),
        ("n_masked", pa.int32()),
    ])


def iter_jsonl(path: Path) -> Iterator[Mapping[str, object] | None]:
    """Every non-blank line as a mapping, or ``None`` where it is not one."""
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                yield None
                continue
            yield row if isinstance(row, Mapping) else None


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True, cwd=Path(__file__).resolve().parents[4]).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build(*, output: str | Path, revision: str = PINNED_REVISION, cache_dir: str | None = None,
          limit_per_file: int | None = None, force: bool = False,
          build_command: str = ENTRYPOINT) -> dict:
    """Write the corpus directory and return its manifest."""
    schema = arrow_schema()
    files: list[dict] = []
    count_by_type: Counter[str] = Counter()
    kept_label_counts: Counter[str] = Counter()
    reject_by_reason: Counter[str] = Counter()
    n_rows = n_possible_leak = n_empty_mask = row_idx = 0
    with atomic_cache_directory(output, force=force) as temporary:
        parquet_dir = temporary / "parquet"
        parquet_dir.mkdir()
        for shard_index, (filename, language) in enumerate(TRAIN_FILES):
            local_path = Path(hf_hub_download(repo_id=DATASET_NAME, filename=filename,
                                              repo_type="dataset", revision=revision,
                                              cache_dir=cache_dir))
            shard_path = parquet_dir / f"part-{shard_index:05d}-of-{len(TRAIN_FILES):05d}.parquet"
            file_rejects: Counter[str] = Counter()
            rows_read = rows_written = 0
            buffer: list[dict] = []
            with pq.ParquetWriter(shard_path, schema, compression="zstd") as writer:
                for row in iter_jsonl(local_path):
                    if limit_per_file is not None and rows_read >= limit_per_file:
                        break
                    rows_read += 1
                    result = (REJECT_MALFORMED if row is None
                              else templatize_row(row, row_idx=row_idx, language=language))
                    row_idx += 1
                    if isinstance(result, str):
                        file_rejects[result] += 1
                        continue
                    rows_written += 1
                    count_by_type.update(span["type"] for span in result["spans"])
                    kept_label_counts.update(item["label"] for item in result["kept_pii"])
                    n_possible_leak += result["possible_leak"]
                    n_empty_mask += not result["spans"] and not result["kept_pii"]
                    buffer.append(result)
                    if len(buffer) >= ROW_GROUP_SIZE:
                        writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
                        buffer = []
                if buffer:
                    writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
            reject_by_reason.update(file_rejects)
            n_rows += rows_written
            files.append({"path": filename, "language": language, "shard": shard_path.name,
                          "sha256": sha256_file(shard_path), "rows_read": rows_read,
                          "rows_written": rows_written, "reject_by_reason": dict(file_rejects)})
            print(f"  {filename}: {rows_written:,} of {rows_read:,} rows"
                  + (f", rejected {dict(file_rejects)}" if file_rejects else ""), flush=True)
        manifest = {
            "dataset": "dataset_templates",
            "source": SOURCE,
            "dataset_name": DATASET_NAME,
            "revision": revision,
            "split": "train",
            "files": files,
            "n_rows": n_rows,
            "num_shards": len(TRAIN_FILES),
            "columns": schema.names,
            "placeholder_format": PLACEHOLDER_FORMAT,
            "template_types": list(TEMPLATE_TYPES),
            "label_map": dict(TYPE_BY_LABEL),
            "count_by_type": dict(sorted(count_by_type.items())),
            "kept_label_counts": dict(sorted(kept_label_counts.items())),
            "reject_by_reason": dict(sorted(reject_by_reason.items())),
            "n_possible_leak": n_possible_leak,
            "n_empty_mask": n_empty_mask,
            "name_fusion": NAME_FUSION,
            "persona": "constant 1: the corpus numbers name parts, not people",
            "text_normalization": "none (upstream offsets are exact on the raw source_text)",
            "language_codes": dict(LANGUAGE_CODES),
            "script": SCRIPT,
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": _git_commit(),
            "build_command": build_command,
        }
        write_json(temporary / "manifest.json", manifest)
        write_json(temporary / "build_args.json", {
            "build_command": build_command, "output": str(output), "revision": revision,
            "cache_dir": cache_dir, "limit_per_file": limit_per_file,
            "files": [filename for filename, _ in TRAIN_FILES],
        })
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write the ai4privacy/pii-masking-300k train split as `<TYPE>` "
                    "template shards beside the OpenPII and Privasis-Zero corpora.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT,
                        help="Corpus directory (default: %(default)s).")
    parser.add_argument("--revision", default=PINNED_REVISION)
    parser.add_argument("--cache-dir", default=None, help="Hugging Face hub cache.")
    parser.add_argument("--limit-per-file", type=int, default=None, help="For smoke runs.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(f"Building {args.output} from {DATASET_NAME}@{args.revision[:8]}", flush=True)
    manifest = build(output=args.output, revision=args.revision, cache_dir=args.cache_dir,
                     limit_per_file=args.limit_per_file, force=args.force,
                     build_command=shlex.join([*ENTRYPOINT.split(), *sys.argv[1:]]))
    print(f"  {manifest['n_rows']:,} rows in {manifest['num_shards']} shards; "
          f"rejected {manifest['reject_by_reason'] or 'none'}; "
          f"{manifest['n_empty_mask']:,} without PII; "
          f"{manifest['n_possible_leak']:,} flagged possible_leak")
    print(f"  masked: {manifest['count_by_type']}")
    print(f"  kept: {manifest['kept_label_counts']}")


if __name__ == "__main__":
    main()
