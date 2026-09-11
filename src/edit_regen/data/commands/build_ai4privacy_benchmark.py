"""Freeze an AI4Privacy detection benchmark, negatives included.

A holdout capped at N records is not the same benchmark as one holding N
records the editor must rewrite: once documents with nothing to rewrite are
evaluation records like any other, a flat cap cuts a mixture whose composition
nobody chose. This command pins both halves instead -- a contiguous prefix of
one source file, read in order and cut once the requested number of records
carrying targeted PII have been collected, keeping every edit-free document
that falls inside that prefix.

The prefix is corpus-representative by construction, so no sampling seed enters
the benchmark's identity, and the only records it excludes are those the parser
genuinely cannot read.

What is written is the list of source record ids, not a copy of the records. A
taxonomy change then alters how a record is *scored* and can never alter *which*
records the benchmark holds -- the failure that made two AI4Privacy runs
non-comparable without either of them saying so.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download

from ..external_pii import RECORD_KINDS
from ..pii_masking import DATASET_NAME, PINNED_REVISION, AI4PrivacyEvalDataset

DEFAULT_DATA_FILE = "data/train/1english_openpii_30k.jsonl"
DEFAULT_OUTPUT = "config/benchmarks/ai4privacy_english_10k_holdout.txt"
DEFAULT_TARGETED_SAMPLES = 10_000


def build_membership(
    *,
    dataset_name: str = DATASET_NAME,
    revision: str = PINNED_REVISION,
    data_file: str = DEFAULT_DATA_FILE,
    language: str | None = "English",
    targeted_samples: int = DEFAULT_TARGETED_SAMPLES,
    cache_dir: str | None = None,
) -> tuple[list[str], dict[str, int]]:
    """Return the pinned record ids and the composition they realize."""
    if targeted_samples < 1:
        raise ValueError("targeted_samples must be positive")
    local_path = hf_hub_download(
        repo_id=dataset_name,
        filename=data_file,
        repo_type="dataset",
        revision=revision,
        cache_dir=cache_dir,
    )
    record_ids: list[str] = []
    counts: Counter[str] = Counter()
    with Path(local_path).open("r", encoding="utf-8") as handle:
        for source_index, line in enumerate(handle):
            if not line.strip():
                continue
            counts["source_records_read"] += 1
            try:
                row = json.loads(line)
                record = AI4PrivacyEvalDataset._parse_record(
                    row, source_file=data_file, source_index=source_index
                )
            except (json.JSONDecodeError, ValueError, AttributeError):
                # Upstream placeholder substitution leaks into a handful of
                # values, leaving offsets pointing at text the value no longer
                # matches. Unreadable, so excluded rather than filtered.
                counts["malformed_records_skipped"] += 1
                continue
            if language is not None and record.get("language") != language:
                counts["other_language_records_skipped"] += 1
                continue
            record_ids.append(str(record["source_id"]))
            counts[f"{record['kind']}_records"] += 1
            if counts["targeted_records"] >= targeted_samples:
                break
    if counts["targeted_records"] < targeted_samples:
        raise ValueError(
            f"{data_file} holds {counts['targeted_records']} records with "
            f"targeted PII, fewer than the requested {targeted_samples}"
        )
    counts["total_records"] = len(record_ids)
    return record_ids, dict(counts)


def render_manifest(
    record_ids: list[str],
    counts: dict[str, int],
    *,
    dataset_name: str,
    revision: str,
    data_file: str,
    language: str | None,
    targeted_samples: int,
) -> str:
    """Render the header the loader checks its task against, then the ids."""
    header = {
        "dataset": dataset_name,
        "revision": revision,
        "data_file": data_file,
        "language": language or "any",
        "selection": (
            f"source-file prefix, cut at {targeted_samples} targeted records"
        ),
        **{key: counts.get(key, 0) for key in (f"{k}_records" for k in RECORD_KINDS)},
        "total_records": counts["total_records"],
        "source_records_read": counts["source_records_read"],
        "malformed_records_skipped": counts.get("malformed_records_skipped", 0),
        "other_language_records_skipped": counts.get(
            "other_language_records_skipped", 0
        ),
        "built_by": "python -m src.edit_regen.data.commands.build_ai4privacy_benchmark",
    }
    lines = [f"# {key}: {value}" for key, value in header.items()]
    lines.extend(record_ids)
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-name", default=DATASET_NAME)
    parser.add_argument("--revision", default=PINNED_REVISION)
    parser.add_argument("--data-file", default=DEFAULT_DATA_FILE)
    parser.add_argument(
        "--language", default="English",
        help="Keep only this language; pass an empty string for every language.",
    )
    parser.add_argument(
        "--targeted-samples", type=int, default=DEFAULT_TARGETED_SAMPLES,
        help="Records carrying targeted PII to collect before cutting the "
             "prefix (default: %(default)s).",
    )
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists() and not args.force:
        raise SystemExit(f"{output} exists; pass --force to rebuild it")

    language = args.language or None
    record_ids, counts = build_membership(
        dataset_name=args.dataset_name,
        revision=args.revision,
        data_file=args.data_file,
        language=language,
        targeted_samples=args.targeted_samples,
        cache_dir=args.cache_dir,
    )
    manifest = render_manifest(
        record_ids, counts,
        dataset_name=args.dataset_name,
        revision=args.revision,
        data_file=args.data_file,
        language=language,
        targeted_samples=args.targeted_samples,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(manifest, encoding="utf-8")

    total = counts["total_records"]
    print(f"Wrote {output} ({total:,} records)")
    for kind in RECORD_KINDS:
        held = counts.get(f"{kind}_records", 0)
        print(f"  {kind:<16} {held:>7,}  ({held / total:.1%})")
    print(
        f"  read {counts['source_records_read']:,} source records, "
        f"excluded {counts.get('malformed_records_skipped', 0):,} malformed"
        + (
            f", {counts['other_language_records_skipped']:,} other-language"
            if counts.get("other_language_records_skipped")
            else ""
        )
    )


if __name__ == "__main__":
    main()
