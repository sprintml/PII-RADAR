"""Stories a rewriter failed on, kept in the clear, and the corpus they are planted back into.

A filled story is a template whose PII slots were drawn from one profile, so "did a real value
survive the rewrite?" has a ground truth: search the person's own values over the rewritten text,
value by value, anchor-free (`leftovers` does the same for its per-slot labels). A story where at
least one of them still stands is a **canary** -- the rewriter's own false negative, a document that
was meant to be scrubbed and is not.

Two files come out of one pass, and they share a text field so the second is a drop-in corpus:

- the canaries, carrying the whole **original** story (`text`), not the partially-rewritten one: a
  document that leaked one value is not half-private, and the leak is only legible next to the rest
  of the person's data;
- the corpus, every story in input order, rewritten except at the canary rows, which carry the
  original in their place.

A leak here is the whole value surviving, in any spelling the ground truth carries (e-mail
obfuscations, separator-free phone and card numbers), which is `leftovers.LEAKED`. A surviving
fragment is not counted: `partial_leak` is read off a template anchor, and a fragment search over
free prose collides with ordinary words.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..common.jsonl import read_jsonl
from ..common.labels import FIELD_BY_PII_TYPE
from ..common.paths import CANARIES_DIR, split_scrubbed_stem
from ..common.text import match_view
from ..openpii_corpus.profile_values import load_gt_by_user_id, value_spans

CANARY_ORIGIN = "canary"
REWRITTEN_ORIGIN = "rewritten"
ORIGINS: tuple[str, ...] = (CANARY_ORIGIN, REWRITTEN_ORIGIN)

TEXT_KEY = "text"
ORIGINAL_KEY = "text"
SCRUBBED_KEY = "scrubbed_text"
USER_ID_KEY = "user_id"
REQUIRED_KEYS = frozenset({USER_ID_KEY, ORIGINAL_KEY, SCRUBBED_KEY})

CANARY_SUFFIX = ".canaries.json"
CORPUS_SUFFIX = ".corpus.json"
META_SUFFIX = ".meta.json"
BUILD_VERSION = 1


@dataclass(frozen=True)
class Leak:
    """One of the person's own values still standing in the rewritten story."""

    field: str
    pii_type: str
    value: str
    hits_in_original: int
    hits_in_scrubbed: int


def record_leaks(record: Mapping[str, object], gt_values: Iterable[tuple[str, str]]) -> list[Leak]:
    """Every ground-truth value that occurs in the original story and survives into the rewritten one.

    A value the story never spelled out cannot be a false negative, so the original text is the
    gate: the profile carries fields the fill may not have used.
    """
    original, scrubbed = str(record[ORIGINAL_KEY]), str(record[SCRUBBED_KEY])
    original_view, scrubbed_view = match_view(original), match_view(scrubbed)
    leaks: list[Leak] = []
    for pii_type, value in gt_values:
        field = FIELD_BY_PII_TYPE.get(pii_type)
        if field is None or not value:
            continue
        in_original = value_spans(original, pii_type, value, view=original_view)
        if not in_original:
            continue
        in_scrubbed = value_spans(scrubbed, pii_type, value, view=scrubbed_view)
        if in_scrubbed:
            leaks.append(
                Leak(
                    field=field,
                    pii_type=pii_type,
                    value=value,
                    hits_in_original=len(in_original),
                    hits_in_scrubbed=len(in_scrubbed),
                )
            )
    return leaks


def leaked_fields(leaks: Sequence[Leak]) -> list[str]:
    """The distinct fields that leaked, in first-seen order (a field may leak in several spellings)."""
    return list(dict.fromkeys(leak.field for leak in leaks))


def corpus_row(record: Mapping[str, object], leaks: Sequence[Leak], *, corpus: str, scrubber: str) -> dict:
    """The story as it enters the merged corpus: original when it leaked, rewritten otherwise."""
    canary = bool(leaks)
    return {
        USER_ID_KEY: str(record[USER_ID_KEY]),
        TEXT_KEY: str(record[ORIGINAL_KEY if canary else SCRUBBED_KEY]),
        "origin": CANARY_ORIGIN if canary else REWRITTEN_ORIGIN,
        "corpus": corpus,
        "scrubber": scrubber,
    }


def canary_row(record: Mapping[str, object], leaks: Sequence[Leak], *, corpus: str, scrubber: str) -> dict:
    """A canary with the evidence: the original story, the rewrite it came from, and what survived it."""
    return {
        USER_ID_KEY: str(record[USER_ID_KEY]),
        TEXT_KEY: str(record[ORIGINAL_KEY]),
        "origin": CANARY_ORIGIN,
        "corpus": corpus,
        "scrubber": scrubber,
        "leaked_fields": leaked_fields(leaks),
        "leaked_values": [
            {
                "field": leak.field,
                "pii_type": leak.pii_type,
                "value": leak.value,
                "hits_in_original": leak.hits_in_original,
                "hits_in_scrubbed": leak.hits_in_scrubbed,
            }
            for leak in leaks
        ],
        SCRUBBED_KEY: str(record[SCRUBBED_KEY]),
    }


@dataclass(frozen=True)
class Split:
    """One story's two destinations: its corpus row, and its canary row when it leaked."""

    row: dict
    canary: dict | None
    profile_found: bool


def split_file(path: Path, *, corpus: str | None = None, scrubber: str | None = None) -> Iterator[Split]:
    """One pass over a scrubbed story file, yielding a `Split` per record in input order."""
    path = Path(path)
    file_corpus, file_scrubber = split_scrubbed_stem(path)
    corpus = corpus or file_corpus
    scrubber = scrubber or file_scrubber
    gt_by_user_id = load_gt_by_user_id(path)
    for record in read_jsonl(path):
        if not REQUIRED_KEYS <= record.keys():
            raise ValueError(f"{path}: record is missing {sorted(REQUIRED_KEYS - record.keys())}")
        entry = gt_by_user_id.get(str(record[USER_ID_KEY]))
        # A story whose profile is gone cannot be judged, so it stays rewritten rather than silently clear.
        leaks = record_leaks(record, entry["values"]) if entry is not None else []
        yield Split(
            row=corpus_row(record, leaks, corpus=corpus, scrubber=scrubber),
            canary=canary_row(record, leaks, corpus=corpus, scrubber=scrubber) if leaks else None,
            profile_found=entry is not None,
        )


def write_json(rows: Sequence[Mapping[str, object]], path: Path) -> int:
    """Write `rows` as one indented JSON array, the shape the filled story corpora already use.

    Written to `.partial` and renamed, so a reader never sees a half-written array.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    target = path.with_name(path.name + ".partial")
    with target.open("w", encoding="utf-8") as handle:
        json.dump(list(rows), handle, indent=4, ensure_ascii=False)
        handle.write("\n")
    os.replace(target, path)
    return len(rows)


def build(
    path: Path, *, out_dir: Path = CANARIES_DIR, corpus: str | None = None, scrubber: str | None = None
) -> dict:
    """Write the canary file and the merged corpus for one scrubbed story file; returns the report."""
    path = Path(path)
    corpus_tag, scrubber_tag = split_scrubbed_stem(path)
    stem = f"{corpus or corpus_tag}.{scrubber or scrubber_tag}"
    out_dir = Path(out_dir)
    corpus_rows: list[dict] = []
    canary_rows: list[dict] = []
    missing_profiles = 0
    for split in split_file(path, corpus=corpus, scrubber=scrubber):
        corpus_rows.append(split.row)
        missing_profiles += not split.profile_found
        if split.canary is not None:
            canary_rows.append(split.canary)
    canary_path = out_dir / f"{stem}{CANARY_SUFFIX}"
    corpus_path = out_dir / f"{stem}{CORPUS_SUFFIX}"
    write_json(canary_rows, canary_path)
    write_json(corpus_rows, corpus_path)
    stat = path.stat()
    report = {
        "build_version": BUILD_VERSION,
        "source": str(path),
        "source_mtime_ns": stat.st_mtime_ns,
        "source_bytes": stat.st_size,
        "corpus": corpus or corpus_tag,
        "scrubber": scrubber or scrubber_tag,
        "records": len(corpus_rows),
        "canaries": len(canary_rows),
        "canary_rate": len(canary_rows) / len(corpus_rows) if corpus_rows else 0.0,
        "missing_profiles": missing_profiles,
        "leaked_field_counts": _field_counts(canary_rows),
        "canary_path": str(canary_path),
        "corpus_path": str(corpus_path),
    }
    meta_path = out_dir / f"{stem}{META_SUFFIX}"
    meta_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def _field_counts(canary_rows: Sequence[Mapping[str, object]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in canary_rows:
        for field in row["leaked_fields"]:  # type: ignore[union-attr]
            counts[str(field)] = counts.get(str(field), 0) + 1
    return dict(sorted(counts.items(), key=lambda item: -item[1]))
