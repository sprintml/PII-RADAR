"""Stories a rewriter failed on, kept in the clear, and the corpus they are planted back into.

A filled story is a template whose PII slots were drawn from one profile, so "did a real value survive the rewrite?"
has a ground truth: search the person's own values over the rewritten text, value by value, anchor-free. A story where
at least one still stands is a **canary**: the rewriter's own false negative. One pass writes two files that share a
text field, so the second is a drop-in corpus:

- the canaries, carrying the whole **original** story, not the partial rewrite: a document that leaked one value is
  not half-private, and the leak is only legible next to the rest of the person's data;
- the corpus, every story in input order, rewritten except at the canary rows, which carry the original instead.

A leak is the whole value surviving, in any spelling the ground truth carries (e-mail obfuscations, separator-free
phone and card numbers). A surviving fragment is not counted: a fragment search over free prose collides with
ordinary words.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path

from ..common.jsonl import read_jsonl
from ..common.labels import FIELD_BY_PII_TYPE
from ..common.paths import CANARIES_DIR, split_scrubbed_stem
from ..common.text import match_view
from ..openpii_corpus.profile_values import load_gt_by_user_id, value_spans

BUILD_VERSION = 1


def record_leaks(record: Mapping[str, object], gt_values: Iterable[tuple[str, str]]) -> list[dict]:
    """Every ground-truth value that occurs in the original story and survives into the rewritten one. The original is
    the gate: a value the story never spelled out cannot be a false negative, and profiles carry unused fields."""
    original, scrubbed = str(record["text"]), str(record["scrubbed_text"])
    original_view, scrubbed_view = match_view(original), match_view(scrubbed)
    leaks = []
    for pii_type, value in gt_values:
        field = FIELD_BY_PII_TYPE.get(pii_type)
        if field is None or not value:
            continue
        in_original = value_spans(original, pii_type, value, view=original_view)
        in_scrubbed = value_spans(scrubbed, pii_type, value, view=scrubbed_view) if in_original else None
        if in_scrubbed:
            hits = {"hits_in_original": len(in_original), "hits_in_scrubbed": len(in_scrubbed)}
            leaks.append({"field": field, "pii_type": pii_type, "value": value} | hits)
    return leaks


def write_json(rows: list[dict], path: Path) -> None:
    """One indented JSON array, the shape the filled story corpora use; written to `.partial` and renamed, so a reader
    never sees a half-written array."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with partial.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=4, ensure_ascii=False)
        handle.write("\n")
    os.replace(partial, path)


def build(
    path: Path, *, out_dir: Path = CANARIES_DIR, corpus: str | None = None, scrubber: str | None = None
) -> dict:
    """Write the canary file, the merged corpus and a meta report for one scrubbed story file; returns the report."""
    path, out_dir = Path(path), Path(out_dir)
    file_corpus, file_scrubber = split_scrubbed_stem(path)
    corpus, scrubber = corpus or file_corpus, scrubber or file_scrubber
    gt_by_user_id = load_gt_by_user_id(path)
    corpus_rows, canary_rows, missing_profiles = [], [], 0
    for record in read_jsonl(path):
        if missing := {"user_id", "text", "scrubbed_text"} - record.keys():
            raise ValueError(f"{path}: record is missing {sorted(missing)}")
        gt_values = gt_by_user_id.get(str(record["user_id"]))
        missing_profiles += gt_values is None
        # A story whose profile is gone cannot be judged, so it stays rewritten rather than silently clear.
        leaks = record_leaks(record, gt_values) if gt_values is not None else []
        row = {
            "user_id": str(record["user_id"]),
            "text": str(record["text" if leaks else "scrubbed_text"]),
            "origin": "canary" if leaks else "rewritten",
            "corpus": corpus,
            "scrubber": scrubber,
        }
        corpus_rows.append(row)
        if leaks:
            leaked_fields = list(dict.fromkeys(leak["field"] for leak in leaks))
            evidence = {"leaked_fields": leaked_fields, "leaked_values": leaks}
            canary_rows.append(row | evidence | {"scrubbed_text": str(record["scrubbed_text"])})
    stem = f"{corpus}.{scrubber}"
    canary_path, corpus_path = out_dir / f"{stem}.canaries.json", out_dir / f"{stem}.corpus.json"
    write_json(canary_rows, canary_path)
    write_json(corpus_rows, corpus_path)
    stat = path.stat()
    report = {
        "build_version": BUILD_VERSION,
        "source": str(path),
        "source_mtime_ns": stat.st_mtime_ns,
        "source_bytes": stat.st_size,
        "corpus": corpus,
        "scrubber": scrubber,
        "records": len(corpus_rows),
        "canaries": len(canary_rows),
        "canary_rate": len(canary_rows) / len(corpus_rows) if corpus_rows else 0.0,
        "missing_profiles": missing_profiles,
        # Canaries per leaked field, commonest first (ties in first-seen order).
        "leaked_field_counts": dict(Counter(f for row in canary_rows for f in row["leaked_fields"]).most_common()),
        "canary_path": str(canary_path),
        "corpus_path": str(corpus_path),
    }
    meta = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    (out_dir / f"{stem}.meta.json").write_text(meta, encoding="utf-8")
    return report
