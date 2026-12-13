"""Character-score ablation of category filtering and gold cleanup.

All policies score the same reconstructed predictions in one pass. No model is run.
The raw policy retains every exported gold span, including unknown label names.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

import pandas as pd

from . import selection
from .gold_anchor import anchor_record
from .kind_scope import claimed_scope
from .labels import PII_KINDS
from .registry import SINGLE_PERSON_BENCHMARKS
from ..common.paths import BENCHMARK_EVAL_DIR, split_scrubbed_stem

POLICIES = ("claimed_anchored", "all_anchored", "all_raw")


def character_counts(record, selected, kinds=None):
    """Label-agnostic character counts; None means every label, not PII_KINDS."""
    length = len(record["text"])
    gold, ignored = [], []
    for span in record.get("spans", []):
        target = gold if kinds is None or span["label"] in kinds else ignored
        target.append((int(span["start"]), int(span["end"])))
    ignored.extend((int(s["start"]), int(s["end"])) for s in record.get("ignore_spans", []))
    g = selection._positions(gold, length)
    ignore = selection._positions(ignored, length) - g
    p = selection._positions(selected, length) - ignore
    return {"char_tp": len(g & p), "char_fp": len(p - g), "char_fn": len(g - p),
            "gold_chars": len(g), "gold_spans": len(set(gold))}


def evaluate_file(path: Path, *, copy_threshold=0.5, force=False,
                  cache_dir=BENCHMARK_EVAL_DIR / "selection_scope_audit"):
    """Score all rows; keep verified, estimated and unavailable tracks distinct."""
    path = Path(path)
    benchmark, scrubber = path.parent.name, split_scrubbed_stem(path)[1]
    stat = path.stat()
    header = {"source": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
              "selection": selection.policy_info(), "copy_threshold": copy_threshold,
              "audit_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    target = cache_dir / f"{benchmark}.{scrubber}.json"
    if not force and target.exists():
        cached = json.loads(target.read_text())
        if cached["header"] == header:
            return cached
    kinds = claimed_scope(scrubber, PII_KINDS)
    totals = {(policy, track): Counter() for policy in POLICIES
              for track in ("verified", "estimated", "unavailable")}
    failures = Counter()
    with path.open() as source:
        for line in source:
            record = json.loads(line)
            anchored, _ = anchor_record(record, benchmark)
            try:
                result = selection.reconstruct(record, scrubber, copy_threshold=copy_threshold)
                track = "verified" if result.verified else "estimated"
                intervals = result.intervals
                if result.reason:
                    failures[result.reason] += 1
            except ValueError as error:
                track, intervals = "unavailable", ()
                failures[str(error)] += 1
            # Invalid gold must fail this audit rather than silently remove a document.
            for policy, gold, scope in (("claimed_anchored", anchored, kinds),
                                         ("all_anchored", anchored, None), ("all_raw", record, None)):
                counts = character_counts(gold, intervals, scope)
                totals[policy, track].update(counts)
                totals[policy, track]["records"] += 1
    if (path.stat().st_size, path.stat().st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
        raise RuntimeError(f"Input changed during audit: {path}")
    rows = []
    for policy in POLICIES:
        denominator = sum(totals[policy, t]["gold_chars"] for t in ("verified", "estimated", "unavailable"))
        verified = totals[policy, "verified"]
        unknown_gold = denominator - verified["gold_chars"]
        for track in ("verified", "estimated", "unavailable"):
            counts = totals[policy, track]
            metrics = selection.rates(counts, complete_gold=benchmark not in SINGLE_PERSON_BENCHMARKS)
            rows.append({"benchmark": benchmark, "scrubber": scrubber, "policy": policy, "track": track,
                         **{k: counts[k] for k in ("records", "gold_spans", "gold_chars", "char_tp", "char_fp", "char_fn")},
                         **{k: (float("nan") if track == "unavailable" else v)
                            for k, v in metrics.items() if k.startswith("char_")},
                         "all_records_gold_chars": denominator,
                         "full_recall_lower": verified["char_tp"] / denominator if denominator else float("nan"),
                         "full_recall_upper": (verified["char_tp"] + unknown_gold) / denominator if denominator else float("nan")})
    result = {"header": header, "rows": rows, "failures": dict(failures)}
    cache_dir.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".partial")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(target)
    return result


def summary_frame(results):
    return pd.DataFrame(row for result in results for row in result["rows"])
