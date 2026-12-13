"""Audit saved benchmark inputs against original documents before gold cleanup."""

from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from uuid import uuid4

from .gold_label import relabel_record
from .registry import EVAL_BENCHMARK_NAMES, SPEC_BY_NAME
from .selection import CACHE_DIR as SELECTION_CACHE_DIR
from .selection import FINGERPRINT_POLICY, policy_info, record_fingerprint
from ..common.paths import BENCHMARKS_DIR, OUTPUTS_DIR, split_scrubbed_stem

# One row per (benchmark, system), keyed on both files' stat and the fingerprint code: the audit reads every scrubbed
# file in full, which is threshold-independent work the notebook used to redo on every run.
CACHE_DIR = SELECTION_CACHE_DIR / "population_audit_v1"


@lru_cache(maxsize=1)
def _code_digest():
    root = Path(__file__).parent
    code = b"".join(p.read_bytes() for p in (Path(__file__), root / "gold_label.py"))
    return hashlib.sha256(code + policy_info()["code_sha256"].encode()).hexdigest()


def _stat(path):
    stat = Path(path).stat()
    return [str(Path(path).resolve()), stat.st_size, stat.st_mtime_ns]


def _cached(cache_dir, name, key, compute):
    """`compute()` under `key`, stored as JSON in `cache_dir` (no cache when `cache_dir` is None)."""
    if cache_dir is None:
        return compute()
    path = Path(cache_dir) / f"{name}.{hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]}.json"
    if path.exists():
        cached = json.loads(path.read_text())
        if cached.get("key") == key:
            return cached["value"]
    value = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{uuid4().hex}.partial")
    temporary.write_text(json.dumps(dict(key=key, value=value)) + "\n")
    temporary.replace(path)
    return value


def inventory(path, benchmark):
    raw, normalized, transitions = Counter(), Counter(), Counter()
    with Path(path).open() as stream:
        for index, line in enumerate(stream):
            record = json.loads(line)
            sample = str(record.get("sample_id", index))
            raw[sample, record_fingerprint(record, benchmark, normalize=False)] += 1
            normalized[sample, record_fingerprint(record, benchmark)] += 1
            mapped, _ = relabel_record(record, benchmark)
            for old, new in zip(record.get("spans") or (), mapped.get("spans") or ()):
                if old.get("label") != new.get("label"):
                    transitions[
                        json.dumps(
                            [
                                old.get("source_label"),
                                old.get("label"),
                                new.get("label"),
                            ]
                        )
                    ] += 1
    return raw, normalized, transitions


def _compare(path, benchmark, original, reference_ok):
    """Audit fields of one complete scrubbed file against the original inventory."""
    raw, normalized, _ = original
    run_raw, run_normalized, run_transitions = inventory(path, benchmark)
    missing, extra = (
        normalized - run_normalized,
        run_normalized - normalized,
    )
    return dict(
        documents=sum(run_normalized.values()),
        raw_missing=sum((raw - run_raw).values()),
        raw_extra=sum((run_raw - raw).values()),
        normalized_missing=sum(missing.values()),
        normalized_extra=sum(extra.values()),
        label_transitions=dict(run_transitions),
        mismatch_examples=[
            dict(sample_id=k[0], fingerprint=k[1], count=v)
            for k, v in list((missing + extra).items())[:10]
        ],
        status=(
            "resolved"
            if not missing and not extra and reference_ok
            else "error"
        ),
    )


def audit_runs(
    paths,
    systems,
    *,
    benchmarks=EVAL_BENCHMARK_NAMES,
    documents_dir=BENCHMARKS_DIR,
    output=OUTPUTS_DIR / "benchmark_replacement_population_errors.json",
    cache_dir=CACHE_DIR,
):
    from .eval import is_complete

    paths = {(p.parent.name, split_scrubbed_stem(p)[1]): p for p in paths}
    rows = []
    for benchmark in benchmarks:
        original = Path(documents_dir) / benchmark / "documents.jsonl"
        base_key = dict(code=_code_digest(), fingerprint_policy=FINGERPRINT_POLICY, original=_stat(original),
                        expected_documents=SPEC_BY_NAME[benchmark].expected_documents)

        @lru_cache(maxsize=1)
        def original_inventory():
            return inventory(original, benchmark)

        def original_summary():
            _, normalized, transitions = original_inventory()
            return dict(expected=sum(normalized.values()), transitions=dict(transitions))

        summary = _cached(cache_dir, f"{benchmark}.original", base_key, original_summary)
        expected, transitions = summary["expected"], summary["transitions"]
        reference_ok = SPEC_BY_NAME[benchmark].expected_documents in (None, expected)
        for system in sorted(systems):
            path = paths.get((benchmark, system))
            row = dict(
                benchmark=benchmark,
                scrubber=system,
                original_documents=expected,
                original_label_transitions=dict(transitions),
            )
            if path is None or not is_complete(path):
                row["status"] = "missing" if path is None else "incomplete"
            else:
                row.update(_cached(cache_dir, f"{benchmark}.{system}", dict(base_key, run=_stat(path)),
                                   lambda: _compare(path, benchmark, original_inventory(), reference_ok)))
            rows.append(row)
    report = dict(
        fingerprint_policy=FINGERPRINT_POLICY,
        status="error" if any(r["status"] == "error" for r in rows) else "resolved",
        runs=rows,
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    if report["status"] == "error":
        raise ValueError(
            f"Unresolved original annotation/population mismatches; see {output}"
        )
    return report
