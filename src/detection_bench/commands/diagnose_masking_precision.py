"""Diagnose RADAR's masking precision on the complete-gold benchmarks: every false positive, with its causes.

    python -m src.detection_bench.commands.diagnose_masking_precision run --workers 16
    python -m src.detection_bench.commands.diagnose_masking_precision run --limit 400       # smoke run, its own output folder
    python -m src.detection_bench.commands.diagnose_masking_precision check-gate-offsets

`run` re-derives the gate selection of `pii_radar` at each copy threshold exactly as
`notebooks/benchmark_eval.ipynb` scores it (`selection.reconstruct`, claimed scope, own evidence), keeps the units
`mask_coverage.record_counts` counts and discards (`src/detection_bench/benchmarks/precision_diagnosis.py`), and reconciles every
document with the mask-coverage cache of that threshold. The cache is located by the header `selection.evaluate_file`
would write and is only read, never rewritten; without a current one the document is checked against an in-memory
`record_counts` instead and the manifest says so. Frames + manifest land in
`data/detection_bench/eval/benchmarks/precision_diagnosis/` (`limit<N>/` for a smoke run), read by
`notebooks/masking_precision_diagnosis.ipynb`.

`check-gate-offsets` re-tokenises every document with the export's own tokenizer, cut into pieces as the scrub run
cut them (`pii_detect.radar.piece_bounds`), and checks that every stored gate triple is a real token of its piece:
a drifted offset would put the selection next to the characters the gate meant.

Heavy (Nemotron alone is 100k documents): run both through `bash_scripts/detection_bench/diagnose_masking_precision.sbatch`.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
from typing import Annotated

from src.detection_bench.common.env import load_project_env

load_project_env()

import pandas as pd
import typer

from src.detection_bench.benchmarks import precision_diagnosis as diag
from src.detection_bench.benchmarks import selection
from src.detection_bench.benchmarks.copy_thresholds import parse_gate
from src.detection_bench.benchmarks.kind_scope import claimed_scope
from src.detection_bench.benchmarks.labels import PII_KINDS
from src.detection_bench.benchmarks.mask_coverage import record_counts
from src.detection_bench.common.paths import BENCHMARK_EVAL_DIR, REPO_ROOT, SCRUBBED_DIR
from src.detection_bench.pii_detect.radar import COPY_PROBABILITIES_COLUMN, DEFAULT_MAX_DOCUMENT_TOKENS
from src.radar.hub.releases import EXPORTS

app = typer.Typer(add_completion=False)

SYSTEM = "pii_radar"
BENCHMARKS = ("nemotron_test", "pii_masking_300k_validation", "redact_full")
THRESHOLDS = (0.95, 0.7, 0.5)
OUT_DIR = BENCHMARK_EVAL_DIR / "precision_diagnosis"
SHARD_DIR = "shards"
MANIFEST = "manifest.json"
GATE_OFFSETS = "gate_offsets.json"
SHARD_BYTES = 32 << 20
# The export of revision `pii_radar`, where `src.radar.hub.export` writes it under this repository's root.
MODEL_DIR = REPO_ROOT / EXPORTS / "PII-RADAR-pii_radar"
# Frames written per shard and merged; the two counters are summed over shards, the rest concatenated.
ROW_FRAMES = ("documents", "fp_runs", "fp_tokens", "gold_spans")
COUNTER_FRAMES = {"distance": ["bucket", "p_bin"], "annotations": ["key", "label", "status", "unit"]}
# Document metadata kept per row, from whichever of the benchmark's own keys holds it.
META_FIELDS = MappingProxyType({
    "format": ("document_format", "format"),
    "domain": ("domain",),
    "density": ("density",),
    "adjacency": ("adjacency",),
    "locale": ("locale",),
})
MASK_COVERAGE_POLICY = "mask_coverage_v1"


def scrubbed_path(benchmark: str, system: str = SYSTEM) -> Path:
    return SCRUBBED_DIR / benchmark / f"documents.{system}.jsonl"


def cache_header(path: Path, threshold: float, kinds: frozenset[str]) -> dict:
    """The header `selection.evaluate_file` writes for this file and threshold under claimed-scope mask coverage."""
    stat = path.stat()
    return {**selection.policy_info(), "mode": "selection", "path": str(path.resolve()), "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns, "kinds": sorted(kinds), "supported_types_only": True, "limit": None,
            "scope_systems": [], "explicit_scope": False, "scoring_policy": MASK_COVERAGE_POLICY,
            "copy_threshold": threshold}


def cache_files(path: Path, header: Mapping[str, object], cache_dir: Path = selection.CACHE_DIR) -> tuple[Path, Path]:
    """`(summary, records)` paths `selection.evaluate_file` names for `header` (same stem hash)."""
    benchmark, system = path.parent.name, path.stem.rsplit(".", 1)[1]
    identity = {k: header[k] for k in ("kinds", "scope_systems", "explicit_scope", "copy_threshold", "scoring_policy")}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    stem = f"{benchmark}.{system}.full.{digest}"
    folder = cache_dir / MASK_COVERAGE_POLICY
    return folder / f"{stem}.json", folder / f"{stem}.jsonl.gz"


def find_cache(path: Path, threshold: float, kinds: frozenset[str], lines: int,
               cache_dir: Path = selection.CACHE_DIR) -> tuple[Path | None, str]:
    """The records file of a current cache whose rows align one to one with the input lines, or why there is none."""
    header = cache_header(path, threshold, kinds)
    summary_path, records_path = cache_files(path, header, cache_dir)
    if not summary_path.exists() or not records_path.exists():
        return None, f"missing {summary_path.name}"
    summary = json.loads(summary_path.read_text())
    if summary.get("header") != header:
        changed = sorted(k for k in header if summary.get("header", {}).get(k) != header[k])
        return None, f"stale {summary_path.name}: {changed}"
    if summary.get("failures") or sum(summary.get("records", {}).values()) != lines:
        return None, f"{summary_path.name} skips lines (failures {summary.get('failures')})"
    return records_path, f"current {summary_path.name}"


def line_offsets(path: Path) -> list[int]:
    """Byte offset of every line start, plus the file size."""
    offsets = [0]
    with path.open("rb") as stream:
        for line in stream:
            offsets.append(offsets[-1] + len(line))
    return offsets


def plan_shards(offsets: Sequence[int], shard_bytes: int, limit: int | None) -> list[tuple[int, int]]:
    """`(first, stop)` line ranges of about `shard_bytes` each over the first `limit` lines."""
    lines = len(offsets) - 1 if limit is None else min(limit, len(offsets) - 1)
    shards, first = [], 0
    while first < lines:
        stop = first + 1
        while stop < lines and offsets[stop] - offsets[first] < shard_bytes:
            stop += 1
        shards.append((first, stop))
        first = stop
    return shards


@dataclass(frozen=True)
class ShardTask:
    benchmark: str
    path: Path
    shard: int
    first: int
    stop: int
    byte_start: int
    thresholds: tuple[float, ...]
    kinds: frozenset[str]
    references: Mapping[float, Path | None]
    out_dir: Path


def cache_rows(path: Path, skip: int) -> Iterator[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            if index >= skip:
                yield json.loads(line)


def meta_columns(record: Mapping[str, object]) -> dict[str, object]:
    meta = record.get("meta") or {}
    return {f"meta_{name}": next((meta.get(key) for key in keys if meta.get(key) is not None), None)  # type: ignore[union-attr]
            for name, keys in META_FIELDS.items()}


def check_counts(where: str, mine: Mapping[str, int], reference: Mapping[str, int]) -> None:
    wrong = {k: (mine[k], reference.get(k)) for k in diag.RECONCILED_COUNTS if mine[k] != reference.get(k)}
    if wrong:
        raise RuntimeError(f"{where}: counts differ from the scorer {wrong}")


def diagnose_shard(task: ShardTask) -> dict:
    """Diagnose one line range; write its frames as parquet and return its reconciliation summary."""
    started = perf_counter()
    references = {t: cache_rows(p, task.first) for t, p in task.references.items() if p is not None}
    rows: dict[str, list[dict]] = {frame: [] for frame in ROW_FRAMES}
    counters: dict[str, Counter] = {frame: Counter() for frame in COUNTER_FRAMES}
    unavailable: Counter[float] = Counter()
    checked: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    with task.path.open("rb") as stream:
        stream.seek(task.byte_start)
        for line in range(task.first, task.stop):
            record = json.loads(stream.readline())
            where = f"{task.benchmark}:{line}"
            try:
                doc = diag.document_gold(record, task.benchmark, task.kinds)
                evidence = {t: selection.reconstruct(record, SYSTEM, copy_threshold=t, scoring_policy="mask_coverage")
                            for t in task.thresholds}
            except ValueError:
                # `evaluate_file` writes no cache row for such a line either, so no row is consumed.
                failures["value_error"] += 1
                continue
            for t, found in evidence.items():
                if not found.verified:
                    unavailable[t] += 1
            selections = {t: found.intervals for t, found in evidence.items() if found.verified}
            result = diag.diagnose_record(doc, selections, parse_gate(record.get(COPY_PROBABILITIES_COLUMN)))
            sample_id = str(record.get("sample_id", line))
            fingerprint = selection.record_fingerprint(record, task.benchmark)
            for t in task.thresholds:
                if t in references:
                    row = next(references[t])
                    if (row["id"], row["fingerprint"]) != (sample_id, fingerprint):
                        raise RuntimeError(f"{where}: cache row {row['id']!r} is not this document")
                    if row["track"] != ("verified" if t in selections else "unavailable"):
                        raise RuntimeError(f"{where}: cache track {row['track']} at {t}")
                    if t in selections:
                        check_counts(f"{where}@{t}", result.counts[t], row["counts"])
                        checked["cache"] += 1
                elif t in selections:
                    check_counts(f"{where}@{t}", result.counts[t],
                                 record_counts(record, task.benchmark, task.kinds, evidence[t]))
                    checked["record_counts"] += 1
            keys = dict(benchmark=task.benchmark, line=line)
            for t in selections:
                rows["documents"].append(dict(
                    **keys, sample_id=sample_id, threshold=t, language=doc.language, n_chars=len(doc.text),
                    **meta_columns(record), **result.counts[t],
                    **{f"raw_{k}": v for k, v in result.raw_counts[t].items()},
                    **{f"widened_{k}": v for k, v in result.widened_counts[t].items()},
                    absorbed_runs=result.absorbed[t],
                ))
            for frame, found in (("fp_runs", result.runs), ("fp_tokens", result.tokens),
                                 ("gold_spans", result.gold_spans)):
                rows[frame].extend({**keys, "language": doc.language, **row} for row in found)
            counters["distance"].update(result.profile)
            counters["annotations"].update(result.annotation_keys)
    written = {}
    for frame, found in rows.items():
        target = task.out_dir / SHARD_DIR / f"{task.benchmark}.{task.shard:03d}.{frame}.parquet"
        pd.DataFrame(found).to_parquet(target, index=False)
        written[frame] = len(found)
    for frame, columns in COUNTER_FRAMES.items():
        target = task.out_dir / SHARD_DIR / f"{task.benchmark}.{task.shard:03d}.{frame}.parquet"
        frame_rows = [dict(benchmark=task.benchmark, **dict(zip(columns, key)), n=n) for key, n in counters[frame].items()]
        pd.DataFrame(frame_rows, columns=["benchmark", *columns, "n"]).to_parquet(target, index=False)
    return dict(benchmark=task.benchmark, shard=task.shard, lines=task.stop - task.first, rows=written,
                unavailable={str(t): n for t, n in unavailable.items()}, checked=dict(checked),
                failures=dict(failures),
                seconds=round(perf_counter() - started, 1))


def merge(out_dir: Path) -> dict[str, int]:
    """Concatenate (row frames) or sum (counters) the shard frames into one parquet per frame."""
    sizes = {}
    shard_dir = out_dir / SHARD_DIR
    for frame in (*ROW_FRAMES, *COUNTER_FRAMES):
        parts = [pd.read_parquet(p) for p in sorted(shard_dir.glob(f"*.{frame}.parquet"))]
        merged = pd.concat([p for p in parts if not p.empty], ignore_index=True) if parts else pd.DataFrame()
        if frame in COUNTER_FRAMES and not merged.empty:
            merged = merged.groupby(["benchmark", *COUNTER_FRAMES[frame]], as_index=False, dropna=False)["n"].sum()
        if frame == "annotations" and not merged.empty:
            # Only the strings some false positive could be joined on; the full dictionary would dwarf the rest.
            runs = pd.read_parquet(out_dir / "fp_runs.parquet", columns=["benchmark", "run_key", "word_key"])
            wanted = pd.concat([runs[["benchmark", "run_key"]].set_axis(["benchmark", "key"], axis=1),
                                runs[["benchmark", "word_key"]].set_axis(["benchmark", "key"], axis=1)]).drop_duplicates()
            merged = merged.merge(wanted, on=["benchmark", "key"])
        merged.to_parquet(out_dir / f"{frame}.parquet", index=False)
        sizes[frame] = len(merged)
    shutil.rmtree(shard_dir)
    return sizes


def cache_totals(path: Path, header_threshold: float, kinds: frozenset[str]) -> dict[str, int] | None:
    summary_path, _ = cache_files(path, cache_header(path, header_threshold, kinds))
    if not summary_path.exists():
        return None
    counts = json.loads(summary_path.read_text())["counts"]
    total: Counter[str] = Counter()
    for track in ("verified", "estimated"):
        total.update(counts.get(track, {}))
    return {k: total[k] for k in diag.RECONCILED_COUNTS}


@app.command()
def run(
    workers: Annotated[int, typer.Option(help="Processes over the shards.")] = 16,
    copy_threshold: Annotated[list[float] | None, typer.Option(help="Copy thresholds (repeatable).")] = None,
    benchmark: Annotated[list[str] | None, typer.Option(help="Benchmarks (repeatable).")] = None,
    limit: Annotated[int | None, typer.Option(help="First N lines per benchmark (smoke run).")] = None,
    shard_mb: Annotated[int, typer.Option(help="Input megabytes per shard.")] = SHARD_BYTES >> 20,
    out: Annotated[Path, typer.Option(help="Output folder.")] = OUT_DIR,
) -> None:
    """Diagnose every false positive of the gate selection and reconcile each document with the scorer."""
    thresholds = tuple(copy_threshold or THRESHOLDS)
    benchmarks = tuple(benchmark or BENCHMARKS)
    out_dir = out if limit is None else out / f"limit{limit}"
    if (out_dir / SHARD_DIR).exists():
        shutil.rmtree(out_dir / SHARD_DIR)
    (out_dir / SHARD_DIR).mkdir(parents=True)
    kinds = frozenset(claimed_scope(SYSTEM, PII_KINDS))
    tasks, sources = [], {}
    for name in benchmarks:
        path = scrubbed_path(name)
        offsets = line_offsets(path)
        lines = len(offsets) - 1
        references, reasons = {}, {}
        for t in thresholds:
            references[t], reasons[str(t)] = find_cache(path, t, kinds, lines)
        stat = path.stat()
        sources[name] = dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns, lines=lines,
                             reference=reasons)
        typer.echo(f"{name}: {lines} lines; reference {reasons}")
        for shard, (first, stop) in enumerate(plan_shards(offsets, shard_mb << 20, limit)):
            tasks.append(ShardTask(name, path, shard, first, stop, offsets[first], thresholds, kinds, references,
                                   out_dir))
    tasks.sort(key=lambda task: task.stop - task.first, reverse=True)
    started = perf_counter()
    summaries = []
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(tasks)))) as pool:
        jobs = {pool.submit(diagnose_shard, task): task for task in tasks}
        for i, job in enumerate(as_completed(jobs), 1):
            summary = job.result()
            summaries.append(summary)
            typer.echo(f"{i}/{len(jobs)} {summary['benchmark']}#{summary['shard']}: {summary['lines']} lines, "
                       f"{summary['rows']['fp_runs']} runs, checked {summary['checked']}, {summary['seconds']} s")
    sizes = merge(out_dir)
    documents = pd.read_parquet(out_dir / "documents.parquet")
    totals = documents.groupby(["benchmark", "threshold"])[list(diag.RECONCILED_COUNTS)].sum()
    reconciled = {}
    for (name, t), row in totals.iterrows():
        mine = {k: int(row[k]) for k in diag.RECONCILED_COUNTS}
        if limit is None:
            cached = cache_totals(scrubbed_path(name), t, kinds)
            if cached is not None and cached != mine:
                raise RuntimeError(f"{name}@{t}: totals {mine} differ from the cache {cached}")
        reconciled[f"{name}@{t:g}"] = mine
    manifest = dict(system=SYSTEM, thresholds=thresholds, benchmarks=benchmarks, limit=limit, kinds=sorted(kinds),
                    sources=sources, policy=selection.policy_info(),
                    code_sha256=hashlib.sha256(Path(diag.__file__).read_bytes()).hexdigest(),
                    totals=reconciled, frames=sizes,
                    checked=dict(sum((Counter(s["checked"]) for s in summaries), Counter())),
                    unavailable=dict(sum((Counter(s["unavailable"]) for s in summaries), Counter())),
                    failures=dict(sum((Counter(s["failures"]) for s in summaries), Counter())),
                    seconds=round(perf_counter() - started, 1))
    (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    typer.echo(totals.assign(span_p=totals.span_tp / (totals.span_tp + totals.span_fp),
                             token_p=totals.token_tp / (totals.token_tp + totals.token_fp)).round(4).to_string())
    typer.echo(f"wrote {out_dir} {sizes} in {manifest['seconds']} s")


def piece_triples(text: str, tokenizer, max_tokens: int) -> set[tuple[int, int]]:
    """Every `(start, end)` token of `text` in document coordinates, cut into pieces as `RadarScrubber._pieces` cuts."""
    from src.detection_bench.pii_detect.radar import piece_bounds

    def offsets(piece: str) -> list[tuple[int, int]]:
        encoded = tokenizer(piece, add_special_tokens=False, return_offsets_mapping=True)
        return [(int(a), int(b)) for a, b in encoded["offset_mapping"]]

    starts = [a for a, _ in offsets(text)]
    found = set()
    for low, high in piece_bounds(text, starts, max_tokens):
        found.update((low + a, low + b) for a, b in offsets(text[low:high]))
    return found


@app.command("check-gate-offsets")
def check_gate_offsets(
    benchmark: Annotated[list[str] | None, typer.Option(help="Benchmarks (repeatable).")] = None,
    limit: Annotated[int | None, typer.Option(help="First N lines per benchmark.")] = None,
    model_dir: Annotated[Path, typer.Option(help="PII-RADAR export holding tokenizer.json.")] = MODEL_DIR,
    out: Annotated[Path, typer.Option(help="Output folder.")] = OUT_DIR,
) -> None:
    """Check that every stored gate triple is a real token `(start, end)` of the piece the scrub run cut."""
    # The export's own class; `AutoTokenizer` would first resolve the custom model config and ask to run its code.
    from transformers import Qwen2TokenizerFast

    tokenizer = Qwen2TokenizerFast.from_pretrained(str(model_dir))
    report = {}
    for name in benchmark or BENCHMARKS:
        tally: Counter[str] = Counter()
        examples = []
        with scrubbed_path(name).open() as stream:
            for line, raw in enumerate(stream):
                if limit is not None and line >= limit:
                    break
                record = json.loads(raw)
                text = str(record.get("text") or "")
                stored = [(int(a), int(b)) for a, b, _ in parse_gate(record.get(COPY_PROBABILITIES_COLUMN))]
                expected = piece_triples(text, tokenizer, DEFAULT_MAX_DOCUMENT_TOKENS)
                pieces = len(tokenizer(text, add_special_tokens=False)["input_ids"]) > DEFAULT_MAX_DOCUMENT_TOKENS
                wrong = [pair for pair in stored if pair not in expected]
                tally["documents"] += 1
                tally["multi_piece_documents"] += pieces
                tally["triples"] += len(stored)
                tally["mismatched_triples"] += len(wrong)
                tally["documents_with_mismatch"] += bool(wrong)
                if wrong and len(examples) < 20:
                    examples.append(dict(line=line, sample_id=record.get("sample_id"),
                                         pairs=[(a, b, text[a:b]) for a, b in wrong[:5]]))
        report[name] = dict(tally, examples=examples)
        typer.echo(f"{name}: {dict(tally)}")
    target = out / GATE_OFFSETS if limit is None else out / f"limit{limit}" / GATE_OFFSETS
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(dict(model_dir=str(model_dir), report=report), indent=2, ensure_ascii=False) + "\n")
    typer.echo(f"wrote {target}")


if __name__ == "__main__":
    app()
