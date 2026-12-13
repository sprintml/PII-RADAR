"""Offline rewriter estimates. Alignment is gold-blind; disclosure is a separate metric."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import difflib
import gzip
import hashlib
import itertools
import json
import math
import unicodedata
from pathlib import Path
from uuid import uuid4

import pandas as pd
from rapidfuzz.distance import Levenshtein

from . import entity_replacement as entity
from .gold_anchor import anchor_record
from .kind_scope import claimed_scope
from .labels import PII_KINDS
from .registry import EVAL_BENCHMARK_NAMES, SINGLE_PERSON_BENCHMARKS
from .replacement import reconstruct_replacement
from .selection import policy_info, record_fingerprint
from ..common.paths import BENCHMARKS_DIR, BENCHMARK_EVAL_DIR, OUTPUTS_DIR, split_scrubbed_stem

POLICY = "rewriter_output_v1"
CACHE_DIR = BENCHMARK_EVAL_DIR / POLICY
METRICS = (
    "token_precision",
    "token_recall",
    "token_f1",
    "entity_change_recall",
    "entity_strict_recall",
    "retained_whole_rate",
    "retained_partial_rate",
    "retained_all_units_rate",
    "no_detected_retention_rate",
)


# Rewriters whose saved outputs carry an output-confirmed `{original, replacement}` ledger besides the anonymizers
# and PII-RADAR: OpenPipe's Faker pass, the prompted LLMs' `_replace` twins and ShinrAI (`llm_replacements`).
LEDGER_REWRITERS = frozenset({"openpipe_radar", "gemma4_e4b_replace", "qwen38_27b_replace", "shinrai_pii"})


def included_system(system):
    # ShinrAI claims no passport or driver's-licence head; joining it would shrink every system's common categories.
    return system.startswith(("anonymizer_", "privasis_cleaner")) or system in {
        "radar_lora_2x",
        "radar_final",
        "pii_radar",
        "openpipe_radar",
        "gemma4_e4b_replace",
        "qwen38_27b_replace",
    }


@dataclass(frozen=True)
class Edits:
    positions: frozenset[int]
    inserted_tokens: int
    evidence: str
    reason: str = ""


@lru_cache(maxsize=8192)
def _normalized(text):
    # Alignment keys need no offset map. Build maps only inside changed blocks.
    return "".join(
        c
        for c in unicodedata.normalize("NFKD", text).casefold()
        if entity.substantive(c)
    )


def align(text, output, language=None, method="levenshtein"):
    """Gold-blind token alignment, refined to substantive source characters."""
    if _normalized(text) == _normalized(output):
        return Edits(frozenset(), 0, method)
    left = entity.lexical_tokens(text, language)
    right = entity.lexical_tokens(output, language)
    a = [_normalized(text[x:y]) for x, y in left]
    b = [_normalized(output[x:y]) for x, y in right]
    if method == "levenshtein":
        codes = Levenshtein.opcodes(a, b)
    elif method == "sequence_matcher":
        codes = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    else:
        raise ValueError(f"Unknown alignment method: {method}")
    # Consecutive replacement/deletion/insertion opcodes form a single edit block.
    # Refining them together prevents digit regrouping from becoming a fake edit.
    blocks = []
    for tag, i, j, k, l in codes:
        if tag == "equal":
            blocks.append((tag, i, j, k, l))
        elif blocks and blocks[-1][0] != "equal":
            _, start, _, target_start, _ = blocks.pop()
            blocks.append(
                ("replace" if j > start else "insert", start, j, target_start, l)
            )
        else:
            blocks.append((tag, i, j, k, l))
    positions, inserted = set(), 0
    for tag, i, j, k, l in blocks:
        if tag in ("replace", "delete"):
            x, y = left[i][0], left[j - 1][1]
            target = output[right[k][0] : right[l - 1][1]] if k < l else ""
            positions.update(entity.changed_positions(text[x:y], target, x))
            inserted += max(0, l - k - (j - i))
        elif tag == "insert":
            inserted += l - k
    return Edits(frozenset(positions), inserted, method)


def reconstruct(record, system):
    text, output = record.get("text"), record.get("scrubbed_text")
    if not isinstance(text, str) or not isinstance(output, str):
        raise ValueError("missing_text_or_output")
    if text == output:
        return Edits(frozenset(), 0, "unchanged_output")
    if system.startswith(("anonymizer_", "radar", "pii_radar")) or system in LEDGER_REWRITERS:
        # This evaluation scores saved outputs, not gate decisions. Prefer an
        # output-confirmed ledger; fall back to alignment if it cannot replay.
        replay_record = {
            k: v for k, v in record.items() if k != "radar_copy_probabilities"
        }
        evidence = reconstruct_replacement(replay_record, system)
        if evidence.verified:
            positions, inserted = set(), 0
            for a, b, value in evidence.operations:
                local = align(text[a:b], value, record.get("language"))
                positions.update(a + p for p in local.positions)
                inserted += local.inserted_tokens
            return Edits(frozenset(positions), inserted, "verified_replay")
        reason = evidence.reason
    else:
        reason = "no_operation_evidence"
    estimate = align(text, output, record.get("language"))
    return Edits(
        estimate.positions, estimate.inserted_tokens, "estimated_alignment", reason
    )


def _ratio(a, b):
    return a / b if b else math.nan


def rates(c):
    tp, fp, fn = (c.get(k, 0) for k in ("tp", "fp", "fn"))
    n = c.get("gold_entities", 0)
    return dict(
        token_precision=_ratio(tp, tp + fp),
        token_recall=_ratio(tp, tp + fn),
        token_f1=_ratio(2 * tp, 2 * tp + fp + fn),
        entity_change_recall=_ratio(c.get("entity_changed", 0), n),
        entity_strict_recall=_ratio(c.get("entity_strict", 0), n),
        retained_whole_rate=_ratio(c.get("retained_whole", 0), n),
        retained_partial_rate=_ratio(c.get("retained_partial", 0), n),
        retained_all_units_rate=_ratio(c.get("retained_all_units", 0), n),
        no_detected_retention_rate=_ratio(c.get("retained_none", 0), n),
    )


def _geometry(record):
    from .units import ScrubbedIndex
    from ..common.text import match_view
    from ..random_split.leak_metrics import ValueMatcher

    text, output = record["text"], record["scrubbed_text"]
    tokens = entity.lexical_tokens(text, record.get("language"))
    view = match_view(unicodedata.normalize("NFKC", output))
    return dict(
        tokens=tokens,
        token_positions=[
            {i for i in range(a, b) if entity.substantive(text[i])} for a, b in tokens
        ],
        output_tokens=len(entity.lexical_tokens(output, record.get("language"))),
        view=view,
        index=ScrubbedIndex(view),
        matcher=ValueMatcher(),
    )


def score(
    record, benchmark, kinds, edits, *, anchored=None, retention=None, geometry=None
):
    """Token unions avoid double counting; only actual gold characters earn edit credit."""
    from .eval import value_verdict

    anchored = anchored if anchored is not None else anchor_record(record, benchmark)[0]
    geometry = geometry if geometry is not None else _geometry(record)
    text, output = record["text"], record["scrubbed_text"]
    tokens = geometry["tokens"]
    gold, ignored = [], set()
    for span in anchored.get("spans", []):
        a, b = int(span["start"]), int(span["end"])
        if not 0 <= a < b <= len(text):
            raise ValueError("invalid_gold_offsets")
        if kinds is None or span["label"] in kinds:
            gold.append((a, b, span["label"]))
        else:
            ignored.update(range(a, b))
    for span in anchored.get("ignore_spans", []):
        a, b = int(span["start"]), int(span["end"])
        if not 0 <= a < b <= len(text):
            raise ValueError("invalid_ignore_offsets")
        ignored.update(range(a, b))
    gold = sorted(set(gold))
    gold_positions = {
        i for a, b, _ in gold for i in range(a, b) if entity.substantive(text[i])
    }
    ignored -= gold_positions
    changed = edits.positions - ignored
    counts = Counter(
        tp=0,
        fp=0,
        fn=0,
        gold_entities=0,
        entity_changed=0,
        entity_strict=0,
        retained_whole=0,
        retained_partial=0,
        retained_all_units=0,
        retained_none=0,
        clean_tokens=0,
        clean_edited=0,
        inserted_tokens=edits.inserted_tokens,
        source_tokens=len(tokens),
        output_tokens=geometry["output_tokens"],
        unchanged=int(text == output),
        empty_output=int(not output.strip()),
    )
    token_positions = geometry["token_positions"]
    for positions in token_positions:
        g = positions & gold_positions
        clean = positions - gold_positions - ignored
        if g:
            counts["tp" if g & changed else "fn"] += 1
        if clean & changed and not g & changed:
            counts["fp"] += 1
        if clean:
            counts["clean_tokens"] += 1
            counts["clean_edited"] += bool(clean & changed)
    if retention is None:
        retention = {}
    view = geometry["view"]
    index, matcher = geometry["index"], geometry["matcher"]
    for a, b, label in gold:
        region = set(range(a, b))
        parts = [p & region for p in token_positions if p & region]
        if not parts:
            continue
        counts["gold_entities"] += 1
        counts["entity_changed"] += any(p & changed for p in parts)
        counts["entity_strict"] += all(p & changed for p in parts)
        key = (a, b, label)
        if key not in retention:
            verdict = value_verdict(
                matcher,
                view,
                view,
                index,
                label,
                unicodedata.normalize("NFKC", text[a:b]),
            )
            retention[key] = (
                "retained_whole"
                if verdict.leaked
                else (
                    "retained_none"
                    if verdict.outcome == "full"
                    else (
                        "retained_partial"
                        if verdict.outcome == "partial"
                        else "retained_all_units"
                    )
                )
            )
        counts[retention[key]] += 1
    return dict(counts)


def _stamp(path):
    stat = Path(path).stat()
    return dict(
        path=str(Path(path).resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns
    )


@lru_cache(maxsize=1)
def _policy_info():
    files = [
        Path(__file__),
        Path(__file__).with_name("eval.py"),
        Path(__file__).with_name("units.py"),
        Path(__file__).parents[1] / "random_split/leak_metrics.py",
    ]
    return dict(
        policy=POLICY,
        shared=policy_info(),
        sha256=hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest(),
    )


def _population_digest(population):
    return hashlib.sha256(
        json.dumps(sorted(population.items()), ensure_ascii=False).encode()
    ).hexdigest()


def reference_population(path, benchmark, limit=None):
    population = Counter()
    before = _stamp(path)
    with Path(path).open() as stream:
        for i, line in enumerate(itertools.islice(stream, limit)):
            row = json.loads(line)
            population[
                (str(row.get("sample_id", i)), record_fingerprint(row, benchmark))
            ] += 1
    if before != _stamp(path):
        raise ValueError(f"Reference changed during audit: {path}")
    return dict(
        stamp=before,
        digest=_population_digest(population),
        documents=sum(population.values()),
    )


def evaluate_file(
    path, *, common_kinds, reference, cache_dir=CACHE_DIR, limit=None, force=False
):
    """Stream a run to an atomic, versioned per-document cache; validate its population."""
    path, cache_dir = Path(path), Path(cache_dir)
    benchmark, system = path.parent.name, split_scrubbed_stem(path)[1]
    scopes = {
        "per_system": sorted(claimed_scope(system, PII_KINDS)),
        "common": sorted(common_kinds),
    }
    header = dict(
        policy=_policy_info(),
        input=_stamp(path),
        reference=reference,
        scopes=scopes,
        limit=limit,
    )
    identity = hashlib.sha256(json.dumps(header, sort_keys=True).encode()).hexdigest()[
        :20
    ]
    stem = f"{benchmark}.{system}.{identity}"
    summary_path, records_path = (
        cache_dir / f"{stem}.json",
        cache_dir / f"{stem}.jsonl.gz",
    )
    if not force and summary_path.exists() and records_path.exists():
        cached = json.loads(summary_path.read_text())
        if cached["header"] == header:
            return cached
    cache_dir.mkdir(parents=True, exist_ok=True)
    temporary = records_path.with_suffix(f".{uuid4().hex}.partial")
    population, occurrences, evidence_counts, failures = (
        Counter(),
        Counter(),
        Counter(),
        Counter(),
    )
    calibration, audit = Counter(), []
    audit_buckets = Counter()
    try:
        with (
            path.open() as source,
            gzip.open(temporary, "wt", encoding="utf-8", compresslevel=1) as sink,
        ):
            for i, line in enumerate(itertools.islice(source, limit)):
                record = json.loads(line)
                pair = (
                    str(record.get("sample_id", i)),
                    record_fingerprint(record, benchmark),
                )
                key = (*pair, occurrences[pair])
                population[pair] += 1
                occurrences[pair] += 1
                row = dict(key=key, valid=False)
                try:
                    edits = reconstruct(record, system)
                    uniform = (
                        edits
                        if edits.evidence in ("estimated_alignment", "unchanged_output")
                        else align(
                            record["text"],
                            record["scrubbed_text"],
                            record.get("language"),
                        )
                    )
                    alternate = align(
                        record["text"],
                        record["scrubbed_text"],
                        record.get("language"),
                        "sequence_matcher",
                    )
                    anchored = anchor_record(record, benchmark)[0]
                    geometry = _geometry(record)
                    retention = {}
                    scored = {}

                    def get_counts(kinds, e):
                        key = (tuple(sorted(kinds)), e.positions, e.inserted_tokens)
                        if key not in scored:
                            scored[key] = score(
                                record,
                                benchmark,
                                kinds,
                                e,
                                anchored=anchored,
                                retention=retention,
                                geometry=geometry,
                            )
                        return scored[key]

                    row.update(
                        valid=True,
                        evidence=edits.evidence,
                        reason=edits.reason,
                        scopes={},
                        categories={},
                    )
                    for scope, kinds in scopes.items():
                        row["scopes"][scope] = {
                            method: get_counts(kinds, e)
                            for method, e in [
                                ("primary", edits),
                                ("uniform", uniform),
                                ("alternate", alternate),
                            ]
                        }
                    for label in sorted(
                        {s["label"] for s in anchored.get("spans", [])}
                        & set(scopes["per_system"])
                    ):
                        row["categories"][label] = get_counts({label}, edits)
                    tokens = geometry["tokens"]

                    def selected(e):
                        return {
                            n
                            for n, (a, b) in enumerate(tokens)
                            if any(p in e.positions for p in range(a, b))
                        }

                    primary_tokens, estimated_tokens, alternate_tokens = map(
                        selected, (edits, uniform, alternate)
                    )
                    row["alignment_disagreement"] = len(
                        estimated_tokens ^ alternate_tokens
                    )
                    if (
                        edits.evidence == "verified_replay"
                        and calibration["documents"] < 200
                    ):
                        calibration.update(
                            documents=1,
                            exact=int(primary_tokens == estimated_tokens),
                            tp=len(primary_tokens & estimated_tokens),
                            fp=len(estimated_tokens - primary_tokens),
                            fn=len(primary_tokens - estimated_tokens),
                        )
                    evidence_counts[edits.evidence] += 1
                    if edits.reason:
                        failures[edits.reason] += 1
                    c = row["scopes"]["per_system"]["primary"]
                    bucket = (
                        "alignment_disagreement"
                        if row["alignment_disagreement"]
                        else (
                            "retained_original"
                            if c["retained_whole"]
                            else (
                                "non_pii_edits" if c["clean_edited"] else edits.evidence
                            )
                        )
                    )
                    if audit_buckets[bucket] < 3:
                        audit_buckets[bucket] += 1
                        first = min(edits.positions, default=0)
                        a, b = max(0, first - 100), min(
                            len(record["text"]), first + 500
                        )
                        audit.append(
                            dict(
                                key=list(key),
                                bucket=bucket,
                                evidence=edits.evidence,
                                reason=edits.reason,
                                source_excerpt=record["text"][a:b],
                                source_excerpt_start=a,
                                output_excerpt=record["scrubbed_text"][:600],
                                changed_intervals=_intervals(edits.positions),
                                counts=c,
                            )
                        )
                except (ValueError, TypeError, KeyError, IndexError) as error:
                    row = dict(
                        key=key, valid=False, reason=f"{type(error).__name__}: {error}"
                    )
                    evidence_counts["unavailable"] += 1
                    failures[row["reason"]] += 1
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
        if _stamp(path) != header["input"]:
            raise ValueError(f"Input changed during evaluation: {path}")
        if _population_digest(population) != reference["digest"]:
            raise ValueError(
                f"Original text/annotation/language/population mismatch: {path}"
            )
        temporary.replace(records_path)
    finally:
        temporary.unlink(missing_ok=True)
    result = dict(
        header=header,
        benchmark=benchmark,
        scrubber=system,
        records_path=str(records_path.resolve()),
        documents=sum(population.values()),
        evidence=dict(evidence_counts),
        failures=dict(failures),
        calibration=dict(calibration),
        audit=audit,
    )
    temporary_summary = summary_path.with_suffix(f".{uuid4().hex}.partial")
    temporary_summary.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )
    temporary_summary.replace(summary_path)
    return result


def _intervals(positions):
    result = []
    for p in sorted(positions):
        if result and result[-1][1] == p:
            result[-1][1] = p + 1
        else:
            result.append([p, p + 1])
    return result


def _job(kwargs):
    return evaluate_file(**kwargs)


def evaluate_paths(
    paths=None,
    *,
    systems=None,
    benchmarks=EVAL_BENCHMARK_NAMES,
    workers=4,
    limit=None,
    force=False,
    cache_dir=CACHE_DIR,
    documents_dir=BENCHMARKS_DIR,
):
    """Discover complete runs and audit source populations, including duplicate multiplicities."""
    from .eval import benchmark_files, is_complete

    paths = [Path(p) for p in (benchmark_files(benchmarks) if paths is None else paths)]
    paths = [
        p
        for p in paths
        if included_system(split_scrubbed_stem(p)[1]) and p.parent.name in benchmarks
    ]
    systems = sorted(systems or {split_scrubbed_stem(p)[1] for p in paths})
    if not systems:
        raise ValueError("No rewriter systems found")
    common = set.intersection(*(set(claimed_scope(s, PII_KINDS)) for s in systems))
    if not common:
        raise ValueError("Selected systems have no common categories")
    available = {(p.parent.name, split_scrubbed_stem(p)[1]): p for p in paths}
    inventory, jobs, references = [], [], {}
    for benchmark in benchmarks:
        for system in systems:
            path = available.get((benchmark, system))
            status = (
                "missing"
                if path is None
                else "complete" if is_complete(path) else "incomplete"
            )
            inventory.append(dict(benchmark=benchmark, scrubber=system, status=status))
            if status != "complete":
                continue
            if benchmark not in references:
                references[benchmark] = reference_population(
                    Path(documents_dir) / benchmark / "documents.jsonl",
                    benchmark,
                    limit,
                )
            jobs.append(
                dict(
                    path=path,
                    common_kinds=common,
                    reference=references[benchmark],
                    cache_dir=cache_dir,
                    limit=limit,
                    force=force,
                )
            )
    if workers == 1:
        results = [_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_job, jobs))
    return results, pd.DataFrame(inventory)


def _rows(result):
    with gzip.open(result["records_path"], "rt") as stream:
        for line in stream:
            yield json.loads(line)


class _Accumulator:
    def __init__(self):
        self.counts, self.preservation, self.macro = Counter(), Counter(), Counter()
        self.documents = self.scored = 0

    def add(self, c):
        self.documents += 1
        self.preservation.update(c)
        if not c["gold_entities"]:
            return
        self.scored += 1
        self.counts.update(c)
        for key, value in rates(c).items():
            self.macro[key] += 0 if math.isnan(value) else value

    def row(self):
        return dict(
            **self.counts,
            **rates(self.counts),
            documents=self.documents,
            scored_documents=self.scored,
            no_gold_documents=self.documents - self.scored,
            non_pii_edit_rate=_ratio(
                self.preservation["clean_edited"], self.preservation["clean_tokens"]
            ),
            output_source_token_ratio=_ratio(
                self.preservation["output_tokens"], self.preservation["source_tokens"]
            ),
            inserted_tokens_all=self.preservation["inserted_tokens"],
            unchanged_documents=self.preservation["unchanged"],
            empty_outputs=self.preservation["empty_output"],
            **{
                f"{k}_macro_document": _ratio(self.macro[k], self.scored)
                for k in METRICS
            },
        )


def build_reports(results, systems=None):
    """Compare the same valid document occurrences; retain excluded/evidence coverage explicitly."""
    systems = sorted(systems or {r["scrubber"] for r in results})
    rows, coverage, categories, audit, calibration = [], [], [], [], []
    for benchmark in sorted({r["benchmark"] for r in results}):
        runs = [
            r
            for r in results
            if r["benchmark"] == benchmark and r["scrubber"] in systems
        ]
        if not runs:
            continue
        if len({r["scrubber"] for r in runs}) != len(runs):
            raise ValueError(f"Duplicate system results: {benchmark}")
        if len({r["header"]["reference"]["digest"] for r in runs}) != 1:
            raise ValueError(f"Population mismatch: {benchmark}")
        if len({json.dumps(r["header"]["policy"], sort_keys=True) for r in runs}) != 1:
            raise ValueError("Mixed evaluation policies")
        if len({r["header"]["limit"] for r in runs}) != 1:
            raise ValueError("Mixed sample and full-population results")
        if len({tuple(r["header"]["scopes"]["common"]) for r in runs}) != 1:
            raise ValueError("Mixed common-category scopes")
        valid = [{tuple(row["key"]) for row in _rows(r) if row["valid"]} for r in runs]
        shared = set.intersection(*valid)
        for result, keys in zip(runs, valid):
            base = dict(benchmark=benchmark, scrubber=result["scrubber"])
            coverage.append(
                dict(
                    **base,
                    documents=result["documents"],
                    valid_documents=len(keys),
                    comparison_documents=len(shared),
                    unavailable_documents=result["documents"] - len(keys),
                    excluded_for_pairing=len(keys - shared),
                    evidence=json.dumps(result["evidence"]),
                    failures=json.dumps(result["failures"]),
                )
            )
            accumulators = {
                (s, m): _Accumulator()
                for s in ("per_system", "common")
                for m in ("primary", "uniform", "alternate")
            }
            per_kind = {}
            disagreement = 0
            for row in _rows(result):
                if not row["valid"] or tuple(row["key"]) not in shared:
                    continue
                disagreement += row["alignment_disagreement"]
                for scope, methods in row["scopes"].items():
                    for method, c in methods.items():
                        accumulators[scope, method].add(c)
                for kind, c in row["categories"].items():
                    per_kind.setdefault(kind, _Accumulator()).add(c)
            for (scope, method), acc in accumulators.items():
                rows.append(
                    dict(
                        **base,
                        scope=scope,
                        method=method,
                        complete_gold=benchmark not in SINGLE_PERSON_BENCHMARKS,
                        alignment_disagreement_tokens=disagreement,
                        **acc.row(),
                    )
                )
            for kind, acc in per_kind.items():
                categories.append(dict(**base, kind=kind, **acc.row()))
            audit.extend(dict(**base, **item) for item in result["audit"])
            c = result["calibration"]
            if c:
                calibration.append(
                    dict(
                        **base,
                        **c,
                        precision=_ratio(
                            c.get("tp", 0), c.get("tp", 0) + c.get("fp", 0)
                        ),
                        recall=_ratio(c.get("tp", 0), c.get("tp", 0) + c.get("fn", 0)),
                        exact_share=_ratio(c.get("exact", 0), c["documents"]),
                    )
                )
    metrics = pd.DataFrame(rows)
    cross = []
    if not metrics.empty:
        for population in ("all", "complete_gold"):
            eligible = (
                metrics if population == "all" else metrics[metrics.complete_gold]
            )
            complete = [
                b
                for b, group in eligible.groupby("benchmark")
                if set(group.scrubber) == set(systems)
            ]
            eligible = eligible[eligible.benchmark.isin(complete)]
            for (system, scope, method), group in eligible.groupby(
                ["scrubber", "scope", "method"]
            ):
                counts = {
                    k: group[k].sum() if k in group else 0
                    for k in (
                        "tp",
                        "fp",
                        "fn",
                        "gold_entities",
                        "entity_changed",
                        "entity_strict",
                        "retained_whole",
                        "retained_partial",
                        "retained_all_units",
                        "retained_none",
                    )
                }
                base = dict(
                    scrubber=system,
                    scope=scope,
                    method=method,
                    population=population,
                    benchmarks=",".join(complete),
                    scored_documents=int(group.scored_documents.sum()),
                )
                cross.append(dict(**base, averaging="micro", **rates(counts)))
                cross.append(
                    dict(
                        **base,
                        averaging="macro_benchmark",
                        **{k: group[k].mean() for k in METRICS},
                    )
                )
                cross.append(
                    dict(
                        **base,
                        averaging="macro_document",
                        **{
                            k: _ratio(
                                (
                                    group[f"{k}_macro_document"].fillna(0)
                                    * group.scored_documents
                                ).sum(),
                                group.scored_documents.sum(),
                            )
                            for k in METRICS
                        },
                    )
                )
    return dict(
        metrics=metrics,
        coverage=pd.DataFrame(coverage),
        categories=pd.DataFrame(categories),
        calibration=pd.DataFrame(calibration),
        audit=pd.DataFrame(audit),
        cross=pd.DataFrame(cross),
    )


def write_reports(reports, output_dir=OUTPUTS_DIR, prefix="benchmark_rewriter"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, frame in reports.items():
        path = output_dir / f"{prefix}_{name}.csv"
        frame.to_csv(path, index=False)
        paths.append(path)
        if name in ("metrics", "cross") and not frame.empty:
            labels = [
                c
                for c in (
                    "benchmark",
                    "scrubber",
                    "scope",
                    "method",
                    "population",
                    "averaging",
                )
                if c in frame
            ]
            table = frame[labels + list(METRICS)].to_latex(
                index=False, float_format="%.3f", escape=True, na_rep="—"
            )
            path = output_dir / f"{prefix}_{name}.tex"
            path.write_text(table)
            paths.append(path)
    return paths
