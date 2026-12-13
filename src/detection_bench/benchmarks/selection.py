"""Source-coordinate selection accuracy, independent of surrogate similarity.

Reconstruction never reads gold. Verified selections and output-diff estimates have
separate accumulators. Existing disclosure metrics deliberately remain unchanged.
"""

from __future__ import annotations

import difflib
import gzip
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Sequence
from uuid import uuid4

import pandas as pd

from ..common.paths import BENCHMARK_EVAL_DIR, split_scrubbed_stem
from ..common.scrubber_names import is_anonymizer, is_rewrite_scrubber
from .generic_tokens import generic_words_policy
from .gold_anchor import anchor_record
from .gold_label import relabel_record
from .kind_scope import claimed_scope
from .labels import PII_KINDS
from .registry import SINGLE_PERSON_BENCHMARKS
from .selection_tokens import source_tokens, tokenizer_info

SELECTION_VERSION = 8
FINGERPRINT_POLICY = "source_labels_before_cleanup_v1"
CACHE_DIR = BENCHMARK_EVAL_DIR / "selection"
MASK_RE = re.compile(r"\[MASKED_[A-Z_]+\]")
# `llm_replacements`: the prompted LLMs' `_replace` twins and ShinrAI (`pii_detect.prompted_llm`).
LEDGERS = ("anonymizer_replacements", "radar_replacements", "openpipe_replacements", "faker_replacements",
           "llm_replacements")
LEVELS = ("char", "token", "span")
TRACKS = ("verified", "estimated")
Span = tuple[int, int]
MAX_ALIGNMENT_STATES = 20_000
# PII-RADAR's P(copy) cutoff under mask coverage (0.9 until 2026-09-23); the masking notebooks read the gate here too.
MASK_COVERAGE_COPY_THRESHOLD = 0.7


@dataclass(frozen=True)
class Selection:
    intervals: tuple[Span, ...]
    evidence: str
    verified: bool
    reason: str = ""
    inserted_tokens: int = 0
    ledger_replay: str = ""
    operations: tuple[tuple[int, int, str], ...] = ()
    unchanged_operations: int = 0


def uses_copy_gate(scrubber: str) -> bool:
    """Whether `reconstruct` may consult `copy_threshold` for this scrubber's records."""
    return scrubber == "radar" or scrubber.startswith(("radar_", "pii_radar"))


def _positions(spans: Sequence[Span], length: int) -> set[int]:
    result: set[int] = set()
    for start, end in spans:
        if not 0 <= start < end <= length:
            raise ValueError(f"Invalid selection/gold interval {(start, end)} for length {length}")
        result.update(range(start, end))
    return result


def score_intervals(text: str, gold: Sequence[Span], predicted: Sequence[Span],
                    ignored: Sequence[Span] = (), *, language: object = None) -> dict[str, int]:
    """Integer sufficient statistics; unions prevent nested annotations double-counting."""
    g = _positions(gold, len(text))
    ignore = _positions(ignored, len(text)) - g
    p = _positions(predicted, len(text)) - ignore
    counts: dict[str, int] = {}
    token_g, token_p = set(), set()
    for index, (start, end) in enumerate(source_tokens(text, language)):
        positions = set(range(start, end))
        if positions & g:
            token_g.add(index)
        if positions & p:
            token_p.add(index)
    span_g = set(gold)
    span_p = {span for span in predicted if set(range(*span)) - ignore}
    for level, actual, selected in (("char", g, p), ("token", token_g, token_p),
                                    ("span", span_g, span_p)):
        counts.update({f"{level}_tp": len(actual & selected),
                       f"{level}_fp": len(selected - actual),
                       f"{level}_fn": len(actual - selected)})
    counts["gold_spans"] = len(span_g)
    counts["span_full"] = sum(set(range(*span)) <= p for span in span_g)
    counts["span_overlap"] = sum(bool(set(range(*span)) & p) for span in span_g)
    return counts


def rates(counts: Mapping[str, int], *, complete_gold: bool = True) -> dict[str, float]:
    result = {}
    for level in LEVELS:
        tp, fp, fn = (counts.get(f"{level}_{key}", 0) for key in ("tp", "fp", "fn"))
        result[f"{level}_precision"] = tp / (tp + fp) if complete_gold and tp + fp else math.nan
        result[f"{level}_recall"] = tp / (tp + fn) if tp + fn else math.nan
        result[f"{level}_f1"] = 2 * tp / (2 * tp + fp + fn) if complete_gold and 2 * tp + fp + fn else math.nan
    n = counts.get("gold_spans", 0)
    for key in ("span_full", "span_overlap"):
        result[f"{key}_recall"] = counts.get(key, 0) / n if n else math.nan
    return result


def _ledger(raw: object) -> list[dict[str, str]]:
    entries = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(entries, list):
        raise ValueError("Ledger is not a list")
    if any(not isinstance(e, dict) or not isinstance(e.get("original"), str)
           or not isinstance(e.get("replacement"), str) for e in entries):
        raise ValueError("Malformed ledger entry")
    return entries


def _anonymizer_replay(text: str, output: str, entries: list[dict[str, str]]) -> Selection | None:
    # Exactly mirrors pii_detect.anonymizer.apply_replacements, without importing models.
    replacements = {}
    for entry in entries:
        original, replacement = entry["original"], entry["replacement"]
        if original and original != replacement and original not in replacements:
            replacements[original] = replacement
    spans = []
    def substitute(match: re.Match[str]) -> str:
        spans.append(match.span())
        return replacements[match.group()]
    pattern = "|".join(re.escape(s) for s in sorted(replacements, key=len, reverse=True))
    replayed = re.sub(pattern, substitute, text) if pattern else text
    return Selection(tuple(spans), "anonymizer_replay", True) if replayed == output else None


def _ordered_replay(text: str, output: str, entries: list[dict[str, str]]) -> tuple[list[tuple[Span, ...]], str]:
    """Find at most two ledger placements consistent with the entire output, preserving occurrence order."""
    if any(not e["original"] for e in entries):
        return [], "empty_ledger_original"
    states = 0
    @lru_cache(maxsize=None)
    def visit(i: int, j: int, k: int) -> tuple[tuple[Span, ...], ...]:
        nonlocal states
        states += 1
        if states > MAX_ALIGNMENT_STATES:
            raise ValueError("alignment_budget")
        if k == len(entries):
            return ((),) if text[i:] == output[j:] else ()
        original, replacement = entries[k]["original"], entries[k]["replacement"]
        found = []
        start = text.find(original, i)
        while start >= 0:
            prefix = text[i:start]
            if output.startswith(prefix + replacement, j):
                for rest in visit(start + len(original), j + len(prefix) + len(replacement), k + 1):
                    found.append(((start, start + len(original)), *rest))
                    if len(found) == 2:
                        return tuple(found)
            start = text.find(original, start + 1)
        return tuple(found)
    try:
        return list(visit(0, 0, 0)), ""
    except (ValueError, RecursionError):
        return [], "alignment_budget"


def _mask_replay(text: str, output: str, *, replacement_mode: bool = False) -> list[tuple[Span, ...]]:
    """Literal chunks around placeholders must identify a unique placement, not just the first match."""
    chunks = MASK_RE.split(output)
    if len(chunks) == 1:
        return [()] if text == output else []
    if not text.startswith(chunks[0]):
        return []
    states = 0
    @lru_cache(maxsize=None)
    def visit(start: int, index: int) -> tuple[tuple[Span, ...], ...]:
        nonlocal states
        states += 1
        if states > MAX_ALIGNMENT_STATES:
            raise ValueError("alignment_budget")
        literal = chunks[index]
        last = index == len(chunks) - 1
        if last:
            end = len(text) - len(literal)
            return (((start, end),),) if end > start and text.endswith(literal) else ()
        found = {}
        end = text.find(literal, start + 1)
        while end >= 0:
            for rest in visit(end + len(literal), index + 1):
                spans = ((start, end), *rest)
                if replacement_mode:
                    from .replacement import canonicalize
                    signature = canonicalize((a, b) for a, b in spans if text[a:b].strip())
                else:
                    signature = spans
                found.setdefault(signature, spans)
                if len(found) == 2:
                    return tuple(found.values())
            end = text.find(literal, end + 1)
        return tuple(found.values())
    try:
        return list(visit(len(chunks[0]), 1))
    except (ValueError, RecursionError):
        if replacement_mode:
            raise ValueError("alignment_budget")
        return []


def estimate_edits(text: str, output: str, language: object, reason: str) -> Selection:
    source = source_tokens(text, language)
    target = source_tokens(output, language)
    matcher = difflib.SequenceMatcher(None, [text[a:b] for a, b in source],
                                    [output[a:b] for a, b in target], autojunk=False)
    spans, inserted = [], 0
    for tag, i, end, j, stop in matcher.get_opcodes():
        if tag in {"replace", "delete"}:
            spans.append((source[i][0], source[end - 1][1]))
        elif tag == "insert":
            inserted += stop - j
    return Selection(tuple(spans), "token_diff", False, reason, inserted)


def reconstruct(record: Mapping, scrubber: str, *, copy_threshold: float | None = None, mode: str = "selection",
                scoring_policy: str = "exact_interval") -> Selection:
    """Resolve evidence without consulting spans, kinds, identifiers or any gold-derived values."""
    masking = scoring_policy == "mask_coverage"
    if copy_threshold is None:
        copy_threshold = MASK_COVERAGE_COPY_THRESHOLD if masking else 0.5
    if masking and mode != "selection":
        raise ValueError("Mask coverage requires selection mode")
    if scrubber.endswith("_masked") and "masked_spans" in record:
        from .edit_masks import apply_masks
        text, output = record.get("text"), record.get("scrubbed_text")
        raw = record["masked_spans"]
        if (not isinstance(text, str) or not isinstance(output, str)
                or not isinstance(raw, list)
                or any(not isinstance(span, (list, tuple)) or len(span) != 2
                       or any(type(edge) is not int for edge in span) for span in raw)):
            raise ValueError("invalid_masked_spans")
        intervals = tuple(map(tuple, raw))
        if apply_masks(text, intervals) != output:
            raise ValueError("masked_spans_replay_mismatch")
        evidence = record.get("mask_evidence", "estimated_alignment")
        reason = record.get("mask_reason", "missing_mask_provenance")
        inserted = record.get("mask_inserted_tokens", 0)
        if (evidence not in ("verified_replay", "unchanged_output", "estimated_alignment")
                or not isinstance(reason, str) or type(inserted) is not int or inserted < 0
                or (evidence == "unchanged_output" and intervals)):
            raise ValueError("invalid_mask_provenance")
        return Selection(intervals, "rewriter_masks:" + evidence,
                         evidence in ("verified_replay", "unchanged_output"),
                         reason, inserted_tokens=inserted)
    if masking and is_rewrite_scrubber(scrubber) and not uses_copy_gate(scrubber):
        # Reuse the standalone masked-twin conversion, including its word-piece
        # expansion. Alignment never consults gold annotations.
        from .edit_masks import mask_record
        masked, edits = mask_record(record, scrubber)
        return Selection(tuple(map(tuple, masked["masked_spans"])),
                         "rewriter_masks:" + edits.evidence,
                         edits.evidence in ("verified_replay", "unchanged_output"), edits.reason,
                         inserted_tokens=edits.inserted_tokens)
    if masking and uses_copy_gate(scrubber) and record.get("radar_copy_probabilities") in (None, ""):
        return Selection((), "unavailable", False, "missing_radar_gate")
    def unavailable(reason):
        return (Selection((), "unavailable", False, reason) if masking else
                estimate_edits(text, output, record.get("language"), reason))
    if mode == "replacement":
        from .replacement import reconstruct_replacement
        return reconstruct_replacement(record, scrubber, copy_threshold=copy_threshold)
    if mode != "selection":
        raise ValueError("Unknown evaluation mode")
    text, output = record.get("text"), record.get("scrubbed_text")
    if masking and uses_copy_gate(scrubber):
        output = text  # The gate alone determines masking evidence.
    if not isinstance(text, str) or not isinstance(output, str):
        raise ValueError("missing_text_or_output")
    # The gate is direct source-selection evidence. Token-fragment ledgers are
    # lossy renderings, so their replay must not decide whether the gate is usable.
    raw_gate = record.get("radar_copy_probabilities")
    if uses_copy_gate(scrubber) and raw_gate is not None and raw_gate != "":
        from .copy_thresholds import check_threshold, gated_detections
        check_threshold(copy_threshold)
        try:
            gate = json.loads(raw_gate) if isinstance(raw_gate, str) else raw_gate
            if not isinstance(gate, list):
                raise ValueError("gate_not_list")
            previous_start = -1
            for triple in gate:
                if not isinstance(triple, (list, tuple)) or len(triple) != 3:
                    raise ValueError("invalid_gate_triple")
                start, end, probability = triple
                if (type(start) is not int or type(end) is not int
                        or not 0 <= start <= end <= len(text) or start < previous_start
                        or type(probability) not in (int, float)
                        or not math.isfinite(probability) or not 0 <= probability <= 1):
                    raise ValueError("invalid_gate_value")
                previous_start = start
            detections = gated_detections(text, gate, copy_threshold)
        except (ValueError, TypeError):
            return unavailable("invalid_radar_gate")
        if masking:
            return Selection(tuple((d.start, d.end) for d in detections), "radar_source_gate", True)
        replay = "missing_ledger"
        if "radar_replacements" in record:
            try:
                matches, failure = _ordered_replay(text, output, _ledger(record["radar_replacements"]))
                replay = failure or ("exact" if len(matches) == 1 else
                                     "ambiguous_ledger" if matches else "ledger_replay_mismatch")
            except (ValueError, TypeError, KeyError):
                replay = "invalid_ledger"
        return Selection(tuple((d.start, d.end) for d in detections),
                         "radar_source_gate", True, ledger_replay=replay)
    reason = "no_operation_evidence"
    try:
        column = next((key for key in LEDGERS if key in record), None)
        if column:
            entries = _ledger(record[column])
            if is_anonymizer(scrubber):
                result = _anonymizer_replay(text, output, entries)
                if result is not None:
                    return result
            if not is_anonymizer(scrubber):
                matches, failure = _ordered_replay(text, output, entries)
                if len(matches) == 1:
                    return Selection(matches[0], "ordered_ledger_replay", True)
                reason = failure or ("ambiguous_ledger" if matches else "ledger_replay_mismatch")
            else:
                reason = "ledger_replay_mismatch"
        elif not is_rewrite_scrubber(scrubber):
            if text == output:
                return Selection((), "unchanged_masker", True)
            if MASK_RE.search(text):
                # Existing placeholders may be copied literals rather than new operations.
                return unavailable("source_contains_placeholders")
            matches = _mask_replay(text, output)
            if len(matches) == 1:
                return Selection(matches[0], "placeholder_replay", True)
            reason = "ambiguous_masks" if matches else "mask_replay_mismatch"
    except (ValueError, TypeError, KeyError, IndexError) as error:
        reason = f"invalid_evidence:{type(error).__name__}"
    return unavailable(reason)


def record_counts(record: Mapping, benchmark: str, kinds: frozenset[str] | None, selection: Selection, *, mode: str = "selection", scoring_policy: str = "exact_interval") -> dict[str, int]:
    if scoring_policy == "mask_coverage":
        from .mask_coverage import record_counts as mask_counts
        return mask_counts(record, benchmark, kinds, selection)
    if scoring_policy == "entity_replacement":
        from .entity_replacement import record_counts as entity_counts
        return entity_counts(record, benchmark, kinds, selection)
    anchored, _ = anchor_record(record, benchmark)
    gold, ignored = [], []
    for span in anchored.get("spans", []):
        interval = (int(span["start"]), int(span["end"]))
        (gold if kinds is None or span["label"] in kinds else ignored).append(interval)
    ignored.extend((int(s["start"]), int(s["end"])) for s in anchored.get("ignore_spans", []))
    if mode == "replacement":
        from .replacement import canonicalize
        gold = canonicalize(gold)
    counts = score_intervals(record["text"], gold, selection.intervals, ignored, language=record.get("language"))
    counts["inserted_tokens"] = selection.inserted_tokens
    return counts


def record_fingerprint(record: Mapping, benchmark: str, *, normalize: bool = True) -> str:
    """Identify original annotations, normalizing only their derived evaluation labels."""
    if normalize:
        record, _ = relabel_record(record, benchmark)
    return hashlib.sha256(json.dumps(
        [record.get("text"), record.get("spans"), record.get("ignore_spans"), record.get("language")],
        ensure_ascii=False, sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=2)
def _policy_info(generic_words: str) -> dict:
    # Include the gold policy code, so changes to exclusions cannot reuse old caches.
    root = Path(__file__).parent
    files = [Path(__file__), root / "selection_tokens.py", root / "edit_masks.py", root / "rewriter_eval.py", root / "gold_anchor.py", root / "gold_label.py",
             root / "gold_prefix.py", root / "gold_sensitivity.py", root / "labels.py", root / "scope.py",
             root / "copy_thresholds.py", root / "replacement.py", root / "entity_replacement.py", root / "mask_coverage.py", root / "registry.py",
             root / "generic_tokens.py", root / "units.py", root.parent / "pii_quality" / "taxonomy.py"]
    # The generic-word policy changes what is gold, so results of the two policies never share a cache.
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in files)
                            + f"generic_words={generic_words}".encode()).hexdigest()
    return {"version": SELECTION_VERSION, "fingerprint_policy": FINGERPRINT_POLICY,
            "code_sha256": digest, "tokenizer": tokenizer_info()}


def policy_info() -> dict:
    """The selection policy of the generic-word policy in force (`generic_tokens.generic_words_policy`)."""
    return _policy_info(generic_words_policy())


# Callers that re-read the scoring code (tests that patch file bytes) clear the per-policy cache through here.
policy_info.cache_clear = _policy_info.cache_clear


def evaluate_file(path: Path, *, cache_dir: Path = CACHE_DIR, limit: int | None = None,
                  copy_threshold: float | None = None, force: bool = False,
                  supported_types_only: bool = True, mode: str = "selection",
                  kinds: frozenset[str] | None = None, scope_systems=(),
                  scoring_policy: str = "exact_interval") -> dict:
    """Stream one file; retain compressed per-record counts for comparisons on shared IDs."""
    from .copy_thresholds import check_threshold
    if mode not in {"selection", "replacement"}:
        raise ValueError("Unknown evaluation mode")
    if scoring_policy not in {"exact_interval", "entity_replacement", "mask_coverage"}:
        raise ValueError("Unknown scoring policy")
    if scoring_policy == "entity_replacement" and mode != "replacement":
        raise ValueError("Entity replacement requires replacement mode")
    if scoring_policy == "mask_coverage":
        if mode != "selection":
            raise ValueError("Mask coverage requires selection mode")
        cache_dir = cache_dir / "mask_coverage_v1"
    if mode == "replacement":
        cache_dir = cache_dir / ("entity_replacement_v1" if scoring_policy == "entity_replacement" else "replacement_v3")
    if copy_threshold is None:
        copy_threshold = MASK_COVERAGE_COPY_THRESHOLD if scoring_policy == "mask_coverage" else 0.5
    check_threshold(copy_threshold)
    _, scrubber = split_scrubbed_stem(path)
    benchmark = path.parent.name
    explicit_scope = kinds is not None
    kinds = frozenset(kinds) if explicit_scope else (claimed_scope(scrubber, PII_KINDS) if supported_types_only else None)
    stat = path.stat()
    # Only gate-scored scrubbers read the threshold, so recording it for the others would
    # discard their caches on every threshold change without any effect on their counts.
    header = {**policy_info(), "mode": mode, "path": str(path.resolve()), "size": stat.st_size,
              "mtime_ns": stat.st_mtime_ns, "kinds": sorted(kinds) if kinds is not None else None,
              "supported_types_only": supported_types_only, "limit": limit,
              "scope_systems": sorted(set(scope_systems)), "explicit_scope": explicit_scope,
              "scoring_policy": "mask_coverage_v1" if scoring_policy == "mask_coverage" else "entity_replacement_v1" if scoring_policy == "entity_replacement" else "anchored_ignored_canonical_v1",
              "copy_threshold": copy_threshold if uses_copy_gate(scrubber) else None}
    stem = f"{benchmark}.{scrubber}.{'full' if limit is None else f'sample{limit}'}"
    if not supported_types_only:
        stem += ".all_types"
    scope_identity = {k: header[k] for k in ("kinds", "scope_systems", "explicit_scope", "copy_threshold", "scoring_policy")}
    stem += "." + hashlib.sha256(json.dumps(scope_identity, sort_keys=True).encode()).hexdigest()[:16]
    summary_path = cache_dir / f"{stem}.json"
    records_path = cache_dir / f"{stem}.jsonl.gz"
    if not force and summary_path.exists() and records_path.exists():
        cached = json.loads(summary_path.read_text())
        if cached.get("header") == header:
            return cached
    cache_dir.mkdir(parents=True, exist_ok=True)
    counters = {track: Counter() for track in TRACKS}
    evidence, failures, records = Counter(), Counter(), Counter()
    ledger_replays = Counter()
    recovery = Counter()
    seen: Counter[str] = Counter()
    occurrences: Counter[tuple[str, str]] = Counter()
    temporary = records_path.with_suffix(f".{uuid4().hex}.partial")
    # These records are re-read only by `paired_frame`; fast compression costs a few percent of size.
    with path.open() as source, gzip.open(temporary, "wt", encoding="utf-8", compresslevel=1) as sink:
        for index, line in enumerate(source):
            if limit is not None and index >= limit:
                break
            record = json.loads(line)
            sample_id = str(record.get("sample_id", index))
            seen[sample_id] += 1
            # Nemotron repeats IDs between its 50k US/international blocks. Distinguish
            # different sources and preserve the multiplicity of genuinely repeated rows.
            fingerprint = record_fingerprint(record, benchmark)
            occurrence = occurrences[(sample_id, fingerprint)]
            occurrences[(sample_id, fingerprint)] += 1
            try:
                selection = reconstruct(record, scrubber, copy_threshold=copy_threshold, mode=mode, scoring_policy=scoring_policy)
                counts = record_counts(record, benchmark, kinds, selection, mode=mode, scoring_policy=scoring_policy)
                uniform_counts = None
                supported_counts = None
                if mode == "replacement":
                    from .replacement import canonicalize
                    diff = selection if selection.evidence == "token_diff" else estimate_edits(
                        record["text"], record["scrubbed_text"], record.get("language"), "uniform_diff")
                    diff = replace(diff, intervals=canonicalize(diff.intervals))
                    uniform_counts = record_counts(record, benchmark, kinds, diff, mode=mode, scoring_policy=scoring_policy)
                    supported_counts = (counts if kinds == claimed_scope(scrubber, PII_KINDS) else
                        record_counts(record, benchmark, claimed_scope(scrubber, PII_KINDS), selection, mode=mode, scoring_policy=scoring_policy))
                track = "verified" if selection.verified else "estimated"
                if scoring_policy == "mask_coverage" and selection.evidence == "unavailable":
                    track = "unavailable"
                if track != "unavailable":
                    counters[track].update(counts)
                records[track] += 1
                evidence[selection.evidence] += 1
                if selection.ledger_replay:
                    ledger_replays[selection.ledger_replay] += 1
                if selection.ledger_replay == "ledger_replay_mismatch":
                    recovery["recovered" if selection.verified else "uncertain"] += 1
                    if selection.unchanged_operations:
                        recovery["contains_unchanged"] += 1
                if selection.reason:
                    failures[selection.reason] += 1
                sink.write(json.dumps({"id": sample_id, "fingerprint": fingerprint, "track": track,
                                       "occurrence": occurrence,
                                       "counts": counts, "uniform_counts": uniform_counts,
                                       "supported_counts": supported_counts, "evidence": selection.evidence,
                                       "reason": selection.reason, "ledger_replay": selection.ledger_replay,
                                       "operations": selection.operations,
                                       "unchanged_operations": selection.unchanged_operations}) + "\n")
            except ValueError as error:
                records["unavailable"] += 1
                failures[str(error)] += 1
    if (path.stat().st_size, path.stat().st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
        raise RuntimeError(f"Input changed during evaluation: {path}")
    temporary.replace(records_path)
    result = {"header": header, "benchmark": benchmark, "scrubber": scrubber,
              "records_path": str(records_path.resolve()), "records": dict(records),
              "duplicate_id_records": sum(count - 1 for count in seen.values()),
              "evidence": dict(evidence), "failures": dict(failures),
              "ledger_replay": dict(ledger_replays), "recovery": dict(recovery),
              "counts": {key: dict(value) for key, value in counters.items()}}
    temporary_summary = summary_path.with_suffix(f".{uuid4().hex}.partial")
    temporary_summary.write_text(json.dumps(result, indent=2) + "\n")
    temporary_summary.replace(summary_path)
    return result


def summary_frame(results: Sequence[Mapping]) -> pd.DataFrame:
    if any(r['header'].get('scoring_policy') == 'mask_coverage_v1' for r in results):
        if not all(r['header'].get('scoring_policy') == 'mask_coverage_v1' for r in results):
            raise ValueError('Mixed scoring policies')
        from .mask_coverage import summary_frame as mask_summary
        return mask_summary(results)
    rows = []
    for result in results:
        total = sum(result["records"].values())
        for track in TRACKS:
            n = result["records"].get(track, 0)
            counts = result["counts"][track]
            rows.append({"benchmark": result["benchmark"], "scrubber": result["scrubber"],
                         "track": track, "records": n, "total_records": total,
                         "verified_share": result["records"].get("verified", 0) / total if total else math.nan,
                         "unavailable_records": result["records"].get("unavailable", 0),
                         "duplicate_id_records": result["duplicate_id_records"],
                         "evaluated_kinds": ",".join(result["header"]["kinds"]) if result["header"]["kinds"] is not None else "ALL",
                         **counts, **rates(counts, complete_gold=result["header"].get("mode") == "replacement" or result["benchmark"] not in SINGLE_PERSON_BENCHMARKS)})
    return pd.DataFrame(rows)


def paired_frame(left: Mapping, right: Mapping) -> pd.DataFrame:
    """Compare verified rows only on the same IDs, original texts and annotations.

    Claimed scopes remain different by user policy; the table includes both scopes.
    """
    if left["benchmark"] != right["benchmark"]:
        raise ValueError("Paired results must come from the same benchmark")
    if any(left["header"][key] != right["header"][key] for key in ("version", "code_sha256", "tokenizer", "supported_types_only", "scoring_policy", "mode")):
        raise ValueError("Paired results must use the same metric and tokenizer policies")
    with gzip.open(left["records_path"], "rt") as handle:
        first = {(row["id"], row["fingerprint"], row["occurrence"]): row
                 for line in handle if (row := json.loads(line))["track"] == "verified"}
    totals = [Counter(), Counter()]
    common = 0
    with gzip.open(right["records_path"], "rt") as handle:
        for line in handle:
            row = json.loads(line)
            other = first.get((row["id"], row["fingerprint"], row["occurrence"]))
            if row["track"] == "verified" and other:
                totals[0].update(other["counts"])
                totals[1].update(row["counts"])
                common += 1
    rate_fn = rates
    if left['header'].get('scoring_policy') == 'mask_coverage_v1':
        from .mask_coverage import rates as mask_rates
        rate_fn = lambda counts, **kwargs: mask_rates(counts)
    return pd.DataFrame([
        {"benchmark": result["benchmark"], "scrubber": result["scrubber"], "shared_records": common,
         "evaluated_kinds": ",".join(result["header"]["kinds"]) if result["header"]["kinds"] is not None else "ALL", **counts,
         **rate_fn(counts, complete_gold=result["header"].get("mode") == "replacement" or result["benchmark"] not in SINGLE_PERSON_BENCHMARKS)}
        for result, counts in zip((left, right), totals)
    ])
