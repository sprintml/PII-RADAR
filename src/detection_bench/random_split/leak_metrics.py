from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ..common.jsonl import iter_deduplicated, read_jsonl
from ..common.paths import split_scrubbed_stem
from ..common.text import match_view
from ..openpii_corpus.profile_values import (
    MASK_TOKEN_RE,
    TypedValue,
    gt_occurrences,
    load_gt_by_user_id,
    mask_spans_in_filled,
    resolve_gt_source,
    value_spans,
)
from ..openpii_corpus.training_metadata import overlapping_pii_type

OURS_PLACEHOLDER_RE = re.compile(r"\[([A-Z_]+)\]")
NAME_TOKEN_RE = re.compile(r"\w{3,}", re.UNICODE)
# A template literal this long is expected to survive scrubbing verbatim in its middle part.
CLEAN_CHUNK_MARGIN = 40
MIN_CLEAN_CHUNK_LEN = 2 * CLEAN_CHUNK_MARGIN + 20

IGNORED_GT_TYPE = "IGNORED"
NO_GT_TYPE = "NONE"


def is_name_type(pii_type: str) -> bool:
    return "name" in pii_type.lower()


class ValueMatcher:
    """Word-boundary-guarded token search (partial name leaks) over a process-wide compiled-pattern cache.

    Matching runs on `match_view(text)`, which folds lookalikes without changing string length, so
    the spans still index the original text. The cache is shared by every instance: a copy-threshold sweep
    runs two dozen accumulators over the same gold values.
    """

    @staticmethod
    @lru_cache(maxsize=200_000)
    def pattern(value: str, ignore_case: bool = True) -> re.Pattern[str]:
        view_value = match_view(value)
        prefix = r"(?<!\w)" if re.match(r"[0-9A-Za-z]", view_value) else ""
        suffix = r"(?!\w)" if re.search(r"[0-9A-Za-z]$", view_value) else ""
        return re.compile(prefix + re.escape(view_value) + suffix, re.IGNORECASE if ignore_case else 0)

    def contains(self, haystack: str, value: str, ignore_case: bool = True) -> bool:
        return self.pattern(value, ignore_case).search(match_view(haystack)) is not None

    def finditer(self, haystack: str, value: str, ignore_case: bool = True) -> Iterable[re.Match[str]]:
        return self.pattern(value, ignore_case).finditer(match_view(haystack))


def group_values_by_type(values: Iterable[TypedValue]) -> list[tuple[str, tuple[str, ...]]]:
    """Ground-truth values grouped per type, so a leak through any rendering counts once."""
    grouped: dict[str, list[str]] = defaultdict(list)
    for pii_type, value in values:
        grouped[pii_type].append(value)
    return [(pii_type, tuple(group)) for pii_type, group in grouped.items()]


GoldSpan = tuple[str, int, int, str]


def gold_spans_of(record: Mapping[str, object]) -> list[GoldSpan]:
    """`(label, start, end, value)` of a corpus record's own gold spans that carry offsets, in text order."""
    spans: list[GoldSpan] = []
    for span in record.get("spans") or ():  # type: ignore[union-attr]
        start, end = span.get("start"), span.get("end")
        value = str(span.get("value") or "").strip()
        if start is None or end is None or not value:
            continue
        spans.append((str(span["label"]), int(start), int(end), value))
    spans.sort(key=lambda s: (s[1], s[2]))
    return spans


def ignore_values_of(record: Mapping[str, object]) -> list[TypedValue]:
    """Distinct `(label, value)` pairs of a record's `ignore_spans`: PII that is neither a hit nor a miss."""
    pairs = (
        (str(span.get("label", "")), str(span.get("value") or "").strip())
        for span in record.get("ignore_spans") or ()  # type: ignore[union-attr]
    )
    return list(dict.fromkeys(pair for pair in pairs if pair[1]))


def mask_covered_chars(aligned_masks: Sequence[tuple[str, int, int]], start: int, end: int) -> int:
    """Characters of `[start, end)` under aligned masks (which never overlap one another), an integer."""
    if end <= start:
        return 0
    covered = 0
    for _, mask_start, mask_end in aligned_masks:
        if mask_end > start and mask_start < end:
            covered += min(end, mask_end) - max(start, mask_start)
    return min(covered, end - start)


def mask_coverage(aligned_masks: Sequence[tuple[str, int, int]], start: int, end: int) -> float:
    """Fraction of `[start, end)` covered by aligned masks (see `mask_covered_chars`)."""
    if end <= start:
        return 0.0
    return mask_covered_chars(aligned_masks, start, end) / (end - start)


def extract_clean_chunks(record: Mapping[str, object]) -> list[str]:
    """The middles of the long PII-free stretches; a damaged one means the scrubber rewrote prose.

    Story records take them from the template's literals; span-gold records from the gaps between spans.
    """
    template = record.get("template")
    if template:
        literals = OURS_PLACEHOLDER_RE.split(str(template))[0::2]
    elif "spans" in record:
        text = str(record.get("text") or "")
        literals = []
        cursor = 0
        for _, start, end, _ in gold_spans_of(record):
            literals.append(text[cursor:start])
            cursor = max(cursor, end)
        literals.append(text[cursor:])
    else:
        return []
    return [
        literal[CLEAN_CHUNK_MARGIN:-CLEAN_CHUNK_MARGIN] for literal in literals if len(literal) >= MIN_CLEAN_CHUNK_LEN
    ]


def partial_name_leak(matcher: ValueMatcher, scrubbed: str, tokens: Sequence[str], template: str) -> bool:
    """Whether any capitalised name token absent from the template survives in the scrubbed text."""
    kept = [t for t in tokens if t.isalpha() and t[:1].isupper() and t not in template]
    return bool(kept) and any(matcher.contains(scrubbed, t, ignore_case=False) for t in kept)


def type_accuracy(per_type_counts: Mapping[str, Counter]) -> float:
    """Overall conditional type accuracy: correct-type masks over all mask true positives."""
    total = sum(counts["total"] for counts in per_type_counts.values())
    correct = sum(counts["correct"] for counts in per_type_counts.values())
    return correct / total if total else float("nan")


def mask_verdicts(
    scrubbed: str,
    text: str,
    gt_values: Sequence[TypedValue],
    *,
    ignore_values: Sequence[TypedValue] = (),
    aligned_masks: Sequence[tuple[str, int, int]] | None = None,
) -> tuple[Counter, Counter] | None:
    """Per-mask-label `tp`/`fp`/`ignored` counts and the (label, GT type) confusion; None when unalignable.

    A mask over an ignore-span value (third-party or quality-retired PII) is `ignored`: it is neither a
    correct hit on the subject's PII nor a false positive.
    """
    if aligned_masks is None:
        aligned_masks = mask_spans_in_filled(scrubbed, text)
    if aligned_masks is None:
        return None
    occurrences = gt_occurrences(text, gt_values)
    ignored = gt_occurrences(text, ignore_values) if ignore_values else []
    verdicts: Counter = Counter()
    confusion: Counter = Counter()
    for mask_label, start, end in aligned_masks:
        best_type = overlapping_pii_type(occurrences, start, end)
        if best_type is None and ignored and overlapping_pii_type(ignored, start, end) is not None:
            verdicts[(mask_label, "ignored")] += 1
            confusion[(mask_label, IGNORED_GT_TYPE)] += 1
        else:
            verdicts[(mask_label, "fp" if best_type is None else "tp")] += 1
            confusion[(mask_label, best_type or NO_GT_TYPE)] += 1
    return verdicts, confusion


def default_classify(path: Path) -> tuple[str, str, str]:
    """`(dataset, data_type, scrubber)` from `<dir>/<split>.<scrubber>.jsonl`, dataset dir as given."""
    split, scrubber = split_scrubbed_stem(path)
    return path.parent.name, split, scrubber


@dataclass
class RecordView:
    """What one scrubbed record resolved to, so a second evaluator need not redo the work."""

    record: Mapping[str, object]
    text: str
    scrubbed: str
    view: str
    gold_spans: list[GoldSpan]
    aligned_masks: list[tuple[str, int, int]] | None
    ignore_values: list[TypedValue]


class ScrubbedFileAccumulator:
    """The per-record body of `evaluate_scrubbed_file`, exposed so one file pass can feed several evaluators.

    Ground truth comes from the profile source when the path resolves to one, else from the record's own
    gold spans, else the record only counts toward mask and damage statistics. `max_examples` caps the
    stored leak examples per type while accumulating (each carries the full document text; None keeps all).

    Profile ground truth is value-based: a type leaks when one of its values survives anywhere in the
    scrubbed text. Span ground truth is offset-based whenever the masks align back onto the text: a gold
    span with no mask over it is a full leak, one only partly covered a partial leak; when the scrubber
    rewrote the prose the value search is the fallback. `value_leak` records the value-based outcome for
    span records regardless, so the two families of numbers stay comparable.
    """

    def __init__(self, path: Path, *, max_examples: int | None = None) -> None:
        self._matcher = ValueMatcher()
        self._max_examples = max_examples
        try:
            self._gt_by_user_id: Mapping[str, dict[str, tuple]] | None = load_gt_by_user_id(path)
            self.gt_source: str | None = str(resolve_gt_source(path))
        except ValueError:
            self._gt_by_user_id = None
            self.gt_source = None
        self.records = 0
        self.missing_profiles = 0
        self.fully_clean_records = 0
        self.records_with_gt = 0
        self.len_ratio_sum = 0.0
        self.clean_chunks = 0
        self.damaged_chunks = 0
        self.fp_unmeasurable_records = 0
        self.records_aligned = 0
        self.records_value_fallback = 0
        self.mask_counts: Counter[str] = Counter()
        self.masks_per_record: Counter[int] = Counter()
        self.per_type: dict[str, Counter[str]] = defaultdict(Counter)
        self.verdicts_by_label: dict[str, Counter[str]] = defaultdict(Counter)
        self.confusion: Counter[tuple[str, str]] = Counter()
        self.examples: dict[str, list[dict]] = defaultdict(list)

    def add(self, record: Mapping[str, object]) -> RecordView | None:
        """Score one record; None when it has no ground truth (missing profile or no spans)."""
        self.records += 1
        text = str(record["text"])
        scrubbed = str(record["scrubbed_text"])
        template = str(record.get("template") or "")
        if text:
            self.len_ratio_sum += len(scrubbed) / len(text)
        mask_tokens = MASK_TOKEN_RE.findall(scrubbed)
        self.mask_counts.update(mask_tokens)
        self.masks_per_record[len(mask_tokens)] += 1
        for chunk in extract_clean_chunks(record):
            self.clean_chunks += 1
            if chunk not in scrubbed:
                self.damaged_chunks += 1

        gold_spans: list[GoldSpan] = []
        aligned_masks: list[tuple[str, int, int]] | None = None
        ignore_values: list[TypedValue] = []
        name_tokens: Sequence[str] | None = None
        if self._gt_by_user_id is not None:
            entry = self._gt_by_user_id.get(str(record.get("user_id")))
            if entry is None:
                self.missing_profiles += 1
                return None
            gt_groups = group_values_by_type(entry["values"])
            name_tokens = entry["name_tokens"]
        elif "spans" in record:
            gold_spans = gold_spans_of(record)
            gt_groups = group_values_by_type((label, value) for label, _, _, value in gold_spans)
            ignore_values = ignore_values_of(record)
            aligned_masks = mask_spans_in_filled(scrubbed, text)
            if aligned_masks is None:
                self.records_value_fallback += 1
            else:
                self.records_aligned += 1
        else:
            return None

        self.records_with_gt += 1
        record_leaked = False
        view = match_view(scrubbed)
        for pii_type, values in gt_groups:
            stats = self.per_type[pii_type]
            stats["n"] += 1
            value_full = any(value_spans(scrubbed, pii_type, value, view=view) for value in values)
            if aligned_masks is not None:
                coverages = [mask_coverage(aligned_masks, s, e) for label, s, e, _ in gold_spans if label == pii_type]
                full = 0.0 in coverages
                partial = not full and any(0.0 < coverage < 1.0 for coverage in coverages)
            else:
                full = value_full
                partial = False
                if not full and is_name_type(pii_type):
                    tokens = name_tokens if name_tokens is not None else NAME_TOKEN_RE.findall(values[0])
                    partial = partial_name_leak(self._matcher, scrubbed, tokens, template)
            if gold_spans:
                stats["value_leak"] += int(value_full)
            if full:
                stats["full_leak"] += 1
            if partial:
                stats["partial_leak"] += 1
            if full or partial:
                record_leaked = True
                examples = self.examples[pii_type]
                if self._max_examples is None or len(examples) < self._max_examples:
                    record_id = record.get("sample_id") or record.get("user_id") or self.records - 1
                    examples.append({
                        "value": values[0],
                        "kind": "full" if full else "partial",
                        "record_id": str(record_id),
                        "text": text,
                        "scrubbed_text": scrubbed,
                    })
        if not record_leaked:
            self.fully_clean_records += 1

        gt_values = [(pii_type, value) for pii_type, values in gt_groups for value in values]
        judged = mask_verdicts(scrubbed, text, gt_values, ignore_values=ignore_values, aligned_masks=aligned_masks)
        if judged is None:
            self.fp_unmeasurable_records += 1
        else:
            for (label, verdict), count in judged[0].items():
                self.verdicts_by_label[label][verdict] += count
            self.confusion.update(judged[1])
        return RecordView(record, text, scrubbed, view, gold_spans, aligned_masks, ignore_values)

    def result(self, *, dataset: str, data_type: str, scrubber: str, file: str, duplicate_records: int = 0) -> dict:
        """The serializable statistics of everything added so far."""
        return {
            "file": file,
            "dataset": dataset,
            "data_type": data_type,
            "scrubber": scrubber,
            "gt_source": self.gt_source,
            "records": self.records,
            "duplicate_records": duplicate_records,
            "missing_profiles": self.missing_profiles,
            "records_with_gt": self.records_with_gt,
            "fully_clean_records": self.fully_clean_records,
            "mean_len_ratio": self.len_ratio_sum / self.records if self.records else 0.0,
            "clean_chunks": self.clean_chunks,
            "damaged_chunks": self.damaged_chunks,
            "fp_unmeasurable_records": self.fp_unmeasurable_records,
            "records_aligned": self.records_aligned,
            "records_value_fallback": self.records_value_fallback,
            "mask_counts": dict(self.mask_counts.most_common()),
            "masks_per_record": dict(sorted(self.masks_per_record.items())),
            "per_type": {k: dict(v) for k, v in self.per_type.items()},
            "mask_verdicts": {k: dict(v) for k, v in self.verdicts_by_label.items()},
            "mask_confusion": {f"{label}|{gt}": count for (label, gt), count in self.confusion.items()},
            "examples": dict(self.examples),
        }


def evaluate_scrubbed_file(
    path: Path,
    *,
    dedup_templates: bool = True,
    classify: Callable[[Path], tuple[str, str, str]] | None = None,
    max_examples: int | None = None,
) -> dict:
    """Leak, damage and mask-precision statistics for one scrubbed JSONL file (see `ScrubbedFileAccumulator`).

    `classify` names the (dataset, data_type, scrubber) triple.
    """
    path = Path(path)
    dataset, data_type, scrubber = (classify or default_classify)(path)
    accumulator = ScrubbedFileAccumulator(path, max_examples=max_examples)
    for record in iter_deduplicated(path) if dedup_templates else read_jsonl(path):
        accumulator.add(record)
    duplicate_records = sum(1 for _ in read_jsonl(path)) - accumulator.records if dedup_templates else 0
    return accumulator.result(
        dataset=dataset, data_type=data_type, scrubber=scrubber, file=str(path), duplicate_records=duplicate_records
    )
