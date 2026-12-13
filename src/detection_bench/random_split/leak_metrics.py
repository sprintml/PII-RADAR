from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ..common.jsonl import iter_deduplicated, read_jsonl
from ..common.labels import GT_TYPE_BY_MASK_LABEL
from ..common.paths import split_scrubbed_stem
from ..openpii_corpus.profile_values import (
    NUMERIC_TYPES,
    TypedValue,
    digit_pattern,
    gt_occurrences,
    load_gt_by_user_id,
    mask_spans_in_filled,
    match_view,
    record_user_id,
    resolve_gt_source,
    value_spans,
)
from ..openpii_corpus.training_metadata import overlapping_pii_type

MASK_TOKEN_RE = re.compile(r"\[MASKED_([A-Z_]+)\]")
OURS_PLACEHOLDER_RE = re.compile(r"\[([A-Z_]+)\]")
NAME_TOKEN_RE = re.compile(r"\w{3,}", re.UNICODE)
# A template literal this long is expected to survive scrubbing verbatim in its middle part.
CLEAN_CHUNK_MARGIN = 40
MIN_CLEAN_CHUNK_LEN = 2 * CLEAN_CHUNK_MARGIN + 20

MAX_MATCHER_CACHE = 200_000


def is_name_type(pii_type: str) -> bool:
    return "name" in pii_type.lower()


@lru_cache(maxsize=MAX_MATCHER_CACHE)
def compile_value_pattern(view_value: str, ignore_case: bool = True) -> re.Pattern[str]:
    """The boundary-guarded pattern of an already folded value, compiled once per process.

    The cache is shared by every `ValueMatcher`: a copy-threshold sweep runs two dozen accumulators over the same
    gold values, and a per-instance cache compiled each pattern two dozen times.
    """
    prefix = r"(?<!\w)" if re.match(r"[0-9A-Za-z]", view_value) else ""
    suffix = r"(?!\w)" if re.search(r"[0-9A-Za-z]$", view_value) else ""
    return re.compile(prefix + re.escape(view_value) + suffix, re.IGNORECASE if ignore_case else 0)


class ValueMatcher:
    """Word-boundary-guarded token search (partial name leaks) over a process-wide compiled-pattern cache.

    Matching runs on `match_view(text)`, which folds lookalikes without changing string length, so
    the spans still index the original text.
    """

    def pattern(self, value: str, ignore_case: bool = True) -> re.Pattern[str]:
        return compile_value_pattern(match_view(value), ignore_case)

    def contains(self, haystack: str, value: str, ignore_case: bool = True) -> bool:
        return self.pattern(value, ignore_case).search(match_view(haystack)) is not None

    def finditer(
        self, haystack: str, value: str, ignore_case: bool = True
    ) -> Iterable[re.Match[str]]:
        return self.pattern(value, ignore_case).finditer(match_view(haystack))


def full_leak_found(
    scrubbed: str, pii_type: str, value: str, *, view: str | None = None
) -> bool:
    """Whether one ground-truth value still survives in the scrubbed text.

    Delegates to `value_spans`, so the leak decision agrees by construction with the matcher that
    tags `[UNREDACTED_*]` in the training metadata. `view` is a precomputed `match_view(scrubbed)`.
    """
    return bool(value_spans(scrubbed, pii_type, value, view=view))


def leak_occurrences(
    text: str, values: Iterable[TypedValue]
) -> list[tuple[str, int, int]]:
    """Spans the control must mask so the value stops counting as a leak; numeric types add their
    digit-pattern spans unconditionally, so a regrouped copy of the number is masked too."""
    spans = list(gt_occurrences(text, values))
    view = match_view(text)
    for pii_type, value in values:
        if pii_type in NUMERIC_TYPES:
            pattern = digit_pattern(match_view(value))
            if pattern is not None:
                spans.extend((pii_type, *match.span()) for match in pattern.finditer(view))
    return spans


def group_values_by_type(
    values: Iterable[TypedValue],
) -> list[tuple[str, tuple[str, ...]]]:
    """Ground-truth values grouped per type, so a leak through any rendering counts once."""
    grouped: dict[str, list[str]] = defaultdict(list)
    for pii_type, value in values:
        grouped[pii_type].append(value)
    return [(pii_type, tuple(group)) for pii_type, group in grouped.items()]


def count_leaks(
    scrubbed_texts_by_user_id: Mapping[str, str],
    gt_by_user_id: Mapping[str, dict[str, tuple]],
) -> dict[str, Counter]:
    """Per-type `n` / `full_leak` counts over a set of scrubbed texts."""
    per_type: dict[str, Counter] = defaultdict(Counter)
    for user_id, scrubbed in scrubbed_texts_by_user_id.items():
        entry = gt_by_user_id.get(user_id)
        if entry is None:
            continue
        view = match_view(scrubbed)
        for pii_type, values in group_values_by_type(entry["values"]):
            per_type[pii_type]["n"] += 1
            if any(
                full_leak_found(scrubbed, pii_type, value, view=view) for value in values
            ):
                per_type[pii_type]["full_leak"] += 1
    return dict(per_type)


def measure_removal_counts(
    scrubbed_path: Path,
    gt_by_user_id: Mapping[str, dict[str, tuple]],
    limit: int | None = None,
) -> tuple[dict[str, Counter], list[str]]:
    """Per-type `Counter(n, full_leak)` for one scrubbed JSONL file, plus its kept user ids in file
    order (the record order of the training-metadata files)."""
    user_ids: list[str] = []
    scrubbed_by_user_id: dict[str, str] = {}
    for line_no, record in enumerate(iter_deduplicated(scrubbed_path, limit=limit)):
        user_id = record_user_id(record, line_no)
        user_ids.append(user_id)
        scrubbed_by_user_id[user_id] = record["scrubbed_text"]
    return count_leaks(scrubbed_by_user_id, gt_by_user_id), user_ids


def removal_rate(counts: Counter) -> float:
    n = counts.get("n", 0)
    return 1.0 - counts.get("full_leak", 0) / n if n else float("nan")


def assert_unique(user_ids: Sequence[str], source: str) -> None:
    duplicates = [user_id for user_id, count in Counter(user_ids).items() if count > 1]
    assert (
        not duplicates
    ), f"{len(duplicates)} duplicate user_ids in {source} (e.g. {duplicates[:5]})"


def extract_gt_spans(record: Mapping[str, object]) -> list[TypedValue]:
    """Distinct `(label, value)` pairs of a corpus record's own gold spans, in first-seen order."""
    seen: set[TypedValue] = set()
    values: list[TypedValue] = []
    for span in record["spans"]:  # type: ignore[index]
        pair = (span["label"], span["value"].strip())
        if pair[1] and pair not in seen:
            seen.add(pair)
            values.append(pair)
    return values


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
    seen: set[TypedValue] = set()
    values: list[TypedValue] = []
    for span in record.get("ignore_spans") or ():  # type: ignore[union-attr]
        pair = (str(span.get("label", "")), str(span.get("value") or "").strip())
        if pair[1] and pair not in seen:
            seen.add(pair)
            values.append(pair)
    return values


def mask_covered_chars(aligned_masks: Sequence[tuple[str, int, int]], start: int, end: int) -> int:
    """Characters of `[start, end)` under aligned masks (which never overlap one another), an integer."""
    if end <= start:
        return 0
    covered = 0
    for _, mask_start, mask_end in aligned_masks:
        if mask_end <= start or mask_start >= end:
            continue
        covered += min(end, mask_end) - max(start, mask_start)
    return min(covered, end - start)


def mask_coverage(aligned_masks: Sequence[tuple[str, int, int]], start: int, end: int) -> float:
    """Fraction of `[start, end)` covered by aligned masks (see `mask_covered_chars`)."""
    if end <= start:
        return 0.0
    return mask_covered_chars(aligned_masks, start, end) / (end - start)


def merged_gaps(spans: Sequence[GoldSpan], text_len: int) -> list[tuple[int, int]]:
    """PII-free stretches of the text: everything outside the union of the gold spans."""
    gaps: list[tuple[int, int]] = []
    cursor = 0
    for _, start, end, _ in sorted(spans, key=lambda s: (s[1], s[2])):
        if start > cursor:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
    if text_len > cursor:
        gaps.append((cursor, text_len))
    return gaps


def extract_clean_chunks(record: Mapping[str, object]) -> list[str]:
    """The middles of the long PII-free stretches; a damaged one means the scrubber rewrote prose.

    Story records take them from the template's literals; span-gold records from the gaps between spans.
    """
    template = record.get("template")
    if template:
        literals = OURS_PLACEHOLDER_RE.split(str(template))[0::2]
    elif "spans" in record:
        text = str(record.get("text") or "")
        literals = [text[start:end] for start, end in merged_gaps(gold_spans_of(record), len(text))]
    else:
        return []
    return [
        literal[CLEAN_CHUNK_MARGIN:-CLEAN_CHUNK_MARGIN]
        for literal in literals
        if len(literal) >= MIN_CLEAN_CHUNK_LEN
    ]


def partial_name_leak(
    matcher: ValueMatcher, scrubbed: str, tokens: Sequence[str], template: str
) -> bool:
    """Whether any capitalised name token absent from the template survives in the scrubbed text."""
    kept = [t for t in tokens if t.isalpha() and t[:1].isupper() and t not in template]
    return bool(kept) and any(matcher.contains(scrubbed, t, ignore_case=False) for t in kept)


IGNORED_VERDICT = "ignored"
IGNORED_GT_TYPE = "IGNORED"
NO_GT_TYPE = "NONE"


def type_classification_counts(mask_confusion: Mapping[str, int]) -> dict[str, Counter]:
    """Per-GT-type `Counter(total, correct)` over the mask true positives of a serialized confusion.

    Keys are the `"LABEL|GT_TYPE"` strings emitted by `evaluate_scrubbed_file`; the `NONE` (false
    positive) and `IGNORED` columns are excluded because they are not hits on subject PII. A mask
    whose label maps to no GT type in `GT_TYPE_BY_MASK_LABEL` counts toward `total` only: it masked
    the value but claimed a type the profiles cannot confirm.
    """
    per_type: dict[str, Counter] = defaultdict(Counter)
    for key, count in mask_confusion.items():
        mask_label, gt_type = key.split("|", 1)
        if gt_type in (NO_GT_TYPE, IGNORED_GT_TYPE):
            continue
        stats = per_type[gt_type]
        stats["total"] += count
        if GT_TYPE_BY_MASK_LABEL.get(mask_label) == gt_type:
            stats["correct"] += count
    return dict(per_type)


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
            verdicts[(mask_label, IGNORED_VERDICT)] += 1
            confusion[(mask_label, IGNORED_GT_TYPE)] += 1
            continue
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
    stored leak examples per type while accumulating (each carries the full document text).
    """

    def __init__(self, path: Path, *, max_examples: int | None = None) -> None:
        self._matcher = ValueMatcher()
        self._max_examples = max_examples
        try:
            self._gt_by_user_id: Mapping[str, dict[str, tuple]] | None = (
                load_gt_by_user_id(path)
            )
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
        if self._gt_by_user_id is not None:
            entry = self._gt_by_user_id.get(str(record.get("user_id")))
            if entry is None:
                self.missing_profiles += 1
                return None
            gt_groups = group_values_by_type(entry["values"])
            profile_name_tokens: Sequence[str] | None = entry["name_tokens"]
        elif "spans" in record:
            gold_spans = gold_spans_of(record)
            gt_groups = group_values_by_type(
                (label, value) for label, _, _, value in gold_spans
            )
            profile_name_tokens = None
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
            value_full = any(
                full_leak_found(scrubbed, pii_type, value, view=view)
                for value in values
            )
            partial = False
            if aligned_masks is not None:
                coverages = [
                    mask_coverage(aligned_masks, start, end)
                    for label, start, end, _ in gold_spans
                    if label == pii_type
                ]
                full = any(coverage == 0.0 for coverage in coverages)
                partial = not full and any(
                    0.0 < coverage < 1.0 for coverage in coverages
                )
            else:
                full = value_full
                if not full and is_name_type(pii_type):
                    raw_tokens = (
                        profile_name_tokens
                        if profile_name_tokens is not None
                        else NAME_TOKEN_RE.findall(values[0])
                    )
                    partial = partial_name_leak(
                        self._matcher, scrubbed, raw_tokens, template
                    )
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
                    examples.append(
                        {
                            "value": values[0],
                            "kind": "full" if full else "partial",
                            "record_id": str(
                                record.get("sample_id")
                                or record.get("user_id")
                                or self.records - 1
                            ),
                            "text": text,
                            "scrubbed_text": scrubbed,
                        }
                    )
        if not record_leaked:
            self.fully_clean_records += 1

        judged = mask_verdicts(
            scrubbed,
            text,
            [(t, v) for t, vs in gt_groups for v in vs],
            ignore_values=ignore_values,
            aligned_masks=aligned_masks,
        )
        if judged is None:
            self.fp_unmeasurable_records += 1
        else:
            for (label, verdict), count in judged[0].items():
                self.verdicts_by_label[label][verdict] += count
            self.confusion.update(judged[1])
        return RecordView(
            record=record,
            text=text,
            scrubbed=scrubbed,
            view=view,
            gold_spans=gold_spans,
            aligned_masks=aligned_masks,
            ignore_values=ignore_values,
        )

    def result(
        self,
        *,
        dataset: str,
        data_type: str,
        scrubber: str,
        file: str,
        duplicate_records: int = 0,
    ) -> dict:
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
            "mean_len_ratio": self.len_ratio_sum / self.records
            if self.records
            else 0.0,
            "clean_chunks": self.clean_chunks,
            "damaged_chunks": self.damaged_chunks,
            "fp_unmeasurable_records": self.fp_unmeasurable_records,
            "records_aligned": self.records_aligned,
            "records_value_fallback": self.records_value_fallback,
            "mask_counts": dict(self.mask_counts.most_common()),
            "masks_per_record": dict(sorted(self.masks_per_record.items())),
            "per_type": {k: dict(v) for k, v in self.per_type.items()},
            "mask_verdicts": {k: dict(v) for k, v in self.verdicts_by_label.items()},
            "mask_confusion": {
                f"{label}|{gt}": count for (label, gt), count in self.confusion.items()
            },
            "examples": dict(self.examples),
        }


def evaluate_scrubbed_file(
    path: Path,
    *,
    dedup_templates: bool = True,
    classify: Callable[[Path], tuple[str, str, str]] | None = None,
    max_examples: int | None = None,
) -> dict:
    """Leak, damage and mask-precision statistics for one scrubbed JSONL file.

    `classify` names the (dataset, data_type, scrubber) triple; `max_examples` caps the stored leak
    examples per type (None keeps every one).

    Profile ground truth is value-based: a type leaks when one of its values survives anywhere in the
    scrubbed text. Span ground truth is offset-based whenever the masks align back onto the text: a gold
    span with no mask over it is a full leak, one only partly covered a partial leak; when the scrubber
    rewrote the prose the value search is the fallback. `value_leak` records the value-based outcome for
    span records regardless, so the two families of numbers stay comparable.
    """
    path = Path(path)
    dataset, data_type, scrubber = (classify or default_classify)(path)
    accumulator = ScrubbedFileAccumulator(path, max_examples=max_examples)
    iterator = iter_deduplicated(path) if dedup_templates else read_jsonl(path)
    total_seen = 0
    for record in iterator:
        total_seen += 1
        accumulator.add(record)
    duplicate_records = (
        sum(1 for _ in read_jsonl(path)) - total_seen if dedup_templates else 0
    )
    return accumulator.result(
        dataset=dataset,
        data_type=data_type,
        scrubber=scrubber,
        file=str(path),
        duplicate_records=duplicate_records,
    )
