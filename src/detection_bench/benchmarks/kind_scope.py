"""Restrict a benchmark eval result to a set of gold kinds, after the fact.

The eval caches (`eval.evaluate_or_load`) count every gold kind a benchmark annotates. To judge the scrubbers on a
common vocabulary (`labels.COMMON_KINDS`) the cached result is filtered rather than recomputed: every label-keyed
counter drops the other kinds, and the recall-side totals are rebuilt from what is left. On the precision side a
detection over a gold span of a dropped kind is neither a hit nor a false positive, exactly like a detection over one
of the benchmark's `ignore_spans`, so its gold label becomes `IGNORED_GT_TYPE`. Counters with no gold label (record
counts, anonymizer status, ledger totals) are left as they are; `records_with_gold` therefore still counts records
whose only gold spans were dropped.

The same filter also runs per scrubber (`restrict_results_to_claimed`): each result keeps only the kinds its own
scrubber promises to find (`scope.claimed_kinds`, read off the label map or the prompt), so recall, precision and F1
judge a scrubber inside its own vocabulary instead of charging it for kinds it never claimed. A gold kind the
scrubber does not claim leaves the recall denominator, and a detection sitting on such a span is ignored rather than
counted as a false positive -- the same treatment a dropped kind gets above.

`restrict_spans` is the same filter on a `replaced_spans` frame, so the shape evaluation (`benchmark_shape_eval`)
reads the population the masking tables score rather than every replaced span.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Mapping

import pandas as pd

from ..random_split.leak_metrics import IGNORED_GT_TYPE, NO_GT_TYPE
from .eval import (
    CHAR_FULL_KEY,
    CHAR_GOLD_KEY,
    CHAR_REMOVED_KEY,
    KEY_SEP,
    LEDGER_SPILL_KEY,
    MASK_CHARS_KEY,
    MASK_SPILL_KEY,
    PRIMARY_TRACK,
    TOKEN_CONFUSION_KEY,
    TOKEN_OUTCOMES_KEY,
    UNTOUCHED_KEY,
    WORD_CHARS_KEY,
    join_key,
    split_key,
)
from .labels import COMMON_KINDS, PII_KINDS
from .scope import claimed_kinds
from .variety import GoldCounters

# `result` key naming the kinds a restricted result was filtered to.
KINDS_KEY = "kinds"
# The `replaced_spans` columns `restrict_spans` reads, named here so this module never imports that table.
SPAN_SCRUBBER_COLUMN = "scrubber"
SPAN_LABEL_COLUMN = "label"
COMMON_TAG = "common_kinds"
PII_TAG = "pii_kinds"
# File-name tag for the per-scrubber scope, appended to the shared scope's own tag.
CLAIMED_TAG = "claimed"

# Counters keyed `label|...`, in the span eval and in its `radar` sub-result.
_LABEL_FIRST_SPAN_KEYS = ("gold_confusion",)
# `label|change` counts of the gold re-anchoring; absent from caches older than EVAL_VERSION 9.
GOLD_ANCHOR_KEY = "gold_anchor"
_LABEL_FIRST_RADAR_KEYS = (
    "outcomes",
    "shape_verdicts",
    "looks_like",
    "ambiguous_reasons",
    "claimed_types",
    "distances",
    "surrogates",
    "surrogate_docs",
    "relations",
    "examples",
)
# Plain `{label: value}` dicts of the span eval (the character recall side since EVAL_VERSION 15, `char_full` 16).
_LABEL_DICT_SPAN_KEYS = (CHAR_GOLD_KEY, CHAR_FULL_KEY, CHAR_REMOVED_KEY, "exact_boundary")
# Counters keyed `detection_label|gold_label`, whose gold side is remapped rather than dropped. The token-level
# `token_confusion` (EVAL_VERSION 14) is one of them: a masked token over a dropped kind's span is ignored, not a
# false positive; `token_outcomes` (`label|outcome|state`) follows the recall side and simply loses the kind. The
# spill counters (EVAL_VERSION 15) follow their confusion counter key for key, so a spilling detection over a dropped
# kind is ignored in both modes; the character counters follow the same rule per character.
_DETECTION_KEYS = (
    "mask_confusion",
    "ledger_confusion",
    "word_confusion",
    TOKEN_CONFUSION_KEY,
    MASK_SPILL_KEY,
    LEDGER_SPILL_KEY,
    MASK_CHARS_KEY,
    WORD_CHARS_KEY,
)
_UNTYPED_GOLD = frozenset({NO_GT_TYPE, IGNORED_GT_TYPE})


def scope_tag(kinds: Collection[str] | None) -> str:
    """A file-name tag for a kind scope: empty for every kind, `common_kinds` / `pii_kinds` for the two named scopes,
    else the count."""
    if kinds is None:
        return ""
    if frozenset(kinds) == frozenset(COMMON_KINDS):
        return COMMON_TAG
    if frozenset(kinds) == frozenset(PII_KINDS):
        return PII_TAG
    return f"{len(frozenset(kinds))}kinds"


def claimed_scope_tag(kinds: Collection[str] | None) -> str:
    """The file-name tag for the per-scrubber scope: `claimed`, prefixed by the shared scope's tag when there is one."""
    shared = scope_tag(kinds)
    return f"{shared}.{CLAIMED_TAG}" if shared else CLAIMED_TAG


def _segment(key: str, index: int) -> str:
    return key.split(KEY_SEP)[index]


def _keep_segment(counter: Mapping[str, object], kinds: Collection[str], index: int) -> dict[str, object]:
    return {key: value for key, value in counter.items() if _segment(key, index) in kinds}


def _remap_gold_side(counter: Mapping[str, int], kinds: Collection[str]) -> dict[str, int]:
    """Detections over a dropped kind's gold span join the ignored ones; the other keys are kept as they are."""
    merged: Counter[str] = Counter()
    for key, count in counter.items():
        detection_label, gold_label = split_key(key)
        if gold_label in kinds or gold_label in _UNTYPED_GOLD:
            merged[key] += count
        else:
            merged[join_key(detection_label, IGNORED_GT_TYPE)] += count
    return dict(merged)


def _restrict_radar(radar: Mapping[str, object], kinds: Collection[str]) -> dict[str, object]:
    out = dict(radar)
    for name in _LABEL_FIRST_RADAR_KEYS:
        if name in out:
            out[name] = _keep_segment(out[name], kinds, 0)  # type: ignore[arg-type]
    out["spans"] = sum(out["outcomes"].values())  # type: ignore[attr-defined]
    return out


def restrict_span_eval(span_eval: Mapping[str, object], kinds: Collection[str]) -> dict[str, object]:
    """The span eval of one file counted over `kinds` only (see the module docstring)."""
    out = dict(span_eval)
    out["span_outcomes"] = _keep_segment(span_eval["span_outcomes"], kinds, 1)  # type: ignore[arg-type]
    out["gold_spans"] = sum(
        count for key, count in out["span_outcomes"].items() if _segment(key, 0) == PRIMARY_TRACK  # type: ignore[attr-defined]
    )
    if UNTOUCHED_KEY in span_eval:
        out[UNTOUCHED_KEY] = _keep_segment(span_eval[UNTOUCHED_KEY], kinds, 1)  # type: ignore[arg-type]
    if TOKEN_OUTCOMES_KEY in span_eval:
        out[TOKEN_OUTCOMES_KEY] = _keep_segment(span_eval[TOKEN_OUTCOMES_KEY], kinds, 0)  # type: ignore[arg-type]
    out["group_outcomes"] = _keep_segment(span_eval["group_outcomes"], kinds, 2)  # type: ignore[arg-type]
    out["examples"] = _keep_segment(span_eval["examples"], kinds, 1)  # type: ignore[arg-type]
    for name in _LABEL_FIRST_SPAN_KEYS:
        out[name] = _keep_segment(span_eval[name], kinds, 0)  # type: ignore[arg-type]
    for name in _LABEL_DICT_SPAN_KEYS:
        if name in span_eval:
            out[name] = {label: value for label, value in span_eval[name].items() if label in kinds}  # type: ignore[attr-defined]
    if GOLD_ANCHOR_KEY in span_eval:
        out[GOLD_ANCHOR_KEY] = _keep_segment(span_eval[GOLD_ANCHOR_KEY], kinds, 0)  # type: ignore[arg-type]
    for name in _DETECTION_KEYS:
        if span_eval.get(name):
            out[name] = _remap_gold_side(span_eval[name], kinds)  # type: ignore[arg-type]
    anonymizer = span_eval.get("anonymizer")
    if anonymizer:
        out["anonymizer"] = {
            **anonymizer,  # type: ignore[dict-item]
            "replacement_outcomes": _keep_segment(anonymizer["replacement_outcomes"], kinds, 0),  # type: ignore[index]
        }
    radar = span_eval.get("radar")
    if radar:
        out["radar"] = _restrict_radar(radar, kinds)  # type: ignore[arg-type]
    return out


def restrict_result(result: Mapping[str, object], kinds: Collection[str]) -> dict[str, object]:
    """A copy of one `evaluate_or_load` result whose span eval counts `kinds` only, tagged under `KINDS_KEY`."""
    kind_set = frozenset(kinds)
    return {
        **result,
        "span_eval": restrict_span_eval(result["span_eval"], kind_set),  # type: ignore[arg-type]
        KINDS_KEY: sorted(kind_set),
    }


def restrict_results(
    results: Iterable[Mapping[str, object]], kinds: Collection[str] | None
) -> list[Mapping[str, object]]:
    """Every result restricted to `kinds`; the results as they are when `kinds` is None."""
    if kinds is None:
        return list(results)
    kind_set = frozenset(kinds)
    return [restrict_result(result, kind_set) for result in results]


def claimed_scope(scrubber: str, kinds: Collection[str] | None = None) -> frozenset[str]:
    """The kinds `scrubber` promises, narrowed to `kinds` when a shared scope is in force."""
    claimed = claimed_kinds(scrubber)
    return claimed if kinds is None else claimed & frozenset(kinds)


def restrict_results_to_claimed(
    results: Iterable[Mapping[str, object]], kinds: Collection[str] | None = None
) -> list[Mapping[str, object]]:
    """Every result restricted to the kinds its own scrubber claims (inside `kinds`, when a shared scope is given)."""
    return [restrict_result(result, claimed_scope(str(result["scrubber"]), kinds)) for result in results]


def claimed_scope_frame(results: Iterable[Mapping[str, object]], kinds: Collection[str] | None = None) -> pd.DataFrame:
    """One row per scrubber: the kinds it claims inside the shared scope, and the gold spans that leaves it.

    `gold_spans` / `in_scope_spans` are summed over the scrubber's files on the primary track, so `in_scope_share`
    says how much of the benchmarks' gold the scrubber's own promise covers -- the denominator its recall now uses.
    """
    kept: Counter = Counter()
    total: Counter = Counter()
    kinds_by_scrubber: dict[str, frozenset[str]] = {}
    dropped_by_scrubber: dict[str, Counter] = {}
    for result in results:
        scrubber = str(result["scrubber"])
        scope = kinds_by_scrubber.setdefault(scrubber, claimed_scope(scrubber, kinds))
        dropped = dropped_by_scrubber.setdefault(scrubber, Counter())
        for key, count in result["span_eval"]["span_outcomes"].items():  # type: ignore[index]
            track, label, _ = key.split(KEY_SEP)
            if track != PRIMARY_TRACK:
                continue
            if kinds is not None and label not in kinds:
                continue
            total[scrubber] += count
            if label in scope:
                kept[scrubber] += count
            else:
                dropped[label] += count
    return pd.DataFrame(
        [
            {
                "scrubber": scrubber,
                "claimed_kinds": len(scope),
                "gold_spans": total[scrubber],
                "in_scope_spans": kept[scrubber],
                "in_scope_share": kept[scrubber] / total[scrubber] if total[scrubber] else float("nan"),
                "dropped_top": ", ".join(
                    f"{label} {count}" for label, count in dropped_by_scrubber[scrubber].most_common(4)
                ),
            }
            for scrubber, scope in kinds_by_scrubber.items()
        ]
    )


def restrict_counters_by_label(
    counters_by_label: Mapping[str, Mapping[str, int]], kinds: Collection[str] | None
) -> dict[str, Mapping[str, int]]:
    """A `{label: Counter}` table (the gold references of `variety` / `validity`) over `kinds` only."""
    if kinds is None:
        return dict(counters_by_label)
    return {label: counter for label, counter in counters_by_label.items() if label in kinds}


def restrict_gold_counters(counters: GoldCounters, kinds: Collection[str] | None) -> GoldCounters:
    """The benchmark's own values (`variety.gold_counters`) over `kinds` only."""
    if kinds is None:
        return counters
    return GoldCounters(
        values=restrict_counters_by_label(counters.values, kinds),  # type: ignore[arg-type]
        docs=restrict_counters_by_label(counters.docs, kinds),  # type: ignore[arg-type]
    )


def restrict_spans(
    spans: pd.DataFrame,
    kinds: Collection[str] | None = None,
    *,
    per_scrubber: bool = True,
    scrubber_column: str = SPAN_SCRUBBER_COLUMN,
    label_column: str = SPAN_LABEL_COLUMN,
) -> pd.DataFrame:
    """The `replaced_spans` rows inside the kind scope, the filter above on a span frame rather than on a result.

    Every row of a kind outside `kinds` goes, and, under `per_scrubber`, every row of a kind its own scrubber does
    not claim (`claimed_scope`) -- so the shape evaluation reads the population the masking tables score, where a
    scrubber answers for its own vocabulary only.
    """
    if kinds is None and not per_scrubber:
        return spans.reset_index(drop=True)
    shared = None if kinds is None else frozenset(kinds)
    if not per_scrubber:
        return spans[spans[label_column].isin(shared)].reset_index(drop=True)
    scope_by_scrubber = {scrubber: claimed_scope(scrubber, shared) for scrubber in spans[scrubber_column].unique()}
    in_scope = pd.Series(
        [
            label in scope_by_scrubber[scrubber]
            for scrubber, label in zip(spans[scrubber_column], spans[label_column])
        ],
        index=spans.index,
        dtype=bool,  # an empty list would otherwise select columns rather than rows
    )
    return spans[in_scope].reset_index(drop=True)
