"""Whether the rewrite scrubbers' surrogates are shaped like the kind they stand in for.

Reads the `radar.surrogates` counter of the span eval (EVAL_VERSION 4) and grades every regenerated surrogate with the
shape regex of its gold kind (`shapes.shape_verdict`: one full-match pattern plus a cheap bound per kind; no checksum,
no parser, no region): `valid` when the surrogate is shaped like the kind, `invalid` otherwise. Only the structured
kinds (`GRADABLE_LABELS`) are graded; a name or a place has no shape worth checking. An invalid surrogate is described
by what it is shaped like instead (`shapes.looks_like`, the loose word shapes folded into `TEXT`): a name in an email
slot, a date in a card slot, prose captured where the model rewrote the clause. The benchmark's own gold values graded
the same way are the reference.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass

import pandas as pd

from .eval import KEY_COLUMNS
from .radar import REGENERATED
from .shapes import SAME_TYPE, looks_like, shape_verdict
from .variety import GOLD, _keys, _radar_of, _ratio, surrogate_counters

VALID = "valid"
INVALID = "invalid"
GRADES = (VALID, INVALID)
# The structured kinds. Each has a full-match shape in `shapes.SHAPE_RE_BY_KIND` tight enough that a surrogate missing
# it is not a value of the kind at all; the name, place and organisation shapes are too loose to grade.
GRADABLE_LABELS = frozenset(
    {
        "EMAIL",
        "PHONE",
        "URL",
        "CREDIT_CARD",
        "CARD_EXPIRY",
        "IBAN",
        "ACCOUNT_NUMBER",
        "SSN",
        "NATIONAL_ID",
        "PASSPORT",
        "DRIVER_LICENSE",
        "TAX_ID",
        "GENERIC_ID",
        "IPV4",
        "IPV6",
        "MAC",
        "DATE",
        "DOB",
        "AGE",
        "ZIPCODE",
        "BUILDING_NUMBER",
    }
)
# What an invalid surrogate is shaped like instead: the word shapes (a name, a place, an address, a handle) all mean
# "words, no structure" in a structured slot and are reported as one bucket.
TEXT = "TEXT"
TEXT_KINDS = frozenset({"PERSON_NAME", "CITY", "COUNTRY", "STREET", "ADDRESS", "USERNAME"})

VALIDITY_COLUMNS = ("n", VALID, INVALID, "valid_rate")
LOOKS_LIKE_COLUMNS = ("scrubber", "label", "rank", "looks_like", "spans", "share")


@dataclass(frozen=True)
class Grade:
    """One value's grade; `looks_like` names what an invalid value is shaped like instead (`shapes.NO_KIND`: nothing)."""

    grade: str
    looks_like: str | None = None


def is_gradable(label: str) -> bool:
    """Whether the gold label names a structured kind with a shape regex."""
    return label in GRADABLE_LABELS


def grade_value(value: str, label: str) -> Grade:
    """`valid` when `value` is shaped like `label` (which must satisfy `is_gradable`), else `invalid` and its shape."""
    if shape_verdict(value, label) == SAME_TYPE:
        return Grade(VALID)
    kind = looks_like(value)
    return Grade(INVALID, TEXT if kind in TEXT_KINDS else kind)


def grade_values(values_by_label: Mapping[str, Collection[str]]) -> dict[str, dict[str, Grade]]:
    """Grades of every distinct value per gradable label; other labels are skipped."""
    return {
        label: {value: grade_value(value, label) for value in set(values)}
        for label, values in values_by_label.items()
        if is_gradable(label)
    }


# --- Counters --------------------------------------------------------------------------------------------


def surrogate_counters_by_key(results: Iterable[Mapping[str, object]]) -> dict[tuple[str, str], Counter[str]]:
    """Per (scrubber, gradable label), `Counter(surrogate -> regenerated spans)` pooled over benchmarks."""
    pooled: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for result in results:
        radar = _radar_of(result)
        if not radar:
            continue
        for label, counter in surrogate_counters(radar, (REGENERATED,)).items():
            if is_gradable(label):
                pooled[(str(result["scrubber"]), label)].update(counter)
    return dict(pooled)


def gold_counters_by_key(
    gold_by_benchmark: Mapping[str, Mapping[str, Counter[str]]],
) -> dict[tuple[str, str], Counter[str]]:
    """Per (`GOLD`, gradable label), `Counter(value -> spans)` pooled over the benchmarks given."""
    pooled: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for by_label in gold_by_benchmark.values():
        for label, counter in by_label.items():
            if is_gradable(label):
                pooled[(GOLD, label)].update(counter)
    return dict(pooled)


def values_to_grade(*counters_by_key: Mapping[tuple[str, str], Counter[str]]) -> dict[str, set[str]]:
    """Every distinct value per label across the counters given, the input of `grade_values`."""
    values: dict[str, set[str]] = defaultdict(set)
    for counters in counters_by_key:
        for (_, label), counter in counters.items():
            values[label].update(counter)
    return dict(values)


# --- Statistics and frames ---------------------------------------------------------------------------------


def validity_stats(counter: Counter[str], grades: Mapping[str, Grade]) -> dict[str, float]:
    """Spans per grade and `valid_rate` = valid / n."""
    valid = sum(count for value, count in counter.items() if grades[value].grade == VALID)
    n = sum(counter.values())
    return {"n": n, VALID: valid, INVALID: n - valid, "valid_rate": _ratio(valid, n)}


def pooled_validity_frame(
    counters_by_key: Mapping[tuple[str, str], Counter[str]], grades_by_label: Mapping[str, Mapping[str, Grade]]
) -> pd.DataFrame:
    """One row per (scrubber, label) of `counters_by_key`; the gold reference rows carry scrubber `GOLD`."""
    rows = [
        {"scrubber": scrubber, "label": label, **validity_stats(counter, grades_by_label[label])}
        for (scrubber, label), counter in counters_by_key.items()
    ]
    return pd.DataFrame(rows, columns=["scrubber", "label", *VALIDITY_COLUMNS])


def validity_frame(
    results: Iterable[Mapping[str, object]], grades_by_label: Mapping[str, Mapping[str, Grade]]
) -> pd.DataFrame:
    """One row per (file, gradable label): validity of the surrogates placed in that label's regenerated spans."""
    rows = []
    for result in results:
        radar = _radar_of(result)
        if not radar:
            continue
        for label, counter in surrogate_counters(radar, (REGENERATED,)).items():
            if is_gradable(label):
                rows.append({**_keys(result), "label": label, **validity_stats(counter, grades_by_label[label])})
    return pd.DataFrame(rows, columns=[*KEY_COLUMNS, "label", *VALIDITY_COLUMNS])


def gold_validity_frame(
    gold_by_benchmark: Mapping[str, Mapping[str, Counter[str]]], grades_by_label: Mapping[str, Mapping[str, Grade]]
) -> pd.DataFrame:
    """One row per (benchmark, gradable label): validity of the benchmark's own values, the reference."""
    rows = [
        {"benchmark": benchmark, "label": label, **validity_stats(counter, grades_by_label[label])}
        for benchmark, by_label in gold_by_benchmark.items()
        for label, counter in by_label.items()
        if is_gradable(label)
    ]
    return pd.DataFrame(rows, columns=["benchmark", "label", *VALIDITY_COLUMNS])


def looks_like_frame(
    counters_by_key: Mapping[tuple[str, str], Counter[str]],
    grades_by_label: Mapping[str, Mapping[str, Grade]],
    *,
    top: int = 3,
) -> pd.DataFrame:
    """The `top` shapes a (scrubber, label) cell's invalid surrogates take instead: shape, spans, share of the cell's n."""
    rows = []
    for (scrubber, label), counter in counters_by_key.items():
        grades = grades_by_label[label]
        n = sum(counter.values())
        shapes: Counter[str] = Counter()
        for value, count in counter.items():
            grade = grades[value]
            if grade.grade == INVALID:
                shapes[str(grade.looks_like)] += count
        for rank, (shape, spans) in enumerate(shapes.most_common(top), start=1):
            rows.append(
                {"scrubber": scrubber, "label": label, "rank": rank, "looks_like": shape, "spans": spans, "share": spans / n}
            )
    return pd.DataFrame(rows, columns=list(LOOKS_LIKE_COLUMNS))
