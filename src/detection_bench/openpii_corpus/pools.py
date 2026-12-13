"""Per-language OpenPII template pools and the exact-cover template assignment.

Loads the OpenPII train split, filters it to single-person, name-anchored templates of one language,
and greedily covers a persona's PII types with disjoint unused templates; the persona source is agnostic.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import typer

from .cleaning import has_artifacts, normalize_text
from .constants import (
    ALL_LANGUAGES,
    ARTIFACT_PATTERNS,
    DATASET_NAME,
    DEFAULT_SCRIPT,
    LANGUAGE_GROUPS,
    NAME_LABEL_SET,
    NON_LATIN_SCRIPT_BY_LANGUAGE,
    TARGET_LABELS,
    TEMPLATE_SPLIT,
)
from .spans import PLACEHOLDER_RE, SUSPECT_PLACEHOLDER_RE, Span, fill_with_spans, merge_name_spans


@dataclass
class LanguagePool:
    """Everything needed to build one persona's document set in a single language.

    `available` is mutated as templates are consumed, so one pool object enforces no-reuse across personas.
    """

    language: str
    script: str
    templates: pd.DataFrame
    masks: np.ndarray
    available: np.ndarray
    scarcity_weight: np.ndarray
    label_bit: Mapping[str, int]
    full_mask: int
    target_labels: tuple[str, ...]
    value_pools: Mapping[str, Sequence[str]]


def script_for(language: str) -> str:
    """OpenPII script a language is written in."""
    return NON_LATIN_SCRIPT_BY_LANGUAGE.get(language, DEFAULT_SCRIPT)


def resolve_languages(spec: str) -> tuple[str, ...]:
    """Expand a `--languages` spec into an ordered, de-duplicated tuple of language codes."""
    requested: list[str] = []
    for token in (t.strip().lower() for t in spec.split(",")):
        if not token:
            continue
        requested.extend(LANGUAGE_GROUPS.get(token, (token,)))
    unknown = [lang for lang in requested if lang not in ALL_LANGUAGES]
    if unknown:
        raise typer.BadParameter(f"unknown language(s) {unknown}; known: {list(ALL_LANGUAGES)}")
    if not requested:
        raise typer.BadParameter("no languages requested")
    return tuple(dict.fromkeys(requested))


def load_dataset_table() -> tuple[object, list[str], list[str]]:
    """Load the OpenPII train table once, with its per-row language and script columns."""
    # Imported lazily so importing this package never touches the HF environment; CLIs set HF_HOME first.
    from datasets import load_dataset

    dataset = load_dataset(DATASET_NAME)[TEMPLATE_SPLIT]
    table = dataset.data.table.drop_columns(
        [c for c in ("mbert_tokens", "mbert_token_classes") if c in dataset.column_names]
    )
    return table, table.column("language").to_pylist(), table.column("script").to_pylist()


def load_templates(
    table: object,
    row_languages: Sequence[str],
    row_scripts: Sequence[str],
    language: str,
    script: str,
    max_types_per_template: int,
    target_labels: Sequence[str],
) -> pd.DataFrame:
    """Return single-person, name-anchored templates of one language with small type-sets."""
    target_label_set = frozenset(target_labels)
    keep = [
        i for i, (row_language, row_script) in enumerate(zip(row_languages, row_scripts))
        if row_language == language and row_script == script
    ]
    if not keep:
        raise RuntimeError(f"no {language} ({script}) rows in {DATASET_NAME}")

    rows = table.take(keep).select(["masked_text", "privacy_mask", "uid"]).to_pylist()
    records: list[dict[str, object]] = []
    for row_idx, row in zip(keep, rows):
        spans = row["privacy_mask"]
        if not spans or any(span["label_index"] != 1 for span in spans):
            continue
        labels = [span["label"] for span in spans]
        masked_text = normalize_text(row["masked_text"])
        if not set(PLACEHOLDER_RE.findall(masked_text)) <= set(labels):
            continue
        # Mangled placeholders the mask does not cover (spaced, typo'd, split) disqualify the template.
        residual = PLACEHOLDER_RE.sub("", masked_text)
        if SUSPECT_PLACEHOLDER_RE.search(residual):
            continue
        if has_artifacts(residual, ARTIFACT_PATTERNS):
            continue
        non_name = [label for label in labels if label not in NAME_LABEL_SET]
        if not set(labels) & NAME_LABEL_SET:
            continue
        if not 0 < len(non_name) == len(set(non_name)) <= max_types_per_template:
            continue
        if not set(non_name) <= target_label_set:
            continue
        records.append({
            "row_idx": row_idx,
            "uid": row["uid"],
            "masked_text": masked_text,
            "type_set": frozenset(non_name),
            "name_labels": sorted(set(labels) & NAME_LABEL_SET),
        })
    return pd.DataFrame.from_records(records)


def build_pools_for_languages(
    requested_languages: Sequence[str],
    cleaned_pools: Mapping[str, Mapping[str, Mapping[str, Sequence[str]]]],
    max_types_per_template: int,
    min_label_supply: int,
) -> dict[str, LanguagePool]:
    """One template pool per requested language that has cleaned value pools and usable templates."""
    table, row_languages, row_scripts = load_dataset_table()
    pool_by_language: dict[str, LanguagePool] = {}
    for language in requested_languages:
        value_pools = cleaned_pools.get(script_for(language), {}).get(language)
        if not value_pools:
            typer.echo(f"{language}: no cleaned value pools, language skipped")
            continue
        pool = build_language_pool(
            table, row_languages, row_scripts, language, value_pools, max_types_per_template, min_label_supply
        )
        if pool is not None:
            pool_by_language[language] = pool
    if not pool_by_language:
        raise RuntimeError("no language produced a usable template pool")
    return pool_by_language


def build_language_pool(
    table: object,
    row_languages: Sequence[str],
    row_scripts: Sequence[str],
    language: str,
    value_pools: Mapping[str, Sequence[str]],
    max_types_per_template: int,
    min_label_supply: int,
    candidate_labels: tuple[str, ...] = TARGET_LABELS,
) -> LanguagePool | None:
    """Assemble one language's template pool and cover targets; None if nothing is coverable.

    `value_pools` must already be cleaned: a candidate label absent from it cannot be filled.
    """
    script = script_for(language)
    # DATE is derived from AGE rather than drawn, so it needs no pool.
    fillable = tuple(
        label for label in candidate_labels if label == "DATE" or label in value_pools
    )
    templates = load_templates(
        table, row_languages, row_scripts, language, script, max_types_per_template, fillable
    )
    if templates.empty:
        typer.echo(f"{language} ({script}): no usable templates, language skipped")
        return None
    supply_by_label = Counter(label for type_set in templates["type_set"] for label in type_set)
    target_labels = tuple(l for l in fillable if supply_by_label[l] >= min_label_supply)
    if not target_labels:
        typer.echo(f"{language} ({script}): no label reaches {min_label_supply} templates, language skipped")
        return None

    target_label_set = frozenset(target_labels)
    templates = templates[
        templates["type_set"].map(lambda types: types <= target_label_set)
    ].reset_index(drop=True)
    label_bit = {label: 1 << i for i, label in enumerate(target_labels)}
    masks = np.array(
        [sum(label_bit[l] for l in type_set) for type_set in templates["type_set"]], dtype=np.int64
    )
    final_supply = Counter(label for type_set in templates["type_set"] for label in type_set)
    # Iterate sorted so the float sum is independent of set iteration order (PYTHONHASHSEED).
    scarcity_weight = np.array([
        sum(1.0 / final_supply[label] for label in sorted(type_set)) for type_set in templates["type_set"]
    ])
    dropped = sorted(set(candidate_labels) - target_label_set)
    typer.echo(
        f"{language} ({script}): {len(templates):,} templates, {len(target_labels)} cover targets, "
        f"scarcest {min(sorted(final_supply.items()), key=lambda kv: kv[1])}, dropped {dropped}"
    )
    return LanguagePool(
        language=language,
        script=script,
        templates=templates,
        masks=masks,
        available=np.ones(len(templates), dtype=bool),
        scarcity_weight=scarcity_weight,
        label_bit=label_bit,
        full_mask=(1 << len(target_labels)) - 1,
        target_labels=target_labels,
        value_pools=value_pools,
    )


def cover_templates(
    value_by_label: Mapping[str, str],
    pool: LanguagePool,
    rng: np.random.Generator,
) -> list[dict[str, object]] | None:
    """Greedily cover every target label with disjoint unused templates; None if the pool runs dry."""
    remaining = pool.full_mask
    label_bits = np.array(sorted(pool.label_bit.values()), dtype=np.int64)
    picks: list[int] = []
    while remaining:
        # Only templates whose whole type-set is still uncovered fit, or a value would land in a second document.
        candidates = np.flatnonzero(pool.available & ((pool.masks & ~remaining) == 0))
        if candidates.size == 0:
            for pick in picks:
                pool.available[pick] = True
            return None
        candidate_masks = pool.masks[candidates]
        # Serve the scarcest uncovered label first; covered late, only the rare single-label templates still fit.
        open_bits = label_bits[(label_bits & remaining) != 0]
        supply = np.array([int(((candidate_masks & bit) != 0).sum()) for bit in open_bits])
        scarcest_bit = int(open_bits[int(np.argmin(np.where(supply > 0, supply, supply.max() + 1)))])
        serving = candidates[(candidate_masks & scarcest_bit) != 0]
        if serving.size == 0:
            for pick in picks:
                pool.available[pick] = True
            return None
        # Among those, prefer the template bundling the most scarce labels.
        weights = pool.scarcity_weight[serving]
        serving = serving[weights == weights.max()]
        pick = int(rng.choice(serving))
        pool.available[pick] = False
        picks.append(pick)
        remaining &= ~int(pool.masks[pick])

    documents: list[dict[str, object]] = []
    for doc_idx, pick in enumerate(picks):
        row = pool.templates.iloc[pick]
        filled, raw_spans = fill_with_spans(row["masked_text"], value_by_label)
        assert SUSPECT_PLACEHOLDER_RE.search(filled) is None, f"unfilled placeholder in: {filled}"
        spans: list[Span] = merge_name_spans(filled, raw_spans)
        documents.append({
            "doc_idx": doc_idx,
            "language": pool.language,
            "script": pool.script,
            "template_ref": f"openpii:{int(row['uid'])}",
            "labels": sorted(row["type_set"]),
            "text": filled,
            "spans": [span.as_dict() for span in spans],
            "ignore_spans": [],
        })
    return documents
