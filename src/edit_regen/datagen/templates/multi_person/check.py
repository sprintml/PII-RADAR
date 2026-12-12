"""The contract's invariants (see the package docstring) on every row of a built dataset."""

from __future__ import annotations

import itertools
import multiprocessing as mp
from collections import defaultdict
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from ...benchmarks.persons import distinct_values, is_name_span
from ...common.paths import TEMPLATES_ROOT
from ..privasis import SOURCE_PRIVASIS
from ..types import NAME_TYPE_SET, PLACEHOLDER_RE
from .assemble import HEADER_GAP
from .common import (
    NATURAL_MIN_GROUPS,
    SOURCE_MULTI_PERSON,
    V1_TYPE_SET,
    Settings,
    count_tokens,
    dataset_shards,
    filled_text,
    regen_bucket,
    split_of,
    surviving_value,
)
from .persons import GROUP_BY_KIND, ONE_VALUE_KINDS, name_gold, value_key

# --- Checks --------------------------------------------------------------------------------------------------------


def person_values(row: Mapping[str, Any]) -> dict[int, dict[str, set[str]]]:
    """Every person's distinct-count keys per `benchmarks.persons` kind, from the spans and kept values it owns."""
    keys: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    language = row.get("language")
    for item, kept in itertools.chain(((span, False) for span in row["spans"]), ((item, True) for item in row["kept_pii"])):
        if not kept and item["type"] in NAME_TYPE_SET:
            continue
        if found := value_key(item, language, kept=kept):
            keys[int(item["persona"])][found[0]].add(found[1])
    return keys


def person_groups(row: Mapping[str, Any]) -> dict[int, frozenset[str]]:
    """Every person's core groups."""
    values = person_values(row)
    return {
        persona: frozenset(GROUP_BY_KIND[kind] for kind in values[persona] if kind in GROUP_BY_KIND)
        for persona in range(1, int(row["persons"]) + 1)
    }


def _sorted_blocks(row: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return sorted(row["blocks"], key=lambda block: block["start"])


def _offset_problems(row: Mapping[str, Any]) -> list[str]:
    """Spans and kept values that overlap or are out of order, placeholders without a span, and survivors."""
    problems = []
    spans, kept = list(row["spans"]), list(row["kept_pii"])
    covered = sorted([(item["start"], item["end"]) for item in (*spans, *kept)])
    if any(start < previous_end for (_, previous_end), (start, _) in itertools.pairwise(covered)):
        problems.append("spans or kept values overlap")
    if [span["start"] for span in spans] != sorted(span["start"] for span in spans):
        problems.append("spans are not sorted")
    placeholders = {
        (match.start(), match.end())
        for match in PLACEHOLDER_RE.finditer(str(row["template"])) if match.group(1) in V1_TYPE_SET
    }
    if placeholders != {(span["start"], span["end"]) for span in spans}:
        problems.append("placeholders and spans differ")
    if surviving_value(row):
        problems.append("a masked name or identifier also stands unmasked in the text")
    return problems


def _first_name_starts(row: Mapping[str, Any]) -> dict[int, int]:
    """Where each person's name is first mentioned, by persona."""
    blocks = _sorted_blocks(row)
    first_name: dict[int, int] = {}
    for span in row["spans"]:
        if span["type"] not in NAME_TYPE_SET:
            continue
        # Header names carry no slot, so they read like a Privasis full-name key.
        source = next(
            (block["source"] for block in blocks if block["start"] <= span["start"] < block["end"]), SOURCE_PRIVASIS
        )
        if is_name_span(name_gold(span, source)):
            first_name.setdefault(int(span["persona"]), span["start"])
    return first_name


def _persona_problems(row: Mapping[str, Any], settings: Settings) -> list[str]:
    """Personas outside 1..K, persons not numbered by first name mention, two values of a one-value field, and
    persons with too few core groups."""
    problems = []
    k = int(row["persons"])
    spans, kept = list(row["spans"]), list(row["kept_pii"])
    personas = {int(item["persona"]) for item in (*spans, *kept)}
    if not personas <= set(range(1, k + 1)) or {int(span["persona"]) for span in spans} != set(range(1, k + 1)):
        problems.append(f"personas {sorted(personas)} are not 1..{k}")
    first_name = _first_name_starts(row)
    if sorted(first_name) != list(range(1, k + 1)) or [first_name[p] for p in sorted(first_name)] != sorted(first_name.values()):
        problems.append("persons are not numbered by their first name mention")
    values = person_values(row)
    for persona in range(1, k + 1):
        for kind in ONE_VALUE_KINDS:
            if distinct_values(kind, values[persona][kind]) > 1:
                problems.append(f"person {persona} holds two {kind} values")
    natural_persons = {person for block in row["blocks"] if len(block["persons"]) > 1 for person in block["persons"]}
    for persona, held in person_groups(row).items():
        floor = NATURAL_MIN_GROUPS if persona in natural_persons else settings.fallback_groups
        if len(held) < floor:
            problems.append(f"person {persona} holds {len(held)} core groups")
    return problems


def _block_problems(row: Mapping[str, Any]) -> list[str]:
    """Overlapping blocks, and text between them that is more than blank lines, rules and header slots."""
    problems = []
    template = str(row["template"])
    outside, cursor = [], 0
    for block in _sorted_blocks(row):
        if block["start"] < cursor:
            problems.append("blocks overlap")
        outside.append(template[cursor : block["start"]])
        cursor = block["end"]
    outside.append(template[cursor:])
    gaps = PLACEHOLDER_RE.sub("", "".join(outside))
    if any(char.isalnum() for char in gaps):
        problems.append("text between blocks holds a word")
    if any("\n\n" not in gap for gap in outside[1:-1]) or (outside[0] and not outside[0].endswith(HEADER_GAP)) or (
        outside[-1] and not outside[-1].startswith(HEADER_GAP)
    ):
        problems.append("blocks are not separated by a blank line")
    return problems


def _bucket_problems(row: Mapping[str, Any], settings: Settings) -> list[str]:
    """Wrong block buckets, a document bucket that is not its blocks' smallest, and a split off its bucket."""
    problems = []
    blocks = _sorted_blocks(row)
    for block in blocks:
        if regen_bucket(block["source"], block["row_idx"], block["source_id"]) != block["bucket"]:
            problems.append("a block's bucket is wrong")
    bucket = regen_bucket(SOURCE_MULTI_PERSON, row["row_idx"], row["source_id"])
    if bucket != row["bucket"] or bucket != min(block["bucket"] for block in blocks):
        problems.append("the document's bucket is not its blocks' smallest")
    if row["split"] != split_of(bucket, settings.validation_percent):
        problems.append("the split does not follow the bucket")
    return problems


def check_row(row: Mapping[str, Any], settings: Settings) -> list[str]:
    """The contract's invariants on one row (see the package docstring); the problems found."""
    return [
        *_offset_problems(row),
        *_persona_problems(row, settings),
        *_block_problems(row),
        *_bucket_problems(row, settings),
    ]


def check_shard(path: str, settings: Settings) -> dict[str, Any]:
    """Every invariant over one shard, the filled-text token cap included."""
    rows = pq.read_table(path).to_pylist()
    problems: list[str] = []
    for row in rows:
        problems.extend(f"{Path(path).name} row {row['row_idx']}: {problem}" for problem in check_row(row, settings))
    tokens = count_tokens([filled_text(row) for row in rows])
    for row, count in zip(rows, tokens):
        if count > settings.max_tokens:
            problems.append(f"{Path(path).name} row {row['row_idx']}: {count} tokens")
    return {"rows": len(rows), "problems": problems, "tokens": tokens, "row_idx": [row["row_idx"] for row in rows]}


def check(settings: Settings, *, out_root: Path = TEMPLATES_ROOT, workers: int = 8) -> dict[str, Any]:
    """Run `check_shard` over every shard of the dataset."""
    paths = dataset_shards(out_root)
    if not paths:
        raise FileNotFoundError("no multi_person shards")
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
        futures = [pool.submit(check_shard, str(path), settings) for path in paths]
        results = [future.result() for future in futures]
    return {
        "rows": sum(result["rows"] for result in results),
        "problems": [problem for result in results for problem in result["problems"]],
        "tokens": dict(zip(itertools.chain.from_iterable(r["row_idx"] for r in results),
                           itertools.chain.from_iterable(r["tokens"] for r in results))),
    }
