"""The contract's invariants (see the package docstring) on every row of a built dataset."""

from __future__ import annotations

import itertools
from collections import defaultdict
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from ...benchmarks.persons import distinct_values, is_name_span
from ...common.paths import TEMPLATES_ROOT
from ..dataset import fill_values, run_shards, shard_paths, source_dir
from ..privasis import SOURCE_PRIVASIS
from ..types import NAME_TYPE_SET, PLACEHOLDER_RE
from .assemble import HEADER_GAP
from .common import (NATURAL_MIN_GROUPS, SOURCE_MULTI_PERSON, V1_TYPE_SET, Settings, count_tokens, radar_bucket,
                     split_of, values_standing_in)
from .persons import GROUP_BY_KIND, ONE_VALUE_KINDS, name_gold, value_key


def person_values(row: Mapping[str, Any]) -> dict[int, dict[str, set[str]]]:
    """Every person's distinct-count keys per `benchmarks.persons` kind, from the spans and kept values it owns."""
    keys: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    items = [(span, False) for span in row["spans"] if span["type"] not in NAME_TYPE_SET]
    for item, kept in [*items, *((item, True) for item in row["kept_pii"])]:
        if found := value_key(item, row.get("language"), kept=kept):
            keys[int(item["persona"])][found[0]].add(found[1])
    return keys


def person_groups(row: Mapping[str, Any]) -> dict[int, frozenset[str]]:
    values = person_values(row)
    return {persona: frozenset(GROUP_BY_KIND[kind] for kind in values[persona] if kind in GROUP_BY_KIND)
            for persona in range(1, int(row["persons"]) + 1)}


def check_row(row: Mapping[str, Any], settings: Settings) -> list[str]:
    """The contract's invariants on one row; the problems found."""
    problems = []
    template = str(row["template"])
    spans, kept = list(row["spans"]), list(row["kept_pii"])
    blocks = sorted(row["blocks"], key=lambda block: block["start"])
    k = int(row["persons"])
    persons = set(range(1, k + 1))
    # Offsets: spans and kept values in order and apart, every placeholder a span, no survivor.
    covered = sorted([(item["start"], item["end"]) for item in (*spans, *kept)])
    if any(start < previous_end for (_, previous_end), (start, _) in itertools.pairwise(covered)):
        problems.append("spans or kept values overlap")
    if [span["start"] for span in spans] != sorted(span["start"] for span in spans):
        problems.append("spans are not sorted")
    placeholders = {(match.start(), match.end()) for match in PLACEHOLDER_RE.finditer(template)
                    if match.group(1) in V1_TYPE_SET}
    if placeholders != {(span["start"], span["end"]) for span in spans}:
        problems.append("placeholders and spans differ")
    if values_standing_in(spans, template):
        problems.append("a masked name or identifier also stands unmasked in the text")
    # Personas: 1..K, numbered by first name mention, one value per one-value field, enough core groups.
    personas = {int(item["persona"]) for item in (*spans, *kept)}
    if not personas <= persons or {int(span["persona"]) for span in spans} != persons:
        problems.append(f"personas {sorted(personas)} are not 1..{k}")
    first_name: dict[int, int] = {}
    for span in spans:
        if span["type"] not in NAME_TYPE_SET:
            continue
        # Header names carry no slot, so they read like a Privasis full-name key.
        source = next((block["source"] for block in blocks if block["start"] <= span["start"] < block["end"]),
                      SOURCE_PRIVASIS)
        if is_name_span(name_gold(span, source)):
            first_name.setdefault(int(span["persona"]), span["start"])
    starts = [first_name[persona] for persona in sorted(first_name)]
    if sorted(first_name) != sorted(persons) or starts != sorted(starts):
        problems.append("persons are not numbered by their first name mention")
    values = person_values(row)
    problems += [f"person {persona} holds two {kind} values" for persona in sorted(persons) for kind in ONE_VALUE_KINDS
                 if distinct_values(kind, values[persona][kind]) > 1]
    natural_persons = {person for block in row["blocks"] if len(block["persons"]) > 1 for person in block["persons"]}
    for persona, held in person_groups(row).items():
        if len(held) < (NATURAL_MIN_GROUPS if persona in natural_persons else settings.fallback_groups):
            problems.append(f"person {persona} holds {len(held)} core groups")
    # Blocks: apart, joined by blank lines, rules and header slots only.
    outside, cursor = [], 0
    for block in blocks:
        if block["start"] < cursor:
            problems.append("blocks overlap")
        outside.append(template[cursor:block["start"]])
        cursor = block["end"]
    outside.append(template[cursor:])
    if any(char.isalnum() for char in PLACEHOLDER_RE.sub("", "".join(outside))):
        problems.append("text between blocks holds a word")
    if (any("\n\n" not in gap for gap in outside[1:-1]) or (outside[0] and not outside[0].endswith(HEADER_GAP))
            or (outside[-1] and not outside[-1].startswith(HEADER_GAP))):
        problems.append("blocks are not separated by a blank line")
    # Buckets: each block's, the document's (its blocks' smallest), and the split it implies.
    problems += ["a block's bucket is wrong" for block in blocks
                 if radar_bucket(block["source"], block["row_idx"], block["source_id"]) != block["bucket"]]
    bucket = radar_bucket(SOURCE_MULTI_PERSON, row["row_idx"], row["source_id"])
    if bucket != row["bucket"] or bucket != min(block["bucket"] for block in blocks):
        problems.append("the document's bucket is not its blocks' smallest")
    if row["split"] != split_of(bucket, settings.validation_percent):
        problems.append("the split does not follow the bucket")
    return problems


def check_shard(path: str, settings: Settings) -> dict[str, Any]:
    """Every invariant over one shard, the filled-text token cap included."""
    rows = pq.read_table(path).to_pylist()
    problems = [f"{Path(path).name} row {row['row_idx']}: {problem}" for row in rows
                for problem in check_row(row, settings)]
    tokens = count_tokens([fill_values(row["template"], row["spans"], falsy_as_empty=True)[0] for row in rows])
    problems += [f"{Path(path).name} row {row['row_idx']}: {count} tokens" for row, count in zip(rows, tokens)
                 if count > settings.max_tokens]
    return {"path": path, "rows": len(rows), "problems": problems, "tokens": tokens,
            "row_idx": [row["row_idx"] for row in rows]}


def check(settings: Settings, *, out_root: Path = TEMPLATES_ROOT, workers: int = 8) -> dict[str, Any]:
    paths = shard_paths(source_dir(out_root, SOURCE_MULTI_PERSON))
    if not paths:
        raise FileNotFoundError("no multi_person shards")
    results = run_shards(partial(check_shard, settings=settings), [str(path) for path in paths], workers=workers,
                         order=lambda result: result["path"])
    return {
        "rows": sum(result["rows"] for result in results),
        "problems": [problem for result in results for problem in result["problems"]],
        "tokens": dict(zip(itertools.chain.from_iterable(result["row_idx"] for result in results),
                           itertools.chain.from_iterable(result["tokens"] for result in results))),
    }
