"""Assembly: the planned blocks read back and attributed again, swapped while they clash, and merged into one
document each under a drawn layout."""

from __future__ import annotations

import multiprocessing as mp
import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

import pandas as pd
import pyarrow.parquet as pq

from ...benchmarks.persons import count_persons
from ..types import EMAIL, FULL_NAME, placeholder
from .common import (
    NATURAL,
    SINGLE,
    TEMPLATE_COLUMNS,
    Ref,
    Settings,
    refs_of,
    rng_for,
    shard_number,
    template_shards,
    values_standing_in,
)
from .persons import Attribution, Person, privasis_attribution, single_attribution, value_key
from .plan import DocPlan

MAX_REPLACEMENTS: Final = 20
# Tokens a separator and a header slot add on top of the blocks' own (the check counts the merged text exactly).
SEPARATOR_TOKENS: Final = 6
HEADER_TOKENS_PER_PERSON: Final = 25

SEPARATOR_BY_NAME: Final = MappingProxyType(
    {"blank": "\n\n", "dashes": "\n\n---\n\n", "stars": "\n\n* * *\n\n", "equals": "\n\n=====\n\n"}
)
# A one-block document has no separator.
NO_SEPARATOR: Final = "none"
HEADER_GAP: Final = "\n\n"
HEADER_JOINERS: Final = ("; ", " · ")
HEADER_LABEL: Final = "header"
NO_HEADER: Final = "none"
TOP: Final = "top"
BOTTOM: Final = "bottom"
HEADER_EMAIL_SHARE: Final = 0.5
SCRIPT_BY_NAME: Final = MappingProxyType({"Latin": "Latn"})


# --- Loading blocks ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Block:
    """One template with its persons, ready to merge."""

    ref: Ref
    row: Mapping[str, Any]
    attribution: Attribution
    bucket: int
    tokens: int

    @property
    def persons(self) -> tuple[Person, ...]:
        """The block's persons in order of their first name mention."""
        return self.attribution.persons


@dataclass(frozen=True)
class LoadTask:
    """The blocks to read from one template shard."""

    source: str
    path: str
    positions: tuple[int, ...]
    kinds: tuple[str, ...]
    buckets: tuple[int, ...]
    tokens: tuple[int, ...]


def load_shard_blocks(task: LoadTask) -> list[Block]:
    """Read one shard's chosen rows and attribute them again (the census kept only their counts)."""
    table = pq.read_table(task.path, columns=list(TEMPLATE_COLUMNS)).take(list(task.positions))
    shard = shard_number(Path(task.path))
    blocks = []
    for row, position, kind, bucket, tokens in zip(
        table.to_pylist(), task.positions, task.kinds, task.buckets, task.tokens
    ):
        attribution = single_attribution(row, task.source) if kind == SINGLE else privasis_attribution(row)
        if not attribution.ok:
            raise ValueError(f"{task.path} row {position}: census said {kind}, attribution says {attribution.reason}")
        blocks.append(Block((task.source, shard, position), row, attribution, bucket, tokens))
    return blocks


def load_blocks(
    refs: Iterable[Ref], blocks: pd.DataFrame, *, templates_root: Path, workers: int
) -> dict[Ref, Block]:
    """Every block `refs` names, read in parallel per shard."""
    wanted = set(refs)
    frame = blocks[[ref in wanted for ref in refs_of(blocks)]]
    tasks = []
    for (source, shard), part in frame.groupby(["source", "shard"], sort=True):
        part = part.sort_values("position")
        path = template_shards(templates_root, str(source))[int(shard)]
        if shard_number(path) != int(shard):
            raise ValueError(f"{path} is not shard {shard}")
        tasks.append(
            LoadTask(
                str(source),
                str(path),
                tuple(part["position"].astype(int)),
                tuple(part["kind"]),
                tuple(part["bucket"].astype(int)),
                tuple(part["tokens"].astype(int)),
            )
        )
    loaded: dict[Ref, Block] = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
        for shard_blocks in pool.map(load_shard_blocks, tasks):
            loaded.update((block.ref, block) for block in shard_blocks)
    return loaded


# --- Merging -------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Layout:
    """How a document's blocks are joined: the separator, and the header line's place (`NO_HEADER`, `TOP`,
    `BOTTOM`), whether it adds e-mails, its joiner, and the order it lists the persons in (indices into the
    document's persons, block by block)."""

    separator: str = "blank"
    header: str = NO_HEADER
    header_email: bool = False
    header_joiner: str = HEADER_JOINERS[0]
    header_order: tuple[int, ...] = ()

    def describe(self) -> str:
        """The `layout` column."""
        header = self.header if self.header == NO_HEADER else f"{self.header}:{'name+email' if self.header_email else 'name'}"
        return f"separator={self.separator};header={header}"


def email_value(row: Mapping[str, Any], person: Person) -> str | None:
    """The person's first personal e-mail, None when it has none."""
    for index in person.spans:
        span = row["spans"][index]
        if span["type"] == EMAIL and value_key(span, row.get("language"), kept=False):
            return str(span["value"])
    return None


def _owners(attribution: Attribution, n_spans: int, n_kept: int) -> tuple[list[int], list[int]]:
    """The person index (in the block's order) of every span and kept value."""
    span_owner = [-1] * n_spans
    kept_owner = [-1] * n_kept
    for number, person in enumerate(attribution.persons):
        for index in person.spans:
            span_owner[index] = number
        for index in person.kept:
            kept_owner[index] = number
    if -1 in span_owner or -1 in kept_owner:
        raise ValueError("a span or kept value has no owner")
    return span_owner, kept_owner


def normalized_script(script: str) -> str:
    """ISO 15924 code of a template's script (Privasis writes `Latin`)."""
    return SCRIPT_BY_NAME.get(script, script)


class _Document:
    """One document being written: its text so far, the spans and kept values placed in it (each `persona` still
    the `(block index, person number in the block)` key), and where every person's name is first mentioned."""

    def __init__(self, blocks: Sequence[Block], layout: Layout) -> None:
        self.blocks = blocks
        self.layout = layout
        self.people = [(block_index, number) for block_index, block in enumerate(blocks)
                       for number in range(len(block.persons))]
        self.pieces: list[str] = []
        self.spans: list[dict[str, Any]] = []
        self.kept: list[dict[str, Any]] = []
        self.first_name: dict[tuple[int, int], int] = {}
        self.ranges: list[tuple[int, int]] = []
        self.cursor = 0

    def emit(self, text: str) -> None:
        self.pieces.append(text)
        self.cursor += len(text)

    def _mention(self, key: tuple[int, int], start: int) -> None:
        self.first_name[key] = min(self.first_name.get(key, start), start)

    def emit_header(self) -> None:
        """The header line: a `<FULL_NAME>` (and `(<EMAIL>)`) of every person in the layout's order."""
        for position, person_index in enumerate(self.layout.header_order):
            if position:
                self.emit(self.layout.header_joiner)
            key = self.people[person_index]
            block = self.blocks[key[0]]
            person = block.persons[key[1]]
            self.spans.append(_header_span(self.cursor, FULL_NAME, person.names[0], key))
            self._mention(key, self.cursor)
            self.emit(placeholder(FULL_NAME))
            if self.layout.header_email:
                email = email_value(block.row, person)
                if email is None:
                    raise ValueError("a header e-mail needs every person's e-mail")
                self.emit(" (")
                self.spans.append(_header_span(self.cursor, EMAIL, email, key))
                self.emit(placeholder(EMAIL))
                self.emit(")")

    def emit_blocks(self) -> None:
        """Every block's template after a separator, its spans and kept values moved to the document's offsets."""
        for block_index, block in enumerate(self.blocks):
            if block_index:
                self.emit(SEPARATOR_BY_NAME[self.layout.separator])
            offset = self.cursor
            row = block.row
            self.emit(str(row["template"]))
            self.ranges.append((offset, self.cursor))
            span_owner, kept_owner = _owners(block.attribution, len(row["spans"]), len(row["kept_pii"]))
            for span, owner in zip(row["spans"], span_owner):
                self.spans.append({**span, "start": span["start"] + offset, "end": span["end"] + offset,
                                   "persona": (block_index, owner)})
            for item, owner in zip(row["kept_pii"], kept_owner):
                self.kept.append({**item, "start": item["start"] + offset, "end": item["end"] + offset,
                                  "persona": (block_index, owner)})
            for number, person in enumerate(block.persons):
                self._mention((block_index, number), offset + person.first_name_start)

    def row(self) -> dict[str, Any]:
        """The template row: persons numbered by first name mention, spans and kept values in text order."""
        number_by_key = {key: number for number, key in
                         enumerate(sorted(self.people, key=self.first_name.__getitem__), start=1)}
        for item in (*self.spans, *self.kept):
            item["persona"] = number_by_key[item["persona"]]
        self.spans.sort(key=lambda item: item["start"])
        self.kept.sort(key=lambda item: item["start"])
        first = self.blocks[0].row
        return {
            "language": first["language"],
            "script": normalized_script(str(first["script"])),
            "template": "".join(self.pieces),
            "spans": self.spans,
            "kept_pii": self.kept,
            "unlocated": [item for block in self.blocks for item in block.row["unlocated"]],
            "possible_leak": False,
            "n_masked": len(self.spans),
            "persons": len(self.people),
            "layout": self.layout.describe(),
            "blocks": [
                {
                    "source": block.ref[0],
                    "source_id": block.row["source_id"],
                    "row_idx": block.row["row_idx"],
                    "start": start,
                    "end": end,
                    "bucket": block.bucket,
                    "persons": [number_by_key[(block_index, number)] for number in range(len(block.persons))],
                }
                for block_index, (block, (start, end)) in enumerate(zip(self.blocks, self.ranges))
            ],
        }


def merge_blocks(blocks: Sequence[Block], layout: Layout) -> dict[str, Any]:
    """One template row out of `blocks` in order: the text, the spans and kept values at their new offsets with
    `persona` = person number by first name mention, the concatenated `unlocated`, and the block provenance."""
    if len({block.row["language"] for block in blocks}) != 1:
        raise ValueError("blocks of one document must share a language")
    document = _Document(blocks, layout)
    if layout.header == TOP:
        document.emit_header()
        document.emit(HEADER_GAP)
    document.emit_blocks()
    if layout.header == BOTTOM:
        document.emit(HEADER_GAP)
        document.emit_header()
    return document.row()


def _header_span(start: int, type_name: str, value: str, key: tuple[int, int]) -> dict[str, Any]:
    return {"start": start, "end": start + len(placeholder(type_name)), "type": type_name, "source_label": HEADER_LABEL,
            "value": value, "persona": key}


def clash(first: Block, second: Block) -> bool:
    """Whether two blocks cannot share a document: the same template, names that would group into fewer persons
    (`Anna` beside `Anna Nowak`), a shared identity value, or one block's name or identifier standing verbatim in
    the other's text (it would survive unmasked next to its surrogate)."""
    mentions = [mention for person in (*first.persons, *second.persons) for mention in person.mentions]
    keys_first = set().union(*(person.keys for person in first.persons))
    keys_second = set().union(*(person.keys for person in second.persons))
    return (
        first.ref == second.ref
        or count_persons(mentions) < len(first.persons) + len(second.persons)
        or bool(keys_first & keys_second)
        or values_standing_in(first.row["spans"], str(second.row["template"]))
        or values_standing_in(second.row["spans"], str(first.row["template"]))
    )


def combination_conflict(blocks: Sequence[Block], settings: Settings, header_people: int) -> int | None:
    """The index of a single block to swap out, -1 when the conflict involves only natural records (which are never
    swapped), None when the blocks fit: no two `clash`, and the document stays under the token cap (else its longest
    single block goes)."""
    for later in range(1, len(blocks)):
        for earlier in range(later):
            if clash(blocks[earlier], blocks[later]):
                return next((index for index in (later, earlier) if len(blocks[index].persons) == 1), -1)
    tokens = (
        sum(block.tokens for block in blocks)
        + SEPARATOR_TOKENS * (len(blocks) - 1)
        + HEADER_TOKENS_PER_PERSON * header_people
    )
    if tokens > settings.max_tokens:
        singles = [index for index, block in enumerate(blocks) if len(block.persons) == 1]
        return max(singles, key=lambda index: blocks[index].tokens) if singles else -1
    return None


def draw_layout(plan: DocPlan, blocks: Sequence[Block], settings: Settings, rng: random.Random) -> Layout:
    """A separator, and for a multi-person merged or hybrid document a header line on `header_share` of them."""
    separator = rng.choice(sorted(SEPARATOR_BY_NAME)) if len(blocks) > 1 else NO_SEPARATOR
    persons = [(block, person) for block in blocks for person in block.persons]
    if plan.k < 2 or plan.composition == NATURAL or rng.random() >= settings.header_share:
        return Layout(separator=separator)
    with_email = all(email_value(block.row, person) is not None for block, person in persons)
    order = list(range(len(persons)))
    rng.shuffle(order)
    return Layout(
        separator=separator,
        header=rng.choice((TOP, BOTTOM)),
        header_email=with_email and rng.random() < HEADER_EMAIL_SHARE,
        header_joiner=rng.choice(HEADER_JOINERS),
        header_order=tuple(order),
    )


def assemble(
    plans: Sequence[DocPlan],
    loaded: Mapping[Ref, Block],
    reserves: Mapping[tuple[str, str], list[Ref]],
    settings: Settings,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Merge every planned document: shuffle its blocks, swap a conflicting single block for a reserve one (up to
    `MAX_REPLACEMENTS` times), draw a layout, and merge. Documents left in conflict are dropped and counted."""
    reserve_iters = {key: iter(refs) for key, refs in reserves.items()}
    rows: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    for plan_index, plan in enumerate(plans):
        rng = rng_for(settings, "assemble", plan_index, plan.k, plan.composition, plan.language, plan.split)
        blocks = [loaded[ref] for ref in plan.refs]
        rng.shuffle(blocks)
        reserve = reserve_iters.get((plan.language, plan.split), iter(()))
        header_people = plan.k if plan.composition != NATURAL and plan.k > 1 else 0
        for _ in range(MAX_REPLACEMENTS):
            conflict = combination_conflict(blocks, settings, header_people)
            if conflict is None:
                break
            replacement = next(reserve, None) if conflict >= 0 else None
            if replacement is None:
                break
            blocks[conflict] = loaded[replacement]
            stats["replaced"] += 1
        else:
            conflict = combination_conflict(blocks, settings, header_people)
        if conflict is not None:
            stats[f"dropped_k{plan.k}_{plan.composition}"] += 1
            continue
        layout = draw_layout(plan, blocks, settings, rng)
        row = merge_blocks(blocks, layout)
        row["composition"] = plan.composition
        row["bucket"] = min(block.bucket for block in blocks)
        rows.append(row)
        stats[f"rows_k{plan.k}_{plan.composition}"] += 1
    return rows, stats
