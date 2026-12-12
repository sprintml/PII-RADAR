"""The template corpora: which rows a build reads, in which order, and as whom.

OpenPII and Privasis-Zero ship as parquet shards of annotated documents. This
module is the only thing that knows their layout: which columns carry the
template and its annotations, which rows are excluded, how they are cut into
work chunks, and how a row becomes a document id whose hash decides its split.

Nothing here draws a profile or renders anything. It is the read side alone, so
a build's corpus can be reasoned about -- and a smoke build's `--limit-per-source`
checked -- without loading a tokenizer.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

# Under the git-ignored data/datasets (a link to the shared copy).
DATASETS_DIR = Path(__file__).resolve().parents[4] / "data" / "datasets"
DEFAULT_TEMPLATES_ROOT = str(DATASETS_DIR / "dataset_templates")
DEFAULT_TEMPLATE_SOURCES = ("openpii", "privasis")
DEFAULT_LANGUAGE = "en"
# `--language all`: render every language the shards carry instead of one.
# OpenPII is 30 languages and only 163,740 of its 1.31M rows are English;
# Privasis is English throughout. Nothing but the language filter changes, so a
# multilingual cache is the same generation as its English sibling, carries the
# same algorithm and loads through the same reader. Which languages a cache
# actually holds is in `statistics.<split>.documents_language_<code>`.
ALL_LANGUAGES = "all"
DEFAULT_CHUNK_SIZE = 256
DEFAULT_VALIDATION_PERCENT = 1
DEFAULT_SEED = 20260918
# Renders per template: one independent pair of profile draws each, so the
# corpus grows without new documents. The pool is 10.67M profiles against 2.5M
# multilingual templates, so a one-render cache draws a quarter as many
# identities as the pool holds and four renders draw as many. The renders of a
# document share its split, so no template ever straddles train and validation,
# and render 0 keeps the bare document id and the seed derived from it.
DEFAULT_RENDERS_PER_DOCUMENT = 1
TEMPLATE_COLUMNS = ("source_id", "row_idx", "language", "possible_leak",
                    "template", "spans", "kept_pii")
# The multiperson templates: the rows of a template
# set whose order persons need two or more profiles, with `persona` renumbered
# so the k-th distinct value of a field is person k, plus `persons` = K. The
# rows, shard names, ids and texts are the set's own, so a build reads the set
# and takes each row it holds from here instead; every other row has K <= 1.
DEFAULT_PERSONS_ROOT = str(DATASETS_DIR / "dataset_templates_multiperson" / "old_pii")
PERSON_COLUMNS = ("row_idx", "source_id", "template", "spans", "kept_pii", "persons")


def template_shards(templates_root: Path, source: str) -> list[Path]:
    """One corpus's parquet shards, in the order a build reads them."""
    shards = sorted((templates_root / source / "parquet").glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No parquet shards under {templates_root / source / 'parquet'}")
    return shards


def _row_mask(batch, language: str):
    mask = pc.invert(batch["possible_leak"])
    if language != ALL_LANGUAGES:
        mask = pc.and_(pc.equal(batch["language"], language), mask)
    return mask


def sample_source_indices(shards_by_source: Mapping[str, Sequence[Path]], *, language: str,
                          count: int, seed: int) -> tuple[frozenset[int], int]:
    """Draw ``count`` of the rows a build would read, uniformly over every source.

    Returns the drawn ``_source_index`` values and how many rows were eligible.
    Only the language and leak columns are read, so the draw costs a scan of
    two columns rather than of the templates.
    """
    eligible: list[int] = []
    source_index = 0
    for shards in shards_by_source.values():
        for path in shards:
            table = pq.read_table(path, columns=["language", "possible_leak"])
            mask = _row_mask(table, language).to_numpy()
            eligible.extend((source_index + np.flatnonzero(mask)).tolist())
            source_index += table.num_rows
    if count > len(eligible):
        raise ValueError(f"asked for {count:,} documents; only {len(eligible):,} are eligible")
    return frozenset(random.Random(f"{seed}:sample").sample(eligible, count)), len(eligible)


def person_rows(persons_root: Path, source: str, shard: Path) -> dict[tuple[int, str], dict]:
    """The multiperson rows of one template shard, by ``(row_idx, source_id)``.

    The twin shard has the same name under ``persons_root``. Every row it holds
    must be a row of ``shard``, or the two sets were not built from one another.
    """
    twin = persons_root / source / "parquet" / shard.name
    if not twin.is_file():
        raise FileNotFoundError(f"{shard} has no multiperson twin at {twin}")
    rows = {(int(row["row_idx"]), str(row["source_id"])): row
            for row in pq.read_table(twin, columns=list(PERSON_COLUMNS)).to_pylist()}
    keys = pq.read_table(shard, columns=["row_idx", "source_id"])
    missing = set(rows) - set(zip(keys["row_idx"].to_pylist(), keys["source_id"].to_pylist(),
                                  strict=True))
    if missing:
        raise ValueError(f"{twin} holds {len(missing):,} rows {shard} does not, e.g. "
                         f"{sorted(missing)[:3]}")
    return rows


def with_persons(row: dict, persons: Mapping[tuple[int, str], Mapping]) -> dict:
    """Take a row's order persons from its multiperson twin, or make it one person's.

    ``persons`` is K. A row the multiperson set does not hold needs at most one
    profile, so its own ``persona`` column (Privasis subject/other, OpenPII's
    label counter) is not read at all: :func:`~.planning.plan_template` makes
    every slot person 1.
    """
    twin = persons.get((int(row["row_idx"]), str(row["source_id"])))
    if twin is None:
        return {**row, "persons": 1}
    if twin["template"] != row["template"]:
        raise ValueError(f"{template_id(row)}: the multiperson row's template differs")
    return {**row, "spans": twin["spans"], "kept_pii": twin["kept_pii"],
            "persons": int(twin["persons"])}


def iter_template_chunks(shards_by_source: Mapping[str, Sequence[Path]], *, language: str,
                         chunk_size: int, limit: int | None,
                         selected: frozenset[int] | None = None,
                         persons_root: Path | None = None,
                         ) -> Iterator[tuple[int, list[dict]]]:
    """Yield chunks of leak-free templates of one language in stable source order.

    ``language`` is the code the shards write (``en``), or :data:`ALL_LANGUAGES`
    to keep every language they carry. ``selected``, from
    :func:`sample_source_indices`, keeps only the rows it names.
    ``persons_root`` takes each row the multiperson set holds from there
    (:func:`with_persons`) and gives every row its ``persons``.

    ``_source_index`` is the row's ordinal over every source's shards before
    filtering, so it identifies the upstream row whatever the filter.
    """
    chunk_index = source_index = 0
    pending: list[dict] = []
    for source, shards in shards_by_source.items():
        taken = 0
        for path in shards:
            persons = None if persons_root is None else person_rows(persons_root, source, path)
            batches = pq.ParquetFile(path).iter_batches(batch_size=chunk_size,
                                                        columns=list(TEMPLATE_COLUMNS))
            for batch in batches:
                mask = _row_mask(batch, language)
                offsets = np.flatnonzero(mask.to_numpy(zero_copy_only=False))
                for row, offset in zip(batch.filter(mask).to_pylist(), offsets, strict=True):
                    if limit is not None and taken >= limit:
                        break
                    if selected is not None and source_index + int(offset) not in selected:
                        continue
                    row["source"] = source
                    row["_source_index"] = source_index + int(offset)
                    pending.append(row if persons is None else with_persons(row, persons))
                    taken += 1
                source_index += batch.num_rows
                while len(pending) >= chunk_size:
                    yield chunk_index, pending[:chunk_size]
                    pending = pending[chunk_size:]
                    chunk_index += 1
                if limit is not None and taken >= limit:
                    break
            if limit is not None and taken >= limit:
                break
    if pending:
        yield chunk_index, pending


def template_id(row: Mapping[str, object]) -> str:
    """The document id one upstream row renders under."""
    return f"{row['source']}:{row['row_idx']}:{row['source_id']}"


def render_ids(document_id: str, renders: int) -> Iterator[str]:
    """Document ids for one template's renders: the id, then ``<id>#<k>``.

    The first render keeps the bare id, so its profile draws, address shapes
    and date format are the ones a single-render build made. Every id is
    distinct, and :func:`document_split` is read from the bare id so the
    renders of one template land in one split.
    """
    yield document_id
    for replica in range(1, renders):
        yield f"{document_id}#{replica}"


def document_split(document_id: str, validation_percent: int) -> str:
    """Which split a document belongs to, from its id alone."""
    digest = hashlib.sha256(document_id.encode("utf-8")).hexdigest()
    return "validation" if int(digest, 16) % 100 < validation_percent else "train"


__all__ = [
    "ALL_LANGUAGES",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_LANGUAGE",
    "DEFAULT_PERSONS_ROOT",
    "DEFAULT_RENDERS_PER_DOCUMENT",
    "DEFAULT_SEED",
    "DEFAULT_TEMPLATES_ROOT",
    "DEFAULT_TEMPLATE_SOURCES",
    "DEFAULT_VALIDATION_PERCENT",
    "TEMPLATE_COLUMNS",
    "document_split",
    "iter_template_chunks",
    "person_rows",
    "render_ids",
    "sample_source_indices",
    "template_id",
    "template_shards",
    "with_persons",
]
