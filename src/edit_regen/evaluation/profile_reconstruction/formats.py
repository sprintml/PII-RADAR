"""Format templates for identifier fields, mined from the corpus itself.

The pool states identifiers in several spellings on purpose -- ``iban`` appears
both as ``br2968463126533913489222376bg`` and ``BR47 4159 3881 3511 1339 9143
143P Y``, ``date_of_birth`` as ``07/06/1957`` and as ``17 May 1992`` -- so a
hand-written regex per field would score the corpus itself as invalid.  Instead
every value is reduced to a run-length character-class template and the set of
templates a field actually takes is read off the training rows.

Nothing here imports ``evaluation.generation``: its per-field rules are loose
sanity checks, whereas these templates are read off the corpus itself.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from src.edit_regen.data.contracts import TEN_M_IDENTIFIER_FIELDS, TEN_M_PROFILE_SCHEMA
from src.edit_regen.data.profiles.pool import (
    DEFAULT_SPLIT_SEED,
    DEFAULT_VALIDATION_SIZE,
    shard_row_counts,
    subset_shards,
    validation_flags,
)
from src.edit_regen.evaluation.artifact_io import write_json


DEFAULT_SOURCE_ROOT = "/storage4/scronion/dataset_full"
REGION_FIELD = "region"
MAXIMUM_TEMPLATED_LENGTH = 128
LONG_VALUE_TEMPLATE = "LONG"
EMPTY_VALUE_TEMPLATE = ""
_READ_BATCH_ROWS = 65_536


_LENGTHLESS_CLASSES = frozenset("AaL")


def value_template(value: str, *, relaxed: bool = False) -> str:
    """Reduce one value to a run-length character-class skeleton.

    ``4895-3700-3279-2142`` becomes ``D4-D4-D4-D4``: digit and literal runs
    keep their exact length because it is usually the diagnostic part of a
    fixed-width identifier (a group size, a checksum digit, a fixed-length
    code).  Letter runs (``A``/``a``/``L``) drop their length instead and
    template as the bare class, e.g. ``RWA-7X9Q2L5`` becomes ``A-DaDaDaD``:
    free-text words and names -- an email local part, a domain label, a
    person's name embedded in a document number -- take on essentially every
    length, so counting them turns one format into a combinatorial explosion
    of near-duplicate templates and starves the long tail (this is why an
    email's mined-inventory coverage of its *own* validation split used to
    sit near 60% instead of near 100%: `ten_m_ours_1m.json` alone held 49k
    distinct email templates, 20k of them seen exactly once in ~1M rows).
    Punctuation is kept verbatim, so a template still shows the separators a
    reader recognises the field by.  Because literals are never alphanumeric,
    a class symbol can never be confused with a literal character.

    ``relaxed`` merges digits and letters into one ``X`` class, which keeps
    its length: hex-valued fields need it exact, since under the strict rule
    a MAC address takes dozens of templates purely from which nibbles
    happened to land on digits, while relaxed gives every MAC the same
    ``X2:X2:X2:X2:X2:X2``.
    """
    if len(value) > MAXIMUM_TEMPLATED_LENGTH:
        return LONG_VALUE_TEMPLATE
    pieces: list[str] = []
    current: str | None = None
    run = 0

    def flush() -> None:
        nonlocal current, run
        if current is not None:
            if current in _LENGTHLESS_CLASSES:
                pieces.append(current)
            else:
                pieces.append(current if run == 1 else f"{current}{run}")
        current = None
        run = 0

    for character in value:
        if character.isspace():
            symbol = " "
        elif relaxed and character.isalnum():
            symbol = "X"
        elif character.isdigit():
            symbol = "D"
        elif character.isalpha():
            if not character.isascii():
                symbol = "L"
            else:
                symbol = "A" if character.isupper() else "a"
        else:
            symbol = character
        if symbol == current:
            run += 1
            continue
        flush()
        current = symbol
        run = 1
    flush()
    return "".join(pieces)


def _increment(counter: dict[str, int], key: str) -> None:
    counter[key] = counter.get(key, 0) + 1


def _source_fingerprint(shards: Sequence[Path], counts: Sequence[int]) -> str:
    """Identify the scanned shards without hashing 800 MB of parquet."""
    digest = hashlib.sha256()
    for path, rows in zip(shards, counts, strict=True):
        digest.update(f"{path.name}:{rows}:{path.stat().st_size}\n".encode())
    return digest.hexdigest()


def _shard_quotas(counts: Sequence[int], limit: int | None) -> list[int | None]:
    """Split a row budget evenly across shards, capped by each shard's size.

    The pool's shards are ordered by country, so reading the first ``limit``
    rows of the subset would inventory Brazil and nothing else.  Spreading the
    budget shard by shard is what makes the per-region tallies meaningful.
    """
    if limit is None:
        return [None] * len(counts)
    quotas = [0] * len(counts)
    remaining = int(limit)
    # Several passes because a small shard cannot absorb its share; whatever it
    # leaves behind is redistributed rather than silently shrinking the sample.
    while remaining > 0:
        hungry = [i for i, count in enumerate(counts) if quotas[i] < count]
        if not hungry:
            break
        share, extra = divmod(remaining, len(hungry))
        if share == 0 and extra == 0:
            break
        progressed = False
        for rank, index in enumerate(hungry):
            want = share + (1 if rank < extra else 0)
            take = min(want, counts[index] - quotas[index])
            if take:
                quotas[index] += take
                remaining -= take
                progressed = True
        if not progressed:
            break
    return quotas


def _iter_rows(
    shards: Sequence[Path],
    counts: Sequence[int],
    columns: Sequence[str],
    *,
    limit: int | None,
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield ``(source_index, row)`` using the cache builder's global ordinals.

    Within a shard the pool stores each region as one contiguous block, so a
    shard's budget is taken at an even stride rather than off the front: a
    prefix would inventory Brazil and report every other region as unseen.
    Reading the columns is cheap next to templating them, so the whole shard is
    read and only the sampled rows are materialised as Python.
    """
    quotas = _shard_quotas(counts, limit)
    offset = 0
    for path, count, quota in zip(shards, counts, quotas, strict=True):
        if quota != 0:
            table = pq.ParquetFile(path).read(columns=list(columns))
            if quota is None or quota >= count:
                indices = range(count)
            else:
                stride = count / quota
                indices = [min(int(rank * stride), count - 1) for rank in range(quota)]
            for start in range(0, len(indices), _READ_BATCH_ROWS):
                window = list(indices[start : start + _READ_BATCH_ROWS])
                for local, row in zip(
                    window, table.take(window).to_pylist(), strict=True
                ):
                    yield offset + local, row
            del table
        offset += count


def mine_inventory(
    *,
    subset: str = "profiles",
    source_root: str | Path = DEFAULT_SOURCE_ROOT,
    fields: Sequence[str] = TEN_M_IDENTIFIER_FIELDS,
    rows: int | None = None,
    validation_size: int = DEFAULT_VALIDATION_SIZE,
    split_seed: int = DEFAULT_SPLIT_SEED,
) -> dict[str, Any]:
    """Read training rows and tally the templates each field takes.

    Validation rows are skipped using the cache builder's own split function, so
    an inventory never describes a row the evaluation will score against it.
    """
    fields = tuple(str(field) for field in fields)
    unknown = set(fields) - set(TEN_M_PROFILE_SCHEMA.keys)
    if unknown:
        raise ValueError(f"Not fields of {TEN_M_PROFILE_SCHEMA.name}: {sorted(unknown)}")
    shards = subset_shards(Path(source_root).resolve(), subset)
    counts = shard_row_counts(shards)
    held_out = validation_flags(sum(counts), int(validation_size), int(split_seed))

    tallies: dict[str, dict[str, Any]] = {
        field: {"global": {}, "relaxed": {}, "by_region": {}} for field in fields
    }
    scanned = 0
    columns = [REGION_FIELD, *(field for field in fields if field != REGION_FIELD)]
    for source_index, row in _iter_rows(shards, counts, columns, limit=rows):
        if held_out[source_index]:
            continue
        scanned += 1
        region = str(row.get(REGION_FIELD) or "")
        for field in fields:
            value = row.get(field)
            if value is None or value == "":
                continue
            value = str(value)
            tally = tallies[field]
            template = value_template(value)
            _increment(tally["global"], template)
            _increment(tally["relaxed"], value_template(value, relaxed=True))
            _increment(tally["by_region"].setdefault(region, {}), template)

    return {
        "schema": TEN_M_PROFILE_SCHEMA.name,
        "subset": subset,
        "source_root": str(Path(source_root).resolve()),
        "source_sha256": _source_fingerprint(shards, counts),
        "subset_rows": sum(counts),
        "rows_scanned": scanned,
        "rows_limit": rows,
        "split_seed": int(split_seed),
        "validation_size": int(validation_size),
        "fields": tallies,
    }


def write_inventory(path: str | Path, inventory: Mapping[str, Any]) -> Path:
    return write_json(Path(path), inventory)


def merge_inventories(*inventories: Mapping[str, Any]) -> dict[str, Any]:
    """Union the template tallies of several inventories over one schema."""
    if not inventories:
        raise ValueError("merge_inventories needs at least one inventory")
    if len(inventories) == 1:
        return dict(inventories[0])
    schemas = {str(inventory.get("schema", "")) for inventory in inventories}
    if len(schemas) != 1:
        raise ValueError(f"Cannot merge inventories of different schemas: {sorted(schemas)}")
    fields: dict[str, dict[str, Any]] = {}
    for inventory in inventories:
        for field, tally in (inventory.get("fields") or {}).items():
            merged = fields.setdefault(
                field, {"global": {}, "relaxed": {}, "by_region": {}}
            )
            for kind in ("global", "relaxed"):
                for template, count in (tally.get(kind) or {}).items():
                    merged[kind][template] = merged[kind].get(template, 0) + int(count)
            for region, templates in (tally.get("by_region") or {}).items():
                target = merged["by_region"].setdefault(region, {})
                for template, count in templates.items():
                    target[template] = target.get(template, 0) + int(count)
    return {
        "schema": schemas.pop(),
        "subset": "+".join(str(inventory.get("subset", "")) for inventory in inventories),
        "source_sha256": "+".join(
            str(inventory.get("source_sha256", "")) for inventory in inventories
        ),
        "rows_scanned": sum(int(inventory.get("rows_scanned", 0)) for inventory in inventories),
        "fields": fields,
    }


class InventoryScorer:
    """Membership tests against a mined inventory.

    A value counts as valid when its template was seen at all in the reference
    rows.  The rate this produces is only interpretable next to the same rate
    computed on the evaluation's own ground-truth values, which is why the
    metrics phase scores both: that target rate is the inventory's coverage
    ceiling, and anything below it is sampling, not model error.
    """

    def __init__(self, inventory: Mapping[str, Any]) -> None:
        self.schema = str(inventory.get("schema", ""))
        self.rows_scanned = int(inventory.get("rows_scanned", 0))
        self.source_sha256 = str(inventory.get("source_sha256", ""))
        fields = inventory.get("fields") or {}
        self.fields = tuple(sorted(fields))
        self._global: dict[str, frozenset[str]] = {}
        self._relaxed: dict[str, frozenset[str]] = {}
        self._by_region: dict[str, dict[str, frozenset[str]]] = {}
        for field, tally in fields.items():
            self._global[field] = frozenset(tally.get("global") or ())
            self._relaxed[field] = frozenset(tally.get("relaxed") or ())
            self._by_region[field] = {
                region: frozenset(templates)
                for region, templates in (tally.get("by_region") or {}).items()
            }

    @classmethod
    def load(
        cls, *paths: str | Path, required_fields: Sequence[str] = ()
    ) -> InventoryScorer:
        """Load one inventory, or the union of several.

        The 10M pool's two subsets are inventoried separately, so a consumer
        whose samples mix them (the DDIM monitor draws its cohort from both
        held-out splits) passes both paths and a value counts as valid when
        either subset states the template.  ``required_fields`` names the
        fields the caller will score; an inventory without templates for one
        of them would silently report that field as always invalid.
        """
        if not paths:
            raise ValueError("InventoryScorer.load needs at least one inventory")
        inventories = [
            json.loads(Path(path).read_text(encoding="utf-8")) for path in paths
        ]
        scorer = cls(merge_inventories(*inventories))
        missing = set(str(field) for field in required_fields) - set(scorer.fields)
        if missing:
            joined = ", ".join(str(path) for path in paths)
            raise ValueError(
                f"{joined} has no templates for {sorted(missing)}; mine an "
                "inventory covering every scored field or drop those fields "
                "from the scan"
            )
        return scorer

    def template_seen(self, field: str, value: str) -> bool:
        return value_template(value) in self._global.get(field, frozenset())

    def relaxed_template_seen(self, field: str, value: str) -> bool:
        return value_template(value, relaxed=True) in self._relaxed.get(
            field, frozenset()
        )

    def region_template_seen(self, field: str, region: str, value: str) -> bool:
        """Whether the template is one this field takes *in that region*.

        Sharper than the global test: a Brazilian IBAN skeleton on a German
        profile passes globally and fails here.  Regions absent from the
        inventory fall back to the global set rather than scoring zero.
        """
        regions = self._by_region.get(field)
        if not regions:
            return False
        templates = regions.get(region)
        if templates is None:
            return self.template_seen(field, value)
        return value_template(value) in templates


__all__ = [
    "DEFAULT_SOURCE_ROOT",
    "InventoryScorer",
    "merge_inventories",
    "mine_inventory",
    "value_template",
    "write_inventory",
]
