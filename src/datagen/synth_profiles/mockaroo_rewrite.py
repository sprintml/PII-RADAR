"""Enriching a cleaned Mockaroo export root in place, shard for shard.

Rows are enriched in parallel chunks (`mockaroo_enrich.enrich_row`), then the steps that need the
whole set run in one ordered pass in the parent: regenerated phones and IPs are issued and settled
against each other and against the `avoid` roots, the regenerated phones are spelled (fanned out
again, the slow part), and duplicates on the unique fields are nulled. Each shard is then rewritten
with the enriched columns replaced, Mockaroo's extra phone columns dropped, and a `provenance` map;
the root's manifest gains an `enrichment` section.
"""

from __future__ import annotations

import json
import multiprocessing as mp
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .mockaroo_enrich import ENRICHED_CANONICAL_FIELDS, ENRICHED_FIELDS, ENRICHED_UNIQUE_FIELDS, INPUT_FIELDS
from .mockaroo_enrich import PROVENANCE_FIELD, enrich_row, enrichment_rules, null_duplicates, provenance_tally
from .mockaroo_enrich import region_ranks
from .mockaroo_ips import IP_FIELD, assign_regenerated_ips, choose_ip
from .mockaroo_phones import DROPPED_PHONE_COLUMNS, PHONE_CANONICAL_FIELD, PHONE_FIELD, TALLY_REJECTED, PhoneChoice
from .mockaroo_phones import assign_regenerated, choose_phone, is_regenerated, rejection_tally, render_chunk
from .render import canonical_field
from .resources import Resources
from .resources_build import PHONES_FILE
from .writer import JSONL_DIR, MANIFEST_FILE, PARQUET_DIR, parquet_shards, read_manifest, write_jsonl, write_parquet

Echo = Callable[[str], None]
Enriched = tuple[dict[str, str | None], dict[str, str]]

# Set once per worker so the shapes and reference date are inherited, not pickled per chunk.
_STATE: dict[str, object] = {}


def _init_worker(pack_dir: Path, reference_date: date, seed: int, reissue_regenerated: bool) -> None:
    _STATE.update(
        shapes=Resources(pack_dir).identifier_shapes(),
        reference_date=reference_date,
        seed=seed,
        reissue_regenerated=reissue_regenerated,
    )


def _enrich_chunk(chunk: tuple[list[dict[str, object]], list[int]]) -> tuple[list[Enriched], list[PhoneChoice]]:
    """The enrichment of one chunk plus the phone choices, kept separately for the rejection tally."""
    rows, ranks = chunk
    reissue = bool(_STATE["reissue_regenerated"])
    shapes, reference_date, seed = _STATE["shapes"], _STATE["reference_date"], _STATE["seed"]
    choices = [choose_phone(row, region=str(row["region"]), reissue_regenerated=reissue) for row in rows]
    enriched = [
        enrich_row(
            row, region_rank=rank, shapes=shapes, reference_date=reference_date, seed=seed,  # type: ignore[arg-type]
            phone_choice=choice, ip_choice=choose_ip(row, reissue_regenerated=reissue),
        )  # fmt: skip
        for row, rank, choice in zip(rows, ranks, choices)
    ]
    return enriched, choices


def _render_chunk(args: tuple[list[tuple[str, str, str]], int]) -> list[str]:
    items, seed = args
    return render_chunk(items, seed=seed)


def _taken_values(roots: Sequence[Path], fields: Sequence[str]) -> dict[str, set[str]]:
    """Every value the other sets hold on the unique fields, canonical twins included."""
    taken: dict[str, set[str]] = {name: set() for name in fields}
    for root in roots:
        for parquet_path in sorted((root / PARQUET_DIR).glob("*.parquet")):
            schema_names = set(pq.read_schema(parquet_path).names)
            for name in fields:
                for column in (name, canonical_field(name)):
                    if column in schema_names:
                        values = pq.read_table(parquet_path, columns=[column])[column].to_pylist()
                        taken[name].update(value for value in values if value)
    return taken


def _rewrite_shard(args: tuple[Path, Path, Sequence[Enriched]]) -> None:
    """Replace the enriched columns of one shard; the Mockaroo phone columns leave with them."""
    parquet_path, jsonl_path, added = args
    table = pq.read_table(parquet_path)
    if table.num_rows != len(added):
        raise ValueError(f"{parquet_path}: {table.num_rows} rows but {len(added)} enrichments")
    for name in (*ENRICHED_FIELDS, *ENRICHED_CANONICAL_FIELDS, *DROPPED_PHONE_COLUMNS, PROVENANCE_FIELD):
        if name in table.column_names:
            table = table.drop_columns([name])
    for name in (*ENRICHED_FIELDS, *ENRICHED_CANONICAL_FIELDS):
        table = table.append_column(name, pa.array([values[name] for values, _ in added], pa.string()))
    provenances = [sorted(provenance.items()) for _, provenance in added]
    table = table.append_column(PROVENANCE_FIELD, pa.array(provenances, pa.map_(pa.string(), pa.string())))
    write_parquet(table, parquet_path)
    rows = table.to_pylist()
    for row, pairs in zip(rows, provenances):
        row[PROVENANCE_FIELD] = dict(pairs)
    # Mockaroo's own column order, unlike the synth set's sorted keys.
    write_jsonl(jsonl_path, rows, sort_keys=False)


def enrich_root(
    root: Path, pack: Path, *, phones: Path | None, reference: date, seed: int, workers: int, chunk_size: int,
    avoid: Sequence[Path], reissue_regenerated: bool, echo: Echo = print,
) -> dict[str, object]:  # fmt: skip
    """Enrich every shard of `root` in place and return the `enrichment` section written to its manifest."""
    phones_path = phones if phones is not None else pack / PHONES_FILE
    prefixes_by_region: dict[str, list[str]] = json.loads(phones_path.read_text(encoding="utf-8"))
    manifest = read_manifest(root)
    pairs = []
    for parquet_path in parquet_shards(root):
        jsonl_path = root / JSONL_DIR / f"{parquet_path.stem}.jsonl.gz"
        if not jsonl_path.exists():
            raise FileNotFoundError(f"no jsonl twin for {parquet_path}")
        pairs.append((parquet_path, jsonl_path))
    # Only the columns the enrichment reads; a consolidated root no longer has the extra phone columns.
    inputs_by_shard = []
    for parquet_path, _ in pairs:
        present = pq.read_schema(parquet_path).names
        columns = [column for column in INPUT_FIELDS if column in present]
        inputs_by_shard.append(pq.read_table(parquet_path, columns=columns).to_pylist())
    flat_inputs = [row for rows in inputs_by_shard for row in rows]
    regions = [str(row["region"]) for row in flat_inputs]
    profile_ids = [str(row["profile_id"]) for row in flat_inputs]
    echo(f"{len(flat_inputs):,} rows across {len(pairs)} shards")

    ranks = region_ranks(regions)
    starts = range(0, len(flat_inputs), chunk_size)
    chunks = [(flat_inputs[i : i + chunk_size], ranks[i : i + chunk_size]) for i in starts]
    added: list[Enriched] = []
    choices: list[PhoneChoice] = []
    with mp.Pool(workers, initializer=_init_worker, initargs=(pack, reference, seed, reissue_regenerated)) as pool:
        for part, part_choices in pool.imap(_enrich_chunk, chunks):
            added.extend(part)
            choices.extend(part_choices)
            if len(added) % (chunk_size * 20) < chunk_size:
                echo(f"  enriched {len(added):,}")

    taken = _taken_values(avoid, (*ENRICHED_UNIQUE_FIELDS, PHONE_FIELD, IP_FIELD))
    phone_outcomes = assign_regenerated(
        added,  # type: ignore[arg-type]
        regions=regions,
        profile_ids=profile_ids,
        prefixes_by_region=prefixes_by_region,
        taken=taken[PHONE_FIELD],
        seed=seed,
        render=False,
    )
    phone_outcomes.update(rejection_tally(choices))
    ip_outcomes = assign_regenerated_ips(added, taken=taken[IP_FIELD], seed=seed)  # type: ignore[arg-type]
    # A consolidated root has no extra phone columns left to reject, so the consolidation run's
    # rejection counts are carried forward rather than reported as zero.
    previous_outcomes: dict[str, int] = manifest.get("enrichment", {}).get("phone_outcomes", {})  # type: ignore
    phone_outcomes.update(
        {
            key: count
            for key, count in previous_outcomes.items()
            if key.startswith(f"{TALLY_REJECTED}:") and key not in phone_outcomes
        }
    )

    # Spell every regenerated number in place; each spelling is parsed back, so it is fanned out.
    to_render = [i for i, (_, provenance) in enumerate(added) if is_regenerated(provenance)]
    items = [(str(added[i][0][PHONE_CANONICAL_FIELD]), regions[i], profile_ids[i]) for i in to_render]
    with mp.Pool(workers) as pool:
        parts = pool.map(_render_chunk, [(items[j : j + chunk_size], seed) for j in range(0, len(items), chunk_size)])
    rendered = [text for part in parts for text in part]
    for i, text in zip(to_render, rendered):
        added[i][0][PHONE_FIELD] = text
    echo(f"  rendered {len(rendered):,} regenerated phones")

    nulled_duplicates = null_duplicates(added, taken=taken)
    # Each shard's slice of `added` (rows are in shard order), rewritten in parallel.
    jobs = []
    cursor = 0
    for (parquet_path, jsonl_path), rows in zip(pairs, inputs_by_shard):
        jobs.append((parquet_path, jsonl_path, added[cursor : cursor + len(rows)]))
        cursor += len(rows)
    with mp.Pool(min(workers, len(jobs))) as pool:
        pool.map(_rewrite_shard, jobs)

    null_by_field = {name: sum(1 for values, _ in added if not values[name]) for name in ENRICHED_FIELDS}
    manifest["enrichment"] = {
        "rules": enrichment_rules(),
        "pack_dir": str(pack),
        "phones_path": str(phones_path),
        "reference_date": reference.isoformat(),
        "seed": seed,
        "avoided_roots": [str(path) for path in avoid],
        "n_rows": len(added),
        "null_by_field": null_by_field,
        "null_share_by_field": {name: count / max(len(added), 1) for name, count in null_by_field.items()},
        "duplicates_nulled_by_field": dict(nulled_duplicates),
        "phone_outcomes": dict(sorted(phone_outcomes.items())),
        "ip_outcomes": dict(sorted(ip_outcomes.items())),
        "provenance_by_field": provenance_tally(provenance for _, provenance in added),
        "count_by_region": dict(Counter(regions).most_common()),
    }
    (root / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    echo(f"rewrote {len(pairs)} shards under {root}")
    echo(f"  null by field: {null_by_field}")
    echo(f"  duplicates nulled: {dict(nulled_duplicates)}")
    echo(f"  phones: {dict(sorted(phone_outcomes.items()))}")
    echo(f"  ips: {dict(sorted(ip_outcomes.items()))}")
    return manifest["enrichment"]  # type: ignore[return-value]
