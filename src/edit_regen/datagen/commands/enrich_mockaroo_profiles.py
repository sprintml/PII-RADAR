"""Add username, URL, age, passport, country-specific identifiers, one phone and a public IP to the cleaned Mockaroo export, in place.

Shards are rewritten with the new columns and a `provenance` map appended, Mockaroo's eight phone
columns plus `preferred_phone_type` / `phone_extension` are reduced to a single `phone_number`
(`src/edit_regen/datagen/synth_profiles/mockaroo_phones.py`), and the `ip_address` the export nulled is
regenerated (`src/edit_regen/datagen/synth_profiles/mockaroo_ips.py`); `manifest.json` gains an `enrichment`
section. The pack
supplies the measured identifier shapes; `--phones` the verified prefix tables, which must cover the
export's regions (`python -m src.edit_regen.datagen.commands.build_phone_prefix_tables`).

    python -m src.edit_regen.datagen.commands.enrich_mockaroo_profiles \\
        --root /storage4/multimodal_memorization/ReGen/mockaroo_profiles \\
        --pack /data2/bartekmarek/PII_screp/synth_profiles_regen/pack \\
        --phones /data2/bartekmarek/PII_screp/synth_profiles_regen/pack/phones_all_regions.json \\
        --avoid /storage4/multimodal_memorization/ReGen/profiles
"""

from __future__ import annotations

import gzip
import json
import multiprocessing as mp
from collections import Counter
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import typer

from src.edit_regen.datagen.synth_profiles.mockaroo_enrich import (
    DEFAULT_REFERENCE_DATE,
    DEFAULT_SEED,
    ENRICHED_CANONICAL_FIELDS,
    ENRICHED_FIELDS,
    ENRICHED_UNIQUE_FIELDS,
    INPUT_FIELDS,
    PROVENANCE_FIELD,
    enrich_row,
    enrichment_rules,
    null_duplicates,
    provenance_tally,
    region_ranks,
)
from src.edit_regen.datagen.synth_profiles.mockaroo_ips import IP_FIELD, assign_regenerated_ips, choose_ip
from src.edit_regen.datagen.synth_profiles.mockaroo_phones import (
    DROPPED_PHONE_COLUMNS,
    PHONE_FIELD,
    TALLY_REJECTED,
    PhoneChoice,
    assign_regenerated,
    choose_phone,
    is_regenerated,
    rejection_tally,
    render_chunk,
)
from src.edit_regen.datagen.synth_profiles.resources import Resources
from src.edit_regen.datagen.synth_profiles.resources_build import PHONES_FILE

app = typer.Typer(add_completion=False)

MANIFEST_NAME = "manifest.json"
PARQUET_DIR = "parquet"
JSONL_DIR = "jsonl"
LIST_FIELDS = frozenset({"nulled_fields", "gazetteer_misses"})

# Set once per worker so the shapes and reference date are inherited, not pickled per chunk.
_STATE: dict[str, object] = {}


def _init_worker(pack_dir: str, reference_date: date, seed: int, reissue_regenerated: bool) -> None:
    _STATE["shapes"] = Resources(Path(pack_dir)).identifier_shapes()
    _STATE["reference_date"] = reference_date
    _STATE["seed"] = seed
    _STATE["reissue_regenerated"] = reissue_regenerated


Enriched = tuple[dict[str, str | None], dict[str, str]]


def _enrich_chunk(
    chunk: tuple[list[dict[str, object]], list[int]],
) -> tuple[list[Enriched], list[PhoneChoice]]:
    """The enrichment of one chunk plus the phone choices, kept separately for the rejection tally."""
    rows, ranks = chunk
    reissue = bool(_STATE["reissue_regenerated"])
    choices = [choose_phone(row, region=str(row["region"]), reissue_regenerated=reissue) for row in rows]
    enriched = [
        enrich_row(
            row,
            region_rank=rank,
            shapes=_STATE["shapes"],  # type: ignore[arg-type]
            reference_date=_STATE["reference_date"],  # type: ignore[arg-type]
            seed=_STATE["seed"],  # type: ignore[arg-type]
            phone_choice=choice,
            ip_choice=choose_ip(row, reissue_regenerated=reissue),
        )
        for row, rank, choice in zip(rows, ranks, choices)
    ]
    return enriched, choices


def _render_chunk(args: tuple[list[tuple[str, str, str]], int]) -> list[str]:
    items, seed = args
    return render_chunk(items, seed=seed)


def _chunks(
    rows: Sequence[dict[str, object]], ranks: Sequence[int], size: int
) -> list[tuple[list[dict[str, object]], list[int]]]:
    return [
        (list(rows[i : i + size]), list(ranks[i : i + size]))
        for i in range(0, len(rows), size)
    ]


def _taken_values(roots: Sequence[Path], fields: Sequence[str] = ENRICHED_UNIQUE_FIELDS) -> dict[str, set[str]]:
    """Every value the other sets hold on the unique fields, canonical twins included."""
    taken: dict[str, set[str]] = {name: set() for name in fields}
    for root in roots:
        for parquet_path in sorted((root / PARQUET_DIR).glob("*.parquet")):
            schema_names = set(pq.read_schema(parquet_path).names)
            for name in fields:
                for column in (name, f"{name}_canonical"):
                    if column in schema_names:
                        taken[name].update(
                            v
                            for v in pq.read_table(parquet_path, columns=[column])[
                                column
                            ].to_pylist()
                            if v
                        )
    return taken


def _rewrite_shard(args: tuple[Path, Path, Sequence[Enriched]]) -> None:
    """Replace the enriched columns of one shard; the Mockaroo phone columns leave with them."""
    parquet_path, jsonl_path, added = args
    table = pq.read_table(parquet_path)
    if table.num_rows != len(added):
        raise ValueError(
            f"{parquet_path}: {table.num_rows} rows but {len(added)} enrichments"
        )
    for name in (*ENRICHED_FIELDS, *ENRICHED_CANONICAL_FIELDS, *DROPPED_PHONE_COLUMNS, PROVENANCE_FIELD):
        if name in table.column_names:
            table = table.drop_columns([name])
    for name in (*ENRICHED_FIELDS, *ENRICHED_CANONICAL_FIELDS):
        table = table.append_column(
            name, pa.array([values[name] for values, _ in added], pa.string())
        )
    table = table.append_column(
        PROVENANCE_FIELD,
        pa.array(
            [sorted(provenance.items()) for _, provenance in added],
            pa.map_(pa.string(), pa.string()),
        ),
    )
    pq.write_table(table, parquet_path, compression="zstd")
    with gzip.open(jsonl_path, "wt", encoding="utf-8") as handle:
        for row, (_, provenance) in zip(table.to_pylist(), added):
            row[PROVENANCE_FIELD] = dict(sorted(provenance.items()))
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _shard_paths(root: Path) -> list[tuple[Path, Path]]:
    pairs = []
    for parquet_path in sorted((root / PARQUET_DIR).glob("*.parquet")):
        jsonl_path = root / JSONL_DIR / f"{parquet_path.stem}.jsonl.gz"
        if not jsonl_path.exists():
            raise FileNotFoundError(f"no jsonl twin for {parquet_path}")
        pairs.append((parquet_path, jsonl_path))
    if not pairs:
        raise FileNotFoundError(f"no parquet shards under {root / PARQUET_DIR}")
    return pairs


@app.command()
def main(
    root: Path = typer.Option(
        ..., help="The Mockaroo export root holding parquet/, jsonl/ and manifest.json."
    ),
    pack: Path = typer.Option(..., help="Resource pack with identifier_shapes.json."),
    phones: Path | None = typer.Option(
        None, help="Verified phone-prefix tables (phones.json); defaults to the pack's own, which covers fewer regions."
    ),
    reference_date: str = typer.Option(
        DEFAULT_REFERENCE_DATE.isoformat(), help="Date ages are computed against."
    ),
    seed: int = typer.Option(DEFAULT_SEED),
    workers: int = typer.Option(64),
    chunk_size: int = typer.Option(10_000, help="Rows per worker job."),
    avoid: list[Path] = typer.Option(
        [], help="Other profile roots whose unique-field values must not reappear here."
    ),
    reissue_regenerated: bool = typer.Option(
        False,
        "--reissue-regenerated",
        help="Draw the regenerated and absent phones again from the current tables; kept Mockaroo phones stay. "
        "For applying a rebuilt prefix table to an already consolidated root.",
    ),
) -> None:
    """Enrich every shard in place and record what was added in the manifest."""
    reference = date.fromisoformat(reference_date)
    phones_path = phones if phones is not None else pack / PHONES_FILE
    prefixes_by_region: dict[str, list[str]] = json.loads(phones_path.read_text(encoding="utf-8"))
    manifest_path = root / MANIFEST_NAME
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )
    pairs = _shard_paths(root)
    # A consolidated root no longer has the extra phone columns; read whatever of the inputs is there.
    inputs_by_shard: list[list[dict[str, object]]] = [
        pq.read_table(
            parquet_path, columns=[c for c in INPUT_FIELDS if c in pq.read_schema(parquet_path).names]
        ).to_pylist()
        for parquet_path, _ in pairs
    ]
    flat_inputs = [row for rows in inputs_by_shard for row in rows]
    regions = [str(row["region"]) for row in flat_inputs]
    ranks = region_ranks(regions)
    typer.echo(f"{len(flat_inputs):,} rows across {len(pairs)} shards")

    with mp.Pool(
        workers, initializer=_init_worker, initargs=(str(pack), reference, seed, reissue_regenerated)
    ) as pool:
        added: list[Enriched] = []
        choices: list[PhoneChoice] = []
        for part, part_choices in pool.imap(_enrich_chunk, _chunks(flat_inputs, ranks, chunk_size)):
            added.extend(part)
            choices.extend(part_choices)
            if len(added) % (chunk_size * 20) < chunk_size:
                typer.echo(f"  enriched {len(added):,}")
    taken = _taken_values(avoid, (*ENRICHED_UNIQUE_FIELDS, PHONE_FIELD, IP_FIELD))
    profile_ids = [str(row["profile_id"]) for row in flat_inputs]
    phone_outcomes = assign_regenerated(
        added,
        regions=regions,
        profile_ids=profile_ids,
        prefixes_by_region=prefixes_by_region,
        taken=taken[PHONE_FIELD],
        seed=seed,
        render=False,
    )
    phone_outcomes.update(rejection_tally(choices))
    ip_outcomes = assign_regenerated_ips(added, taken=taken[IP_FIELD], seed=seed)
    # A consolidated root has no extra phone columns left to reject, so the consolidation run's
    # rejection counts are carried forward rather than reported as zero.
    previous_outcomes: dict[str, int] = manifest.get("enrichment", {}).get("phone_outcomes", {})
    phone_outcomes.update(
        {key: count for key, count in previous_outcomes.items() if key.startswith(f"{TALLY_REJECTED}:") and key not in phone_outcomes}
    )
    # Spelling the regenerated numbers is the slow part (each spelling is parsed back), so it is fanned out.
    to_render = [i for i, (_, provenance) in enumerate(added) if is_regenerated(provenance)]
    render_items = [(str(added[i][0][PHONE_FIELD + "_canonical"]), regions[i], profile_ids[i]) for i in to_render]
    with mp.Pool(workers) as pool:
        rendered = [
            text
            for part in pool.map(
                _render_chunk, [(render_items[j : j + chunk_size], seed) for j in range(0, len(render_items), chunk_size)]
            )
            for text in part
        ]
    for i, text in zip(to_render, rendered):
        added[i][0][PHONE_FIELD] = text
    typer.echo(f"  rendered {len(rendered):,} regenerated phones")
    nulled_duplicates = null_duplicates(added, taken=taken)

    jobs = []
    cursor = 0
    for (parquet_path, jsonl_path), rows in zip(pairs, inputs_by_shard):
        jobs.append((parquet_path, jsonl_path, added[cursor : cursor + len(rows)]))
        cursor += len(rows)
    with mp.Pool(min(workers, len(jobs))) as pool:
        pool.map(_rewrite_shard, jobs)

    null_by_field = {
        name: sum(1 for values, _ in added if not values[name])
        for name in ENRICHED_FIELDS
    }
    manifest["enrichment"] = {
        "rules": enrichment_rules(),
        "pack_dir": str(pack),
        "phones_path": str(phones_path),
        "reference_date": reference.isoformat(),
        "seed": seed,
        "avoided_roots": [str(root) for root in avoid],
        "n_rows": len(added),
        "null_by_field": null_by_field,
        "null_share_by_field": {
            name: count / max(len(added), 1) for name, count in null_by_field.items()
        },
        "duplicates_nulled_by_field": dict(nulled_duplicates),
        "phone_outcomes": dict(sorted(phone_outcomes.items())),
        "ip_outcomes": dict(sorted(ip_outcomes.items())),
        "provenance_by_field": provenance_tally(provenance for _, provenance in added),
        "count_by_region": dict(
            Counter(str(row["region"]) for row in flat_inputs).most_common()
        ),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    typer.echo(f"rewrote {len(pairs)} shards under {root}")
    typer.echo(f"  null by field: {null_by_field}")
    typer.echo(f"  duplicates nulled: {dict(nulled_duplicates)}")
    typer.echo(f"  phones: {dict(sorted(phone_outcomes.items()))}")
    typer.echo(f"  ips: {dict(sorted(ip_outcomes.items()))}")


if __name__ == "__main__":
    app()
