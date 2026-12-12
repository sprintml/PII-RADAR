"""Build ReGen's profile pool over the 27 benchmaxx fields, with regen_train's own cache builder.

ReGen samples the profile it conditions a document on from a Qwen-tokenized pool cache (``config.profile_pool_path``).
The ``benchmaxx`` exports point at ``10M_profiles_rendered_v1_qwen3_0.6B``, which states the 21 v1 fields only, while
every benchmaxx training prefix stated 27 (``BENCHMAXX_PROFILE_KEYS``: the 21 plus username, url, employer, occupation,
generic_id and iban). This script builds the same cache over the v2 training view: regen_train's
``profiles.pool.build_pooled_profile_cache`` with the benchmaxx schema in place of the 21-field one, so rows are
rendered by the same row normalizers and ``render_profile`` the training prefixes were, and split with the same seed and
validation size. The v2 view is the v1 view plus columns, in the same row order, so row k of every split is the profile
row k of the v1 cache states, with the six fields appended.

``--verify`` compares the build with that v1 cache. It checks the tokenizer fingerprint and, per subset and split, the
row count and the source rows. On a sample of rows it checks that the v2 text extends the v1 text by ``"; "`` plus the
new fields. A smoke build (``--max-records-per-subset``) splits differently, so its rows are matched by source index
instead of position.

In pii_masker this script loaded a regen_train checkout through ``sys.path``; here it imports this repo's
``src.edit_regen.data`` directly. Run from the repo root:

    python -m src.edit_regen.datagen.commands.build_regen_profile_pool --output <dir> [--verify]

``bash_scripts/datagen/profiles/build_regen_profile_pool.sbatch`` wraps exactly this.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pyarrow as pa
import typer

DEFAULT_SOURCE_ROOT = Path("/storage4/scronion/dataset_training_v2")
DEFAULT_REFERENCE = Path("/storage4/antoni/regen_train/data/10M_profiles/cache/10M_profiles_rendered_v1_qwen3_0.6B")
SUBSETS = ("profiles", "mockaroo_profiles")
SPLITS = ("train", "validation")
NEW_FIELD_SEPARATOR = "; "
VERIFY_SAMPLE = 5000
BUILD_COMMAND = "python -m src.edit_regen.datagen.commands.build_regen_profile_pool"

app = typer.Typer(add_completion=False)


def import_regen_train():
    """regen_train's pool module and contracts (imported lazily: they pull in torch and transformers)."""
    from src.edit_regen.data import contracts
    from src.edit_regen.data.profiles import pool

    return pool, contracts


def read_split(path: Path, columns: tuple[str, ...]) -> pa.Table:
    with pa.memory_map(str(path), "r") as source:
        return pa.ipc.open_stream(source).read_all().select(list(columns))


def verify(output: Path, reference: Path, tokenizer, *, sample: int, seed: int = 0) -> int:
    """Count the rows whose v2 rendering is not the v1 rendering plus the new fields; print a report per split."""
    import json

    new_manifest = json.loads((output / "manifest.json").read_text())
    old_manifest = json.loads((reference / "manifest.json").read_text())
    problems = 0
    if new_manifest["qwen_tokenizer_fingerprint"] != old_manifest["qwen_tokenizer_fingerprint"]:
        print("tokenizer fingerprint differs from the reference build")
        problems += 1
    rng = random.Random(seed)
    for subset in new_manifest["subsets"]:
        smoke = new_manifest["subsets"][subset]["source_record_count"] != old_manifest["subsets"][subset][
            "source_record_count"
        ]
        old_tables = {split: read_split(reference / subset / f"{split}.arrow", ("source_index", "input_ids"))
                      for split in SPLITS}
        old_positions = {}
        if smoke:
            for split, table in old_tables.items():
                indices = table.column("source_index").to_numpy()
                old_positions[split] = dict(zip(indices.tolist(), range(len(indices))))
        for split in SPLITS:
            new = read_split(output / subset / f"{split}.arrow", ("source_index", "input_ids"))
            old = old_tables[split]
            new_indices = new.column("source_index").to_numpy()
            if smoke:
                where = {s: (other, old_positions[other][int(s)]) for s in new_indices
                         for other in SPLITS if int(s) in old_positions[other]}
                unmatched = len(new_indices) - len(where)
            else:
                if len(new) != len(old) or not np.array_equal(new_indices, old.column("source_index").to_numpy()):
                    print(f"{subset}/{split}: rows are not aligned with the reference ({len(new)} vs {len(old)})")
                    problems += 1
                    continue
                unmatched = 0
            rows = range(len(new))
            picked = sorted(rng.sample(rows, min(sample, len(new)))) if len(new) > sample else list(rows)
            bad, examples = 0, []
            for row in picked:
                if smoke:
                    other, position = where.get(new_indices[row], (None, None))
                    if other is None:
                        continue
                    old_ids = old_tables[other].column("input_ids")[position].as_py()
                else:
                    old_ids = old.column("input_ids")[row].as_py()
                new_text = tokenizer.decode(new.column("input_ids")[row].as_py()[:-1])
                old_text = tokenizer.decode(old_ids[:-1])
                tail = new_text[len(old_text):]
                if not (new_text.startswith(old_text) and tail.startswith(NEW_FIELD_SEPARATOR)):
                    bad += 1
                    if len(examples) < 3:
                        examples.append((old_text[-80:], new_text[len(old_text) - 40:][:160]))
            problems += bad + unmatched
            print(f"{subset}/{split}: {len(new):,} rows, {len(picked):,} checked, {bad} not extending the v1 text, "
                  f"{unmatched} unmatched source rows")
            for old_end, new_part in examples:
                print(f"   v1 ...{old_end!r}\n   v2 ...{new_part!r}")
    return problems


@app.command()
def main(
    output: Path = typer.Option(..., help="Cache directory to write (one subdirectory per subset)."),
    source_root: Path = typer.Option(DEFAULT_SOURCE_ROOT, help="Training view stating the 27 fields."),
    reference: Path = typer.Option(DEFAULT_REFERENCE, help="The 21-field cache the export samples from today."),
    workers: int = typer.Option(32, help="Tokenizer worker processes."),
    max_records_per_subset: int | None = typer.Option(None, help="Cap rows per subset, for a smoke build."),
    validation_size: int | None = typer.Option(None, help="Rows held out per subset; default regen_train's (50,000)."),
    force: bool = typer.Option(False, help="Rebuild a subset whose cache already exists."),
    verify_build: bool = typer.Option(False, "--verify", help="Compare the build with --reference afterwards."),
    verify_only: bool = typer.Option(False, help="Skip the build and only compare."),
    sample: int = typer.Option(VERIFY_SAMPLE, help="Rows per split whose text is compared."),
) -> None:
    pool, contracts = import_regen_train()
    if not verify_only:
        # `build_pooled_profile_cache` reads its schema from this module global; the benchmaxx schema appends its
        # six fields after the 21, so the first 21 field ids keep their meaning.
        pool.TEN_M_PROFILE_SCHEMA = contracts.BENCHMAXX_PROFILE_SCHEMA
        manifest = pool.build_pooled_profile_cache(
            cache_path=output,
            source_root=source_root,
            subsets=SUBSETS,
            validation_size=pool.DEFAULT_VALIDATION_SIZE if validation_size is None else validation_size,
            split_seed=pool.DEFAULT_SPLIT_SEED,
            workers=workers,
            max_records_per_subset=max_records_per_subset,
            force=force,
            build_command=BUILD_COMMAND,
        )
        for subset, entry in manifest["subsets"].items():
            print(f"{subset}: " + ", ".join(f"{split} {meta['record_count']:,}" for split, meta in entry["splits"].items()))
    if verify_build or verify_only:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(pool.QWEN_REPOSITORY, revision=pool.QWEN_REVISION, use_fast=True)
        problems = verify(output, reference, tokenizer, sample=sample)
        print(f"verification: {problems} problem(s)")
        if problems:
            raise typer.Exit(1)


if __name__ == "__main__":
    app()
