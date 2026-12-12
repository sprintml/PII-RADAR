"""Report on the `value_id`s of a v3 template build: how many documents hold two or more values of a type.

Those documents are the pool that teaches "a -> a', b -> b'". The report also counts name mentions left ambiguous
(a part contained in two people) and, for OpenPII, the agreement with the upstream `label_index` (the span
`persona`), which counts distinct values per label.

    python -m src.edit_regen.datagen.commands.report_template_value_ids --source privasis
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import typer

from src.edit_regen.datagen.common.paths import TEMPLATES_V3_ROOT
from src.edit_regen.datagen.synth_profiles.writer import PARQUET_DIR
from src.edit_regen.datagen.templates.export import source_dir
from src.edit_regen.datagen.templates.openpii import SOURCE_OPENPII
from src.edit_regen.datagen.templates.types import NAME_TYPE_SET
from src.edit_regen.datagen.templates.value_ids import (
    FAMILY_BY_TYPE,
    NAME_FAMILY,
    VALUE_ID_FIELD,
    name_clusters,
)

app = typer.Typer(add_completion=False)
BATCH_ROWS = 2_000
MULTI_VALUE = 2


@app.command()
def main(
    source: str = typer.Option(..., "--source", help="openpii or privasis."),
    out_root: Path = typer.Option(TEMPLATES_V3_ROOT, "--out-root"),
) -> None:
    """Stream every shard of one source and print the per-type value counts."""
    paths = sorted((source_dir(out_root, source) / PARQUET_DIR).glob("*.parquet"))
    if not paths:
        raise typer.BadParameter(f"no parquet shards under {source_dir(out_root, source)}")
    n_rows = 0
    rows_with: Counter[str] = Counter()
    rows_with_several: Counter[str] = Counter()
    max_values: Counter[str] = Counter()
    rows_with_any_several = 0
    ambiguous_mentions = rows_with_ambiguity = 0
    # OpenPII: does one (type, label_index) hold one value id, and one value id one (type, label_index)?
    index_groups = index_groups_one_id = id_groups = id_groups_one_index = 0
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_ROWS, columns=["template", "spans"]):
            for row in batch.to_pylist():
                n_rows += 1
                ids_by_family: dict[str, set[int]] = defaultdict(set)
                for span in row["spans"]:
                    ids_by_family[FAMILY_BY_TYPE.get(span["type"], span["type"])].add(span[VALUE_ID_FIELD])
                several = False
                for family, ids in ids_by_family.items():
                    rows_with[family] += 1
                    max_values[family] = max(max_values[family], len(ids))
                    if len(ids) >= MULTI_VALUE:
                        rows_with_several[family] += 1
                        several = True
                rows_with_any_several += int(several)
                if NAME_FAMILY in ids_by_family:
                    _, ambiguous = name_clusters(row["template"], row["spans"])
                    ambiguous_mentions += ambiguous
                    rows_with_ambiguity += int(ambiguous > 0)
                if source == SOURCE_OPENPII:
                    ids_by_index: dict[tuple[str, int], set[int]] = defaultdict(set)
                    indices_by_id: dict[int, set[tuple[str, int]]] = defaultdict(set)
                    for span in row["spans"]:
                        if span["type"] in NAME_TYPE_SET:
                            continue
                        index = (span["type"], span["persona"])
                        ids_by_index[index].add(span[VALUE_ID_FIELD])
                        indices_by_id[span[VALUE_ID_FIELD]].add(index)
                    index_groups += len(ids_by_index)
                    index_groups_one_id += sum(len(ids) == 1 for ids in ids_by_index.values())
                    id_groups += len(indices_by_id)
                    id_groups_one_index += sum(len(indices) == 1 for indices in indices_by_id.values())
    typer.echo(f"{source}: {n_rows:,} rows; rows with 2+ values of some family: {rows_with_any_several:,} "
               f"({rows_with_any_several / n_rows:.1%})")
    typer.echo(f"  {'family':<16} {'rows':>10} {'rows 2+ values':>15} {'share':>7} {'max':>5}")
    for family, count in rows_with.most_common():
        typer.echo(f"  {family:<16} {count:>10,} {rows_with_several[family]:>15,} "
                   f"{rows_with_several[family] / count:>7.1%} {max_values[family]:>5}")
    typer.echo(f"ambiguous name mentions: {ambiguous_mentions:,} in {rows_with_ambiguity:,} rows")
    if source == SOURCE_OPENPII and index_groups:
        typer.echo(f"label_index agreement (non-name spans): {index_groups_one_id / index_groups:.2%} of "
                   f"(type, label_index) groups hold one value_id; {id_groups_one_index / id_groups:.2%} of "
                   f"value_ids sit under one (type, label_index)")


if __name__ == "__main__":
    app()
