"""Plain-function builders for the pool tests: source rows, parquet shards, cache readback."""

import json

import pyarrow as pa
import pyarrow.parquet as pq

from src.edit_regen.data.cache_utils import ArrowRows
from src.edit_regen.data.contracts import TEN_M_PROFILE_KEYS

OURS_COUNT = 64
MOCKAROO_COUNT = 32
VALIDATION_SIZE = 8


def pool_row(index: int, **overrides):
    """One pool row; every field stated unless explicitly overridden."""
    row = {"profile_id": f"row_{index:05d}", "source": "ours"}
    for field in TEN_M_PROFILE_KEYS:
        row[field] = f"{field}{index}"
    # `ours` addresses follow the source template, which the build prunes to
    # its first two parts; Mockaroo rows override this with a bare street.
    row["address"] = f"street{index}, {index}, postcode{index}, city{index}, country{index}"
    row.update(overrides)
    return row


def write_pool_parquet(directory, subset, rows, omit=()):
    """Write one subset's shards; `omit` drops columns from the schema.

    A dropped column is how an upstream view that stopped exporting a field
    looks on disk -- distinct from a column that is present but null.
    """
    target = directory / subset / "parquet"
    target.mkdir(parents=True)
    columns = [name for name in ["profile_id", "source", *TEN_M_PROFILE_KEYS]
               if name not in set(omit)]
    # Keep None as a real null: the pool's parquet is null, not the text "None".
    table = pa.table(
        {name: [None if row[name] is None else str(row[name]) for row in rows]
         for name in columns},
        schema=pa.schema([pa.field(name, pa.string()) for name in columns]),
    )
    # Two shards, so the builder's shard-then-row ordering is exercised.
    half = max(1, len(rows) // 2)
    pq.write_table(table.slice(0, half), target / "part-00000-of-00002.parquet")
    pq.write_table(table.slice(half), target / "part-00001-of-00002.parquet")


class PoolSplit:
    """One split of a built subset cache, read back the way `ProfilePool` does."""

    def __init__(self, root, subset, split):
        self.manifest = json.loads((root / subset / "manifest.json").read_text())
        self._rows = ArrowRows(root / subset / self.manifest["splits"][split]["filename"])
        self.profile_keys = tuple(self.manifest["profile_keys"])
        self.field_fill = dict(self.manifest["field_fill"])

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, index):
        return self._rows[index]


BRAZIL_ADDRESS = "Alameda Lagoa Real, 217, 46425-000, Lagoa Real, Brazil"


def brazil_row(**overrides):
    """A Brazilian row in the pool's five-part address form, for the render-time rewrites."""
    row = dict(profile_id="br_0000", region="BR", address=BRAZIL_ADDRESS,
               postcode="46425-000", city="Lagoa Real", country="Brazil")
    return {**row, **overrides}
