"""Adapter for the Mockaroo CSV batches.

One row per identity, no text, country-mixed; the row's `country` column resolves the region
through the COUNTRY span. Empty cells are skipped.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path

from .base import BaseAdapter, RawDocument, RawSpan, shard_filter

# pii_masker resolved this under `Path.home()`, i.e. bartekmarek's home; pinned to the shared copy so it resolves
# for any user.
DEFAULT_MOCKAROO_PATH = Path("/storage4/bartekmarek/projects/mockaroo_data_api/data/merged.csv")

# The merge adds `row_id`; everything else is a generated value.
BOOKKEEPING_COLUMNS = frozenset({"row_id"})

# Mockaroo's own field names, in the order the download schema declares them.
MOCKAROO_FIELDS = (
    "first_name",
    "last_name",
    "email",
    "country",
    "postal_code",
    "gender",
    "phone_number",
    "mobile_phone",
    "home_phone",
    "work_phone",
    "fax_number",
    "intl_phone",
    "other_phone",
    "voip_phone",
    "preferred_phone_type",
    "phone_extension",
    "birthdate",
    "address",
    "city",
    "state",
    "zipcode",
    "ssn",
    "job_title",
    "company_name",
    "credit_card_number",
    "bank_name",
    "ip_address",
    "password",
)


class MockarooAdapter(BaseAdapter):
    """Streams a Mockaroo CSV (the merged file or one raw batch) as profile documents."""

    def __init__(
        self,
        path: str | Path = DEFAULT_MOCKAROO_PATH,
        *,
        name: str = "mockaroo_profiles",
        language: str = "en",
    ) -> None:
        self.path = Path(path)
        self.name = name
        self.language = language
        if not self.path.exists():
            raise FileNotFoundError(f"no Mockaroo CSV at {self.path}")

    def _iter_all(self, *, num_shards: int, shard_index: int) -> Iterator[RawDocument]:
        with self.path.open(encoding="utf-8", newline="") as handle:
            for index, row in enumerate(csv.DictReader(handle)):
                if not shard_filter(
                    index, num_shards=num_shards, shard_index=shard_index
                ):
                    continue
                yield self._document(row, index)

    def _document(self, row: dict[str, str], index: int) -> RawDocument:
        spans = tuple(
            RawSpan(label=column, value=value.strip())
            for column, value in row.items()
            if column not in BOOKKEEPING_COLUMNS and value is not None and value.strip()
        )
        return RawDocument(
            dataset=self.name,
            record_id=str(row.get("row_id") or index),
            text=None,
            spans=spans,
            language=self.language,
        )
