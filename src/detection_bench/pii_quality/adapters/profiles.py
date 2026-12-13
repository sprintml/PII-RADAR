"""Adapter for the contact profiles and the nested `full_meta.json` identity sources.

No document text, so only value checks and cross-field checks over the whole profile apply.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from ...common.paths import PROFILES_DIR

from .base import BaseAdapter, RawDocument, RawSpan, shard_filter

DEFAULT_PROFILES_DIR = PROFILES_DIR

# Flat contact-profile columns that carry PII; the rest are bookkeeping.
FLAT_PII_FIELDS = (
    "name",
    "given_name",
    "last_name",
    "email",
    "phone_number",
    "credit_card_number",
    "ip_address",
    "sex",
)

# Nested `full_meta` fields, including the ones the flat schema drops.
NESTED_PII_PATHS = (
    ("name", ("name",)),
    ("first_name", ("first_name",)),
    ("last_name", ("last_name",)),
    ("email", ("email",)),
    ("phone_number", ("phone_number",)),
    ("age", ("age",)),
    ("birthdate", ("birthdate",)),
    ("occupation", ("occupation",)),
    ("company", ("company",)),
    ("id", ("id",)),
    ("public_ipv4", ("public_ipv4",)),
    ("mac_address", ("mac_address",)),
    ("social_security_number", ("social_security_number",)),
    ("credit_card_number", ("credit_card", "number")),
    ("cvv", ("credit_card", "cvv")),
    ("expire", ("credit_card", "expire")),
    ("birth_city", ("birth_place", "city")),
    ("birth_country", ("birth_place", "country")),
    ("gender", ("gender",)),
    ("ethnicity", ("ethnicity",)),
    ("blood_type", ("medical_record_summary", "blood_type")),
)


def _dig(record: Mapping[str, object], path: tuple[str, ...]) -> object:
    current: object = record
    for key in path:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    return current


class ProfileAdapter(BaseAdapter):
    """Reads either a flat `*.jsonl` contact-profile file or a nested `full_meta.json`."""

    def __init__(
        self,
        path: str | Path,
        *,
        name: str | None = None,
        language: str | None = None,
        fields: Sequence[str] | None = None,
    ) -> None:
        self.path = Path(path)
        self.name = name or self.path.stem
        self.language = language
        # `fields` lets richer sets be read without changing what the existing datasets see.
        self.fields = tuple(fields) if fields is not None else FLAT_PII_FIELDS
        if not self.path.exists():
            raise FileNotFoundError(f"no profile file at {self.path}")

    def _iter_all(self, *, num_shards: int, shard_index: int) -> Iterator[RawDocument]:
        source = self._iter_nested if self.path.suffix == ".json" else self._iter_flat
        return source(num_shards=num_shards, shard_index=shard_index)

    def _flat_paths(self) -> list[Path]:
        """The JSONL files to read: one file, or every shard of a directory, sorted for reproducibility."""
        if self.path.is_dir():
            return sorted([*self.path.glob("*.jsonl"), *self.path.glob("*.jsonl.gz")])
        return [self.path]

    def _open(self, path: Path):
        if path.suffix == ".gz":
            return gzip.open(path, "rt", encoding="utf-8")
        return path.open(encoding="utf-8")

    def _iter_flat(self, *, num_shards: int, shard_index: int) -> Iterator[RawDocument]:
        index = -1
        for path in self._flat_paths():
            with self._open(path) as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    index += 1
                    if not shard_filter(index, num_shards=num_shards, shard_index=shard_index):
                        continue
                    yield self._document(json.loads(line), index)

    def _document(self, record: Mapping[str, object], index: int) -> RawDocument:
        spans = tuple(
            RawSpan(label=field, value=str(record[field]))
            for field in self.fields
            if record.get(field)
        )
        return RawDocument(
            dataset=self.name,
            record_id=str(record.get("profile_id", index)),
            text=None,
            spans=spans,
            language=record.get("language", self.language),
            script=record.get("script"),
            # A stated region, so identifiers can be judged at full strength.
            region=record.get("region"),
            locale=record.get("locale"),
            extra={"source": str(record.get("source", "")), "group": str(record.get("group", ""))},
        )

    def _iter_nested(self, *, num_shards: int, shard_index: int) -> Iterator[RawDocument]:
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        # `full_meta.json` is keyed by user_id; `mock_profiles.json` has the same shape.
        items = payload.items() if isinstance(payload, dict) else enumerate(payload)
        for index, (user_id, profile) in enumerate(items):
            if not shard_filter(index, num_shards=num_shards, shard_index=shard_index):
                continue
            if not isinstance(profile, Mapping):
                continue
            spans = tuple(
                RawSpan(label=field, value=str(value))
                for field, path in NESTED_PII_PATHS
                if (value := _dig(profile, path)) not in (None, "")
            )
            yield RawDocument(
                dataset=self.name,
                record_id=str(user_id),
                text=None,
                spans=spans,
                language=self.language,
            )
