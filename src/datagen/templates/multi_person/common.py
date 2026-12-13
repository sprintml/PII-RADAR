"""Shared by every step of the multi-person build: its constants and settings, block references, document ids and
splits, survivors and token counts."""

from __future__ import annotations

import hashlib
import itertools
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

import pandas as pd
from tokenizers import Tokenizer

from ...common.hashing import derive_seed
from ...common.paths import DATA_DIR
from ..dataset import shard_paths, source_dir
from ..openpii import SOURCE_OPENPII
from ..privasis import SOURCE_PRIVASIS
from ..types import NAME_TYPE_SET, TEMPLATE_TYPES_V1

SOURCE_MULTI_PERSON: Final = "multi_person"
BUILD_VERSION: Final = 1
TEMPLATE_SOURCES: Final = (SOURCE_OPENPII, SOURCE_PRIVASIS)
WORK_DIR: Final = DATA_DIR / "templates" / SOURCE_MULTI_PERSON
QUOTAS_NAME: Final = "quotas.json"
BUILD_STATS_NAME: Final = "build_stats.json"
REPORT_NAME: Final = "report.md"
EVAL_SET_DIR: Final = DATA_DIR / "benchmarks" / "multi_person_validation"
TOKENIZER_PATH: Final = Path("/storage4/multimodal_memorization/radar_model/PII-RADAR/tokenizer.json")

# radar_train `corpus.document_split`: sha256 of the document id, mod 100, below the validation percent.
BUCKETS: Final = 100
VALIDATION_PERCENT: Final = 1
TRAIN: Final = "train"
VALIDATION: Final = "validation"

# Census kinds and document compositions.
SINGLE: Final = "single"
NATURAL: Final = "natural"
HYBRID: Final = "hybrid"
MERGED: Final = "merged"
# Types whose masked value must not also stand unmasked elsewhere in the text: upstream annotated only some mentions
# of a name or an identifier, and the bare one would keep the person's real-looking value next to its surrogate.
# Address parts and dates are left out (a city or country is often mentioned for other reasons).
SURVIVOR_TYPES: Final = NAME_TYPE_SET | frozenset(
    {"EMAIL", "PHONE", "DOB", "CREDIT_CARD", "NATIONAL_ID", "TAX_ID", "PASSPORT", "DRIVER_LICENSE"}
)
MIN_SURVIVOR_LENGTH: Final = 4
# The build reads the v1 template sets, whose placeholders are the 19 v1 types (v2 adds `<URL>` etc., which v1 text
# can hold literally, e.g. as an XML tag).
V1_TYPE_SET: Final = frozenset(TEMPLATE_TYPES_V1)

K_VALUES: Final = (1, 2, 3, 4)
MAX_K: Final = max(K_VALUES)
DEFAULT_TARGETS: Final = MappingProxyType({1: 10_000, 2: 15_000, 3: 15_000, 4: 40_000})
DEFAULT_MIN_GROUPS: Final = 4
DEFAULT_FALLBACK_GROUPS: Final = 3
NATURAL_MIN_GROUPS: Final = 2
DEFAULT_MAX_USES: Final = 2
DEFAULT_TEMPER: Final = 0.5
DEFAULT_HYBRID_SHARE: Final = 0.1
DEFAULT_HEADER_SHARE: Final = 0.3
DEFAULT_MAX_TOKENS: Final = 7_500
DEFAULT_NUM_SHARDS: Final = 8
DEFAULT_SEED: Final = 20261005
TEMPLATE_COLUMNS: Final = ("source_id", "row_idx", "language", "script", "template", "spans", "kept_pii", "unlocated",
                           "possible_leak")

# A block: one template, as (source, shard, position in the shard).
Ref = tuple[str, int, int]


@dataclass(frozen=True)
class Settings:
    """The build's knobs (the CLI's options)."""

    targets: Mapping[int, int] = field(default_factory=lambda: dict(DEFAULT_TARGETS))
    min_groups: int = DEFAULT_MIN_GROUPS
    fallback_groups: int = DEFAULT_FALLBACK_GROUPS
    max_uses: int = DEFAULT_MAX_USES
    temper: float = DEFAULT_TEMPER
    hybrid_share: float = DEFAULT_HYBRID_SHARE
    header_share: float = DEFAULT_HEADER_SHARE
    max_tokens: int = DEFAULT_MAX_TOKENS
    validation_percent: int = VALIDATION_PERCENT
    seed: int = DEFAULT_SEED

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready form for the manifest and the quota report."""
        knobs = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "targets"}
        return {"targets": {str(k): n for k, n in sorted(self.targets.items())}, **knobs}


def rng_for(settings: Settings, *parts: object) -> random.Random:
    """The build's random stream for one decision, seeded by the settings' seed and `parts`."""
    return random.Random(derive_seed(SOURCE_MULTI_PERSON, BUILD_VERSION, settings.seed, *parts))


def radar_bucket(source: str, row_idx: int, source_id: str) -> int:
    """radar_train's split bucket of a template (`corpus.document_split`): sha256 of `source:row_idx:source_id`."""
    return int(hashlib.sha256(f"{source}:{row_idx}:{source_id}".encode()).hexdigest(), 16) % BUCKETS


def split_of(bucket: int, validation_percent: int = VALIDATION_PERCENT) -> str:
    return VALIDATION if bucket < validation_percent else TRAIN


def salted_source_id(row_idx: int, base: str, bucket: int) -> str:
    """The first `<base>-<salt>` whose document id lands in `bucket` (about `BUCKETS` tries)."""
    return next(source_id for source_id in (f"{base}-{salt}" for salt in itertools.count())
                if radar_bucket(SOURCE_MULTI_PERSON, row_idx, source_id) == bucket)


def appears(value: str, text: str) -> bool:
    """Whether `value` stands in `text` as a whole word sequence (not inside a longer word)."""
    return value in text and re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text) is not None


def values_standing_in(spans: Sequence[Mapping[str, Any]], template: str) -> bool:
    """Whether the value of a masked name or identifier among `spans` stands unmasked in `template`."""
    return any(span["type"] in SURVIVOR_TYPES and len(value := str(span["value"] or "").strip()) >= MIN_SURVIVOR_LENGTH
               and appears(value, template) for span in spans)


@lru_cache(maxsize=1)
def _tokenizer() -> Tokenizer:
    return Tokenizer.from_file(str(TOKENIZER_PATH))


def count_tokens(texts: Sequence[str]) -> list[int]:
    """Qwen3 tokens of each text (the PII-RADAR export's tokenizer, no special tokens)."""
    return [len(encoding.ids) for encoding in _tokenizer().encode_batch(list(texts), add_special_tokens=False)]


def shard_number(path: Path) -> int:
    """The index in a `part-XXXXX-of-YYYYY.parquet` name."""
    return int(path.name.split("-")[1])


def template_shards(templates_root: Path, source: str) -> list[Path]:
    paths = shard_paths(source_dir(templates_root, source))
    if not paths:
        raise FileNotFoundError(f"no parquet shards under {source_dir(templates_root, source)}")
    return paths


def refs_of(frame: pd.DataFrame) -> list[Ref]:
    """The block references of census rows, in row order."""
    return list(zip(frame["source"], frame["shard"].astype(int), frame["position"].astype(int)))
