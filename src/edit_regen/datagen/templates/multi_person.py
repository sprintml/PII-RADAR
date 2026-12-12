"""Multi-person training templates: documents of K = 1-4 people, each person holding several profile fields.

ReGen conditions a document on one profile, and its training folds every person of a template onto it. A K-profile
model needs documents whose people each hold several PII, and the `<TYPE>` templates have almost none (every person
with 3+ core groups: 2.0k two-person documents, 84 three-person, 35 four-person). This build makes them from the
two template sets, as a new template source `multi_person` in the same schema:

- natural: Privasis records whose every profile value has an owner (`persons.privasis_attribution`);
- hybrid: a natural two-person record joined with another one or with one or two single-person blocks;
- merged: K clean single-person templates of one language and split (`persons.single_attribution`).

Contract for the regen_train build (also in the dataset's README):

- The `persona` of every span and kept value is the person number 1..K, in the order of the persons' first name
  mention (a header line included); the prefix lists the K target profiles in that order.
- Blocks are joined by at least one blank line, so regen_train's birth-cue rule (it reads the line above a bare date)
  never reads across blocks, and no text between blocks holds a word: rule lines, and an optional header line of
  `<FULL_NAME>` (and `(<EMAIL>)`) slots that mentions every person once more, far from their block.
- `bucket` is regen_train's split bucket (`corpus.document_split`) of the document id `multi_person:<row_idx>:
  <source_id>`. It is the smallest bucket of the document's blocks (the `source_id` is salted until it is), so at any
  validation percent a document is in validation exactly when one of its blocks is.

Work files (census, quotas, build statistics, report) live under `WORK_DIR`; the dataset under
`TEMPLATES_ROOT/multi_person`.
"""

from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import math
import multiprocessing as mp
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache, reduce
from operator import and_
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from ..benchmarks.persons import PERSONS_VERSION, count_persons, distinct_values, is_name_span
from ..common.hashing import derive_seed
from ..common.paths import DATA_DIR, TEMPLATES_ROOT
from ..synth_profiles.writer import JSONL_DIR, PARQUET_COMPRESSION, PARQUET_DIR, write_manifest
from .export import DATASET_NAME, MANIFEST_NAME, ROW_GROUP_SIZE, _git_commit, arrow_schema, shard_stem, source_dir
from .openpii import SOURCE_OPENPII
from .persons import (
    GROUP_BY_KIND,
    ONE_VALUE_KINDS,
    OWNED_TYPES,
    SEVERAL_PERSONS,
    Attribution,
    Person,
    TemplateRecord,
    name_gold,
    privasis_attribution,
    single_attribution,
    value_key,
)
from .privasis import SOURCE_PRIVASIS
from .types import (
    EMAIL,
    FULL_NAME,
    NAME_TYPE_SET,
    PLACEHOLDER_FORMAT,
    PLACEHOLDER_RE,
    TEMPLATE_TYPES_V1,
    TEMPLATE_VERSION_V2,
)

SOURCE_MULTI_PERSON: Final = "multi_person"
BUILD_VERSION: Final = 1
TEMPLATE_SOURCES: Final = (SOURCE_OPENPII, SOURCE_PRIVASIS)
WORK_DIR: Final = DATA_DIR / "templates" / SOURCE_MULTI_PERSON
CENSUS_DIR: Final = "census"
QUOTAS_NAME: Final = "quotas.json"
BUILD_STATS_NAME: Final = "build_stats.json"
REPORT_NAME: Final = "report.md"
EVAL_SET_DIR: Final = DATA_DIR / "benchmarks" / "multi_person_validation"
TOKENIZER_PATH: Final = Path("/storage4/multimodal_memorization/regen_model/ReGen/tokenizer.json")

# regen_train `corpus.document_split`: sha256 of the document id, mod 100, below the validation percent.
BUCKETS: Final = 100
VALIDATION_PERCENT: Final = 1
TRAIN: Final = "train"
VALIDATION: Final = "validation"

# Census kinds and document compositions.
SINGLE: Final = "single"
NATURAL: Final = "natural"
HYBRID: Final = "hybrid"
MERGED: Final = "merged"
POSSIBLE_LEAK: Final = "possible_leak"
UNLOCATED: Final = "unlocated"
# A missed name or profile value would stay in the text verbatim, as a person nobody's profile describes.
UNLOCATED_TYPES: Final = NAME_TYPE_SET | OWNED_TYPES
SURVIVOR: Final = "survivor"
# Types whose masked value must not also stand unmasked elsewhere in the text: upstream annotated only some mentions
# of a name or an identifier, and the bare one would keep the person's real-looking value next to its surrogate.
# Address parts and dates are left out (a city or country is often mentioned for other reasons).
SURVIVOR_TYPES: Final = NAME_TYPE_SET | frozenset(
    {"EMAIL", "PHONE", "DOB", "CREDIT_CARD", "NATIONAL_ID", "TAX_ID", "PASSPORT", "DRIVER_LICENSE"}
)
MIN_SURVIVOR_LENGTH: Final = 4
# A v1 placeholder string that is no span: an XML tag named like a type (`<DOB><DOB></DOB>`) reads as a placeholder
# to anything that parses the text rather than the offsets.
LITERAL_PLACEHOLDER: Final = "literal_placeholder"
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
HEADER_EMAIL_SHARE: Final = 0.5
DEFAULT_MAX_TOKENS: Final = 7_500
DEFAULT_NUM_SHARDS: Final = 8
DEFAULT_SEED: Final = 20261005
# Replacement blocks kept per (language, split), as a share of the blocks it needs plus a floor.
RESERVE_SHARE: Final = 0.05
RESERVE_FLOOR: Final = 50
MAX_REPLACEMENTS: Final = 20
# Tokens a separator and a header slot add on top of the blocks' own (the check counts the merged text exactly).
SEPARATOR_TOKENS: Final = 6
HEADER_TOKENS_PER_PERSON: Final = 25

SEPARATOR_BY_NAME: Final = MappingProxyType(
    {"blank": "\n\n", "dashes": "\n\n---\n\n", "stars": "\n\n* * *\n\n", "equals": "\n\n=====\n\n"}
)
# A one-block document has no separator.
NO_SEPARATOR: Final = "none"
HEADER_GAP: Final = "\n\n"
HEADER_JOINERS: Final = ("; ", " · ")
HEADER_LABEL: Final = "header"
NO_HEADER: Final = "none"
TOP: Final = "top"
BOTTOM: Final = "bottom"
SCRIPT_BY_NAME: Final = MappingProxyType({"Latin": "Latn"})
TEMPLATE_COLUMNS: Final = (
    "source_id",
    "row_idx",
    "language",
    "script",
    "template",
    "spans",
    "kept_pii",
    "unlocated",
    "possible_leak",
)
CENSUS_SCHEMA: Final = pa.schema(
    [
        ("source", pa.string()),
        ("shard", pa.int16()),
        ("position", pa.int32()),
        ("row_idx", pa.int64()),
        ("source_id", pa.string()),
        ("language", pa.string()),
        ("bucket", pa.int8()),
        ("kind", pa.string()),
        ("reason", pa.string()),
        ("persons", pa.int8()),
        ("min_groups", pa.int8()),
        ("groups_mask", pa.int8()),
        ("max_values", pa.int16()),
        ("tokens", pa.int32()),
    ]
)
PERSONA_SEMANTICS: Final = (
    "person number 1..K in the order of the persons' first name mention (header included); "
    "every value a person owns carries its number"
)
SPLIT_RULE: Final = (
    "bucket = int(sha256('multi_person:<row_idx>:<source_id>').hexdigest(), 16) % 100 = smallest bucket of the "
    "document's blocks (each `<source>:<row_idx>:<source_id>`); validation when bucket < validation_percent"
)

# A block: one template, as (source, shard, position in the shard).
Ref = tuple[str, int, int]


# --- Ids, splits and text ------------------------------------------------------------------------------------------


def regen_bucket(source: str, row_idx: int, source_id: str) -> int:
    """regen_train's split bucket of a template (`corpus.document_split`): sha256 of `source:row_idx:source_id`."""
    digest = hashlib.sha256(f"{source}:{row_idx}:{source_id}".encode()).hexdigest()
    return int(digest, 16) % BUCKETS


def split_of(bucket: int, validation_percent: int = VALIDATION_PERCENT) -> str:
    """The split a bucket lands in."""
    return VALIDATION if bucket < validation_percent else TRAIN


def salted_source_id(row_idx: int, base: str, bucket: int) -> str:
    """The first `<base>-<salt>` whose document id lands in `bucket` (about `BUCKETS` tries)."""
    for salt in itertools.count():
        source_id = f"{base}-{salt}"
        if regen_bucket(SOURCE_MULTI_PERSON, row_idx, source_id) == bucket:
            return source_id
    raise AssertionError("itertools.count() never ends")


def filled(row: TemplateRecord) -> tuple[str, list[dict[str, Any]]]:
    """The template with every placeholder replaced by its original value, and the spans at their new offsets."""
    template = str(row["template"])
    pieces: list[str] = []
    spans: list[dict[str, Any]] = []
    cursor = length = 0
    for span in sorted(row["spans"], key=lambda item: item["start"]):
        pieces.append(template[cursor : span["start"]])
        length += span["start"] - cursor
        value = str(span["value"] or "")
        spans.append({**span, "start": length, "end": length + len(value)})
        pieces.append(value)
        length += len(value)
        cursor = span["end"]
    pieces.append(template[cursor:])
    return "".join(pieces), spans


def appears(value: str, text: str) -> bool:
    """Whether `value` stands in `text` as a whole word sequence (not inside a longer word)."""
    return value in text and re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text) is not None


def surviving_value(row: TemplateRecord) -> bool:
    """Whether a masked name or identifier of the template also stands unmasked in its text."""
    template = str(row["template"])
    return any(
        span["type"] in SURVIVOR_TYPES
        and len(value := str(span["value"] or "").strip()) >= MIN_SURVIVOR_LENGTH
        and appears(value, template)
        for span in row["spans"]
    )


def literal_placeholder(row: TemplateRecord) -> bool:
    """Whether the template holds a v1 placeholder string that is not one of its spans."""
    spans = {(span["start"], span["end"]) for span in row["spans"]}
    return any(
        (match.start(), match.end()) not in spans
        for match in PLACEHOLDER_RE.finditer(str(row["template"]))
        if match.group(1) in V1_TYPE_SET
    )


def filled_text(row: TemplateRecord) -> str:
    """The template with every placeholder replaced by its original value."""
    return filled(row)[0]


@lru_cache(maxsize=1)
def _tokenizer(path: str) -> Tokenizer:
    return Tokenizer.from_file(path)


def count_tokens(texts: Sequence[str], tokenizer_path: Path = TOKENIZER_PATH) -> list[int]:
    """Qwen3 tokens of each text (the ReGen export's tokenizer, no special tokens)."""
    encodings = _tokenizer(str(tokenizer_path)).encode_batch(list(texts), add_special_tokens=False)
    return [len(encoding.ids) for encoding in encodings]


def normalized_script(script: str) -> str:
    """ISO 15924 code of a template's script (Privasis writes `Latin`)."""
    return SCRIPT_BY_NAME.get(script, script)


# --- Census --------------------------------------------------------------------------------------------------------


def census_row(row: TemplateRecord, source: str) -> dict[str, Any]:
    """One template's eligibility as a block: its kind (single, natural or '' with the reason), its persons, their
    fewest core groups, the groups all of them hold, and the most values one of them owns of one field."""
    out: dict[str, Any] = {"kind": "", "reason": "", "persons": 0, "min_groups": 0, "groups_mask": 0, "max_values": 0}
    if row["possible_leak"]:
        return {**out, "reason": POSSIBLE_LEAK}
    if any(item["type"] in UNLOCATED_TYPES for item in row["unlocated"]):
        return {**out, "reason": UNLOCATED}
    if surviving_value(row):
        return {**out, "reason": SURVIVOR}
    if literal_placeholder(row):
        return {**out, "reason": LITERAL_PLACEHOLDER}
    attribution, kind = single_attribution(row, source), SINGLE
    if source == SOURCE_PRIVASIS and attribution.reason == SEVERAL_PERSONS:
        attribution, kind = privasis_attribution(row), NATURAL
    if not attribution.ok:
        return {**out, "reason": attribution.reason}
    people = attribution.persons
    return {
        **out,
        "kind": kind,
        "persons": len(people),
        "min_groups": min(len(person.groups) for person in people),
        "groups_mask": reduce(and_, (person.groups_mask for person in people)),
        "max_values": max(person.max_values for person in people),
    }


@dataclass(frozen=True)
class CensusTask:
    """One template shard to census."""

    source: str
    path: str
    out_path: str
    tokenizer_path: str


def shard_number(path: Path) -> int:
    """The index in a `part-XXXXX-of-YYYYY.parquet` name."""
    return int(path.name.split("-")[1])


def census_shard(task: CensusTask) -> dict[str, int]:
    """Census one shard to `task.out_path`; the reasons tally comes back."""
    path = Path(task.path)
    shard = shard_number(path)
    rows: list[dict[str, Any]] = []
    position = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2_048, columns=list(TEMPLATE_COLUMNS)):
        records = batch.to_pylist()
        outs = [census_row(record, task.source) for record in records]
        eligible = [index for index, out in enumerate(outs) if out["kind"]]
        tokens = count_tokens([filled_text(records[index]) for index in eligible], Path(task.tokenizer_path))
        tokens_by_index = dict(zip(eligible, tokens))
        for index, (record, out) in enumerate(zip(records, outs)):
            rows.append(
                {
                    "source": task.source,
                    "shard": shard,
                    "position": position + index,
                    "row_idx": record["row_idx"],
                    "source_id": record["source_id"],
                    "language": record["language"],
                    "bucket": regen_bucket(task.source, record["row_idx"], record["source_id"]),
                    **out,
                    "tokens": tokens_by_index.get(index, -1),
                }
            )
        position += len(records)
    pq.write_table(pa.Table.from_pylist(rows, schema=CENSUS_SCHEMA), task.out_path)
    return dict(Counter(f"{row['kind'] or 'none'}:{row['reason'] or 'ok'}" for row in rows))


def template_shards(templates_root: Path, source: str) -> list[Path]:
    """One template source's parquet shards in order."""
    paths = sorted((source_dir(templates_root, source) / PARQUET_DIR).glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no parquet shards under {source_dir(templates_root, source)}")
    return paths


def census(
    *,
    templates_root: Path = TEMPLATES_ROOT,
    work_dir: Path = WORK_DIR,
    workers: int = 32,
    tokenizer_path: Path = TOKENIZER_PATH,
) -> dict[str, int]:
    """Census every template of both sources into `work_dir/census/<source>.<shard>.parquet`."""
    out_dir = work_dir / CENSUS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        CensusTask(source, str(path), str(out_dir / f"{source}.{shard_number(path):05d}.parquet"), str(tokenizer_path))
        for source in TEMPLATE_SOURCES
        for path in template_shards(templates_root, source)
    ]
    tally: Counter[str] = Counter()
    # Fork: the parent has imported `benchmarks.persons` (matplotlib, pandas, the eval) once.
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
        for counts in pool.map(census_shard, tasks):
            tally.update(counts)
    return dict(sorted(tally.items()))


def load_census(work_dir: Path = WORK_DIR) -> pd.DataFrame:
    """Every template's census row."""
    paths = sorted((work_dir / CENSUS_DIR).glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no census under {work_dir / CENSUS_DIR}; run the census first")
    return pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)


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
        return {
            "targets": {str(k): n for k, n in sorted(self.targets.items())},
            "min_groups": self.min_groups,
            "fallback_groups": self.fallback_groups,
            "max_uses": self.max_uses,
            "temper": self.temper,
            "hybrid_share": self.hybrid_share,
            "header_share": self.header_share,
            "max_tokens": self.max_tokens,
            "validation_percent": self.validation_percent,
            "seed": self.seed,
        }


def candidates(frame: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """The census rows that can be blocks: clean single-person templates with `fallback_groups`+ core groups, and
    natural records of 2..`MAX_K` persons each with `NATURAL_MIN_GROUPS`+; one value per field, within the token
    cap. `rich` marks the first-choice singles (`min_groups`+)."""
    single = (frame["kind"] == SINGLE) & (frame["min_groups"] >= settings.fallback_groups)
    natural = (
        (frame["kind"] == NATURAL)
        & frame["persons"].between(2, MAX_K)
        & (frame["min_groups"] >= NATURAL_MIN_GROUPS)
    )
    keep = (single | natural) & (frame["max_values"] <= 1) & frame["tokens"].between(0, settings.max_tokens)
    out = frame[keep].copy()
    out["split"] = np.where(out["bucket"] < settings.validation_percent, VALIDATION, TRAIN)
    out["rich"] = out["min_groups"] >= settings.min_groups
    return out.reset_index(drop=True)


# --- Quotas --------------------------------------------------------------------------------------------------------


def water_fill(weights: Mapping[str, float], capacity: Mapping[str, float], total: float) -> dict[str, float]:
    """Shares of `total` in proportion to `weights` with no key above its `capacity`; what a capped key cannot take
    goes to the others in the same proportion. The shares sum to less than 1 when the capacities cannot hold
    `total`."""
    shares: dict[str, float] = {}
    active = sorted(key for key in weights if weights[key] > 0)
    remaining = 1.0
    while active and remaining > 0 and total > 0:
        weight_sum = sum(weights[key] for key in active)
        capped = [key for key in active if remaining * weights[key] / weight_sum * total > capacity[key]]
        if not capped:
            shares.update({key: remaining * weights[key] / weight_sum for key in active})
            break
        for key in capped:
            shares[key] = capacity[key] / total
            remaining -= shares[key]
        active = [key for key in active if key not in capped]
    return {key: shares.get(key, 0.0) for key in sorted(weights)}


def apportion(total: int, shares: Mapping[str, float]) -> dict[str, int]:
    """Whole numbers in proportion to `shares` (largest remainder) summing to `total` times the shares' sum."""
    raw = {key: total * share for key, share in shares.items()}
    counts = {key: math.floor(value) for key, value in raw.items()}
    left = round(sum(raw.values())) - sum(counts.values())
    for key in sorted(raw, key=lambda key: (counts[key] - raw[key], key))[: max(left, 0)]:
        counts[key] += 1
    return counts


@dataclass(frozen=True)
class Quotas:
    """Documents per K and composition (merged ones per language), the language shares and capacities behind them,
    and what the targets lack."""

    natural: Mapping[int, int]
    hybrid: Mapping[int, int]
    merged: Mapping[int, Mapping[str, int]]
    shares: Mapping[str, float]
    capacity: Mapping[str, int]
    shortfall: Mapping[int, int]

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready form."""
        return {
            "natural": {str(k): n for k, n in sorted(self.natural.items())},
            "hybrid": {str(k): n for k, n in sorted(self.hybrid.items())},
            "merged": {str(k): dict(sorted(by_language.items())) for k, by_language in sorted(self.merged.items())},
            "shares": {language: round(share, 5) for language, share in sorted(self.shares.items())},
            "capacity": dict(sorted(self.capacity.items())),
            "shortfall": {str(k): n for k, n in sorted(self.shortfall.items())},
        }


def hybrid_mix(k: int, count: int) -> dict[str, int]:
    """How `count` hybrid documents of K persons are made: K=3 is a natural pair plus a single block; K=4 is half two
    natural pairs, half a natural pair plus two singles."""
    if k == 3:
        return {"2+1": count}
    if k == 4:
        return {"2+2": count // 2, "2+1+1": count - count // 2}
    return {}


def natural_uses(mix: Mapping[str, int]) -> int:
    """Natural pairs a hybrid mix consumes."""
    return sum(count * recipe.split("+").count("2") for recipe, count in mix.items())


def single_uses(mix: Mapping[str, int]) -> int:
    """Single blocks a hybrid mix consumes."""
    return sum(count * recipe.split("+").count("1") for recipe, count in mix.items())


def plan_quotas(blocks: pd.DataFrame, settings: Settings) -> Quotas:
    """Documents per K: every natural record up to the target, `hybrid_share` of K=3 and K=4 as hybrids (each
    natural pair in at most `max_uses` of them), the rest merged. Merged documents spread over languages with weights
    `rich pool ** temper`, water-filled so no language needs more single blocks than `max_uses` times its pool."""
    targets = settings.targets
    single = blocks[blocks["kind"] == SINGLE]
    natural = blocks[blocks["kind"] == NATURAL]
    natural_by_k = natural.groupby("persons").size()
    natural_quota = {k: min(int(natural_by_k.get(k, 0)), targets.get(k, 0)) if k > 1 else 0 for k in K_VALUES}
    hybrid_quota = {k: round(settings.hybrid_share * targets.get(k, 0)) if k >= 3 else 0 for k in K_VALUES}
    pairs = int(natural_by_k.get(2, 0))
    wanted = sum(natural_uses(hybrid_mix(k, n)) for k, n in hybrid_quota.items())
    if wanted > settings.max_uses * pairs:
        scale = settings.max_uses * pairs / wanted
        hybrid_quota = {k: math.floor(n * scale) for k, n in hybrid_quota.items()}
    merged_total = {k: max(targets.get(k, 0) - natural_quota[k] - hybrid_quota[k], 0) for k in K_VALUES}
    rich_pool = single[single["rich"]].groupby("language").size()
    pool = single.groupby("language").size()
    languages = sorted(pool.index)
    hybrid_singles = sum(single_uses(hybrid_mix(k, n)) for k, n in hybrid_quota.items())
    capacity = {
        language: max(settings.max_uses * int(pool[language]) - (hybrid_singles if language == "en" else 0), 0)
        for language in languages
    }
    weights = {language: float(rich_pool.get(language, 0)) ** settings.temper for language in languages}
    needed = sum(k * n for k, n in merged_total.items())
    shares = water_fill(weights, capacity, needed)
    merged = {k: apportion(n, shares) for k, n in merged_total.items()}
    shortfall = {
        k: targets.get(k, 0) - natural_quota[k] - hybrid_quota[k] - sum(merged[k].values()) for k in K_VALUES
    }
    return Quotas(
        natural=natural_quota,
        hybrid=hybrid_quota,
        merged=merged,
        shares=shares,
        capacity=capacity,
        shortfall={k: n for k, n in shortfall.items() if n > 0},
    )


# --- Selection -----------------------------------------------------------------------------------------------------


@dataclass
class DocPlan:
    """One document to assemble: its persons, composition, language, split and blocks (natural records first)."""

    k: int
    composition: str
    language: str
    split: str
    # None marks a slot a single block is still to be dealt to.
    refs: list[Ref | None]


def _rng(settings: Settings, *parts: object) -> random.Random:
    return random.Random(derive_seed(SOURCE_MULTI_PERSON, BUILD_VERSION, settings.seed, *parts))


def _refs(frame: pd.DataFrame) -> list[Ref]:
    return list(zip(frame["source"], frame["shard"].astype(int), frame["position"].astype(int)))


def _sorted_refs(frame: pd.DataFrame) -> list[Ref]:
    return sorted(_refs(frame))


def block_sequence(pool: pd.DataFrame, settings: Settings, rng: random.Random) -> list[Ref]:
    """The order single blocks of one language and split are dealt in: first uses of rich blocks (all five groups,
    then fewer), then their second uses, then the fallback blocks the same way; each block at most `max_uses` times."""
    rich = pool[pool["rich"]]
    fallback = pool[~pool["rich"]]
    sequence: list[Ref] = []
    for part in (rich, fallback):
        ranked: list[Ref] = []
        for groups in sorted(part["min_groups"].unique(), reverse=True):
            refs = _sorted_refs(part[part["min_groups"] == groups])
            rng.shuffle(refs)
            ranked.extend(refs)
        sequence.extend(ranked * settings.max_uses)
    return sequence


def plan_documents(
    blocks: pd.DataFrame, quotas: Quotas, settings: Settings
) -> tuple[list[DocPlan], dict[tuple[str, str], list[Ref]], Counter[str]]:
    """Every document's blocks, the replacement blocks of each (language, split), and the documents no block was
    left for."""
    plans: list[DocPlan] = []
    shortfall: Counter[str] = Counter()
    natural = blocks[blocks["kind"] == NATURAL]
    single = blocks[blocks["kind"] == SINGLE]
    split_by_ref = dict(zip(_refs(natural), natural["split"]))
    for k in K_VALUES[1:]:
        refs = _sorted_refs(natural[natural["persons"] == k])
        _rng(settings, NATURAL, k).shuffle(refs)
        plans.extend(DocPlan(k, NATURAL, "en", split_by_ref[ref], [ref]) for ref in refs[: quotas.natural[k]])
    # Hybrids: natural pairs, each in at most `max_uses` hybrids, joined within their split.
    pairs = natural[natural["persons"] == 2]
    for split in (TRAIN, VALIDATION):
        split_pairs = _sorted_refs(pairs[pairs["split"] == split])
        _rng(settings, HYBRID, split).shuffle(split_pairs)
        cycle = iter(split_pairs * settings.max_uses)
        share = len(split_pairs) / max(len(pairs), 1)
        for k in (3, 4):
            for recipe, count in hybrid_mix(k, round(quotas.hybrid[k] * share)).items():
                for _ in range(count):
                    natural_refs = list(itertools.islice(cycle, recipe.count("2")))
                    if len(natural_refs) < recipe.count("2"):
                        shortfall[f"hybrid_k{k}"] += 1
                        continue
                    plans.append(DocPlan(k, HYBRID, "en", split, [*natural_refs, *[None] * recipe.count("1")]))
    # Merged documents of each language spread over the splits like its single blocks.
    for k, by_language in quotas.merged.items():
        for language, count in by_language.items():
            pool = single[single["language"] == language]
            validation = round(count * (pool["split"] == VALIDATION).sum() / max(len(pool), 1))
            for split, n in ((VALIDATION, validation), (TRAIN, count - validation)):
                plans.extend(DocPlan(k, MERGED, language, split, [None] * k) for _ in range(n))
    # Deal single blocks to the open slots of each (language, split), in a random slot order.
    reserves: dict[tuple[str, str], list[Ref]] = {}
    slots_by_pool: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for plan_index, plan in enumerate(plans):
        for slot, ref in enumerate(plan.refs):
            if ref is None:
                slots_by_pool[(plan.language, plan.split)].append((plan_index, slot))
    dropped: set[int] = set()
    for key in sorted(slots_by_pool):
        language, split = key
        pool = single[(single["language"] == language) & (single["split"] == split)]
        rng = _rng(settings, MERGED, language, split)
        sequence = block_sequence(pool, settings, rng)
        slots = slots_by_pool[key]
        rng.shuffle(slots)
        for (plan_index, slot), ref in zip(slots, sequence):
            plans[plan_index].refs[slot] = ref
        for plan_index, _ in slots[len(sequence) :]:
            dropped.add(plan_index)
        reserve_size = math.ceil(RESERVE_SHARE * len(slots)) + RESERVE_FLOOR
        reserves[key] = sequence[len(slots) : len(slots) + reserve_size]
    for plan_index in sorted(dropped):
        shortfall[f"no_block_k{plans[plan_index].k}"] += 1
    kept = [plan for index, plan in enumerate(plans) if index not in dropped]
    return kept, reserves, shortfall


# --- Loading blocks ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Block:
    """One template with its persons, ready to merge."""

    ref: Ref
    row: Mapping[str, Any]
    attribution: Attribution
    bucket: int
    tokens: int

    @property
    def persons(self) -> tuple[Person, ...]:
        """The block's persons in order of their first name mention."""
        return self.attribution.persons


@dataclass(frozen=True)
class LoadTask:
    """The blocks to read from one template shard."""

    source: str
    path: str
    positions: tuple[int, ...]
    kinds: tuple[str, ...]
    buckets: tuple[int, ...]
    tokens: tuple[int, ...]


def load_shard_blocks(task: LoadTask) -> list[Block]:
    """Read one shard's chosen rows and attribute them again (the census kept only their counts)."""
    table = pq.read_table(task.path, columns=list(TEMPLATE_COLUMNS)).take(list(task.positions))
    shard = shard_number(Path(task.path))
    blocks = []
    for row, position, kind, bucket, tokens in zip(
        table.to_pylist(), task.positions, task.kinds, task.buckets, task.tokens
    ):
        attribution = single_attribution(row, task.source) if kind == SINGLE else privasis_attribution(row)
        if not attribution.ok:
            raise ValueError(f"{task.path} row {position}: census said {kind}, attribution says {attribution.reason}")
        blocks.append(Block((task.source, shard, position), row, attribution, bucket, tokens))
    return blocks


def load_blocks(
    refs: Iterable[Ref], blocks: pd.DataFrame, *, templates_root: Path, workers: int
) -> dict[Ref, Block]:
    """Every block `refs` names, read in parallel per shard."""
    wanted = set(refs)
    frame = blocks[[ref in wanted for ref in _refs(blocks)]]
    tasks = []
    for (source, shard), part in frame.groupby(["source", "shard"], sort=True):
        part = part.sort_values("position")
        path = template_shards(templates_root, str(source))[int(shard)]
        if shard_number(path) != int(shard):
            raise ValueError(f"{path} is not shard {shard}")
        tasks.append(
            LoadTask(
                str(source),
                str(path),
                tuple(part["position"].astype(int)),
                tuple(part["kind"]),
                tuple(part["bucket"].astype(int)),
                tuple(part["tokens"].astype(int)),
            )
        )
    loaded: dict[Ref, Block] = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
        for shard_blocks in pool.map(load_shard_blocks, tasks):
            loaded.update((block.ref, block) for block in shard_blocks)
    return loaded


# --- Merging -------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Layout:
    """How a document's blocks are joined: the separator, and the header line's place (`NO_HEADER`, `TOP`,
    `BOTTOM`), whether it adds e-mails, its joiner, and the order it lists the persons in (indices into the
    document's persons, block by block)."""

    separator: str = "blank"
    header: str = NO_HEADER
    header_email: bool = False
    header_joiner: str = HEADER_JOINERS[0]
    header_order: tuple[int, ...] = ()

    def describe(self) -> str:
        """The `layout` column."""
        header = self.header if self.header == NO_HEADER else f"{self.header}:{'name+email' if self.header_email else 'name'}"
        return f"separator={self.separator};header={header}"


def email_value(row: Mapping[str, Any], person: Person) -> str | None:
    """The person's first personal e-mail, None when it has none."""
    for index in person.spans:
        span = row["spans"][index]
        if span["type"] == EMAIL and value_key(span, row.get("language"), kept=False):
            return str(span["value"])
    return None


def _owners(attribution: Attribution, n_spans: int, n_kept: int) -> tuple[list[int], list[int]]:
    """The person index (in the block's order) of every span and kept value."""
    span_owner = [-1] * n_spans
    kept_owner = [-1] * n_kept
    for number, person in enumerate(attribution.persons):
        for index in person.spans:
            span_owner[index] = number
        for index in person.kept:
            kept_owner[index] = number
    if -1 in span_owner or -1 in kept_owner:
        raise ValueError("a span or kept value has no owner")
    return span_owner, kept_owner


def merge_blocks(blocks: Sequence[Block], layout: Layout) -> dict[str, Any]:
    """One template row out of `blocks` in order: the text, the spans and kept values at their new offsets with
    `persona` = person number by first name mention, the concatenated `unlocated`, and the block provenance."""
    if len({block.row["language"] for block in blocks}) != 1:
        raise ValueError("blocks of one document must share a language")
    people = [(block_index, number) for block_index, block in enumerate(blocks) for number in range(len(block.persons))]
    pieces: list[str] = []
    spans: list[dict[str, Any]] = []
    kept: list[dict[str, Any]] = []
    first_name: dict[tuple[int, int], int] = {}
    ranges: list[tuple[int, int]] = []
    cursor = 0

    def emit(text: str) -> None:
        nonlocal cursor
        pieces.append(text)
        cursor += len(text)

    def emit_header() -> None:
        for position, person_index in enumerate(layout.header_order):
            if position:
                emit(layout.header_joiner)
            key = people[person_index]
            block = blocks[key[0]]
            person = block.persons[key[1]]
            name = PLACEHOLDER_FORMAT.format(type=FULL_NAME)
            spans.append(_header_span(cursor, FULL_NAME, person.names[0], key))
            first_name[key] = min(first_name.get(key, cursor), cursor)
            emit(name)
            if layout.header_email:
                email = email_value(block.row, person)
                if email is None:
                    raise ValueError("a header e-mail needs every person's e-mail")
                emit(" (")
                spans.append(_header_span(cursor, EMAIL, email, key))
                emit(PLACEHOLDER_FORMAT.format(type=EMAIL))
                emit(")")

    if layout.header == TOP:
        emit_header()
        emit(HEADER_GAP)
    for block_index, block in enumerate(blocks):
        if block_index:
            emit(SEPARATOR_BY_NAME[layout.separator])
        offset = cursor
        row = block.row
        emit(str(row["template"]))
        ranges.append((offset, cursor))
        span_owner, kept_owner = _owners(block.attribution, len(row["spans"]), len(row["kept_pii"]))
        for span, owner in zip(row["spans"], span_owner):
            spans.append({**span, "start": span["start"] + offset, "end": span["end"] + offset,
                          "persona": (block_index, owner)})
        for item, owner in zip(row["kept_pii"], kept_owner):
            kept.append({**item, "start": item["start"] + offset, "end": item["end"] + offset,
                         "persona": (block_index, owner)})
        for number, person in enumerate(block.persons):
            key = (block_index, number)
            first_name[key] = min(first_name.get(key, offset + person.first_name_start), offset + person.first_name_start)
    if layout.header == BOTTOM:
        emit(HEADER_GAP)
        emit_header()
    number_by_key = {key: number for number, key in enumerate(sorted(people, key=first_name.__getitem__), start=1)}
    for item in (*spans, *kept):
        item["persona"] = number_by_key[item["persona"]]
    spans.sort(key=lambda item: item["start"])
    kept.sort(key=lambda item: item["start"])
    first = blocks[0].row
    return {
        "language": first["language"],
        "script": normalized_script(str(first["script"])),
        "template": "".join(pieces),
        "spans": spans,
        "kept_pii": kept,
        "unlocated": [item for block in blocks for item in block.row["unlocated"]],
        "possible_leak": False,
        "n_masked": len(spans),
        "persons": len(people),
        "layout": layout.describe(),
        "blocks": [
            {
                "source": block.ref[0],
                "source_id": block.row["source_id"],
                "row_idx": block.row["row_idx"],
                "start": start,
                "end": end,
                "bucket": block.bucket,
                "persons": [number_by_key[(block_index, number)] for number in range(len(block.persons))],
            }
            for block_index, (block, (start, end)) in enumerate(zip(blocks, ranges))
        ],
    }


def _header_span(start: int, type_name: str, value: str, key: tuple[int, int]) -> dict[str, Any]:
    text = PLACEHOLDER_FORMAT.format(type=type_name)
    return {"start": start, "end": start + len(text), "type": type_name, "source_label": HEADER_LABEL,
            "value": value, "persona": key}


def clash(first: Block, second: Block) -> bool:
    """Whether two blocks cannot share a document: the same template, names that would group into fewer persons
    (`Anna` beside `Anna Nowak`), a shared identity value, or one block's name or identifier standing verbatim in
    the other's text (it would survive unmasked next to its surrogate)."""
    mentions = [mention for person in (*first.persons, *second.persons) for mention in person.mentions]
    keys_first = set().union(*(person.keys for person in first.persons))
    keys_second = set().union(*(person.keys for person in second.persons))
    return (
        first.ref == second.ref
        or count_persons(mentions) < len(first.persons) + len(second.persons)
        or bool(keys_first & keys_second)
        or _values_in(first, second)
        or _values_in(second, first)
    )


def _values_in(owner: Block, other: Block) -> bool:
    template = str(other.row["template"])
    return any(
        span["type"] in SURVIVOR_TYPES
        and len(value := str(span["value"] or "").strip()) >= MIN_SURVIVOR_LENGTH
        and appears(value, template)
        for span in owner.row["spans"]
    )


def combination_conflict(blocks: Sequence[Block], settings: Settings, header_people: int) -> int | None:
    """The index of a single block to swap out, -1 when the conflict involves only natural records (which are never
    swapped), None when the blocks fit: no two `clash`, and the document stays under the token cap (else its longest
    single block goes)."""
    for later in range(1, len(blocks)):
        for earlier in range(later):
            if clash(blocks[earlier], blocks[later]):
                return next((index for index in (later, earlier) if len(blocks[index].persons) == 1), -1)
    tokens = (
        sum(block.tokens for block in blocks)
        + SEPARATOR_TOKENS * (len(blocks) - 1)
        + HEADER_TOKENS_PER_PERSON * header_people
    )
    if tokens > settings.max_tokens:
        singles = [index for index, block in enumerate(blocks) if len(block.persons) == 1]
        return max(singles, key=lambda index: blocks[index].tokens) if singles else -1
    return None


def draw_layout(plan: DocPlan, blocks: Sequence[Block], settings: Settings, rng: random.Random) -> Layout:
    """A separator, and for a multi-person merged or hybrid document a header line on `header_share` of them."""
    separator = rng.choice(sorted(SEPARATOR_BY_NAME)) if len(blocks) > 1 else NO_SEPARATOR
    persons = [(block, person) for block in blocks for person in block.persons]
    if plan.k < 2 or plan.composition == NATURAL or rng.random() >= settings.header_share:
        return Layout(separator=separator)
    with_email = all(email_value(block.row, person) is not None for block, person in persons)
    order = list(range(len(persons)))
    rng.shuffle(order)
    return Layout(
        separator=separator,
        header=rng.choice((TOP, BOTTOM)),
        header_email=with_email and rng.random() < HEADER_EMAIL_SHARE,
        header_joiner=rng.choice(HEADER_JOINERS),
        header_order=tuple(order),
    )


def assemble(
    plans: Sequence[DocPlan],
    loaded: Mapping[Ref, Block],
    reserves: Mapping[tuple[str, str], list[Ref]],
    settings: Settings,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Merge every planned document: shuffle its blocks, swap a conflicting single block for a reserve one (up to
    `MAX_REPLACEMENTS` times), draw a layout, and merge. Documents left in conflict are dropped and counted."""
    reserve_iters = {key: iter(refs) for key, refs in reserves.items()}
    rows: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    for plan_index, plan in enumerate(plans):
        rng = _rng(settings, "assemble", plan_index, plan.k, plan.composition, plan.language, plan.split)
        blocks = [loaded[ref] for ref in plan.refs]
        rng.shuffle(blocks)
        reserve = reserve_iters.get((plan.language, plan.split), iter(()))
        header_people = plan.k if plan.composition != NATURAL and plan.k > 1 else 0
        for _ in range(MAX_REPLACEMENTS):
            conflict = combination_conflict(blocks, settings, header_people)
            if conflict is None:
                break
            replacement = next(reserve, None) if conflict >= 0 else None
            if replacement is None:
                break
            blocks[conflict] = loaded[replacement]
            stats["replaced"] += 1
        else:
            conflict = combination_conflict(blocks, settings, header_people)
        if conflict is not None:
            stats[f"dropped_k{plan.k}_{plan.composition}"] += 1
            continue
        layout = draw_layout(plan, blocks, settings, rng)
        row = merge_blocks(blocks, layout)
        row["composition"] = plan.composition
        row["bucket"] = min(block.bucket for block in blocks)
        rows.append(row)
        stats[f"rows_k{plan.k}_{plan.composition}"] += 1
    return rows, stats


# --- Writing -------------------------------------------------------------------------------------------------------


def multi_person_arrow_schema() -> pa.Schema:
    """The template schema (`export.arrow_schema`) plus the persons, composition, layout, split and blocks."""
    block_struct = pa.struct(
        [
            ("source", pa.string()),
            ("source_id", pa.string()),
            ("row_idx", pa.int64()),
            ("start", pa.int32()),
            ("end", pa.int32()),
            ("bucket", pa.int8()),
            ("persons", pa.list_(pa.int16())),
        ]
    )
    extra = [
        ("persons", pa.int8()),
        ("composition", pa.string()),
        ("layout", pa.string()),
        ("bucket", pa.int8()),
        ("split", pa.string()),
        ("blocks", pa.list_(block_struct)),
    ]
    # Built from the v1 templates, so the v1/v2 layout (no `value_id`) whatever the current template version.
    schema = arrow_schema(TEMPLATE_VERSION_V2)
    for name, type_ in extra:
        schema = schema.append(pa.field(name, type_))
    return schema


def finalize_rows(rows: list[dict[str, Any]], settings: Settings) -> list[dict[str, Any]]:
    """Shuffle the documents (regen_train configs read strides), number them, and give each a `source_id` whose
    document id lands in the bucket of its blocks."""
    order = list(range(len(rows)))
    _rng(settings, "finalize").shuffle(order)
    out = []
    for row_idx, index in enumerate(order):
        row = rows[index]
        base = f"mp{BUILD_VERSION}-k{row['persons']}-{row['composition']}-{index:06d}"
        out.append(
            {
                **row,
                "source": SOURCE_MULTI_PERSON,
                "row_idx": row_idx,
                "source_id": salted_source_id(row_idx, base, row["bucket"]),
                "split": split_of(row["bucket"], settings.validation_percent),
            }
        )
    return out


def write_dataset(
    rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    num_shards: int,
    jsonl: bool = True,
    overwrite: bool = False,
) -> list[Path]:
    """Write `rows` as `num_shards` contiguous parquet shards (and gzipped JSONL mirrors) under `out_dir`."""
    parquet_dir, jsonl_dir = out_dir / PARQUET_DIR, out_dir / JSONL_DIR
    existing = [*parquet_dir.glob("*.parquet"), *jsonl_dir.glob("*.jsonl.gz"), out_dir / MANIFEST_NAME]
    existing = [path for path in existing if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"{out_dir} already holds a build; pass overwrite=True to replace it")
    for path in existing:
        path.unlink()
    parquet_dir.mkdir(parents=True, exist_ok=True)
    schema = multi_person_arrow_schema()
    bounds = np.linspace(0, len(rows), num_shards + 1).round().astype(int)
    paths = []
    for index, (start, end) in enumerate(itertools.pairwise(bounds)):
        stem = shard_stem(index, num_shards)
        shard_rows = [{name: row[name] for name in schema.names} for row in rows[start:end]]
        path = parquet_dir / f"{stem}.parquet"
        with pq.ParquetWriter(path, schema, compression=PARQUET_COMPRESSION, use_dictionary=True) as writer:
            for first in range(0, len(shard_rows), ROW_GROUP_SIZE):
                writer.write_table(pa.Table.from_pylist(shard_rows[first : first + ROW_GROUP_SIZE], schema=schema))
        paths.append(path)
        if jsonl:
            jsonl_dir.mkdir(parents=True, exist_ok=True)
            with gzip.open(jsonl_dir / f"{stem}.jsonl.gz", "wt", encoding="utf-8", compresslevel=6) as handle:
                for row in shard_rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return paths


def manifest(rows: Sequence[Mapping[str, Any]], settings: Settings, quotas: Quotas, stats: Mapping[str, int]) -> dict:
    """The dataset's `manifest.json`: the template manifest's keys plus the multi-person counts and contract."""
    count_by_type = Counter(span["type"] for row in rows for span in row["spans"])
    kept_label_counts = Counter(item["label"] for row in rows for item in row["kept_pii"])
    by = defaultdict(Counter)
    for row in rows:
        by["rows_by_k"][str(row["persons"])] += 1
        by["rows_by_composition"][f"k{row['persons']}:{row['composition']}"] += 1
        by["rows_by_language"][row["language"]] += 1
        by["rows_by_split"][row["split"]] += 1
        by["rows_by_layout"][row["layout"]] += 1
    return {
        "dataset": DATASET_NAME,
        "source": SOURCE_MULTI_PERSON,
        "build_version": BUILD_VERSION,
        "n_rows": len(rows),
        "columns": multi_person_arrow_schema().names,
        "placeholder_format": PLACEHOLDER_FORMAT,
        "template_types": list(TEMPLATE_TYPES_V1),
        "count_by_type": dict(sorted(count_by_type.items())),
        "kept_label_counts": dict(sorted(kept_label_counts.items())),
        "n_possible_leak": 0,
        **{name: dict(sorted(counter.items())) for name, counter in sorted(by.items())},
        "persona_semantics": PERSONA_SEMANTICS,
        "split_rule": SPLIT_RULE,
        "validation_percent": settings.validation_percent,
        "settings": settings.as_dict(),
        "quotas": quotas.as_dict(),
        "build_stats": dict(sorted(stats.items())),
        "persons_version": PERSONS_VERSION,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
    }


def build(
    settings: Settings,
    *,
    templates_root: Path = TEMPLATES_ROOT,
    out_root: Path = TEMPLATES_ROOT,
    work_dir: Path = WORK_DIR,
    workers: int = 32,
    num_shards: int = DEFAULT_NUM_SHARDS,
    jsonl: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Plan, assemble and write the dataset from the census; the manifest is written last."""
    blocks = candidates(load_census(work_dir), settings)
    quotas = plan_quotas(blocks, settings)
    plans, reserves, shortfall = plan_documents(blocks, quotas, settings)
    refs = {ref for plan in plans for ref in plan.refs} | {ref for refs in reserves.values() for ref in refs}
    loaded = load_blocks(refs, blocks, templates_root=templates_root, workers=workers)
    rows, stats = assemble(plans, loaded, reserves, settings)
    stats.update({f"plan_{key}": count for key, count in shortfall.items()})
    rows = finalize_rows(rows, settings)
    out_dir = source_dir(out_root, SOURCE_MULTI_PERSON)
    write_dataset(rows, out_dir, num_shards=num_shards, jsonl=jsonl, overwrite=overwrite)
    payload = manifest(rows, settings, quotas, stats)
    write_manifest(work_dir / BUILD_STATS_NAME, {"quotas": quotas.as_dict(), "build_stats": payload["build_stats"]})
    write_manifest(out_dir / MANIFEST_NAME, payload)
    return payload


# --- Checks --------------------------------------------------------------------------------------------------------


def person_values(row: Mapping[str, Any]) -> dict[int, dict[str, set[str]]]:
    """Every person's distinct-count keys per `benchmarks.persons` kind, from the spans and kept values it owns."""
    keys: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    language = row.get("language")
    for item, kept in itertools.chain(((span, False) for span in row["spans"]), ((item, True) for item in row["kept_pii"])):
        if not kept and item["type"] in NAME_TYPE_SET:
            continue
        if found := value_key(item, language, kept=kept):
            keys[int(item["persona"])][found[0]].add(found[1])
    return keys


def person_groups(row: Mapping[str, Any]) -> dict[int, frozenset[str]]:
    """Every person's core groups."""
    values = person_values(row)
    return {
        persona: frozenset(GROUP_BY_KIND[kind] for kind in values[persona] if kind in GROUP_BY_KIND)
        for persona in range(1, int(row["persons"]) + 1)
    }


def check_row(row: Mapping[str, Any], settings: Settings) -> list[str]:
    """The contract's invariants on one row (see the module docstring); the problems found."""
    problems = []
    template, k = str(row["template"]), int(row["persons"])
    spans, kept = list(row["spans"]), list(row["kept_pii"])
    covered = sorted([(item["start"], item["end"]) for item in (*spans, *kept)])
    if any(start < previous_end for (_, previous_end), (start, _) in itertools.pairwise(covered)):
        problems.append("spans or kept values overlap")
    if [span["start"] for span in spans] != sorted(span["start"] for span in spans):
        problems.append("spans are not sorted")
    placeholders = {
        (match.start(), match.end()) for match in PLACEHOLDER_RE.finditer(template) if match.group(1) in V1_TYPE_SET
    }
    if placeholders != {(span["start"], span["end"]) for span in spans}:
        problems.append("placeholders and spans differ")
    if surviving_value(row):
        problems.append("a masked name or identifier also stands unmasked in the text")
    personas = {int(item["persona"]) for item in (*spans, *kept)}
    if not personas <= set(range(1, k + 1)) or {int(span["persona"]) for span in spans} != set(range(1, k + 1)):
        problems.append(f"personas {sorted(personas)} are not 1..{k}")
    blocks = sorted(row["blocks"], key=lambda block: block["start"])
    first_name: dict[int, int] = {}
    for span in spans:
        if span["type"] not in NAME_TYPE_SET:
            continue
        # Header names carry no slot, so they read like a Privasis full-name key.
        source = next(
            (block["source"] for block in blocks if block["start"] <= span["start"] < block["end"]), SOURCE_PRIVASIS
        )
        if is_name_span(name_gold(span, source)):
            first_name.setdefault(int(span["persona"]), span["start"])
    if sorted(first_name) != list(range(1, k + 1)) or [first_name[p] for p in sorted(first_name)] != sorted(first_name.values()):
        problems.append("persons are not numbered by their first name mention")
    values = person_values(row)
    for persona in range(1, k + 1):
        for kind in ONE_VALUE_KINDS:
            if distinct_values(kind, values[persona][kind]) > 1:
                problems.append(f"person {persona} holds two {kind} values")
    groups = person_groups(row)
    natural_persons = {person for block in row["blocks"] if len(block["persons"]) > 1 for person in block["persons"]}
    for persona, held in groups.items():
        floor = NATURAL_MIN_GROUPS if persona in natural_persons else settings.fallback_groups
        if len(held) < floor:
            problems.append(f"person {persona} holds {len(held)} core groups")
    outside, cursor = [], 0
    for block in blocks:
        if block["start"] < cursor:
            problems.append("blocks overlap")
        outside.append(template[cursor : block["start"]])
        cursor = block["end"]
    outside.append(template[cursor:])
    gaps = PLACEHOLDER_RE.sub("", "".join(outside))
    if any(char.isalnum() for char in gaps):
        problems.append("text between blocks holds a word")
    if any("\n\n" not in gap for gap in outside[1:-1]) or (outside[0] and not outside[0].endswith(HEADER_GAP)) or (
        outside[-1] and not outside[-1].startswith(HEADER_GAP)
    ):
        problems.append("blocks are not separated by a blank line")
    for block in blocks:
        if regen_bucket(block["source"], block["row_idx"], block["source_id"]) != block["bucket"]:
            problems.append("a block's bucket is wrong")
    bucket = regen_bucket(SOURCE_MULTI_PERSON, row["row_idx"], row["source_id"])
    if bucket != row["bucket"] or bucket != min(block["bucket"] for block in blocks):
        problems.append("the document's bucket is not its blocks' smallest")
    if row["split"] != split_of(bucket, settings.validation_percent):
        problems.append("the split does not follow the bucket")
    return problems


def check_shard(path: str, settings: Settings, tokenizer_path: str) -> dict[str, Any]:
    """Every invariant over one shard, the filled-text token cap included."""
    rows = pq.read_table(path).to_pylist()
    problems: list[str] = []
    for row in rows:
        problems.extend(f"{Path(path).name} row {row['row_idx']}: {problem}" for problem in check_row(row, settings))
    tokens = count_tokens([filled_text(row) for row in rows], Path(tokenizer_path))
    for row, count in zip(rows, tokens):
        if count > settings.max_tokens:
            problems.append(f"{Path(path).name} row {row['row_idx']}: {count} tokens")
    return {"rows": len(rows), "problems": problems, "tokens": tokens, "row_idx": [row["row_idx"] for row in rows]}


def check(
    settings: Settings,
    *,
    out_root: Path = TEMPLATES_ROOT,
    workers: int = 8,
    tokenizer_path: Path = TOKENIZER_PATH,
) -> dict[str, Any]:
    """Run `check_shard` over every shard of the dataset."""
    paths = sorted((source_dir(out_root, SOURCE_MULTI_PERSON) / PARQUET_DIR).glob("*.parquet"))
    if not paths:
        raise FileNotFoundError("no multi_person shards")
    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
        futures = [pool.submit(check_shard, str(path), settings, str(tokenizer_path)) for path in paths]
        results = [future.result() for future in futures]
    return {
        "rows": sum(result["rows"] for result in results),
        "problems": [problem for result in results for problem in result["problems"]],
        "tokens": dict(zip(itertools.chain.from_iterable(r["row_idx"] for r in results),
                           itertools.chain.from_iterable(r["tokens"] for r in results))),
    }


# --- Report and evaluation set -------------------------------------------------------------------------------------


def load_dataset(out_root: Path = TEMPLATES_ROOT) -> list[dict[str, Any]]:
    """Every row of the built dataset."""
    paths = sorted((source_dir(out_root, SOURCE_MULTI_PERSON) / PARQUET_DIR).glob("*.parquet"))
    return [row for path in paths for row in pq.read_table(path).to_pylist()]


def render_personas(row: Mapping[str, Any], limit: int = 1_500) -> str:
    """The template with every placeholder shown as `<P<n>:<TYPE>>`, for reading."""
    pieces, cursor = [], 0
    template = str(row["template"])
    for span in row["spans"]:
        pieces.append(template[cursor : span["start"]])
        pieces.append(f"<P{span['persona']}:{span['type']}>")
        cursor = span["end"]
    pieces.append(template[cursor:])
    text = "".join(pieces)
    return text if len(text) <= limit else f"{text[:limit]} [...]"


def _table(frame: pd.DataFrame) -> str:
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(str(value) for value in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *body])


def report(
    settings: Settings,
    *,
    out_root: Path = TEMPLATES_ROOT,
    work_dir: Path = WORK_DIR,
    tokens: Mapping[int, int] | None = None,
    examples_per_k: int = 3,
) -> str:
    """A markdown report of the built dataset: rows against the targets, languages, groups per person, token
    lengths, layouts, block reuse, shortfalls and examples. Written to `work_dir/report.md` too."""
    rows = load_dataset(out_root)
    frame = pd.DataFrame(
        {
            "k": [row["persons"] for row in rows],
            "composition": [row["composition"] for row in rows],
            "language": [row["language"] for row in rows],
            "split": [row["split"] for row in rows],
            "layout": [row["layout"] for row in rows],
            "row_idx": [row["row_idx"] for row in rows],
        }
    )
    if tokens is None:
        tokens = dict(zip(frame["row_idx"], count_tokens([filled_text(row) for row in rows])))
    frame["tokens"] = frame["row_idx"].map(tokens)
    lines = [f"# multi_person build report ({len(rows):,} documents)", ""]
    counts = frame.pivot_table(index="k", columns="composition", values="row_idx", aggfunc="count", fill_value=0)
    counts["total"] = counts.sum(axis=1)
    counts["target"] = [settings.targets.get(k, 0) for k in counts.index]
    lines += ["## Documents per K", "", _table(counts.reset_index()), ""]
    by_language = frame.pivot_table(index="language", columns="k", values="row_idx", aggfunc="count", fill_value=0)
    by_language["total"] = by_language.sum(axis=1)
    by_language = by_language.sort_values("total", ascending=False)
    lines += ["## Documents per language and K", "", _table(by_language.reset_index()), ""]
    held = Counter()
    for row in rows:
        for groups in person_groups(row).values():
            held[(row["persons"], len(groups))] += 1
    groups_frame = pd.DataFrame(
        [{"k": k, "groups": n, "persons": count} for (k, n), count in sorted(held.items())]
    ).pivot_table(index="k", columns="groups", values="persons", fill_value=0)
    lines += ["## Persons by core groups held (of 5)", "", _table(groups_frame.reset_index()), ""]
    quantiles = frame.groupby("k")["tokens"].quantile([0.5, 0.9, 0.99]).unstack().round().astype(int)
    quantiles["max"] = frame.groupby("k")["tokens"].max()
    lines += ["## Qwen3 tokens (original values filled in)", "", _table(quantiles.reset_index()), ""]
    layouts = frame.groupby(["k", "layout"]).size().rename("documents").reset_index()
    lines += ["## Layouts", "", _table(layouts), ""]
    uses = Counter((block["source"], block["row_idx"]) for row in rows for block in row["blocks"])
    reuse = Counter(uses.values())
    lines += ["## Block reuse", "", _table(pd.DataFrame(sorted(reuse.items()), columns=["uses", "blocks"])), ""]
    splits = frame.groupby(["k", "split"]).size().rename("documents").reset_index()
    lines += ["## Splits", "", _table(splits), ""]
    stats_path = work_dir / BUILD_STATS_NAME
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        lines += ["## Quotas and build statistics", "", "```json", json.dumps(stats, indent=1, sort_keys=True), "```", ""]
    lines += ["## Examples", ""]
    for k in sorted(frame["k"].unique()):
        chosen = [row for row in rows if row["persons"] == k][:examples_per_k]
        for row in chosen:
            lines += [f"### K={k} {row['composition']} {row['language']} ({row['layout']})", "", "```",
                      render_personas(row), "```", ""]
    text = "\n".join(lines)
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / REPORT_NAME).write_text(text, encoding="utf-8")
    return text


def eval_set(*, out_root: Path = TEMPLATES_ROOT, dest: Path = EVAL_SET_DIR) -> int:
    """The validation documents with their original values filled in and every span's person, as JSONL records for
    a persona-consistency test of a K-profile model."""
    rows = [row for row in load_dataset(out_root) if row["split"] == VALIDATION]
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "documents.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            text, spans = filled(row)
            record = {
                "sample_id": f"{SOURCE_MULTI_PERSON}:{row['row_idx']}",
                "source_id": row["source_id"],
                "language": row["language"],
                "persons": row["persons"],
                "composition": row["composition"],
                "text": text,
                "spans": [
                    {key: span[key] for key in ("start", "end", "type", "value", "source_label")}
                    | {"person": span["persona"]}
                    for span in spans
                ],
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(rows)
