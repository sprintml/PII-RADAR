"""Adapter for guneeshvats/REDACT-PII-Benchmark: synthetic records in 25 languages with 51 canonical PII types.

The corpus is two git-LFS JSON files in the GitHub repository (mirrored on the Hub as
`guneeshv/REDACT-PII-Benchmark` behind the gated REDACT Dataset Terms). The adapter fetches them from
GitHub's LFS media endpoint pinned to one commit and verifies size and sha256 against the pointer files,
so no Hub login is involved. Offsets follow Python slicing. Entities whose string the generator's repair
step never found in the text ship with `start = end = None` and are dropped (and counted) by the exporter.
Upstream `record_id` is not unique (a few dozen ids carry different texts), so the position in the file
is the record id and the upstream id travels in `extra`.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from ...common.env import DEFAULT_HF_HOME
from .base import GOLD, BaseAdapter, RawDocument, RawSpan, shard_filter

REPO = "guneeshvats/REDACT-PII-Benchmark"
COMMIT = "252232ac29669beeb99cb6474eeb2736761be508"
MEDIA_URL_TEMPLATE = "https://media.githubusercontent.com/media/{repo}/{commit}/data/{filename}"
# The gated Hub mirror of the same two files; documented for provenance, not read.
HF_REPO_ID = "guneeshv/REDACT-PII-Benchmark"
SPLIT = "full"
DOWNLOAD_CHUNK = 1 << 20
PARTIAL_SUFFIX = ".partial"


@dataclass(frozen=True)
class ReleaseFile:
    """One LFS object of the pinned commit, with the size and sha256 its pointer file states."""

    filename: str
    size: int
    sha256: str


FULL_FILE = ReleaseFile(
    "pii_benchmark_full.json", 213_278_031, "f8cb68bf5e54791decd9190792766b37e623bdb346b1641c1d1fd146ddec6d1c"
)
# The locked 1,000-record split (40 per language) the upstream detector table is scored on.
OFFICIAL_SPLIT_FILE = ReleaseFile(
    "pii_benchmark_sample1000.json", 15_931_515, "754f562ce9c3c5b7b663f1ba6127c38a31d93f5631d38364341cb727936234c6"
)
RELEASE_FILE_BY_NAME: Mapping[str, ReleaseFile] = MappingProxyType(
    {release.filename: release for release in (FULL_FILE, OFFICIAL_SPLIT_FILE)}
)

# ISO 15924 script of each upstream language code. Records are code-switched, so this is the language's own
# script, not a measurement of the text.
SCRIPT_BY_LANGUAGE: Mapping[str, str] = MappingProxyType(
    {
        "AR": "Arab",
        "CS": "Latn",
        "DA": "Latn",
        "DE": "Latn",
        "EN": "Latn",
        "ES": "Latn",
        "FI": "Latn",
        "FR": "Latn",
        "FR_CA": "Latn",
        "HE": "Hebr",
        "HI": "Deva",
        "HU": "Latn",
        "IT": "Latn",
        "JA": "Jpan",
        "KO": "Hang",
        "NL": "Latn",
        "NO": "Latn",
        "PT_BR": "Latn",
        "PT_EU": "Latn",
        "RU": "Cyrl",
        "SV": "Latn",
        "TH": "Thai",
        "TR": "Latn",
        "ZH_CN": "Hans",
        "ZH_TW": "Hant",
    }
)
# The generation axes kept in `meta`; `language` is the record's own field.
AXES = ("domain", "format", "difficulty", "length", "density", "code_switching", "adjacency", "co_occurrence_pattern")
RECORD_META_KEYS = ("mode", "source", "target_entity_type")
SPAN_EXTRA_KEYS = ("disclosed", "disclosure_form", "sensitivity_tier")
OFFICIAL_SPLIT_KEY = "official_split"
RECORD_ID_KEY = "record_id"
LANGUAGE_CODE_KEY = "language_code"


def default_cache_dir() -> Path:
    """`$HF_HOME/github/<owner>--<repo>/<commit>`, next to the Hub caches the other adapters use."""
    os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)
    return Path(os.environ["HF_HOME"]) / "github" / REPO.replace("/", "--") / COMMIT


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(DOWNLOAD_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def is_verified(path: Path, release: ReleaseFile) -> bool:
    """Whether `path` is byte-for-byte the LFS object `release` describes."""
    return path.is_file() and path.stat().st_size == release.size and sha256_of(path) == release.sha256


def fetch_release_file(release: ReleaseFile, cache_dir: Path) -> Path:
    """The verified local copy of one LFS object, downloaded from GitHub's media endpoint when missing."""
    target = Path(cache_dir) / release.filename
    if is_verified(target, release):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + PARTIAL_SUFFIX)
    url = MEDIA_URL_TEMPLATE.format(repo=REPO, commit=COMMIT, filename=release.filename)
    with urllib.request.urlopen(url) as response, partial.open("wb") as sink:
        while chunk := response.read(DOWNLOAD_CHUNK):
            sink.write(chunk)
    if not is_verified(partial, release):
        size = partial.stat().st_size
        partial.unlink()
        raise ValueError(f"{url} downloaded {size} bytes that do not match {release}")
    os.replace(partial, target)
    return target


def load_records(path: Path) -> list[Mapping[str, object]]:
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise TypeError(f"{path} does not hold a JSON array of records")
    return records


def official_keys(records: Iterable[Mapping[str, object]]) -> frozenset[tuple[str, str]]:
    """`(record_id, text)` of the official split; the id alone is not unique."""
    return frozenset((str(record.get(RECORD_ID_KEY)), str(record.get("text") or "")) for record in records)


def _as_text(value: object) -> str:
    return str(value).lower() if isinstance(value, bool) else str(value)


def span_of(entity: Mapping[str, object]) -> RawSpan:
    """One gold entity; offsets stay None when upstream never located the string."""
    start, end = entity.get("start"), entity.get("end")
    return RawSpan(
        label=str(entity["entity_type"]),
        value=str(entity.get("entity_string") or ""),
        start=int(start) if start is not None else None,
        end=int(end) if end is not None else None,
        annotation_set=GOLD,
        extra={key: _as_text(entity[key]) for key in SPAN_EXTRA_KEYS if entity.get(key) is not None},
    )


def documents_from_records(
    records: Sequence[Mapping[str, object]],
    official: frozenset[tuple[str, str]] = frozenset(),
    *,
    dataset: str = "redact",
    num_shards: int = 1,
    shard_index: int = 0,
) -> Iterator[RawDocument]:
    """The records as `RawDocument`s, positional ids, lowercased language codes and the official-split flag."""
    for index, record in enumerate(records):
        if not shard_filter(index, num_shards=num_shards, shard_index=shard_index):
            continue
        axes = record.get("axes") or {}
        if not isinstance(axes, Mapping):
            axes = {}
        language_code = str(axes.get("language") or "")
        text = str(record.get("text") or "")
        upstream_id = str(record.get(RECORD_ID_KEY))
        extra = {axis: str(axes[axis]) for axis in AXES if axes.get(axis) is not None}
        extra.update({key: str(record[key]) for key in RECORD_META_KEYS if record.get(key) is not None})
        extra[RECORD_ID_KEY] = upstream_id
        extra[LANGUAGE_CODE_KEY] = language_code
        extra[OFFICIAL_SPLIT_KEY] = "1" if (upstream_id, text) in official else "0"
        yield RawDocument(
            dataset=dataset,
            record_id=str(index),
            text=text,
            split=SPLIT,
            language=language_code.lower() or None,
            script=SCRIPT_BY_LANGUAGE.get(language_code),
            spans=tuple(span_of(entity) for entity in record.get("entities") or ()),
            extra=extra,
        )


class RedactAdapter(BaseAdapter):
    """Reads one release file (the full corpus by default) and flags the records of the official split."""

    name = "redact"

    def __init__(
        self,
        *,
        filename: str = FULL_FILE.filename,
        official_split_filename: str | None = OFFICIAL_SPLIT_FILE.filename,
        cache_dir: str | Path | None = None,
    ) -> None:
        for name in (filename, official_split_filename):
            if name is not None and name not in RELEASE_FILE_BY_NAME:
                raise ValueError(f"unknown REDACT release file {name!r}; choose from {sorted(RELEASE_FILE_BY_NAME)}")
        self.filename = filename
        self.official_split_filename = official_split_filename
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None

    def _path(self, filename: str) -> Path:
        cache_dir = self.cache_dir if self.cache_dir is not None else default_cache_dir()
        return fetch_release_file(RELEASE_FILE_BY_NAME[filename], cache_dir)

    def _iter_all(self, *, num_shards: int, shard_index: int) -> Iterator[RawDocument]:
        records = load_records(self._path(self.filename))
        official = (
            official_keys(load_records(self._path(self.official_split_filename)))
            if self.official_split_filename is not None
            else frozenset()
        )
        yield from documents_from_records(
            records, official, dataset=self.name, num_shards=num_shards, shard_index=shard_index
        )
