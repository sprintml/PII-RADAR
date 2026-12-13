"""Adapter for mks-logic/SPY: placeholder templates filled with Faker values.

Upstream is a `trust_remote_code` datasets script that fills `<TYPE>` placeholder tokens with Faker
values at load time; `datasets` >= 3.0 refuses script datasets, so this adapter ports the generation.
The port keeps upstream's generator functions, chunk sizing, and file order (legal then medical over
one Faker stream, so the two configs' value streams stay disjoint), with two deliberate deviations:
the shuffle uses a seeded `random.Random` where upstream uses the unseeded global `random` (upstream
is therefore not reproducible even with `faker_random_seed`; this port is), and the instance is
seeded via `seed_instance` instead of the process-global `Faker.seed`.

Text is rebuilt from the tokens' own embedded whitespace. The upstream `trailing_whitespaces` column
contradicts the tokens in both directions (flags without spaces and spaces without flags), so it is
ignored, and spans are spliced in directly rather than re-derived from BIO tags.
"""

from __future__ import annotations

import json
import os
import random
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from ...common.env import DEFAULT_HF_HOME
from .base import BaseAdapter, RawDocument, RawSpan

if TYPE_CHECKING:
    from faker import Faker

REPO_ID = "mks-logic/SPY"
FAKER_RANDOM_SEED = 42
# Upstream generation order: both files are filled from one continuing Faker stream, legal first.
CONFIGS = ("legal_questions", "medical_consultations")
FILENAME_BY_CONFIG = MappingProxyType({config: f"data/{config}_placeholders.jsonl" for config in CONFIGS})
ALLOW_PATTERNS = ("data/*_placeholders.jsonl", "README.md")
BEGIN_TAG_PREFIX = "B-"


def entity_generators(faker: "Faker") -> Mapping[str, tuple[Callable[[], object], ...]]:
    """Upstream's `PII_ENT_FUNCS`: the Faker generators behind each placeholder type, in order."""
    return MappingProxyType(
        {
            "EMAIL": (faker.ascii_email, faker.ascii_free_email),
            "NAME": (faker.name,),
            "URL": (lambda: faker.uri(deep=1), lambda: faker.uri(deep=2)),
            "PHONE_NUM": (faker.phone_number,),
            "ID_NUM": (
                faker.ripe_id,
                faker.msisdn,
                faker.ssn,
                faker.sbn9,
                faker.isbn10,
                faker.isbn13,
                faker.credit_card_number,
                faker.aba,
                faker.bban,
                faker.iban,
            ),
            "ADDRESS": (faker.street_address,),
            "USERNAME": (faker.user_name,),
        }
    )


def split_sizes(total: int, n_chunks: int) -> list[int]:
    """Upstream's chunking of `total` samples over `n_chunks` generator functions."""
    return [total // n_chunks + (i < total % n_chunks) for i in range(n_chunks)]


def generate_samples(funcs: Sequence[Callable[[], object]], total: int, rng: random.Random) -> list[str]:
    """`total` values drawn chunk-wise from `funcs` and shuffled; whitespace collapses to single spaces.

    Upstream splits each value on whitespace and rejoins it word by word, which is the same
    normalization.
    """
    samples = [
        " ".join(str(func()).split())
        for func, chunk_size in zip(funcs, split_sizes(total, len(funcs)))
        for _ in range(chunk_size)
    ]
    rng.shuffle(samples)
    return samples


def generate_value_rows(
    faker: "Faker", counts_by_config: Mapping[str, int], seed: int
) -> dict[str, list[dict[str, str]]]:
    """One `{type: value}` row per template row, for every config, from one seeded stream."""
    faker.seed_instance(seed)
    rng = random.Random(seed)
    generators = entity_generators(faker)
    rows_by_config: dict[str, list[dict[str, str]]] = {}
    for config in CONFIGS:
        count = counts_by_config[config]
        samples_by_type = {ent_type: generate_samples(funcs, count, rng) for ent_type, funcs in generators.items()}
        rows_by_config[config] = [
            {ent_type: samples[index] for ent_type, samples in samples_by_type.items()} for index in range(count)
        ]
    return rows_by_config


def filled_text_and_spans(
    tokens: Sequence[str], ent_tags: Sequence[str], value_by_type: Mapping[str, str]
) -> tuple[str, list[dict[str, object]]]:
    """Splice each `B-<TYPE>` placeholder token's value into the text and return exact char spans.

    A placeholder token is `<TYPE>` plus its own embedded whitespace, which is preserved around the
    value. Repeated placeholders of one type share the row's single value, as upstream does.
    """
    pieces: list[str] = []
    spans: list[dict[str, object]] = []
    position = 0
    for token, tag in zip(tokens, ent_tags):
        ent_type = tag[len(BEGIN_TAG_PREFIX):] if tag.startswith(BEGIN_TAG_PREFIX) else None
        value = value_by_type.get(ent_type) if ent_type is not None else None
        if value is None:
            pieces.append(token)
            position += len(token)
            continue
        leading = token[: len(token) - len(token.lstrip())]
        trailing = token[len(token.rstrip()):] if token.strip() else ""
        pieces.append(leading)
        position += len(leading)
        spans.append({"label": ent_type, "value": value, "start": position, "end": position + len(value)})
        pieces.append(value)
        position += len(value)
        pieces.append(trailing)
        position += len(trailing)
    return "".join(pieces), spans


class SpyAdapter(BaseAdapter):
    """Streams one SPY config's templates with deterministic Faker values in place of placeholders."""

    name = "spy"

    def __init__(self, *, config: str) -> None:
        if config not in CONFIGS:
            raise ValueError(f"config must be one of {CONFIGS}, got {config!r}")
        self.config = config

    def _iter_all(self) -> Iterator[RawDocument]:
        os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)
        from faker import Faker
        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(repo_id=REPO_ID, repo_type="dataset", allow_patterns=list(ALLOW_PATTERNS)))
        rows_by_config = {}
        for config in CONFIGS:
            with (root / FILENAME_BY_CONFIG[config]).open(encoding="utf-8") as handle:
                rows_by_config[config] = [json.loads(line) for line in handle if line.strip()]
        counts_by_config = {config: len(rows) for config, rows in rows_by_config.items()}
        value_rows = generate_value_rows(Faker(), counts_by_config, FAKER_RANDOM_SEED)[self.config]
        for index, row in enumerate(rows_by_config[self.config]):
            text, records = filled_text_and_spans(row["tokens"], row["ent_tags"], value_rows[index])
            yield RawDocument(
                dataset=self.name,
                record_id=f"{self.config}:{index}",
                text=text,
                split=self.config,
                spans=tuple(RawSpan(**record) for record in records),
                language="en",
                script="Latn",
                extra={"faker_random_seed": str(FAKER_RANDOM_SEED)},
            )
