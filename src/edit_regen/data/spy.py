"""SPY placeholder corpora for ReGen PII-detection evaluation.

`mks-logic/SPY <https://huggingface.co/datasets/mks-logic/SPY>`_ ships
whitespace-tokenized medical-consultation and legal-question texts in which
every PII value has been replaced by a ``<TYPE>`` placeholder. Concrete values
are generated at load time, so the rendered corpus is defined by the file
revision *and* a value-generation seed.

Three properties of the upstream files shape this loader:

* Its published ``SPY.py`` loading script cannot run — ``datasets`` 5 removed
  script-based loading — so the JSONL files are read directly, the way
  :mod:`src.edit_regen.data.pii_masking` reads AI4Privacy.
* Every annotated token is exactly one ``<TYPE>`` placeholder, optionally
  followed by a single space, and carries a ``B-`` tag; there are no ``I-``
  tags anywhere. Multi-token values therefore only appear *after*
  substitution, which is why spans are recorded while the text is built.
* ``trailing_whitespaces`` disagrees with ``tokens`` in about 98% of rows and is
  ignored. Tokens already carry their own trailing whitespace, so
  ``"".join(tokens)`` reconstructs the text exactly.

Upstream shuffles its generated value columns with the unseeded global
:mod:`random` module, so its ``faker_random_seed`` does not actually make a
build reproducible. This loader keeps the same generator inventory but draws
each record's values from a private, record-keyed RNG, making the rendered
corpus a deterministic function of ``(faker_seed, subset, source_index)`` —
independent of read order, ``num_samples`` and sharding.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Callable

from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizer, PreTrainedTokenizerBase

from src.edit_regen.config import DataArguments

from .external_pii import ExternalPIIEvalDataset, ResolvedRecord

DATASET_NAME = "mks-logic/SPY"
PINNED_REVISION = "093be5a0235c9e15bc1c364f10ac48b9563de34c"
DEFAULT_FAKER_SEED = 0

SPY_DATA_FILES = {
    "legal_questions": "data/legal_questions_placeholders.jsonl",
    "medical_consultations": "data/medical_consultations_placeholders.jsonl",
}

# The generator inventory of the upstream ``SPY.py``, verbatim. Keeping the
# provider lists identical keeps the value distribution comparable to the
# published dataset even though the draw order differs.
PII_ENT_PROVIDERS: dict[str, tuple[Callable[[Any], str], ...]] = {
    "ADDRESS": (lambda faker: faker.street_address(),),
    "EMAIL": (
        lambda faker: faker.ascii_email(),
        lambda faker: faker.ascii_free_email(),
    ),
    "ID_NUM": (
        lambda faker: faker.ripe_id(),
        lambda faker: faker.msisdn(),
        lambda faker: faker.ssn(),
        lambda faker: faker.sbn9(),
        lambda faker: faker.isbn10(),
        lambda faker: faker.isbn13(),
        lambda faker: faker.credit_card_number(),
        lambda faker: faker.aba(),
        lambda faker: faker.bban(),
        lambda faker: faker.iban(),
    ),
    "NAME": (lambda faker: faker.name(),),
    "PHONE_NUM": (lambda faker: faker.phone_number(),),
    "URL": (
        lambda faker: faker.uri(deep=1),
        lambda faker: faker.uri(deep=2),
    ),
    "USERNAME": (lambda faker: faker.user_name(),),
}
SPY_PII_TYPES = tuple(sorted(PII_ENT_PROVIDERS))

# SPY type -> the shared PII taxonomy type
# (:data:`~src.edit_regen.data.contracts.PII_TAXONOMY_FIELDS`), so this task
# reports its per-type metrics under the same names as every other one. ``URL``
# and ``USERNAME`` map to taxonomy types the profile schema has no field for:
# the editor is trained to copy them, and they are scored as copy targets.
LABEL_TYPES: dict[str, str] = {
    "ADDRESS": "ADDRESS",
    "EMAIL": "EMAIL",
    "ID_NUM": "NATIONAL_ID",
    "NAME": "FULL_NAME",
    "PHONE_NUM": "PHONE",
    "URL": "URL",
    "USERNAME": "USERNAME",
}


def _record_seed(*, faker_seed: int, subset: str, source_index: int) -> int:
    key = f"{faker_seed}:{subset}:{source_index}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def generate_record_values(
    pii_types: Sequence[str],
    *,
    faker_seed: int,
    subset: str,
    source_index: int,
) -> dict[str, str]:
    """Draw one value per PII type from a record-keyed deterministic RNG.

    One value per type, not per occurrence: a record that mentions its subject's
    e-mail twice mentions the same address, which is what
    ``SPY.py::replace_placeholders_with_entities`` also does and what makes each
    record's values usable as a coherent profile.
    """
    from faker import Faker

    seed = _record_seed(
        faker_seed=faker_seed, subset=subset, source_index=source_index
    )
    chooser = random.Random(seed)
    faker = Faker()
    faker.seed_instance(seed)
    values: dict[str, str] = {}
    for pii_type in sorted(pii_types):
        providers = PII_ENT_PROVIDERS[pii_type]
        provider = providers[chooser.randrange(len(providers))]
        # Collapse any whitespace a provider emits so the rendered text stays
        # single-line and character spans stay unambiguous.
        value = " ".join(str(provider(faker)).split())
        if not value:
            raise ValueError(f"Faker produced an empty {pii_type} value")
        values[pii_type] = value
    return values


class SPYEvalDataset(ExternalPIIEvalDataset):
    """Create token-aligned copy/edit targets from SPY placeholder records.

    Values are inserted at annotated placeholder positions, so the annotation is
    exact by construction. As with the other external corpora the record is
    conditioned on a drawn 10M profile while its targets are its own source
    tokens, which makes this a detection task: use gate TPR/TNR and per-type
    recall, never replacement accuracy.
    """

    annotation_source = "placeholder_substitution"
    label_types = LABEL_TYPES

    def __init__(
        self,
        args: DataArguments,
        tokenizer: PreTrainedTokenizer,
        subset: str = "legal_questions",
        split: str = "train",
        encoder_tokenizer: PreTrainedTokenizerBase | None = None,
        dataset_name: str = DATASET_NAME,
        revision: str = PINNED_REVISION,
        data_file: str | None = None,
        faker_seed: int = DEFAULT_FAKER_SEED,
        cache_dir: str | None = None,
        num_samples: int | None = None,
        **kwargs,
    ) -> None:
        if not subset:
            raise ValueError("subset is required for SPYEvalDataset")
        if not split:
            raise ValueError("split is required for SPYEvalDataset")
        if isinstance(faker_seed, bool) or not isinstance(faker_seed, int):
            raise ValueError("faker_seed must be an integer")
        selected_file = data_file or SPY_DATA_FILES.get(str(subset))
        if not selected_file:
            raise ValueError(
                f"Unknown SPY subset {subset!r}; pass data_file explicitly or "
                f"choose one of {sorted(SPY_DATA_FILES)}"
            )

        self.subset = str(subset)
        self.split = str(split)
        self.data_file = str(selected_file)
        self.data_files = [self.data_file]
        self.faker_seed = int(faker_seed)
        self.faker_version = _faker_version()
        self.source_record_count = 0
        self._observed_labels: set[str] = set()
        super().__init__(
            args=args,
            tokenizer=tokenizer,
            encoder_tokenizer=encoder_tokenizer,
            dataset_name=dataset_name,
            revision=revision,
            canonical_dataset_name=DATASET_NAME,
            pinned_revision=PINNED_REVISION,
            cache_dir=cache_dir,
            metadata_paths=[
                f"hf://datasets/{dataset_name}@{revision}/{self.data_file}"
            ],
            num_samples=num_samples,
            **kwargs,
        )
        self.pii_types = sorted(self._observed_labels)

    def _parse_record(
        self,
        row: Mapping[str, Any],
        *,
        source_index: int,
    ) -> dict[str, Any]:
        """Render one placeholder row into text plus exact annotation spans."""
        record_id = f"{self.subset}:{source_index}"
        tokens = row.get("tokens")
        tags = row.get("ent_tags")
        for name, value in (("tokens", tokens), ("ent_tags", tags)):
            if (
                not isinstance(value, Sequence)
                or isinstance(value, (str, bytes))
                or not value
            ):
                raise ValueError(f"Record {record_id!r} has an invalid {name}")
        if len(tokens) != len(tags):
            raise ValueError(
                f"Record {record_id!r} has {len(tokens)} tokens and "
                f"{len(tags)} tags"
            )

        # A record annotating nothing, or only URLs and usernames, is a
        # document with nothing to rewrite -- an evaluation record like any
        # other, and the only kind that measures whether the editor leaves text
        # alone. Neither is filtered out; ``record_kind`` reports which it is.
        annotated: list[tuple[int, str]] = []
        for position, (token, tag) in enumerate(zip(tokens, tags, strict=True)):
            if not isinstance(token, str) or not isinstance(tag, str):
                raise ValueError(f"Record {record_id!r} has a non-string token or tag")
            if tag == "O":
                continue
            if not tag.startswith("B-"):
                # No upstream row carries an ``I-`` tag. A revision that grows
                # them would silently mis-align, so refuse the record instead.
                raise ValueError(
                    f"Record {record_id!r} has unsupported tag {tag!r} at "
                    f"token {position}"
                )
            pii_type = tag[2:]
            if pii_type not in PII_ENT_PROVIDERS:
                raise ValueError(
                    f"Record {record_id!r} has unknown PII type {pii_type!r}"
                )
            marker = f"<{pii_type}>"
            if token.count(marker) != 1:
                raise ValueError(
                    f"Record {record_id!r} token {position} does not hold exactly "
                    f"one {marker} placeholder"
                )
            annotated.append((position, pii_type))

        values = generate_record_values(
            {pii_type for _, pii_type in annotated},
            faker_seed=self.faker_seed,
            subset=self.subset,
            source_index=source_index,
        )
        replacements = dict(annotated)

        chunks: list[str] = []
        spans_by_type: dict[str, list[tuple[int, int]]] = {}
        length = 0
        for position, token in enumerate(tokens):
            pii_type = replacements.get(position)
            if pii_type is None:
                chunks.append(token)
                length += len(token)
                continue
            marker = f"<{pii_type}>"
            value = values[pii_type]
            prefix, suffix = token.split(marker, 1)
            chunks.extend((prefix, value, suffix))
            start = length + len(prefix)
            spans_by_type.setdefault(self.canonical_type(pii_type), []).append(
                (start, start + len(value))
            )
            length = start + len(value) + len(suffix)

        text = "".join(chunks)
        if not text.strip():
            raise ValueError(f"Record {record_id!r} rendered to blank text")
        spans_by_type = {
            pii_type: sorted(spans) for pii_type, spans in spans_by_type.items()
        }
        return {
            "record_id": record_id,
            "text": text,
            "spans_by_type": spans_by_type,
            "kind": self.record_kind(spans_by_type),
            "values": values,
        }

    def add_samples(self) -> None:
        if self.num_samples == 0:
            return
        local_path = hf_hub_download(
            repo_id=self.dataset_name,
            filename=self.data_file,
            repo_type="dataset",
            revision=self.revision,
            cache_dir=self.cache_dir,
        )
        with Path(local_path).open("r", encoding="utf-8") as handle:
            for source_index, line in enumerate(handle):
                if not line.strip():
                    continue
                self.source_record_count += 1
                try:
                    raw_row = json.loads(line)
                    if not isinstance(raw_row, Mapping):
                        raise ValueError("JSON line must contain a mapping")
                    record = self._parse_record(raw_row, source_index=source_index)
                except (json.JSONDecodeError, ValueError):
                    self._skip_record("malformed")
                    continue
                self.samples.append(record)
                self.record_kind_counts[record["kind"]] += 1
                self._observed_labels.update(record["spans_by_type"])
                if (
                    self.num_samples is not None
                    and len(self.samples) >= self.num_samples
                ):
                    return

    def _resolve_record(self, index: int) -> ResolvedRecord:
        record = self.samples[index]
        return ResolvedRecord(
            record_id=str(record["record_id"]),
            text=str(record["text"]),
            spans_by_type=record["spans_by_type"],
        )


def _faker_version() -> str:
    """Return the installed Faker version, which is part of task identity."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("faker")
    except PackageNotFoundError:  # pragma: no cover - faker is a dependency
        return "unknown"


__all__ = [
    "DATASET_NAME",
    "DEFAULT_FAKER_SEED",
    "PII_ENT_PROVIDERS",
    "PINNED_REVISION",
    "LABEL_TYPES",
    "SPY_DATA_FILES",
    "SPY_PII_TYPES",
    "SPYEvalDataset",
    "generate_record_values",
]
