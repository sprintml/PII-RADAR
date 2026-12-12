"""Datasets for the pre-built member / non-member split documents.

Ported from ``src/onion_scrub/data/text_document.py``.

Three dataset tasks are registered per treatment (``config/leakage/datasets``):

``<strategy>_members`` / ``<strategy>_non_members``
    :class:`TextDocumentDataset` over one half of the seed-123 story-ID split
    (``text_pretrain_{members,non_members}.json``): the documents InfoRMIA and
    extraction are run on.
``<strategy>_ref``
    :class:`TextDocumentReferenceDataset` over both halves (all 22,646 stories):
    the training set of target/reference model ``reference_idx``, the users
    :func:`~src.edit_regen.leakage.reference_split.reference_half` assigns it.
    Models ``2k`` and ``2k + 1`` are trained on complementary halves (Tab. 15's
    training seeds 0-3), so every story is IN for one model of each pair and OUT
    for the other.

Because the split depends only on the sorted set of ``user_id`` values, every
treatment that keeps all story IDs gets exactly the same draw of members for a
given ``reference_idx``, control and treatment alike.
"""

import json
import os
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from tqdm import tqdm
from transformers import PreTrainedTokenizer

from ..paths import resolve_repo_path
from ..reference_split import reference_half
from .base import TaskDataset

_BATCH_SIZE = 512
# Tokenize in threads from this many documents on.
_THREADED_FROM = 10_000


def _iter_records(path: Path) -> Iterator[Any]:
    """The records of a JSONL file, a JSON list, or a single JSON value."""
    with open(path, "r", encoding="utf-8") as fd:
        if str(path).endswith(".jsonl"):
            for line in fd:
                if line.strip():
                    yield json.loads(line)
            return
        loaded = json.load(fd)
    if isinstance(loaded, list):
        yield from loaded
    else:
        yield loaded


def _document_text(record: Any) -> str:
    if not isinstance(record, dict):
        return str(record).strip()
    return str(record.get("text") or record.get("document") or record.get("content") or "").strip()


def _tokenizer_adds_bos(tokenizer: PreTrainedTokenizer) -> bool:
    """Whether the tokenizer prepends BOS by default (gemma); olmo/smol/qwen add nothing."""
    bos_id = tokenizer.bos_token_id
    with_special = tokenizer("a")["input_ids"]
    without_special = tokenizer("a", add_special_tokens=False)["input_ids"]
    return bos_id is not None and len(with_special) > len(without_special) and with_special[0] == bos_id


class TextDocumentDataset(TaskDataset):
    """Loads plain text documents from JSON or JSONL files."""

    def __init__(
        self,
        args: Any,
        tokenizer: PreTrainedTokenizer,
        max_length: int | None = None,
        metadata_paths: list[str] | None = None,
        num_samples: int | None = None,
        **kwargs,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        super().__init__(
            args=args,
            metadata_paths=metadata_paths,
            num_samples=num_samples,
            **kwargs,
        )

    def add_samples(self):
        self._check_inputs()
        load_start = perf_counter()
        metadata_records = self._select_records(self._load_metadata_records())
        load_elapsed = perf_counter() - load_start
        print(
            f"[TextDocumentDataset] Loaded {len(metadata_records)} raw records from "
            f"{len(self.metadata_paths)} metadata path(s) in {load_elapsed:.2f}s "
            f"({len(metadata_records) / max(load_elapsed, 1e-6):.1f} rec/s)"
        )
        self._append_tokenized_samples(metadata_records)

    def _check_inputs(self) -> None:
        if not self.metadata_paths:
            raise ValueError("metadata_paths is required for TextDocumentDataset")
        if not self.tokenizer:
            raise ValueError("tokenizer is required for TextDocumentDataset")

    def _load_metadata_records(self) -> list[Any]:
        return [record for path in self.metadata_paths for record in _iter_records(resolve_repo_path(path))]

    def _tokenize_batch(self, texts: Sequence[str]) -> list[list[int]]:
        """BOS (if the tokenizer adds one) + the text's tokens, truncated to ``max_length`` with BOS, + EOS."""
        add_bos = self._add_bos
        bos_id = self.tokenizer.bos_token_id
        tokenize_kwargs = {"add_special_tokens": False}
        if self.max_length is not None:
            tokenize_kwargs["truncation"] = True
            tokenize_kwargs["max_length"] = self.max_length - int(add_bos)

        tokenized = self.tokenizer(list(texts), **tokenize_kwargs)
        eos_id = self.tokenizer.eos_token_id
        ids = []
        for input_ids in tokenized["input_ids"]:
            current = list(input_ids)
            if add_bos:
                current = [bos_id] + current
            if eos_id is not None:
                current = current + [eos_id]
            ids.append(current)
        return ids

    def _tokenize_texts(self, texts: Sequence[str]) -> list[list[int]]:
        batches = [texts[i : i + _BATCH_SIZE] for i in range(0, len(texts), _BATCH_SIZE)]
        max_workers = min(os.cpu_count() or 1, 32) if len(texts) >= _THREADED_FROM else 1
        if max_workers == 1:
            tokenized = [
                self._tokenize_batch(batch)
                for batch in tqdm(batches, desc="Tokenizing (single-thread)", unit="batch")
            ]
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                tokenized = list(
                    tqdm(
                        executor.map(self._tokenize_batch, batches),
                        total=len(batches),
                        desc="Tokenizing (multi-thread)",
                        unit="batch",
                    )
                )
        return list(chain.from_iterable(tokenized))

    def _append_tokenized_samples(self, records: Sequence[Any]):
        token_start = perf_counter()
        records_and_texts = [(record, text) for record in records if (text := _document_text(record))]
        if not records_and_texts:
            return

        # Probed here, before the tokenizer is shared across threads.
        self._add_bos = _tokenizer_adds_bos(self.tokenizer)
        all_ids = self._tokenize_texts([text for _, text in records_and_texts])
        token_elapsed = perf_counter() - token_start
        print(
            f"[TextDocumentDataset] Tokenized {len(records_and_texts)} records in "
            f"{token_elapsed:.2f}s "
            f"({len(records_and_texts) / max(token_elapsed, 1e-6):.1f} rec/s)"
        )

        for (record, text), input_ids in zip(records_and_texts, all_ids):
            sample = dict(record) if isinstance(record, dict) else {"text": text}
            sample["input_ids"] = input_ids
            self.samples.append(sample)


class TextDocumentReferenceDataset(TextDocumentDataset):
    """The documents of the users reference model ``reference_idx`` trains on.

    ``reference_idx`` comes from ``args.reference_idx`` when set, else from the
    task's own kwargs.
    """

    def __init__(self, *args, num_reference=None, reference_idx=None, **kwargs):
        data_args = kwargs.get("args")
        if num_reference is not None or getattr(data_args, "num_reference", None) is not None:
            raise ValueError(
                "num_reference is no longer supported for MSpRInT reference "
                "datasets; provide only reference_idx."
            )
        if getattr(data_args, "reference_idx", None) is not None:
            reference_idx = data_args.reference_idx

        if reference_idx is None:
            raise ValueError("reference_idx must be provided")
        if isinstance(reference_idx, bool) or not isinstance(reference_idx, (int, np.integer)):
            raise TypeError("reference_idx must be an integer")
        if reference_idx < 0:
            raise ValueError("reference_idx must be non-negative")

        self.reference_idx = int(reference_idx)
        super().__init__(*args, **kwargs)

    def add_samples(self):
        self._check_inputs()
        metadata = self._load_metadata_records()
        is_member = self._membership(metadata)
        reference_records = [
            item
            for source_idx, item in enumerate(metadata)
            if is_member[item.get("user_id", f"unknown_user_{source_idx}")]
        ]
        self._append_tokenized_samples(self._select_records(reference_records))

    def _membership(self, metadata: Sequence[dict]) -> dict[Any, bool]:
        """``{user_id: trained on by this model}`` over the metadata's users."""
        unique_users = sorted(set(item.get("user_id", "unknown") for item in metadata))
        if len(unique_users) % 2 != 0:
            raise ValueError(
                "MSpRInT reference splits require an even number of unique "
                f"users; got {len(unique_users)}."
            )
        members = set(reference_half(unique_users, self.reference_idx))
        return {user: user in members for user in unique_users}
