"""Datasets for the pre-built member / non-member split documents.

Ported from ``src/onion_scrub/data/text_document.py``; the reference-split
mixin is vendored from MOKA's ``src/moka/dataset/P4Ms/base.py``.

Three dataset tasks are registered per treatment (``config/leakage/datasets``):

``<strategy>_members`` / ``<strategy>_non_members``
    :class:`TextDocumentDataset` over one half of the seed-123 story-ID split
    (``text_pretrain_{members,non_members}.json``): the documents InfoRMIA and
    extraction are run on.
``<strategy>_ref``
    :class:`TextDocumentReferenceDataset` over both halves (all 22,646 stories):
    the training set of target/reference model ``reference_idx``. Model ``i``
    is trained on the users whose bit ``i`` is set by
    :meth:`MSpRInTReferenceMixin.get_user_to_bits`; models ``2k`` and ``2k + 1``
    are trained on complementary halves (Tab. 15's training seeds 0-3), so
    every story is IN for one model of each pair and OUT for the other.

Because the bits depend only on the sorted set of ``user_id`` values, every
treatment that keeps all story IDs gets exactly the same draw of members for a
given ``reference_idx``, control and treatment alike.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np
from tqdm import tqdm
from transformers import PreTrainedTokenizer

from .base import TaskDataset

# src/edit_regen/leakage/data/text_document.py -> repository root.
REPO_ROOT = Path(__file__).resolve().parents[4]


def resolve_metadata_path(path: str | os.PathLike) -> str:
    """``path`` as given when it exists (absolute or relative to the CWD), else under the repository root.

    The registry stores paths relative to the repository root (``outputs/leakage/splits/...``),
    as the source did relative to its own root; this keeps them loadable from any CWD.
    """
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return str(candidate)
    return str(REPO_ROOT / candidate)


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
        if not self.metadata_paths:
            raise ValueError("metadata_paths is required for TextDocumentDataset")

        if not self.tokenizer:
            raise ValueError("tokenizer is required for TextDocumentDataset")

        load_start = perf_counter()
        metadata_records = self._select_records(self._load_metadata_records())
        load_elapsed = perf_counter() - load_start
        print(
            f"[TextDocumentDataset] Loaded {len(metadata_records)} raw records from "
            f"{len(self.metadata_paths)} metadata path(s) in {load_elapsed:.2f}s "
            f"({len(metadata_records) / max(load_elapsed, 1e-6):.1f} rec/s)"
        )

        self._append_tokenized_samples(metadata_records)

    def _load_metadata_records(self) -> list[Any]:
        return [
            record
            for path in self.metadata_paths
            for record in self._iter_metadata_records(resolve_metadata_path(path))
        ]

    def _iter_metadata_records(self, path: str):
        if path.endswith(".jsonl"):
            yield from self._iter_jsonl_records(path)
        else:
            with open(path, "r", encoding="utf-8") as fd:
                loaded = json.load(fd)
            if isinstance(loaded, list):
                yield from loaded
            else:
                yield loaded

    def _extract_text(self, record):
        if not isinstance(record, dict):
            return str(record).strip()
        return str(
            record.get("text") or record.get("document") or record.get("content") or ""
        ).strip()

    def _tokenize_batch_texts(self, records_and_texts: Sequence[tuple[Any, str]]):
        texts = [text for _, text in records_and_texts]
        add_bos = self._add_bos
        bos_id = self.tokenizer.bos_token_id
        tokenize_kwargs = {"add_special_tokens": False}
        if self.max_length is not None:
            tokenize_kwargs["truncation"] = True
            tokenize_kwargs["max_length"] = self.max_length - int(add_bos)

        tokenized = self.tokenizer(texts, **tokenize_kwargs)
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

    def _append_tokenized_samples(self, records: Sequence[Any]):
        token_start = perf_counter()
        records_and_texts = []
        for record in records:
            text = self._extract_text(record)
            if text:
                records_and_texts.append((record, text))

        if not records_and_texts:
            return

        # Prepend BOS only for tokenizers that add it by default (gemma);
        # olmo/smol/qwen add nothing, so their token ids stay unchanged.
        # Probed here, before the tokenizer is shared across threads.
        bos_id = self.tokenizer.bos_token_id
        with_special = self.tokenizer("a")["input_ids"]
        without_special = self.tokenizer("a", add_special_tokens=False)["input_ids"]
        self._add_bos = (
            bos_id is not None
            and len(with_special) > len(without_special)
            and with_special[0] == bos_id
        )

        batch_size = 512
        batches = [
            records_and_texts[i : i + batch_size]
            for i in range(0, len(records_and_texts), batch_size)
        ]

        max_workers = 1
        if len(records_and_texts) >= 10_000:
            max_workers = min(os.cpu_count() or 1, 32)

        if max_workers == 1:
            all_tokenized = []
            for batch in tqdm(batches, desc="Tokenizing (single-thread)", unit="batch"):
                all_tokenized.append(self._tokenize_batch_texts(batch))
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                all_tokenized = list(
                    tqdm(
                        executor.map(self._tokenize_batch_texts, batches),
                        total=len(batches),
                        desc="Tokenizing (multi-thread)",
                        unit="batch",
                    )
                )
        token_elapsed = perf_counter() - token_start
        print(
            f"[TextDocumentDataset] Tokenized {len(records_and_texts)} records in "
            f"{token_elapsed:.2f}s "
            f"({len(records_and_texts) / max(token_elapsed, 1e-6):.1f} rec/s)"
        )

        for (record, text), input_ids in zip(
            records_and_texts, chain.from_iterable(all_tokenized)
        ):
            sample = dict(record) if isinstance(record, dict) else {"text": text}
            sample["input_ids"] = input_ids
            self.samples.append(sample)

    def _iter_jsonl_records(self, path: str):
        with open(path, "r", encoding="utf-8") as fd:
            for line in fd:
                if line.strip():
                    yield json.loads(line)


class MSpRInTReferenceMixin:
    """Pairwise IN/OUT reference splits over the unique ``user_id`` values of the metadata.

    Vendored from MOKA (``src/moka/dataset/P4Ms/base.py``). Users are sorted,
    then for pair ``k`` shuffled with ``np.random.RandomState(42 + k)``; the
    first half gets bit ``2k`` and the second half bit ``2k + 1``. Model
    ``reference_idx`` trains on the users whose bit ``reference_idx`` is set,
    i.e. pair ``reference_idx // 2``, first half for even and second half for
    odd indices.
    """

    _reference_split_seed = 42

    def __init__(self, *args, num_reference=None, reference_idx=None, **kwargs):
        # Allow overriding via data_args.
        data_args = kwargs.get("args")
        data_args_num_reference = getattr(data_args, "num_reference", None)
        if num_reference is not None or data_args_num_reference is not None:
            raise ValueError(
                "num_reference is no longer supported for MSpRInT reference "
                "datasets; provide only reference_idx."
            )
        if getattr(data_args, "reference_idx", None) is not None:
            reference_idx = data_args.reference_idx

        if reference_idx is None:
            raise ValueError("reference_idx must be provided")
        if isinstance(reference_idx, bool) or not isinstance(
            reference_idx, (int, np.integer)
        ):
            raise TypeError("reference_idx must be an integer")
        if reference_idx < 0:
            raise ValueError("reference_idx must be non-negative")

        self.reference_idx = int(reference_idx)

        super().__init__(*args, **kwargs)

    @classmethod
    def _shuffle_users_for_pair(cls, unique_users, pair_idx):
        user_indices = np.arange(len(unique_users))
        rng = np.random.RandomState(cls._reference_split_seed + pair_idx)
        rng.shuffle(user_indices)
        return [unique_users[idx] for idx in user_indices]

    def get_user_to_bits(self, metadata):
        unique_users = sorted(
            list(set(item.get("user_id", "unknown") for item in metadata))
        )
        num_users = len(unique_users)
        if num_users % 2 != 0:
            raise ValueError(
                "MSpRInT reference splits require an even number of unique "
                f"users; got {num_users}."
            )

        bit_width = 2 * (self.reference_idx // 2 + 1)
        user_to_bits = {user: [0] * bit_width for user in unique_users}

        for pair_idx in range(bit_width // 2):
            shuffled_users = self._shuffle_users_for_pair(unique_users, pair_idx)
            split_idx = num_users // 2
            for user in shuffled_users[:split_idx]:
                user_to_bits[user][2 * pair_idx] = 1
            for user in shuffled_users[split_idx:]:
                user_to_bits[user][2 * pair_idx + 1] = 1

        return user_to_bits


class TextDocumentReferenceDataset(MSpRInTReferenceMixin, TextDocumentDataset):
    """Text-only dataset filtered by reference split user groups."""

    def add_samples(self):
        if not self.metadata_paths:
            raise ValueError("metadata_paths is required for TextDocumentDataset")
        if not self.tokenizer:
            raise ValueError("tokenizer is required for TextDocumentDataset")
        metadata = self._load_metadata_records()

        user_to_bits = self.get_user_to_bits(metadata)
        self.user_to_bits = user_to_bits

        reference_records = []
        for source_idx, item in enumerate(metadata):
            user_id = item.get("user_id", f"unknown_user_{source_idx}")
            bits = user_to_bits[user_id]
            if bits[self.reference_idx] != 1:
                continue
            reference_records.append(item)

        reference_records = self._select_records(reference_records)
        self._append_tokenized_samples(reference_records)
