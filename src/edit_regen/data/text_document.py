"""Datasets for pre-built text documents."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from time import perf_counter
from typing import Any, Sequence

from tqdm import tqdm
from transformers import PreTrainedTokenizer

from src.edit_regen.text_config import DataArguments

from .base import TaskDataset
from .reference import ReferenceUserSplitMixin


class TextDocumentDataset(TaskDataset):
    """Loads plain text documents from JSON or JSONL files."""

    def __init__(
        self,
        args: DataArguments,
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
            for record in self._iter_metadata_records(path)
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
        tokenize_kwargs = {"add_special_tokens": False}
        if self.max_length is not None:
            tokenize_kwargs["truncation"] = True
            tokenize_kwargs["max_length"] = self.max_length

        tokenized = self.tokenizer(texts, **tokenize_kwargs)
        eos_id = self.tokenizer.eos_token_id
        ids = []
        for input_ids in tokenized["input_ids"]:
            current = list(input_ids)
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


class TextDocumentReferenceDataset(ReferenceUserSplitMixin, TextDocumentDataset):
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
