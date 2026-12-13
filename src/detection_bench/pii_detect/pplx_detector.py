"""Perplexity ``pplx-pii-masking`` PII detector.

A ~600M bidirectional Qwen3 encoder with a BIOES token-classification head over nine PII types,
decoded by the constrained Viterbi decoder that ships with the checkpoint. Upstream's ``predict``
runs one document per forward and truncates at ``max_seq_len`` (4096 tokens); this wrapper batches
the forward and windows longer documents, then hands each window's logits back to the model's own
decoder so the spans are the ones the model card promises.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from .base import (
    LabelMappedDetector,
    PIIDetection,
    merge_overlapping_detections,
    resolve_device,
)

if TYPE_CHECKING:
    import torch

DEFAULT_PPLX_MODEL = "perplexity-ai/pplx-pii-masking"
# Model card context length; documents longer than this are windowed with `PPLX_STRIDE_TOKENS` overlap
# so a span straddling a window boundary is still decoded whole in one of the two windows.
PPLX_WINDOW_TOKENS = 4096
PPLX_STRIDE_TOKENS = 256
# Padded tokens per forward. A batch of full 4096-token windows would otherwise size the activations
# by `batch_size` alone and run a 48G card out of memory on the long-record benchmarks.
DEFAULT_MAX_BATCH_TOKENS = 32768

# Keys are the model's nine BIOES types, uppercased (`normalize_pii_label` uppercases before lookup).
# The values follow PII-TRACE table 2's "Covers" column: `private_person` includes handles,
# `private_url` covers IP addresses, and `account_number` is the model's only class for numeric
# identifiers of any kind. `other_pii` is the residual annotator class, which names no identifier
# type and so masks as the untyped `UNKNOWN` (`benchmarks.labels.UNTYPED_MASK_LABELS`).
DEFAULT_PPLX_LABEL_MAPPING: dict[str, str] = {
    "PRIVATE_PERSON": "PERSON_OR_HANDLE",
    "PRIVATE_EMAIL": "EMAIL_ADDRESS",
    "PRIVATE_PHONE": "PHONE_NUMBER",
    "PRIVATE_ADDRESS": "LOCATION",
    "PRIVATE_URL": "URL_OR_IP",
    "PRIVATE_DATE": "DATE_TIME",
    "ACCOUNT_NUMBER": "ACCOUNT_OR_ID",
    "SECRET": "SECRET",
    "OTHER_PII": "UNKNOWN",
}


class PplxDetector(LabelMappedDetector):
    """Detect PII spans with Perplexity's ``pplx-pii-masking`` token classifier."""

    default_label_mapping = DEFAULT_PPLX_LABEL_MAPPING

    def __init__(
        self,
        model_name: str = DEFAULT_PPLX_MODEL,
        label_mapping: Mapping[str, str] | None = None,
        device: str | None = None,
        batch_size: int = 32,
        window_tokens: int = PPLX_WINDOW_TOKENS,
        stride_tokens: int = PPLX_STRIDE_TOKENS,
        max_batch_tokens: int = DEFAULT_MAX_BATCH_TOKENS,
    ) -> None:
        """Load the checkpoint; `window_tokens` is the sequence length per window, `stride_tokens` the overlap."""
        import torch
        from transformers import AutoModel

        if stride_tokens >= window_tokens:
            raise ValueError(f"stride_tokens ({stride_tokens}) must be smaller than window_tokens ({window_tokens})")
        self._device = resolve_device(device)
        self._model_name = model_name
        self._batch_size = batch_size
        self._window_tokens = window_tokens
        self._stride_tokens = stride_tokens
        self._max_batch_tokens = max_batch_tokens
        # The heads and the Viterbi biases stay fp32 whatever the backbone loads as (the model pins them).
        self._model = AutoModel.from_pretrained(model_name, trust_remote_code=True, dtype="auto")
        self._model.to(self._device)
        self._model.eval()
        self._torch = torch
        tokenizer = self._model.tokenizer
        if not getattr(tokenizer, "is_fast", False):
            raise RuntimeError(f"{model_name} needs a fast tokenizer for character offsets")
        self._tokenizer = tokenizer
        pad_id = tokenizer.pad_token_id
        # Padding is masked out of both heads, so the id only has to be inside the embedding table.
        self._pad_id = pad_id if pad_id is not None else 0
        self._init_labels(label_mapping)

    @property
    def name(self) -> str:
        return "pplx"

    @property
    def cache_key(self) -> str:
        return f"{self.name}:{self._model_name}:w{self._window_tokens}:s{self._stride_tokens}"

    def _windows(self, texts: Sequence[str]) -> tuple[list[list[int]], list[list[tuple[int, int]]], list[int]]:
        """Tokenize into `(ids, char offsets, owning text index)` windows; long texts yield several."""
        encoded = self._tokenizer(
            list(texts),
            return_offsets_mapping=True,
            truncation=True,
            max_length=self._window_tokens,
            return_overflowing_tokens=True,
            stride=self._stride_tokens,
        )
        owners = encoded["overflow_to_sample_mapping"]
        offsets = [[tuple(pair) for pair in window] for window in encoded["offset_mapping"]]
        return list(encoded["input_ids"]), offsets, list(owners)

    def _micro_batches(self, ids: Sequence[Sequence[int]]) -> list[list[int]]:
        """Window indices grouped so each forward stays under both the row and the padded-token cap."""
        batches: list[list[int]] = []
        current: list[int] = []
        longest = 0
        for index, window in enumerate(ids):
            candidate_longest = max(longest, len(window))
            fits_rows = len(current) < self._batch_size
            fits_tokens = candidate_longest * (len(current) + 1) <= self._max_batch_tokens
            if current and not (fits_rows and fits_tokens):
                batches.append(current)
                current, longest = [], 0
                candidate_longest = len(window)
            current.append(index)
            longest = candidate_longest
        if current:
            batches.append(current)
        return batches

    def _logits(self, ids: Sequence[Sequence[int]], indices: Sequence[int]) -> torch.Tensor:
        """Padded forward over one micro-batch, returning ``[rows, max_len, num_labels]`` logits on the CPU."""
        torch = self._torch
        rows = [ids[index] for index in indices]
        max_len = max(len(row) for row in rows)
        input_ids = torch.full((len(rows), max_len), self._pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(rows), max_len), dtype=torch.long)
        for position, row in enumerate(rows):
            input_ids[position, : len(row)] = torch.tensor(row, dtype=torch.long)
            attention_mask[position, : len(row)] = 1
        with torch.no_grad():
            output = self._model(
                input_ids=input_ids.to(self._device),
                attention_mask=attention_mask.to(self._device),
            )
        return output.logits.float().cpu()

    def _detect_nonblank(self, texts: Sequence[str]) -> list[list[PIIDetection]]:
        ids, offsets, owners = self._windows(texts)
        per_text: list[list[PIIDetection]] = [[] for _ in texts]
        for indices in self._micro_batches(ids):
            logits = self._logits(ids, indices)
            for position, index in enumerate(indices):
                text = texts[owners[index]]
                # The checkpoint's own constrained BIOES Viterbi, including its whitespace trimming.
                spans: list[Any] = self._model.viterbi.decode(
                    logits[position, : len(ids[index])], offsets[index], text=text
                )
                per_text[owners[index]].extend(
                    detection
                    for span in spans
                    if (detection := self._span(text, span.start, span.end, span.label, span.score)) is not None
                )
        return [merge_overlapping_detections(text, detections) for text, detections in zip(texts, per_text)]
