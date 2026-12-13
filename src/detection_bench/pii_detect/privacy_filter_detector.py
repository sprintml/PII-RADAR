"""OpenAI Privacy Filter detector backed by the official ``opf`` package.

Span boundaries come verbatim from opf's constrained Viterbi decoder; the only post-processing
maps OPF labels onto the eval's PII categories.
"""

from __future__ import annotations

import dataclasses
import logging
import os
from collections import deque
from collections.abc import Callable, Mapping, Sequence

import torch
from opf._api import OPF
from opf._core.runtime import InferenceRuntime, PredictionResult, predict_text
from opf._core.sequence_labeling import TokenizedExample, example_to_windows

from ..common.paths import REPO_ROOT
from .base import LabelMappedDetector, PIIDetection, coerce_texts, split_device

logger = logging.getLogger(__name__)

# Used when ``OPF_CHECKPOINT`` is unset; opf otherwise downloads to ~/.opf, which offline compute nodes cannot.
# The checkpoint lives under the repository's git-ignored `models/` directory.
DEFAULT_OPF_CHECKPOINT = str(REPO_ROOT / "models" / "opf_privacy_filter")

# OPF's eight categories (model card 6.1) onto the shared mask vocabulary, so `[MASKED_*]` tokens read the same
# across maskers. Several shared names are narrower than the OPF category behind them (`private_person` covers
# usernames and handles, `account_number` every document number, `private_url` IP addresses, while
# `private_address` claims no country), so what OPF is judged to have promised is taken from the card itself
# (`benchmarks.scope.PRIVACY_FILTER_KINDS`), not from this mapping; keep the two in step.
DEFAULT_PRIVACY_FILTER_LABEL_MAPPING: dict[str, str] = {
    "ACCOUNT_NUMBER": "ACCOUNT_NUMBER",
    "PRIVATE_ADDRESS": "LOCATION",
    "PRIVATE_DATE": "DATE_TIME",
    "PRIVATE_EMAIL": "EMAIL_ADDRESS",
    "PRIVATE_PERSON": "PERSON",
    "PRIVATE_PHONE": "PHONE_NUMBER",
    "PRIVATE_URL": "URL",
    "SECRET": "SECRET",
}


def _window_tokens(runtime: InferenceRuntime, text: str) -> list[tuple[int, ...]]:
    """The token windows `opf.predict_text` will feed the model for `text`, in the same order."""
    token_ids = tuple(int(tok) for tok in runtime.encoding.encode(text, allowed_special="all"))
    example = TokenizedExample(tokens=token_ids, labels=token_ids, example_id="", text=text)
    return [window.tokens for window in example_to_windows(example, runtime.n_ctx) if window.tokens]


@torch.inference_mode()
def _batched_logits(runtime: InferenceRuntime, windows: Sequence[tuple[int, ...]]) -> list[torch.Tensor]:
    """Model logits for every window in one padded forward, padded the way opf's own eval runner pads."""
    if not windows:
        return []
    width = max(len(window) for window in windows)
    tokens = torch.tensor(
        [list(window) + [runtime.pad_token_id] * (width - len(window)) for window in windows],
        device=runtime.device,
        dtype=torch.int32,
    )
    mask = torch.tensor(
        [[True] * len(window) + [False] * (width - len(window)) for window in windows],
        device=runtime.device,
        dtype=torch.bool,
    )
    logits = runtime.model(tokens, attention_mask=mask)
    return [logits[row, : len(window)] for row, window in enumerate(windows)]


def _replay_model(logits: Sequence[torch.Tensor]) -> Callable[..., torch.Tensor]:
    """A stand-in for opf's model that hands back precomputed logits, one window per call, in order.

    It lets `opf.predict_text` do all its own decoding while the forward passes ran batched beforehand.
    """
    queue = deque(logits)

    def forward(window_tokens: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        del attention_mask
        window_logits = queue.popleft()
        if window_logits.shape[0] != window_tokens.shape[1]:
            raise ValueError(
                f"replayed logits cover {window_logits.shape[0]} tokens, window has {window_tokens.shape[1]}"
            )
        return window_logits.unsqueeze(0)

    return forward


def _resolve_checkpoint(model_name: str | None) -> str | None:
    if model_name is not None:
        return model_name
    env_checkpoint = os.environ.get("OPF_CHECKPOINT")
    if env_checkpoint:
        return env_checkpoint
    if os.path.isdir(DEFAULT_OPF_CHECKPOINT):
        return DEFAULT_OPF_CHECKPOINT
    return None


class PrivacyFilterDetector(LabelMappedDetector):
    """Detect PII spans with OpenAI's privacy filter through the official `opf` decoder."""

    default_label_mapping = DEFAULT_PRIVACY_FILTER_LABEL_MAPPING

    def __init__(
        self,
        model_name: str | None = None,
        label_mapping: Mapping[str, str] | None = None,
        device: str | None = None,
    ) -> None:
        # opf's Triton MoE kernels do not compile against the main venv's triton 3.1, so default to the
        # pure-torch path; export OPF_MOE_TRITON=1 under .venv-vllm (triton 3.6) for the fast kernels.
        os.environ.setdefault("OPF_MOE_TRITON", "0")
        opf_device, index = split_device(device)
        if index is not None:
            import torch

            torch.cuda.set_device(index)
        self._device = opf_device
        self._model_name = model_name
        self._checkpoint = _resolve_checkpoint(model_name)
        self._opf = OPF(
            model=self._checkpoint,
            device=opf_device,
            decode_mode="viterbi",
            output_mode="typed",
        )
        self._warned_decoded_mismatch = False
        self._init_labels(label_mapping)

    @property
    def name(self) -> str:
        return "privacy_filter"

    @property
    def cache_key(self) -> str:
        return f"{self.name}:opf-viterbi:{self._checkpoint or 'default'}"

    def _spans_to_detections(self, text: str, spans: Sequence[object]) -> list[PIIDetection]:
        return [
            detection
            for span in spans
            if (detection := self._span(text, span.start, span.end, str(span.label))) is not None  # type: ignore[attr-defined]
        ]

    def _predict_batch(self, texts: Sequence[str]) -> list[PredictionResult | None]:
        """opf's prediction for every non-blank text (None for blank ones), with one padded forward for the batch."""
        runtime, decoder = self._opf.get_prediction_components()
        windows_by_text = [_window_tokens(runtime, text) if text.strip() else [] for text in texts]
        logits = deque(_batched_logits(runtime, [window for windows in windows_by_text for window in windows]))
        return [
            predict_text(
                dataclasses.replace(runtime, model=_replay_model([logits.popleft() for _ in windows])),
                text,
                decoder=decoder,
            )
            if text.strip()
            else None
            for text, windows in zip(texts, windows_by_text)
        ]

    def _redact_batch(self, texts: Sequence[str]) -> list[tuple[str, list[PIIDetection]]]:
        """Per text, the source text the spans refer to plus detections.

        On a tokenizer round-trip mismatch opf bases its offsets on the decoded ``result.text``, so
        that text, not the raw input, is what gets masked.
        """
        results = self._predict_batch(texts)
        if (
            any(result is not None and result.decoded_mismatch for result in results)
            and not self._warned_decoded_mismatch
        ):
            self._warned_decoded_mismatch = True
            logger.warning(
                "privacy_filter: input did not match the tokenizer round trip. Spans and masking use the decoded "
                "text (logged once; further occurrences are silent)."
            )
        return [
            (text, []) if result is None else (result.text, self._spans_to_detections(result.text, result.spans))
            for text, result in zip(texts, results)
        ]

    def _detect_nonblank(self, texts: Sequence[str]) -> list[list[PIIDetection]]:
        return [detections for _source, detections in self._redact_batch(texts)]

    def scrub_batch(self, texts: Sequence[str]) -> list[str]:
        from .masking_utils import mask_text_with_detections

        # Mask the text the spans refer to; it differs from the input only on a round-trip mismatch.
        return [
            mask_text_with_detections(source, detections)
            for source, detections in self._redact_batch(coerce_texts(texts))
        ]
