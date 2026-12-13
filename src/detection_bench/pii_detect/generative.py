"""Shared engine for the generative scrubbers: prompt in, completion out, vLLM or transformers.

Subclasses own the prompt contract; this class owns backend selection, model loading, the
generation budget and truncation detection. Class attributes carry the per-model differences.
"""

from __future__ import annotations

import logging
import os
import re
from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import torch

from .base import BaseScrubber, resolve_device

logger = logging.getLogger(__name__)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

VLLM_BACKEND = "vllm"
TRANSFORMERS_BACKEND = "transformers"


@dataclass(frozen=True)
class Generation:
    """Raw model completion and whether decoding stopped on the length limit."""

    text: str
    truncated: bool


def strip_think(text: str) -> str:
    """Drop Qwen-style `<think>...</think>` blocks."""
    return _THINK_RE.sub("", text)


def _try_import_vllm() -> tuple[object, object] | None:
    """Return ``(LLM, SamplingParams)`` or None if vLLM cannot be used."""
    try:
        from vllm import LLM, SamplingParams
    except Exception as exc:  # noqa: BLE001 - vLLM raises assorted import-time errors.
        logger.info("vLLM unavailable (%s); using transformers generate.", exc)
        return None
    return LLM, SamplingParams


class GenerativeScrubber(BaseScrubber):
    """Rewrites text through a causal LM; the intended GPU must already be visible via ``CUDA_VISIBLE_DEVICES``."""

    # Generation headroom as a multiple of the prompt length plus a floor, per batch.
    length_margin: ClassVar[float] = 1.0
    min_generation_tokens: ClassVar[int] = 256
    # Whether an over-budget prompt is cut to the budget (True) or left for the subclass to refuse.
    truncate_prompts: ClassVar[bool] = False
    trust_remote_code: ClassVar[bool] = False

    def __init__(
        self,
        model_name: str,
        *,
        device: str | None = None,
        backend: str | None = None,
        max_model_len: int,
        max_tokens: int,
        gpu_memory_utilization: float = 0.85,
        dtype: str = "bfloat16",
        temperature: float = 0.0,
        top_p: float | None = None,
        seed: int | None = None,
    ) -> None:
        if max_tokens >= max_model_len:
            raise ValueError(
                f"max_tokens ({max_tokens}) must leave room for the prompt within max_model_len ({max_model_len})"
            )
        self._device = resolve_device(device)
        self._model_name = model_name
        self._max_tokens = max_tokens
        self._max_model_len = max_model_len
        self._dtype_name = dtype
        self._temperature = temperature
        self._top_p = top_p
        self._seed = seed
        self._backend = self._select_backend(backend)
        if self._backend == VLLM_BACKEND:
            self._init_vllm(gpu_memory_utilization)
        else:
            self._init_transformers()

    @property
    def model_name(self) -> str:
        """Hugging Face id of the loaded checkpoint."""
        return self._model_name

    @property
    def cache_key(self) -> str:
        return f"{self.name}:{self._model_name}:{self._backend}"

    def _select_backend(self, backend: str | None) -> str:
        if backend == TRANSFORMERS_BACKEND:
            return TRANSFORMERS_BACKEND
        if backend == VLLM_BACKEND:
            if _try_import_vllm() is None:
                raise ImportError("backend='vllm' requested but vLLM is not importable")
            return VLLM_BACKEND
        return VLLM_BACKEND if _try_import_vllm() is not None else TRANSFORMERS_BACKEND

    def _engine_kwargs(self) -> dict[str, object]:
        """Extra `vllm.LLM` arguments; the anonymizers add a seed and prefix caching."""
        return {"trust_remote_code": True} if self.trust_remote_code else {}

    def _sampling_kwargs(self) -> dict[str, object]:
        """Extra `SamplingParams` arguments beyond temperature and max_tokens."""
        kwargs: dict[str, object] = {}
        if self._top_p is not None:
            kwargs["top_p"] = self._top_p
        if self._seed is not None:
            kwargs["seed"] = self._seed
        return kwargs

    def _init_vllm(self, gpu_memory_utilization: float) -> None:
        imported = _try_import_vllm()
        assert imported is not None
        llm_cls, sampling_cls = imported
        # CUDA is already initialised in this process before the engine starts, so a forked worker would die.
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        self._llm = llm_cls(
            model=self._model_name,
            dtype=self._dtype_name,
            max_model_len=self._max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            **self._engine_kwargs(),
        )
        self._tokenizer = self._llm.get_tokenizer()
        self._sampling = sampling_cls(
            temperature=self._temperature, max_tokens=self._max_tokens, **self._sampling_kwargs()
        )

    def _init_transformers(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch_dtype = torch.bfloat16 if self._dtype_name == "bfloat16" else torch.float16
        remote = {"trust_remote_code": True} if self.trust_remote_code else {}
        self._tokenizer = AutoTokenizer.from_pretrained(self._model_name, **remote)
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._tokenizer.padding_side = "left"
        self._model = AutoModelForCausalLM.from_pretrained(
            self._model_name, dtype=torch_dtype, device_map=self._device, **remote
        )
        self._model.eval()

    @abstractmethod
    def _format_prompt(self, text: str) -> str:
        """The exact prompt the model was fine-tuned on."""

    def _prompt_token_budget(self) -> int:
        """Tokens available for the prompt once generation headroom is reserved."""
        return self._max_model_len - self._max_tokens

    def _count_tokens(self, prompt: str) -> int:
        return len(self._tokenizer(prompt, add_special_tokens=False)["input_ids"])

    def _generation_budget(self, prompt_len: int) -> int:
        """Cap generation for this batch; output length tracks input length, so no fixed worst-case ceiling."""
        headroom = int(prompt_len * self.length_margin) + self.min_generation_tokens
        return max(1, min(self._max_tokens, headroom, self._max_model_len - prompt_len))

    def _generate(self, prompts: Sequence[str]) -> list[Generation]:
        if self._backend == VLLM_BACKEND:
            return self._generate_vllm(prompts)
        return self._generate_transformers(prompts)

    def _generate_vllm(self, prompts: Sequence[str]) -> list[Generation]:
        outputs = self._llm.generate(list(prompts), self._sampling, use_tqdm=False)
        generations: list[Generation] = []
        for output in outputs:
            if not output.outputs:
                generations.append(Generation("", False))
                continue
            completion = output.outputs[0]
            generations.append(Generation(completion.text, completion.finish_reason == "length"))
        return generations

    def _generate_transformers(self, prompts: Sequence[str]) -> list[Generation]:
        tokenize_kwargs: dict[str, object] = {"return_tensors": "pt", "padding": True}
        if self.truncate_prompts:
            tokenize_kwargs.update(truncation=True, max_length=self._prompt_token_budget())
        encoded = self._tokenizer(list(prompts), **tokenize_kwargs)
        encoded = {key: value.to(self._model.device) for key, value in encoded.items()}
        prompt_len = encoded["input_ids"].shape[1]
        max_new_tokens = self._generation_budget(prompt_len)
        sampling_kwargs: dict[str, object] = (
            {"do_sample": True, "temperature": self._temperature, "top_p": self._top_p}
            if self._temperature > 0
            else {"do_sample": False}
        )
        if self._seed is not None:
            torch.manual_seed(self._seed)
        with torch.inference_mode():
            generated = self._model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                pad_token_id=self._tokenizer.pad_token_id,
                **sampling_kwargs,
            )
        completions = generated[:, prompt_len:]
        eos_ids = self._eos_token_ids()
        generations: list[Generation] = []
        for row in completions:
            tokens = row.tolist()
            content = [tok for tok in tokens if tok != self._tokenizer.pad_token_id]
            truncated = len(content) >= max_new_tokens and not any(tok in eos_ids for tok in tokens)
            generations.append(Generation(self._tokenizer.decode(row, skip_special_tokens=True), truncated))
        return generations

    def _eos_token_ids(self) -> frozenset[int]:
        raw = self._model.generation_config.eos_token_id
        if raw is None:
            raw = self._tokenizer.eos_token_id
        ids = raw if isinstance(raw, (list, tuple)) else [raw]
        return frozenset(int(i) for i in ids if i is not None)


