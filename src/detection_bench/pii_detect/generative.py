"""Shared engine for the generative scrubbers: prompt in, completion out, vLLM when importable, else transformers.

Subclasses own the prompt contract; this class owns backend selection, model loading, the generation budget and
truncation detection. Class attributes carry the per-model settings.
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

from .base import BaseScrubber, require_same_length, resolve_device

logger = logging.getLogger(__name__)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

VLLM_BACKEND = "vllm"
TRANSFORMERS_BACKEND = "transformers"
GPU_MEMORY_UTILIZATION = 0.85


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
    """Rewrites text through a causal LM in bf16; the GPU must already be visible via ``CUDA_VISIBLE_DEVICES``."""

    model_name: ClassVar[str]
    max_model_len: ClassVar[int]
    max_tokens: ClassVar[int]
    temperature: ClassVar[float] = 0.0
    top_p: ClassVar[float | None] = None
    seed: ClassVar[int | None] = None
    # transformers only: generation headroom as a multiple of the prompt length plus a floor, per batch, and whether
    # an over-budget prompt is cut to the budget (True) or left for the subclass to refuse.
    length_margin: ClassVar[float] = 1.0
    min_generation_tokens: ClassVar[int] = 256
    truncate_prompts: ClassVar[bool] = False
    trust_remote_code: ClassVar[bool] = False

    def __init__(self, device: str | None = None) -> None:
        self._device = resolve_device(device)
        vllm = _try_import_vllm()
        self._backend = TRANSFORMERS_BACKEND if vllm is None else VLLM_BACKEND
        if vllm is None:
            self._init_transformers()
        else:
            self._init_vllm(*vllm)

    @property
    def cache_key(self) -> str:
        return f"{self.name}:{self.model_name}:{self._backend}"

    def _engine_kwargs(self) -> dict[str, object]:
        """Extra `vllm.LLM` arguments; the anonymizers add a seed and prefix caching."""
        return {"trust_remote_code": True} if self.trust_remote_code else {}

    def _sampling_kwargs(self) -> dict[str, object]:
        """Extra `SamplingParams` arguments beyond temperature and max_tokens."""
        kwargs: dict[str, object] = {}
        if self.top_p is not None:
            kwargs["top_p"] = self.top_p
        if self.seed is not None:
            kwargs["seed"] = self.seed
        return kwargs

    def _init_vllm(self, llm_cls: type, sampling_cls: type) -> None:
        # CUDA is already initialised in this process before the engine starts, so a forked worker would die.
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        self._llm = llm_cls(
            model=self.model_name,
            dtype="bfloat16",
            max_model_len=self.max_model_len,
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
            **self._engine_kwargs(),
        )
        self._tokenizer = self._llm.get_tokenizer()
        self._sampling = sampling_cls(
            temperature=self.temperature, max_tokens=self.max_tokens, **self._sampling_kwargs()
        )

    def _init_transformers(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        remote = {"trust_remote_code": True} if self.trust_remote_code else {}
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, **remote)
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._tokenizer.padding_side = "left"
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name, dtype=torch.bfloat16, device_map=self._device, **remote
        )
        self._model.eval()

    @abstractmethod
    def _format_prompt(self, text: str) -> str:
        """The exact prompt the model was fine-tuned on."""

    def _prompt_token_budget(self) -> int:
        """Tokens available for the prompt once generation headroom is reserved."""
        return self.max_model_len - self.max_tokens

    def _count_tokens(self, prompt: str) -> int:
        return len(self._tokenizer(prompt, add_special_tokens=False)["input_ids"])

    def _generate_within_budget(self, texts: Sequence[str]) -> list[Generation | None]:
        """One generation per text, all in one call; None for a text whose prompt is over the token budget."""
        prompts = [self._format_prompt(text) for text in texts]
        budget = self._prompt_token_budget()
        fitting = [index for index, prompt in enumerate(prompts) if self._count_tokens(prompt) <= budget]
        generations: list[Generation | None] = [None] * len(texts)
        if fitting:
            produced = self._generate([prompts[index] for index in fitting])
            require_same_length(self.name, len(produced), len(fitting), what="generations", per="prompts")
            for index, generation in zip(fitting, produced):
                generations[index] = generation
        return generations

    def _generate(self, prompts: Sequence[str]) -> list[Generation]:
        if self._backend == VLLM_BACKEND:
            return self._generate_vllm(prompts)
        return self._generate_transformers(prompts)

    def _vllm_prompt(self, prompt: str) -> object:
        """What the engine is handed for one rendered prompt: the text itself unless a subclass tokenizes it."""
        return prompt

    def _generate_vllm(self, prompts: Sequence[str]) -> list[Generation]:
        outputs = self._llm.generate([self._vllm_prompt(prompt) for prompt in prompts], self._sampling, use_tqdm=False)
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
        # Output length tracks input length, so the cap follows the batch rather than a fixed worst case.
        headroom = int(prompt_len * self.length_margin) + self.min_generation_tokens
        max_new_tokens = max(1, min(self.max_tokens, headroom, self.max_model_len - prompt_len))
        sampling_kwargs: dict[str, object] = (
            {"do_sample": True, "temperature": self.temperature, "top_p": self.top_p}
            if self.temperature > 0
            else {"do_sample": False}
        )
        if self.seed is not None:
            torch.manual_seed(self.seed)
        with torch.inference_mode():
            generated = self._model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                pad_token_id=self._tokenizer.pad_token_id,
                **sampling_kwargs,
            )
        eos_ids = self._eos_token_ids()
        generations: list[Generation] = []
        for row in generated[:, prompt_len:]:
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
