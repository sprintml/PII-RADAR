"""A prompted instruct LLM (Gemma 4 E4B) as a masker, run in-process on vLLM (``.venv-vllm``).

The model answers the shared `prompted_llm.SYSTEM_PROMPT` with a JSON entity list, decoded greedily under vLLM
structured outputs (the entities schema, type enum included), so the answer always parses unless it runs out of
tokens. Thinking stays off. Prompts go to the engine as token ids rendered without special tokens: Gemma's chat
template already opens with `<bos>`. `gemma4_e4b_generic` is the prompt ablation: the same model on
`prompted_llm.GENERIC_SYSTEM_PROMPT`, whose schema leaves the type free.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

from .base import coerce_texts
from .generative import GenerativeScrubber
from .prompted_llm import (
    ENTITIES_SCHEMA_JSON,
    GENERIC_ENTITIES_SCHEMA_JSON,
    GENERIC_PROMPT_VERSION,
    GENERIC_SYSTEM_PROMPT,
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    LlmStatus,
    PromptedResult,
    resolve_completion,
    side_columns,
    unchanged_result,
)


def gemma4_text_config_overrides(model_name: str) -> dict[str, object]:
    """`hf_overrides` that let vLLM 0.19.1 read a Gemma 4 config parsed by transformers >= 5.16.

    Transformers 5.16 turns `global_head_dim` / `num_global_key_value_heads` into per-layer overrides of the
    full-attention layers and refuses global reads of the per-layer `head_dim`; vLLM 0.19.1 reads the global
    `head_dim` and sizes the full-attention layers from `global_head_dim`, falling back to the sliding-window
    `head_dim` when it is missing. Both values are restored from the checkpoint's own `config.json`.
    """
    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(model_name, "config.json"), encoding="utf-8") as handle:
        text_config = json.load(handle).get("text_config", {})
    restored = {
        key: text_config[key]
        for key in ("global_head_dim", "num_global_key_value_heads")
        if text_config.get(key) is not None
    }
    return {"text_config": {"allow_global_per_layer_attribute_access": True, **restored}}


class GemmaPromptedScrubber(GenerativeScrubber):
    """Zero-shot PII masking with ``google/gemma-4-E4B-it`` (registry name ``gemma4_e4b``).

    Prompts over ``max_model_len - max_tokens`` tokens come back unchanged as ``prompt_too_long``.
    """

    model_name = "google/gemma-4-E4B-it"
    name = "gemma4_e4b"
    # The longest benchmark document is ~6.3k Gemma tokens; the answer of a long Privasis record stays under ~4k.
    max_model_len = 16384
    max_tokens = 8192
    # The prompt variant: system prompt, answer schema (JSON text) and the version in the cache key.
    _SYSTEM_PROMPT = SYSTEM_PROMPT
    _SCHEMA_JSON = ENTITIES_SCHEMA_JSON
    _PROMPT_VERSION = PROMPT_VERSION

    @property
    def cache_key(self) -> str:
        return f"{super().cache_key}:{self._PROMPT_VERSION}"

    def _engine_kwargs(self) -> dict[str, object]:
        # Text only: skips the vision and audio towers. Prefix caching makes the shared system prompt free.
        return {
            "language_model_only": True,
            "enable_prefix_caching": True,
            "hf_overrides": gemma4_text_config_overrides(self.model_name),
        }

    def _sampling_kwargs(self) -> dict[str, object]:
        from vllm.sampling_params import StructuredOutputsParams

        schema = json.loads(self._SCHEMA_JSON)
        return {**super()._sampling_kwargs(), "structured_outputs": StructuredOutputsParams(json=schema)}

    def _format_prompt(self, text: str) -> str:
        messages = [{"role": "system", "content": self._SYSTEM_PROMPT}, {"role": "user", "content": text}]
        return self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

    def _vllm_prompt(self, prompt: str) -> object:
        return {"prompt_token_ids": self._tokenizer(prompt, add_special_tokens=False)["input_ids"]}

    def prompt_batch(self, texts: Sequence[str]) -> list[PromptedResult]:
        """Mask each text, preserving order; blank and over-budget texts come back unchanged with their status."""
        normalized = coerce_texts(texts)
        indices = [index for index, text in enumerate(normalized) if text.strip()]
        generations = dict(zip(indices, self._generate_within_budget([normalized[index] for index in indices])))
        results: list[PromptedResult] = []
        for index, text in enumerate(normalized):
            if index not in generations:
                results.append(unchanged_result(text, LlmStatus.EMPTY, self.model_name))
            elif generations[index] is None:
                results.append(unchanged_result(text, LlmStatus.PROMPT_TOO_LONG, self.model_name))
            else:
                generation = generations[index]
                results.append(
                    resolve_completion(
                        text, generation.text, truncated=generation.truncated, model=self.model_name,
                        detector_name=self.name,
                    )
                )
        return results

    def scrub_batch(self, texts: Sequence[str]) -> list[str]:
        return [result.text for result in self.prompt_batch(texts)]

    def scrub_batch_detailed(self, texts: Sequence[str]) -> tuple[list[str], Mapping[str, list[object]]]:
        results = self.prompt_batch(texts)
        return [result.text for result in results], side_columns(results)


class GemmaGenericPromptedScrubber(GemmaPromptedScrubber):
    """The prompt ablation (registry name ``gemma4_e4b_generic``): Gemma 4 E4B on the generic PII prompt.

    Same model, decoding, rules and answer format as ``gemma4_e4b``; only the eval-aligned guideline (type list,
    definitions, exclusion rule) is gone and the type is free-form.
    """

    name = "gemma4_e4b_generic"
    _SYSTEM_PROMPT = GENERIC_SYSTEM_PROMPT
    _SCHEMA_JSON = GENERIC_ENTITIES_SCHEMA_JSON
    _PROMPT_VERSION = GENERIC_PROMPT_VERSION
