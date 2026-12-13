"""NVIDIA's Privasis cleaner: a greedy rewrite of the whole document under a sanitization instruction."""

from __future__ import annotations

from collections.abc import Sequence
from types import MappingProxyType

from .base import coerce_texts, nonblank_indices
from .generative import GenerativeScrubber, strip_think

REMOVE_MODE = "remove"
REPLACE_MODE = "replace"
PRIVASIS_MODES: tuple[str, ...] = (REMOVE_MODE, REPLACE_MODE)

PII_CATEGORIES = (
    "names, addresses, emails, phone numbers, dates of birth, identification numbers, "
    "URLs, account numbers, and other private identifiers"
)
INSTRUCTION_BY_MODE = MappingProxyType(
    {
        REMOVE_MODE: (
            f"Remove all personally identifiable information (PII) from the text, including {PII_CATEGORIES}. "
            "Preserve non-sensitive content and overall meaning."
        ),
        REPLACE_MODE: (
            "Replace every piece of personally identifiable information (PII) in the text, "
            f"including {PII_CATEGORIES}, "
            "with a different, realistic, fictitious value. Preserve non-sensitive content and overall meaning."
        ),
    }
)


def format_user_content(instruction: str, text: str) -> str:
    """The single user turn of the model card's prompt; the markers, line breaks and no-commentary line are the contract."""
    return (
        f"**Sanitization Instruction:**\n{instruction}\n"
        "Do not output any explanation or other comment than the sanitized text.\n\n"
        f"**Text to sanitize:**\n{text}\n\n"
        "**Sanitized Text:**"
    )


class PrivasisCleanerScrubber(GenerativeScrubber):
    """Greedy rewrite of the whole document; blank inputs and empty completions pass through.

    `mode` selects the sanitization instruction: `remove` (the `privasis_cleaner` outputs) or `replace`.
    """

    model_name = "nvidia/Privasis-Cleaner-0.6B"
    name = "privasis_cleaner"
    max_model_len = 32768
    max_tokens = 16384
    length_margin = 1.3
    min_generation_tokens = 128
    truncate_prompts = True
    trust_remote_code = True

    def __init__(self, device: str | None = None, mode: str = REMOVE_MODE) -> None:
        if mode not in INSTRUCTION_BY_MODE:
            raise ValueError(f"mode must be one of {PRIVASIS_MODES}, got {mode!r}")
        self.mode = mode
        self._instruction = INSTRUCTION_BY_MODE[mode]
        super().__init__(device)

    @property
    def cache_key(self) -> str:
        base = super().cache_key
        return base if self.mode == REMOVE_MODE else f"{base}:{self.mode}"

    def _format_prompt(self, text: str) -> str:
        user_content = format_user_content(self._instruction, text)
        kwargs: dict[str, object] = {"add_generation_prompt": True, "tokenize": False}
        try:
            return self._tokenizer.apply_chat_template(
                [{"role": "user", "content": user_content}], enable_thinking=False, **kwargs
            )
        except TypeError:
            return self._tokenizer.apply_chat_template([{"role": "user", "content": user_content}], **kwargs)

    @staticmethod
    def _clean_generation(text: str) -> str:
        """Drop think-blocks and a repeated prompt suffix if the model echoes it."""
        cleaned = strip_think(text).strip()
        for suffix in ("**Sanitized Text:**", "Sanitized Text:"):
            if cleaned.endswith(suffix):
                cleaned = cleaned[: -len(suffix)].strip()
                break
        return cleaned

    def scrub_batch(self, texts: Sequence[str]) -> list[str]:
        rewritten = coerce_texts(texts)
        indices = nonblank_indices(rewritten)
        if not indices:
            return rewritten
        generations = self._generate([self._format_prompt(rewritten[i]) for i in indices])
        for index, generation in zip(indices, generations):
            rewritten[index] = self._clean_generation(generation.text) or rewritten[index]
        return rewritten


class PrivasisCleaner4bScrubber(PrivasisCleanerScrubber):
    """The 4B checkpoint of the same model card, under its own dot-free tag so both sizes can be scored side by side."""

    model_name = "nvidia/Privasis-Cleaner-4B"
    name = "privasis_cleaner_4b"
