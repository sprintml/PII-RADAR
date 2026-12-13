from __future__ import annotations

from collections.abc import Sequence
from types import MappingProxyType

from .base import coerce_texts, nonblank_indices
from .generative import GenerativeScrubber, strip_think

DEFAULT_PRIVASIS_CLEANER_MODEL = "nvidia/Privasis-Cleaner-0.6B"
MODEL_4B = "nvidia/Privasis-Cleaner-4B"

REMOVE_MODE = "remove"
REPLACE_MODE = "replace"
PRIVASIS_MODES: tuple[str, ...] = (REMOVE_MODE, REPLACE_MODE)

PII_CATEGORIES = (
    "names, addresses, emails, phone numbers, dates of birth, identification numbers, "
    "URLs, account numbers, and other private identifiers"
)
DEFAULT_SANITIZATION_INSTRUCTION = (
    f"Remove all personally identifiable information (PII) from the text, including {PII_CATEGORIES}. "
    "Preserve non-sensitive content and overall meaning."
)


REPLACE_SANITIZATION_INSTRUCTION = (
    f"Replace every piece of personally identifiable information (PII) in the text, including {PII_CATEGORIES}, "
    "with a different, realistic, fictitious value. Preserve non-sensitive content and overall meaning."
)
INSTRUCTION_BY_MODE = MappingProxyType(
    {
        REMOVE_MODE: DEFAULT_SANITIZATION_INSTRUCTION,
        REPLACE_MODE: REPLACE_SANITIZATION_INSTRUCTION,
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
    """Greedy rewrite of the whole document; blank inputs and empty completions pass through."""

    length_margin = 1.3
    min_generation_tokens = 128
    truncate_prompts = True
    trust_remote_code = True

    def __init__(
        self,
        model_name: str = DEFAULT_PRIVASIS_CLEANER_MODEL,
        device: str | None = None,
        instruction: str | None = None,
        max_model_len: int = 32768,
        max_tokens: int = 16384,
        gpu_memory_utilization: float = 0.85,
        dtype: str = "bfloat16",
        backend: str | None = None,
        mode: str = REMOVE_MODE,
    ) -> None:
        """`mode` selects the sanitization instruction; an explicit `instruction` overrides it."""
        if mode not in INSTRUCTION_BY_MODE:
            raise ValueError(f"mode must be one of {PRIVASIS_MODES}, got {mode!r}")
        self._mode = mode
        self._instruction = (
            instruction if instruction is not None else INSTRUCTION_BY_MODE[mode]
        )
        super().__init__(
            model_name,
            device=device,
            backend=backend,
            max_model_len=max_model_len,
            max_tokens=max_tokens,
            gpu_memory_utilization=gpu_memory_utilization,
            dtype=dtype,
        )

    @property
    def name(self) -> str:
        return "privasis_cleaner"

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def cache_key(self) -> str:
        base = super().cache_key
        return base if self._mode == REMOVE_MODE else f"{base}:{self._mode}"

    def _format_prompt(self, text: str) -> str:
        user_content = format_user_content(self._instruction, text)
        kwargs: dict[str, object] = {"add_generation_prompt": True, "tokenize": False}
        try:
            return self._tokenizer.apply_chat_template(
                [{"role": "user", "content": user_content}],
                enable_thinking=False,
                **kwargs,
            )
        except TypeError:
            return self._tokenizer.apply_chat_template(
                [{"role": "user", "content": user_content}], **kwargs
            )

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
        normalized = coerce_texts(texts)
        indices = nonblank_indices(normalized)
        if not indices:
            return list(normalized)
        generations = self._generate(
            [self._format_prompt(normalized[i]) for i in indices]
        )
        rewritten = list(normalized)
        for index, generation in zip(indices, generations):
            cleaned = self._clean_generation(generation.text)
            rewritten[index] = cleaned if cleaned else normalized[index]
        return rewritten


class PrivasisCleaner4bScrubber(PrivasisCleanerScrubber):
    """The 4B checkpoint of the same model card, under its own tag so both sizes can be scored side by side.

    The tag stays dot-free (`privasis_cleaner_4b`): every downstream parser recovers the scrubber from a file
    name with `rsplit(".", 1)`.
    """

    def __init__(self, model_name: str = MODEL_4B, **kwargs: object) -> None:
        super().__init__(model_name, **kwargs)  # type: ignore[arg-type]

    @property
    def name(self) -> str:
        return "privasis_cleaner_4b"
