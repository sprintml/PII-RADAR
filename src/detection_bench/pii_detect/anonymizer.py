"""Replacement-style anonymizer built on ``eternisai/Anonymizer-{0.6B,1.7B,4B}``.

The model answers with a ``replace_entities`` tool call of ``original -> replacement`` pairs that
this module applies to the text; no ``[MASKED_*]`` placeholders are emitted, so mask-based metrics
are undefined while the leak metric still works. The prompt contract is the model card's and must
not be simplified: the verbatim task instruction as system message, the tool schema handed to
``apply_chat_template`` and ``/no_think`` appended to the user turn. The card's sampling defaults
(temperature 0.3, top-p 0.9) are kept, made reproducible through a fixed seed."""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

from .base import coerce_texts, replacements_column, require_same_length
from .generative import Generation, GenerativeScrubber, strip_think

logger = logging.getLogger(__name__)

MODEL_0_6B = "eternisai/Anonymizer-0.6B"
MODEL_1_7B = "eternisai/Anonymizer-1.7B"
MODEL_4B = "eternisai/Anonymizer-4B"
# Registry / output-file tags; they must stay dot-free because downstream parsers split
# `<stem>.<scrubber>.jsonl` on the last dot.
NAME_BY_MODEL: Mapping[str, str] = MappingProxyType(
    {
        MODEL_0_6B: "anonymizer_0_6b",
        MODEL_1_7B: "anonymizer_1_7b",
        MODEL_4B: "anonymizer_4b",
    }
)

TOOL_NAME = "replace_entities"
NO_THINK_SUFFIX = "\n/no_think"

DEFAULT_TEMPERATURE = 0.3
DEFAULT_TOP_P = 0.9
DEFAULT_SEED = 0
# The card budgets 250 tokens for single-sentence queries; our ~4k-character documents need far more.
DEFAULT_MAX_TOKENS = 2048
DEFAULT_MAX_MODEL_LEN = 16384

STATUS_COLUMN = "anonymizer_status"
REPLACEMENTS_COLUMN = "anonymizer_replacements"
UNMATCHED_COLUMN = "anonymizer_unmatched"

# Verbatim from the model card; the model was trained against exactly this wording.
TASK_INSTRUCTION = """You are an anonymizer. Your task is to identify and replace personally identifiable information (PII) in the given text.
Replace PII entities with semantically equivalent alternatives that preserve the context needed for a good response.
If no PII is found or replacement is not needed, return an empty replacements list.

REPLACEMENT RULES:
• Personal names: Replace private or small-group individuals. Pick same culture + gender + era; keep surnames aligned across family members. DO NOT replace globally recognised public figures (heads of state, Nobel laureates, A-list entertainers, Fortune-500 CEOs, etc.).
• Companies / organisations: Replace private, niche, employer & partner orgs. Invent a fictitious org in the same industry & size tier; keep legal suffix. Keep major public companies (anonymity set ≥ 1,000,000).
• Projects / codenames / internal tools: Always replace with a neutral two-word alias of similar length.
• Locations: Replace street addresses, buildings, villages & towns < 100k pop with a same-level synthetic location inside the same state/country. Keep big cities (≥ 1M), states, provinces, countries, iconic landmarks.
• Dates & times: Replace birthdays, meeting invites, exact timestamps. Shift day/month by small amounts while KEEPING THE SAME YEAR to maintain temporal context. DO NOT shift public holidays or famous historic dates ("July 4 1776", "Christmas Day", "9/11/2001", etc.). Keep years, fiscal quarters, decade references unchanged.
• Identifiers: (emails, phone #s, IDs, URLs, account #s) Always replace with format-valid dummies; keep domain class (.com big-tech, .edu, .gov).
• Monetary values: Replace personal income, invoices, bids by × [0.8 – 1.25] to keep order-of-magnitude. Keep public list prices & market caps.
• Quotes / text snippets: If the quote contains PII, swap only the embedded tokens; keep the rest verbatim."""

# JSON text keeps the constant immutable; the chat template's `tojson` cannot serialise a MappingProxyType.
REPLACE_ENTITIES_TOOL_JSON = json.dumps(
    {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": "Replace PII entities with anonymized versions",
            "parameters": {
                "type": "object",
                "properties": {
                    "replacements": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "original": {"type": "string"},
                                "replacement": {"type": "string"},
                            },
                            "required": ["original", "replacement"],
                        },
                    }
                },
                "required": ["replacements"],
            },
        },
    }
)

# The card documents both spellings ("<|tool_call|> ... or <tool_call> in some versions").
_TOOL_CALL_TAGS: tuple[tuple[str, str], ...] = (
    ("<|tool_call|>", "</|tool_call|>"),
    ("<tool_call>", "</tool_call>"),
)

ReplacementPair = tuple[str, str]


class AnonymizerStatus(str, Enum):
    """Outcome of one document; written next to the scrubbed text so failure rates are measurable."""

    OK = "ok"
    NO_PII = "no_pii"
    # Pairs came back but every one maps a value onto itself, so the text is unchanged.
    IDENTITY_ONLY = "identity_only"
    NO_TOOL_CALL = "no_tool_call"
    BAD_JSON = "bad_json"
    TRUNCATED = "truncated"
    PROMPT_TOO_LONG = "prompt_too_long"


# Statuses under which the text is handed back unchanged; failing open lets the eval score the leaks honestly.
FAILED_STATUSES = frozenset(
    {
        AnonymizerStatus.NO_TOOL_CALL,
        AnonymizerStatus.BAD_JSON,
        AnonymizerStatus.PROMPT_TOO_LONG,
    }
)


@dataclass(frozen=True)
class AnonymizerResult:
    """Anonymized text plus the evidence needed to audit it."""

    text: str
    replacements: tuple[ReplacementPair, ...]
    status: AnonymizerStatus
    n_unmatched: int


def tool_spec() -> dict[str, object]:
    """Return a fresh copy of the ``replace_entities`` tool schema."""
    return json.loads(REPLACE_ENTITIES_TOOL_JSON)


def has_tool_call_tag(response: str) -> bool:
    """Whether the completion contains an opening tool-call tag of either spelling."""
    return any(open_tag in response for open_tag, _ in _TOOL_CALL_TAGS)


def parse_tool_call(response: str) -> list[ReplacementPair] | None:
    """Pairs from a completion, or None without a tag, valid JSON or the tool shape; a missing close tag is fine."""
    cleaned = strip_think(response)
    for open_tag, close_tag in _TOOL_CALL_TAGS:
        start = cleaned.find(open_tag)
        if start == -1:
            continue
        body = cleaned[start + len(open_tag) :]
        end = body.find(close_tag)
        payload = body if end == -1 else body[:end]
        return _pairs_from_payload(payload.strip())
    return None


def _pairs_from_payload(payload: str) -> list[ReplacementPair] | None:
    try:
        data = json.loads(payload)
    except ValueError:
        return None
    if not isinstance(data, dict) or data.get("name") != TOOL_NAME:
        return None
    arguments = data.get("arguments")
    if not isinstance(arguments, dict):
        return None
    replacements = arguments.get("replacements")
    if not isinstance(replacements, list):
        return None
    pairs: list[ReplacementPair] = []
    for item in replacements:
        if not isinstance(item, dict):
            return None
        original, replacement = item.get("original"), item.get("replacement")
        if not isinstance(original, str) or not isinstance(replacement, str):
            return None
        pairs.append((original, replacement))
    return pairs


def apply_replacements(text: str, pairs: Sequence[ReplacementPair]) -> tuple[str, int]:
    """Apply the pairs to ``text`` in one pass; return the new text and the unmatched-pair count.

    One alternation regex, longest original first, so there are no chained rewrites and a short
    original cannot clobber a longer one containing it. Duplicate originals keep their first
    replacement; empty and identity pairs are ignored.
    """
    replacement_by_original: dict[str, str] = {}
    for original, replacement in pairs:
        if (
            not original
            or original == replacement
            or original in replacement_by_original
        ):
            continue
        replacement_by_original[original] = replacement
    if not replacement_by_original:
        return text, 0

    alternation = "|".join(
        re.escape(original)
        for original in sorted(replacement_by_original, key=len, reverse=True)
    )
    matched: set[str] = set()

    def _substitute(match: re.Match[str]) -> str:
        matched.add(match.group(0))
        return replacement_by_original[match.group(0)]

    rewritten = re.compile(alternation).sub(_substitute, text)
    return rewritten, len(replacement_by_original) - len(matched)


def _name_for_model(model_name: str) -> str:
    if model_name in NAME_BY_MODEL:
        return NAME_BY_MODEL[model_name]
    slug = (
        re.sub(r"[^0-9a-zA-Z]+", "_", model_name.rsplit("/", 1)[-1]).strip("_").lower()
    )
    return f"anonymizer_{slug}"


class AnonymizerScrubber(GenerativeScrubber):
    """Anonymize text with an eternisai Anonymizer checkpoint."""

    length_margin = 1.0
    min_generation_tokens = 256

    def __init__(
        self,
        model_name: str = MODEL_1_7B,
        device: str | None = None,
        backend: str | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        seed: int = DEFAULT_SEED,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        max_model_len: int = DEFAULT_MAX_MODEL_LEN,
        gpu_memory_utilization: float = 0.85,
        dtype: str = "bfloat16",
    ) -> None:
        """Load the anonymizer; prompts over ``max_model_len - max_tokens`` are refused as ``PROMPT_TOO_LONG``."""
        self._name = _name_for_model(model_name)
        super().__init__(
            model_name,
            device=device,
            backend=backend,
            max_model_len=max_model_len,
            max_tokens=max_tokens,
            gpu_memory_utilization=gpu_memory_utilization,
            dtype=dtype,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )

    def _engine_kwargs(self) -> dict[str, object]:
        # Prefix caching makes the shared ~700-token system + tool prefix free after the first request.
        return {"seed": self._seed, "enable_prefix_caching": True}

    @property
    def name(self) -> str:
        return self._name

    @property
    def cache_key(self) -> str:
        return (
            f"{self.name}:{self._model_name}:{self._backend}"
            f":t{self._temperature}:p{self._top_p}:seed{self._seed}"
        )

    def _format_prompt(self, text: str) -> str:
        messages = [
            {"role": "system", "content": TASK_INSTRUCTION},
            {"role": "user", "content": text + NO_THINK_SUFFIX},
        ]
        return self._tokenizer.apply_chat_template(
            messages,
            tools=[tool_spec()],
            tokenize=False,
            add_generation_prompt=True,
        )

    def anonymize_batch(self, texts: Sequence[str]) -> list[AnonymizerResult]:
        """Anonymize each text, preserving order; blank texts are returned as ``NO_PII``."""
        normalized = coerce_texts(texts)
        results: list[AnonymizerResult | None] = [None] * len(normalized)
        prompts: list[str] = []
        prompt_indices: list[int] = []
        budget = self._prompt_token_budget()
        for index, text in enumerate(normalized):
            if not text.strip():
                results[index] = AnonymizerResult(text, (), AnonymizerStatus.NO_PII, 0)
                continue
            prompt = self._format_prompt(text)
            if self._count_tokens(prompt) > budget:
                results[index] = AnonymizerResult(
                    text, (), AnonymizerStatus.PROMPT_TOO_LONG, 0
                )
                continue
            prompts.append(prompt)
            prompt_indices.append(index)

        if prompts:
            generations = self._generate(prompts)
            require_same_length(
                self.name,
                len(generations),
                len(prompts),
                what="generations",
                per="prompts",
            )
            for index, generation in zip(prompt_indices, generations):
                results[index] = self._resolve(normalized[index], generation)

        finished = [result for result in results if result is not None]
        assert len(finished) == len(normalized)
        self._warn_on_failures(finished)
        return finished

    def _resolve(self, text: str, generation: Generation) -> AnonymizerResult:
        pairs = parse_tool_call(generation.text)
        if pairs is None:
            if generation.truncated:
                status = AnonymizerStatus.TRUNCATED
            elif has_tool_call_tag(generation.text):
                status = AnonymizerStatus.BAD_JSON
            else:
                status = AnonymizerStatus.NO_TOOL_CALL
            return AnonymizerResult(text, (), status, 0)
        rewritten, n_unmatched = apply_replacements(text, pairs)
        if generation.truncated:
            status = AnonymizerStatus.TRUNCATED
        elif not pairs:
            status = AnonymizerStatus.NO_PII
        elif rewritten == text:
            status = AnonymizerStatus.IDENTITY_ONLY
        else:
            status = AnonymizerStatus.OK
        return AnonymizerResult(rewritten, tuple(pairs), status, n_unmatched)

    def _warn_on_failures(self, results: Sequence[AnonymizerResult]) -> None:
        counts = Counter(result.status for result in results)
        failed = {
            status.value: counts[status]
            for status in counts
            if status in FAILED_STATUSES
        }
        truncated = counts[AnonymizerStatus.TRUNCATED]
        identity_only = counts[AnonymizerStatus.IDENTITY_ONLY]
        if failed or truncated or identity_only:
            logger.warning(
                "%s: %d/%d documents failed (%s), %d identity-only answers, %d truncated generations",
                self.name,
                sum(failed.values()),
                len(results),
                failed,
                identity_only,
                truncated,
            )

    def scrub_batch(self, texts: Sequence[str]) -> list[str]:
        return [result.text for result in self.anonymize_batch(texts)]

    def scrub_batch_detailed(
        self, texts: Sequence[str]
    ) -> tuple[list[str], Mapping[str, list[object]]]:
        results = self.anonymize_batch(texts)
        extra: dict[str, list[object]] = {
            STATUS_COLUMN: [result.status.value for result in results],
            REPLACEMENTS_COLUMN: replacements_column(
                [
                    [{"original": o, "replacement": r} for o, r in result.replacements]
                    for result in results
                ]
            ),
            UNMATCHED_COLUMN: [result.n_unmatched for result in results],
        }
        return [result.text for result in results], extra


class Anonymizer0p6bScrubber(AnonymizerScrubber):
    """``eternisai/Anonymizer-0.6B`` with the registry name ``anonymizer_0_6b``."""

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("model_name", MODEL_0_6B)
        super().__init__(**kwargs)  # type: ignore[arg-type]


class Anonymizer1p7bScrubber(AnonymizerScrubber):
    """``eternisai/Anonymizer-1.7B`` with the registry name ``anonymizer_1_7b``."""

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("model_name", MODEL_1_7B)
        super().__init__(**kwargs)  # type: ignore[arg-type]


class Anonymizer4bScrubber(AnonymizerScrubber):
    """``eternisai/Anonymizer-4B`` with the registry name ``anonymizer_4b``."""

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("model_name", MODEL_4B)
        super().__init__(**kwargs)  # type: ignore[arg-type]
