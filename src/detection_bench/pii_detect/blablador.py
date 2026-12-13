"""Scrubbers served by Helmholtz Blablador (FZ Jülich), an OpenAI-compatible chat API.

Two systems run through it: a zero-shot prompted instruct model (Qwen3.8-27B, the shared `prompted_llm` prompt and
masker contract) and ShinrAI PII 1.3, innovius' hosted anonymizer (surrogate text plus an audit footer, parsed
into an `llm_replacements` ledger). The key comes from ``BLABLADOR_API_KEY``.

Blablador limits requests per minute per model and user tier and answers an excess with 429 and an escalating
lockout (60 s, 120 s, up to an hour), so requests are paced below ``BLABLADOR_RPM`` and every 429 pauses all
threads and lowers the pace. Every successful answer is appended to a JSONL cache keyed by the served model and
the full request, so a killed job resumes without asking twice. Auth and gateway errors arrive as HTTP 200 with a
``text/plain`` body; only the invalid-key one is fatal, the others are retried.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import httpx

from ..common.paths import DATA_DIR
from .base import BaseScrubber, coerce_texts, require_same_length
from .prompted_llm import (
    ENTITIES_SCHEMA_JSON,
    GENERIC_ENTITIES_SCHEMA_JSON,
    GENERIC_PROMPT_VERSION,
    GENERIC_SYSTEM_PROMPT,
    MODEL_COLUMN,
    PACK_SEPARATOR,
    PROMPT_VERSION,
    REPLACEMENTS_COLUMN,
    SHINRAI_PACK_CHARS,
    STATUS_COLUMN,
    SYSTEM_PROMPT,
    LlmStatus,
    PromptedResult,
    ShinraiResult,
    ledger_json,
    pack_documents,
    parse_shinrai,
    resolve_completion,
    side_columns,
    split_shinrai_pack,
    unchanged_result,
)

logger = logging.getLogger(__name__)

API_KEY_ENV = "BLABLADOR_API_KEY"
BASE_URL_ENV = "BLABLADOR_BASE_URL"
RPM_ENV = "BLABLADOR_RPM"
CONCURRENCY_ENV = "BLABLADOR_CONCURRENCY"
CACHE_DIR_ENV = "BLABLADOR_CACHE_DIR"
# Jobs of one model under different API keys run at the same time; each appends to `<tag>.<suffix>.jsonl`.
CACHE_SUFFIX_ENV = "BLABLADOR_CACHE_SUFFIX"
DEFAULT_BASE_URL = "https://api.blablador.fz-juelich.de/v1"
DEFAULT_RPM = 60.0
DEFAULT_CONCURRENCY = 16
LLM_CACHE_DIR = DATA_DIR / "llm_cache"
REQUEST_TIMEOUT_S = 600.0
MAX_ATTEMPTS = 12
BACKOFF_BASE_S = 5.0
MAX_BACKOFF_S = 900.0
# Blablador's first lockout step; used when a 429 carries no Retry-After.
RATE_LIMIT_PAUSE_S = 60.0
RATE_LIMIT_SLOWDOWN = 0.8
MIN_RPM = 6.0
# A deterministic (temperature 0) empty answer will not change on retry; give up on it after this many.
MAX_EMPTY_ANSWERS = 3
INVALID_KEY_MARKER = "valid API key"

# `alias-qwen3.8-27b` (the bf16 JUWELS deployment) is held to ten requests a minute; `alias-code` serves the same
# Qwen3.8-27B as FP8 under the larger code-alias budget, and the JUWELS alias answered as `alias-code` anyway.
QWEN_ALIAS = "alias-code"
QWEN_ROOT_SUFFIX = "Qwen3.8-27B-FP8"
QWEN_NAME = "qwen38_27b"
QWEN_GENERIC_NAME = "qwen38_27b_generic"
QWEN_MAX_TOKENS = 8192
SHINRAI_ALIAS = "alias-anonymizer"
SHINRAI_OWNER = "innovius"
SHINRAI_NAME = "shinrai_pii"
SHINRAI_VERSION = "shinrai-v1"
SHINRAI_FOOTER_COLUMN = "llm_footer"
# How many documents shared the request that produced the row (1 for a lone or retried document).
SHINRAI_PACK_COLUMN = "llm_pack"


class BlabladorError(RuntimeError):
    """The API cannot serve this run (unknown model, re-pointed alias)."""


class BlabladorAuthError(BlabladorError):
    """The key is missing or rejected."""


class BlabladorUnavailableError(BlabladorError):
    """Too many requests failed for good; the run stops so a resubmission can resume from the cache."""


@dataclass(frozen=True)
class Completion:
    """One answer: its text, why decoding stopped and the model name the gateway reported."""

    content: str
    finish_reason: str
    model: str


@dataclass(frozen=True)
class ApiFailure:
    """A request the API refused for good (a 4xx other than 429) or kept failing; the row fails open."""

    status_code: int
    detail: str


class RateLimiter:
    """Even spacing between request starts for a requests-per-minute budget, with a shared pause after a 429."""

    def __init__(self, rpm: float, *, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        if rpm <= 0:
            raise ValueError(f"rpm must be positive, got {rpm}")
        self._rpm = rpm
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._next_slot = clock()
        self._paused_until = 0.0

    @property
    def rpm(self) -> float:
        return self._rpm

    def acquire(self) -> None:
        """Block until this caller's request may start."""
        with self._lock:
            now = self._clock()
            slot = max(now, self._next_slot, self._paused_until)
            self._next_slot = slot + 60.0 / self._rpm
        if slot > now:
            self._sleep(slot - now)

    def throttle(self, pause_s: float) -> None:
        """A 429: hold every request for `pause_s` and slow the pace for the rest of the run.

        The requests already in flight come back 429 too; only the first one of a pause lowers the pace.
        """
        with self._lock:
            now = self._clock()
            fresh = self._paused_until <= now
            self._paused_until = max(self._paused_until, now + pause_s)
            if fresh:
                self._rpm = max(MIN_RPM, self._rpm * RATE_LIMIT_SLOWDOWN)
            rpm = self._rpm
        if fresh:
            logger.warning("Blablador 429: pausing %.0f s, pace lowered to %.1f requests/min", pause_s, rpm)


class ResponseCache:
    """Append-only JSONL of successful answers, keyed by a request digest.

    Answers are read from `path` and from its `<stem>.<suffix>.jsonl` siblings (the files other jobs of the same
    model wrote, e.g. under another API key) but appended only to `path`, so concurrent jobs never share a file.
    """

    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._entries: dict[str, Completion] = {}
        if path is None:
            return
        stem = path.name.split(".", 1)[0]
        for source in sorted({path, *path.parent.glob(f"{stem}.*jsonl")}):
            if not source.exists():
                continue
            with source.open(encoding="utf-8") as handle:
                for line in handle:
                    try:
                        row = json.loads(line)
                        self._entries[row["key"]] = Completion(row["content"], row["finish_reason"], row["model"])
                    except (ValueError, KeyError, TypeError):
                        # A line cut by a killed job; its request is simply asked again.
                        continue
        logger.info("Blablador cache %s: %d answers", path, len(self._entries))

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: str) -> Completion | None:
        return self._entries.get(key)

    def put(self, key: str, completion: Completion) -> None:
        line = json.dumps(
            {"key": key, "model": completion.model, "finish_reason": completion.finish_reason,
             "content": completion.content},
            ensure_ascii=False,
        )
        with self._lock:
            self._entries[key] = completion
            if self._path is not None:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")


def _retry_after(response: httpx.Response) -> float | None:
    try:
        return float(response.headers["retry-after"])
    except (KeyError, ValueError):
        return None


class BlabladorClient:
    """Concurrent, paced, cached chat completions against one Blablador model."""

    def __init__(
        self,
        model: str,
        *,
        cache_path: Path | None,
        rpm: float | None = None,
        concurrency: int | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = REQUEST_TIMEOUT_S,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        key = api_key or os.environ.get(API_KEY_ENV)
        if not key:
            raise BlabladorAuthError(f"{API_KEY_ENV} is not set")
        self.model = model
        self.namespace = model
        self._concurrency = concurrency or int(os.environ.get(CONCURRENCY_ENV, DEFAULT_CONCURRENCY))
        self._sleep = sleep
        self._http = httpx.Client(
            base_url=base_url or os.environ.get(BASE_URL_ENV, DEFAULT_BASE_URL),
            headers={"Authorization": f"Bearer {key}"},
            timeout=timeout,
            transport=transport,
            limits=httpx.Limits(max_connections=self._concurrency + 4),
        )
        self._limiter = RateLimiter(rpm or float(os.environ.get(RPM_ENV, DEFAULT_RPM)), sleep=sleep)
        self._cache = ResponseCache(cache_path)
        self._pool = ThreadPoolExecutor(max_workers=self._concurrency, thread_name_prefix="blablador")

    @property
    def rpm(self) -> float:
        return self._limiter.rpm

    def model_entry(self) -> Mapping[str, object]:
        """This model's `/models` entry (`root` names the checkpoint behind an alias)."""
        response = self._http.get("/models")
        if "json" not in response.headers.get("content-type", ""):
            if INVALID_KEY_MARKER in response.text:
                raise BlabladorAuthError(f"Blablador rejected the key: {response.text[:200]!r}")
            raise BlabladorError(f"/models answered {response.status_code} {response.text[:200]!r}")
        response.raise_for_status()
        for entry in response.json().get("data", []):
            if entry.get("id") == self.model:
                return entry
        raise BlabladorError(f"Blablador does not list model {self.model!r}")

    def request_key(self, payload: Mapping[str, object]) -> str:
        """Digest of the request under this client's namespace (the served checkpoint and prompt version)."""
        blob = json.dumps({"namespace": self.namespace, "payload": payload}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def complete_many(self, payloads: Sequence[Mapping[str, object]]) -> list[Completion | ApiFailure]:
        """One answer per payload, in order; cached answers are not asked again."""
        keys = [self.request_key(payload) for payload in payloads]
        results: list[Completion | ApiFailure | None] = [self._cache.get(key) for key in keys]
        pending = [index for index, result in enumerate(results) if result is None]
        futures = {index: self._pool.submit(self._complete, payloads[index], keys[index]) for index in pending}
        for index, future in futures.items():
            results[index] = future.result()
        failures = sum(isinstance(result, ApiFailure) for result in results)
        if failures:
            logger.warning("Blablador %s: %d/%d requests failed for good", self.model, failures, len(payloads))
        return [result for result in results if result is not None]

    def _backoff(self, attempt: int, reason: str) -> None:
        delay = min(MAX_BACKOFF_S, BACKOFF_BASE_S * 2**attempt)
        logger.warning("Blablador %s: %s; retry %d in %.0f s", self.model, reason, attempt + 1, delay)
        self._sleep(delay)

    def _complete(self, payload: Mapping[str, object], key: str) -> Completion | ApiFailure:
        empty_answers = 0
        last_problem = "no attempt"
        for attempt in range(MAX_ATTEMPTS):
            self._limiter.acquire()
            try:
                response = self._http.post("/chat/completions", json=payload)
            except httpx.TransportError as error:
                last_problem = f"transport error {error!r}"
                self._backoff(attempt, last_problem)
                continue
            if response.status_code == 429:
                self._limiter.throttle(_retry_after(response) or RATE_LIMIT_PAUSE_S)
                last_problem = "429"
                continue
            if response.status_code >= 500:
                last_problem = f"HTTP {response.status_code} {response.text[:200]!r}"
                self._backoff(attempt, last_problem)
                continue
            if response.status_code >= 400:
                return ApiFailure(response.status_code, response.text[:500])
            if "json" not in response.headers.get("content-type", ""):
                if INVALID_KEY_MARKER in response.text:
                    raise BlabladorAuthError(f"Blablador rejected the key: {response.text[:200]!r}")
                last_problem = f"non-JSON answer {response.text[:200]!r}"
                self._backoff(attempt, last_problem)
                continue
            try:
                data = response.json()
                choice = data["choices"][0]
                content = (choice.get("message") or {}).get("content")
                finish_reason = str(choice.get("finish_reason") or "")
            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                last_problem = f"malformed answer {response.text[:200]!r}"
                self._backoff(attempt, last_problem)
                continue
            if not isinstance(content, str) or (not content.strip() and finish_reason != "length"):
                empty_answers += 1
                if empty_answers >= MAX_EMPTY_ANSWERS:
                    return Completion("", finish_reason, str(data.get("model", "")))
                last_problem = "empty answer"
                self._backoff(attempt, last_problem)
                continue
            completion = Completion(content, finish_reason, str(data.get("model", "")))
            self._cache.put(key, completion)
            return completion
        return ApiFailure(0, f"gave up after {MAX_ATTEMPTS} attempts: {last_problem}")

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        self._http.close()


def _cache_path(name: str, cache_dir: Path | None) -> Path:
    root = cache_dir or Path(os.environ.get(CACHE_DIR_ENV, LLM_CACHE_DIR))
    suffix = os.environ.get(CACHE_SUFFIX_ENV, "")
    return root / (f"{name}.{suffix}.jsonl" if suffix else f"{name}.jsonl")


class QwenBlabladorScrubber(BaseScrubber):
    """Zero-shot PII masking with Blablador's Qwen3.8-27B (registry name ``qwen38_27b``).

    The alias's checkpoint is checked against `/models` before the first request, and the run refuses to start if
    it was re-pointed; the gateway's reported model name is recorded per row (`llm_model`).
    """

    # The prompt variant: default registry name, system prompt, answer schema (JSON text) and the version that
    # namespaces the cached answers. The shared ones must stay byte-identical, or every cached answer is asked again.
    _DEFAULT_NAME = QWEN_NAME
    _SYSTEM_PROMPT = SYSTEM_PROMPT
    _SCHEMA_JSON = ENTITIES_SCHEMA_JSON
    _PROMPT_VERSION = PROMPT_VERSION

    def __init__(
        self,
        model: str = QWEN_ALIAS,
        *,
        name: str | None = None,
        expected_root_suffix: str = QWEN_ROOT_SUFFIX,
        max_tokens: int = QWEN_MAX_TOKENS,
        cache_dir: Path | None = None,
        client: BlabladorClient | None = None,
    ) -> None:
        self._name = name or self._DEFAULT_NAME
        self._max_tokens = max_tokens
        self._client = client or BlabladorClient(model, cache_path=_cache_path(self._name, cache_dir))
        root = str(self._client.model_entry().get("root") or "")
        if not root.endswith(expected_root_suffix):
            raise BlabladorError(f"{model!r} now serves {root!r}, not *{expected_root_suffix}; refusing to mix runs")
        self._root = root
        self._client.namespace = f"{root}|{self._PROMPT_VERSION}"
        logger.info("%s: %s -> %s at %.0f requests/min", name, model, root, self._client.rpm)

    @property
    def name(self) -> str:
        return self._name

    @property
    def cache_key(self) -> str:
        return f"{self.name}:{self._client.model}:{self._root}:{self._PROMPT_VERSION}"

    def _payload(self, text: str) -> dict[str, object]:
        return {
            "model": self._client.model,
            "messages": [{"role": "system", "content": self._SYSTEM_PROMPT}, {"role": "user", "content": text}],
            "temperature": 0,
            "max_tokens": self._max_tokens,
            # Without this the reasoning eats the budget and the answer comes back empty.
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "pii_entities", "schema": json.loads(self._SCHEMA_JSON)},
            },
        }

    def prompt_batch(self, texts: Sequence[str]) -> list[PromptedResult]:
        """Mask each text, preserving order; blank texts and refused requests come back unchanged."""
        normalized = coerce_texts(texts)
        indices = [index for index, text in enumerate(normalized) if text.strip()]
        answers = self._client.complete_many([self._payload(normalized[index]) for index in indices])
        require_same_length(self.name, len(answers), len(indices), what="answers")
        answer_by_index = dict(zip(indices, answers))
        results: list[PromptedResult] = []
        for index, text in enumerate(normalized):
            answer = answer_by_index.get(index)
            if answer is None:
                results.append(unchanged_result(text, LlmStatus.EMPTY, self._client.model))
            elif isinstance(answer, ApiFailure):
                results.append(unchanged_result(text, LlmStatus.API_ERROR, self._client.model))
            else:
                results.append(
                    resolve_completion(
                        text,
                        answer.content,
                        truncated=answer.finish_reason == "length",
                        model=answer.model or self._client.model,
                        detector_name=self.name,
                    )
                )
        return results

    def scrub_batch(self, texts: Sequence[str]) -> list[str]:
        return [result.text for result in self.prompt_batch(texts)]

    def scrub_batch_detailed(self, texts: Sequence[str]) -> tuple[list[str], Mapping[str, list[object]]]:
        results = self.prompt_batch(texts)
        return [result.text for result in results], side_columns(results)


class QwenGenericBlabladorScrubber(QwenBlabladorScrubber):
    """The prompt ablation (registry name ``qwen38_27b_generic``): Qwen3.8-27B on the generic PII prompt.

    Same alias, checkpoint check, decoding and answer format as ``qwen38_27b``; only the eval-aligned guideline (type
    list, definitions, exclusion rule) is gone and the type is free-form. Its answers have their own cache file.
    """

    _DEFAULT_NAME = QWEN_GENERIC_NAME
    _SYSTEM_PROMPT = GENERIC_SYSTEM_PROMPT
    _SCHEMA_JSON = GENERIC_ENTITIES_SCHEMA_JSON
    _PROMPT_VERSION = GENERIC_PROMPT_VERSION


class ShinraiScrubber(BaseScrubber):
    """ShinrAI PII 1.3 (innovius) through Blablador's ``alias-anonymizer`` (registry name ``shinrai_pii``).

    A rewriter: plain documents go in, the surrogate text comes out, and the audit footer becomes the
    `llm_replacements` ledger after a replay check against the body. Blablador allows this model ten requests a
    minute, so consecutive documents share a request up to `pack_chars` characters (`pack_documents`); a pack whose
    answer cannot be cut back into replayable per-document parts is asked again one document at a time. Within a
    pack one value gets one surrogate, as it would inside one long document.
    """

    def __init__(
        self,
        model: str = SHINRAI_ALIAS,
        *,
        name: str = SHINRAI_NAME,
        expected_owner: str = SHINRAI_OWNER,
        pack_chars: int = SHINRAI_PACK_CHARS,
        cache_dir: Path | None = None,
        client: BlabladorClient | None = None,
    ) -> None:
        self._name = name
        self._pack_chars = pack_chars
        self._client = client or BlabladorClient(model, cache_path=_cache_path(name, cache_dir))
        owner = str(self._client.model_entry().get("owned_by") or "")
        if owner != expected_owner:
            raise BlabladorError(f"{model!r} is now owned by {owner!r}, not {expected_owner!r}; refusing to mix runs")
        self._client.namespace = f"{model}|{owner}|{SHINRAI_VERSION}"
        logger.info("%s: %s (%s) at %.0f requests/min, packs of %d chars", name, model, owner, self._client.rpm,
                    pack_chars)

    @property
    def name(self) -> str:
        return self._name

    @property
    def cache_key(self) -> str:
        return f"{self.name}:{self._client.model}:{SHINRAI_VERSION}:pack{self._pack_chars}"

    def _payload(self, text: str) -> dict[str, object]:
        return {"model": self._client.model, "messages": [{"role": "user", "content": text}], "temperature": 0}

    def _failed(self, text: str) -> ShinraiResult:
        return ShinraiResult(text, LlmStatus.API_ERROR, (), (), self._client.model)

    def anonymize_batch(self, texts: Sequence[str]) -> tuple[list[ShinraiResult], list[int]]:
        """Each text's result and the size of the request it came from; blank texts come back unchanged."""
        normalized = coerce_texts(texts)
        indices = [index for index, text in enumerate(normalized) if text.strip()]
        packs = [
            tuple(indices[position] for position in pack)
            for pack in pack_documents([normalized[index] for index in indices], self._pack_chars)
        ]
        answers = self._client.complete_many(
            [self._payload(PACK_SEPARATOR.join(normalized[index] for index in pack)) for pack in packs]
        )
        require_same_length(self.name, len(answers), len(packs), what="answers", per="packs")
        result_by_index: dict[int, ShinraiResult] = {}
        pack_size_by_index: dict[int, int] = {}
        retry: list[int] = []
        for pack, answer in zip(packs, answers):
            if isinstance(answer, ApiFailure):
                if len(pack) == 1:
                    result_by_index[pack[0]] = self._failed(normalized[pack[0]])
                else:
                    retry.extend(pack)
                continue
            model = answer.model or self._client.model
            if len(pack) == 1:
                result_by_index[pack[0]] = parse_shinrai(normalized[pack[0]], answer.content, model)
            elif (split := split_shinrai_pack([normalized[index] for index in pack], answer.content, model)) is None:
                retry.extend(pack)
            else:
                result_by_index.update(zip(pack, split))
            pack_size_by_index.update(dict.fromkeys(pack, len(pack)))
        if retry:
            logger.info("%s: %d documents of unsplittable packs asked again one by one", self.name, len(retry))
            singles = self._client.complete_many([self._payload(normalized[index]) for index in retry])
            for index, answer in zip(retry, singles):
                result_by_index[index] = (
                    self._failed(normalized[index])
                    if isinstance(answer, ApiFailure)
                    else parse_shinrai(normalized[index], answer.content, answer.model or self._client.model)
                )
                pack_size_by_index[index] = 1
        results = [
            result_by_index.get(index, ShinraiResult(text, LlmStatus.EMPTY, (), (), self._client.model))
            for index, text in enumerate(normalized)
        ]
        return results, [pack_size_by_index.get(index, 0) for index in range(len(normalized))]

    def scrub_batch(self, texts: Sequence[str]) -> list[str]:
        results, _ = self.anonymize_batch(texts)
        return [result.text for result in results]

    def scrub_batch_detailed(self, texts: Sequence[str]) -> tuple[list[str], Mapping[str, list[object]]]:
        results, pack_sizes = self.anonymize_batch(texts)
        extra: dict[str, list[object]] = {
            STATUS_COLUMN: [result.status.value for result in results],
            REPLACEMENTS_COLUMN: [ledger_json(result.ledger) for result in results],
            SHINRAI_FOOTER_COLUMN: [
                json.dumps([entry.as_json() for entry in result.footer], ensure_ascii=False) for result in results
            ],
            SHINRAI_PACK_COLUMN: pack_sizes,
            MODEL_COLUMN: [result.model for result in results],
        }
        return [result.text for result in results], extra
