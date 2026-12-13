"""OpenPipe PII redactor wrapper: batched generation, a truncation-safe tag parser and a Faker ledger.

Upstream is patched at import time (`parse_tagged_string`) and per batch (`FakePIIGenerator`), both
through module globals that `apply_tags` resolves at call time.

Both OpenPipe checkpoints are 1B Llama fine-tunes that regenerate the whole document with tags inserted,
so a document costs two full rewrites. Upstream drives them through `transformers.generate`, where a 1B
model is bound by the per-step launch overhead rather than by the card, and the production jobs ran that
at batch 4: 3.5-4.6 s/doc on an A40. From `.venv-vllm` the same two checkpoints run as vLLM engines
(continuous batching, CUDA graphs, greedy), which is the backend the Privasis and Anonymizer rows already
use. The tag parsing, `apply_tags` rendering and Faker ledger are shared by both backends.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from types import MappingProxyType

import pii_redaction.redactor as _pii_redactor_module
from pii_redaction import PIIHandlingMode
from pii_redaction.faker_utils import FakePIIGenerator
from pii_redaction.redactor import PIIRedactor, apply_tags

from .base import LabelMappedDetector, PIIDetection, coerce_texts, replacements_column, require_same_length, resolve_device
from .generative import TRANSFORMERS_BACKEND, VLLM_BACKEND, _try_import_vllm

logger = logging.getLogger(__name__)

_OPEN_TAG_PATTERN = re.compile(r"<PII:(\w+)>")
_ANY_TAG_PATTERN = re.compile(r"<(/?)PII:(\w+)>")


def parse_tagged_string(tagged_str: str) -> tuple[str, list[tuple[int, int, str, str]]]:
    """Upstream's parser minus its IndexError when the output ends right after an unclosed ``<PII:type>``."""
    annotations: list[tuple[int, int, str, str]] = []
    clean_str = ""
    i = 0
    clean_index = 0
    while i < len(tagged_str):
        if tagged_str[i] == "<":
            m = _OPEN_TAG_PATTERN.match(tagged_str, i)
            if m:
                tag = m.group(1)
                annotation_start = clean_index
                i = m.end()
                closing_tag = f"</PII:{tag}>"
                closing_index = tagged_str.find(closing_tag, i)
                if closing_index == -1:
                    if i < len(tagged_str):
                        clean_str += tagged_str[i]
                        clean_index += 1
                        i += 1
                    continue
                annotated_text = tagged_str[i:closing_index]
                annotations.append(
                    (
                        annotation_start,
                        annotation_start + len(annotated_text),
                        tag,
                        annotated_text,
                    )
                )
                clean_str += annotated_text
                clean_index += len(annotated_text)
                i = closing_index + len(closing_tag)
            else:
                clean_str += tagged_str[i]
                clean_index += 1
                i += 1
        else:
            clean_str += tagged_str[i]
            clean_index += 1
            i += 1
    return clean_str, annotations


_pii_redactor_module.parse_tagged_string = parse_tagged_string

# What `PIIRedactor._model_call` generates per document; kept identical so batching cannot change truncation.
MAX_NEW_TOKENS = 1024

# vLLM engine settings. The two 1B engines share one card, so each may claim this fraction of its memory
# (2.5 GB of float16 weights, the rest KV cache at 32 KB per token). The longest benchmark document is
# ~20k characters, ~6k tokens, so the context leaves ample room for the prompt plus MAX_NEW_TOKENS. The
# checkpoints ship in float16 and upstream loads them as such (`dtype="auto"`); vLLM gets the same dtype.
VLLM_GPU_MEMORY_UTILIZATION = 0.4
VLLM_MAX_MODEL_LEN = 32768
VLLM_DTYPE = "float16"


# Faker indexes `self.memory[tag]` before its unsupported-category fallback, so an unknown tag raises KeyError.
FAKER_CATEGORIES = frozenset(FakePIIGenerator.get_supported_categories())
# Tags the general model emits for a category Faker supports under another spelling; unaliased ones are dropped.
REPLACE_TAG_ALIASES = MappingProxyType({"street": "street_address"})


def _apply_tag_aliases(tagged: str) -> str:
    """Rewrite alias tags in a model's output to the Faker category of the same meaning."""
    return _ANY_TAG_PATTERN.sub(
        lambda m: f"<{m.group(1)}PII:{REPLACE_TAG_ALIASES.get(m.group(2), m.group(2))}>",
        tagged,
    )


# Side column written next to `scrubbed_text` under REPLACE; dot-free like the anonymizer's.
REPLACEMENTS_COLUMN = "openpipe_replacements"


@dataclass(frozen=True)
class Replacement:
    """One surrogate substitution upstream applied: the OpenPipe tag, the value it replaced, the fake."""

    tag: str
    original: str
    replacement: str


# Buckets of the batch currently being recorded, one per document, or None outside a recording.
_replacement_sink: list[list[Replacement]] | None = None


class _RecordingFakePIIGenerator(FakePIIGenerator):
    """Upstream's Faker generator with a ledger of every (tag, original, fake) it hands out.

    `apply_tags` builds one generator per document, so one construction opens one bucket and the
    buckets line up with the texts of the batch.
    """

    def __init__(self, locale: str = "en_US") -> None:
        super().__init__(locale=locale)
        if _replacement_sink is None:
            raise RuntimeError("_RecordingFakePIIGenerator constructed outside _recording_replacements()")
        self._bucket: list[Replacement] = []
        _replacement_sink.append(self._bucket)

    def get_fake_value(self, category: str, original_value: str) -> str:
        fake_value = super().get_fake_value(category, original_value)
        self._bucket.append(Replacement(tag=category, original=original_value, replacement=fake_value))
        return fake_value


@contextmanager
def _recording_replacements() -> Iterator[list[list[Replacement]]]:
    """Swap the recording generator into upstream for one batch. Not thread-safe: the scrub runs single-threaded."""
    global _replacement_sink
    if _replacement_sink is not None:
        raise RuntimeError("nested _recording_replacements() is not supported")
    sink: list[list[Replacement]] = []
    _replacement_sink = sink
    upstream_generator = _pii_redactor_module.FakePIIGenerator
    _pii_redactor_module.FakePIIGenerator = _RecordingFakePIIGenerator
    try:
        yield sink
    finally:
        _pii_redactor_module.FakePIIGenerator = upstream_generator
        _replacement_sink = None


def _faker_safe_focus_tags(
    focus_tags: Sequence[Sequence[str] | None],
) -> list[list[str]]:
    """Narrow each model's tag allowlist to what Faker can surrogate; upstream's `None` means every tag."""
    return [
        sorted(
            FAKER_CATEGORIES if tags is None else FAKER_CATEGORIES.intersection(tags)
        )
        for tags in focus_tags
    ]


# OpenPipe emits lowercase types inside <PII:type>value</PII:type> tags.
DEFAULT_OPENPIPE_LABEL_MAPPING: dict[str, str] = {
    "AGE": "AGE",
    "CREDIT_CARD_INFO": "CREDIT_CARD",
    "NATIONALITY": "NATIONALITY",
    "DATE": "DATE_TIME",
    "DATE_OF_BIRTH": "DATE_TIME",
    "DOMAIN_NAME": "DOMAIN",
    "EMAIL_ADDRESS": "EMAIL_ADDRESS",
    "DEMOGRAPHIC_GROUP": "DEMOGRAPHIC",
    "GENDER": "GENDER",
    "PERSONAL_ID": "PERSONAL_ID",
    "OTHER_ID": "ID_NUMBER",
    "BANKING_NUMBER": "BANKING_NUMBER",
    "MEDICAL_CONDITION": "MEDICAL_CONDITION",
    "ORGANIZATION_NAME": "ORGANIZATION",
    "PERSON_NAME": "PERSON",
    "PHONE_NUMBER": "PHONE_NUMBER",
    "STREET_ADDRESS": "LOCATION",
    "PASSWORD": "PASSWORD",
    "SECURE_CREDENTIAL": "CREDENTIAL",
    "RELIGIOUS_AFFILIATION": "RELIGIOUS_AFFILIATION",
}


class OpenPipeDetector(LabelMappedDetector):
    """Detect PII spans with OpenPipe's local redactor (GPU when available)."""

    default_label_mapping = DEFAULT_OPENPIPE_LABEL_MAPPING
    # Blank documents stay in the padded batch: changing batch composition changes bf16 outputs.
    skips_blank = False

    def __init__(
        self,
        label_mapping: Mapping[str, str] | None = None,
        device: str | None = None,
        greedy: bool = True,
        mode: str = "tag",
        locale: str = "en_US",
        backend: str | None = None,
        gpu_memory_utilization: float = VLLM_GPU_MEMORY_UTILIZATION,
    ) -> None:
        """Load the OpenPipe redactor onto ``device``.

        `greedy` turns off the sampling both checkpoints ship with, making runs reproducible. `mode`
        is `tag` (this wrapper's `[MASKED_*]` masking) or `redact` / `replace` (upstream's own
        rewritten text); `locale` is Faker's and only matters under `replace`. `backend` is
        `transformers` (upstream's models, one padded `generate` per batch) or `vllm` (two engines on
        the card); None picks vLLM when it is importable and the device is CUDA. The vLLM path is
        greedy only.
        """
        self._device = resolve_device(device)
        self._init_labels(label_mapping)
        self._greedy = greedy
        self._mode = PIIHandlingMode(mode)
        self._locale = locale
        self._configured_models: set[int] = set()
        self._dropped_replace_tags: set[str] = set()
        self._redactor = PIIRedactor(device=self._device)
        self._backend = self._select_backend(backend)
        self._engines: list[object] = []
        self._sampling: object | None = None
        if self._backend == VLLM_BACKEND:
            if not greedy:
                raise ValueError("OpenPipe on vLLM is greedy only; pass greedy=True or backend='transformers'")
            self._init_vllm(gpu_memory_utilization)

    def _select_backend(self, backend: str | None) -> str:
        if backend is not None:
            if backend not in (TRANSFORMERS_BACKEND, VLLM_BACKEND):
                raise ValueError(f"backend must be {TRANSFORMERS_BACKEND!r} or {VLLM_BACKEND!r}, got {backend!r}")
            if backend == VLLM_BACKEND and _try_import_vllm() is None:
                raise ImportError("backend='vllm' requested but vLLM is not importable")
            return backend
        if not self._device.startswith("cuda") or _try_import_vllm() is None:
            return TRANSFORMERS_BACKEND
        return VLLM_BACKEND

    def _init_vllm(self, gpu_memory_utilization: float) -> None:
        """One engine per checkpoint, both resident on the card, sharing its memory by `gpu_memory_utilization`."""
        imported = _try_import_vllm()
        assert imported is not None
        llm_cls, sampling_cls = imported
        # CUDA is already initialised in this process (`resolve_device`), so a forked EngineCore would die.
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        self._engines = [
            llm_cls(
                model=model_path,
                dtype=VLLM_DTYPE,
                max_model_len=VLLM_MAX_MODEL_LEN,
                gpu_memory_utilization=gpu_memory_utilization,
            )
            for model_path in self._redactor.model_paths
        ]
        # temperature 0 is vLLM's greedy decoding; the checkpoints' eos ids come from their generation config.
        self._sampling = sampling_cls(temperature=0.0, max_tokens=MAX_NEW_TOKENS)

    @property
    def backend(self) -> str:
        return self._backend

    def _prepare_model(self, index: int) -> None:
        """Load model `index` if needed and pin its decoding strategy, once per model."""
        self._redactor._initialize_model(index)
        if not self._greedy or index in self._configured_models:
            return
        generation_config = self._redactor.models[index].generation_config
        generation_config.do_sample = False
        # transformers warns when a sampling-only knob is set while do_sample is False.
        generation_config.temperature = None
        generation_config.top_p = None
        self._configured_models.add(index)

    @property
    def name(self) -> str:
        return "openpipe"

    @property
    def cache_key(self) -> str:
        """Distinguish the upstream handling modes and the backend; transformers `tag` keeps the historical key."""
        key = self.name if self._mode is PIIHandlingMode.TAG else f"{self.name}_{self._mode.value}"
        return key if self._backend == TRANSFORMERS_BACKEND else f"{key}:{self._backend}"

    def _detect_nonblank(self, texts: Sequence[str]) -> list[list[PIIDetection]]:
        tagged_documents = self._tag_documents(texts, PIIHandlingMode.TAG)
        return [
            self._detections_from_tagged(original, tagged)
            for original, tagged in zip(texts, tagged_documents)
        ]

    def scrub_batch(self, texts: Sequence[str]) -> list[str]:
        """Mask spans under `tag`; REDACT and REPLACE outputs carry no tags, so upstream's rewrite is returned as is."""
        if self._mode is PIIHandlingMode.TAG:
            return super().scrub_batch(texts)
        if not texts:
            return []
        return self._tag_documents(coerce_texts(texts), self._mode)

    def scrub_batch_detailed(self, texts: Sequence[str]) -> tuple[list[str], Mapping[str, list[object]]]:
        """Scrub, and under REPLACE also expose the surrogate ledger as a side column.

        Each `openpipe_replacements` cell is a JSON list of `{"original", "replacement", "tag",
        "pii_type"}` with `tag` post-alias and `pii_type` label-mapped; spans the Faker-safe filter
        dropped are absent. TAG and REDACT add no columns.
        """
        if self._mode is not PIIHandlingMode.REPLACE:
            return self.scrub_batch(texts), {}
        if not texts:
            return [], {REPLACEMENTS_COLUMN: []}
        scrubbed, replacements = self._tag_documents_with_replacements(coerce_texts(texts), self._mode)
        return scrubbed, {REPLACEMENTS_COLUMN: replacements_column(map(self._ledger, replacements))}

    def _ledger(self, replacements: Sequence[Replacement]) -> list[dict[str, str]]:
        return [
            {
                "original": replacement.original,
                "replacement": replacement.replacement,
                "tag": replacement.tag,
                "pii_type": self._label(replacement.tag),
            }
            for replacement in replacements
        ]

    def _tag_documents(self, texts: Sequence[str], mode: PIIHandlingMode) -> list[str]:
        """Tag a batch and return only the rendered documents; see `_tag_documents_with_replacements`."""
        return self._tag_documents_with_replacements(texts, mode)[0]

    def _tag_documents_with_replacements(
        self, texts: Sequence[str], mode: PIIHandlingMode
    ) -> tuple[list[str], list[list[Replacement]]]:
        """Tag a batch with one padded generation per model, falling back to upstream's per-document loop.

        Under REPLACE the tags are aliased and filtered to what Faker supports; TAG and REDACT keep
        upstream's unfiltered tag set and return empty ledgers.
        """
        if mode is not PIIHandlingMode.REPLACE:
            return self._render_documents(texts, mode), [[] for _ in texts]
        with _recording_replacements() as buckets:
            rendered = self._render_documents(texts, mode)
        # Buckets are matched to texts by position; upstream builds exactly one generator per document.
        require_same_length(self.name, len(buckets), len(texts), what="replacement ledgers")
        return rendered, buckets

    def _render_documents(self, texts: Sequence[str], mode: PIIHandlingMode) -> list[str]:
        """Generate for the batch and render every document through upstream's `apply_tags`."""
        replacing = mode is PIIHandlingMode.REPLACE
        upstream_focus_tags = self._redactor.focus_tags
        focus_tags = (
            _faker_safe_focus_tags(upstream_focus_tags)
            if replacing
            else upstream_focus_tags
        )
        outputs_by_model = self._generate_batched(texts)
        if outputs_by_model is not None:
            if replacing:
                outputs_by_model = [
                    [_apply_tag_aliases(output) for output in outputs]
                    for outputs in outputs_by_model
                ]
                self._warn_dropped_tags(
                    outputs_by_model, upstream_focus_tags, focus_tags
                )
            return [
                apply_tags(
                    text,
                    [outputs[i] for outputs in outputs_by_model],
                    focus_tags,
                    mode=mode,
                    locale=self._locale,
                )
                for i, text in enumerate(texts)
            ]
        # The fallback paths read the allowlist off the redactor, so they inherit the filter but not the aliasing.
        self._redactor.focus_tags = focus_tags
        try:
            if hasattr(self._redactor, "tag_pii_in_documents"):
                # The redactor loads models lazily inside its own loop, so pin decoding first.
                for index in range(len(getattr(self._redactor, "model_paths", ()))):
                    self._prepare_model(index)
                return self._redactor.tag_pii_in_documents(
                    texts, mode=mode, locale=self._locale
                )
            from pii_redaction import tag_pii_in_documents

            return tag_pii_in_documents(
                texts, mode=mode, locale=self._locale, device=self._device
            )
        finally:
            self._redactor.focus_tags = upstream_focus_tags

    def _warn_dropped_tags(
        self,
        outputs_by_model: Sequence[Sequence[str]],
        upstream_focus_tags: Sequence[Sequence[str] | None],
        focus_tags: Sequence[Sequence[str]],
    ) -> None:
        """Warn once per tag the Faker guard drops but upstream would keep; such spans keep their original value."""
        for outputs, upstream, allowed in zip(
            outputs_by_model, upstream_focus_tags, focus_tags
        ):
            allowed_tags = set(allowed)
            for tagged in outputs:
                for tag in _OPEN_TAG_PATTERN.findall(tagged):
                    if tag in allowed_tags or tag in self._dropped_replace_tags:
                        continue
                    if upstream is not None and tag not in upstream:
                        continue
                    self._dropped_replace_tags.add(tag)
                    logger.warning(
                        "OpenPipe emitted tag '%s', which Faker cannot surrogate; its spans are "
                        "left unreplaced. Add it to REPLACE_TAG_ALIASES if it names a supported "
                        "category.",
                        tag,
                    )

    def _generate_batched(self, texts: Sequence[str]) -> list[list[str]] | None:
        """Raw decoded outputs indexed ``[model_index][text_index]``, or None if the redactor's internals differ."""
        if self._backend == VLLM_BACKEND:
            return self._generate_vllm(texts)
        return self._generate_transformers(texts)

    def _generate_vllm(self, texts: Sequence[str]) -> list[list[str]]:
        """The same chat-templated prompts as the transformers path, decoded greedily by each engine in turn."""
        outputs_by_model: list[list[str]] = []
        for llm in self._engines:
            tokenizer = llm.get_tokenizer()
            # The rendered template already carries `<|begin_of_text|>`, so tokenise without special tokens --
            # exactly what `apply_chat_template(tokenize=True)` does -- and hand vLLM the ids, not the string.
            rendered = tokenizer.apply_chat_template(
                [[{"role": "user", "content": text}] for text in texts],
                add_generation_prompt=True,
                tokenize=False,
            )
            prompts = [
                {"prompt_token_ids": tokenizer(prompt, add_special_tokens=False)["input_ids"]} for prompt in rendered
            ]
            results = llm.generate(prompts, self._sampling, use_tqdm=False)
            outputs_by_model.append([result.outputs[0].text if result.outputs else "" for result in results])
        return outputs_by_model

    def _generate_transformers(self, texts: Sequence[str]) -> list[list[str]] | None:
        redactor = self._redactor
        needed = (
            "_initialize_model",
            "models",
            "tokenizers",
            "model_paths",
            "focus_tags",
        )
        if not all(hasattr(redactor, attribute) for attribute in needed):
            return None

        import torch

        outputs_by_model: list[list[str]] = []
        for index in range(len(redactor.model_paths)):
            self._prepare_model(index)
            model, tokenizer = redactor.models[index], redactor.tokenizers[index]
            tokenizer.padding_side = "left"
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            encoded = tokenizer.apply_chat_template(
                [[{"role": "user", "content": text}] for text in texts],
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                padding=True,
            )
            input_ids = encoded["input_ids"].to(model.device)
            attention_mask = encoded["attention_mask"].to(model.device)
            with torch.no_grad():
                generated = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=MAX_NEW_TOKENS,
                    pad_token_id=tokenizer.eos_token_id,
                )
            # Left padding makes every sequence's continuation start at the same column.
            prompt_length = input_ids.size(1)
            outputs_by_model.append(
                [
                    tokenizer.decode(row[prompt_length:], skip_special_tokens=True)
                    for row in generated
                ]
            )

        return outputs_by_model

    def _detections_from_tagged(self, original: str, tagged: str) -> list[PIIDetection]:
        """Convert OpenPipe XML tags into character spans on the original text."""
        if not original or not tagged:
            return []
        clean_str, annotations = parse_tagged_string(tagged)
        detections: list[PIIDetection] = []
        search_from = 0
        use_clean_offsets = clean_str == original
        for start, end, tag, annotated_text in annotations:
            mapped = self._label(tag.replace(" ", "_"))
            if use_clean_offsets:
                span_start, span_end = start, end
            else:
                found = original.find(annotated_text, search_from)
                if found == -1:
                    found = original.lower().find(annotated_text.lower(), search_from)
                if found == -1:
                    continue
                span_start, span_end = found, found + len(annotated_text)
                search_from = span_end
            if span_end <= span_start:
                continue
            detections.append(
                PIIDetection(
                    pii_type=mapped,
                    value=original[span_start:span_end],
                    start=span_start,
                    end=span_end,
                    score=1.0,
                    detector_name=self.name,
                )
            )
        return detections
