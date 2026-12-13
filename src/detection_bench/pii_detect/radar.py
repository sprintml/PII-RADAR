"""PII-RADAR wrapper: a bidirectional Qwen3 editor whose copy gate finds one person's PII, run in one of two modes.

PII-RADAR (SprintML) copies every token its gate judges non-PII (``P(copy) >= copy_thr``) and flags the rest. Every
document is conditioned on a target profile drawn from the model's DDIM prior, as in this repository's
``src/radar/hub/demo.py``. What happens to a flagged span depends on the mode:

- ``radar`` (default): the CTC head decodes a replacement, so the surrogate is a fresh synthetic person rather
  than a masked slot. The model's decoded text is the output as-is and the per-document ``(original span ->
  replacement)`` pairs land in the ``radar_replacements`` ledger, same entry shape as ``anonymizer_replacements``.
  Default export ``outputs/hub/PII-RADAR`` (the default revision of ``src.radar.hub.releases``); outputs tagged
  ``radar``.
- ``redact``: the flagged spans are masked with ``[MASKED_PII]`` (the gate names no PII class) and no ledger is
  written, so the output reads as a plain masker to the evaluation. Default export ``outputs/hub/PII-RADAR-detection``,
  the gate-only checkpoint (``lambda_token=0``) whose CTC head was never trained: its decoded text is degenerate
  (``Contact0 at0``), so only ``copy_mask`` is read from it. Outputs are written under the dot-free
  ``radar_redact`` tag.

Both PII-RADAR releases run through this wrapper: ``outputs/hub/PII-RADAR`` samples the surrogate identity from its
DDIM prior, the text-conditioned ``outputs/hub/PII-RADAR-Text`` (``--model``, tag ``radar_text``) draws it from the
10.67M-profile pool it was trained on and hands the profile back as text, which lands in the ``radar_profiles``
ledger column. The pool is read from ``config.profile_pool_path`` at sampling time, so that directory must be
readable on this host. ``profile_pool`` (``run_scrub --radar-profile-pool``) samples from another pool cache
instead, one stating exactly the export's ``profile_fields``. The ``benchmaxx`` exports need it: they record the
21-field v1 pool, while every training prefix stated their 27 fields. The 27-field benchmaxx profile-pool cache,
passed with ``--radar-profile-pool``, is built row for row in step with the v1 one, so a run keeps each document's
sampled person and only adds the six fields.

Both modes also record the gate itself: ``radar_copy_probabilities`` holds each document's P(copy) per token (sparse,
see ``STORED_COPY_PROBABILITY_CEILING``), so any other ``copy_thr`` can be re-applied to the gate after the run
without the model (``benchmarks.copy_thresholds``). Only the gate is re-applied that way: the CTC rewrite of a
span depends on where the gate cut it, so the decoded text and the ledger stay at the run's threshold.

The weights are not on the Hub: ``model_dir`` must be a local export written by ``src.radar.hub.export``, which
writes revision ``<name>`` of ``src.radar.hub.releases`` to ``outputs/hub/PII-RADAR-<name>`` (the default revision
to ``outputs/hub/PII-RADAR``) under this repository's root. ``RADAR_MODEL_DIR`` overrides the per-mode default; a
bare registered revision name resolves to the directory that revision exports to, and a relative path that is not
a directory from the working directory is looked up under the repository root (the short ``hub/...`` spelling under
``outputs/hub``), so the demo's spelling works from any working directory. The export's ``config.json`` records
which training run it was serialised from (``source_checkpoints``), and that lineage, not the directory name, tags
the cache key: two exports written to the same ``outputs/hub/PII-RADAR`` path from different checkpoints (the 09-11
``radar_cheaper_ctc`` baseline, then ``radar_ignore``, now ``radar_new_addr``) must not share telemetry rows. An
export of several checkpoints of one run (revision ``radar_ckpts``: ``config.checkpoints``, one
``checkpoints/<name>.safetensors`` each over the stock decoder) loads the one ``checkpoint`` names
(``run_scrub --checkpoint``), its last by default, and the lineage then names that checkpoint too.

``quantization`` (``run_scrub --radar-quantization``, ``int8`` or ``nf4``) quantizes the export's frozen decoder on
load for GPUs its bf16 weights do not fit (the Qwen3-4B export needs 7.8 GiB in bf16, 4.4 in int8, 2.8 in nf4); see
``radar_quantization``. It changes the gate at a few tokens per 10k, so the cache key names it and such a run gets
its own tag (``radar_qwen3_4b_full_int8``).
"""

from __future__ import annotations

import json
import logging
import os
import sys
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType

import torch

from src.radar.hub.releases import EXPORTS, RELEASES, resolve

from ..common.paths import REPO_ROOT
from .base import (
    PLACEHOLDER_FORMAT,
    BaseScrubber,
    PIIDetection,
    coerce_texts,
    nonblank_indices,
    replacements_column,
    require_same_length,
    resolve_device,
)
from .radar_packing import use_packed_batches
from .radar_profile_filter import (
    POOL_MANIFEST,
    PROFILE_FILTERS,
    FilteredProfilePool,
    load_allowed,
)
from .radar_quantization import QUANTIZATIONS, quantize_decoder

logger = logging.getLogger(__name__)

RADAR_MODE = "radar"
REDACT_MODE = "redact"
RADAR_MODES: tuple[str, ...] = (RADAR_MODE, REDACT_MODE)

MODEL_DIR_ENV = "RADAR_MODEL_DIR"
# Where `src.radar.hub.export` writes its exports (`outputs/hub`), under this repository's root. On this host each
# entry is a symlink onto the shared export disk, so a re-export is picked up on the next run without any change
# here. The lineage in each export's config.json keeps the cache keys apart.
RADAR_HUB = REPO_ROOT / EXPORTS
# The full editor for `radar` (the default revision of `src.radar.hub.releases`, `outputs/hub/PII-RADAR`); the
# gate-only export for `redact`. Both are written by `src.radar.hub.export`.
DEFAULT_MODEL_DIR_BY_MODE: Mapping[str, str] = MappingProxyType(
    {
        RADAR_MODE: str(REPO_ROOT / resolve().directory),
        REDACT_MODE: str(RADAR_HUB / "PII-RADAR-detection"),
    }
)
DEFAULT_MODEL_DIR = DEFAULT_MODEL_DIR_BY_MODE[RADAR_MODE]
REPLACEMENTS_COLUMN = "radar_replacements"
# The identity each document was conditioned on, as a JSON list of `key:value; key:value` strings, one per piece a
# long document was cut into. Only the text-conditioned export knows its sampled profile as text; the DDIM prior
# hands back none, and then the column is left out entirely.
PROFILES_COLUMN = "radar_profiles"
# The gate's P(copy) per token, kept sparse: a JSON list of `[start, end, p]` triples in document character
# coordinates (the piece offset already added) for the tokens under `STORED_COPY_PROBABILITY_CEILING` only. A token
# absent from the column is copied at every threshold up to the ceiling, which is what makes a post-hoc sweep of
# `copy_thr` exact over [0, ceiling] while the column stays a small fraction of the dense gate.
COPY_PROBABILITIES_COLUMN = "radar_copy_probabilities"
STORED_COPY_PROBABILITY_CEILING = 0.999
COPY_PROBABILITY_DECIMALS = 4
# The gate is untyped, so every redacted span carries the same class-free label.
REDACT_LABEL = "PII"
REDACT_PLACEHOLDER = PLACEHOLDER_FORMAT.format(pii_type=REDACT_LABEL)
DEFAULT_SEED = 0
# Documents longer than this many Qwen3 tokens are regenerated in consecutive pieces cut at whitespace. The
# decoder sees one position per token plus the profile prefix, so the model's own limit of 40 960 positions is far
# off; the cap bounds the attention memory of one padded batch instead. ``upsample_factor`` multiplies frames only
# in the CTC head, over the flagged tokens of a batch (10 in the 09-17 PII-RADAR-Text export, 2 in the earlier ones).
DEFAULT_MAX_DOCUMENT_TOKENS = 8192
# How far back from a token cut the whitespace search may go before cutting mid-run anyway.
CUT_LOOKBACK_CHARS = 256
# One piece's gate: token `(start, end)` offsets, whether the gate flagged each token, and its P(copy).
GateRow = tuple[list[tuple[int, int]], list[bool], list[float]]


def locate_export(path: str, root: str | Path = REPO_ROOT) -> str:
    """``path`` as given, unless it names an export of this repository that is not a directory from the cwd.

    A bare revision name of ``src.radar.hub.releases`` (``pii_radar``, ``radar_ckpts``) is the directory that
    revision exports to. Any other relative path is looked up under the repository ``root``: as given
    (``outputs/hub/PII-RADAR``, the demo's spelling) and, for the short ``hub/...`` spelling, under the exporter's
    ``outputs/hub``. An existing local directory of the same name is never touched, and a path found nowhere is
    returned as given.
    """
    if os.path.isabs(path) or os.path.isdir(path):
        return path
    root = Path(root)
    if path in RELEASES:
        return str(root / resolve(path).directory)
    relative = Path(path)
    candidates = [root / relative]
    if relative.parts[:1] == (EXPORTS.name,):
        candidates.append(root / EXPORTS.parent / relative)
    for candidate in candidates:
        if candidate.is_dir():
            return str(candidate)
    return path


def resolve_model_dir(model_dir: str | None, *, mode: str = RADAR_MODE) -> str:
    """Explicit argument, then ``RADAR_MODEL_DIR``, then the mode's default export."""
    if mode not in DEFAULT_MODEL_DIR_BY_MODE:
        raise ValueError(f"mode must be one of {RADAR_MODES}, got {mode!r}")
    chosen = model_dir or os.environ.get(MODEL_DIR_ENV) or DEFAULT_MODEL_DIR_BY_MODE[mode]
    return locate_export(chosen)


EXPORT_CONFIG_FILE = "config.json"
SOURCE_CHECKPOINTS_KEY = "source_checkpoints"
# An export of several checkpoints of one run (`config.checkpoints`, e.g. revision `radar_ckpts`) records the source
# pair of each one under `source_checkpoints.checkpoints.<name>` and loads `default_checkpoint` unless told otherwise.
PER_CHECKPOINT_SOURCES_KEY = "checkpoints"
DEFAULT_CHECKPOINT_KEY = "default_checkpoint"
SHA_PREFIX_CHARS = 8


def export_lineage(model_dir: str, checkpoint: str | None = None) -> str:
    """Tag for the training run behind an export: ``<run name>-<sha256 prefix>`` of its PII-RADAR checkpoint.

    The exporter writes ``source_checkpoints.radar_checkpoint`` (a path whose parent directory is the run name)
    and ``radar_sha256`` into ``config.json``. An export of several checkpoints records that pair per checkpoint
    instead (``.../<run>/<checkpoint>/model.pth``); its tag names the run and the checkpoint loaded, ``checkpoint``
    or else the config's ``default_checkpoint``, as ``<run name>@<checkpoint>-<sha256 prefix>``, so the checkpoints
    of one export never share a key. An export without that block (or without a readable config) falls back to the
    directory's basename, which is all the key carried before.
    """
    basename = os.path.basename(model_dir.rstrip("/"))
    try:
        with open(os.path.join(model_dir, EXPORT_CONFIG_FILE), encoding="utf-8") as handle:
            config = json.load(handle)
    except (OSError, ValueError):
        return basename
    sources = config.get(SOURCE_CHECKPOINTS_KEY) or {}
    per_checkpoint = sources.get(PER_CHECKPOINT_SOURCES_KEY) or {}
    name = checkpoint or config.get(DEFAULT_CHECKPOINT_KEY)
    if name in per_checkpoint:
        source = per_checkpoint[name].get("radar_checkpoint")
        digest = per_checkpoint[name].get("radar_sha256")
        if not source or not digest:
            return basename
        run_name = os.path.basename(os.path.dirname(os.path.dirname(source.rstrip("/")))) or basename
        return f"{run_name}@{name}-{digest[:SHA_PREFIX_CHARS]}"
    source = sources.get("radar_checkpoint")
    digest = sources.get("radar_sha256")
    if not source or not digest:
        return basename
    run_name = os.path.basename(os.path.dirname(source.rstrip("/"))) or basename
    return f"{run_name}-{digest[:SHA_PREFIX_CHARS]}"


def pool_profile_keys(pool_root: str) -> tuple[str, ...] | None:
    """The fields a profile pool cache renders, in order, from its root manifest; None when it records none."""
    try:
        with open(os.path.join(pool_root, POOL_MANIFEST), encoding="utf-8") as handle:
            keys = json.load(handle).get("profile_keys")
    except (OSError, ValueError):
        return None
    return tuple(keys) if keys else None


def profiles_column(profiles: Sequence[Sequence[str]]) -> list[str]:
    """One JSON string per document, as `replacements_column` does it: a flat Arrow schema across every row."""
    return [json.dumps(list(document_profiles), ensure_ascii=False) for document_profiles in profiles]


def sparse_gate(
    offsets: Sequence[tuple[int, int]],
    copy_probabilities: Sequence[float],
    *,
    piece_start: int = 0,
    ceiling: float = STORED_COPY_PROBABILITY_CEILING,
    decimals: int = COPY_PROBABILITY_DECIMALS,
) -> list[list[float]]:
    """``[start, end, P(copy)]`` for every token under ``ceiling``, shifted by ``piece_start`` into document coordinates.

    ``offsets`` and ``copy_probabilities`` are parallel over the tokens of one piece. The probability is rounded to
    ``decimals`` places, so re-applying a threshold to the stored value can disagree with the model's own gate at
    that threshold only for a token within half a unit of the last stored place of it.
    """
    require_same_length("sparse_gate", len(copy_probabilities), len(offsets), what="copy probabilities", per="tokens")
    return [
        [piece_start + start, piece_start + end, round(float(probability), decimals)]
        for (start, end), probability in zip(offsets, copy_probabilities)
        if probability < ceiling
    ]


def gate_column(gates: Sequence[Sequence[Sequence[float]]]) -> list[str]:
    """One JSON string per document of its `sparse_gate` triples; a string keeps the Arrow schema flat across rows."""
    return [json.dumps([list(triple) for triple in gate]) for gate in gates]


def copy_threshold(score_threshold: float | None) -> float | None:
    """`--score-threshold` is the minimum edit confidence; PII-RADAR edits where ``P(copy) < copy_thr``, so the two are
    complements. None keeps the model's own ``copy_thr`` (0.5, where both readings coincide)."""
    if score_threshold is None:
        return None
    if not 0.0 <= score_threshold <= 1.0:
        raise ValueError(f"score_threshold must lie in [0, 1], got {score_threshold}")
    return 1.0 - score_threshold


def piece_bounds(
    text: str, token_starts: Sequence[int], max_tokens: int, lookback: int = CUT_LOOKBACK_CHARS
) -> list[tuple[int, int]]:
    """Character ``[start, end)`` pairs cutting ``text`` every ``max_tokens`` tokens, snapped back to whitespace.

    ``token_starts`` are the character offsets where each token begins (a fast tokenizer's offset mapping). The
    pieces tile the text exactly, so joining them reproduces it; a cut moves back to the nearest whitespace
    within ``lookback`` characters so no word (and no multi-byte character) is split across two pieces, and the
    next piece is counted from the first token at or after the cut, so a piece can exceed the cap only by the
    handful of tokens the snap moved it.
    """
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
    if len(token_starts) <= max_tokens:
        return [(0, len(text))]
    bounds: list[tuple[int, int]] = []
    start = 0
    first_token = 0
    while first_token + max_tokens < len(token_starts):
        cut = token_starts[first_token + max_tokens]
        floor = max(start + 1, cut - lookback)
        snapped = cut
        while snapped > floor and not text[snapped - 1].isspace():
            snapped -= 1
        if snapped > floor:
            cut = snapped
        if cut <= start:
            break
        bounds.append((start, cut))
        start = cut
        first_token = bisect_left(token_starts, cut)
    bounds.append((start, len(text)))
    return [(a, b) for a, b in bounds if b > a]


def contiguous_spans(flags: Sequence[bool]) -> list[tuple[int, int]]:
    """Half-open ``(start, end)`` runs of True values; the same helper the exported model uses to plan its edits."""
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for index, flag in enumerate([*flags, False]):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            spans.append((start, index))
            start = None
    return spans


def redact_detections(
    text: str,
    offsets: Sequence[tuple[int, int]],
    edited: Sequence[bool],
    copy_probabilities: Sequence[float],
    *,
    detector_name: str,
) -> list[PIIDetection]:
    """One untyped detection per run of gated tokens, in character coordinates.

    ``offsets`` are the tokenizer's ``(start, end)`` character pairs for the tokens of ``text``, ``edited`` says
    which of them the gate flagged and ``copy_probabilities`` is its P(copy) per token; all three are parallel.
    A run is trimmed to its non-blank core (the tokenizer folds a leading space into the token, which is what
    made the raw decode print ``Contact0 at``) and dropped when nothing is left, mirroring the whitespace drop
    of the ``radar`` ledger. The score is the run's edit confidence, ``1 - min P(copy)``.
    """
    require_same_length("redact_detections", len(edited), len(offsets), what="gate flags", per="tokens")
    require_same_length(
        "redact_detections", len(copy_probabilities), len(offsets), what="copy probabilities", per="tokens"
    )
    detections: list[PIIDetection] = []
    for first, last in contiguous_spans(edited):
        start, end = offsets[first][0], offsets[last - 1][1]
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start >= end:
            continue
        detections.append(
            PIIDetection(
                pii_type=REDACT_LABEL,
                value=text[start:end],
                start=start,
                end=end,
                score=1.0 - min(copy_probabilities[first:last]),
                detector_name=detector_name,
            )
        )
    return detections


class RadarScrubber(BaseScrubber):
    """Profile-conditioned gating of every document against a surrogate sampled from PII-RADAR's DDIM prior.

    ``radar`` keeps the model's CTC rewrite of the gated spans; ``redact`` masks them as ``[MASKED_PII]``.
    """

    def __init__(
        self,
        model_dir: str | None = None,
        *,
        device: str | None = None,
        score_threshold: float | None = None,
        seed: int = DEFAULT_SEED,
        max_document_tokens: int = DEFAULT_MAX_DOCUMENT_TOKENS,
        mode: str = RADAR_MODE,
        profile_filter: str | None = None,
        checkpoint: str | None = None,
        profile_pool: str | None = None,
        quantization: str | None = None,
        packed: bool = False,
    ) -> None:
        if mode not in RADAR_MODES:
            raise ValueError(f"mode must be one of {RADAR_MODES}, got {mode!r}")
        if profile_filter is not None and profile_filter not in PROFILE_FILTERS:
            raise ValueError(f"profile_filter must be one of {PROFILE_FILTERS}, got {profile_filter!r}")
        if quantization is not None and quantization not in QUANTIZATIONS:
            raise ValueError(f"quantization must be one of {QUANTIZATIONS}, got {quantization!r}")
        from transformers import AutoModel

        self._mode = mode
        self._model_dir = resolve_model_dir(model_dir, mode=mode)
        self._device = resolve_device(device)
        self._copy_thr = copy_threshold(score_threshold)
        self._seed = seed
        self._max_document_tokens = max_document_tokens
        # One CPU generator for the whole run: sampled profiles are reproducible for a fixed batch order.
        self._generator = torch.Generator().manual_seed(seed)
        # `dtype="auto"` (the default) reproduces the training numerics: bf16 decoder, FP32 profile stack. An export
        # of several checkpoints (`config.checkpoints`) loads `checkpoint`, or its last one; a single-weights export
        # refuses the argument, so it is only passed when given.
        options = {} if checkpoint is None else {"checkpoint": checkpoint}
        self._model = AutoModel.from_pretrained(self._model_dir, trust_remote_code=True, **options)
        # The decoder is quantized layer by layer on its way to the device, so the bf16 weights never sit on it
        # whole; the trained tensors (adapters, gate, frame_expand, embedding) keep their dtype.
        self._quantization = quantization
        if quantization is not None:
            quantize_decoder(self._model, quantization, torch.device(self._device))
        self._model = self._model.to(torch.device(self._device)).eval()
        # Packed batches run each batch as one padding-free row (`radar_packing`); faster, a few gate scores move.
        self._packed = packed
        if packed:
            use_packed_batches(self._model)
        # The model names the checkpoint it loaded, default included; exports of one set of weights leave it None.
        self._checkpoint = getattr(self._model, "checkpoint", None)
        self._tokenizer = self._model.tokenizer
        self._profile_pool_root = None if profile_pool is None else str(Path(profile_pool).resolve())
        if self._profile_pool_root is not None:
            self._use_profile_pool(self._profile_pool_root)
        elif self.profile_conditioned:
            self._warn_on_pool_fields()
        self._profile_filter = profile_filter
        if profile_filter is not None:
            self._restrict_profile_pool(profile_filter)

    @property
    def _pool_root(self) -> str:
        """The pool cache profiles are sampled from: ``profile_pool`` if given, else the export's own."""
        return getattr(self, "_profile_pool_root", None) or self._model.config.profile_pool_path

    def _warn_on_pool_fields(self) -> None:
        """Log when the export's own pool states other fields than the export was trained on (``benchmaxx``)."""
        # The DDIM-prior export records neither: it samples a latent, not a pool row.
        pool_root = getattr(self._model.config, "profile_pool_path", None)
        fields = tuple(getattr(self._model.config, "profile_fields", None) or ())
        keys = pool_profile_keys(pool_root) if pool_root else None
        if keys is not None and fields and keys != fields:
            logger.warning(
                "%s samples profiles from %s, which states %d of its %d profile fields (missing %s); "
                "pass profile_pool= a pool stating all of them",
                self._model_dir, pool_root, len(set(keys) & set(fields)), len(fields),
                ", ".join(field for field in fields if field not in keys),
            )

    def _use_profile_pool(self, pool_root: str) -> None:
        """Sample profiles from the pool cache at ``pool_root`` instead of ``config.profile_pool_path``.

        The cache must render exactly the export's ``profile_fields``, in order: a row's ``profile_field_ids`` index
        that list, and a prefix over other fields is a profile the model never saw. It is opened with the export's own
        ``ProfilePool`` class, read from the export's module, so draws go through the code ``regenerate`` runs.
        """
        if not self.profile_conditioned:
            raise ValueError(f"profile_pool {pool_root!r} needs a profile-conditioned export; {self._model_dir} is not")
        config = self._model.config
        keys = pool_profile_keys(pool_root)
        fields = tuple(config.profile_fields)
        if keys != fields:
            raise ValueError(
                f"profile pool {pool_root} renders {keys}, but {self._model_dir} was trained on profile_fields {fields}"
            )
        pool_class = sys.modules[type(self._model).__module__].ProfilePool
        self._model._profile_pool = pool_class(
            pool_root, config.profile_pool_subsets, config.profile_pool_splits, config.profile_separator_id
        )
        logger.info("profile pool %s: sampling from its %d rows", pool_root, len(self._model._profile_pool))

    def _restrict_profile_pool(self, profile_filter: str) -> None:
        """Swap the export's lazily opened pool for one that samples only the rows ``profile_filter`` allows.

        ``regenerate(sample_profiles=True)`` reads ``model.profile_pool``, which returns ``model._profile_pool`` once
        set, so the replacement is picked up without touching the export's code.
        """
        if not self.profile_conditioned:
            raise ValueError(
                f"profile_filter {profile_filter!r} needs a profile pool; {self._model_dir} is unconditioned"
            )
        config = self._model.config
        allowed = load_allowed(
            self._pool_root,
            config.profile_pool_subsets,
            config.profile_pool_splits,
            config.profile_fields,
            self._tokenizer,
            profile_filter,
        )
        self._model._profile_pool = FilteredProfilePool(self._model.profile_pool, allowed)
        logger.info("profile filter %s: sampling from %d of the pool's rows", profile_filter, len(allowed))

    @property
    def name(self) -> str:
        return "radar"

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def profile_conditioned(self) -> bool:
        """Whether the export reads a sampled profile before each document (the `abl_unconditioned` ablation does not).

        Exports older than the flag are all profile-conditioned, hence the default.
        """
        return bool(getattr(self._model.config, "profile_conditioned", True))

    @property
    def cache_key(self) -> str:
        thr = self._copy_thr if self._copy_thr is not None else float(self._model.config.copy_thr)
        tag = self.name if self._mode == RADAR_MODE else f"{self.name}_{self._mode}"
        lineage = export_lineage(self._model_dir, getattr(self, "_checkpoint", None))
        key = f"{tag}:{lineage}:copy_thr={thr:g}:seed={self._seed}"
        profile_pool_root = getattr(self, "_profile_pool_root", None)
        if profile_pool_root is not None:
            key = f"{key}:pool={os.path.basename(profile_pool_root)}"
        profile_filter = getattr(self, "_profile_filter", None)
        if profile_filter is not None:
            key = f"{key}:profiles={profile_filter}"
        # A quantized decoder is another system: its gate differs from the bf16 one at a few tokens per 10k.
        quantization = getattr(self, "_quantization", None)
        if quantization is not None:
            key = f"{key}:quant={quantization}"
        # Packing changes a few gate scores, so its outputs must not share a cache with the padded path.
        return f"{key}:packed" if getattr(self, "_packed", False) else key

    def scrub_batch(self, texts: Sequence[str]) -> list[str]:
        return self.scrub_batch_detailed(texts)[0]

    def scrub_batch_detailed(self, texts: Sequence[str]) -> tuple[list[str], Mapping[str, list[object]]]:
        """Gate the batch in pieces and reassemble; blank inputs pass through.

        Both modes record the gate (``COPY_PROBABILITIES_COLUMN``); only ``radar`` adds the ledger, plus the profile
        column when the export spells out the profiles it sampled.
        """
        normalized = coerce_texts(texts)
        rewritten = list(normalized)
        ledgers: list[list[dict[str, str]]] = [[] for _ in normalized]
        profiles: list[list[str]] = [[] for _ in normalized]
        gates: list[list[list[float]]] = [[] for _ in normalized]
        sampled_profiles = False
        indices = nonblank_indices(normalized)
        if indices:
            owners: list[int] = []
            pieces: list[str] = []
            for index in indices:
                for piece in self._pieces(normalized[index]):
                    owners.append(index)
                    pieces.append(piece)
            result = self._run_model(pieces)
            if self._mode == RADAR_MODE:
                pieces_out, piece_ledgers, piece_profiles = self._regenerate(result, pieces)
                gate_rows = self._gate_rows(result, pieces)
            else:
                gate_rows = self._gate_rows(result, pieces)
                pieces_out = self._redact(pieces, gate_rows)
                piece_ledgers, piece_profiles = [[] for _ in pieces], [None for _ in pieces]
            sampled_profiles = any(profile is not None for profile in piece_profiles)
            rewritten_parts: dict[int, list[str]] = {index: [] for index in indices}
            # The pieces tile their document, so each one starts where its owner's earlier pieces end.
            piece_start = dict.fromkeys(indices, 0)
            for owner, piece, piece_out, ledger, profile, (offsets, _, probabilities) in zip(
                owners, pieces, pieces_out, piece_ledgers, piece_profiles, gate_rows
            ):
                rewritten_parts[owner].append(piece_out)
                ledgers[owner].extend(ledger)
                if profile is not None:
                    profiles[owner].append(profile)
                gates[owner].extend(sparse_gate(offsets, probabilities, piece_start=piece_start[owner]))
                piece_start[owner] += len(piece)
            for index in indices:
                rewritten[index] = "".join(rewritten_parts[index])
        columns: dict[str, list[object]] = {COPY_PROBABILITIES_COLUMN: gate_column(gates)}
        if self._mode != RADAR_MODE:
            return rewritten, columns
        columns[REPLACEMENTS_COLUMN] = replacements_column(ledgers)
        if sampled_profiles:
            columns[PROFILES_COLUMN] = profiles_column(profiles)
        return rewritten, columns

    def _pieces(self, text: str) -> list[str]:
        token_starts = [start for start, _ in self._offsets(text)]
        return [text[a:b] for a, b in piece_bounds(text, token_starts, self._max_document_tokens)]

    def _offsets(self, text: str) -> list[tuple[int, int]]:
        """Character span of every token of ``text`` under the model's own tokenisation (no special tokens)."""
        encoded = self._tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return [(int(start), int(end)) for start, end in encoded["offset_mapping"]]

    def _run_model(self, pieces: Sequence[str]) -> object:
        # An unconditioned export refuses any profile, sampled or given, and reads the document alone.
        return self._model.regenerate(
            list(pieces),
            None,
            sample_profiles=self.profile_conditioned,
            copy_thr=self._copy_thr,
            generator=self._generator,
        )

    def _regenerate(
        self, result: object, pieces: Sequence[str]
    ) -> tuple[list[str], list[list[dict[str, str]]], list[str | None]]:
        """The model's decoded rewrite of every piece, its ledger entries and the profile it was conditioned on.

        ``src/radar/hub/demo.py`` reads the same three off the result. ``profile_texts`` is None for the DDIM prior, which
        samples a latent rather than a profile it can spell out; then every piece carries None. An unconditioned
        export decodes an empty profile per piece, which is no profile either.
        """
        texts_out = list(result.texts)  # type: ignore[attr-defined]
        edits_out = [list(edits) for edits in result.edits]  # type: ignore[attr-defined]
        profile_texts = getattr(result, "profile_texts", None)
        profiles_out = [None] * len(pieces) if profile_texts is None else [str(text) or None for text in profile_texts]
        require_same_length(f"{self.name}.regenerate", len(texts_out), len(pieces), per="pieces")
        require_same_length(f"{self.name}.regenerate", len(edits_out), len(pieces), what="edit lists", per="pieces")
        require_same_length(f"{self.name}.regenerate", len(profiles_out), len(pieces), what="profiles", per="pieces")
        return texts_out, [self._ledger(edits) for edits in edits_out], profiles_out

    def _gate_rows(self, result: object, pieces: Sequence[str]) -> list[GateRow]:
        """Per piece, the token offsets, the gate's edit flags and its P(copy), parallel over the piece's tokens.

        ``copy_mask`` / ``copy_probabilities`` are right-padded over the model's own tokenisation of the piece plus
        one EOS token, so the piece's offsets (same tokenizer, no special tokens) index them directly; the row must
        hold exactly one more valid position than the piece has tokens, otherwise the two tokenisations diverged and
        nothing is trusted.
        """
        copy_mask = result.copy_mask  # type: ignore[attr-defined]
        copy_probabilities = result.copy_probabilities  # type: ignore[attr-defined]
        valid_counts = result.attention_mask.sum(dim=1).tolist()  # type: ignore[attr-defined]
        require_same_length(f"{self.name}.regenerate", len(valid_counts), len(pieces), per="pieces")
        rows: list[GateRow] = []
        for index, piece in enumerate(pieces):
            offsets = self._offsets(piece)
            require_same_length(
                f"{self.name}.copy_mask", int(valid_counts[index]), len(offsets) + 1, what="gated positions", per="tokens"
            )
            edited = [not flag for flag in copy_mask[index][: len(offsets)].tolist()]
            probabilities = [float(p) for p in copy_probabilities[index][: len(offsets)].tolist()]
            rows.append((offsets, edited, probabilities))
        return rows

    def _redact(self, pieces: Sequence[str], gate_rows: Sequence[GateRow]) -> list[str]:
        """Every piece with its gated spans masked; the model's decoded rewrite is discarded."""
        from .masking_utils import mask_text_with_detections

        masked: list[str] = []
        for piece, (offsets, edited, probabilities) in zip(pieces, gate_rows):
            detections = redact_detections(piece, offsets, edited, probabilities, detector_name=self.name)
            masked.append(mask_text_with_detections(piece, detections))
        return masked

    def _ledger(self, edits: Sequence[tuple[object, object]]) -> list[dict[str, str]]:
        """Decode the model's ``(source span ids, replacement ids)`` edits; a span that decodes to whitespace is dropped
        because nothing could be matched back to it, and an empty replacement records a deletion."""
        entries: list[dict[str, str]] = []
        for original_ids, replacement_ids in edits:
            original = self._decode(original_ids).strip()
            if not original:
                continue
            entries.append({"original": original, "replacement": self._decode(replacement_ids).strip()})
        return entries

    def _decode(self, ids: object) -> str:
        tokens = ids.tolist() if hasattr(ids, "tolist") else list(ids)  # type: ignore[call-overload]
        return self._tokenizer.decode(tokens, skip_special_tokens=True)
