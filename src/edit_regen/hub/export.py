"""Export a trained ReGen run into the standalone Hub layout.

    # ReGen: the latent-conditioned editor, its DDIM prior and the VAE they share
    python -m src.edit_regen.hub.export --output hub/ReGen --device cuda:0
    # ReGen-Text: the text-conditioned editor and a pointer to the profile pool
    python -m src.edit_regen.hub.export --regen outputs/regen/regen_text_mult_ip_10/model.pth --device cuda:0

The variant follows the checkpoint's ``checkpoint_type``.  The exporter
re-serializes the training envelopes (``model.pth``) into one
``model.safetensors`` next to ``config.json``, ``modeling_regen.py``, the model
card and the tokenizer(s); for ReGen it also fits the layout prior the DDIM
needs for unconditional sampling, for ReGen-Text it records the absolute path
of the 10M pool cache the model samples profiles from.  By default it then
verifies the exported model against the training-time code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from transformers import AutoTokenizer, ModernBertConfig, Qwen3Config, Qwen3ForCausalLM

from src.edit_regen.data.contracts import PROFILE_TOKEN_ROLE_VALUE, TEN_M_PROFILE_KEYS
from src.edit_regen.hub.modeling_regen import (
    PROFILE_FIELDS,
    REPLACEMENT_OBJECTIVE,
    ReGenConfig,
    ReGenModel,
    ReGenTextConfig,
    ReGenTextModel,
    _pad_rows,
)

# The released ReGen trio: the template-trained editor, and the prior and VAE it
# shares a latent space with (one lineage, so no --allow-vae-mismatch).
DEFAULT_REGEN = "outputs/regen/regen_after_warmup/model.pth"
DEFAULT_DDIM = "outputs/profile_ddim/ddim_10M_big_smooth/model.pth"
VAE_ROOT = Path("outputs/profile_reconstruction")
DEFAULT_OUTPUT = "hub/ReGen"
# The released ReGen-Text: the dense text-conditioned editor.
DEFAULT_TEXT_REGEN = "outputs/regen/regen_text_mult_ip_10/model.pth"
DEFAULT_TEXT_OUTPUT = "hub/ReGen-Text"
# The 10M pool cache: layout prior for ReGen, profile pool for ReGen-Text.
#
# Deliberately still the pre-city, pre-full-address cache: it is the pool the
# released checkpoints were trained against, and the layout prior is fitted
# from whatever this names. A model trained on a rebuilt pool has to be
# exported with `--pool` naming that one, or its prior would describe profiles
# it never saw. `inspect_pool` checks the schema and the tokenizer, not the
# row normalizer, so nothing else would catch the mismatch.
DEFAULT_POOL = (
    "data/10M_profiles/cache/10M_profiles_modernbert_enc_qwen3_0.6B_dec_profile_reconstruction"
)
POOL_SUBSETS = ("profiles", "mockaroo_profiles")
POOL_SPLITS = ("train", "validation")
POOL_SERIALIZATION = "plain-key-value-v2"
LAYOUT_COUNT_CAP = 512
LAYOUT_OVERHEAD_CAP = 1024

LATENT_CHECKPOINT_TYPE = "profile_conditioned_regen"
TEXT_CHECKPOINT_TYPE = "text_profile_conditioned_regen"
CARDS = Path(__file__).with_name("cards")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_envelope(path: str | Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "metadata" not in payload or "state_dict" not in payload:
        raise ValueError(f"{path} is not a {{metadata, state_dict}} checkpoint envelope")
    return dict(payload["metadata"]), dict(payload["state_dict"])


def load_metadata(path: str | Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(payload, dict) or "metadata" not in payload:
        raise ValueError(f"{path} is not a {{metadata, state_dict}} checkpoint envelope")
    return dict(payload["metadata"])


def _expect(metadata: dict[str, Any], **expected: Any) -> None:
    bad = {key: (metadata.get(key), value) for key, value in expected.items() if metadata.get(key) != value}
    if bad:
        raise ValueError(f"checkpoint metadata mismatch (found, expected): {bad}")


def is_text_checkpoint(metadata: dict[str, Any]) -> bool:
    return metadata.get("checkpoint_type") == TEXT_CHECKPOINT_TYPE


# --------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------


def load_regen(path: str | Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Return the ReGen metadata and state dict after structural checks.

    The envelope records the objective the checkpoint was trained under; the
    exported models implement exactly one, so anything else is refused here.
    """
    metadata, state = load_envelope(path)
    kind = metadata.get("checkpoint_type")
    if kind == LATENT_CHECKPOINT_TYPE:
        _expect(
            metadata,
            format_version=3,
            conditioning="posterior_mean",
            encoder_output_slots=4,
            qwen_attention_mode="bidirectional",
            encoder_kind="modernbert",
            objective=REPLACEMENT_OBJECTIVE,
        )
        if metadata.get("decoder_state") not in ("explicit_lora", "merged_prior_explicit_lora"):
            raise ValueError(f"checkpoint metadata mismatch (found, expected): {{'decoder_state': ({metadata.get('decoder_state')!r}, 'explicit_lora' or 'merged_prior_explicit_lora')}}")
    elif kind == TEXT_CHECKPOINT_TYPE:
        _expect(
            metadata,
            format_version=1,
            qwen_attention_mode="bidirectional",
            objective=REPLACEMENT_OBJECTIVE,
            input_layout="text-profile-prefix-v1",
        )
        if metadata.get("decoder_state") not in ("merged_full", "explicit_lora"):
            raise ValueError(f"checkpoint metadata mismatch (found, expected): {{'decoder_state': ({metadata.get('decoder_state')!r}, 'merged_full' or 'explicit_lora')}}")
        if metadata.get("profile_separator_id") is None or metadata["profile_separator_id"] == metadata.get("slot_token_id"):
            raise ValueError("the checkpoint does not record a profile separator distinct from PAD")
    else:
        raise ValueError(f"unsupported checkpoint_type {kind!r}; expected {LATENT_CHECKPOINT_TYPE!r} or {TEXT_CHECKPOINT_TYPE!r}")
    if int(metadata["upsample_factor"]) < 1 or metadata.get("slot_token_id") is None:
        raise ValueError("the checkpoint does not record a usable CTC frame factor and blank")
    return metadata, state


def load_ddim(path: str | Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Return the DDIM metadata and state dict after structural checks."""
    metadata, state = load_envelope(path)
    _expect(metadata, checkpoint_type="vae_profile_ddim", latent_slots=4, latent_dim=768)
    if int(metadata["topology"]["layout_fields"]) != len(TEN_M_PROFILE_KEYS):
        raise ValueError("DDIM layout width does not match the 21-field pool schema")
    if metadata["diffusion"]["schedule"] != "cosine" or metadata["diffusion"]["prediction_type"] != "v_prediction":
        raise ValueError("DDIM must be a cosine-schedule v-prediction model")
    if float(metadata["diffusion"]["eta"]) != 0.0:
        raise ValueError("DDIM eta must be 0")
    return metadata, state


def load_vae(
    path: str | Path,
    *,
    ddim_metadata: dict[str, Any],
    regen_metadata: dict[str, Any],
    allow_vae_mismatch: bool = False,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Return the VAE metadata and its ``encoder.*``/``posterior.*`` tensors.

    The exported encoder and posterior are taken from the VAE the DDIM was trained
    on, so both conditioning modes share one latent space.  ReGen's projector and
    LoRAs were trained on latents of the VAE ReGen warm-started from; when that is
    a different VAE the export is refused unless explicitly allowed, and the
    mismatch is recorded in the exported config.
    """
    metadata, state = load_envelope(path)
    _expect(
        metadata,
        checkpoint_type="variational_profile_encoder_decoder_adapter",
        encoder_pooling="windowed_mean",
        encoder_repository=regen_metadata["encoder_repository"],
        encoder_revision=regen_metadata["encoder_revision"],
    )
    if int(metadata["encoder_topology"]["output_slots"]) != 4:
        raise ValueError("VAE encoder must pool four windowed-mean slots")
    if metadata["posterior_topology"] != regen_metadata["posterior_topology"]:
        raise ValueError("VAE posterior topology differs from the ReGen checkpoint's")
    digest = sha256_file(path)
    if digest != ddim_metadata["source_vae_sha256"]:
        raise ValueError(f"{path} is not the VAE the DDIM was trained on ({ddim_metadata['source_vae_sha256']})")
    ancestry = regen_metadata.get("initialization_ancestry") or {}
    if digest != ancestry.get("source_sha256"):
        message = (
            f"the exported encoder/posterior come from {path} (sha256 {digest}), but ReGen's projector "
            f"and LoRAs were warm-started from a different VAE (sha256 {ancestry.get('source_sha256')})"
        )
        if not allow_vae_mismatch:
            raise ValueError(message + " (pass --allow-vae-mismatch to export anyway)")
        print("WARNING: " + message, file=sys.stderr)
    return metadata, {name: value for name, value in state.items() if name.startswith(("encoder.", "posterior."))}


def local_vae_path(ddim_metadata: dict[str, Any]) -> Path:
    """Locate the DDIM's source VAE under outputs/profile_reconstruction by run name and sha256."""
    run_name = Path(str(ddim_metadata["source_vae_checkpoint"])).parent.name
    candidate = VAE_ROOT / run_name / "model.pth"
    if not candidate.is_file():
        raise FileNotFoundError(f"source VAE {candidate} of the DDIM is not on this host")
    if sha256_file(candidate) != ddim_metadata["source_vae_sha256"]:
        raise ValueError(f"{candidate} does not match the DDIM's source VAE sha256")
    return candidate


def merge_prior_decoder_lora(vae_path: str | Path, ancestry: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Return the q/k/v/o weight deltas a ``merged_prior_explicit_lora`` checkpoint expects baked into the base.

    That decoder_state means training started from a base with the prior
    stage's LoRA folded in (regen.py's ``_restart_decoder_lora``), which is
    never itself written to a checkpoint: it is reproduced by replaying the
    merge from the recorded ancestry checkpoint, here the VAE's decoder LoRA.
    """
    metadata, state = load_envelope(vae_path)
    if sha256_file(vae_path) != ancestry["source_sha256"]:
        raise ValueError(
            f"{vae_path} is not {ancestry['source_checkpoint']}, the checkpoint this ReGen "
            "checkpoint's prior-stage LoRA was merged from"
        )
    topology = metadata["lora_topology"]
    if tuple(topology["targets"]) != ("q_proj", "k_proj", "v_proj", "o_proj"):
        raise ValueError("prior-stage LoRA targets must be exactly q/k/v/o")
    scaling = float(topology["alpha"]) / int(topology["rank"])
    layer_indices = sorted({int(name.split(".")[3]) for name in state if name.startswith("decoder.model.layers.")})
    deltas: dict[str, torch.Tensor] = {}
    for layer in layer_indices:
        for target in topology["targets"]:
            prefix = f"decoder.model.layers.{layer}.self_attn.{target}"
            lora_a = state[f"{prefix}.lora_A"].float()
            lora_b = state[f"{prefix}.lora_B"].float()
            deltas[f"model.layers.{layer}.self_attn.{target}.weight"] = (lora_b @ lora_a) * scaling
    return deltas


def qwen_tokenizer_and_config(metadata: dict[str, Any]) -> tuple[Any, Qwen3Config]:
    """The decoder's tokenizer (left padding, as in training) and its bf16 config."""
    repo, revision = metadata["base_model_name_or_path"], metadata["qwen_revision"]
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, padding_side="left")
    llm_config = Qwen3Config.from_pretrained(repo, revision=revision)
    llm_config.dtype = torch.bfloat16
    return tokenizer, llm_config


def stock_qwen_state(metadata: dict[str, Any]) -> dict[str, torch.Tensor]:
    """The frozen Qwen3 weights a LoRA checkpoint sits on, without the tied ``lm_head``."""
    qwen = Qwen3ForCausalLM.from_pretrained(
        metadata["base_model_name_or_path"], revision=metadata["qwen_revision"], dtype=torch.bfloat16
    )
    state = {}
    for name, value in qwen.state_dict().items():
        if name == "lm_head.weight":  # tied to model.embed_tokens.weight
            continue
        if not name.startswith("model."):
            raise ValueError(f"unexpected Qwen3 key {name}")
        state[name] = value.detach().clone()
    del qwen
    return state


# --------------------------------------------------------------------------
# Pool cache
# --------------------------------------------------------------------------


def _layout_batches(pool_cache: Path, max_rows: int | None):
    """Yield ``(counts [n, fields], totals [n])`` int arrays over the pool train splits."""
    fields = len(TEN_M_PROFILE_KEYS)
    remaining = max_rows
    for subset in POOL_SUBSETS:
        manifest = json.loads((pool_cache / subset / "manifest.json").read_text())
        if list(manifest["profile_keys"]) != list(TEN_M_PROFILE_KEYS):
            raise ValueError(f"{subset} cache uses a different field vocabulary")
        train_file = pool_cache / subset / manifest["splits"]["train"]["filename"]
        source = pa.memory_map(str(train_file), "r")
        reader = pa.ipc.open_stream(source)
        for batch in reader:
            if remaining is not None and remaining <= 0:
                return
            if remaining is not None and batch.num_rows > remaining:
                batch = batch.slice(0, remaining)
            roles = batch.column("profile_token_roles")
            field_ids = batch.column("profile_field_ids")
            # list_flatten honours sliced batches; ``.values`` would return the whole buffer.
            lengths = pc.list_value_length(roles).to_numpy().astype(np.int64)
            rows = np.repeat(np.arange(batch.num_rows), lengths)
            role_values = pc.list_flatten(roles).to_numpy()
            field_values = pc.list_flatten(field_ids).to_numpy().astype(np.int64)
            if len(role_values) != len(rows) or len(field_values) != len(rows):
                raise ValueError("misaligned profile annotations in the pool cache")
            keep = role_values == PROFILE_TOKEN_ROLE_VALUE
            if (field_values[keep] < 0).any() or (field_values[keep] >= fields).any():
                raise ValueError("value token with an out-of-range field id")
            counts = np.bincount(
                rows[keep] * fields + field_values[keep], minlength=batch.num_rows * fields
            ).reshape(batch.num_rows, fields)
            totals = batch.column("qwen_length").to_numpy().astype(np.int64)
            if remaining is not None:
                remaining -= batch.num_rows
            yield counts, totals


def fit_layout_prior(pool_cache: str | Path, max_rows: int | None = None) -> dict[str, Any]:
    """Fit the factorized layout prior: per-field count categoricals and the overhead categorical."""
    fields = len(TEN_M_PROFILE_KEYS)
    count_hist = np.zeros((fields, LAYOUT_COUNT_CAP + 1), dtype=np.int64)
    overhead_hist = np.zeros((fields + 1, LAYOUT_OVERHEAD_CAP + 1), dtype=np.int64)
    rows = 0
    for counts, totals in _layout_batches(Path(pool_cache), max_rows):
        clipped = np.minimum(counts, LAYOUT_COUNT_CAP)
        count_hist += np.bincount(
            (np.arange(fields)[None, :] * (LAYOUT_COUNT_CAP + 1) + clipped).ravel(),
            minlength=count_hist.size,
        ).reshape(count_hist.shape)
        overhead = totals - counts.sum(axis=1)
        if (overhead < 0).any():
            raise ValueError("profile shorter than the sum of its value tokens")
        present = (counts > 0).sum(axis=1)
        overhead_hist += np.bincount(
            present * (LAYOUT_OVERHEAD_CAP + 1) + np.minimum(overhead, LAYOUT_OVERHEAD_CAP),
            minlength=overhead_hist.size,
        ).reshape(overhead_hist.shape)
        rows += len(totals)
    if rows == 0:
        raise ValueError("no layout rows read from the pool cache")
    max_count = int(np.nonzero(count_hist.sum(axis=0))[0].max())
    max_overhead = int(np.nonzero(overhead_hist.sum(axis=0))[0].max())
    count_hist = count_hist[:, : max_count + 1]
    overhead_hist = overhead_hist[:, : max_overhead + 1]
    # Present-field counts never seen in the pool fall back to the marginal overhead distribution.
    marginal = overhead_hist.sum(axis=0)
    unseen = overhead_hist.sum(axis=1) == 0
    overhead_hist[unseen] = marginal
    count_probs = torch.tensor(count_hist / count_hist.sum(axis=1, keepdims=True), dtype=torch.float32)
    overhead_probs = torch.tensor(
        overhead_hist / overhead_hist.sum(axis=1, keepdims=True), dtype=torch.float32
    )
    return {
        "count_probs": count_probs,
        "overhead_probs": overhead_probs,
        "rows": rows,
        "max_count": max_count,
        "max_overhead": max_overhead,
        "unseen_present_counts": [int(k) for k in np.nonzero(unseen)[0]],
    }


def inspect_pool(pool_cache: str | Path, *, qwen_repository: str, qwen_revision: str) -> dict[str, Any]:
    """Check the pool cache ReGen-Text will sample from and describe it for the config.

    The pool's ``input_ids`` are the profile prefixes verbatim, so the cache
    must have been rendered with the model's field vocabulary and grammar and
    tokenized by the model's own tokenizer revision; ``ProfilePool`` then reads
    ``<path>/<subset>/<split>.arrow`` by convention, which the manifests confirm.
    """
    root = Path(pool_cache).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if list(manifest["profile_keys"]) != list(PROFILE_FIELDS):
        raise ValueError(f"{root} renders a different field vocabulary than modeling_regen.PROFILE_FIELDS")
    if manifest.get("profile_serialization") != POOL_SERIALIZATION:
        raise ValueError(f"{root} uses profile serialization {manifest.get('profile_serialization')!r}, not {POOL_SERIALIZATION!r}")
    if (manifest.get("qwen_repository"), manifest.get("qwen_revision")) != (qwen_repository, qwen_revision):
        raise ValueError(
            f"{root} was tokenized by {manifest.get('qwen_repository')}@{manifest.get('qwen_revision')}, "
            f"the checkpoint's decoder is {qwen_repository}@{qwen_revision}"
        )
    rows: dict[str, dict[str, int]] = {}
    for subset in POOL_SUBSETS:
        subset_manifest = json.loads((root / subset / "manifest.json").read_text())
        if list(subset_manifest["profile_keys"]) != list(PROFILE_FIELDS):
            raise ValueError(f"{subset} cache uses a different field vocabulary")
        rows[subset] = {}
        for split in POOL_SPLITS:
            entry = subset_manifest["splits"][split]
            if entry["filename"] != f"{split}.arrow":
                raise ValueError(f"{subset}/{split} is stored as {entry['filename']!r}; ProfilePool expects {split}.arrow")
            if not (root / subset / entry["filename"]).is_file():
                raise FileNotFoundError(root / subset / entry["filename"])
            rows[subset][split] = int(entry["record_count"])
    return {
        "path": str(root),
        "algorithm": manifest["algorithm"],
        "profile_schema": manifest.get("profile_schema"),
        "profile_serialization": manifest["profile_serialization"],
        "qwen": {"repository": qwen_repository, "revision": qwen_revision},
        "subsets": list(POOL_SUBSETS),
        "splits": list(POOL_SPLITS),
        "rows": rows,
        "total_rows": sum(sum(per_split.values()) for per_split in rows.values()),
    }


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------


def build_config(
    *,
    regen_metadata: dict[str, Any],
    ddim_metadata: dict[str, Any],
    layout: dict[str, Any],
    llm_config: Qwen3Config,
    encoder_config: ModernBertConfig,
    pad_token_id: int,
    eos_token_id: int,
    provenance: dict[str, Any],
) -> ReGenConfig:
    posterior = regen_metadata["posterior_topology"]
    projector = regen_metadata["projector_topology"]
    lora = regen_metadata["lora_topology"]
    topology = ddim_metadata["topology"]
    diffusion = ddim_metadata["diffusion"]
    if int(posterior["input_dim"]) != int(ddim_metadata["latent_dim"]):
        raise ValueError("posterior width and DDIM latent width differ")
    if list(lora["targets"]) != ["q_proj", "k_proj", "v_proj", "o_proj"]:
        raise ValueError(f"unexpected LoRA targets {lora['targets']}")
    if int(regen_metadata["slot_token_id"]) != pad_token_id:
        raise ValueError("the CTC blank is expected to be PAD")
    return ReGenConfig(
        llm_config=llm_config,
        encoder_config=encoder_config,
        encoder_pooling="windowed_mean",
        latent_slots=int(regen_metadata["encoder_output_slots"]),
        latent_dim=int(posterior["input_dim"]),
        posterior_intermediate_dim=int(posterior["intermediate_dim"]),
        posterior_min_log_variance=float(posterior["min_log_variance"]),
        posterior_max_log_variance=float(posterior["max_log_variance"]),
        projector_intermediate_dim=int(projector["intermediate_dim"]),
        lora_rank=int(lora["rank"]),
        lora_alpha=float(lora["alpha"]),
        lora_targets=tuple(lora["targets"]),
        replacement_objective=str(regen_metadata["objective"]),
        upsample_factor=int(regen_metadata["upsample_factor"]),
        slot_token_id=int(regen_metadata["slot_token_id"]),
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
        copy_thr=0.5,
        ddim_model_width=int(topology["model_width"]),
        ddim_depth=int(topology["depth"]),
        ddim_timestep_embedding_dim=int(topology["timestep_embedding_dim"]),
        ddim_layout_fields=int(topology["layout_fields"]),
        ddim_diffusion_steps=int(diffusion["steps"]),
        ddim_sampling_steps=int(diffusion["ddim_sampling_steps"]),
        layout_max_count=int(layout["max_count"]),
        layout_max_overhead=int(layout["max_overhead"]),
        profile_fields=tuple(TEN_M_PROFILE_KEYS),
        source_checkpoints=provenance,
        dtype="bfloat16",
        attn_implementation="sdpa",
    )


def build_text_config(
    *,
    regen_metadata: dict[str, Any],
    llm_config: Qwen3Config,
    pad_token_id: int,
    eos_token_id: int,
    pool: dict[str, Any],
    provenance: dict[str, Any],
) -> ReGenTextConfig:
    if int(regen_metadata["slot_token_id"]) != pad_token_id:
        raise ValueError("the CTC blank is expected to be PAD")
    if int(regen_metadata["profile_separator_id"]) != eos_token_id:
        raise ValueError("the profile separator is expected to be EOS, which regenerate() closes profiles with")
    dense = regen_metadata["decoder_state"] == "merged_full"
    lora = regen_metadata.get("lora_topology") or {}
    if not dense and list(lora.get("targets", ())) != ["q_proj", "k_proj", "v_proj", "o_proj"]:
        raise ValueError(f"unexpected LoRA targets {lora.get('targets')}")
    return ReGenTextConfig(
        llm_config=llm_config,
        lora_rank=0 if dense else int(lora["rank"]),
        lora_alpha=0.0 if dense else float(lora["alpha"]),
        lora_targets=() if dense else tuple(lora["targets"]),
        replacement_objective=str(regen_metadata["objective"]),
        upsample_factor=int(regen_metadata["upsample_factor"]),
        slot_token_id=int(regen_metadata["slot_token_id"]),
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
        profile_separator_id=int(regen_metadata["profile_separator_id"]),
        copy_thr=0.5,
        profile_fields=tuple(TEN_M_PROFILE_KEYS),
        profile_pool_path=pool["path"],
        profile_pool_subsets=tuple(pool["subsets"]),
        profile_pool_splits=tuple(pool["splits"]),
        source_checkpoints=provenance,
        dtype="bfloat16",
        attn_implementation="sdpa",
    )


def assemble_state_dict(
    model: ReGenModel,
    *,
    regen_state: dict[str, torch.Tensor],
    ddim_state: dict[str, torch.Tensor],
    qwen_state: dict[str, torch.Tensor],
    layout: dict[str, Any],
) -> dict[str, torch.Tensor]:
    assembled: dict[str, torch.Tensor] = dict(qwen_state)
    for name, value in regen_state.items():
        if name in assembled:
            raise ValueError(f"ReGen checkpoint overrides a frozen Qwen3 tensor: {name}")
        assembled[name] = value
    for name, value in ddim_state.items():
        if not name.startswith("denoiser."):
            raise ValueError(f"unexpected DDIM key {name}")
        assembled["ddim." + name[len("denoiser.") :]] = value
    assembled["ddim.layout_prior.count_probs"] = layout["count_probs"]
    assembled["ddim.layout_prior.overhead_probs"] = layout["overhead_probs"]
    assembled["ddim.alpha_bars"] = model.ddim.alpha_bars.detach().clone()
    return assembled


def assemble_text_state_dict(
    regen_metadata: dict[str, Any], regen_state: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """The dense decoder plus heads of a ``merged_full`` checkpoint, or stock Qwen3 plus adapters and heads."""
    regen_state = dict(regen_state)
    if regen_metadata["decoder_state"] == "merged_full":
        head = regen_state.pop("lm_head.weight", None)
        if head is None or not torch.equal(head, regen_state["model.embed_tokens.weight"]):
            raise ValueError("lm_head is untied from embed_tokens; the hub model decodes with the tied embedding")
        return regen_state
    assembled = stock_qwen_state(regen_metadata)
    for name, value in regen_state.items():
        if name in assembled:
            raise ValueError(f"ReGen checkpoint overrides a frozen Qwen3 tensor: {name}")
        assembled[name] = value
    return assembled


def _load_assembled(model: torch.nn.Module, assembled: dict[str, torch.Tensor]) -> None:
    expected = model.state_dict()
    for name, value in assembled.items():
        if name not in expected:
            raise KeyError(f"assembled tensor {name} has no destination in {type(model).__name__}")
        if tuple(expected[name].shape) != tuple(value.shape):
            raise ValueError(f"shape mismatch for {name}: {tuple(value.shape)} vs {tuple(expected[name].shape)}")
    model.load_state_dict(assembled, strict=True)
    model.eval()


def write_export(model, output: Path, tokenizer, *, card: str, profile_tokenizer=None) -> None:
    """Write config, weights, modeling file, model card and tokenizer(s) into ``output``."""
    output.mkdir(parents=True, exist_ok=True)
    type(model.config).register_for_auto_class()
    type(model).register_for_auto_class("AutoModel")
    model.save_pretrained(output, safe_serialization=True, max_shard_size="20GB")
    # save_pretrained records the dtype of the first parameter (the fp32 encoder for
    # ReGen); the decoder is the bf16 part and `_keep_in_fp32_modules_strict` protects the rest.
    model.config.dtype = torch.bfloat16
    model.config.save_pretrained(output)
    tokenizer.save_pretrained(output)
    if profile_tokenizer is not None:
        profile_tokenizer.save_pretrained(output / "profile_tokenizer")
    shutil.copyfile(CARDS / card, output / "README.md")


def export_latent(
    *,
    regen_path: str | Path = DEFAULT_REGEN,
    ddim_path: str | Path = DEFAULT_DDIM,
    pool_cache: str | Path = DEFAULT_POOL,
    output: str | Path = DEFAULT_OUTPUT,
    vae_path: str | Path | None = None,
    layout_rows: int | None = None,
    allow_vae_mismatch: bool = False,
) -> Path:
    """Write the standalone ReGen directory and return its path.

    ``vae_path`` defaults to the DDIM's source VAE located under
    ``outputs/profile_reconstruction``; its encoder and posterior replace the
    copies stored in the ReGen checkpoint.
    """
    if tuple(TEN_M_PROFILE_KEYS) != tuple(PROFILE_FIELDS):
        raise ValueError("modeling_regen.PROFILE_FIELDS drifted from TEN_M_PROFILE_KEYS")
    output = Path(output)
    regen_metadata, regen_state = load_regen(regen_path)
    if is_text_checkpoint(regen_metadata):
        raise ValueError(f"{regen_path} is a text-conditioned checkpoint; use export_text")
    ddim_metadata, ddim_state = load_ddim(ddim_path)
    vae_path = Path(vae_path) if vae_path is not None else local_vae_path(ddim_metadata)
    vae_metadata, vae_state = load_vae(
        vae_path, ddim_metadata=ddim_metadata, regen_metadata=regen_metadata, allow_vae_mismatch=allow_vae_mismatch
    )
    replaced = {name for name in regen_state if name.startswith(("encoder.", "posterior."))}
    if replaced != set(vae_state):
        raise ValueError("VAE encoder/posterior keys do not match the ReGen checkpoint's")
    for name, value in vae_state.items():
        if tuple(value.shape) != tuple(regen_state[name].shape):
            raise ValueError(f"shape mismatch for {name} between the VAE and ReGen checkpoints")
        regen_state[name] = value
    print(f"fitting layout prior from {pool_cache} ...", flush=True)
    layout = fit_layout_prior(pool_cache, layout_rows)
    print(
        f"  {layout['rows']} profiles, max count {layout['max_count']}, "
        f"max overhead {layout['max_overhead']}, unseen present-field counts {layout['unseen_present_counts']}"
    )

    tokenizer, llm_config = qwen_tokenizer_and_config(regen_metadata)
    bert_repo, bert_revision = regen_metadata["encoder_repository"], regen_metadata["encoder_revision"]
    profile_tokenizer = AutoTokenizer.from_pretrained(bert_repo, revision=bert_revision, padding_side="right")
    encoder_config = ModernBertConfig.from_pretrained(bert_repo, revision=bert_revision)
    encoder_config.dtype = torch.float32
    if encoder_config.classifier_pooling != "mean":
        raise ValueError("ModernBERT config must declare mean pooling")
    qwen_state = stock_qwen_state(regen_metadata)
    if regen_metadata.get("decoder_state") == "merged_prior_explicit_lora":
        deltas = merge_prior_decoder_lora(vae_path, regen_metadata["initialization_ancestry"])
        for name, delta in deltas.items():
            qwen_state[name] = (qwen_state[name].float() + delta).to(qwen_state[name].dtype)

    provenance = {
        "regen_checkpoint": str(Path(regen_path).resolve()),
        "regen_sha256": sha256_file(regen_path),
        "regen_objective": regen_metadata["objective"],
        "ddim_checkpoint": str(Path(ddim_path).resolve()),
        "ddim_sha256": sha256_file(ddim_path),
        "vae_checkpoint": str(vae_path.resolve()),
        "vae_sha256": ddim_metadata["source_vae_sha256"],
        "encoder_source": "vae",
        "regen_vae_sha256": regen_metadata["initialization_ancestry"]["source_sha256"],
        "vae_lineage_matched": ddim_metadata["source_vae_sha256"]
        == regen_metadata["initialization_ancestry"]["source_sha256"],
        "qwen": {"repository": regen_metadata["base_model_name_or_path"], "revision": regen_metadata["qwen_revision"]},
        "modernbert": {"repository": bert_repo, "revision": bert_revision},
        "layout_prior": {
            "pool_cache": str(Path(pool_cache).resolve()),
            "subsets": list(POOL_SUBSETS),
            "rows": layout["rows"],
            "unseen_present_counts": layout["unseen_present_counts"],
        },
    }
    config = build_config(
        regen_metadata=regen_metadata,
        ddim_metadata=ddim_metadata,
        layout=layout,
        llm_config=llm_config,
        encoder_config=encoder_config,
        pad_token_id=int(tokenizer.pad_token_id),
        eos_token_id=int(tokenizer.eos_token_id),
        provenance=provenance,
    )

    model = ReGenModel(config)
    # Mirror the training dtypes: bf16 decoder and heads, fp32 everywhere else.
    model.model.to(torch.bfloat16)
    model.copy_gate.to(torch.bfloat16)
    model.frame_expand.to(torch.bfloat16)
    for name, parameter in model.model.named_parameters():
        if name.endswith(("lora_A", "lora_B")):
            parameter.data = parameter.data.float()
    _load_assembled(
        model,
        assemble_state_dict(model, regen_state=regen_state, ddim_state=ddim_state, qwen_state=qwen_state, layout=layout),
    )
    write_export(model, output, tokenizer, card="ReGen.md", profile_tokenizer=profile_tokenizer)
    print(f"exported {output}")
    return output


def export_text(
    *,
    regen_path: str | Path = DEFAULT_TEXT_REGEN,
    pool_cache: str | Path = DEFAULT_POOL,
    output: str | Path = DEFAULT_TEXT_OUTPUT,
) -> Path:
    """Write the standalone ReGen-Text directory and return its path.

    The exported config points at ``pool_cache`` by absolute path: the model
    samples its profile prefixes from that cache's Qwen renderings.
    """
    if tuple(TEN_M_PROFILE_KEYS) != tuple(PROFILE_FIELDS):
        raise ValueError("modeling_regen.PROFILE_FIELDS drifted from TEN_M_PROFILE_KEYS")
    output = Path(output)
    regen_metadata, regen_state = load_regen(regen_path)
    if not is_text_checkpoint(regen_metadata):
        raise ValueError(f"{regen_path} is a latent-conditioned checkpoint; use export_latent")
    pool = inspect_pool(
        pool_cache,
        qwen_repository=regen_metadata["base_model_name_or_path"],
        qwen_revision=regen_metadata["qwen_revision"],
    )
    tokenizer, llm_config = qwen_tokenizer_and_config(regen_metadata)
    provenance = {
        "regen_checkpoint": str(Path(regen_path).resolve()),
        "regen_sha256": sha256_file(regen_path),
        "regen_objective": regen_metadata["objective"],
        "regen_decoder_state": regen_metadata["decoder_state"],
        "regen_trainable_components": list(regen_metadata.get("trainable_components") or ()),
        # Adapters a dense checkpoint was merged from before full fine-tuning, if any.
        "regen_lora_topology": regen_metadata.get("lora_topology"),
        "qwen": {"repository": regen_metadata["base_model_name_or_path"], "revision": regen_metadata["qwen_revision"]},
        "profile_pool": pool,
    }
    config = build_text_config(
        regen_metadata=regen_metadata,
        llm_config=llm_config,
        pad_token_id=int(tokenizer.pad_token_id),
        eos_token_id=int(tokenizer.eos_token_id),
        pool=pool,
        provenance=provenance,
    )
    model = ReGenTextModel(config).to(torch.bfloat16)
    for name, parameter in model.model.named_parameters():
        if name.endswith(("lora_A", "lora_B")):
            parameter.data = parameter.data.float()
    _load_assembled(model, assemble_text_state_dict(regen_metadata, regen_state))
    write_export(model, output, tokenizer, card="ReGen-Text.md")
    print(f"exported {output} (profile pool: {pool['path']}, {pool['total_rows']} rows)")
    return output


# --------------------------------------------------------------------------
# Verification against the training-time code
# --------------------------------------------------------------------------

VERIFY_DOCUMENTS = (
    "Contact Ann Lee at ann.lee@example.org or +1 415 555 0134 before 03/12/1988.",
    "John Smith (born 1975-06-02) lives at 12 Baker Street, London, NW1 6XE. Card 4111 1111 1111 1111.",
    "Patient Maria Garcia, DOB 12.04.1990, phone 0049 30 1234567, IP 192.168.4.22, passport X1234567.",
    "Nothing personal here: the meeting is on Monday and the weather forecast says rain.",
)
VERIFY_PROFILES = (
    "given_name:Ann; last_name:Lee; email:ann.lee@example.org; phone_number:+1 415 555 0134",
    "given_name:Mark; last_name:Twain; date_of_birth:1975-06-02; city:Berlin; credit_card_number:5500 0000 0000 0004",
    "given_name:Li; last_name:Wei; ip_address:10.0.0.7; passport:K9876543; phone_number:+86 10 8888 8888",
    "region:eu; sex:female; given_name:Eva; last_name:Novak; country:Czechia",
)


def _cpu_overrides(device: torch.device) -> list[str]:
    return ["trainer.bf16=false", "+trainer.use_cpu=true"] if device.type == "cpu" else []


def _load_reference(overrides: list[str], regen_path: str | Path, device: torch.device):
    from src.edit_regen.config import (
        args_from_config,
        compose_config,
        with_run_model_config,
    )
    from src.edit_regen.evaluation.regen.configured import load_evaluation_model

    config = compose_config("evaluate", overrides)
    config = with_run_model_config(config, overrides=overrides)
    model_args, _, training_args = args_from_config(config)
    reference, _, _ = load_evaluation_model(
        config, model_args=model_args, training_args=training_args, target_ckpt_path=str(regen_path), seed=42
    )
    return reference.to(device).eval()


def _verify_batch(exported: ReGenModel, device: torch.device):
    input_ids, attention_mask = _pad_rows(
        exported._tokenize_documents(list(VERIFY_DOCUMENTS)), exported.config.pad_token_id, device, left=True
    )
    encoded = exported.profile_tokenizer(
        list(VERIFY_PROFILES), add_special_tokens=True, padding=True, return_tensors="pt"
    )
    return input_ids, attention_mask, encoded["input_ids"].to(device), encoded["attention_mask"].to(device)


def _regeneration_report(exported, result) -> dict[str, Any]:
    """Describe what the exported model did at its default threshold."""
    return {
        "edits_at_0.5": [len(edits) for edits in result.edits],
        "texts_at_0.5": exported.tokenizer.batch_decode(
            [ids[mask.bool()].tolist() for ids, mask in zip(result.output_ids, result.output_attention_mask)],
            skip_special_tokens=True,
        ),
    }


def _compare_regeneration(exported, reference, input_ids, attention_mask, document, run_exported, run_reference) -> None:
    """Token-exact rows and identical copy masks at three thresholds, in document coordinates."""
    for copy_thr in (0.5, 0.25, 0.75):
        reference_rows, reference_edit = run_reference(copy_thr)
        result = run_exported(copy_thr)
        for row in range(input_ids.shape[0]):
            exported_row = result.output_ids[row][result.output_attention_mask[row].bool()].tolist()
            if exported_row != reference_rows[row]:
                raise AssertionError(f"regenerated tokens differ at copy_thr={copy_thr}, row {row}")
            exported_copy = result.copy_mask[row][result.attention_mask[row].bool()]
            if not torch.equal(exported_copy, ~reference_edit[row][document[row]]):
                raise AssertionError(f"copy masks differ at copy_thr={copy_thr}, row {row}")


def _compare_gate(probabilities: torch.Tensor, reference_probabilities: torch.Tensor, document: torch.Tensor, report: dict) -> None:
    report["gate_max_abs_diff"] = float((probabilities - reference_probabilities)[document].abs().max())
    report["gate_exact_match_rate"] = float((probabilities == reference_probabilities)[document].float().mean())
    if report["gate_max_abs_diff"] > 1e-2:
        raise AssertionError(f"copy probabilities differ: {report['gate_max_abs_diff']}")


def verify_regen(
    exported: ReGenModel, regen_path: str | Path, device: torch.device, *, local_vae_path: str | Path | None = None
) -> dict[str, Any]:
    """Compare latents, gate probabilities and regenerated tokens with the training-time ReGen."""
    regen_metadata = load_metadata(regen_path)
    # Any preset composing `profile_conditioned_regen_qwen3` will do: the
    # evaluator rebuilds every model.* section from the run's own
    # resolved_config.yaml, so the preset decides nothing but which stack is
    # instantiated. The warmup is the one that still names that stack.
    overrides = [
        "preset=regen/replacement_warmup",
        f"model.architecture.upsample_factor={int(exported.config.upsample_factor)}",
        f"evaluation.target_ckpt_path={regen_path}",
    ]
    if regen_metadata.get("decoder_state") == "merged_prior_explicit_lora":
        # A trained checkpoint normally skips replaying the fresh_loras merge (it
        # already has weights); this decoder_state means the checkpoint's base
        # assumes that merge, so evaluation must select a fresh_loras trainable
        # group to have it replayed (see models/factory.py's merges_prior_lora).
        overrides.append(f"model.architecture.initialization_ckpt_path={local_vae_path}")
        trainable_group = {
            ("fresh_loras", "copy_gate"): "fresh_loras_copy_gate",
            ("fresh_loras", "copy_gate", "frame_expand"): "fresh_loras_heads",
        }[tuple(regen_metadata["trainable_components"])]
        overrides.append(f"model/trainable={trainable_group}")
    reference = _load_reference(overrides + _cpu_overrides(device), regen_path, device)
    input_ids, attention_mask, profile_ids, profile_mask = _verify_batch(exported, device)
    valid = attention_mask.bool()
    report: dict[str, Any] = {
        "objective": str(exported.config.replacement_objective),
        "upsample_factor": int(exported.config.upsample_factor),
        "verified_against_training_code": True,
    }
    with torch.no_grad():
        reference_code = reference.encoder(profile_ids, profile_mask)
        reference_latents = reference.posterior(reference_code, sample=False).mean
        # The exported encoder may come from a different VAE than the ReGen checkpoint's copy;
        # the decoder-side parity below therefore feeds the reference latents to both models.
        latents = exported.encode_profiles(profile_ids, profile_mask)
        report["latent_max_abs_diff_vs_regen_encoder"] = float((latents - reference_latents).abs().max())
        if exported.config.source_checkpoints.get("vae_lineage_matched", True) and not torch.allclose(
            latents, reference_latents, atol=1e-4, rtol=1e-4
        ):
            raise AssertionError(f"profile latents differ: {report['latent_max_abs_diff_vs_regen_encoder']}")
        latents = reference_latents

        hidden = exported._backbone(input_ids, attention_mask, exported.projector(latents))
        probabilities = exported.copy_gate(hidden).squeeze(-1).sigmoid().float()
        reference_hidden = reference.forward_backbone(
            input_ids=input_ids, attention_mask=attention_mask, profile_code=reference_code
        )
        reference_probabilities = reference.copy_gate(reference_hidden).squeeze(-1).sigmoid().float()
        _compare_gate(probabilities, reference_probabilities, valid, report)
        _compare_regeneration(
            exported,
            reference,
            input_ids,
            attention_mask,
            valid,
            lambda thr: exported(input_ids, attention_mask, latents, copy_thr=thr),
            lambda thr: reference.generate(input_ids, attention_mask, profile_ids, profile_mask, copy_threshold=thr),
        )
        report["regenerate_rows_checked"] = 3 * input_ids.shape[0]
        report.update(_regeneration_report(exported, exported(input_ids, attention_mask, latents)))
    del reference
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


def verify_ddim(
    exported: ReGenModel, ddim_path: str | Path, vae_path: str | Path | None, device: torch.device
) -> dict[str, Any]:
    """Compare DDIM samples with the training-time sampler, then regenerate under sampled profiles."""
    from src.edit_regen import models
    from src.edit_regen.config import args_from_config, compose_config, profile_ddim_config_from_config

    provenance = exported.config.source_checkpoints
    vae_path = Path(vae_path) if vae_path is not None else Path(provenance["vae_checkpoint"])
    if sha256_file(vae_path) != provenance["vae_sha256"]:
        raise ValueError(f"{vae_path} is not the VAE the exported encoder and DDIM come from")
    overrides = [
        "preset=ddim/vae",
        f"model.architecture.vae_checkpoint_path={vae_path}",
        f"model.architecture.pretrained_ckpt_path={ddim_path}",
        f"model.ddim.latent_slots={exported.config.latent_slots}",
        f"model.ddim.depth={exported.config.ddim_depth}",
        f"model.ddim.model_width={exported.config.ddim_model_width}",
    ] + _cpu_overrides(device)
    config = compose_config("train", overrides)
    model_args, _, training_args = args_from_config(config)
    reference, _ = models.load_model_and_tokenizer(
        model_args, training_args, profile_ddim_config=profile_ddim_config_from_config(config)
    )
    reference = reference.to(device).eval()
    generator = torch.Generator().manual_seed(7)
    counts, totals = exported.ddim.layout_prior.sample(6, generator)
    noise = torch.randn(6, exported.config.latent_slots, exported.config.latent_dim, generator=generator).to(device)
    report: dict[str, Any] = {}
    with torch.no_grad():
        input_ids, attention_mask, profile_ids, profile_mask = _verify_batch(exported, device)
        latents = exported.encode_profiles(profile_ids, profile_mask)
        reference_latents = reference.encode_target(profile_ids, profile_mask)
        report["latent_max_abs_diff_vs_vae"] = float((latents - reference_latents).abs().max())
        if not torch.allclose(latents, reference_latents, atol=1e-4, rtol=1e-4):
            raise AssertionError(f"encoder/posterior latents differ from the VAE: {report['latent_max_abs_diff_vs_vae']}")
        sampled = exported.sample_profiles(6, layout_counts=counts, total_lengths=totals, initial_noise=noise)
        reference_sampled = reference.sample(counts.to(device), totals.to(device), initial_noise=noise)
        report["ddim_max_abs_diff"] = float((sampled - reference_sampled).abs().max())
        if not torch.allclose(sampled, reference_sampled, atol=1e-3, rtol=1e-3):
            raise AssertionError(f"DDIM samples differ: {report['ddim_max_abs_diff']}")
        result = exported(input_ids, attention_mask, sampled[: input_ids.shape[0]])
        report["sampled_mode_edits"] = [len(edits) for edits in result.edits]
    del reference
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


def verify_export(
    output: str | Path,
    *,
    regen_path: str | Path = DEFAULT_REGEN,
    ddim_path: str | Path = DEFAULT_DDIM,
    vae_path: str | Path | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Compare the exported ReGen with the training-time implementation; raise on mismatch."""
    device = torch.device(device)
    exported = ReGenModel.from_pretrained(str(output)).to(device).eval()
    if vae_path is None:
        ddim_metadata, _ = load_ddim(ddim_path)
        vae_path = local_vae_path(ddim_metadata)
    report = verify_regen(exported, regen_path, device, local_vae_path=vae_path)
    report.update(verify_ddim(exported, ddim_path, vae_path, device))
    return report


def _verify_text_batch(exported: ReGenTextModel, device: torch.device):
    """``[profile, EOS, document, EOS]`` rows, left-padded: the contract the model builds itself."""
    prefixes = exported.tokenize_profiles(list(VERIFY_PROFILES))
    documents = exported._tokenize_documents(list(VERIFY_DOCUMENTS))
    rows = [[*prefix, *document] for prefix, document in zip(prefixes, documents)]
    return _pad_rows(rows, exported.config.pad_token_id, device, left=True)


def verify_text_regen(exported: ReGenTextModel, regen_path: str | Path, device: torch.device) -> dict[str, Any]:
    """Compare the document mask, gate probabilities and regenerated tokens with the training-time text ReGen."""
    regen_metadata = load_metadata(regen_path)
    trainable_group = {
        ("full_decoder", "copy_gate", "frame_expand"): "full_decoder_heads",
        ("loras", "copy_gate", "frame_expand"): "loras_heads",
    }[tuple(regen_metadata["trainable_components"])]
    overrides = [
        "preset=regen/text_profile_ctc",
        f"model/trainable={trainable_group}",
        f"model.architecture.upsample_factor={int(exported.config.upsample_factor)}",
        f"evaluation.target_ckpt_path={regen_path}",
    ]
    lora = regen_metadata.get("lora_topology")
    if lora and trainable_group == "loras_heads":
        # Leaf values, not the group name: a rank the preset did not choose stays pinned.
        overrides += [f"model.lora.rank={int(lora['rank'])}", f"model.lora.alpha={float(lora['alpha'])}"]
    reference = _load_reference(overrides + _cpu_overrides(device), regen_path, device)
    input_ids, attention_mask = _verify_text_batch(exported, device)
    report: dict[str, Any] = {
        "objective": str(exported.config.replacement_objective),
        "upsample_factor": int(exported.config.upsample_factor),
        "verified_against_training_code": True,
    }
    with torch.no_grad():
        document = exported.document_mask(input_ids, attention_mask)
        if not torch.equal(document, reference.document_mask(input_ids, attention_mask)):
            raise AssertionError("document masks differ")
        hidden = exported._backbone(input_ids, attention_mask)
        probabilities = exported.copy_gate(hidden).squeeze(-1).sigmoid().float()
        reference_hidden = reference.forward_backbone(input_ids=input_ids, attention_mask=attention_mask)
        reference_probabilities = reference.copy_gate(reference_hidden).squeeze(-1).sigmoid().float()
        _compare_gate(probabilities, reference_probabilities, document, report)
        _compare_regeneration(
            exported,
            reference,
            input_ids,
            attention_mask,
            document,
            lambda thr: exported(input_ids, attention_mask, copy_thr=thr),
            lambda thr: reference.generate(input_ids, attention_mask, copy_threshold=thr),
        )
        report["regenerate_rows_checked"] = 3 * input_ids.shape[0]
        report.update(_regeneration_report(exported, exported(input_ids, attention_mask)))
    del reference
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


def verify_profile_pool(exported: ReGenTextModel) -> dict[str, Any]:
    """Draw pool profiles through the exported model and regenerate under them."""
    eos = int(exported.config.profile_separator_id)
    rows = exported.sample_profile_ids(8, generator=torch.Generator().manual_seed(7))
    again = exported.sample_profile_ids(8, generator=torch.Generator().manual_seed(7))
    if rows != again:
        raise AssertionError("pool draws are not reproducible under a seeded generator")
    texts = exported.tokenizer.batch_decode([row[:-1] for row in rows], skip_special_tokens=True)
    for row, text in zip(rows, texts):
        if row[-1] != eos or eos in row[:-1]:
            raise AssertionError("a pool profile is not closed by exactly one EOS")
        if not text.startswith(f"{exported.config.profile_fields[0]}:"):
            raise AssertionError(f"a pool profile does not start with the first field: {text[:40]!r}")
    required = ["national_id", "passport"]
    constrained = exported.sample_profile_ids(4, required_fields=required, generator=torch.Generator().manual_seed(11))
    for text in exported.tokenizer.batch_decode([row[:-1] for row in constrained], skip_special_tokens=True):
        if any(f"{name}:" not in text for name in required):
            raise AssertionError(f"a required field is missing from a constrained draw: {text[:60]!r}")
    result = exported.regenerate(list(VERIFY_DOCUMENTS), sample_profiles=True, generator=torch.Generator().manual_seed(3))
    return {
        "pool_rows": len(exported.profile_pool),
        "pool_draws_checked": len(rows) + len(constrained),
        "pool_profile_texts": texts[:2],
        "sampled_mode_profiles": result.profile_texts,
        "sampled_mode_edits": [len(edits) for edits in result.edits],
        "sampled_mode_texts": result.texts,
    }


def verify_text_export(output: str | Path, *, regen_path: str | Path = DEFAULT_TEXT_REGEN, device: str = "cpu") -> dict[str, Any]:
    """Compare the exported ReGen-Text with the training-time implementation; raise on mismatch."""
    device = torch.device(device)
    exported = ReGenTextModel.from_pretrained(str(output)).to(device).eval()
    report = verify_text_regen(exported, regen_path, device)
    report.update(verify_profile_pool(exported))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--regen", default=DEFAULT_REGEN, help=f"ReGen model.pth ({LATENT_CHECKPOINT_TYPE} or {TEXT_CHECKPOINT_TYPE}); the variant follows its checkpoint_type")
    parser.add_argument("--ddim", default=None, help=f"ReGen only: vae_profile_ddim model.pth (4 slots, 21 fields; default {DEFAULT_DDIM})")
    parser.add_argument("--vae", default=None, help="ReGen only: VAE model.pth whose encoder/posterior are exported; must be the DDIM's source VAE (default: locate it by run name and sha256)")
    parser.add_argument("--allow-vae-mismatch", action="store_true", help="ReGen only: allow a VAE other than the one ReGen's projector and LoRAs were warm-started from")
    parser.add_argument("--pool-cache", default=DEFAULT_POOL, help="10M pool cache root: layout prior for ReGen, profile pool for ReGen-Text")
    parser.add_argument("--layout-rows", type=int, default=None, help="ReGen only: cap on pool rows used for the layout prior")
    parser.add_argument("--output", default=None, help=f"output directory (default {DEFAULT_OUTPUT} or {DEFAULT_TEXT_OUTPUT})")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-verify", action="store_true", help="skip the parity check against the training code")
    args = parser.parse_args(argv)
    for path in (args.regen, *([args.ddim] if args.ddim else []), *([args.vae] if args.vae else [])):
        if not Path(path).is_file():
            print(f"missing checkpoint: {path}", file=sys.stderr)
            return 2
    if is_text_checkpoint(load_metadata(args.regen)):
        if args.ddim or args.vae or args.allow_vae_mismatch or args.layout_rows is not None:
            parser.error("--ddim, --vae, --allow-vae-mismatch and --layout-rows apply to the latent-conditioned ReGen only")
        output = export_text(regen_path=args.regen, pool_cache=args.pool_cache, output=args.output or DEFAULT_TEXT_OUTPUT)
        if not args.no_verify:
            print(json.dumps(verify_text_export(output, regen_path=args.regen, device=args.device), indent=2))
        return 0
    ddim = args.ddim or DEFAULT_DDIM
    output = export_latent(
        regen_path=args.regen,
        ddim_path=ddim,
        pool_cache=args.pool_cache,
        output=args.output or DEFAULT_OUTPUT,
        vae_path=args.vae,
        layout_rows=args.layout_rows,
        allow_vae_mismatch=args.allow_vae_mismatch,
    )
    if not args.no_verify:
        report = verify_export(output, regen_path=args.regen, ddim_path=ddim, vae_path=args.vae, device=args.device)
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
