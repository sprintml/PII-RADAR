"""Canonical serialization for trained Edit ReGen model state."""

from __future__ import annotations

import os
import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

MODEL_CHECKPOINT_FILENAME = "model.pth"


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 of one local artifact."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_dict_sha256(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Hash names, dtypes, shapes, and exact tensor bytes deterministically."""
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def checkpoint_component_hashes(
    state_dict: Mapping[str, torch.Tensor],
) -> dict[str, str]:
    """Hash each adapter component independently for v4 integrity checks."""
    components = {
        "encoder": {
            name: value for name, value in state_dict.items() if name.startswith("encoder.")
        },
        "projector": {
            name: value for name, value in state_dict.items() if name.startswith("projector.")
        },
        "posterior": {
            name: value for name, value in state_dict.items() if name.startswith("posterior.")
        },
        "canvas": {
            name: value
            for name, value in state_dict.items()
            if name == "canvas_embedding"
        },
        "decoder_lora": {
            name: value
            for name, value in state_dict.items()
            if name.startswith("decoder.")
            and (name.endswith(".lora_A") or name.endswith(".lora_B"))
        },
        "fixed_noise_statistics": {
            name: value
            for name, value in state_dict.items()
            if name in {
                "fixed_noise_coordinate_mean",
                "fixed_noise_coordinate_std",
            }
        },
    }
    return {
        name: state_dict_sha256(values)
        for name, values in components.items()
        if values
    }


def validate_component_hashes(
    metadata: Mapping[str, object],
    state_dict: Mapping[str, torch.Tensor],
    components: Sequence[str],
) -> dict[str, str]:
    """Recompute and verify a subset of an adapter checkpoint's component hashes."""
    stored = metadata.get("component_hashes")
    if not isinstance(stored, Mapping):
        raise ValueError("Source checkpoint has no component hashes")
    actual: dict[str, str] = {}
    for component in components:
        prefix = f"{component}."
        selected = {
            name: value
            for name, value in state_dict.items()
            if name.startswith(prefix)
            or (component == "canvas" and name == "canvas_embedding")
            or (
                component == "decoder_lora"
                and name.startswith("decoder.")
                and (name.endswith(".lora_A") or name.endswith(".lora_B"))
            )
        }
        if not selected:
            raise ValueError(f"Source checkpoint component {component!r} is empty")
        actual[component] = state_dict_sha256(selected)
        if stored.get(component) != actual[component]:
            raise ValueError(f"Source checkpoint {component} component hash is invalid")
    return actual


def resolve_model_checkpoint(checkpoint_path: str | Path) -> Path:
    """Resolve a checkpoint file or directory under the ``model.pth`` contract."""
    path = Path(checkpoint_path)
    if path.name == MODEL_CHECKPOINT_FILENAME:
        candidate = path
    elif path.is_dir():
        candidate = path / MODEL_CHECKPOINT_FILENAME
    elif path.is_file() or path.suffix:
        raise ValueError(
            f"Model checkpoints must be named {MODEL_CHECKPOINT_FILENAME!r}: {path}"
        )
    else:
        candidate = path / MODEL_CHECKPOINT_FILENAME

    if not candidate.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {candidate}")
    return candidate


def save_model_checkpoint(model, output_dir: str | Path) -> Path:
    """Atomically save a full model or an adapter-aware checkpoint."""
    destination = Path(output_dir) / MODEL_CHECKPOINT_FILENAME
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(f"{destination.suffix}.tmp")
    checkpoint_state = getattr(model, "checkpoint_state_dict", None)
    checkpoint_metadata = getattr(model, "checkpoint_metadata", None)
    if callable(checkpoint_state) and callable(checkpoint_metadata):
        state_dict = checkpoint_state()
        metadata = dict(checkpoint_metadata())
        if (
            metadata.get("checkpoint_type") == "profile_encoder_decoder_adapter"
            and metadata.get("format_version") in {4, 5}
        ) or (
            metadata.get("checkpoint_type")
            == "variational_profile_encoder_decoder_adapter"
            and metadata.get("format_version") in {1, 2}
        ):
            metadata["component_hashes"] = checkpoint_component_hashes(state_dict)
        if metadata.get("checkpoint_type") == "profile_conditioned_regen":
            metadata["state_dict_sha256"] = state_dict_sha256(state_dict)
        if metadata.get("checkpoint_type") == "vae_profile_ddim":
            metadata["state_dict_sha256"] = state_dict_sha256(state_dict)
        if metadata.get("checkpoint_type") == "deterministic_profile_ddim":
            metadata["state_dict_sha256"] = state_dict_sha256(state_dict)
        payload = {
            "metadata": metadata,
            "state_dict": {
                name: tensor.detach().cpu() for name, tensor in state_dict.items()
            },
        }
    else:
        payload = {
            name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
        }
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def load_model_checkpoint(model, checkpoint_path: str | Path) -> Path:
    """Load a canonical checkpoint into a compatible model and return its path."""
    path = resolve_model_checkpoint(checkpoint_path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError(f"Checkpoint {path} does not contain a state dictionary")

    adapter_checkpoint = "metadata" in payload or "state_dict" in payload
    if adapter_checkpoint:
        metadata = payload.get("metadata")
        state_dict = payload.get("state_dict")
        if not isinstance(metadata, Mapping) or not isinstance(state_dict, dict):
            raise TypeError(f"Adapter checkpoint {path} has an invalid envelope")
        prepare = getattr(model, "prepare_checkpoint_load", None)
        if callable(prepare):
            if metadata.get("checkpoint_type") == "profile_conditioned_regen" and metadata.get("format_version") == 3:
                if metadata.get("state_dict_sha256") != state_dict_sha256(state_dict):
                    raise ValueError("Conditioned ReGen checkpoint hash is invalid")
            prepare(metadata)
        current_metadata = getattr(model, "checkpoint_metadata", None)
        current_state = getattr(model, "checkpoint_state_dict", None)
        if not callable(current_metadata) or not callable(current_state):
            raise ValueError(
                f"Adapter checkpoint {path} requires a compatible adapter model"
            )
        expected_metadata = dict(current_metadata())
        comparison_metadata = dict(metadata)
        version = comparison_metadata.get("format_version")
        checkpoint_type = comparison_metadata.get("checkpoint_type")
        if (
            checkpoint_type == "variational_profile_encoder_decoder_adapter"
            and version in {1, 2}
        ):
            stored_hashes = comparison_metadata.get("component_hashes")
            actual_hashes = checkpoint_component_hashes(state_dict)
            if stored_hashes != actual_hashes:
                raise ValueError(
                    "Variational adapter checkpoint component hashes are invalid: "
                    f"stored={stored_hashes}, actual={actual_hashes}"
                )
            if version == 1:
                comparison_metadata["format_version"] = expected_metadata.get(
                    "format_version"
                )
                topology = comparison_metadata.get("encoder_topology")
                if isinstance(topology, Mapping):
                    topology = dict(topology)
                    topology.setdefault("output_slots", 1)
                    comparison_metadata["encoder_topology"] = topology
                posterior = comparison_metadata.get("posterior_topology")
                if isinstance(posterior, Mapping):
                    posterior = dict(posterior)
                    posterior.setdefault("slots", 1)
                    comparison_metadata["posterior_topology"] = posterior
            identity_keys = tuple(
                key
                for key in expected_metadata
                if key not in {"component_hashes", "initialization_ancestry"}
            )
        elif checkpoint_type != "profile_encoder_decoder_adapter":
            if checkpoint_type == "vae_profile_ddim" and version in {1, 2}:
                actual_hash = state_dict_sha256(state_dict)
                if comparison_metadata.get("state_dict_sha256") != actual_hash:
                    raise ValueError("Profile DDIM checkpoint hash is invalid")
                if version == 1:
                    comparison_metadata["format_version"] = expected_metadata.get(
                        "format_version"
                    )
                    comparison_metadata.setdefault("latent_slots", 1)
                identity_keys = tuple(
                    key
                    for key in expected_metadata
                    if key not in {"state_dict_sha256", "source_vae_checkpoint"}
                )
            elif checkpoint_type == "deterministic_profile_ddim" and version in {1}:
                actual_hash = state_dict_sha256(state_dict)
                if comparison_metadata.get("state_dict_sha256") != actual_hash:
                    raise ValueError("Deterministic profile DDIM checkpoint hash is invalid")
                identity_keys = tuple(
                    key
                    for key in expected_metadata
                    if key not in {"state_dict_sha256", "source_checkpoint"}
                )
            elif checkpoint_type == "profile_conditioned_regen" and version in {1, 2, 3}:
                actual_hash = state_dict_sha256(state_dict)
                if comparison_metadata.get("state_dict_sha256") != actual_hash:
                    raise ValueError("Conditioned ReGen checkpoint hash is invalid")
                if version == 1:
                    comparison_metadata["format_version"] = expected_metadata.get(
                        "format_version"
                    )
                    comparison_metadata.setdefault("encoder_kind", "modernbert")
                    comparison_metadata.setdefault("encoder_output_slots", 1)
                    comparison_metadata.setdefault("qformer_topology", None)
                identity_keys = tuple(
                    key
                    for key in expected_metadata
                    if key not in {
                        "initialization_ancestry",
                        "trainable_components",
                        "state_dict_sha256",
                    }
                )
            else:
                identity_keys = tuple(expected_metadata)
        elif version in {4, 5}:
            stored_hashes = comparison_metadata.get("component_hashes")
            actual_hashes = checkpoint_component_hashes(state_dict)
            if stored_hashes != actual_hashes:
                raise ValueError(
                    f"Adapter checkpoint component hashes are invalid: "
                    f"stored={stored_hashes}, actual={actual_hashes}"
                )
            if version == 4:
                comparison_metadata["format_version"] = expected_metadata.get(
                    "format_version"
                )
                topology = comparison_metadata.get("encoder_topology")
                if isinstance(topology, Mapping):
                    topology = dict(topology)
                    topology.setdefault("output_slots", 1)
                    comparison_metadata["encoder_topology"] = topology
            identity_keys = tuple(
                key
                for key in expected_metadata
                if key not in {"component_hashes", "initialization_ancestry"}
            )
        elif version == 3:
            if comparison_metadata.get("decoder_is_causal") is None:
                comparison_metadata["decoder_is_causal"] = False
            if expected_metadata.get("encoder_kind") != "scratch":
                raise ValueError("Legacy-v3 adapters can only restore scratch encoders")
            if expected_metadata.get("lora_topology", {}).get("rank", 0) != 0:
                raise ValueError("Legacy-v3 adapters cannot restore decoder LoRA")
            identity_keys = (
                "checkpoint_type",
                "base_model_name_or_path",
                "tokenizer_fingerprint",
                "profile_serialization",
                "trainable_dtype",
                "decoder_is_causal",
            )
        else:
            raise ValueError(
                f"Unsupported profile adapter format_version={version!r}"
            )
        mismatches = {
            key: (comparison_metadata.get(key), expected_metadata.get(key))
            for key in identity_keys
            if comparison_metadata.get(key) != expected_metadata.get(key)
        }
        if mismatches:
            raise ValueError(
                f"Adapter checkpoint metadata does not match the selected model: "
                f"{mismatches}"
            )
        expected_keys = set(current_state())
        actual_keys = set(state_dict)
        if actual_keys != expected_keys:
            raise ValueError(
                "Adapter checkpoint keys do not match the selected model; "
                f"missing={sorted(expected_keys - actual_keys)}, "
                f"unexpected={sorted(actual_keys - expected_keys)}"
            )
    else:
        state_dict = payload

    matched = set(state_dict).intersection(model.state_dict())
    if not matched:
        raise ValueError(
            f"No checkpoint keys from {path} match the selected model; "
            f"examples: {list(state_dict)[:10]}"
        )
    incompatible = model.load_state_dict(state_dict, strict=False)
    if adapter_checkpoint and (
        (
            metadata.get("checkpoint_type") == "profile_encoder_decoder_adapter"
            and metadata.get("format_version") in {4, 5}
        )
        or metadata.get("checkpoint_type")
        == "variational_profile_encoder_decoder_adapter"
    ):
        setattr(
            model,
            "initialization_ancestry",
            dict(metadata.get("initialization_ancestry") or {}),
        )
    elif adapter_checkpoint and metadata.get("checkpoint_type") == (
        "profile_conditioned_regen"
    ):
        setattr(
            model,
            "initialization_ancestry",
            dict(metadata.get("initialization_ancestry") or {}),
        )
    print(f"Initialized model from checkpoint: {path}")
    print(f"  Matched keys: {len(matched)}")
    print(f"  Missing keys: {len(incompatible.missing_keys)}")
    print(f"  Unexpected keys: {len(incompatible.unexpected_keys)}")
    return path


def warm_start_model_checkpoint(
    model,
    checkpoint_path: str | Path,
    *,
    allow_attention_mode_change: bool = True,
) -> dict[str, object]:
    """Selectively transfer encoder, projector, and canvas without LoRA/state."""
    path = resolve_model_checkpoint(checkpoint_path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError(f"Checkpoint {path} does not contain a mapping")
    metadata = payload.get("metadata")
    state_dict = payload.get("state_dict")
    if not isinstance(metadata, Mapping) or not isinstance(state_dict, dict):
        raise ValueError("Selective warm-start requires an adapter checkpoint")
    if metadata.get("format_version") not in {3, 4, 5}:
        raise ValueError("Selective warm-start supports legacy-v3 and v4/v5 adapters")
    current_metadata = dict(model.checkpoint_metadata())
    if metadata.get("format_version") in {4, 5}:
        source_hashes = metadata.get("component_hashes")
        if source_hashes != checkpoint_component_hashes(state_dict):
            raise ValueError("Warm-start source component hashes are invalid")
        for key in (
            "checkpoint_type",
            "base_model_name_or_path",
            "qwen_revision",
            "profile_serialization",
            "encoder_kind",
            "encoder_repository",
            "encoder_revision",
            "encoder_pooling",
            "encoder_tokenizer_fingerprint",
            "projector_topology",
        ):
            if metadata.get(key) != current_metadata.get(key):
                raise ValueError(
                    f"Warm-start identity mismatch for {key}: "
                    f"{metadata.get(key)!r} != {current_metadata.get(key)!r}"
                )
        if not allow_attention_mode_change and (
            metadata.get("qwen_attention_mode")
            != current_metadata.get("qwen_attention_mode")
        ):
            raise ValueError("Warm-start decoder attention mode differs")
    elif current_metadata.get("encoder_kind") != "scratch":
        raise ValueError("A legacy-v3 adapter can only warm-start scratch")

    transfer = {
        name: value
        for name, value in state_dict.items()
        if name.startswith("encoder.")
        or name.startswith("projector.")
        or name == "canvas_embedding"
    }
    expected = {
        name
        for name in model.checkpoint_state_dict()
        if name.startswith("encoder.")
        or name.startswith("projector.")
        or name == "canvas_embedding"
    }
    if set(transfer) != expected:
        raise ValueError(
            "Warm-start adapter keys do not match destination; "
            f"missing={sorted(expected - set(transfer))}, "
            f"unexpected={sorted(set(transfer) - expected)}"
        )
    incompatible = model.load_state_dict(transfer, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(
            f"Warm-start produced unexpected keys: {incompatible.unexpected_keys}"
        )
    ancestry = {
        "operation": "selective_warm_start",
        "source_checkpoint": str(path.resolve()),
        "source_sha256": sha256_file(path),
        "source_format_version": metadata.get("format_version"),
        "source_attention_mode": metadata.get(
            "qwen_attention_mode",
            "causal" if metadata.get("decoder_is_causal") else "bidirectional",
        ),
        "transferred_components": ["encoder", "projector", "canvas"],
        "optimizer_transferred": False,
        "lora_transferred": False,
    }
    model.initialization_ancestry = ancestry
    return ancestry


def warm_start_variational_model_checkpoint(
    model,
    checkpoint_path: str | Path,
) -> dict[str, object]:
    """Initialize a VAE from a compatible deterministic or one-slot VAE adapter."""
    path = resolve_model_checkpoint(checkpoint_path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError(f"Checkpoint {path} does not contain a mapping")
    metadata = payload.get("metadata")
    state_dict = payload.get("state_dict")
    if not isinstance(metadata, Mapping) or not isinstance(state_dict, dict):
        raise ValueError("Variational warm-start requires an adapter checkpoint")
    source_type = metadata.get("checkpoint_type")
    source_version = metadata.get("format_version")
    deterministic_source = (
        source_type == "profile_encoder_decoder_adapter"
        and source_version in {4, 5}
    )
    variational_source = (
        source_type == "variational_profile_encoder_decoder_adapter"
        and source_version in {1, 2}
    )
    if not deterministic_source and not variational_source:
        raise ValueError(
            "Variational warm-start requires a deterministic v4/v5 or "
            "variational v1/v2 profile adapter"
        )
    if metadata.get("component_hashes") != checkpoint_component_hashes(state_dict):
        raise ValueError("Variational warm-start source component hashes are invalid")

    current_metadata = dict(model.checkpoint_metadata())
    if current_metadata.get("checkpoint_type") != (
        "variational_profile_encoder_decoder_adapter"
    ):
        raise TypeError("Warm-start destination must be a variational profile model")
    if variational_source:
        if metadata.get("encoder_kind") != "modernbert" or current_metadata.get(
            "encoder_kind"
        ) != "modernbert_qformer":
            raise ValueError(
                "Cross-topology VAE warm-start requires modernbert -> "
                "modernbert_qformer"
            )
        shared_identity = (
            "base_model_name_or_path",
            "qwen_revision",
            "qwen_source_sha256",
            "tokenizer_fingerprint",
            "profile_serialization",
            "trainable_dtype",
            "decoder_is_causal",
            "qwen_attention_mode",
            "encoder_repository",
            "encoder_revision",
            "encoder_pretrained_initialization",
            "encoder_tokenizer_fingerprint",
            "projector_topology",
            "lora_topology",
        )
        mismatches = {
            key: (metadata.get(key), current_metadata.get(key))
            for key in shared_identity
            if metadata.get(key) != current_metadata.get(key)
        }
        source_posterior = metadata.get("posterior_topology")
        destination_posterior = current_metadata.get("posterior_topology")
        if not isinstance(source_posterior, Mapping) or not isinstance(
            destination_posterior, Mapping
        ):
            mismatches["posterior_topology"] = (
                source_posterior,
                destination_posterior,
            )
        else:
            for key in (
                "input_dim",
                "intermediate_dim",
                "output_dim",
                "activation",
                "mean_parameterization",
                "scale_parameterization",
                "log_variance_init",
                "min_log_variance",
                "max_log_variance",
                "prior",
            ):
                if source_posterior.get(key) != destination_posterior.get(key):
                    mismatches[f"posterior_topology.{key}"] = (
                        source_posterior.get(key),
                        destination_posterior.get(key),
                    )
        if mismatches:
            raise ValueError(
                "Cross-topology VAE warm-start identity mismatch: "
                f"{mismatches}"
            )
        transfer = {
            name: value
            for name, value in state_dict.items()
            if name.startswith("encoder.model.")
            or name.startswith(("posterior.", "projector."))
            or name == "canvas_embedding"
            or (
                name.startswith("decoder.")
                and (name.endswith(".lora_A") or name.endswith(".lora_B"))
            )
        }
        destination_state = model.checkpoint_state_dict()
        expected = {
            name
            for name in destination_state
            if name.startswith("encoder.model.")
            or name.startswith(("posterior.", "projector."))
            or name == "canvas_embedding"
            or (
                name.startswith("decoder.")
                and (name.endswith(".lora_A") or name.endswith(".lora_B"))
            )
        }
        if set(transfer) != expected:
            raise ValueError(
                "Cross-topology VAE warm-start keys are incompatible; "
                f"missing={sorted(expected - set(transfer))}, "
                f"unexpected={sorted(set(transfer) - expected)}"
            )
        fresh = set(destination_state) - expected
        if not fresh or not all(name.startswith("encoder.qformer.") for name in fresh):
            raise ValueError("Only Q-Former parameters may remain fresh")
        incompatible = model.load_state_dict(transfer, strict=False)
        if incompatible.unexpected_keys:
            raise ValueError(
                "Cross-topology VAE warm-start produced unexpected keys: "
                f"{incompatible.unexpected_keys}"
            )
        ancestry = {
            "operation": "variational_to_qformer_warm_start",
            "source_checkpoint": str(path.resolve()),
            "source_sha256": sha256_file(path),
            "source_format_version": source_version,
            "source_attention_mode": metadata.get("qwen_attention_mode"),
            "transferred_components": [
                "modernbert",
                "posterior",
                "projector",
                "canvas",
                "decoder_lora",
            ],
            "qformer_initialized_fresh": True,
            "optimizer_transferred": False,
        }
        model.initialization_ancestry = ancestry
        return ancestry
    identity_keys = (
        "base_model_name_or_path",
        "qwen_revision",
        "qwen_source_sha256",
        "tokenizer_fingerprint",
        "profile_serialization",
        "trainable_dtype",
        "decoder_is_causal",
        "qwen_attention_mode",
        "encoder_kind",
        "encoder_repository",
        "encoder_revision",
        "encoder_pooling",
        "encoder_pretrained_initialization",
        "encoder_tokenizer_fingerprint",
        "encoder_topology",
        "projector_topology",
        "lora_topology",
    )
    mismatches = {
        key: (metadata.get(key), current_metadata.get(key))
        for key in identity_keys
        if metadata.get(key) != current_metadata.get(key)
    }
    if mismatches:
        raise ValueError(
            "Variational warm-start topology does not match the selected model: "
            f"{mismatches}"
        )

    transfer_prefixes = ("encoder.", "projector.")
    transfer = {
        name: value
        for name, value in state_dict.items()
        if name.startswith(transfer_prefixes)
        or name == "canvas_embedding"
        or (
            name.startswith("decoder.")
            and (name.endswith(".lora_A") or name.endswith(".lora_B"))
        )
    }
    destination_state = model.checkpoint_state_dict()
    expected = {
        name
        for name in destination_state
        if name.startswith(transfer_prefixes)
        or name == "canvas_embedding"
        or (
            name.startswith("decoder.")
            and (name.endswith(".lora_A") or name.endswith(".lora_B"))
        )
    }
    if set(transfer) != expected:
        raise ValueError(
            "Variational warm-start adapter keys do not match destination; "
            f"missing={sorted(expected - set(transfer))}, "
            f"unexpected={sorted(set(transfer) - expected)}"
        )
    incompatible = model.load_state_dict(transfer, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(
            "Variational warm-start produced unexpected keys: "
            f"{incompatible.unexpected_keys}"
        )
    posterior_missing = {
        name for name in destination_state if name.startswith("posterior.")
    }
    if not posterior_missing.issubset(set(incompatible.missing_keys)):
        raise ValueError("Variational posterior heads were not kept fresh")

    ancestry = {
        "operation": "deterministic_to_variational_warm_start",
        "source_checkpoint": str(path.resolve()),
        "source_sha256": sha256_file(path),
        "source_format_version": source_version,
        "source_attention_mode": metadata.get("qwen_attention_mode"),
        "transferred_components": [
            "encoder",
            "projector",
            "canvas",
            "decoder_lora",
        ],
        "posterior_initialized_fresh": True,
        "optimizer_transferred": False,
    }
    model.initialization_ancestry = ancestry
    return ancestry
