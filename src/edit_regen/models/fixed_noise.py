"""Fixed empirical-scale latent noise for profile denoising continuation."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import Tensor


@dataclass(frozen=True)
class FixedNoiseStatistics:
    coordinate_mean: Tensor
    coordinate_std: Tensor
    profile_count: int
    path: Path
    sha256: str
    source_artifact_sha256: str | None = None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_fixed_noise_statistics(
    path: str | Path,
    *,
    expected_dimension: int,
) -> FixedNoiseStatistics:
    """Load strictly validated FP32 coordinate statistics from JSON/safetensors."""
    source = Path(path).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Fixed-noise statistics not found: {source}")
    if source.suffix == ".safetensors":
        payload = load_file(str(source), device="cpu")
        try:
            mean = payload["coordinate_mean"]
            std = payload["coordinate_std"]
        except KeyError as error:
            raise ValueError("Statistics artifact lacks coordinate_mean/std") from error
        count_tensor = payload.get("profile_count")
        profile_count = int(count_tensor.item()) if count_tensor is not None else 0
        source_artifact_sha256 = None
    elif source.suffix == ".json":
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Cannot read fixed-noise statistics: {error}") from error
        if not isinstance(payload, dict):
            raise ValueError("Statistics JSON must contain an object")
        try:
            mean = torch.tensor(payload["coordinate_mean"], dtype=torch.float32)
            std = torch.tensor(payload["coordinate_std"], dtype=torch.float32)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Statistics JSON lacks numeric coordinate_mean/std") from error
        profile_count = int(payload.get("profile_count", 0))
        raw_source_hash = payload.get("source_artifact_sha256")
        source_artifact_sha256 = (
            str(raw_source_hash) if raw_source_hash is not None else None
        )
    else:
        raise ValueError("Fixed-noise statistics must be JSON or safetensors")

    mean = torch.as_tensor(mean, dtype=torch.float32).flatten().contiguous()
    std = torch.as_tensor(std, dtype=torch.float32).flatten().contiguous()
    expected_shape = (int(expected_dimension),)
    if mean.shape != expected_shape or std.shape != expected_shape:
        raise ValueError(
            f"Statistics must have shape {expected_shape}; "
            f"got {tuple(mean.shape)} and {tuple(std.shape)}"
        )
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
        raise ValueError("Fixed-noise statistics must be finite")
    if not std.gt(0).all():
        raise ValueError("Every fixed-noise coordinate scale must be positive")
    if profile_count < 0:
        raise ValueError("profile_count must be non-negative")
    if source_artifact_sha256 is not None and (
        len(source_artifact_sha256) != 64
        or any(value not in "0123456789abcdef" for value in source_artifact_sha256)
    ):
        raise ValueError("source_artifact_sha256 must be a lowercase SHA-256")
    return FixedNoiseStatistics(
        coordinate_mean=mean,
        coordinate_std=std,
        profile_count=profile_count,
        path=source,
        sha256=_sha256_file(source),
        source_artifact_sha256=source_artifact_sha256,
    )


def fixed_noise_scale_for_step(
    global_step: int,
    *,
    target_scale: float,
    ramp_steps: int,
) -> float:
    """Ramp from exact zero to target over optimizer steps, then hold target."""
    if isinstance(global_step, bool) or int(global_step) < 0:
        raise ValueError("global_step must be a non-negative integer")
    target_scale = float(target_scale)
    if not math.isfinite(target_scale) or target_scale < 0:
        raise ValueError("target_scale must be finite and non-negative")
    if isinstance(ramp_steps, bool) or int(ramp_steps) < 2:
        raise ValueError("ramp_steps must be an integer of at least two")
    fraction = min(int(global_step), int(ramp_steps) - 1) / (int(ramp_steps) - 1)
    return target_scale * fraction


def apply_fixed_empirical_noise(
    encoded: Tensor,
    coordinate_std: Tensor,
    *,
    scale: float,
    epsilon: Tensor | None = None,
) -> Tensor:
    """Return h + scale*s*epsilon with all latent arithmetic in FP32."""
    scale = float(scale)
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("scale must be finite and non-negative")
    if encoded.ndim != 3:
        raise ValueError(
            "encoded must have shape [batch, slots, latent_dimension]"
        )
    std = torch.as_tensor(
        coordinate_std,
        dtype=torch.float32,
        device=encoded.device,
    ).flatten()
    if std.shape != (encoded.shape[-1],) or not std.gt(0).all():
        raise ValueError("coordinate_std is incompatible with encoded states")
    encoded_fp32 = encoded.float()
    if scale == 0.0:
        return encoded_fp32
    if epsilon is None:
        epsilon = torch.randn_like(encoded_fp32)
    else:
        epsilon = torch.as_tensor(
            epsilon,
            dtype=torch.float32,
            device=encoded.device,
        )
        if epsilon.shape != encoded.shape:
            raise ValueError("epsilon must match encoded")
    if not torch.isfinite(epsilon).all():
        raise ValueError("epsilon must be finite")
    return encoded_fp32 + scale * std * epsilon


__all__ = [
    "FixedNoiseStatistics",
    "apply_fixed_empirical_noise",
    "fixed_noise_scale_for_step",
    "load_fixed_noise_statistics",
]
