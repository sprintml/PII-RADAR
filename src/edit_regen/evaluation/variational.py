"""Streaming evaluation primitives for variational profile encoders.

The functions in this module are model-agnostic: callers provide latent states,
profile records, a collator, and a decoder.  This keeps VAE reconstruction
metrics usable by training, held-out audits, and generation experiments without
making the package depend on an experiment directory.
"""

from __future__ import annotations

import hashlib
import struct
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from src.edit_regen.data.contracts import (
    PROFILE_KEYS,
    PROFILE_TOKEN_ROLE_KEY,
    PROFILE_TOKEN_ROLE_OTHER,
    PROFILE_TOKEN_ROLE_VALUE,
)


DecodeStates = Callable[[Tensor, Tensor], Any]
CollateRecords = Callable[[Sequence[Mapping[str, Any]]], Mapping[str, Tensor]]


@dataclass(frozen=True)
class PackedProfileTargets:
    """Dense, padding-free profile targets aligned to decoder logits."""

    target_ids: Tensor
    valid_mask: Tensor
    roles: Tensor
    field_ids: Tensor
    lengths: Tensor

    @property
    def width(self) -> int:
        return int(self.target_ids.shape[1])


def _binary_mask(mask: Tensor, *, name: str) -> Tensor:
    if mask.dtype != torch.bool and not torch.all((mask == 0) | (mask == 1)):
        raise ValueError(f"{name} values must be zero or one")
    return mask.to(dtype=torch.bool)


def _pack_values(values: Tensor, valid: Tensor, width: int, fill: int) -> Tensor:
    packed = values.new_full((values.shape[0], int(width)), fill)
    positions = valid.long().cumsum(dim=1) - 1
    rows = torch.arange(values.shape[0], device=values.device).unsqueeze(1)
    rows = rows.expand_as(values)
    packed[rows[valid], positions[valid]] = values[valid]
    return packed


def pack_profile_targets(
    input_ids: Tensor,
    attention_mask: Tensor,
    roles: Tensor,
    field_ids: Tensor,
    *,
    width: int | None = None,
) -> PackedProfileTargets:
    """Remove arbitrary input padding and align profile targets densely."""

    if input_ids.ndim != 2:
        raise ValueError("input_ids must be shaped [batch, sequence]")
    if any(value.shape != input_ids.shape for value in (attention_mask, roles, field_ids)):
        raise ValueError("attention_mask, roles, and field_ids must match input_ids")
    valid = _binary_mask(attention_mask, name="attention_mask")
    lengths = valid.long().sum(dim=1)
    if not lengths.gt(0).all():
        raise ValueError("every profile must contain at least one supervised token")
    maximum = int(lengths.max().item())
    if width is None:
        width = maximum
    if isinstance(width, bool) or int(width) < maximum:
        raise ValueError(
            f"packed width {width!r} is smaller than the longest profile {maximum}"
        )
    width = int(width)
    return PackedProfileTargets(
        target_ids=_pack_values(input_ids, valid, width, -100),
        valid_mask=_pack_values(valid.long(), valid, width, 0).bool(),
        roles=_pack_values(roles, valid, width, PROFILE_TOKEN_ROLE_OTHER),
        field_ids=_pack_values(field_ids, valid, width, -1),
        lengths=lengths,
    )


def align_profile_logits(logits: Tensor, targets: PackedProfileTargets) -> Tensor:
    """Return the decoder prefix corresponding one-to-one with targets."""

    if logits.ndim != 3:
        raise ValueError("logits must be shaped [batch, sequence, vocabulary]")
    if logits.shape[0] != targets.target_ids.shape[0]:
        raise ValueError("logits and targets must have the same batch size")
    if logits.shape[1] < targets.width:
        raise ValueError("decoder logits are shorter than packed profile targets")
    return logits[:, : targets.width]


@dataclass(frozen=True)
class TokenCrossEntropy:
    token_losses: Tensor
    per_profile: Tensor
    token_sum: Tensor
    token_count: Tensor
    mean: Tensor


def mean_token_cross_entropy(
    logits: Tensor, targets: PackedProfileTargets
) -> TokenCrossEntropy:
    """Compute FP32 token CE and token-weighted aggregate summaries."""

    aligned = align_profile_logits(logits, targets).float()
    valid = targets.valid_mask
    safe_targets = targets.target_ids.masked_fill(~valid, 0)
    token_losses = F.cross_entropy(
        aligned.reshape(-1, aligned.shape[-1]),
        safe_targets.reshape(-1),
        reduction="none",
    ).reshape_as(safe_targets)
    token_losses = token_losses * valid.to(dtype=token_losses.dtype)
    counts = valid.sum(dim=1)
    per_profile = token_losses.sum(dim=1) / counts
    token_sum = token_losses.sum()
    token_count = counts.sum()
    return TokenCrossEntropy(
        token_losses=token_losses,
        per_profile=per_profile,
        token_sum=token_sum,
        token_count=token_count,
        mean=token_sum / token_count,
    )


def _as_index_list(values: Sequence[int] | Tensor) -> list[int]:
    if isinstance(values, Tensor):
        values = values.detach().cpu().tolist()
    result = [int(value) for value in values]
    if any(value < 0 for value in result):
        raise ValueError("global row indices must be non-negative")
    return result


def deterministic_draw_seed(
    base_seed: int,
    global_row: int,
    draw_index: int,
    *,
    stream: str = "latent",
) -> int:
    """Derive a stable 63-bit seed independent of batching and sharding."""

    values = (base_seed, global_row, draw_index)
    if any(isinstance(value, bool) or int(value) < 0 for value in values):
        raise ValueError("base_seed, global_row, and draw_index must be non-negative")
    if not isinstance(stream, str) or not stream:
        raise ValueError("stream must be a non-empty string")
    encoded_stream = stream.encode("utf-8")
    payload = struct.pack(
        ">QQQH", *(int(value) for value in values), len(encoded_stream)
    )
    digest = hashlib.sha256(payload + encoded_stream).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def deterministic_standard_normal(
    global_rows: Sequence[int] | Tensor,
    draw_index: int,
    width: int,
    *,
    base_seed: int,
    stream: str = "latent",
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Generate row-keyed standard-normal latents invariant to shard layout."""

    rows = _as_index_list(global_rows)
    if isinstance(width, bool) or int(width) <= 0:
        raise ValueError("width must be a positive integer")
    if isinstance(draw_index, bool) or int(draw_index) < 0:
        raise ValueError("draw_index must be non-negative")
    samples = []
    for row in rows:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(
            deterministic_draw_seed(
                base_seed,
                row,
                int(draw_index),
                stream=stream,
            )
        )
        samples.append(
            torch.randn(int(width), generator=generator, dtype=torch.float32)
        )
    if samples:
        result = torch.stack(samples)
    else:
        result = torch.empty((0, int(width)), dtype=torch.float32)
    return result.to(device=device, dtype=dtype)


class PredictionHasher:
    """Hash indexed predictions incrementally without retaining token rows."""

    def __init__(self, *, mode: str, draw_index: int = 0) -> None:
        if not mode:
            raise ValueError("prediction hash mode must be non-empty")
        if int(draw_index) < 0:
            raise ValueError("draw_index must be non-negative")
        self.mode = str(mode)
        self.draw_index = int(draw_index)
        self._digest = hashlib.sha256()
        self._last_index = -1
        self.count = 0

    def update(self, global_index: int, tokens: Tensor) -> None:
        global_index = int(global_index)
        if global_index <= self._last_index:
            raise ValueError("prediction rows must be strictly increasing")
        if tokens.ndim != 1:
            raise ValueError("one prediction hash update requires a token vector")
        values = tokens.detach().cpu().tolist()
        self._digest.update(f"{global_index}:".encode("ascii"))
        self._digest.update(",".join(str(int(value)) for value in values).encode("ascii"))
        self._digest.update(b"\n")
        self._last_index = global_index
        self.count += 1

    def hexdigest(self) -> str:
        return self._digest.hexdigest()


class LatentDisplacementAccumulator:
    """Stream displacement statistics for paired latent states."""

    _NAMES = ("l2", "rms", "relative_l2", "cosine_similarity")

    def __init__(self, *, epsilon: float = 1e-12) -> None:
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        self.epsilon = float(epsilon)
        self.count = 0
        self._sums = {name: 0.0 for name in self._NAMES}
        self._mins = {name: float("inf") for name in self._NAMES}
        self._maxs = {name: float("-inf") for name in self._NAMES}

    def update(self, reference: Tensor, displaced: Tensor) -> None:
        if reference.shape != displaced.shape or reference.ndim < 2:
            raise ValueError("paired latent states must have matching [batch, ...] shapes")
        first = reference.float().flatten(start_dim=1)
        second = displaced.float().flatten(start_dim=1)
        delta = second - first
        first_norm = first.norm(dim=1)
        second_norm = second.norm(dim=1)
        values = {
            "l2": delta.norm(dim=1),
            "rms": delta.square().mean(dim=1).sqrt(),
            "relative_l2": delta.norm(dim=1) / first_norm.clamp_min(self.epsilon),
            "cosine_similarity": (first * second).sum(dim=1)
            / (first_norm * second_norm).clamp_min(self.epsilon),
        }
        for name, tensor in values.items():
            cpu = tensor.detach().cpu()
            self._sums[name] += float(cpu.sum())
            self._mins[name] = min(self._mins[name], float(cpu.min()))
            self._maxs[name] = max(self._maxs[name], float(cpu.max()))
        self.count += int(first.shape[0])

    def finalize(self) -> dict[str, float | int]:
        if self.count == 0:
            return {"latent_displacement_profiles": 0}
        result: dict[str, float | int] = {"latent_displacement_profiles": self.count}
        for name in self._NAMES:
            result[f"latent_displacement_{name}_mean"] = self._sums[name] / self.count
            result[f"latent_displacement_{name}_minimum"] = self._mins[name]
            result[f"latent_displacement_{name}_maximum"] = self._maxs[name]
        return result


class PosteriorDiagnosticsAccumulator:
    """Stream diagonal-Gaussian posterior statistics against ``N(0, I)``.

    Every reported quantity is a sum, minimum, or maximum over profiles, so a
    cohort of any size is summarized in memory proportional to the latent width
    rather than to the profile count.
    """

    def __init__(self, width: int) -> None:
        if isinstance(width, bool) or int(width) <= 0:
            raise ValueError("width must be a positive integer")
        self.width = int(width)
        self.profiles = 0
        zeros = torch.zeros(self.width, dtype=torch.float64)
        self._mean_sum = zeros.clone()
        self._mean_square_sum = zeros.clone()
        self._variance_sum = zeros.clone()
        self._coordinate_kl_sum = zeros.clone()
        self._kl_sum = 0.0
        self._std_sum = 0.0
        self._mean_norm_sum = 0.0
        self._kl_min = float("inf")
        self._kl_max = float("-inf")
        self._std_min = float("inf")
        self._std_max = float("-inf")

    def update(self, mean: Tensor, log_variance: Tensor) -> None:
        """Accumulate one chunk of posterior parameters."""
        if mean.ndim != 2 or mean.shape != log_variance.shape:
            raise ValueError("mean and log_variance must share shape [profiles, width]")
        if int(mean.shape[1]) != self.width:
            raise ValueError(
                f"expected latent width {self.width}, got {int(mean.shape[1])}"
            )
        if mean.shape[0] == 0:
            return
        mean = mean.detach().double()
        log_variance = log_variance.detach().double()
        variance = log_variance.exp()
        standard_deviation = variance.sqrt()
        coordinate_kl = 0.5 * (mean.square() + variance - 1.0 - log_variance)
        kl = coordinate_kl.sum(dim=1)

        self.profiles += int(mean.shape[0])
        self._mean_sum += mean.sum(dim=0)
        self._mean_square_sum += mean.square().sum(dim=0)
        self._variance_sum += variance.sum(dim=0)
        self._coordinate_kl_sum += coordinate_kl.sum(dim=0)
        self._kl_sum += float(kl.sum())
        self._std_sum += float(standard_deviation.sum())
        # E[||mu||] is not recoverable from per-coordinate sums, so the norms
        # are accumulated in their own right.
        self._mean_norm_sum += float(mean.norm(dim=1).sum())
        self._kl_min = min(self._kl_min, float(kl.min()))
        self._kl_max = max(self._kl_max, float(kl.max()))
        self._std_min = min(self._std_min, float(standard_deviation.min()))
        self._std_max = max(self._std_max, float(standard_deviation.max()))

    def finalize(
        self,
    ) -> tuple[dict[str, float | int], list[dict[str, float | int]]]:
        """Return cohort scalars and one row per latent coordinate."""
        if self.profiles == 0:
            raise ValueError("posterior diagnostics require at least one profile")
        profiles = self.profiles
        width = self.width
        mean_of_mu = self._mean_sum / profiles
        # Population (biased) variance keeps the total-variance identity exact.
        variance_of_mu = (self._mean_square_sum / profiles) - mean_of_mu.square()
        variance_of_mu = variance_of_mu.clamp_min(0.0)
        expected_variance = self._variance_sum / profiles
        aggregate_variance = variance_of_mu + expected_variance
        coordinate_kl_mean = self._coordinate_kl_sum / profiles
        kl_per_profile = self._kl_sum / profiles

        scalars: dict[str, float | int] = {
            "profiles": profiles,
            "latent_dim": width,
            "kl_per_profile_mean": kl_per_profile,
            "kl_per_profile_minimum": self._kl_min,
            "kl_per_profile_maximum": self._kl_max,
            "kl_per_dimension": kl_per_profile / width,
            "posterior_std_mean": self._std_sum / (profiles * width),
            "posterior_std_minimum": self._std_min,
            "posterior_std_maximum": self._std_max,
            # For a standard-normal aggregate these approach sqrt(width) and
            # width respectively.
            "mean_l2_norm": self._mean_norm_sum / profiles,
            "mean_squared_norm": float(self._mean_square_sum.sum()) / profiles,
            "rms_aggregate_coordinate_mean": float(mean_of_mu.square().mean().sqrt()),
            "mean_variance_of_mu": float(variance_of_mu.mean()),
            "mean_expected_sigma_squared": float(expected_variance.mean()),
            "aggregate_variance_mean": float(aggregate_variance.mean()),
            "aggregate_variance_minimum": float(aggregate_variance.min()),
            "aggregate_variance_maximum": float(aggregate_variance.max()),
            "active_dimensions_variance_of_mu": int(variance_of_mu.gt(0.01).sum()),
            "active_dimensions_coordinate_kl": int(coordinate_kl_mean.gt(0.01).sum()),
        }
        coordinates = [
            {
                "coordinate": index,
                "mu_mean": float(mean_of_mu[index]),
                "mu_variance": float(variance_of_mu[index]),
                "expected_sigma_squared": float(expected_variance[index]),
                "aggregate_variance": float(aggregate_variance[index]),
                "coordinate_kl": float(coordinate_kl_mean[index]),
            }
            for index in range(width)
        ]
        return scalars, coordinates


def posterior_diagnostics(
    mean: Tensor, log_variance: Tensor
) -> tuple[dict[str, float | int], list[dict[str, float | int]]]:
    """Summarize one in-memory posterior cohort against ``N(0, I)``.

    The aggregate variance uses the law of total variance,
    ``Var_x(mu) + E_x[sigma^2]``; it is a marginal diagnostic and does not
    establish that the joint aggregate posterior is Gaussian or independent.
    """

    if mean.ndim != 2:
        raise ValueError("mean must be shaped [profiles, width]")
    accumulator = PosteriorDiagnosticsAccumulator(int(mean.shape[1]))
    accumulator.update(mean, log_variance)
    return accumulator.finalize()


class ReconstructionAccumulator:
    """Accumulate VAE reconstruction metrics and privacy-safe hashes."""

    def __init__(
        self,
        *,
        mode: str,
        draw_index: int = 0,
        profile_keys: Sequence[str] = PROFILE_KEYS,
    ) -> None:
        if not profile_keys or len(set(profile_keys)) != len(profile_keys):
            raise ValueError("profile_keys must be non-empty and unique")
        self.mode = str(mode)
        self.draw_index = int(draw_index)
        self.profile_keys = tuple(str(name) for name in profile_keys)
        self.prediction_hasher = PredictionHasher(mode=mode, draw_index=draw_index)
        self.displacement = LatentDisplacementAccumulator()
        self.profiles = 0
        self.loss_sum = 0.0
        self.token_count = self.token_correct = 0
        self.key_count = self.key_correct = 0
        self.value_count = self.value_correct = 0
        self.full_exact_count = self.value_exact_count = 0
        self.eos_correct = 0
        self.field_counts = [0] * len(self.profile_keys)
        self.field_correct = [0] * len(self.profile_keys)

    def update(
        self,
        logits: Tensor,
        targets: PackedProfileTargets,
        global_indices: Sequence[int] | Tensor,
        *,
        reference_states: Tensor | None = None,
        evaluated_states: Tensor | None = None,
    ) -> None:
        """Accumulate one microbatch from decoder logits."""

        aligned = align_profile_logits(logits, targets).float()
        token = mean_token_cross_entropy(aligned, targets)
        self.update_from_predictions(
            aligned.argmax(dim=-1),
            targets,
            global_indices,
            token_loss_sum=float(token.token_sum.detach().cpu()),
            reference_states=reference_states,
            evaluated_states=evaluated_states,
        )

    def update_from_predictions(
        self,
        predicted: Tensor,
        targets: PackedProfileTargets,
        global_indices: Sequence[int] | Tensor,
        *,
        token_loss_sum: float,
        reference_states: Tensor | None = None,
        evaluated_states: Tensor | None = None,
    ) -> None:
        """Accumulate one microbatch from decoded token ids and its CE total.

        This is the logit-free entry point: a CPU pass that reads persisted
        ``argmax`` predictions and per-profile cross-entropy sums reaches the
        same counters as :meth:`update` without holding a vocabulary-wide
        tensor or a decoder.
        """

        indices = _as_index_list(global_indices)
        if len(indices) != targets.target_ids.shape[0]:
            raise ValueError("global_indices must contain one index per profile")
        if predicted.shape != targets.target_ids.shape:
            raise ValueError("predicted token ids must match the packed target shape")
        valid = targets.valid_mask
        matches = predicted.eq(targets.target_ids)
        key_mask = valid & targets.roles.eq(PROFILE_TOKEN_ROLE_KEY)
        value_mask = valid & targets.roles.eq(PROFILE_TOKEN_ROLE_VALUE)

        self.loss_sum += float(token_loss_sum)
        self.token_count += int(valid.sum())
        self.token_correct += int((matches & valid).sum())
        self.key_count += int(key_mask.sum())
        self.key_correct += int((matches & key_mask).sum())
        self.value_count += int(value_mask.sum())
        self.value_correct += int((matches & value_mask).sum())
        self.full_exact_count += int((matches | ~valid).all(dim=1).sum())
        self.value_exact_count += int((matches | ~value_mask).all(dim=1).sum())
        self.eos_correct += int(matches.gather(1, (targets.lengths - 1)[:, None]).sum())

        for field_id in range(len(self.profile_keys)):
            mask = value_mask & targets.field_ids.eq(field_id)
            self.field_counts[field_id] += int(mask.sum())
            self.field_correct[field_id] += int((matches & mask).sum())
        for row, (global_index, length) in enumerate(
            zip(indices, targets.lengths.tolist(), strict=True)
        ):
            self.prediction_hasher.update(global_index, predicted[row, : int(length)])
        self.profiles += len(indices)

        if (reference_states is None) != (evaluated_states is None):
            raise ValueError("reference_states and evaluated_states must be supplied together")
        if reference_states is not None:
            self.displacement.update(reference_states, evaluated_states)

    @staticmethod
    def _ratio(numerator: int, denominator: int) -> float:
        return numerator / denominator if denominator else 0.0

    def finalize(self) -> dict[str, float | int | str]:
        if self.profiles == 0 or self.token_count == 0:
            raise ValueError("cannot finalize an empty reconstruction stream")
        result: dict[str, float | int | str] = {
            "mode": self.mode,
            "draw_index": self.draw_index,
            "profiles": self.profiles,
            "tokens": self.token_count,
            "loss": self.loss_sum / self.token_count,
            "overall_accuracy": self._ratio(self.token_correct, self.token_count),
            "key_accuracy": self._ratio(self.key_correct, self.key_count),
            "value_accuracy": self._ratio(self.value_correct, self.value_count),
            "full_exact_count": self.full_exact_count,
            "full_exact_rate": self.full_exact_count / self.profiles,
            "value_exact_count": self.value_exact_count,
            "value_exact_rate": self.value_exact_count / self.profiles,
            "eos_accuracy": self.eos_correct / self.profiles,
            "prediction_sha256": self.prediction_hasher.hexdigest(),
            "prediction_hash_profiles": self.prediction_hasher.count,
            "prediction_hash_algorithm": "sha256(global_index:comma-separated-token-ids\\n)",
        }
        for name, correct, count in zip(
            self.profile_keys, self.field_correct, self.field_counts, strict=True
        ):
            result[f"field_value_accuracy/{name}"] = self._ratio(correct, count)
            result[f"field_value_tokens/{name}"] = count
        result.update(self.displacement.finalize())
        return result


def _batch_to_device(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if isinstance(value, Tensor) else value
        for key, value in batch.items()
    }


def _packed_from_batch(batch: Mapping[str, Tensor]) -> PackedProfileTargets:
    required = (
        "input_ids",
        "attention_mask",
        "profile_token_roles",
        "profile_field_ids",
    )
    missing = [name for name in required if name not in batch]
    if missing:
        raise KeyError(f"collated profile batch is missing {missing}")
    return pack_profile_targets(
        batch["input_ids"],
        batch["attention_mask"],
        batch["profile_token_roles"],
        batch["profile_field_ids"],
    )


def _extract_logits(output: Any) -> Tensor:
    if isinstance(output, Tensor):
        return output
    target_logits = getattr(output, "target_logits", None)
    if isinstance(target_logits, Tensor):
        return target_logits
    if isinstance(output, Mapping):
        logits = output.get("logits")
    else:
        logits = getattr(output, "logits", None)
    if not isinstance(logits, Tensor):
        raise TypeError("decode_states must return logits or an object containing logits")
    return logits


@torch.no_grad()
def evaluate_supplied_states(
    states: Tensor,
    records: Sequence[Mapping[str, Any]],
    *,
    collate_fn: CollateRecords,
    decode_states: DecodeStates,
    batch_size: int = 8,
    global_indices: Sequence[int] | Tensor | None = None,
    mode: str = "deterministic",
    draw_index: int = 0,
    reference_states: Tensor | None = None,
    profile_keys: Sequence[str] = PROFILE_KEYS,
) -> dict[str, float | int | str]:
    """Evaluate caller-supplied latent states in bounded streaming batches."""

    if states.ndim < 2 or states.shape[0] != len(records):
        raise ValueError("states must contain one state per profile record")
    if reference_states is not None and reference_states.shape != states.shape:
        raise ValueError("reference_states must match states")
    if isinstance(batch_size, bool) or int(batch_size) <= 0:
        raise ValueError("batch_size must be positive")
    count = len(records)
    indices = list(range(count)) if global_indices is None else _as_index_list(global_indices)
    if len(indices) != count:
        raise ValueError("global_indices must contain one index per record")
    if any(left >= right for left, right in zip(indices, indices[1:])):
        raise ValueError("global_indices must be strictly increasing")

    accumulator = ReconstructionAccumulator(
        mode=mode,
        draw_index=draw_index,
        profile_keys=profile_keys,
    )
    device = states.device
    for start in range(0, count, int(batch_size)):
        stop = min(start + int(batch_size), count)
        batch = _batch_to_device(collate_fn(records[start:stop]), device)
        targets = _packed_from_batch(batch)
        lengths = batch.get("output_lengths", targets.lengths)
        output = decode_states(states[start:stop], lengths)
        local_states = states[start:stop]
        accumulator.update(
            _extract_logits(output),
            targets,
            indices[start:stop],
            reference_states=(
                None if reference_states is None else reference_states[start:stop]
            ),
            evaluated_states=(None if reference_states is None else local_states),
        )
    return accumulator.finalize()


def largest_equal_length_indices(
    records: Sequence[Mapping[str, Any]], *, size: int = 32
) -> tuple[int, ...]:
    """Select the first rows from the largest equal-length target bucket."""

    if isinstance(size, bool) or int(size) <= 1:
        raise ValueError("retrieval cohort size must exceed one")
    buckets: dict[int, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        buckets[len(record["input_ids"])].append(index)
    if not buckets:
        raise ValueError("cannot select a retrieval cohort from no records")
    selected = max(
        buckets.values(), key=lambda values: (len(values), -len(records[values[0]]["input_ids"]))
    )
    if len(selected) < int(size):
        raise ValueError(f"largest equal-length bucket has {len(selected)} rows, needs {size}")
    return tuple(selected[: int(size)])


__all__ = [
    "LatentDisplacementAccumulator",
    "PackedProfileTargets",
    "PosteriorDiagnosticsAccumulator",
    "PredictionHasher",
    "ReconstructionAccumulator",
    "TokenCrossEntropy",
    "align_profile_logits",
    "deterministic_draw_seed",
    "deterministic_standard_normal",
    "evaluate_supplied_states",
    "largest_equal_length_indices",
    "mean_token_cross_entropy",
    "pack_profile_targets",
    "posterior_diagnostics",
]
