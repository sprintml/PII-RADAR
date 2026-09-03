"""CPU phase: turn decode artifacts into CSV metric tables.

Everything here runs without a GPU and without the model — only the decoder
tokenizer, to render token ids back into profile text.  Reading the manifest
rather than a Hydra config keeps this phase independent of preset composition,
so the analysis can be re-run on any decode directory.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import torch
from torch import Tensor

from src.edit_regen.data.contracts import PROFILE_KEYS
from src.edit_regen.evaluation.generation import parse_eos_truncated_profile
from src.edit_regen.evaluation.variational import (
    PackedProfileTargets,
    PosteriorDiagnosticsAccumulator,
    ReconstructionAccumulator,
)

from . import artifacts


ROUTE_SUMMARY_COLUMNS = (
    "route",
    "draw_index",
    "profiles",
    "tokens",
    "ce_per_token",
    "overall_accuracy",
    "key_accuracy",
    "value_accuracy",
    "full_exact_count",
    "full_exact_rate",
    "value_exact_count",
    "value_exact_rate",
    "eos_accuracy",
    "prediction_sha256",
)
FIELD_ACCURACY_COLUMNS = ("route", "field", "value_tokens", "value_accuracy")
VALIDITY_COLUMNS = ("route", "flag", "count", "rate")
PER_PROFILE_COLUMNS = (
    "source_index",
    "source_id",
    "route",
    "draw_index",
    "length",
    "ce_per_token",
    "overall_accuracy",
    "key_accuracy",
    "value_accuracy",
    "full_exact",
    "value_exact",
    "eos_correct",
    "decode_valid",
    "schema_valid",
    "parse_valid",
    "eos_present",
    "eos_terminal",
    "complete_schema",
    "strict_generation_valid",
)
EXAMPLE_COLUMNS = (
    "global_row",
    "source_index",
    "route",
    "draw_index",
    "target_text",
    "decoded_text",
)
POSTERIOR_COORDINATE_COLUMNS = (
    "coordinate",
    "mu_mean",
    "mu_variance",
    "expected_sigma_squared",
    "aggregate_variance",
    "coordinate_kl",
)
RETRIEVAL_COLUMNS = (
    "cohort_size",
    "retrieval_accuracy",
    "minimum_margin",
    "mean_margin",
    "strict_diagonal",
)

# Boolean ParsedProfile flags promoted to validity rates, in report order.
VALIDITY_FLAGS = (
    "decode_valid",
    "syntax_valid",
    "allowed_keys",
    "ordered_keys",
    "unique_keys",
    "nonempty_values",
    "text_round_trip",
    "token_round_trip",
    "schema_valid",
    "parse_valid",
    "complete_schema",
    "eos_present",
    "eos_terminal",
    "eos_valid",
    "strict_generation_valid",
)

_ROLE_KEY = 1
_ROLE_VALUE = 2


def _load_decoder_tokenizer(manifest: Mapping[str, Any]):
    from transformers import AutoTokenizer

    spec = manifest.get("decoder_tokenizer") or {}
    repository = spec.get("repository")
    if not repository:
        raise ValueError("manifest is missing decoder_tokenizer.repository")
    kwargs: dict[str, Any] = {"padding_side": "right"}
    if spec.get("revision"):
        kwargs["revision"] = str(spec["revision"])
    return AutoTokenizer.from_pretrained(str(repository), **kwargs)


def _packed_from_row(row: Mapping[str, Any]) -> PackedProfileTargets:
    """Wrap one persisted profile as a single-row packed target."""
    length = int(row["length"])
    return PackedProfileTargets(
        target_ids=torch.tensor([row["target_ids"]], dtype=torch.long),
        valid_mask=torch.ones((1, length), dtype=torch.bool),
        roles=torch.tensor([row["profile_token_roles"]], dtype=torch.long),
        field_ids=torch.tensor([row["profile_field_ids"]], dtype=torch.long),
        lengths=torch.tensor([length], dtype=torch.long),
    )


def _iter_route_rows(run_dir: Path) -> Iterator[dict[str, Any]]:
    """Yield every persisted (profile, route) row in shard order."""
    for batch in artifacts.read_shards(run_dir, "routes"):
        for row in batch.to_pylist():
            yield row


def _accuracy(correct: int, total: int) -> float:
    return correct / total if total else 0.0


def _manifest_profile_keys(manifest: Mapping[str, Any]) -> tuple[str, ...]:
    """Field vocabulary the decode phase recorded, defaulting to Privasis.

    Decode directories written before caches carried a schema have no such key,
    and those runs are all Privasis, so the default reads them correctly.
    """
    keys = manifest.get("profile_keys")
    if not keys:
        return tuple(PROFILE_KEYS)
    return tuple(str(key) for key in keys)


class _RouteState:
    """Per-route accumulators for the aggregate CSV tables."""

    def __init__(
        self,
        route: str,
        draw_index: int,
        profile_keys: Sequence[str] = PROFILE_KEYS,
    ) -> None:
        self.route = route
        self.draw_index = draw_index
        self.accumulator = ReconstructionAccumulator(
            mode=route,
            draw_index=max(draw_index, 0),
            profile_keys=profile_keys,
        )
        self.flag_counts = dict.fromkeys(VALIDITY_FLAGS, 0)
        self.flag_totals = dict.fromkeys(VALIDITY_FLAGS, 0)

    def record_flags(self, flags: Mapping[str, Any]) -> None:
        for name in VALIDITY_FLAGS:
            value = flags.get(name)
            if value is None:
                # token_round_trip stays None when no re-encoder was supplied.
                continue
            self.flag_totals[name] += 1
            self.flag_counts[name] += int(bool(value))


def compute_metrics(run_dir: Path, *, example_count: int = 8) -> Path:
    """Read a decode directory and write every metric CSV beside it."""
    run_dir = Path(run_dir)
    manifest = _resolve_manifest(run_dir)
    profile_keys = _manifest_profile_keys(manifest)
    tokenizer = _load_decoder_tokenizer(manifest)
    eos_token_id = int(tokenizer.eos_token_id)
    pad_token_id = (
        int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else None
    )

    def decode_tokens(token_ids: Sequence[int]) -> str:
        return tokenizer.decode(list(token_ids), skip_special_tokens=False)

    def encode_text(text: str) -> Sequence[int]:
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    states: dict[str, _RouteState] = {}
    per_profile: list[dict[str, Any]] = []
    examples: list[dict[str, Any]] = []
    example_rows: set[int] = set()

    for row in _iter_route_rows(run_dir):
        route = str(row["route"])
        state = states.get(route)
        if state is None:
            state = states[route] = _RouteState(
                route, int(row["draw_index"]), profile_keys=profile_keys
            )
        targets = _packed_from_row(row)
        predicted = torch.tensor([row["predicted_ids"]], dtype=torch.long)
        state.accumulator.update_from_predictions(
            predicted,
            targets,
            [int(row["global_row"])],
            token_loss_sum=float(row["token_ce_sum"]),
        )

        parsed = parse_eos_truncated_profile(
            row["predicted_ids"],
            eos_token_id=eos_token_id,
            decode_tokens=decode_tokens,
            pad_token_id=pad_token_id,
            encode_text=encode_text,
            profile_keys=profile_keys,
        )
        flags = parsed.flags()
        state.record_flags(flags)
        per_profile.append(
            _per_profile_row(row, targets, predicted, flags)
        )

        global_row = int(row["global_row"])
        if global_row < int(example_count):
            example_rows.add(global_row)
            target_parsed = parse_eos_truncated_profile(
                row["target_ids"],
                eos_token_id=eos_token_id,
                decode_tokens=decode_tokens,
                pad_token_id=pad_token_id,
                profile_keys=profile_keys,
            )
            examples.append(
                {
                    "global_row": global_row,
                    "source_index": int(row["source_index"]),
                    "route": route,
                    "draw_index": int(row["draw_index"]),
                    "target_text": target_parsed.text,
                    "decoded_text": parsed.text,
                }
            )

    if not states:
        raise ValueError(f"No decoded routes found under {run_dir}")

    metrics_dir = run_dir / artifacts.METRICS_DIRNAME
    finalized = {route: state.accumulator.finalize() for route, state in states.items()}
    order = _route_order(manifest, states)

    artifacts.write_csv(
        metrics_dir / "route_summary.csv",
        ROUTE_SUMMARY_COLUMNS,
        [_route_summary_row(states[route], finalized[route]) for route in order],
    )
    artifacts.write_csv(
        metrics_dir / "field_accuracy.csv",
        FIELD_ACCURACY_COLUMNS,
        [
            {
                "route": route,
                "field": field,
                "value_tokens": finalized[route][f"field_value_tokens/{field}"],
                "value_accuracy": finalized[route][f"field_value_accuracy/{field}"],
            }
            for route in order
            for field in profile_keys
        ],
    )
    artifacts.write_csv(
        metrics_dir / "validity.csv",
        VALIDITY_COLUMNS,
        [
            {
                "route": route,
                "flag": flag,
                "count": states[route].flag_counts[flag],
                "rate": _accuracy(
                    states[route].flag_counts[flag], states[route].flag_totals[flag]
                ),
            }
            for route in order
            for flag in VALIDITY_FLAGS
            if states[route].flag_totals[flag]
        ],
    )
    per_profile.sort(key=lambda item: (item["source_index"], item["route"]))
    artifacts.write_csv(metrics_dir / "per_profile.csv", PER_PROFILE_COLUMNS, per_profile)
    # Examples are selected by cohort position, so keep that order: the report
    # describes them as "held-out rows 0..N" chosen before any output was seen.
    examples.sort(key=lambda item: (item["global_row"], item["route"]))
    artifacts.write_csv(metrics_dir / "examples.csv", EXAMPLE_COLUMNS, examples)

    written = ["route_summary", "field_accuracy", "validity", "per_profile", "examples"]
    if artifacts.has_shards(run_dir, "posterior"):
        _write_posterior_csvs(run_dir, metrics_dir)
        written += ["posterior_summary", "posterior_coordinates"]
    if artifacts.has_shards(run_dir, "retrieval"):
        _write_retrieval_csv(run_dir, metrics_dir)
        written.append("retrieval")

    manifest["metrics"] = {
        "routes": order,
        "profiles_per_route": {route: finalized[route]["profiles"] for route in order},
        "tables": sorted(written),
        "example_profiles": sorted(example_rows),
    }
    artifacts.write_manifest(run_dir, manifest)
    _install_instructions(run_dir)
    print(f"Wrote {len(written)} metric tables to {metrics_dir}")
    return metrics_dir


def _resolve_manifest(run_dir: Path) -> dict[str, Any]:
    """Return the run manifest, merging shard manifests on first use."""
    path = run_dir / artifacts.MANIFEST_FILENAME
    if path.exists():
        return artifacts.read_manifest(run_dir)
    return artifacts.merge_shard_manifests(run_dir)


def _route_order(
    manifest: Mapping[str, Any], states: Mapping[str, _RouteState]
) -> list[str]:
    """Order routes as the decode phase planned them, appending any extras."""
    planned = [str(route) for route in manifest.get("routes", []) if route in states]
    return planned + sorted(set(states) - set(planned))


def _route_summary_row(
    state: _RouteState, finalized: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "route": state.route,
        "draw_index": state.draw_index,
        "profiles": finalized["profiles"],
        "tokens": finalized["tokens"],
        "ce_per_token": finalized["loss"],
        "overall_accuracy": finalized["overall_accuracy"],
        "key_accuracy": finalized["key_accuracy"],
        "value_accuracy": finalized["value_accuracy"],
        "full_exact_count": finalized["full_exact_count"],
        "full_exact_rate": finalized["full_exact_rate"],
        "value_exact_count": finalized["value_exact_count"],
        "value_exact_rate": finalized["value_exact_rate"],
        "eos_accuracy": finalized["eos_accuracy"],
        "prediction_sha256": finalized["prediction_sha256"],
    }


def _per_profile_row(
    row: Mapping[str, Any],
    targets: PackedProfileTargets,
    predicted: Tensor,
    flags: Mapping[str, Any],
) -> dict[str, Any]:
    matches = predicted.eq(targets.target_ids)[0]
    roles = targets.roles[0]
    key_mask = roles.eq(_ROLE_KEY)
    value_mask = roles.eq(_ROLE_VALUE)
    length = int(row["length"])
    token_count = int(row["token_count"])
    return {
        "source_index": int(row["source_index"]),
        "source_id": str(row["source_id"]),
        "route": str(row["route"]),
        "draw_index": int(row["draw_index"]),
        "length": length,
        "ce_per_token": float(row["token_ce_sum"]) / token_count if token_count else 0.0,
        "overall_accuracy": _accuracy(int(matches.sum()), length),
        "key_accuracy": _accuracy(
            int((matches & key_mask).sum()), int(key_mask.sum())
        ),
        "value_accuracy": _accuracy(
            int((matches & value_mask).sum()), int(value_mask.sum())
        ),
        "full_exact": int(bool(matches.all())),
        "value_exact": int(bool((matches | ~value_mask).all())),
        "eos_correct": int(bool(matches[length - 1])),
        "decode_valid": int(bool(flags["decode_valid"])),
        "schema_valid": int(bool(flags["schema_valid"])),
        "parse_valid": int(bool(flags["parse_valid"])),
        "eos_present": int(bool(flags["eos_present"])),
        "eos_terminal": int(bool(flags["eos_terminal"])),
        "complete_schema": int(bool(flags["complete_schema"])),
        "strict_generation_valid": int(bool(flags["strict_generation_valid"])),
    }


def _flat_list_column(batch: pa.RecordBatch, name: str) -> Tensor:
    """Read one fixed-width list column as a dense ``[rows, width]`` tensor."""
    column = batch.column(name)
    values = torch.from_numpy(column.flatten().to_numpy(zero_copy_only=False).copy())
    return values.view(batch.num_rows, -1)


def _write_posterior_csvs(run_dir: Path, metrics_dir: Path) -> None:
    """Stream posterior shards so cohort size does not bound memory."""
    accumulator = None
    for batch in artifacts.read_shards(run_dir, "posterior"):
        mean = _flat_list_column(batch, "posterior_mean")
        log_variance = _flat_list_column(batch, "posterior_log_variance")
        if accumulator is None:
            accumulator = PosteriorDiagnosticsAccumulator(int(mean.shape[1]))
        accumulator.update(mean, log_variance)
    if accumulator is None:
        raise ValueError(f"No posterior rows found under {run_dir}")
    scalars, coordinates = accumulator.finalize()
    artifacts.write_csv(
        metrics_dir / "posterior_summary.csv", tuple(scalars), [scalars]
    )
    artifacts.write_csv(
        metrics_dir / "posterior_coordinates.csv",
        POSTERIOR_COORDINATE_COLUMNS,
        coordinates,
    )


def _write_retrieval_csv(run_dir: Path, metrics_dir: Path) -> None:
    rows: list[list[float]] = []
    for batch in artifacts.read_shards(run_dir, "retrieval"):
        rows.extend(batch.to_pydict()["value_cross_entropy"])
    matrix = torch.tensor(rows, dtype=torch.float64)
    size = matrix.shape[0]
    if matrix.shape[1] != size:
        raise ValueError("the retrieval probe matrix must be square")
    diagonal = matrix.diagonal()
    # Row i holds latent i scored against every target, so the correct match is
    # the minimum-loss column and the margin is its lead over the runner-up.
    off_diagonal = matrix.masked_fill(
        torch.eye(size, dtype=torch.bool), float("inf")
    )
    margins = off_diagonal.min(dim=1).values - diagonal
    artifacts.write_csv(
        metrics_dir / "retrieval.csv",
        RETRIEVAL_COLUMNS,
        [
            {
                "cohort_size": size,
                "retrieval_accuracy": float(
                    matrix.argmin(dim=1).eq(torch.arange(size)).double().mean()
                ),
                "minimum_margin": float(margins.min()),
                "mean_margin": float(margins.mean()),
                "strict_diagonal": int(bool(margins.gt(0).all())),
            }
        ],
    )


def _install_instructions(run_dir: Path) -> Path:
    """Copy the report instructions into the artifact directory."""
    source = Path(__file__).with_name(artifacts.INSTRUCTIONS_FILENAME)
    destination = run_dir / artifacts.INSTRUCTIONS_FILENAME
    shutil.copyfile(source, destination)
    return destination


__all__ = ["compute_metrics"]
