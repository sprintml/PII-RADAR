"""CPU phase: turn decode artifacts into CSV metric tables.

Everything here runs without a GPU and without the model — only the decoder
tokenizer, to render token ids back into profile text.  Reading the manifest
rather than a Hydra config keeps this phase independent of preset composition,
so the analysis can be re-run on any decode directory.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import torch
from torch import Tensor

from src.edit_regen.data.contracts import (
    PROFILE_KEYS,
    PROFILE_TOKEN_ROLE_VALUE,
    TEN_M_IDENTIFIER_FIELDS,
)
from src.edit_regen.evaluation.generation import (
    counter_entropy,
    distribution_distances,
    parse_eos_truncated_profile,
)
from src.edit_regen.evaluation.variational import (
    PackedProfileTargets,
    PosteriorDiagnosticsAccumulator,
    ReconstructionAccumulator,
)

from . import artifacts
from .checksums import checksum_validator, has_checksum
from .formats import REGION_FIELD, InventoryScorer, value_template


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
FIELD_DIVERSITY_COLUMNS = (
    "route",
    "source",
    "field",
    "values",
    "distinct_values",
    "distinct_ratio",
    "top1_share",
    "top1_matches_target_mode",
    "entropy_nats",
    "effective_support",
    "mean_length",
)
FIELD_FORMAT_COLUMNS = (
    "route",
    "source",
    "field",
    "values",
    "exact_value_match_rate",
    "template_match_rate",
    "relaxed_template_match_rate",
    "region_template_match_rate",
    "distinct_templates",
    "template_entropy_nats",
    "template_total_variation",
    "template_unseen_mass",
    # Empty for fields that define no checksum; a rate over the checkable
    # values only, so "unparseable" never reads as "failed".
    "checksum_valid_rate",
    "checksum_checked",
)
FIELD_FORMAT_TEMPLATE_COLUMNS = (
    "route",
    "source",
    "field",
    "rank",
    "template",
    "count",
    "share",
)

# Ranked template listings are capped: the point is to make a collapse visible
# at a glance, not to reproduce the distribution's tail.
TEMPLATE_LISTING_DEPTH = 20
SOURCE_PREDICTED = "predicted"
SOURCE_TARGET = "target"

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


def _iter_route_rows(decode_dir: Path) -> Iterator[dict[str, Any]]:
    """Yield every persisted (profile, route) row in shard order."""
    for batch in artifacts.read_shards(decode_dir, artifacts.KIND_ROUTES):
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


def _field_value_spans(
    roles: Sequence[int], field_ids: Sequence[int], wanted: Mapping[int, str]
) -> dict[str, tuple[int, int]]:
    """Locate each wanted field's value tokens in one target annotation.

    Spans come from the *target* roles, which the renderer produced, so a field
    is found whether or not the model's own output would parse. Decoding runs at
    source length, so the same slice indexes the prediction.
    """
    spans: dict[str, tuple[int, int]] = {}
    start: int | None = None
    current = -1
    for index, (role, field_id) in enumerate(zip(roles, field_ids, strict=True)):
        active = int(role) == PROFILE_TOKEN_ROLE_VALUE and int(field_id) in wanted
        if active and int(field_id) == current:
            continue
        if start is not None:
            spans.setdefault(wanted[current], (start, index))
        start, current = (index, int(field_id)) if active else (None, -1)
    if start is not None:
        spans.setdefault(wanted[current], (start, len(roles)))
    return spans


class _FieldValueState:
    """Counts for one (route, source, field): diversity and format validity.

    Raw values are counted in memory but never written: the CSVs carry counts,
    rates and entropies only, so an aggregate still retains no PII.
    """

    def __init__(self) -> None:
        self.values = 0
        self.value_counts: dict[str, int] = {}
        self.template_counts: dict[str, int] = {}
        self.length_sum = 0
        self.exact_matches = 0
        self.template_seen = 0
        self.relaxed_seen = 0
        self.region_seen = 0
        self.checksum_checked = 0
        self.checksum_valid = 0

    def record(
        self,
        value: str,
        *,
        field: str,
        region: str,
        target_value: str,
        scorer: InventoryScorer | None,
    ) -> None:
        self.values += 1
        self.length_sum += len(value)
        self.value_counts[value] = self.value_counts.get(value, 0) + 1
        template = value_template(value)
        self.template_counts[template] = self.template_counts.get(template, 0) + 1
        self.exact_matches += int(value == target_value)
        if scorer is not None:
            self.template_seen += int(scorer.template_seen(field, value))
            self.relaxed_seen += int(scorer.relaxed_template_seen(field, value))
            self.region_seen += int(scorer.region_template_seen(field, region, value))
        validator = checksum_validator(field)
        if validator is not None:
            # None means the value carries too little to check, which is
            # counted as neither valid nor invalid.
            outcome = validator(value)
            if outcome is not None:
                self.checksum_checked += 1
                self.checksum_valid += int(outcome)

    def mode(self) -> str | None:
        if not self.value_counts:
            return None
        return max(sorted(self.value_counts), key=lambda key: self.value_counts[key])


class _RouteState:
    """Per-route accumulators for the aggregate CSV tables."""

    def __init__(
        self,
        route: str,
        draw_index: int,
        profile_keys: Sequence[str] = PROFILE_KEYS,
        scored_fields: Sequence[str] = (),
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
        self.fields = {name: _FieldValueState() for name in scored_fields}

    def record_flags(self, flags: Mapping[str, Any]) -> None:
        for name in VALIDITY_FLAGS:
            value = flags.get(name)
            if value is None:
                # token_round_trip stays None when no re-encoder was supplied.
                continue
            self.flag_totals[name] += 1
            self.flag_counts[name] += int(bool(value))


def compute_metrics(
    run_dir: Path,
    *,
    example_count: int = 8,
    decode_spec_id: str | None = None,
    force: bool = False,
    format_inventory: Path | None = None,
) -> Path:
    """Read a decode directory and write every metric CSV beside it."""
    run_dir = Path(run_dir)
    decode_dir = artifacts.resolve_decode_dir(run_dir, spec_id=decode_spec_id)
    manifest = artifacts.merge_shard_manifests(decode_dir)
    _require_replaceable_output(run_dir, manifest, force=force)
    profile_keys = _manifest_profile_keys(manifest)
    tokenizer = _load_decoder_tokenizer(manifest)
    eos_token_id = int(tokenizer.eos_token_id)
    pad_token_id = (
        int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else None
    )
    scored_fields = _scored_fields(profile_keys)
    scorer = _load_scorer(format_inventory, scored_fields)
    # Field ids are positions in the schema, so this is the lookup the span
    # scanner needs to go from an annotation back to a field name.
    wanted = {
        profile_keys.index(name): name
        for name in (*scored_fields, REGION_FIELD)
        if name in profile_keys
    }

    def decode_tokens(token_ids: Sequence[int]) -> str:
        return tokenizer.decode(list(token_ids), skip_special_tokens=False)

    def encode_text(text: str) -> Sequence[int]:
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    states: dict[str, _RouteState] = {}
    per_profile: list[dict[str, Any]] = []
    examples: list[dict[str, Any]] = []
    example_rows: set[int] = set()
    # Targets do not vary with the route, so they are templated once per profile
    # rather than once per (profile, route).
    target_values: dict[int, dict[str, str]] = {}
    target_state = _RouteState(SOURCE_TARGET, -1, profile_keys, scored_fields)

    for row in _iter_route_rows(decode_dir):
        route = str(row["route"])
        state = states.get(route)
        if state is None:
            state = states[route] = _RouteState(
                route,
                int(row["draw_index"]),
                profile_keys=profile_keys,
                scored_fields=scored_fields,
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

        if wanted:
            source_index = int(row["source_index"])
            spans = _field_value_spans(
                row["profile_token_roles"], row["profile_field_ids"], wanted
            )
            reference = target_values.get(source_index)
            if reference is None:
                reference = target_values[source_index] = _decode_spans(
                    tokenizer, row["target_ids"], spans
                )
                _record_field_values(
                    target_state, reference, reference, scored_fields, scorer
                )
            _record_field_values(
                state,
                _decode_spans(tokenizer, row["predicted_ids"], spans),
                reference,
                scored_fields,
                scorer,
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
    # A scored field the targets never state is not in this corpus at all, so it
    # would only contribute all-zero rows.
    present = tuple(
        name for name in scored_fields if target_state.fields[name].values
    )
    if present:
        # Every predicted row is emitted beside the one target row it is judged
        # against: a distinct_ratio or a template rate means nothing until the
        # ground truth's own value for the same field is visible next to it.
        artifacts.write_csv(
            metrics_dir / "field_diversity.csv",
            FIELD_DIVERSITY_COLUMNS,
            [
                *_diversity_rows(
                    SOURCE_TARGET, SOURCE_TARGET, target_state, target_state, present
                ),
                *(
                    row
                    for route in order
                    for row in _diversity_rows(
                        route, SOURCE_PREDICTED, states[route], target_state, present
                    )
                ),
            ],
        )
        written.append("field_diversity")
    if present and scorer is not None:
        artifacts.write_csv(
            metrics_dir / "field_format.csv",
            FIELD_FORMAT_COLUMNS,
            [
                *_format_rows(
                    SOURCE_TARGET, SOURCE_TARGET, target_state, target_state, present
                ),
                *(
                    row
                    for route in order
                    for row in _format_rows(
                        route, SOURCE_PREDICTED, states[route], target_state, present
                    )
                ),
            ],
        )
        artifacts.write_csv(
            metrics_dir / "field_format_templates.csv",
            FIELD_FORMAT_TEMPLATE_COLUMNS,
            [
                *_template_rows(SOURCE_TARGET, SOURCE_TARGET, target_state, present),
                *(
                    row
                    for route in order
                    for row in _template_rows(
                        route, SOURCE_PREDICTED, states[route], present
                    )
                ),
            ],
        )
        written += ["field_format", "field_format_templates"]
    # Which optional tables exist is decided by the reconciled inventory, never
    # by what happens to be on disk: a stale shard no manifest declares must not
    # be able to switch a table on.
    if artifacts.manifest_has_kind(manifest, artifacts.KIND_POSTERIOR):
        _write_posterior_csvs(decode_dir, metrics_dir)
        written += ["posterior_summary", "posterior_coordinates"]
    if artifacts.manifest_has_kind(manifest, artifacts.KIND_RETRIEVAL):
        _write_retrieval_csv(decode_dir, metrics_dir)
        written.append("retrieval")

    manifest["metrics"] = {
        "routes": order,
        "profiles_per_route": {route: finalized[route]["profiles"] for route in order},
        "tables": sorted(written),
        "example_profiles": sorted(example_rows),
        "scored_fields": list(present),
    }
    if scorer is not None:
        manifest["metrics"]["format_inventory"] = {
            "path": str(format_inventory),
            "schema": scorer.schema,
            "source_sha256": scorer.source_sha256,
            "rows_scanned": scorer.rows_scanned,
        }
    artifacts.write_manifest(run_dir, manifest)
    _install_instructions(run_dir)
    print(f"Wrote {len(written)} metric tables to {metrics_dir}")
    return metrics_dir


def _scored_fields(profile_keys: Sequence[str]) -> tuple[str, ...]:
    """Identifier fields present in this run's vocabulary."""
    return tuple(name for name in TEN_M_IDENTIFIER_FIELDS if name in profile_keys)


def _load_scorer(
    path: Path | None, scored_fields: Sequence[str]
) -> InventoryScorer | None:
    if path is None:
        return None
    scorer = InventoryScorer.load(path)
    missing = set(scored_fields) - set(scorer.fields)
    if missing:
        raise ValueError(
            f"{path} has no templates for {sorted(missing)}; mine an inventory "
            "covering every scored field or drop those fields from the scan"
        )
    return scorer


def _decode_spans(
    tokenizer: Any, token_ids: Sequence[int], spans: Mapping[str, tuple[int, int]]
) -> dict[str, str]:
    """Render one profile's scored field values in a single batched decode."""
    names = list(spans)
    if not names:
        return {}
    texts = tokenizer.batch_decode(
        [list(token_ids[spans[name][0] : spans[name][1]]) for name in names],
        skip_special_tokens=False,
    )
    return {name: text.strip() for name, text in zip(names, texts, strict=True)}


def _record_field_values(
    state: _RouteState,
    values: Mapping[str, str],
    reference: Mapping[str, str],
    scored_fields: Sequence[str],
    scorer: InventoryScorer | None,
) -> None:
    region = reference.get(REGION_FIELD, "")
    for name in scored_fields:
        value = values.get(name)
        if value is None:
            continue
        state.fields[name].record(
            value,
            field=name,
            region=region,
            target_value=reference.get(name, ""),
            scorer=scorer,
        )


def _diversity_rows(
    route: str,
    source: str,
    state: _RouteState,
    reference: _RouteState,
    fields: Sequence[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in fields:
        field = state.fields[name]
        total = field.values
        counts = field.value_counts
        entropy = counter_entropy(counts)
        largest = max(counts.values(), default=0)
        rows.append(
            {
                "route": route,
                "source": source,
                "field": name,
                "values": total,
                "distinct_values": len(counts),
                "distinct_ratio": _accuracy(len(counts), total),
                "top1_share": _accuracy(largest, total),
                "top1_matches_target_mode": int(
                    field.mode() is not None
                    and field.mode() == reference.fields[name].mode()
                ),
                "entropy_nats": entropy,
                "effective_support": math.exp(entropy),
                "mean_length": _accuracy(field.length_sum, total),
            }
        )
    return rows


def _format_rows(
    route: str,
    source: str,
    state: _RouteState,
    reference: _RouteState,
    fields: Sequence[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in fields:
        field = state.fields[name]
        total = field.values
        distances = distribution_distances(
            field.template_counts, reference.fields[name].template_counts
        )
        rows.append(
            {
                "route": route,
                "source": source,
                "field": name,
                "values": total,
                "exact_value_match_rate": _accuracy(field.exact_matches, total),
                "template_match_rate": _accuracy(field.template_seen, total),
                "relaxed_template_match_rate": _accuracy(field.relaxed_seen, total),
                "region_template_match_rate": _accuracy(field.region_seen, total),
                "distinct_templates": len(field.template_counts),
                "template_entropy_nats": counter_entropy(field.template_counts),
                "template_total_variation": distances["total_variation"],
                "template_unseen_mass": distances["unseen_mass"],
                "checksum_valid_rate": (
                    _accuracy(field.checksum_valid, field.checksum_checked)
                    if has_checksum(name)
                    else ""
                ),
                "checksum_checked": field.checksum_checked if has_checksum(name) else "",
            }
        )
    return rows


def _template_rows(
    route: str, source: str, state: _RouteState, fields: Sequence[str]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in fields:
        field = state.fields[name]
        ranked = sorted(
            field.template_counts.items(), key=lambda item: (-item[1], item[0])
        )
        for rank, (template, count) in enumerate(ranked[:TEMPLATE_LISTING_DEPTH], 1):
            rows.append(
                {
                    "route": route,
                    "source": source,
                    "field": name,
                    "rank": rank,
                    "template": template,
                    "count": count,
                    "share": _accuracy(count, field.values),
                }
            )
    return rows


def _require_replaceable_output(
    run_dir: Path, manifest: Mapping[str, Any], *, force: bool
) -> None:
    """Refuse to bury one attempt's report under another's.

    The run manifest and the CSVs are derived output, so replacing them with a
    fresh reduction of the same decode is routine. Replacing them with a
    reduction of a *different* decode silently changes what every number in the
    directory refers to.
    """
    path = run_dir / artifacts.MANIFEST_FILENAME
    if force or not path.exists():
        return
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(existing, dict):
        return
    previous = existing.get("decode_spec_id")
    current = manifest.get("decode_spec_id")
    if previous is not None and previous != current:
        raise ValueError(
            f"{path} reports decode {previous!r}, but this run reduces "
            f"{current!r}. Pass --force to replace the existing report, or "
            "reduce into a different run directory."
        )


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


def _write_posterior_csvs(decode_dir: Path, metrics_dir: Path) -> None:
    """Stream posterior shards so cohort size does not bound memory."""
    accumulator = None
    for batch in artifacts.read_shards(decode_dir, artifacts.KIND_POSTERIOR):
        mean = _flat_list_column(batch, "posterior_mean")
        log_variance = _flat_list_column(batch, "posterior_log_variance")
        if accumulator is None:
            accumulator = PosteriorDiagnosticsAccumulator(int(mean.shape[1]))
        accumulator.update(mean, log_variance)
    if accumulator is None:
        raise ValueError(f"No posterior rows found under {decode_dir}")
    scalars, coordinates = accumulator.finalize()
    artifacts.write_csv(
        metrics_dir / "posterior_summary.csv", tuple(scalars), [scalars]
    )
    artifacts.write_csv(
        metrics_dir / "posterior_coordinates.csv",
        POSTERIOR_COORDINATE_COLUMNS,
        coordinates,
    )


def _write_retrieval_csv(decode_dir: Path, metrics_dir: Path) -> None:
    rows: list[list[float]] = []
    for batch in artifacts.read_shards(decode_dir, artifacts.KIND_RETRIEVAL):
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
    return artifacts.copy_document(source, run_dir / artifacts.INSTRUCTIONS_FILENAME)


__all__ = ["compute_metrics"]
