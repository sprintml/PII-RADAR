"""Trainer, validation diagnostics, and rank-zero Qwen monitor for DDIM."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor
from transformers import Trainer, TrainerCallback

from src.edit_regen.data.contracts import (
    TEN_M_IDENTIFIER_FIELDS,
    resolve_profile_keys,
)
from src.edit_regen.evaluation.generation import (
    ParsedProfile,
    parse_eos_truncated_profile,
)
from src.edit_regen.evaluation.profile_reconstruction.formats import (
    REGION_FIELD,
    InventoryScorer,
)
from src.edit_regen.format_verification.semantics import semantic_valid
from src.edit_regen.models.checkpoints import sha256_file
from src.edit_regen.models.vae_profile_ddim import load_vae_monitor_decoder

from .profile_encoding import ProfileEncodingTrainer
from .reporting import DDIMReportingStrategy


_MONITOR_COLUMNS = (
    "optimizer_step",
    "monitor_index",
    "source_index",
    "requested_field_layout",
    "qwen_total_length",
    "decoded_profile_text",
    "parse_valid",
    "schema_valid",
    "eos_valid",
    "field_presence_match",
    "exact_requested_layout_match",
    "field_format",
)
_MONITOR_FLAGS = (
    "parse_valid",
    "schema_valid",
    "eos_valid",
    "field_presence_match",
    "exact_requested_layout_match",
)
_FORMAT_PREFIX = "ddim_monitor/format"
_TEMPLATE_CHECKS = {
    "template": "template_rate",
    "relaxed": "relaxed_template_rate",
    "region": "region_template_rate",
}


def _wandb_enabled(report_to: Any) -> bool:
    values = (report_to,) if isinstance(report_to, str) else (report_to or ())
    return "wandb" in {str(value).strip().lower() for value in values}


def _field_format_summary(
    profiles: Sequence[ParsedProfile],
    fields: Sequence[str],
    scorer: InventoryScorer | None,
) -> tuple[dict[str, float], list[str]]:
    """Score every identifier value the decoded profiles state.

    Samples are generated from noise, so there is no target to match; the
    question is only whether each value has a shape the corpus uses (mined
    templates, when an inventory is given) and satisfies the field's semantic
    rule (Luhn, calendar date, ...) where one exists.  Region-conditional
    validity uses the region the same profile states for itself.  Returns the
    rate payload and one compact JSON description per profile for the table.
    """
    checks = tuple(_TEMPLATE_CHECKS) if scorer is not None else ()
    tallies: dict[str, dict[str, int]] = {
        field: {"values": 0, "semantic_checked": 0, "semantic": 0, **{c: 0 for c in checks}}
        for field in fields
    }
    pooled = {"values": 0, "semantic_checked": 0, "semantic": 0, **{c: 0 for c in checks}}
    profiles_scored = 0
    profiles_valid = 0
    descriptions: list[str] = []
    for parsed in profiles:
        region = dict(parsed.entries).get(REGION_FIELD, "")
        description: dict[str, dict[str, bool | None]] = {}
        scored_any = False
        all_valid = True
        for key, value in parsed.entries:
            if key not in tallies:
                continue
            tally = tallies[key]
            outcome: dict[str, bool | None] = {}
            if scorer is not None:
                outcome["template"] = scorer.template_seen(key, value)
                outcome["relaxed"] = scorer.relaxed_template_seen(key, value)
                outcome["region"] = scorer.region_template_seen(key, region, value)
                all_valid &= outcome["template"]
            outcome["semantic"] = semantic_valid(key, value)
            scored_any = True
            for name, passed in outcome.items():
                if name == "semantic":
                    if passed is None:
                        continue
                    tally["semantic_checked"] += 1
                    pooled["semantic_checked"] += 1
                tally[name] += int(passed)
                pooled[name] += int(passed)
            tally["values"] += 1
            pooled["values"] += 1
            description[key] = outcome
        if scored_any:
            profiles_scored += 1
            profiles_valid += int(all_valid)
        descriptions.append(json.dumps(description, sort_keys=True))

    def rates(prefix: str, tally: dict[str, int]) -> dict[str, float]:
        payload = {f"{prefix}/values": float(tally["values"])}
        if tally["values"]:
            for check in checks:
                payload[f"{prefix}/{_TEMPLATE_CHECKS[check]}"] = (
                    tally[check] / tally["values"]
                )
        payload[f"{prefix}/semantic_checked"] = float(tally["semantic_checked"])
        if tally["semantic_checked"]:
            payload[f"{prefix}/semantic_rate"] = (
                tally["semantic"] / tally["semantic_checked"]
            )
        return payload

    metrics = rates(_FORMAT_PREFIX, pooled)
    if scorer is not None and profiles_scored:
        metrics[f"{_FORMAT_PREFIX}/profile_template_valid_rate"] = (
            profiles_valid / profiles_scored
        )
    for field, tally in tallies.items():
        if tally["values"]:
            metrics.update(rates(f"{_FORMAT_PREFIX}/{field}", tally))
    return metrics, descriptions


class _DDIMMonitorCallback(TrainerCallback):
    def __init__(self, trainer: "VAEProfileDDIMTrainer") -> None:
        self.trainer = trainer

    def on_step_end(self, args, state, control, **kwargs):
        del args, kwargs
        self.trainer._maybe_run_monitor(int(state.global_step))
        return control


class VAEProfileDDIMTrainer(ProfileEncodingTrainer):
    """Optimize only the FP32 conditional denoiser over frozen VAE means."""

    _ADAPTER_CLASS_NAME = "VAEProfileDDIM"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = False
        self._reporting_strategy = DDIMReportingStrategy()
        adapter = self._adapter_model()
        if adapter.__class__.__name__ != self._ADAPTER_CLASS_NAME:
            raise TypeError(
                f"{type(self).__name__} requires {self._ADAPTER_CLASS_NAME}"
            )
        adapter.assert_frozen_source()
        # Layout conditioning indexes the configured corpus's field vocabulary,
        # so a 20-field denoiser over the 21-field pool would silently drop the
        # trailing fields instead of failing.
        layout_fields = int(adapter.ddim_config.layout_fields)
        if layout_fields != len(self.profile_field_names):
            raise ValueError(
                f"model.ddim.layout_fields={layout_fields} does not match the "
                f"{len(self.profile_field_names)}-field vocabulary of the "
                "configured dataset"
            )
        if (
            self.eval_dataset is not None
            and resolve_profile_keys(self.eval_dataset) != self.profile_field_names
        ):
            raise ValueError(
                "DDIM training and evaluation datasets disagree on their "
                "field vocabulary"
            )
        trainable = [
            name for name, value in adapter.named_parameters() if value.requires_grad
        ]
        if not trainable or any(not name.startswith("denoiser.") for name in trainable):
            raise ValueError(
                "Profile DDIM may optimize only denoiser parameters; "
                f"found {trainable[:20]}"
            )
        self._history_path = Path(self.args.output_dir) / (
            "ddim_training_history.jsonl"
        )
        self._latest_validation: dict[str, float] = {}
        self._monitor_decoder = None
        self._monitor_tokenizer = None
        self._monitor_table = None
        self._last_monitor_step = -1
        self._monitor_records: list[dict[str, Any]] = []
        self._monitor_initial_noise: Tensor | None = None
        self._format_fields = tuple(
            field
            for field in TEN_M_IDENTIFIER_FIELDS
            if field in self.profile_field_names
        )
        self._format_scorer: InventoryScorer | None = None
        if _wandb_enabled(self.args.report_to):
            self._initialize_monitor_cohort()
            self.add_callback(_DDIMMonitorCallback(self))

    def _initialize_monitor_cohort(self) -> None:
        if self.eval_dataset is None:
            raise ValueError("W&B DDIM monitoring requires an evaluation dataset")
        count = int(self.args.ddim_format_samples)
        if len(self.eval_dataset) < count:
            raise ValueError(
                f"DDIM monitor needs {count} validation rows, found "
                f"{len(self.eval_dataset)}"
            )
        ranked: list[tuple[str, int, dict[str, Any]]] = []
        for dataset_index in range(len(self.eval_dataset)):
            record = self.eval_dataset[dataset_index]
            source_index = int(record["source_index"])
            digest = hashlib.sha256(
                f"{self.args.ddim_monitor_cohort_seed}:{source_index}".encode(
                    "ascii"
                )
            ).hexdigest()
            ranked.append((digest, dataset_index, record))
        ranked.sort(key=lambda item: (item[0], item[1]))
        self._monitor_records = [item[2] for item in ranked[:count]]
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(self.args.ddim_monitor_noise_seed))
        self._monitor_initial_noise = torch.randn(
            count,
            int(self._adapter_model().ddim_config.latent_slots),
            int(self._adapter_model().ddim_config.latent_dim),
            generator=generator,
            dtype=torch.float32,
        )
        # Load eagerly so a missing inventory fails before any step is taken.
        if self.args.ddim_format_inventories:
            self._format_scorer = InventoryScorer.load(
                *self.args.ddim_format_inventories,
                required_fields=self._format_fields,
            )

    def create_optimizer(self):
        """Create one explicit AdamW group containing DDIM parameters only."""
        if self.optimizer is not None:
            return self.optimizer
        adapter = self._adapter_model()
        adapter.assert_frozen_source()
        named = [
            (name, parameter)
            for name, parameter in adapter.named_parameters()
            if parameter.requires_grad
        ]
        if not named or any(not name.startswith("denoiser.") for name, _ in named):
            raise ValueError("DDIM optimizer membership is invalid")
        if any(parameter.dtype is not torch.float32 for _, parameter in named):
            raise ValueError("DDIM optimizer parameters must be FP32")
        self.optimizer = torch.optim.AdamW(
            [
                {
                    "name": "ddim",
                    "params": [parameter for _, parameter in named],
                    "lr": float(self.args.learning_rate),
                    "weight_decay": float(self.args.weight_decay),
                }
            ],
            betas=(float(self.args.adam_beta1), float(self.args.adam_beta2)),
            eps=float(self.args.adam_epsilon),
        )
        return self.optimizer

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        del num_items_in_batch
        model_inputs = dict(inputs)
        model_inputs.pop("source_indices", None)
        outputs = model(**model_inputs)
        loss = outputs.loss
        if not isinstance(loss, Tensor) or loss.numel() == 0:
            raise ValueError("Profile DDIM must return a non-empty loss tensor")
        # nn.DataParallel gathers one scalar per visible device.
        loss = loss.mean()
        if model.training:
            self._reporting_strategy.capture(
                trainer=self, model=model, outputs=outputs
            )
        return (loss, outputs) if return_outputs else loss

    def log(self, logs, start_time=None):
        self._reporting_strategy.flush(trainer=self, logs=logs)
        Trainer.log(self, logs, start_time)
        self._append_history_record(logs)

    def _append_history_record(self, logs: dict[str, Any]) -> None:
        """Persist one already-reduced rank-zero metric payload."""
        if self.is_world_process_zero():
            self._history_path.parent.mkdir(parents=True, exist_ok=True)
            record = {"step": int(self.state.global_step), **dict(logs)}
            with self._history_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")

    def _record_rank_zero_monitor_metrics(self, metrics: dict[str, float]) -> None:
        """Record monitor metrics without invoking Trainer callbacks."""
        if not self.is_world_process_zero():
            raise RuntimeError("DDIM monitor metrics may be logged only by rank zero")
        # Any Trainer callback invoked only on rank zero may mutate its control
        # flags and make ranks enter different logging/evaluation collectives.
        # Update history directly; the caller commits this payload to W&B.
        record = dict(metrics)
        if self.state.epoch is not None:
            record["epoch"] = self.state.epoch
        self.state.log_history.append(
            {**record, "step": int(self.state.global_step)}
        )
        self._append_history_record(record)

    @torch.no_grad()
    def evaluate(
        self,
        eval_dataset=None,
        ignore_keys=None,
        metric_key_prefix="eval",
    ):
        """Evaluate fixed-noise denoising and generated/reference moments."""
        del ignore_keys
        dataset = self.eval_dataset if eval_dataset is None else eval_dataset
        if dataset is None:
            return {}
        dataloader = self.get_eval_dataloader(dataset)
        adapter = self._adapter_model(self.model_wrapped)
        was_training = adapter.training
        adapter.eval()
        device = self.args.device
        generator = torch.Generator(device=device)
        generator.manual_seed(
            int(self.args.ddim_validation_seed) + int(self.args.process_index)
        )
        references = []
        generated = []
        losses = []
        for batch in dataloader:
            encoder_ids = batch["encoder_input_ids"]
            encoder_mask = batch["encoder_attention_mask"]
            layouts = batch["layout_value_token_counts"]
            lengths = batch["qwen_total_lengths"]
            target = adapter.encode_target(encoder_ids, encoder_mask)
            timesteps = torch.randint(
                adapter.ddim_config.diffusion_steps,
                (target.shape[0],),
                device=device,
                generator=generator,
            )
            loss_noise = torch.randn(
                target.shape,
                device=device,
                dtype=torch.float32,
                generator=generator,
            )
            outputs = adapter.diffusion_loss(
                target,
                layouts,
                lengths,
                timesteps=timesteps,
                noise=loss_noise,
            )
            sample_noise = torch.randn(
                target.shape,
                device=device,
                dtype=torch.float32,
                generator=generator,
            )
            samples = adapter.sample(
                layouts, lengths, initial_noise=sample_noise
            )
            gathered = self.accelerator.gather_for_metrics(
                (target, samples, outputs.per_example_loss)
            )
            references.append(gathered[0].float().cpu())
            generated.append(gathered[1].float().cpu())
            losses.append(gathered[2].float().cpu())
        reference = torch.cat(references)[: int(self.args.ddim_validation_samples)]
        samples = torch.cat(generated)[: int(self.args.ddim_validation_samples)]
        loss_values = torch.cat(losses)[: int(self.args.ddim_validation_samples)]
        reference = reference.flatten(start_dim=1)
        samples = samples.flatten(start_dim=1)
        finite_rows = torch.isfinite(samples).all(dim=1)
        finite_rate = float(finite_rows.float().mean())
        safe_samples = samples[finite_rows]
        safe_reference = reference[finite_rows]
        if safe_samples.numel() == 0:
            raise FloatingPointError("DDIM validation generated no finite samples")
        reference_mean = safe_reference.mean(dim=0)
        generated_mean = safe_samples.mean(dim=0)
        reference_std = safe_reference.std(dim=0, unbiased=False)
        generated_std = safe_samples.std(dim=0, unbiased=False)
        normalized_drift = (
            (generated_mean - reference_mean).norm()
            / reference_mean.norm().clamp_min(1.0e-8)
        )
        diagonal_std_error = (
            (generated_std - reference_std).norm()
            / reference_std.norm().clamp_min(1.0e-8)
        )
        projection_generator = torch.Generator(device="cpu")
        projection_generator.manual_seed(int(self.args.ddim_validation_seed) + 1)
        projections = torch.randn(
            int(self.args.ddim_sliced_wasserstein_projections),
            reference.shape[1],
            generator=projection_generator,
            dtype=torch.float32,
        )
        projections = projections / projections.norm(dim=1, keepdim=True).clamp_min(
            1.0e-8
        )
        reference_projection = safe_reference @ projections.T
        generated_projection = safe_samples @ projections.T
        sliced_wasserstein = (
            reference_projection.sort(dim=0).values
            - generated_projection.sort(dim=0).values
        ).abs().mean()
        metrics = {
            f"{metric_key_prefix}_ddim_loss": float(loss_values.mean()),
            f"{metric_key_prefix}_reference_coordinate_mean": float(
                reference_mean.mean()
            ),
            f"{metric_key_prefix}_reference_coordinate_std": float(
                reference_std.mean()
            ),
            f"{metric_key_prefix}_generated_coordinate_mean": float(
                generated_mean.mean()
            ),
            f"{metric_key_prefix}_generated_coordinate_std": float(
                generated_std.mean()
            ),
            f"{metric_key_prefix}_normalized_mean_drift": float(normalized_drift),
            f"{metric_key_prefix}_diagonal_std_error": float(diagonal_std_error),
            f"{metric_key_prefix}_sliced_wasserstein": float(sliced_wasserstein),
            f"{metric_key_prefix}_finite_sample_rate": finite_rate,
            f"{metric_key_prefix}_samples": int(reference.shape[0]),
        }
        self._latest_validation = dict(metrics)
        self.log(metrics)
        self.control = self.callback_handler.on_evaluate(
            self.args, self.state, self.control, metrics
        )
        if was_training:
            adapter.train()
        return metrics

    def _maybe_run_monitor(self, optimizer_step: int) -> None:
        cadence = int(self.args.ddim_decode_logging_steps)
        if (
            not _wandb_enabled(self.args.report_to)
            or optimizer_step <= 0
            or optimizer_step % cadence
            or optimizer_step == self._last_monitor_step
        ):
            return
        self._last_monitor_step = optimizer_step
        self.accelerator.wait_for_everyone()
        monitor_error: BaseException | None = None
        distributed_rank = int(self.args.process_index)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            distributed_rank = torch.distributed.get_rank()
            if distributed_rank != int(self.args.process_index):
                raise RuntimeError(
                    "Trainer and torch.distributed disagree about the global rank: "
                    f"{self.args.process_index} != {distributed_rank}"
                )
        if distributed_rank == 0:
            try:
                self._run_rank_zero_monitor(optimizer_step)
            except BaseException as error:
                monitor_error = error
        failed = torch.tensor(
            [monitor_error is not None], device=self.args.device, dtype=torch.long
        )
        failed = self.accelerator.reduce(failed, reduction="max")
        self.accelerator.wait_for_everyone()
        if monitor_error is not None:
            raise monitor_error
        if int(failed.item()):
            raise RuntimeError("Rank-zero DDIM monitor execution failed")

    @torch.no_grad()
    def _run_rank_zero_monitor(self, optimizer_step: int) -> None:
        import wandb

        if wandb.run is None:
            return
        started = time.perf_counter()
        adapter = self._adapter_model(self.model_wrapped)
        if self._monitor_decoder is None:
            print(
                f"DDIM monitor step {optimizer_step}: loading rank-zero Qwen "
                f"decoder on {os.uname().nodename}",
                flush=True,
            )
            load_started = time.perf_counter()
            self._monitor_decoder, self._monitor_tokenizer = (
                load_vae_monitor_decoder(
                    adapter.source_vae_path,
                    device=self.args.device,
                    cache_dir=self.args.cache_dir,
                )
            )
            print(
                f"DDIM monitor step {optimizer_step}: decoder ready after "
                f"{time.perf_counter() - load_started:.1f}s; generating "
                f"{len(self._monitor_records)} samples",
                flush=True,
            )
        batch = self.data_collator(self._monitor_records)
        layouts = batch["layout_value_token_counts"].to(self.args.device)
        lengths = batch["qwen_total_lengths"].to(self.args.device)
        latents = adapter.sample(
            layouts,
            lengths,
            initial_noise=self._monitor_initial_noise.to(self.args.device),
        )
        # Decode in table-sized chunks: full-vocabulary logits for the whole
        # cohort at once would dwarf the denoiser's own memory footprint.
        chunk = int(self.args.ddim_decode_samples)
        predicted: list[list[int]] = []
        for start in range(0, latents.shape[0], chunk):
            chunk_lengths = lengths[start : start + chunk]
            decoded = self._monitor_decoder.decode_prior(
                latents[start : start + chunk], chunk_lengths
            )
            ids = decoded.target_logits.argmax(dim=-1).cpu()
            predicted.extend(
                ids[index, : int(length)].tolist()
                for index, length in enumerate(chunk_lengths.tolist())
            )
        if self._monitor_table is None:
            self._monitor_table = wandb.Table(
                columns=list(_MONITOR_COLUMNS), log_mode="INCREMENTAL"
            )
        rows = []
        parsed_profiles: list[ParsedProfile] = []
        field_names = self.profile_field_names
        for monitor_index, record in enumerate(self._monitor_records):
            length = int(lengths[monitor_index])
            token_ids = predicted[monitor_index]
            parsed = parse_eos_truncated_profile(
                token_ids,
                eos_token_id=int(self._monitor_tokenizer.eos_token_id),
                pad_token_id=int(self._monitor_tokenizer.pad_token_id),
                decode_tokens=lambda values: self._monitor_tokenizer.decode(
                    values,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                ),
                encode_text=lambda text: self._monitor_tokenizer.encode(
                    text, add_special_tokens=False
                ),
                profile_keys=field_names,
            )
            parsed_profiles.append(parsed)
            layout_counts = layouts[monitor_index].tolist()
            requested = tuple(
                field_names[field_id]
                for field_id, count in enumerate(layout_counts)
                if count > 0
            )
            requested_layout = [
                {"field": field_names[field_id], "value_tokens": int(count)}
                for field_id, count in enumerate(layout_counts)
                if count > 0
            ]
            present = tuple(key for key, _ in parsed.entries)
            rows.append(
                {
                    "optimizer_step": optimizer_step,
                    "monitor_index": monitor_index,
                    "source_index": int(record["source_index"]),
                    "requested_field_layout": json.dumps(requested_layout),
                    "qwen_total_length": length,
                    "decoded_profile_text": parsed.text,
                    "parse_valid": parsed.parse_valid,
                    "schema_valid": parsed.schema_valid,
                    "eos_valid": parsed.eos_valid,
                    "field_presence_match": set(present) == set(requested),
                    "exact_requested_layout_match": present == requested,
                }
            )
        format_metrics, descriptions = _field_format_summary(
            parsed_profiles, self._format_fields, self._format_scorer
        )
        for row, description in zip(rows, descriptions, strict=True):
            row["field_format"] = description
        for row in rows[:chunk]:
            self._monitor_table.add_data(
                *(row[column] for column in _MONITOR_COLUMNS)
            )
        wandb.run.log(
            {"ddim_monitor/samples": self._monitor_table}, commit=False
        )
        metrics = {
            f"ddim_monitor/{name}_rate": sum(bool(row[name]) for row in rows)
            / len(rows)
            for name in _MONITOR_FLAGS
        }
        metrics["ddim_monitor/cohort_size"] = float(len(rows))
        metrics.update(format_metrics)
        metrics["ddim_monitor/runtime_seconds"] = time.perf_counter() - started
        self._record_rank_zero_monitor_metrics(metrics)
        # This commits the incremental table logged above without invoking
        # Trainer callbacks or changing rank-zero-only Trainer control state.
        wandb.run.log(
            {**metrics, "train/global_step": int(self.state.global_step)}
        )
        print(
            f"DDIM monitor step {optimizer_step}: completed "
            f"{len(rows)} samples in {metrics['ddim_monitor/runtime_seconds']:.1f}s",
            flush=True,
        )

    def finalize_training_artifacts(self, checkpoint_path: str | Path) -> Path:
        """Atomically write the final source-bound DDIM training summary."""
        adapter = self._adapter_model()
        checkpoint_path = Path(checkpoint_path)
        resolved_path = Path(self.args.output_dir) / "resolved_config.yaml"
        resolved: Any = None
        if resolved_path.is_file():
            import yaml

            with resolved_path.open("r", encoding="utf-8") as handle:
                resolved = yaml.safe_load(handle)
        final_metrics: dict[str, Any] = {}
        for record in self.state.log_history:
            for name, value in record.items():
                if isinstance(value, (bool, int, float)):
                    final_metrics[name] = value
        trainable_parameters = sum(
            parameter.numel()
            for parameter in adapter.parameters()
            if parameter.requires_grad
        )
        payload = {
            "source_bindings": {
                "vae_checkpoint": adapter.source_vae_path,
                "vae_sha256": adapter.source_vae_sha256,
                "encoder_sha256": adapter.source_component_hashes["encoder"],
                "posterior_sha256": adapter.source_component_hashes["posterior"],
            },
            "resolved_configuration": resolved,
            "final_metrics": final_metrics,
            "latest_validation_diagnostics": self._latest_validation,
            "ddim_parameter_count": trainable_parameters,
            "final_checkpoint": str(checkpoint_path.resolve()),
            "final_checkpoint_sha256": sha256_file(checkpoint_path),
        }
        destination = Path(self.args.output_dir) / "ddim_training_summary.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".json.tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, destination)
        return destination


__all__ = ["VAEProfileDDIMTrainer"]
