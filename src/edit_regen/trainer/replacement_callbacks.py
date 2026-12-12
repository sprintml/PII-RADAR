"""In-loop validation for the ReGen recipes, on rank zero at a fixed cadence.

The span objective has no aligned token targets, so the Hugging Face
evaluation loop cannot score it. :class:`ReplacementValidationCallback` runs
the detection benchmark, selects the saved checkpoint on it, and records the
gold-span CTC diagnostic beside it. Both land in ``validation.jsonl`` in full
and in W&B as the ``valid_detect``/``valid_replace`` metric groups; only a
collapse warning reaches the console. Detection is scored over the PII the
editor targets -- the benchmark's other annotated types are PII it is trained
to copy, reported as off-target edits instead of missed ones.

The diagnostic is the only place replacement quality is measured at all:
evaluation proper (``src.edit_regen.evaluate``) scores detection alone. It
decodes the *gold* edit spans from one pass, so a weak gate cannot mask a
working decoder or vice versa, and it is a training signal, not a benchmark.

Rank zero does the work inside :func:`main_process_call`, so peers wait there
rather than entering the next backward pass, and a reporting failure reaches
every rank instead of stranding them at a later collective.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset
from transformers import TrainerCallback

from src.edit_regen.evaluation.regen.gate import (
    DEGENERATE_FPR,
    DEGENERATE_RECALL,
    MODEL_INPUT_KEYS,
    VALIDATION_TASK,
    eligible_thresholds,
    evaluate_gate_model,
    fixed_threshold_row,
    load_gate_dataset,
)
from src.edit_regen.models.checkpoints import save_model_checkpoint
from src.edit_regen.runtime.distributed import main_process_call
from src.edit_regen.trainer.reporting import (
    log_validation_metrics,
    replacement_validation_logs,
)

# What counts as a degenerate gate is a property of the metric, so it is
# defined once beside the scoring (gate.DEGENERATE_FPR/DEGENERATE_RECALL) and
# the checkpoint selector here reads the same bound the offline selector does.
EMPTY_REPLACEMENT_FRACTION = 0.98
# Grace periods: a transient collapse in the first few hundred steps of a
# one-epoch run is not worth warning about.
GATE_GRACE_STEPS = 100
REPLACEMENT_GRACE_STEPS = 200
CONSECUTIVE_BAD_VALIDATIONS = 2
MONITOR_THRESHOLDS = (0.25, 0.35, 0.5, 0.65, 0.75)

_BROADCAST_STATE = (
    "best_f1",
    "bad_gate_count",
    "bad_replacement_count",
    "last_health",
    "quality_warnings",
)


def source_mask(model, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    """The columns of the source document, which spans are measured in.

    The text-conditioned ReGen carries the profile in the same row and marks the
    document itself; every other ReGen's row is the document.
    """
    document_mask = getattr(model, "document_mask", None)
    if callable(document_mask):
        return document_mask(inputs["input_ids"], inputs["attention_mask"])
    return inputs["attention_mask"]


def token_edit_distance(predicted: Sequence[int], target: Sequence[int]) -> int:
    """Exact Levenshtein distance with O(min(lengths)) auxiliary memory."""
    if len(predicted) < len(target):
        predicted, target = target, predicted
    previous = list(range(len(target) + 1))
    for i, token in enumerate(predicted, 1):
        current = [i]
        for j, reference in enumerate(target, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (token != reference)))
        previous = current
    return previous[-1]


class _GoldSpanTally:
    """Counters over every decoded gold span, in aggregate and per ``pii_type``."""

    def __init__(self, blank_token_id: int, decode) -> None:
        self.blank_token_id = blank_token_id
        self.decode = decode
        self.counts = dict(spans=0, empty_spans=0, exact_spans=0, blank_slots=0,
                           slots=0, target_tokens=0, output_tokens=0, edit_distance=0)
        self.per_field: dict[str, Counter] = defaultdict(Counter)
        self.examples = []

    def add(self, *, field: str, slots: list[int], output: list[int], target: list[int],
            source: list[int]) -> None:
        """Count one span: its frames' argmax, their reading, its target and its source tokens."""
        counts = self.counts
        counts["spans"] += 1
        counts["empty_spans"] += not output
        counts["exact_spans"] += output == target
        counts["blank_slots"] += slots.count(self.blank_token_id)
        counts["slots"] += len(slots)
        counts["target_tokens"] += len(target)
        counts["output_tokens"] += len(output)
        distance = token_edit_distance(output, target)
        counts["edit_distance"] += distance

        predicted_text, target_text = self.decode(output).strip(), self.decode(target).strip()
        changed = source != target
        exact = predicted_text == target_text
        tally = self.per_field[field]
        tally["spans"] += 1
        tally["changed_spans"] += changed
        tally["exact"] += exact
        tally["exact_changed"] += exact and changed
        tally["length_match"] += len(output) == len(target)
        tally["output_tokens"] += len(output)
        tally["target_tokens"] += len(target)
        tally["edit_distance"] += distance
        if len(self.examples) < 8:
            self.examples.append({"type": field, "target": target_text, "prediction": predicted_text})

    def summary(self, loss_name: str, loss: float) -> dict[str, Any]:
        counts = self.counts
        return {"scope": "gold-span-replacement-diagnostic", **counts,
                "empty_span_fraction": counts["empty_spans"] / max(counts["spans"], 1),
                "exact_span_rate": counts["exact_spans"] / max(counts["spans"], 1),
                "blank_fraction": counts["blank_slots"] / max(counts["slots"], 1),
                "output_target_length_ratio": counts["output_tokens"] / max(counts["target_tokens"], 1),
                "token_error_rate": counts["edit_distance"] / max(counts["target_tokens"], 1),
                loss_name: loss,
                "per_field": {field: dict(tally) for field, tally in sorted(self.per_field.items())},
                "examples": self.examples}


@torch.inference_mode()
def evaluate_gold_span_replacement(*, model, dataset, collator, device,
                                   num_samples=32, batch_size=8):
    """Diagnose replacement learning given GOLD spans.

    Besides the aggregate counters, every span is tallied under its
    ``pii_type`` (a profile field in the training caches) in ``per_field``:
    ``exact`` compares the decoded *text* to the target's, so a non-canonical
    BPE segmentation of the right string is not an error; ``changed_spans`` and
    ``exact_changed`` leave out spans whose target equals the source, which are
    copy-through targets that read as solved from step one; ``length_match`` is
    the decoded token count equalling the target's. The cohort's
    mean-per-target-token replacement loss is reported under the objective's
    own name, ``ctc_loss`` or ``ce_loss``, and the frames are read back the way
    that objective reads them.
    """
    blank_token_id = int(model.slot_token_id)
    data = Subset(dataset, range(min(num_samples, len(dataset))))
    was_training = model.training
    model.eval()
    tally = _GoldSpanTally(blank_token_id, collator.tokenizer.decode)
    loss_total, loss_tokens = 0.0, 0
    try:
        for batch in DataLoader(data, batch_size=batch_size, collate_fn=collator):
            inputs = {k: v.to(device) for k, v in batch.items() if k in MODEL_INPUT_KEYS}
            hidden = model.forward_backbone(**inputs)
            source = source_mask(model, inputs)
            loss, tokens = model.replacement_loss(hidden, source, batch["edit_spans"])
            loss_total += float(loss) * tokens
            loss_tokens += tokens
            unembedding = model.get_output_embeddings()
            for row, spans in enumerate(batch["edit_spans"]):
                for span in spans:
                    start, end = model.span_bounds(
                        source[row], int(span["source_start"]), int(span["source_end"])
                    )
                    frames = model.expand_frames(hidden[row, start:end])
                    slots = unembedding(frames).argmax(-1).tolist()
                    tally.add(
                        field=str(span["pii_type"]),
                        slots=slots,
                        output=model.decode_frames(slots),
                        target=list(span["target_ids"]),
                        source=inputs["input_ids"][row, start:end].tolist(),
                    )
    finally:
        model.train(was_training)
    return tally.summary(model.objective.log_name, loss_total / max(loss_tokens, 1))


IP_FIELD = "ip_address"


def ip_replacement_diagnostic(*, model, dataset, collator, device, batch_size):
    """The gold-span diagnostic over a held-out IP set, read for its IP spans.

    Every row of the set carries one inserted IP address
    (``templates.insertion``); the whole set is decoded, and the token error
    rate is the IP spans' edit distance over their target tokens. The same
    decode is also reported per field (``per_field``): the set is held-out
    templates of the training mixture, so every PII type it edits is in it.
    """
    diagnostic = evaluate_gold_span_replacement(
        model=model, dataset=dataset, collator=collator, device=device,
        num_samples=len(dataset), batch_size=batch_size,
    )
    tally = diagnostic["per_field"].get(IP_FIELD, {})
    target_tokens = int(tally.get("target_tokens", 0))
    return {
        "documents": len(dataset),
        "spans": int(tally.get("spans", 0)),
        "target_tokens": target_tokens,
        "edit_distance": int(tally.get("edit_distance", 0)),
        "exact": int(tally.get("exact", 0)),
        "token_error_rate": int(tally.get("edit_distance", 0)) / max(target_tokens, 1),
        "per_field": {
            field: {
                "spans": int(counts["spans"]),
                "exact_rate": counts["exact"] / max(counts["spans"], 1),
                "token_error_rate": counts["edit_distance"] / max(counts["target_tokens"], 1),
            }
            for field, counts in diagnostic["per_field"].items()
        },
    }


def _compact(row: dict[str, Any]) -> dict[str, Any]:
    per_type = ("pii_type_metrics", "off_target_metrics")
    return {key: value for key, value in row.items() if key not in per_type}


class ReplacementValidationCallback(TrainerCallback):
    """Validate detection, select the checkpoint, and warn on collapse.

    Runs on rank zero before the first update (step 0, the baseline a
    fine-tune is measured against), every ``every`` steps, and at the end of
    training. With an ``ip_dataset`` it also scores the gate over every PII
    type of that held-out set and decodes its gold IP spans. The state that decides later behavior (the best score, the
    collapse counters) is broadcast back onto every rank so it stays identical
    across them.
    """

    def __init__(
        self,
        data_args,
        *,
        paired_dataset,
        every: int,
        samples: int,
        diagnostic_samples: int = 32,
        replacement: bool = True,
        ip_dataset=None,
    ) -> None:
        if int(every) <= 0 or int(samples) <= 0:
            raise ValueError("Validation cadence and sample count must be positive")
        self.every = int(every)
        self.samples = int(samples)
        self.paired_dataset = paired_dataset
        self.ip_dataset = ip_dataset
        self.trainer = None
        self._last_step: int | None = None
        self._force_validation = False
        self.data_args = data_args
        # A detection-only run leaves frame_expand at its identities, so the
        # CTC diagnostic would score a head nothing trains -- and its empty-span
        # collapse warning would fire on every validation for the whole run.
        self.replacement = bool(replacement)
        self.diagnostic_samples = int(diagnostic_samples)
        self.best_f1 = -1.0
        self.bad_gate_count = 0
        self.bad_replacement_count = 0
        self.last_health: dict[str, Any] | None = None
        self.quality_warnings: list[dict[str, Any]] = []

    def on_train_begin(self, args, state, control, **kwargs):
        self._force_validation = True
        control = self.on_step_end(args, state, control, **kwargs)
        self._force_validation = False
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self._last_step:
            return control
        due = state.global_step % self.every == 0
        if not self._force_validation and not due:
            return control
        self._last_step = state.global_step
        values = main_process_call(
            lambda: self._validate(args, state), device=args.device
        )
        for key, value in values.items():
            setattr(self, key, value)
        return control

    def on_train_end(self, args, state, control, **kwargs):
        self._force_validation = True
        return self.on_step_end(args, state, control, **kwargs)

    def _model(self):
        if self.trainer is None:
            raise RuntimeError(f"{type(self).__name__} needs its trainer")
        return self.trainer.accelerator.unwrap_model(self.trainer.model)

    def _validate(self, args, state) -> dict[str, Any]:
        model = self._model()
        if not hasattr(self, "dataset"):
            self.dataset, self.collator = load_gate_dataset(
                self.data_args,
                self.trainer.processing_class,
                task=VALIDATION_TASK,
                num_samples=self.samples,
                profile_prefix=bool(getattr(model, "profile_prefix", False)),
                prefix_profiles=int(getattr(model, "prefix_profiles", 1)),
            )
        result = self._score(model, args)
        result.update(
            {"step": state.global_step, "epoch": state.epoch, "split": "validation"}
        )

        root = Path(args.output_dir)
        fixed = fixed_threshold_row(result["thresholds"])
        diagnostic = result.get("ctc_diagnostic")
        gate_collapsed = (
            fixed["fpr"] >= DEGENERATE_FPR or fixed["recall"] <= DEGENERATE_RECALL
        )
        empty_replacements = (
            diagnostic is not None
            and diagnostic["empty_span_fraction"] >= EMPTY_REPLACEMENT_FRACTION
        )
        self.last_health = {
            "step": state.global_step,
            "gate_degenerate_at_fixed_threshold": gate_collapsed,
            "replacement_all_empty": empty_replacements,
        }
        eligible = eligible_thresholds(result["thresholds"])
        result["health"] = self.last_health
        result["eligible_for_detection_selection"] = bool(eligible)
        with (root / "validation.jsonl").open("a") as handle:
            handle.write(json.dumps(result) + "\n")
        log_validation_metrics(
            trainer=self.trainer,
            values=replacement_validation_logs(result),
            step=state.global_step,
        )
        self._snapshot_if_best(model, result, eligible, root / "best_validation")
        self._track_collapse(
            state, root, fixed=fixed, diagnostic=diagnostic,
            gate_collapsed=gate_collapsed, empty_replacements=empty_replacements,
        )
        return {key: getattr(self, key) for key in _BROADCAST_STATE}

    def _score(self, model, args) -> dict[str, Any]:
        """Score the gate on the benchmark, and the diagnostics this run asks for."""
        trainer = self.trainer
        result = evaluate_gate_model(
            model=model, dataset=self.dataset, collator=self.collator,
            device=args.device, batch_size=args.per_device_train_batch_size,
            thresholds=MONITOR_THRESHOLDS, show_progress=False,
        )
        if self.replacement:
            result["ctc_diagnostic"] = evaluate_gold_span_replacement(
                model=model, dataset=self.paired_dataset,
                collator=trainer.data_collator, device=args.device,
                num_samples=self.diagnostic_samples,
                batch_size=args.per_device_train_batch_size,
            )
        if self.ip_dataset is not None:
            # The whole held-out set, so a fine-tune that lifts IP recall shows
            # whether it cost any other type its recall on the same documents.
            result["ip_detection"] = evaluate_gate_model(
                model=model, dataset=self.ip_dataset, collator=trainer.data_collator,
                device=args.device, batch_size=args.per_device_train_batch_size,
                thresholds=MONITOR_THRESHOLDS, show_progress=False,
            )
            if self.replacement:
                result["ip_diagnostic"] = ip_replacement_diagnostic(
                    model=model, dataset=self.ip_dataset,
                    collator=trainer.data_collator, device=args.device,
                    batch_size=args.per_device_train_batch_size,
                )
        return result

    def _snapshot_if_best(self, model, result, eligible, snapshot: Path) -> None:
        """Save the checkpoint when its best eligible F1 beats every earlier validation."""
        selected = max(eligible, key=lambda row: row["f1"]) if eligible else None
        if selected is None or not selected["f1"] > self.best_f1:
            return
        self.best_f1 = selected["f1"]
        save_model_checkpoint(model, snapshot)
        # The frozen threshold a holdout run carries in as
        # evaluation.selection_json; the checkpoint's own metadata records
        # the objective it was trained under.
        (snapshot / "selection.json").write_text(
            json.dumps(
                {**result, "selected_threshold": selected["copy_threshold"]},
                indent=2,
            )
        )

    def _track_collapse(
        self, state, root: Path, *, fixed, diagnostic, gate_collapsed, empty_replacements
    ) -> None:
        """Count consecutive collapsed validations past the grace period, and warn on a run of them."""
        self.bad_gate_count = (
            self.bad_gate_count + 1
            if gate_collapsed and state.global_step >= GATE_GRACE_STEPS
            else 0
        )
        self.bad_replacement_count = (
            self.bad_replacement_count + 1
            if empty_replacements and state.global_step >= REPLACEMENT_GRACE_STEPS
            else 0
        )
        if (
            self.bad_gate_count < CONSECUTIVE_BAD_VALIDATIONS
            and self.bad_replacement_count < CONSECUTIVE_BAD_VALIDATIONS
        ):
            return
        warning = {
            "step": state.global_step,
            "epoch": state.epoch,
            "reason": "persistent gate or empty replacement collapse",
            "metrics": _compact(fixed),
            "empty_span_fraction": (
                None if diagnostic is None else diagnostic["empty_span_fraction"]
            ),
        }
        self.quality_warnings.append(warning)
        with (root / "quality_warnings.jsonl").open("a") as handle:
            handle.write(json.dumps(warning) + "\n")
        print("QUALITY_WARNING " + json.dumps(warning), flush=True)


__all__ = [
    "CONSECUTIVE_BAD_VALIDATIONS",
    "EMPTY_REPLACEMENT_FRACTION",
    "MONITOR_THRESHOLDS",
    "ReplacementValidationCallback",
    "evaluate_gold_span_replacement",
    "ip_replacement_diagnostic",
    "token_edit_distance",
]
