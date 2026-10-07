"""ReGen training reporting and validation callback.

These pin the two things a run is judged on: the component losses and gate
rates it logs, and the eligibility rule that decides which checkpoint gets
saved.
"""

import sys
from types import SimpleNamespace

import pytest
import torch

from src.edit_regen.evaluation.regen.gate import DEGENERATE_FPR, DEGENERATE_RECALL, gate_rates
from src.edit_regen.trainer.replacement_callbacks import ReplacementValidationCallback
from src.edit_regen.trainer.reporting import (
    ReGenReportBatch,
    ReGenReportingStrategy,
    log_validation_metrics,
    replacement_validation_logs,
)


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.upsample_factor = 2
        self.slot_token_id = 151643
        self.train()


class _Accelerator:
    num_processes = 1

    @staticmethod
    def reduce(value, reduction="sum"):
        assert reduction == "sum"
        return value

    @staticmethod
    def unwrap_model(model):
        return model


class _Trainer:
    def __init__(self, model):
        self.model = model
        self.accelerator = _Accelerator()
        self.args = SimpleNamespace(report_to=[])


def _batch(copy_loss, edit_loss, token_loss, counts):
    outputs = SimpleNamespace(
        copy_loss=torch.tensor(copy_loss),
        edit_loss=torch.tensor(edit_loss),
        token_loss=torch.tensor(token_loss),
        counts=torch.tensor(counts),
    )
    return ReGenReportBatch(model_inputs={}, outputs=outputs, copy_token_id=10, token_loss=None)


def test_reporting_logs_component_losses_and_gate_rates():
    model = _Model()
    trainer = _Trainer(model)
    strategy = ReGenReportingStrategy()
    # [true edit, false edit, missed edit, true copy]
    strategy.capture(trainer=trainer, model=model, batch=_batch(1.0, 3.0, 10.0, [6, 2, 2, 90]))
    strategy.capture(trainer=trainer, model=model, batch=_batch(3.0, 1.0, 20.0, [4, 2, 4, 90]))

    logs = {"loss": 15.0}
    strategy.flush(trainer=trainer, logs=logs)
    assert logs["ctc_loss"] == pytest.approx(15.0)
    assert logs["copy_loss"] == pytest.approx(2.0)
    assert logs["edit_loss"] == pytest.approx(2.0)
    assert logs["gate_precision"] == pytest.approx(10 / 14)
    assert logs["gate_recall"] == pytest.approx(10 / 16)
    assert logs["gate_fpr"] == pytest.approx(4 / 184)
    # The window is consumed, so the next log event starts clean.
    second = {"loss": 15.0}
    strategy.flush(trainer=trainer, logs=second)
    assert "copy_loss" not in second


def test_reporting_names_the_replacement_loss_after_its_objective():
    """The left-to-right CE ablation must not log its loss as a CTC one."""
    model = _Model()
    trainer = _Trainer(model)
    strategy = ReGenReportingStrategy(token_loss_name="ce_loss")
    strategy.capture(trainer=trainer, model=model, batch=_batch(1.0, 1.0, 4.0, [1, 1, 1, 1]))
    logs = {"loss": 1.0}
    strategy.flush(trainer=trainer, logs=logs)
    assert logs["ce_loss"] == pytest.approx(4.0)
    assert "ctc_loss" not in logs


def test_reporting_is_independent_of_wandb_being_configured():
    """The only interpretable view of this loss must survive report_to=[]."""
    model = _Model()
    trainer = _Trainer(model)
    assert trainer.args.report_to == []
    strategy = ReGenReportingStrategy()
    assert strategy.should_capture(trainer=trainer, model=model)
    model.eval()
    assert not strategy.should_capture(trainer=trainer, model=model)


def test_reporting_skips_log_events_without_a_training_loss():
    model = _Model()
    trainer = _Trainer(model)
    strategy = ReGenReportingStrategy()
    strategy.capture(trainer=trainer, model=model, batch=_batch(1.0, 1.0, 1.0, [1, 1, 1, 1]))
    logs = {"eval_loss": 1.0}
    strategy.flush(trainer=trainer, logs=logs)
    assert logs == {"eval_loss": 1.0}


def _callback(**kwargs):
    return ReplacementValidationCallback(
        SimpleNamespace(),
        paired_dataset=object(),
        every=kwargs.pop("every", 100),
        samples=kwargs.pop("samples", 512),
        **kwargs,
    )


def test_callback_rejects_impossible_cadence():
    with pytest.raises(ValueError, match="positive"):
        _callback(every=0)
    with pytest.raises(ValueError, match="positive"):
        _callback(samples=0)


def test_degenerate_gate_thresholds_are_the_recorded_ones():
    """An all-edit classifier scores well on a PII-dense benchmark and is still
    a failed detector, so these bounds gate checkpoint selection."""
    assert DEGENERATE_FPR == 0.98
    assert DEGENERATE_RECALL == 0.005


def _validation_result():
    """One validation event in the shape the callback writes to validation.jsonl."""
    def row(threshold, found, spurious, missed, edited_copy):
        # Built through `gate_rates`, so the keys the callback reads are the
        # ones a real sweep row has: a hand-written fixture drifted from it
        # once already and the drift only surfaced in training.
        return {
            "copy_threshold": threshold,
            **gate_rates(
                true_positives=found, false_positives=spurious,
                false_negatives=missed, copy_tokens_edited=edited_copy,
                copy_tokens=100,
            ),
            "off_target_edit_rate": 0.05, "off_target_tokens": 20,
            "pii_type_metrics": {
                "EMAIL": {
                    "true_positives": 3, "false_negatives": 1,
                    "edit_count": 4, "recall": 0.75, "sample_count": 4,
                },
            },
            "off_target_metrics": {
                "TIME": {
                    "edited_tokens": 1, "copied_tokens": 19,
                    "token_count": 20, "edit_rate": 0.05, "sample_count": 6,
                },
            },
        }

    return {
        "sample_count": 512,
        "elapsed_seconds": 12.5,
        "thresholds": [row(0.5, 6, 2, 2, 2), row(0.75, 9, 1, 1, 20)],
        "ctc_diagnostic": {
            "scope": "gold-span-replacement-diagnostic",
            "spans": 40, "empty_spans": 4, "exact_spans": 10,
            "blank_slots": 30, "slots": 80,
            "target_tokens": 100, "output_tokens": 90, "edit_distance": 25,
            "empty_span_fraction": 0.1, "exact_span_rate": 0.25,
            "blank_fraction": 0.375, "output_target_length_ratio": 0.9,
            "token_error_rate": 0.25,
            "examples": [{"type": "EMAIL", "target": "a@b.c", "prediction": "a@b"}],
        },
        "health": {
            "step": 100,
            "gate_degenerate_at_fixed_threshold": False,
            "replacement_all_empty": False,
        },
        "eligible_for_detection_selection": True,
    }


def test_every_count_a_sweep_row_carries_is_logged():
    """The callback reads a row of the sweep, so its key set is that row's: a
    count `gate_rates` stops emitting must stop being read in the same commit,
    which is how the in-loop validation broke once."""
    logs = replacement_validation_logs(_validation_result())
    counts = set(gate_rates(
        true_positives=6, false_positives=2, false_negatives=2,
        copy_tokens_edited=2, copy_tokens=100,
    )) - {"precision", "recall", "f1", "fpr"}
    assert {f"valid_detect/{name}" for name in counts} <= set(logs)


def test_validation_logs_split_detection_from_replacement():
    """The two questions -- found the span, rewrote it -- stay separately selectable,
    and each per-threshold / per-type family is its own W&B section."""
    logs = replacement_validation_logs(_validation_result())

    assert {name.split("/")[0] for name in logs} == {
        "valid_detect", "valid_detect_sweep", "valid_detect_pii_recall",
        "valid_detect_off_target", "valid_replace",
    }
    assert not any(name.count("/") > 1 for name in logs)
    # The headline gate rates are the fixed 0.5 threshold's, not the sweep's best.
    assert logs["valid_detect/f1"] == pytest.approx(0.75)
    assert logs["valid_detect/fpr"] == pytest.approx(0.02)
    assert logs["valid_detect/best_f1"] == pytest.approx(0.9)
    assert logs["valid_detect/best_copy_threshold"] == pytest.approx(0.75)
    assert logs["valid_detect_sweep/f1@0.75"] == pytest.approx(0.9)
    assert logs["valid_detect_pii_recall/EMAIL"] == pytest.approx(0.75)
    # PII the editor never rewrites is a copy target, reported as an off-target
    # edit rate rather than as a missed detection.
    assert "valid_detect_pii_recall/TIME" not in logs
    assert logs["valid_detect_off_target/TIME"] == pytest.approx(0.05)
    assert logs["valid_detect/off_target_edit_rate"] == pytest.approx(0.05)
    assert logs["valid_detect/eligible_for_selection"] == 1.0
    assert logs["valid_replace/token_error_rate"] == pytest.approx(0.25)
    assert logs["valid_replace/empty_span_fraction"] == pytest.approx(0.1)
    assert logs["valid_replace/spans"] == 40.0
    assert logs["valid_replace/all_empty"] == 0.0
    # Non-scalar diagnostics stay in the JSONL record.
    assert all(
        key not in logs
        for key in ("valid_replace/examples", "valid_replace/scope")
    )
    assert all(isinstance(value, float) for value in logs.values())
    # A run naming no held-out IP set logs no IP rate.
    assert "valid_replace/IP_token_error_rate" not in logs


def test_the_held_out_ip_set_logs_its_token_error_rate_and_every_types_recall():
    result = _validation_result()
    result["ip_diagnostic"] = {"documents": 936, "spans": 936, "target_tokens": 9000,
                               "edit_distance": 900, "exact": 400, "token_error_rate": 0.1,
                               "per_field": {"username": {"spans": 10, "exact_rate": 0.3,
                                                          "token_error_rate": 0.4}}}
    # The IP set scored like the benchmark: its own sweep and per-type recall.
    benchmark = _validation_result()
    result["ip_detection"] = {"sample_count": 936, "thresholds": benchmark["thresholds"],
                              "elapsed_seconds": 1.0}
    logs = replacement_validation_logs(result)
    assert logs["valid_replace/IP_token_error_rate"] == pytest.approx(0.1)
    assert logs["valid_ip_detect/recall"] == pytest.approx(logs["valid_detect/recall"])
    assert logs["valid_ip_detect/sample_count"] == 936.0
    assert logs["valid_ip_detect_pii_recall/EMAIL"] == pytest.approx(0.75)
    # The gold-span rewrite per field, new benchmaxx fields included.
    assert logs["valid_ip_replace_exact/username"] == pytest.approx(0.3)
    assert logs["valid_ip_replace_token_error/username"] == pytest.approx(0.4)
    assert not any(name.count("/") > 1 for name in logs)
    # Without the set, none of it is logged.
    assert not any(name.startswith("valid_ip_detect")
                   for name in replacement_validation_logs(_validation_result()))


def test_the_first_validation_runs_before_any_update_and_then_on_the_cadence():
    callback = ReplacementValidationCallback(
        SimpleNamespace(), paired_dataset=None, every=100, samples=8)
    steps = []

    def validate(args, state):
        steps.append(state.global_step)
        return {"best_f1": 0.0, "bad_gate_count": 0, "bad_replacement_count": 0,
                "last_health": None, "quality_warnings": []}

    callback._validate = validate
    args, control = SimpleNamespace(device="cpu"), SimpleNamespace()
    for step in (0, 1, 2, 100, 150, 200):
        state = SimpleNamespace(global_step=step)
        if step == 0:
            callback.on_train_begin(args, state, control)
        else:
            callback.on_step_end(args, state, control)
    callback.on_train_end(args, SimpleNamespace(global_step=230), control)
    assert steps == [0, 100, 200, 230]


def test_validation_metrics_reach_wandb_without_a_trainer_log_event(monkeypatch):
    """Trainer.log would print the wall of numbers these metrics exist to avoid."""
    posted = []
    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(run=SimpleNamespace(log=posted.append)),
    )
    trainer = _Trainer(_Model())

    assert not log_validation_metrics(trainer=trainer, values={"a": 1.0}, step=7)
    assert posted == []

    trainer.args.report_to = ["wandb"]
    assert log_validation_metrics(trainer=trainer, values={"a": 1.0}, step=7)
    assert posted == [{"a": 1.0, "train/global_step": 7}]
