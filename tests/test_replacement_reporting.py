"""ReGen training reporting and validation callback.

These pin the two things a run is judged on: the component losses and gate
rates it logs, and the eligibility rule that decides which checkpoint gets
saved.
"""

import json
import sys
from types import SimpleNamespace

import pytest
import torch

from src.edit_regen.trainer.replacement_callbacks import (
    DEGENERATE_FPR,
    DEGENERATE_RECALL,
    ReplacementValidationCallback,
    replacement_metadata,
)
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


def _batch(copy_loss, edit_loss, token_loss, counts, kl_loss=None, posterior_std=None, kl_beta=None):
    outputs = SimpleNamespace(
        copy_loss=torch.tensor(copy_loss),
        edit_loss=torch.tensor(edit_loss),
        token_loss=torch.tensor(token_loss),
        counts=torch.tensor(counts),
        kl_loss=None if kl_loss is None else torch.tensor(kl_loss),
        posterior_std=None if posterior_std is None else torch.tensor(posterior_std),
    )
    return ReGenReportBatch(
        model_inputs={}, outputs=outputs, copy_token_id=10, token_loss=None, kl_beta=kl_beta
    )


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
    # Without a trainable posterior nothing variational is logged.
    assert not {"kl_loss", "kl_beta", "posterior_std"} & set(logs)


def test_reporting_logs_the_kl_terms_of_a_run_that_trains_its_posterior():
    """The CTC-VAE stage: KL, its ramped beta and the posterior scale join the window."""
    model = _Model()
    trainer = _Trainer(model)
    strategy = ReGenReportingStrategy()
    strategy.capture(trainer=trainer, model=model, batch=_batch(
        0.0, 0.0, 10.0, [0, 0, 8, 92], kl_loss=4.0, posterior_std=0.5, kl_beta=0.0002,
    ))
    strategy.capture(trainer=trainer, model=model, batch=_batch(
        0.0, 0.0, 20.0, [0, 0, 8, 92], kl_loss=6.0, posterior_std=0.7, kl_beta=0.0004,
    ))
    logs = {"loss": 15.0}
    strategy.flush(trainer=trainer, logs=logs)
    assert logs["ctc_loss"] == pytest.approx(15.0)
    assert logs["kl_loss"] == pytest.approx(5.0)
    assert logs["posterior_std"] == pytest.approx(0.6)
    assert logs["kl_beta"] == pytest.approx(0.0003)
    # A KL term without the beta that weighed it is a reporting bug, not a window.
    with pytest.raises(ValueError, match="beta"):
        strategy.capture(trainer=trainer, model=model, batch=_batch(
            0.0, 0.0, 1.0, [0, 0, 1, 1], kl_loss=1.0, posterior_std=0.1,
        ))
    # A run is variational or it is not; the two kinds never share a window.
    with pytest.raises(ValueError, match="variational"):
        strategy.capture(trainer=trainer, model=model, batch=_batch(0.0, 0.0, 1.0, [0, 0, 1, 1]))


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


def test_sidecar_metadata_records_the_objective_contract():
    metadata = replacement_metadata(_Model())
    assert metadata == {
        "objective": "single-pass-expanded-ctc-v1",
        "upsample_factor": 2,
        "blank_token_id": 151643,
        "decoder": "greedy-ctc-collapse",
    }
    # It must round-trip through JSON unchanged; the evaluators hash the file.
    assert json.loads(json.dumps(metadata)) == metadata


def test_the_final_checkpoint_carries_the_same_sidecar(tmp_path):
    """The benchmarks score <run>/model.pth, not the validation snapshot."""
    from src.edit_regen.trainer.profile_conditioned_regen import (
        ProfileConditionedReGenTrainer,
    )

    model = _Model()
    trainer = object.__new__(ProfileConditionedReGenTrainer)
    trainer._adapter_model = lambda: model
    sidecar = trainer.finalize_training_artifacts(tmp_path / "model.pth")
    assert sidecar == tmp_path / "replacement_objective.json"
    assert json.loads(sidecar.read_text()) == replacement_metadata(model)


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
    def row(threshold, f1, recall, fpr):
        return {
            "copy_threshold": threshold,
            "true_positives": 6, "false_positives": 2,
            "false_negatives": 2, "true_negatives": 90,
            "precision": 0.75, "recall": recall, "f1": f1, "fpr": fpr,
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
        "thresholds": [row(0.5, 0.6, 0.5, 0.02), row(0.75, 0.8, 0.9, 0.2)],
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
    assert logs["valid_detect/f1"] == pytest.approx(0.6)
    assert logs["valid_detect/fpr"] == pytest.approx(0.02)
    assert logs["valid_detect/best_f1"] == pytest.approx(0.8)
    assert logs["valid_detect/best_copy_threshold"] == pytest.approx(0.75)
    assert logs["valid_detect_sweep/f1@0.75"] == pytest.approx(0.8)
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
