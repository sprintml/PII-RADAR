"""ReGen training reporting and validation callback.

These pin the two things a run is judged on: the component losses and gate
rates it logs, and the eligibility rule that decides which checkpoint gets
saved.
"""

import json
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
    return ReGenReportBatch(
        model_inputs={}, outputs=outputs, copy_token_id=10, token_loss=None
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
        "objective": "single-pass-upsampled-ctc-v1",
        "upsample_factor": 2,
        "blank_token_id": 151643,
        "decoder": "greedy-ctc-collapse",
    }
    # It must round-trip through JSON unchanged; the evaluators hash the file.
    assert json.loads(json.dumps(metadata)) == metadata


def _callback(**kwargs):
    return ReplacementValidationCallback(
        SimpleNamespace(),
        paired_dataset=object(),
        every=kwargs.pop("every", 100),
        samples=kwargs.pop("samples", 512),
        **kwargs,
    )


def test_callback_rejects_impossible_cadence_and_non_boolean_stop():
    with pytest.raises(ValueError, match="positive"):
        _callback(every=0)
    with pytest.raises(ValueError, match="positive"):
        _callback(samples=0)
    with pytest.raises(TypeError, match="stop_on_collapse"):
        _callback(stop_on_collapse="yes")


def test_degenerate_gate_thresholds_are_the_recorded_ones():
    """An all-edit classifier scores well on a PII-dense benchmark and is still
    a failed detector, so these bounds gate checkpoint selection."""
    assert DEGENERATE_FPR == 0.98
    assert DEGENERATE_RECALL == 0.005
