"""Console logging and the step-limit callback."""

from types import SimpleNamespace

import pytest
from transformers import PrinterCallback, ProgressCallback, TrainerControl, TrainerState

from src.edit_regen.trainer.callbacks import (
    CompactPrinterCallback,
    CompactProgressCallback,
    StopAtStepCallback,
    _console_logs,
    use_compact_console_logging,
)


def test_console_logs_keep_only_compact_progress_fields():
    logs = {
        "loss": 6.5,
        "grad_norm": 200.0,
        "learning_rate": 1e-4,
        "profile_token_accuracy": 0.18,
        "profile_key_token_accuracy": 0.05,
        "profile_value_token_accuracy": 0.21,
        "profile_exact_match": 0.0,
        "epoch": 0.1,
    }
    before = dict(logs)

    assert _console_logs(logs) == {
        "loss": 6.5,
        "profile_token_accuracy": 0.18,
        "epoch": 0.1,
    }
    assert logs == before


@pytest.mark.parametrize(
    ("disable_tqdm", "removed", "added"),
    [
        (False, ProgressCallback, CompactProgressCallback),
        (True, PrinterCallback, CompactPrinterCallback),
    ],
)
def test_compact_console_logging_replaces_only_display_callback(disable_tqdm, removed, added):
    trainer = SimpleNamespace(
        args=SimpleNamespace(disable_tqdm=disable_tqdm), removed=[], added=[]
    )
    trainer.remove_callback = trainer.removed.append
    trainer.add_callback = trainer.added.append

    use_compact_console_logging(trainer)

    assert trainer.removed == [removed]
    assert trainer.added == [added]


def test_stop_at_step_ends_training_without_touching_the_schedule():
    callback = StopAtStepCallback(3)
    state, control = TrainerState(), TrainerControl()
    state.max_steps = 10
    state.global_step = 2
    assert not callback.on_step_end(None, state, control).should_training_stop
    state.global_step = 3
    assert callback.on_step_end(None, state, control).should_training_stop
    assert state.max_steps == 10
