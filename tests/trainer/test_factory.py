"""`get_trainer`: which trainer class and collator a run gets, and the loss-weight guards."""

from types import SimpleNamespace

import pytest
from transformers import Trainer

from src.edit_regen.data import DataMode
from src.edit_regen.trainer import factory
from src.edit_regen.trainer.profile_conditioned_regen import ProfileConditionedReGenTrainer
from src.edit_regen.trainer.regen import ReGenTrainer

HEADS = ("loras", "copy_gate", "frame_expand")


@pytest.fixture
def built(monkeypatch):
    """What `get_trainer` hands to `_get_trainer`, recorded instead of building a trainer."""
    captured = {}

    def fake_get_trainer(selected_class, *args, **kwargs):
        captured.update(selected_class=selected_class, kwargs=kwargs)
        return "trainer"

    monkeypatch.setattr(factory, "_get_trainer", fake_get_trainer)
    return captured


def conditioned_args(lambda_copy=0.1, lambda_edit=0.1, lambda_token=1.0):
    return SimpleNamespace(
        trainer_class="ProfileConditionedReGenTrainer",
        lambda_copy=lambda_copy,
        lambda_edit=lambda_edit,
        lambda_token=lambda_token,
    )


@pytest.mark.parametrize(
    ("trainer_class", "expected_class", "expected_mode"),
    [
        ("Trainer", Trainer, DataMode.TEXT),
        ("ReGenTrainer", ReGenTrainer, DataMode.REGEN),
    ],
)
def test_get_trainer_dispatches_with_the_expected_collator(
    built, trainer_class, expected_class, expected_mode
):
    training_args = SimpleNamespace(
        trainer_class=trainer_class, lambda_copy=1.0, lambda_edit=1.0, lambda_token=1.0
    )

    assert factory.get_trainer(None, None, None, training_args) == "trainer"
    assert built["selected_class"] is expected_class
    assert built["kwargs"].get("data_mode", DataMode.TEXT) is expected_mode


@pytest.mark.parametrize("trainer_class", ["auto", "UnknownTrainer"])
def test_get_trainer_rejects_unresolved_or_unknown_selection(trainer_class):
    training_args = SimpleNamespace(trainer_class=trainer_class)
    with pytest.raises(ValueError, match="Unknown text trainer_class"):
        factory.get_trainer(None, None, None, training_args)


def test_conditioned_trainer_receives_the_loss_weights(built):
    assert factory.get_trainer(None, None, None, conditioned_args()) == "trainer"
    assert built["selected_class"] is ProfileConditionedReGenTrainer
    assert built["kwargs"]["data_mode"] is DataMode.PROFILE_CONDITIONED_REGEN
    assert built["kwargs"]["trainer_kwargs"] == {
        "lambda_copy": 0.1,
        "lambda_edit": 0.1,
        "lambda_token": 1.0,
    }


def test_detection_only_run_passes_its_zero_token_weight_through(built):
    model = SimpleNamespace(trainable_components=("loras", "copy_gate"))

    assert (
        factory.get_trainer(model, None, None, conditioned_args(lambda_token=0.0)) == "trainer"
    )
    assert built["kwargs"]["trainer_kwargs"]["lambda_token"] == 0.0


@pytest.mark.parametrize(
    ("weights", "component"),
    [
        pytest.param(
            dict(lambda_token=0.0),
            "frame_expand",
            id="zero-token-weight-never-reaches-the-frames",
        ),
        pytest.param(
            dict(lambda_copy=0.0, lambda_edit=0.0),
            "copy_gate",
            id="zero-gate-weights-send-the-gate-nothing",
        ),
    ],
)
def test_a_loss_weight_that_starves_a_trained_head_is_refused(weights, component):
    """A head no loss reaches would hang DDP or be recorded as trained when it was not."""
    model = SimpleNamespace(trainable_components=HEADS)
    with pytest.raises(ValueError, match=component):
        factory.get_trainer(model, None, None, conditioned_args(**weights))
