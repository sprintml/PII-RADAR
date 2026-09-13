from types import SimpleNamespace

import pytest
from transformers import PrinterCallback, ProgressCallback, Trainer

from src.edit_regen.trainer import factory
from src.edit_regen.data import DataMode
from src.edit_regen.trainer.callbacks import (
    CompactPrinterCallback,
    CompactProgressCallback,
    _console_logs,
    use_compact_console_logging,
)
from src.edit_regen.trainer.profile_conditioned_regen import (
    ProfileConditionedReGenTrainer,
)
from src.edit_regen.trainer.profile_encoding import ProfileEncodingTrainer
from src.edit_regen.trainer.reporting import VAEProfileReportingStrategy
from src.edit_regen.trainer.vae_profile_encoding import VAEProfileEncodingTrainer
from src.edit_regen.trainer.regen import ReGenTrainer


@pytest.mark.parametrize(
    ("trainer_class", "expected_class", "expected_mode"),
    [
        ("Trainer", Trainer, DataMode.TEXT),
        ("ReGenTrainer", ReGenTrainer, DataMode.REGEN),
        (
            "ProfileEncodingTrainer",
            ProfileEncodingTrainer,
            DataMode.PROFILE_RECONSTRUCTION,
        ),
        (
            "VAEProfileEncodingTrainer",
            VAEProfileEncodingTrainer,
            DataMode.PROFILE_RECONSTRUCTION,
        ),
    ],
)
def test_get_trainer_dispatches_with_the_expected_collator(
    monkeypatch,
    trainer_class,
    expected_class,
    expected_mode,
):
    captured = {}

    def fake_get_trainer(selected_class, *args, **kwargs):
        captured.update(selected_class=selected_class, kwargs=kwargs)
        return "trainer"

    monkeypatch.setattr(factory, "_get_trainer", fake_get_trainer)
    training_args = SimpleNamespace(
        trainer_class=trainer_class,
        lambda_copy=1.0,
        lambda_edit=1.0,
        lambda_token=1.0,
    )

    assert factory.get_trainer(None, None, None, training_args) == "trainer"
    assert captured["selected_class"] is expected_class
    assert captured["kwargs"].get("data_mode", DataMode.TEXT) is expected_mode


def test_get_trainer_rejects_unresolved_or_unknown_selection():
    for trainer_class in ("auto", "UnknownTrainer"):
        training_args = SimpleNamespace(trainer_class=trainer_class)
        with pytest.raises(ValueError, match="Unknown text trainer_class"):
            factory.get_trainer(None, None, None, training_args)


def test_conditioned_trainer_receives_the_loss_weights(monkeypatch):
    captured = {}

    def fake_get_trainer(selected_class, *args, **kwargs):
        captured.update(selected_class=selected_class, kwargs=kwargs)
        return "trainer"

    monkeypatch.setattr(factory, "_get_trainer", fake_get_trainer)
    training_args = SimpleNamespace(
        trainer_class="ProfileConditionedReGenTrainer",
        lambda_copy=0.1,
        lambda_edit=0.1,
        lambda_token=1.0,
    )

    assert factory.get_trainer(None, None, None, training_args) == "trainer"
    assert captured["selected_class"] is ProfileConditionedReGenTrainer
    assert captured["kwargs"]["data_mode"] is DataMode.PROFILE_CONDITIONED_REGEN
    assert captured["kwargs"]["trainer_kwargs"] == {
        "lambda_copy": 0.1,
        "lambda_edit": 0.1,
        "lambda_token": 1.0,
    }


def test_detection_only_run_refuses_a_trainable_frame_expansion():
    """lambda_token=0 never reaches the frames, so training them would hang DDP."""
    training_args = SimpleNamespace(
        trainer_class="ProfileConditionedReGenTrainer",
        lambda_copy=0.1,
        lambda_edit=0.1,
        lambda_token=0.0,
    )
    model = SimpleNamespace(trainable_components=("loras", "copy_gate", "frame_expand"))
    with pytest.raises(ValueError, match="frame_expand"):
        factory.get_trainer(model, None, None, training_args)


def test_replacement_only_run_refuses_a_trainable_copy_gate():
    """lambda_copy=lambda_edit=0 send the gate nothing; training it would only record it as trained."""
    training_args = SimpleNamespace(
        trainer_class="ProfileConditionedReGenTrainer",
        lambda_copy=0.0,
        lambda_edit=0.0,
        lambda_token=1.0,
    )
    model = SimpleNamespace(trainable_components=("loras", "copy_gate", "frame_expand"))
    with pytest.raises(ValueError, match="copy_gate"):
        factory.get_trainer(model, None, None, training_args)


def test_warmup_validation_needs_the_replacement_term(monkeypatch):
    captured = {}

    def fake_get_trainer(selected_class, *args, **kwargs):
        captured.update(kwargs=kwargs)
        return "trainer"

    monkeypatch.setattr(factory, "_get_trainer", fake_get_trainer)
    model = SimpleNamespace(trainable_components=("loras", "frame_expand"))
    warmup = SimpleNamespace(
        trainer_class="ProfileConditionedReGenTrainer",
        lambda_copy=0.0,
        lambda_edit=0.0,
        lambda_token=1.0,
        replacement_validation="warmup",
    )
    assert factory.get_trainer(model, None, None, warmup) == "trainer"
    assert captured["kwargs"]["trainer_kwargs"] == {
        "lambda_copy": 0.0,
        "lambda_edit": 0.0,
        "lambda_token": 1.0,
    }
    detection_only = SimpleNamespace(
        trainer_class="ProfileConditionedReGenTrainer",
        lambda_copy=0.1,
        lambda_edit=0.1,
        lambda_token=0.0,
        replacement_validation="warmup",
    )
    with pytest.raises(ValueError, match="replacement_validation=warmup"):
        factory.get_trainer(
            SimpleNamespace(trainable_components=("loras", "copy_gate")),
            None, None, detection_only,
        )


def test_detection_only_run_passes_its_zero_token_weight_through(monkeypatch):
    captured = {}

    def fake_get_trainer(selected_class, *args, **kwargs):
        captured.update(kwargs=kwargs)
        return "trainer"

    monkeypatch.setattr(factory, "_get_trainer", fake_get_trainer)
    training_args = SimpleNamespace(
        trainer_class="ProfileConditionedReGenTrainer",
        lambda_copy=0.1,
        lambda_edit=0.1,
        lambda_token=0.0,
    )
    model = SimpleNamespace(trainable_components=("loras", "copy_gate"))

    assert factory.get_trainer(model, None, None, training_args) == "trainer"
    assert captured["kwargs"]["trainer_kwargs"]["lambda_token"] == 0.0


def test_vae_beta_schedule_reaches_default_max_after_first_tenth():
    beta = VAEProfileEncodingTrainer.beta_for_step
    assert beta(0, 500, 0.1) == pytest.approx(0.0)
    assert beta(24, 500, 0.1) == pytest.approx((24 / 49) * 0.001)
    assert beta(49, 500, 0.1) == pytest.approx(0.001)
    assert beta(499, 500, 0.1) == pytest.approx(0.001)


def test_vae_beta_schedule_respects_custom_beta_max():
    beta = VAEProfileEncodingTrainer.beta_for_step
    assert beta(0, 500, 0.1, beta_max=0.5) == pytest.approx(0.0)
    assert beta(24, 500, 0.1, beta_max=0.5) == pytest.approx((24 / 49) * 0.5)
    assert beta(49, 500, 0.1, beta_max=0.5) == pytest.approx(0.5)
    assert beta(499, 500, 0.1, beta_max=0.5) == pytest.approx(0.5)


def test_vae_trainer_owns_the_centralized_reporting_strategy(monkeypatch):
    model = SimpleNamespace(
        variational_enabled=True,
        checkpoint_state_dict=lambda: {},
        checkpoint_metadata=lambda: {},
    )

    def fake_profile_trainer_init(self, *args, **kwargs):
        del args
        self.model = kwargs["model"]
        self._eos_token_id = None
        self._pad_token_id = None
        self.accelerator = SimpleNamespace(
            unwrap_model=lambda wrapped, keep_torch_compile: wrapped
        )

    monkeypatch.setattr(
        ProfileEncodingTrainer,
        "__init__",
        fake_profile_trainer_init,
    )

    trainer = VAEProfileEncodingTrainer(model=model)

    assert trainer.model_accepts_loss_kwargs is False
    assert isinstance(trainer._reporting_strategy, VAEProfileReportingStrategy)
    assert trainer._reporting_strategy._reconstruction_split.buckets == ()


def test_vae_trainer_reports_eos_and_pad_targets_from_its_tokenizer(monkeypatch):
    model = SimpleNamespace(
        variational_enabled=True,
        checkpoint_state_dict=lambda: {},
        checkpoint_metadata=lambda: {},
    )

    def fake_profile_trainer_init(self, *args, **kwargs):
        del args
        self.model = kwargs["model"]
        # Qwen3 closes a profile with <|im_end|> and pads with <|endoftext|>.
        self._eos_token_id = 151645
        self._pad_token_id = 151643
        self.accelerator = SimpleNamespace(
            unwrap_model=lambda wrapped, keep_torch_compile: wrapped
        )

    monkeypatch.setattr(
        ProfileEncodingTrainer,
        "__init__",
        fake_profile_trainer_init,
    )

    trainer = VAEProfileEncodingTrainer(model=model)

    assert trainer._reporting_strategy._reconstruction_split.buckets == (
        ("eos_tokens", 151645),
        ("pad_tokens", 151643),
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

    assert _console_logs(logs) == {
        "loss": 6.5,
        "profile_token_accuracy": 0.18,
        "epoch": 0.1,
    }
    assert set(logs) == {
        "loss",
        "grad_norm",
        "learning_rate",
        "profile_token_accuracy",
        "profile_key_token_accuracy",
        "profile_value_token_accuracy",
        "profile_exact_match",
        "epoch",
    }


@pytest.mark.parametrize(
    ("disable_tqdm", "removed", "added"),
    [
        (False, ProgressCallback, CompactProgressCallback),
        (True, PrinterCallback, CompactPrinterCallback),
    ],
)
def test_compact_console_logging_replaces_only_display_callback(
    disable_tqdm,
    removed,
    added,
):
    trainer = SimpleNamespace(
        args=SimpleNamespace(disable_tqdm=disable_tqdm),
        removed=[],
        added=[],
    )
    trainer.remove_callback = trainer.removed.append
    trainer.add_callback = trainer.added.append

    use_compact_console_logging(trainer)

    assert trainer.removed == [removed]
    assert trainer.added == [added]
