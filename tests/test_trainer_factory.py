from types import SimpleNamespace

import pytest
import torch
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
from src.edit_regen.trainer.vae_profile_encoding import (
    VAEProfileEncodingTrainer,
    kl_beta_for_step,
)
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
        "replacement_loss_reduction": "target_tokens",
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
        replacement_loss_reduction="profiles",
    )
    assert factory.get_trainer(model, None, None, warmup) == "trainer"
    assert captured["kwargs"]["trainer_kwargs"] == {
        "lambda_copy": 0.0,
        "lambda_edit": 0.0,
        "lambda_token": 1.0,
        "replacement_loss_reduction": "profiles",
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
    beta = kl_beta_for_step
    assert beta(0, 500, 0.1) == pytest.approx(0.0)
    assert beta(24, 500, 0.1) == pytest.approx((24 / 49) * 0.001)
    assert beta(49, 500, 0.1) == pytest.approx(0.001)
    assert beta(499, 500, 0.1) == pytest.approx(0.001)


def test_vae_beta_schedule_respects_custom_beta_max():
    beta = kl_beta_for_step
    assert beta(0, 500, 0.1, beta_max=0.5) == pytest.approx(0.0)
    assert beta(24, 500, 0.1, beta_max=0.5) == pytest.approx((24 / 49) * 0.5)
    assert beta(49, 500, 0.1, beta_max=0.5) == pytest.approx(0.5)
    assert beta(499, 500, 0.1, beta_max=0.5) == pytest.approx(0.5)


def _regen_trainer(reduction, *, global_step=10, max_steps=100):
    """A ReGenTrainer shell with only what compute_loss reads."""
    trainer = object.__new__(ReGenTrainer)
    trainer.lambda_copy, trainer.lambda_edit, trainer.lambda_token = 0.0, 0.0, 1.0
    trainer.replacement_loss_reduction = reduction
    trainer.state = SimpleNamespace(global_step=global_step, max_steps=max_steps)
    trainer.args = SimpleNamespace(vae_kl_warmup_ratio=0.2, vae_kl_beta_max=0.001, max_steps=0)
    trainer._reporting_strategy = SimpleNamespace(
        should_capture=lambda **kwargs: True, capture=lambda **kwargs: trainer.captured.append(kwargs["batch"]),
    )
    trainer.captured = []
    return trainer


class _SpanModel(torch.nn.Module):
    """Returns a fixed per-target-token CTC over 3 profiles, optionally with a KL."""

    def __init__(self, kl_loss=None):
        super().__init__()
        self.kl_loss = kl_loss
        self.train()

    def forward(self, **inputs):
        from src.edit_regen.models.regen import RegenLMOutput

        return RegenLMOutput(
            copy_logits=torch.zeros(3, 4), copy_loss=torch.tensor(7.0), edit_loss=torch.tensor(9.0),
            token_loss=torch.tensor(2.0), counts=torch.zeros(4), target_tokens=30,
            kl_loss=None if self.kl_loss is None else torch.tensor(self.kl_loss),
            posterior_std=None if self.kl_loss is None else torch.tensor(0.3),
        )


def test_regen_trainer_reduces_the_ctc_term_per_profile_and_adds_the_ramped_kl():
    """The CTC reconstruction objective: each profile's summed span NLL averaged
    over profiles (the CE VAE's convention), plus beta times the mean KL."""
    inputs = {"input_ids": torch.zeros(3, 4, dtype=torch.long), "other_fields": {"x": 1}}

    per_token = _regen_trainer("target_tokens")
    assert per_token.compute_loss(_SpanModel(), inputs).item() == pytest.approx(2.0)

    per_profile = _regen_trainer("profiles")
    # 2.0 per token over 30 target tokens is 60 summed, 20 per profile.
    assert per_profile.compute_loss(_SpanModel(), inputs).item() == pytest.approx(20.0)

    # Step 10 of 100 with a 20% ramp: beta = 10/19 of the maximum.
    variational = _regen_trainer("profiles")
    loss = variational.compute_loss(_SpanModel(kl_loss=100.0), inputs)
    beta = kl_beta_for_step(10, 100, 0.2, 0.001)
    assert loss.item() == pytest.approx(20.0 + beta * 100.0)
    # The window reports the per-token CTC and the beta that was applied.
    (batch,) = variational.captured
    assert batch.token_loss.item() == pytest.approx(2.0)
    assert batch.kl_beta == pytest.approx(beta)
    assert "other_fields" not in batch.model_inputs

    with pytest.raises(ValueError, match="replacement_loss_reduction"):
        ReGenTrainer.__init__(object.__new__(ReGenTrainer), replacement_loss_reduction="spans")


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
