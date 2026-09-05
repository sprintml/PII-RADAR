import sys
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import Trainer

from src.edit_regen.trainer.profile_encoding import ProfileEncodingTrainer
from src.edit_regen.trainer.reporting import (
    ProfileReportBatch,
    ProfileReportingStrategy,
    ReGenReportBatch,
    ReGenReportingStrategy,
    VAEFormatReportingStrategy,
    VAEProfileReportingStrategy,
)


class _Accelerator:
    def __init__(self, remote_counts=()):
        self.remote_counts = list(remote_counts)
        self.reduced = []
        self.reductions = []
        self.parallelism_config = None

    @property
    def reduce_calls(self):
        return len(self.reduced)

    def reduce(self, counts, reduction="sum"):
        assert reduction in {"sum", "max"}
        self.reduced.append(counts.detach().clone())
        self.reductions.append(reduction)
        reduce_index = len(self.reduced) - 1
        if reduce_index >= len(self.remote_counts):
            return counts
        remote = self.remote_counts[reduce_index]
        if (
            isinstance(remote, tuple)
            and len(remote) == 2
            and isinstance(remote[0], str)
        ):
            expected_reduction, remote = remote
            assert reduction == expected_reduction
        remote = torch.as_tensor(
            remote,
            device=counts.device,
            dtype=counts.dtype,
        )
        return counts + remote if reduction == "sum" else torch.maximum(counts, remote)


class _Tokenizer:
    def decode(
        self,
        token_ids,
        *,
        skip_special_tokens,
        clean_up_tokenization_spaces,
    ):
        assert skip_special_tokens is True
        assert clean_up_tokenization_spaces is False
        return " ".join(str(token_id) for token_id in token_ids)


def _trainer_state(
    *,
    global_step=1,
    epoch=0.25,
    logging_steps=2,
    prediction_logging_steps=None,
    report_to=("wandb",),
    logging_first_step=False,
    accelerator=None,
    tokenizer=None,
    world_process_zero=True,
):
    trainer = SimpleNamespace(
        args=SimpleNamespace(
            report_to=report_to,
            logging_first_step=logging_first_step,
            prediction_logging_steps=prediction_logging_steps,
        ),
        state=SimpleNamespace(
            global_step=global_step,
            logging_steps=logging_steps,
            epoch=epoch,
        ),
        accelerator=accelerator or _Accelerator(),
        processing_class=tokenizer,
    )
    trainer.is_world_process_zero = lambda: world_process_zero
    return trainer


def _profile_report_batch(
    *,
    outputs,
    labels,
    attention_mask=None,
    profile_token_roles=None,
    profile_field_ids=None,
):
    if profile_token_roles is None:
        profile_token_roles = torch.zeros_like(labels)
    if profile_field_ids is None:
        profile_field_ids = torch.full_like(labels, -1)
    return ProfileReportBatch(
        outputs=outputs,
        labels=labels,
        profile_token_roles=profile_token_roles,
        profile_field_ids=profile_field_ids,
        attention_mask=attention_mask,
    )


def _profile_batch():
    labels = torch.tensor(
        [
            [1, 2, 99, 99, 99],
            [3, -100, 4, 5, 99],
        ]
    )
    attention_mask = torch.tensor(
        [
            [1, 1, 0, 0, 0],
            [1, 1, 1, 1, 0],
        ]
    )
    predicted_ids = torch.tensor(
        [
            [1, 0, 0, 0, 0],
            [3, 0, 4, 5, 0],
        ]
    )
    logits = torch.full((2, 5, 6), -10.0)
    logits.scatter_(2, predicted_ids.unsqueeze(-1), 10.0)
    return _profile_report_batch(
        outputs={"loss": torch.tensor(0.0), "logits": logits},
        labels=labels,
        attention_mask=attention_mask,
    )


def _vae_batch(
    mean,
    log_variance,
    *,
    reconstruction,
    beta,
    labels,
    attention_mask=None,
    extra_outputs=None,
):
    mean = torch.as_tensor(mean, dtype=torch.float32)
    log_variance = torch.as_tensor(log_variance, dtype=torch.float32)
    if mean.ndim == 2:
        mean = mean.unsqueeze(1)
    if log_variance.ndim == 2:
        log_variance = log_variance.unsqueeze(1)
    labels = torch.as_tensor(labels, dtype=torch.long)
    if attention_mask is None:
        attention_mask = torch.ones_like(labels)
    else:
        attention_mask = torch.as_tensor(attention_mask, dtype=torch.long)
    coordinate_kl = 0.5 * (
        mean.square() + log_variance.exp() - 1.0 - log_variance
    )
    kl = coordinate_kl.sum(dim=(1, 2)).mean()
    reconstruction = torch.tensor(float(reconstruction))
    beta = torch.tensor(float(beta))
    outputs = {
        "loss": reconstruction + beta * kl,
        "reconstruction_loss": reconstruction,
        "kl_loss": kl,
        "negative_elbo": reconstruction + kl,
        "kl_beta": beta,
        "posterior_standard_deviation": torch.exp(
            0.5 * log_variance
        ).mean(),
        "posterior_mean": mean,
        "posterior_log_variance": log_variance,
        **(extra_outputs or {}),
    }
    return _profile_report_batch(
        outputs=outputs,
        labels=labels,
        attention_mask=attention_mask,
    )


def _regen_batch(*, copy_loss=1.0, edit_loss=2.0, token_loss=3.0):
    labels = torch.tensor([[9, 1, 2, 9, 3, -100]])
    predicted_ids = torch.tensor([[1, 5, 3]])
    token_logits = torch.full((1, 3, 6), -10.0)
    token_logits.scatter_(2, predicted_ids.unsqueeze(-1), 10.0)
    outputs = {
        "logits": token_logits,
        # copy, edit, edit, copy, edit, ignored
        "copy_logits": torch.tensor(
            [[[1.0], [-1.0], [1.0], [-1.0], [-1.0], [1.0]]]
        ),
        "copy_loss": torch.tensor(copy_loss),
        "edit_loss": torch.tensor(edit_loss),
        "token_loss": torch.tensor(token_loss),
    }
    model_inputs = {
        "input_ids": torch.tensor([[10, 11, 12, 13, 14, 15]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 0]]),
        "labels": labels,
    }
    return ReGenReportBatch(
        model_inputs=model_inputs,
        outputs=outputs,
        copy_token_id=9,
    )


def _install_fake_wandb(monkeypatch):
    tables = []

    class Table:
        def __init__(self, *, columns, log_mode):
            self.columns = columns
            self.log_mode = log_mode
            self.rows = []
            tables.append(self)

        def add_data(self, *values):
            self.rows.append(values)

    run = SimpleNamespace(log_calls=[])

    def log(payload, *, commit):
        run.log_calls.append((dict(payload), commit))

    run.log = log
    wandb = SimpleNamespace(Table=Table, run=run)
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    return wandb, tables


def test_report_batches_are_frozen():
    profile_batch = _profile_batch()
    regen_batch = _regen_batch()

    with pytest.raises(FrozenInstanceError):
        profile_batch.labels = torch.zeros_like(profile_batch.labels)
    with pytest.raises(FrozenInstanceError):
        regen_batch.copy_token_id = 4


def test_profile_metrics_pack_attention_valid_labels_and_ignore_minus_100():
    strategy = ProfileReportingStrategy()
    trainer = _trainer_state()
    model = nn.Linear(1, 1)

    strategy.capture(trainer=trainer, model=model, batch=_profile_batch())
    logs = {"loss": 1.0}
    strategy.flush(trainer=trainer, logs=logs)

    assert logs == {
        "loss": 1.0,
        "profile_token_accuracy": pytest.approx(4 / 5),
        "profile_exact_match": pytest.approx(1 / 2),
    }
    assert trainer.accelerator.reduce_calls == 1


def test_profile_metrics_split_key_and_value_tokens_and_exclude_eos():
    strategy = ProfileReportingStrategy()
    trainer = _trainer_state(
        tokenizer=SimpleNamespace(eos_token_id=5),
        report_to=("wandb",),
    )
    model = nn.Linear(1, 1)
    batch = _profile_batch()
    predicted_ids = torch.tensor(
        [
            [0, 2, 0, 0],
            [3, 0, 0, 0],
        ]
    )
    logits = torch.full_like(batch.outputs["logits"], -10.0)
    logits[:, :-1].scatter_(2, predicted_ids.unsqueeze(-1), 10.0)
    split_batch = _profile_report_batch(
        outputs={"loss": torch.tensor(0.0), "logits": logits},
        labels=batch.labels,
        profile_token_roles=torch.tensor(
            [[1, 2, 0, 0, 0], [1, 0, 2, 0, 0]]
        ),
        profile_field_ids=torch.tensor(
            [[0, 0, -1, -1, -1], [1, -1, 1, -1, -1]]
        ),
        attention_mask=batch.attention_mask,
    )

    strategy.capture(trainer=trainer, model=model, batch=split_batch)
    logs = {"loss": 1.0}
    strategy.flush(trainer=trainer, logs=logs)

    assert logs == {
        "loss": 1.0,
        "profile_token_accuracy": pytest.approx(2 / 5),
        "profile_key_token_accuracy": pytest.approx(1 / 2),
        "profile_value_token_accuracy": pytest.approx(1 / 2),
        "profile_value_token_accuracy/age": 1.0,
        "profile_value_token_accuracy/blood_type": 0.0,
        "profile_exact_match": 0.0,
    }
    assert trainer.accelerator.reduce_calls == 2


def test_profile_metrics_are_invariant_to_left_or_right_padding():
    predicted_ids = torch.tensor(
        [
            [1, 2, 0, 0],
            [3, 4, 5, 0],
        ]
    )
    logits = torch.full((2, 4, 6), -10.0)
    logits.scatter_(2, predicted_ids.unsqueeze(-1), 10.0)
    batches = (
        _profile_report_batch(
            outputs={"loss": torch.tensor(0.0), "logits": logits},
            labels=torch.tensor([[1, 2, 99, 99], [3, 4, 5, 99]]),
            attention_mask=torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]]),
        ),
        _profile_report_batch(
            outputs={"loss": torch.tensor(0.0), "logits": logits},
            labels=torch.tensor([[99, 99, 1, 2], [99, 3, 4, 5]]),
            attention_mask=torch.tensor([[0, 0, 1, 1], [0, 1, 1, 1]]),
        ),
    )

    for batch in batches:
        strategy = ProfileReportingStrategy()
        trainer = _trainer_state(report_to=[])
        strategy.capture(trainer=trainer, model=nn.Linear(1, 1), batch=batch)
        logs = {"loss": 1.0}
        strategy.flush(trainer=trainer, logs=logs)
        assert logs == {
            "loss": 1.0,
            "profile_token_accuracy": 1.0,
            "profile_exact_match": 1.0,
        }


@pytest.mark.parametrize(
    ("batch", "message"),
    [
        (
            _profile_report_batch(
                outputs={"logits": torch.zeros(2, 4, 8)},
                labels=torch.zeros(2, 3, dtype=torch.long),
            ),
            "loss",
        ),
        (
            _profile_report_batch(
                outputs={
                    "loss": torch.zeros(0),
                    "logits": torch.zeros(2, 4, 8),
                },
                labels=torch.zeros(2, 3, dtype=torch.long),
            ),
            "non-empty loss",
        ),
        (
            _profile_report_batch(
                outputs={"loss": torch.tensor(0.0), "logits": torch.zeros(2, 4)},
                labels=torch.zeros(2, 3, dtype=torch.long),
            ),
            "dense logits",
        ),
        (
            _profile_report_batch(
                outputs={
                    "loss": torch.tensor(0.0),
                    "logits": torch.zeros(2, 4, 8),
                },
                labels=torch.zeros(3, 3, dtype=torch.long),
            ),
            "same batch size",
        ),
        (
            _profile_report_batch(
                outputs={
                    "loss": torch.tensor(0.0),
                    "logits": torch.zeros(2, 3, 8),
                },
                labels=torch.zeros(2, 3, dtype=torch.long),
            ),
            "profile-prefix position",
        ),
        (
            _profile_report_batch(
                outputs={
                    "loss": torch.tensor(0.0),
                    "logits": torch.zeros(2, 4, 8),
                },
                labels=torch.zeros(2, 3, dtype=torch.long),
                attention_mask=torch.ones(2, 2, dtype=torch.long),
            ),
            "must match labels shape",
        ),
    ],
)
def test_profile_metrics_reject_malformed_dense_outputs(batch, message):
    strategy = ProfileReportingStrategy()
    with pytest.raises(ValueError, match=message):
        strategy.capture(
            trainer=_trainer_state(),
            model=nn.Linear(1, 1),
            batch=batch,
        )


def test_profile_metrics_capture_every_microbatch_only_before_due_log_step():
    strategy = ProfileReportingStrategy()
    model = nn.Linear(1, 1)
    batch = _profile_batch()

    not_due = _trainer_state(global_step=0, logging_steps=3)
    assert not strategy.should_capture(trainer=not_due, model=model)
    strategy.capture(trainer=not_due, model=model, batch=batch)
    strategy.flush(trainer=not_due, logs={})
    assert not_due.accelerator.reduce_calls == 0

    due = _trainer_state(global_step=2, logging_steps=3, report_to=[])
    assert strategy.should_capture(trainer=due, model=model)
    strategy.capture(trainer=due, model=model, batch=batch)
    strategy.capture(trainer=due, model=model, batch=batch)

    model.eval()
    assert not strategy.should_capture(trainer=due, model=model)
    strategy.capture(trainer=due, model=model, batch=batch)
    model.train()
    assert strategy.should_capture(trainer=due, model=model)

    logs = {"loss": 1.0}
    strategy.flush(trainer=due, logs=logs)
    assert logs == {
        "loss": 1.0,
        "profile_token_accuracy": pytest.approx(4 / 5),
        "profile_exact_match": pytest.approx(1 / 2),
    }
    assert due.accelerator.reduced[0].tolist() == [
        8,
        10,
        0,
        0,
        0,
        0,
        2,
        4,
    ]


def test_profile_metrics_honor_first_step_logging():
    strategy = ProfileReportingStrategy()
    trainer = _trainer_state(
        global_step=0,
        logging_steps=10,
        logging_first_step=True,
    )
    model = nn.Linear(1, 1)

    assert strategy.should_capture(trainer=trainer, model=model)
    strategy.capture(trainer=trainer, model=model, batch=_profile_batch())
    logs = {"loss": 1.0}
    strategy.flush(trainer=trainer, logs=logs)

    assert logs == {
        "loss": 1.0,
        "profile_token_accuracy": pytest.approx(4 / 5),
        "profile_exact_match": pytest.approx(1 / 2),
    }


def test_profile_metrics_aggregate_across_ranks_and_reset():
    accelerator = _Accelerator(remote_counts=([1, 5, 0, 0, 0, 0, 1, 1],))
    trainer = _trainer_state(accelerator=accelerator)
    strategy = ProfileReportingStrategy()

    strategy.capture(
        trainer=trainer,
        model=nn.Linear(1, 1),
        batch=_profile_batch(),
    )
    logs = {"loss": 1.0}
    strategy.flush(trainer=trainer, logs=logs)

    assert logs == {
        "loss": 1.0,
        "profile_token_accuracy": pytest.approx(1 / 2),
        "profile_exact_match": pytest.approx(2 / 3),
    }
    second_logs = {"loss": 1.0}
    strategy.flush(trainer=trainer, logs=second_logs)
    assert second_logs == {"loss": 1.0}
    assert accelerator.reduce_calls == 1


def test_profile_metrics_omit_undefined_empty_batch_metrics():
    strategy = ProfileReportingStrategy()
    trainer = _trainer_state()
    batch = _profile_report_batch(
        outputs={"loss": torch.tensor(0.0), "logits": torch.zeros(2, 4, 4)},
        labels=torch.full((2, 3), -100),
    )

    strategy.capture(trainer=trainer, model=nn.Linear(1, 1), batch=batch)
    logs = {"loss": 1.0}
    strategy.flush(trainer=trainer, logs=logs)

    assert logs == {"loss": 1.0}
    assert trainer.accelerator.reduce_calls == 1


def test_profile_reporting_never_decodes_or_creates_wandb_tables(monkeypatch):
    wandb, tables = _install_fake_wandb(monkeypatch)
    trainer = _trainer_state(
        tokenizer=SimpleNamespace(
            decode=lambda *args, **kwargs: pytest.fail("profiles must not be decoded")
        ),
    )
    strategy = ProfileReportingStrategy()
    model = nn.Linear(1, 1)
    strategy.capture(
        trainer=trainer,
        model=model,
        batch=_profile_batch(),
    )
    logs = {"loss": 1.0}
    strategy.flush(trainer=trainer, logs=logs)

    assert logs["profile_token_accuracy"] == pytest.approx(4 / 5)
    assert tables == []
    assert wandb.run.log_calls == []


def test_profile_reporting_splits_reconstruction_by_profile_eos_and_pad_targets():
    strategy = ProfileReportingStrategy(eos_token_id=99, pad_token_id=98)
    trainer = _trainer_state(global_step=0, logging_steps=1, report_to=[])
    labels = torch.tensor([[1, 2, 99, 98], [3, 99, 98, 98]])
    logits = torch.zeros((2, 5, 100))
    batch = _profile_report_batch(
        outputs={
            "loss": torch.tensor(3.0),
            "logits": logits,
            "reconstruction_token_nll": torch.tensor(
                [[1.0, 2.0, 0.5, 0.5], [3.0, 1.0, 1.0, 1.0]]
            ),
        },
        labels=labels,
    )

    strategy.capture(trainer=trainer, model=nn.Linear(1, 1), batch=batch)
    logs = {"loss": 3.0}
    strategy.flush(trainer=trainer, logs=logs)

    expected = {
        "profile_tokens": (1.0 + 2.0 + 3.0, 3),
        "eos_tokens": (0.5 + 1.0, 2),
        "pad_tokens": (0.5 + 1.0 + 1.0, 3),
    }
    for name, (nll_sum, token_count) in expected.items():
        assert logs[f"profile_reconstruction_nll/{name}"] == pytest.approx(
            nll_sum / 2
        )
        assert logs[
            f"profile_reconstruction_nll_per_token/{name}"
        ] == pytest.approx(nll_sum / token_count)
        assert logs[f"profile_target_token_fraction/{name}"] == pytest.approx(
            token_count / 8
        )


def test_profile_reporting_omits_the_split_without_target_token_ids():
    strategy = ProfileReportingStrategy()
    trainer = _trainer_state(global_step=0, logging_steps=1, report_to=[])
    strategy.capture(trainer=trainer, model=nn.Linear(1, 1), batch=_profile_batch())
    logs = {"loss": 1.0}
    strategy.flush(trainer=trainer, logs=logs)

    assert logs["profile_token_accuracy"] == pytest.approx(4 / 5)
    assert not any("reconstruction_nll" in name for name in logs)


def test_vae_reporting_aggregates_elbo_and_posterior_health_metrics():
    strategy = VAEProfileReportingStrategy()
    trainer = _trainer_state(global_step=0, logging_steps=3, report_to=[])
    model = nn.Linear(1, 1)
    batches = (
        _vae_batch(
            [[0.0, 0.0], [0.2, 0.0]],
            [[0.0, 0.0], [0.0, 0.0]],
            reconstruction=4.0,
            beta=0.5,
            labels=[[1, 2, -100], [1, 2, 3]],
        ),
        _vae_batch(
            [[0.4, 0.3]],
            [[torch.log(torch.tensor(4.0)), torch.log(torch.tensor(0.25))]],
            reconstruction=10.0,
            beta=1.0,
            labels=[[1, 2, 99]],
            attention_mask=[[1, 1, 0]],
        ),
    )

    for batch in batches:
        strategy.capture(trainer=trainer, model=model, batch=batch)
    logs = {"loss": 6.0}
    strategy.flush(trainer=trainer, logs=logs)

    means = torch.cat([batch.outputs["posterior_mean"] for batch in batches]).double()
    log_variances = torch.cat(
        [batch.outputs["posterior_log_variance"] for batch in batches]
    ).double()
    coordinate_kl = 0.5 * (
        means.square() + log_variances.exp() - 1.0 - log_variances
    )
    kl_per_profile = coordinate_kl.sum(dim=(1, 2))
    sigma = torch.exp(0.5 * log_variances)
    profile_count = means.shape[0]
    latent_dim = means.shape[1] * means.shape[2]
    reconstruction_sum = sum(
        float(batch.outputs["reconstruction_loss"]) * batch.labels.shape[0]
        for batch in batches
    )
    objective_sum = sum(
        float(batch.outputs["loss"]) * batch.labels.shape[0]
        for batch in batches
    )
    negative_elbo_sum = sum(
        float(batch.outputs["negative_elbo"]) * batch.labels.shape[0]
        for batch in batches
    )
    beta_sum = sum(
        float(batch.outputs["kl_beta"]) * batch.labels.shape[0]
        for batch in batches
    )
    weighted_kl_sum = sum(
        float(batch.outputs["kl_beta"])
        * float(batch.outputs["kl_loss"])
        * batch.labels.shape[0]
        for batch in batches
    )

    assert "profile_token_accuracy" not in logs
    assert logs["vae_objective"] == pytest.approx(objective_sum / profile_count)
    assert logs["vae_reconstruction_nll"] == pytest.approx(
        reconstruction_sum / profile_count
    )
    assert logs["vae_reconstruction_nll_per_token"] == pytest.approx(
        reconstruction_sum / 7
    )
    assert logs["vae_kl"] == pytest.approx(float(kl_per_profile.mean()))
    assert logs["vae_kl_per_latent_dimension"] == pytest.approx(
        float(kl_per_profile.mean()) / latent_dim
    )
    assert logs["vae_weighted_kl"] == pytest.approx(
        weighted_kl_sum / profile_count
    )
    assert logs["vae_negative_elbo"] == pytest.approx(
        negative_elbo_sum / profile_count
    )
    assert logs["vae_beta"] == pytest.approx(beta_sum / profile_count)
    assert logs["vae_kl_per_profile_min"] == pytest.approx(
        float(kl_per_profile.min())
    )
    assert logs["vae_kl_per_profile_max"] == pytest.approx(
        float(kl_per_profile.max())
    )
    assert logs["vae_posterior_std"] == pytest.approx(float(sigma.mean()))
    assert logs["vae_posterior_std_min"] == pytest.approx(float(sigma.min()))
    assert logs["vae_posterior_std_max"] == pytest.approx(float(sigma.max()))
    assert logs["vae_posterior_mean_l2"] == pytest.approx(
        float(means.flatten(start_dim=1).norm(dim=1).mean())
    )
    assert logs["vae_active_dimensions"] == 2.0
    assert logs["vae_active_fraction"] == 1.0
    assert logs["vae_kl_active_dimensions"] == 2.0
    assert logs["vae_kl_active_fraction"] == 1.0
    assert trainer.accelerator.reductions == ["sum", "sum", "max"]


def test_vae_reporting_splits_reconstruction_by_profile_eos_and_pad_targets():
    strategy = VAEProfileReportingStrategy(eos_token_id=99, pad_token_id=98)
    trainer = _trainer_state(global_step=0, logging_steps=3, report_to=[])
    model = nn.Linear(1, 1)
    batches = (
        _vae_batch(
            [[0.0, 0.0], [0.0, 0.0]],
            [[0.0, 0.0], [0.0, 0.0]],
            reconstruction=5.0,
            beta=1.0,
            labels=[[1, 2, 99, 98], [3, 99, 98, 98]],
            extra_outputs={
                "reconstruction_token_nll": torch.tensor(
                    [[1.0, 2.0, 0.5, 0.5], [3.0, 1.0, 1.0, 1.0]]
                )
            },
        ),
        _vae_batch(
            [[0.0, 0.0]],
            [[0.0, 0.0]],
            reconstruction=4.0,
            beta=1.0,
            # The trailing masked column is dropped before the decoder scores
            # the canvas, so the packed NLL is one column narrower.
            labels=[[5, 98, 7]],
            attention_mask=[[1, 1, 0]],
            extra_outputs={
                "reconstruction_token_nll": torch.tensor([[2.5, 1.5]])
            },
        ),
    )

    for batch in batches:
        strategy.capture(trainer=trainer, model=model, batch=batch)
    logs = {"loss": 6.0}
    strategy.flush(trainer=trainer, logs=logs)

    profile_nll_sum = 1.0 + 2.0 + 3.0 + 2.5
    eos_nll_sum = 0.5 + 1.0
    pad_nll_sum = 0.5 + 1.0 + 1.0 + 1.5
    expected = {
        "profile_tokens": (profile_nll_sum, 4),
        "eos_tokens": (eos_nll_sum, 2),
        "pad_tokens": (pad_nll_sum, 4),
    }
    for name, (nll_sum, token_count) in expected.items():
        assert logs[f"vae_reconstruction_nll/{name}"] == pytest.approx(nll_sum / 3)
        assert logs[f"vae_reconstruction_nll_per_token/{name}"] == pytest.approx(
            nll_sum / token_count
        )
        assert logs[f"vae_target_token_fraction/{name}"] == pytest.approx(
            token_count / 10
        )
    # The buckets partition the reported reconstruction NLL.
    assert sum(
        logs[f"vae_reconstruction_nll/{name}"] for name in expected
    ) == pytest.approx(logs["vae_reconstruction_nll"])


def test_vae_reporting_merges_eos_and_pad_when_the_tokenizer_shares_one_id():
    strategy = VAEProfileReportingStrategy(eos_token_id=99, pad_token_id=99)
    trainer = _trainer_state(global_step=0, logging_steps=3, report_to=[])
    strategy.capture(
        trainer=trainer,
        model=nn.Linear(1, 1),
        batch=_vae_batch(
            [[0.0, 0.0]],
            [[0.0, 0.0]],
            reconstruction=6.0,
            beta=1.0,
            labels=[[1, 2, 99, 99]],
            extra_outputs={
                "reconstruction_token_nll": torch.tensor([[1.0, 2.0, 1.5, 1.5]])
            },
        ),
    )
    logs = {"loss": 6.0}
    strategy.flush(trainer=trainer, logs=logs)

    assert logs["vae_reconstruction_nll/profile_tokens"] == pytest.approx(3.0)
    assert logs["vae_reconstruction_nll/eos_pad_tokens"] == pytest.approx(3.0)
    assert not any("/eos_tokens" in name or "/pad_tokens" in name for name in logs)


def test_vae_reporting_omits_the_split_without_terminator_token_ids():
    strategy = VAEProfileReportingStrategy()
    trainer = _trainer_state(global_step=0, logging_steps=3, report_to=[])
    model = nn.Linear(1, 1)
    strategy.capture(
        trainer=trainer,
        model=model,
        batch=_vae_batch(
            [[0.0, 0.0]],
            [[0.0, 0.0]],
            reconstruction=2.0,
            beta=1.0,
            labels=[[1, 99]],
        ),
    )
    logs = {"loss": 2.0}
    strategy.flush(trainer=trainer, logs=logs)

    assert logs["vae_reconstruction_nll"] == pytest.approx(2.0)
    assert not any("vae_reconstruction_nll/" in name for name in logs)


def test_vae_reporting_requires_per_token_nll_for_the_split():
    strategy = VAEProfileReportingStrategy(eos_token_id=99, pad_token_id=98)
    trainer = _trainer_state(global_step=0, logging_steps=3, report_to=[])
    with pytest.raises(ValueError, match="reconstruction_token_nll"):
        strategy.capture(
            trainer=trainer,
            model=nn.Linear(1, 1),
            batch=_vae_batch(
                [[0.0, 0.0]],
                [[0.0, 0.0]],
                reconstruction=2.0,
                beta=1.0,
                labels=[[1, 99]],
            ),
        )


def test_vae_reporting_uses_global_distributed_sufficient_statistics():
    first = _vae_batch(
        [[0.1, 0.0], [0.2, 0.1]],
        [[0.0, 0.0], [0.0, 0.0]],
        reconstruction=3.0,
        beta=0.25,
        labels=[[1, 2], [1, -100]],
    )
    second = _vae_batch(
        [[0.5, 0.4]],
        [[0.5, -0.5]],
        reconstruction=9.0,
        beta=0.75,
        labels=[[1, 2, 3]],
    )

    combined_trainer = _trainer_state(global_step=0, logging_steps=3, report_to=[])
    combined = VAEProfileReportingStrategy()
    combined.capture(trainer=combined_trainer, model=nn.Linear(1, 1), batch=first)
    combined.capture(trainer=combined_trainer, model=nn.Linear(1, 1), batch=second)
    expected = {"loss": 1.0}
    combined.flush(trainer=combined_trainer, logs=expected)

    remote_trainer = _trainer_state(global_step=0, logging_steps=3, report_to=[])
    remote = VAEProfileReportingStrategy()
    remote.capture(trainer=remote_trainer, model=nn.Linear(1, 1), batch=second)
    remote.flush(trainer=remote_trainer, logs={"loss": 1.0})
    remote_reductions = tuple(
        zip(
            remote_trainer.accelerator.reductions,
            remote_trainer.accelerator.reduced,
            strict=True,
        )
    )

    distributed_accelerator = _Accelerator(remote_counts=remote_reductions)
    distributed_trainer = _trainer_state(
        global_step=0,
        logging_steps=3,
        report_to=[],
        accelerator=distributed_accelerator,
    )
    distributed = VAEProfileReportingStrategy()
    distributed.capture(
        trainer=distributed_trainer,
        model=nn.Linear(1, 1),
        batch=first,
    )
    actual = {"loss": 1.0}
    distributed.flush(trainer=distributed_trainer, logs=actual)

    assert actual.keys() == expected.keys()
    for name in actual:
        assert actual[name] == pytest.approx(expected[name])
    assert distributed_accelerator.reductions == ["sum", "sum", "max"]


def test_vae_reporting_is_training_only_and_flushes_only_on_training_loss():
    strategy = VAEProfileReportingStrategy()
    trainer = _trainer_state(global_step=0, logging_steps=3, report_to=[])
    model = nn.Linear(1, 1)
    training_batch = _vae_batch(
        [[0.2, 0.0]],
        [[0.0, 0.0]],
        reconstruction=2.0,
        beta=0.5,
        labels=[[1, 2]],
    )
    evaluation_batch = _vae_batch(
        [[10.0, 10.0]],
        [[1.0, 1.0]],
        reconstruction=100.0,
        beta=1.0,
        labels=[[1, 2]],
    )

    strategy.capture(trainer=trainer, model=model, batch=training_batch)
    model.eval()
    assert not strategy.should_capture(trainer=trainer, model=model)
    strategy.capture(trainer=trainer, model=model, batch=evaluation_batch)
    eval_logs = {"eval_loss": 100.0}
    strategy.flush(trainer=trainer, logs=eval_logs)
    assert eval_logs == {"eval_loss": 100.0}
    assert trainer.accelerator.reduce_calls == 0

    train_logs = {"loss": 2.0}
    strategy.flush(trainer=trainer, logs=train_logs)
    assert train_logs["vae_reconstruction_nll"] == pytest.approx(2.0)
    assert train_logs["vae_posterior_mean_l2"] == pytest.approx(0.2)
    assert not any(name.startswith("eval_vae_") for name in train_logs)

    reset_logs = {"loss": 2.0}
    strategy.flush(trainer=trainer, logs=reset_logs)
    assert reset_logs == {"loss": 2.0}


def test_vae_reporting_preserves_due_step_profile_accuracy():
    profile_batch = _profile_batch()
    batch = _vae_batch(
        [[0.0, 0.0], [0.1, 0.1]],
        [[0.0, 0.0], [0.0, 0.0]],
        reconstruction=2.0,
        beta=0.5,
        labels=profile_batch.labels,
        attention_mask=profile_batch.attention_mask,
        extra_outputs={"logits": profile_batch.outputs["logits"]},
    )
    strategy = VAEProfileReportingStrategy()
    trainer = _trainer_state(global_step=2, logging_steps=3, report_to=[])

    strategy.capture(trainer=trainer, model=nn.Linear(1, 1), batch=batch)
    logs = {"loss": 2.0}
    strategy.flush(trainer=trainer, logs=logs)

    assert logs["profile_token_accuracy"] == pytest.approx(4 / 5)
    assert logs["profile_exact_match"] == pytest.approx(1 / 2)
    assert logs["vae_reconstruction_nll"] == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("mutate", "error_type", "message"),
    [
        (
            lambda outputs: outputs.pop("posterior_mean"),
            ValueError,
            "posterior_mean",
        ),
        (
            lambda outputs: outputs.update(
                posterior_log_variance=torch.zeros(2, 3)
            ),
            ValueError,
            "matching",
        ),
        (
            lambda outputs: outputs["posterior_mean"].fill_(float("nan")),
            FloatingPointError,
            "mean is non-finite",
        ),
        (
            lambda outputs: outputs.update(loss=torch.tensor(float("inf"))),
            FloatingPointError,
            "loss.*non-finite",
        ),
        (
            lambda outputs: outputs["posterior_log_variance"].fill_(float("nan")),
            FloatingPointError,
            "log variance is non-finite",
        ),
        (
            lambda outputs: outputs["posterior_log_variance"].fill_(1000.0),
            FloatingPointError,
            "coordinate KL is non-finite",
        ),
        (
            lambda outputs: outputs.update(kl_beta=torch.tensor(-1.0)),
            ValueError,
            "beta must be non-negative",
        ),
        *(
            (
                lambda outputs, name=name: outputs.update(
                    {name: torch.tensor(float("nan"))}
                ),
                FloatingPointError,
                f"{name}.*non-finite",
            )
            for name in (
                "reconstruction_loss", "kl_loss", "negative_elbo", "kl_beta",
            )
        ),
    ],
)
def test_vae_reporting_rejects_malformed_diagnostics(mutate, error_type, message):
    batch = _vae_batch(
        [[0.0, 0.0], [0.1, 0.1]],
        [[0.0, 0.0], [0.0, 0.0]],
        reconstruction=2.0,
        beta=0.5,
        labels=[[1, 2], [1, 2]],
    )
    mutate(batch.outputs)

    with pytest.raises(error_type, match=message):
        VAEProfileReportingStrategy().capture(
            trainer=_trainer_state(global_step=0, logging_steps=3),
            model=nn.Linear(1, 1),
            batch=batch,
        )


@pytest.mark.parametrize(
    ("labels", "attention_mask", "message"),
    [
        ([[-100, -100]], [[1, 1]], "requires supervised profile tokens"),
        ([[1, 2]], [[0, 0]], "requires supervised profile tokens"),
        ([[1, 2]], [[1, 2]], "attention_mask values"),
    ],
)
def test_vae_reporting_batched_validation_rejects_invalid_targets(
    labels, attention_mask, message,
):
    strategy = VAEProfileReportingStrategy()
    batch = _vae_batch(
        [[0.0, 0.0]], [[0.0, 0.0]], reconstruction=2.0, beta=0.5,
        labels=labels, attention_mask=attention_mask,
    )
    with pytest.raises(ValueError, match=message):
        strategy.capture(
            trainer=_trainer_state(global_step=0, logging_steps=3),
            model=nn.Linear(1, 1),
            batch=batch,
        )
    assert strategy._scalar_totals._total is None
    assert strategy._posterior_totals._total is None


def test_vae_reporting_validation_avoids_individual_scalar_host_reads():
    class _ScalarReads(TorchDispatchMode):
        def __init__(self):
            self.count = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten._local_scalar_dense.default:
                self.count += 1
            return func(*args, **(kwargs or {}))

    strategy = VAEFormatReportingStrategy()
    batch = _vae_batch(
        [[0.0, 0.0]], [[0.0, 0.0]], reconstruction=2.0, beta=0.5,
        labels=[[1, 2]], attention_mask=[[1, 1]],
    )
    result = _format_result([[1, 1, 1, 0, 0, 0, 0, 0, 0]] * 3, 1)
    model = nn.Linear(1, 1)
    with _ScalarReads() as reads:
        strategy.capture_format(model=model, result=result, weight=0.1)
        strategy.capture(
            trainer=_trainer_state(global_step=0, logging_steps=3),
            model=model,
            batch=batch,
        )
    # Each .item()/bool(tensor) would wait for the GPU independently. Validation
    # now transfers vectors of flags, including the posterior extrema checks.
    assert reads.count == 0


def test_regen_reporting_aggregates_distributed_components_and_gate_rates():
    accelerator = _Accelerator(
        remote_counts=(
            [6.0, 8.0, 10.0, 2.0],
            [2, 1, 3, 0, 4, 4],
        )
    )
    trainer = _trainer_state(
        report_to=("tensorboard",),
        accelerator=accelerator,
    )
    strategy = ReGenReportingStrategy()
    model = nn.Linear(1, 1)

    strategy.capture(trainer=trainer, model=model, batch=_regen_batch())
    strategy.capture(
        trainer=trainer,
        model=model,
        batch=_regen_batch(copy_loss=3.0, edit_loss=4.0, token_loss=5.0),
    )
    logs = {"loss": 7.0}
    strategy.flush(trainer=trainer, logs=logs)

    assert logs == {
        "loss": 7.0,
        "copy_loss": pytest.approx(2.5),
        "edit_loss": pytest.approx(3.5),
        "token_loss": pytest.approx(4.5),
        "fnr": pytest.approx(4 / 9),
        "tpr": pytest.approx(5 / 9),
        "fpr": pytest.approx(1 / 4),
        "tnr": pytest.approx(3 / 4),
    }
    assert [counts.shape for counts in accelerator.reduced] == [(4,), (6,)]

    second_logs = {"loss": 6.0}
    strategy.flush(trainer=trainer, logs=second_logs)
    assert second_logs == {"loss": 6.0}
    assert accelerator.reduce_calls == 2


def test_regen_reporting_preserves_wandb_tables_and_capture_metadata(monkeypatch):
    wandb, tables = _install_fake_wandb(monkeypatch)
    trainer = _trainer_state(
        global_step=1,
        epoch=0.25,
        prediction_logging_steps=2,
        tokenizer=_Tokenizer(),
    )
    strategy = ReGenReportingStrategy()
    model = nn.Linear(1, 1)

    strategy.capture(trainer=trainer, model=model, batch=_regen_batch())
    # Prediction cadence is independent from scalar cadence. The row must retain
    # the optimizer step and epoch at which it was captured, not this flush state.
    trainer.state.global_step = 7
    trainer.state.epoch = 0.75
    strategy.flush(trainer=trainer, logs={"loss": 1.0})

    assert len(tables) == 2
    prediction_table, edit_table = tables
    assert prediction_table.columns == [
        "step",
        "epoch",
        "batch_row",
        "input_text",
        "target_text",
        "prediction_text",
    ]
    assert edit_table.columns == [
        "step",
        "epoch",
        "batch_row",
        "edit_idx",
        "correct",
        "input_edit",
        "target_edit",
        "predicted_edit",
    ]
    assert prediction_table.log_mode == edit_table.log_mode == "INCREMENTAL"
    assert prediction_table.rows == [
        (2, 0.25, 0, "10 11 12 13 14", "10 1 2 13 3", "10 1 5 13 3")
    ]
    assert edit_table.rows == [
        (2, 0.25, 0, 0, False, "11 12", "1 2", "1 5"),
        (2, 0.25, 0, 1, True, "14", "3", "3"),
    ]
    assert len(wandb.run.log_calls) == 1
    payload, commit = wandb.run.log_calls[0]
    assert payload == {
        "train/predictions": prediction_table,
        "train/edits": edit_table,
    }
    assert commit is False

    trainer.state.global_step = 3
    trainer.state.epoch = 0.5
    strategy.capture(trainer=trainer, model=model, batch=_regen_batch())
    trainer.state.global_step = 9
    trainer.state.epoch = 0.9
    strategy.flush(trainer=trainer, logs={"loss": 1.0})

    assert len(tables) == 2
    assert len(prediction_table.rows) == 2
    assert prediction_table.rows[-1][:2] == (4, 0.5)
    assert len(edit_table.rows) == 4
    assert all(row[:2] == (4, 0.5) for row in edit_table.rows[-2:])
    assert len(wandb.run.log_calls) == 2
    assert wandb.run.log_calls[-1] == (
        {
            "train/predictions": prediction_table,
            "train/edits": edit_table,
        },
        False,
    )


def test_regen_reporting_captures_first_step_before_periodic_cadence(monkeypatch):
    wandb, tables = _install_fake_wandb(monkeypatch)
    trainer = _trainer_state(
        global_step=0,
        epoch=0.0,
        prediction_logging_steps=500,
        tokenizer=_Tokenizer(),
    )
    strategy = ReGenReportingStrategy()

    strategy.capture(
        trainer=trainer,
        model=nn.Linear(1, 1),
        batch=_regen_batch(),
    )
    strategy.flush(trainer=trainer, logs={"loss": 1.0})

    assert len(tables) == 2
    assert tables[0].rows[0][:2] == (1, 0.0)
    assert len(wandb.run.log_calls) == 1


@pytest.mark.parametrize("return_outputs", [False, True])
def test_profile_trainer_strips_metadata_and_delegates_standard_loss(
    monkeypatch,
    return_outputs,
):
    trainer = object.__new__(ProfileEncodingTrainer)
    trainer.args = _trainer_state().args
    trainer.state = _trainer_state().state
    trainer.accelerator = _Accelerator()
    trainer._reporting_strategy = ProfileReportingStrategy()
    model = nn.Linear(1, 1)
    batch = _profile_batch()
    outputs = {**batch.outputs, "loss": torch.tensor(1.25)}
    seen = {}

    def fake_compute_loss(
        self,
        received_model,
        received_inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        seen.update(
            model=received_model,
            inputs=received_inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )
        return (outputs["loss"], outputs) if return_outputs else outputs["loss"]

    monkeypatch.setattr(Trainer, "compute_loss", fake_compute_loss)
    inputs = {
        "input_ids": torch.ones_like(batch.labels),
        "labels": batch.labels,
        "attention_mask": batch.attention_mask,
        "profile_token_roles": batch.profile_token_roles,
        "profile_field_ids": batch.profile_field_ids,
        "other_fields": {"source_id": ["private-profile"]},
    }

    result = trainer.compute_loss(
        model,
        inputs,
        return_outputs=return_outputs,
        num_items_in_batch=7,
    )

    assert seen == {
        "model": model,
        "inputs": {
            "input_ids": inputs["input_ids"],
            "labels": batch.labels,
            "attention_mask": batch.attention_mask,
        },
        "return_outputs": True,
        "num_items_in_batch": 7,
    }
    assert "other_fields" in inputs
    if return_outputs:
        assert result == (outputs["loss"], outputs)
    else:
        assert result is outputs["loss"]
    logs = {"loss": 1.0}
    trainer._reporting_strategy.flush(trainer=trainer, logs=logs)
    assert logs == {
        "loss": 1.0,
        "profile_token_accuracy": pytest.approx(4 / 5),
        "profile_exact_match": pytest.approx(1 / 2),
    }


def test_profile_trainer_reduces_distributed_item_counts_without_gather():
    trainer = object.__new__(ProfileEncodingTrainer)
    trainer.args = SimpleNamespace(
        average_tokens_across_devices=True,
        world_size=2,
        n_gpu=1,
    )
    trainer.model_accepts_loss_kwargs = True
    trainer.compute_loss_func = None
    trainer._loss_shifts_labels = False
    trainer.accelerator = _Accelerator(remote_counts=(4,))
    batch_samples = [
        {"labels": torch.tensor([[1, 2, -100], [3, -100, -100]])},
        {"labels": torch.tensor([[4, 5, -100]])},
    ]

    item_count = trainer._get_num_items_in_batch(
        batch_samples,
        device=torch.device("cpu"),
    )

    assert item_count.item() == 9
    assert trainer.accelerator.reduce_calls == 1
    assert trainer.accelerator.reduced[0].item() == 5


def test_profile_trainer_preserves_single_rank_item_counting():
    trainer = object.__new__(ProfileEncodingTrainer)
    trainer.args = SimpleNamespace(
        average_tokens_across_devices=True,
        world_size=1,
        n_gpu=1,
    )
    trainer.model_accepts_loss_kwargs = True
    trainer.compute_loss_func = None
    trainer._loss_shifts_labels = False
    trainer.accelerator = _Accelerator()

    item_count = trainer._get_num_items_in_batch(
        [{"labels": torch.tensor([[1, 2, -100]])}],
        device=torch.device("cpu"),
    )

    assert item_count.item() == 2
    assert trainer.accelerator.reduce_calls == 0


def test_profile_trainer_avoids_outputs_when_logging_step_is_not_due(monkeypatch):
    trainer = object.__new__(ProfileEncodingTrainer)
    trainer.args = _trainer_state(report_to=[]).args
    trainer.state = _trainer_state(global_step=0).state
    trainer.accelerator = _Accelerator()
    trainer._reporting_strategy = ProfileReportingStrategy()
    model = nn.Linear(1, 1)
    seen = {}

    def fake_compute_loss(
        self,
        received_model,
        received_inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        del self, received_model, received_inputs, num_items_in_batch
        seen["return_outputs"] = return_outputs
        return torch.tensor(0.5)

    monkeypatch.setattr(Trainer, "compute_loss", fake_compute_loss)

    loss = trainer.compute_loss(
        model,
        {"labels": torch.ones(1, 2, dtype=torch.long)},
    )

    assert loss.item() == 0.5
    assert seen["return_outputs"] is False
    trainer._reporting_strategy.flush(trainer=trainer, logs={})
    assert trainer.accelerator.reduce_calls == 0


def test_profile_trainer_flushes_metrics_only_with_training_loss(monkeypatch):
    trainer = object.__new__(ProfileEncodingTrainer)
    trainer.args = _trainer_state().args
    trainer.state = SimpleNamespace(
        global_step=1,
        logging_steps=2,
        epoch=0.5,
    )
    trainer.accelerator = _Accelerator()
    trainer._reporting_strategy = ProfileReportingStrategy()
    trainer._reporting_strategy.capture(
        trainer=trainer,
        model=nn.Linear(1, 1),
        batch=_profile_batch(),
    )
    calls = []

    def fake_log(self, logs, start_time=None):
        del self
        calls.append((dict(logs), start_time))

    monkeypatch.setattr(Trainer, "log", fake_log)

    eval_logs = {"eval_loss": 2.0}
    trainer.log(eval_logs)
    assert trainer.accelerator.reduce_calls == 0

    train_logs = {"loss": 1.0}
    trainer.log(train_logs, start_time=12.0)
    assert train_logs == {
        "loss": 1.0,
        "profile_token_accuracy": pytest.approx(4 / 5),
        "profile_exact_match": pytest.approx(1 / 2),
    }
    assert calls == [({"eval_loss": 2.0}, None), (train_logs, 12.0)]
    assert trainer.accelerator.reduce_calls == 1


_FORMAT_RULE_KEYS = (
    ("credit_card_number", "shape"),
    ("credit_card_number", "luhn"),
    ("email", "shape"),
)


def _format_result(stats, profile_count):
    stats = torch.tensor(stats, dtype=torch.float64)
    return SimpleNamespace(
        stats=stats,
        profile_count=profile_count,
        loss=stats[:, 0].sum() / profile_count,
        rule_keys=_FORMAT_RULE_KEYS,
    )


def test_format_reporting_aggregates_unequal_microbatches_and_semantic_coverage():
    strategy = VAEFormatReportingStrategy()
    trainer = _trainer_state(global_step=0, logging_steps=10, report_to=[])
    model = nn.Linear(1, 1)
    batches = (
        _format_result(
            [
                [4, 2, 2, 0, 0, 0, 0, 0, 0],
                [6, 1, 2, 0, 1, 0, 0, 0, 0],
                [0, 0, 0, 2, 0, 0, 0, 0, 0],
            ],
            2,
        ),
        _format_result(
            [
                [0, 0, 0, 1, 0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0, 0, 0],
                [9, 1, 1, 0, 0, 0, 0, 0, 0],
            ],
            1,
        ),
    )
    for result in batches:
        strategy.capture_format(model=model, result=result, weight=0.1)
    logs = {"loss": 8.0}
    strategy.flush(trainer=trainer, logs=logs)

    assert logs["vae_format_loss"] == pytest.approx(19 / 3)
    assert logs["vae_weighted_format_loss"] == pytest.approx(1.9 / 3)
    assert logs["profile_format_loss/credit_card_number"] == pytest.approx(5.0)
    assert logs["profile_format_rule_loss/credit_card_number/shape"] == pytest.approx(2.0)
    assert logs["profile_format_rule_loss/credit_card_number/luhn"] == pytest.approx(6.0)
    assert logs["profile_format_loss/email"] == pytest.approx(9.0)
    assert logs["profile_format_count/credit_card_number"] == 2
    assert logs["profile_format_count/credit_card_number/luhn/invalid_target"] == 1
    assert logs["profile_format_coverage/credit_card_number/luhn"] == 0.5
    assert logs["profile_format_count/email/shape/missing"] == 2
    assert "profile_token_accuracy" not in logs

    after_reset = {"loss": 0.0}
    strategy.flush(trainer=trainer, logs=after_reset)
    assert after_reset == {"loss": 0.0}


def test_format_reporting_reduces_rank_with_no_eligible_fields():
    remote_stats = torch.tensor(
        [
            [6, 3, 3, 0, 0, 0, 0, 0, 0],
            [3, 1, 3, 0, 2, 0, 0, 0, 0],
            [3, 2, 2, 1, 0, 0, 0, 0, 0],
        ],
        dtype=torch.float64,
    )
    trainer = _trainer_state(
        accelerator=_Accelerator(remote_counts=([12, 1.2, 3], remote_stats))
    )
    strategy = VAEFormatReportingStrategy()
    result = _format_result([[0, 0, 0, 2, 0, 0, 0, 0, 0]] * 3, 2)
    strategy.capture_format(model=nn.Linear(1, 1), result=result, weight=0.1)
    logs = {"loss": 1.0}
    strategy.flush(trainer=trainer, logs=logs)

    assert logs["vae_format_loss"] == pytest.approx(12 / 5)
    assert logs["vae_weighted_format_loss"] == pytest.approx(1.2 / 5)
    assert logs["profile_format_loss/credit_card_number"] == pytest.approx(3.0)
    assert logs["profile_format_loss/email"] == pytest.approx(1.5)
    assert logs["profile_format_count/email/shape/missing"] == 3
    assert trainer.accelerator.reductions == ["sum", "sum"]


def test_format_reporting_evaluation_does_not_capture_or_clear_training_window():
    strategy = VAEFormatReportingStrategy()
    trainer = _trainer_state()
    model = nn.Linear(1, 1)
    result = _format_result([[1, 1, 1, 0, 0, 0, 0, 0, 0]] * 3, 1)
    strategy.capture_format(model=model, result=result, weight=0.1)
    strategy.capture_format(model=model.eval(), result=result, weight=0.1)
    eval_logs = {"eval_loss": 1.0}
    strategy.flush(trainer=trainer, logs=eval_logs)
    assert trainer.accelerator.reduce_calls == 0
    assert eval_logs == {"eval_loss": 1.0}
    logs = {"loss": 1.0}
    strategy.flush(trainer=trainer, logs=logs)
    assert logs["profile_format_count/email"] == 1
    assert logs["vae_format_loss"] == 3


@pytest.mark.parametrize("invalid_stat", [False, True])
def test_format_reporting_rejects_nonfinite_values_before_accumulating(invalid_stat):
    strategy = VAEFormatReportingStrategy()
    result = _format_result([[1, 1, 1, 0, 0, 0, 0, 0, 0]] * 3, 1)
    if invalid_stat:
        result.stats[0, 0] = float("nan")
    else:
        result.loss.fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="non-finite"):
        strategy.capture_format(model=nn.Linear(1, 1), result=result, weight=0.1)
    assert strategy._format_rule_totals._total is None
    assert strategy._format_objective_totals._total is None
