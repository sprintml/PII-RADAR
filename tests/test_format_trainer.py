from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import IterableDataset
from transformers import Trainer, default_data_collator

from src.edit_regen.config import TextTrainingArguments
from src.edit_regen.format_verification.targets import (
    FormatTargetsCollator,
    prepare_format_targets,
)
from src.edit_regen.models.variational_profile_encoder_decoder import (
    VariationalProfileEncoderDecoderOutput,
)
from src.edit_regen.trainer.reporting import VAEFormatReportingStrategy
from src.edit_regen.trainer.vae_format_verify import VAEFormatVerifyTrainer


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.scores = nn.Parameter(torch.ones(1, 4, 10))
        self.calls = []

    def forward(self, *, input_ids, labels, attention_mask, kl_beta):
        self.calls.append(kl_beta)
        reconstruction = self.scores.square().mean()
        kl = reconstruction * 0.5
        return VariationalProfileEncoderDecoderOutput(
            loss=reconstruction + kl_beta * kl,
            logits=self.scores,
            reconstruction_loss=reconstruction,
            reconstruction_token_nll=torch.full_like(labels, 1 / 3, dtype=torch.float),
            kl_loss=kl,
            negative_elbo=reconstruction + kl,
            kl_beta=torch.tensor(kl_beta),
            posterior_mean=torch.ones(1, 1, 1),
            posterior_log_variance=torch.zeros(1, 1, 1),
        )


class _FormatComputer:
    def __init__(self):
        self.calls = []

    def compute(self, **kwargs):
        self.calls.append(kwargs)
        loss = kwargs["logits"][0, 0, 0] * 2
        stats = torch.tensor([[float(loss.detach()), 1, 1, 0, 0, 0, 0, 0, 0]])
        return SimpleNamespace(
            loss=loss,
            stats=stats,
            rule_keys=(("credit_card_number", "shape"),),
            profile_count=1,
        )


def _trainer(monkeypatch, *, weight=0.1, training=True):
    def fake_compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        assert return_outputs is True
        assert num_items_in_batch == 7
        outputs = model(**inputs)
        return outputs.loss, outputs

    monkeypatch.setattr(Trainer, "compute_loss", fake_compute_loss)
    trainer = object.__new__(VAEFormatVerifyTrainer)
    trainer.args = SimpleNamespace(
        max_steps=10,
        vae_kl_beta_max=0.5,
        vae_kl_warmup_ratio=0.2,
        logging_first_step=False,
        report_to=[],
    )
    trainer.state = SimpleNamespace(global_step=0, max_steps=10, logging_steps=10)
    trainer.accelerator = SimpleNamespace(reduce=lambda values, reduction: values)
    trainer._format_loss_weight = weight
    trainer._format_loss_computer = _FormatComputer()
    trainer._reporting_strategy = VAEFormatReportingStrategy(
        field_names=("credit_card_number",)
    )
    model = _Model().train(training)
    inputs = {
        "input_ids": torch.ones(1, 3, dtype=torch.long),
        "labels": torch.ones(1, 3, dtype=torch.long),
        "attention_mask": torch.ones(1, 3, dtype=torch.long),
        "profile_token_roles": torch.full((1, 3), 2),
        "profile_field_ids": torch.zeros(1, 3, dtype=torch.long),
        "other_fields": {"source_id": ["synthetic"]},
    }
    return trainer, model, inputs


@pytest.mark.parametrize("return_outputs", [False, True])
def test_format_trainer_adds_one_forward_loss_before_vae_reporting(
    monkeypatch, return_outputs
):
    trainer, model, inputs = _trainer(monkeypatch)
    result = trainer.compute_loss(
        model, inputs, return_outputs=return_outputs, num_items_in_batch=7
    )
    loss = result[0] if return_outputs else result
    assert loss.item() == pytest.approx(1.2)
    if return_outputs:
        assert result[1].loss is loss
        assert result[1]["loss"] is loss
    assert model.calls == [0.0]
    assert len(trainer._format_loss_computer.calls) == 1
    received = trainer._format_loss_computer.calls[0]
    assert received["logits"] is model.scores
    for name in ("labels", "profile_token_roles", "profile_field_ids", "attention_mask"):
        assert received[name] is inputs[name]
    assert "other_fields" in inputs
    assert "kl_beta" not in inputs

    loss.backward()
    assert model.scores.grad[0, 0, 0].item() == pytest.approx(0.25)
    assert model.scores.grad[0, 0, 1].item() == pytest.approx(0.05)
    logs = {"loss": loss.item()}
    trainer._reporting_strategy.flush(trainer=trainer, logs=logs)
    assert logs["vae_objective"] == pytest.approx(1.2)
    assert logs["vae_reconstruction_nll"] == pytest.approx(1.0)
    assert logs["vae_negative_elbo"] == pytest.approx(1.5)
    assert logs["vae_format_loss"] == pytest.approx(2.0)
    assert logs["vae_weighted_format_loss"] == pytest.approx(0.2)
    assert logs["profile_format_loss/credit_card_number"] == pytest.approx(2.0)


def test_format_trainer_zero_weight_preserves_base_loss_and_gradient(monkeypatch):
    trainer, model, inputs = _trainer(monkeypatch, weight=0.0)
    loss = trainer.compute_loss(model, inputs, num_items_in_batch=7)
    loss.backward()
    assert loss.item() == pytest.approx(1.0)
    torch.testing.assert_close(model.scores.grad, torch.full_like(model.scores, 0.05))


def test_format_trainer_evaluation_uses_full_beta_without_training_capture(monkeypatch):
    trainer, model, inputs = _trainer(monkeypatch, training=False)
    loss = trainer.compute_loss(model, inputs, num_items_in_batch=7)
    assert loss.item() == pytest.approx(1.45)
    assert model.calls == [0.5]
    assert trainer._reporting_strategy._format_objective_totals._total is None
    assert trainer._reporting_strategy._scalar_totals._total is None


def test_format_trainer_passes_prepared_targets_without_forwarding_metadata(monkeypatch):
    trainer, model, inputs = _trainer(monkeypatch)
    prepared = prepare_format_targets(
        **{name: inputs[name] for name in (
            "labels", "profile_token_roles", "profile_field_ids", "attention_mask",
        )},
        field_names=("credit_card_number",),
    )
    inputs["other_fields"]["_format_targets"] = prepared
    trainer.compute_loss(model, inputs, num_items_in_batch=7)
    assert trainer._format_loss_computer.calls[0]["prepared_targets"] is prepared
    assert inputs["other_fields"]["source_id"] == ["synthetic"]
    assert model.calls == [0.0]


class _CharacterTokenizer:
    all_special_ids = (10,)
    eos_token_id = None
    pad_token_id = None
    model_input_names = ("input_ids",)

    def get_vocab(self):
        return {**{str(digit): digit for digit in range(10)}, "[SPECIAL]": 10}

    def encode(self, text, *, add_special_tokens=False):
        assert not add_special_tokens
        return [int(character) for character in text]

    def decode(self, ids, *, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        return "".join(
            str(identity) if identity < 10 else "" if skip_special_tokens else "[SPECIAL]"
            for identity in ids
        )


class _CardDataset:
    profile_keys = ("credit_card_number",)

    def __len__(self):
        return 1


class _IterableCardDataset(IterableDataset):
    profile_keys = ("credit_card_number",)

    def __iter__(self):
        return iter(())


class _CardModel(nn.Module):
    variational_enabled = True

    def __init__(self, target):
        super().__init__()
        scores = torch.full((1, target.shape[1] + 1, 11), -10.0)
        scores[0, torch.arange(target.shape[1]), target[0]] = 3.0
        # Greedy decoding misses only the final checksum digit.
        scores[0, target.shape[1] - 1, 2] = 3.5
        self.scores = nn.Parameter(scores)
        self.posterior_location = nn.Parameter(torch.tensor(0.5))
        self.forward_calls = 0
        self.config = SimpleNamespace(use_cache=False)

    def forward(self, *, input_ids, labels, attention_mask, kl_beta):
        self.forward_calls += 1
        token_nll = torch.nn.functional.cross_entropy(
            self.scores[:, :-1].flatten(0, 1), labels.flatten(), reduction="none"
        ).reshape_as(labels)
        reconstruction = token_nll.sum(-1).mean()
        kl = 0.5 * self.posterior_location.square()
        return VariationalProfileEncoderDecoderOutput(
            loss=reconstruction + kl_beta * kl,
            logits=self.scores,
            reconstruction_loss=reconstruction,
            reconstruction_token_nll=token_nll.detach(),
            kl_loss=kl,
            negative_elbo=reconstruction + kl,
            kl_beta=torch.tensor(kl_beta),
            posterior_mean=self.posterior_location.reshape(1, 1, 1),
            posterior_log_variance=torch.zeros(1, 1, 1),
        )

    def checkpoint_state_dict(self):
        return self.state_dict()

    def checkpoint_metadata(self):
        return {"checkpoint_type": "test_format_adapter", "format_version": 1}


@pytest.mark.parametrize(
    ("split_batches", "dispatch_batches", "iterable_source", "prepared"),
    [
        (False, None, None, True),
        (False, False, None, True),
        (True, False, None, False),
        (False, True, None, False),
        (False, None, "train", False),
        (False, None, "eval", False),
        (False, None, "eval_mapping", False),
        (False, False, "train", True),
    ],
)
def test_format_trainer_preserves_fallback_for_accelerator_batch_transforms(
    tmp_path, split_batches, dispatch_batches, iterable_source, prepared,
):
    tokenizer = _CharacterTokenizer()
    labels = torch.tensor([tokenizer.encode("4111111111111111")])
    eval_dataset = None
    if iterable_source == "eval":
        eval_dataset = _IterableCardDataset()
    elif iterable_source == "eval_mapping":
        eval_dataset = {"stream": _IterableCardDataset()}
    trainer = VAEFormatVerifyTrainer(
        model=_CardModel(labels),
        processing_class=tokenizer,
        data_collator=default_data_collator,
        train_dataset=(
            _IterableCardDataset() if iterable_source == "train" else _CardDataset()
        ),
        eval_dataset=eval_dataset,
        args=TextTrainingArguments(
            output_dir=str(tmp_path), max_steps=10, use_cpu=True,
            report_to="none", disable_tqdm=True,
            accelerator_config={
                "split_batches": split_batches,
                "dispatch_batches": dispatch_batches,
            },
        ),
    )
    assert isinstance(trainer.data_collator, FormatTargetsCollator) is prepared
    if not prepared:
        assert trainer.data_collator is default_data_collator


@pytest.mark.parametrize("prepared", [False, True])
def test_format_trainer_real_luhn_search_integrates_forward_gradients_and_metrics(
    tmp_path, prepared, monkeypatch,
):
    tokenizer = _CharacterTokenizer()
    labels = torch.tensor([tokenizer.encode("4111111111111111")])
    model = _CardModel(labels)
    trainer = VAEFormatVerifyTrainer(
        model=model,
        processing_class=tokenizer,
        data_collator=default_data_collator,
        train_dataset=_CardDataset(),
        args=TextTrainingArguments(
            output_dir=str(tmp_path),
            max_steps=10,
            use_cpu=True,
            report_to="none",
            disable_tqdm=True,
            vae_kl_warmup_ratio=0.2,
            vae_kl_beta_max=0.5,
            format_margin=1.0,
            format_loss_weight=0.1,
        ),
    )
    trainer.state.global_step = 1
    trainer.state.logging_steps = 10
    inputs = {
        "input_ids": labels,
        "labels": labels,
        "attention_mask": torch.ones_like(labels),
        "profile_token_roles": torch.full_like(labels, 2),
        "profile_field_ids": torch.zeros_like(labels),
    }
    assert isinstance(trainer.data_collator, FormatTargetsCollator)
    if prepared:
        inputs = trainer.data_collator([
            {name: value[0] for name, value in inputs.items()},
        ])
        assert inputs["other_fields"]["_format_targets"].rows[0][0] == tuple(labels[0].tolist())

        def unexpected_preparation(*args, **kwargs):
            raise AssertionError("Prepared targets must bypass forward-time packing")

        monkeypatch.setattr(
            "src.edit_regen.format_verification.loss.prepare_format_targets",
            unexpected_preparation,
        )

    loss, outputs = trainer.compute_loss(model, inputs, return_outputs=True)
    base_loss = outputs.reconstruction_loss + outputs.kl_beta * outputs.kl_loss
    baseline_gradient = torch.autograd.grad(base_loss, model.scores, retain_graph=True)[0]
    assert model.forward_calls == 1
    assert trainer.model_accepts_loss_kwargs is False
    assert outputs.loss is loss
    assert loss.item() == pytest.approx(base_loss.item() + 0.15)
    loss.backward()
    expected_auxiliary_gradient = torch.zeros_like(model.scores)
    expected_auxiliary_gradient[0, 15, 1] = -0.1
    expected_auxiliary_gradient[0, 15, 2] = 0.1
    torch.testing.assert_close(model.scores.grad - baseline_gradient, expected_auxiliary_gradient)
    assert model.posterior_location.grad.item() == pytest.approx(0.25)

    logs = {"loss": loss.item()}
    trainer._reporting_strategy.flush(trainer=trainer, logs=logs)
    assert logs["vae_objective"] == pytest.approx(loss.item())
    assert logs["vae_weighted_kl"] == pytest.approx(0.0625)
    assert logs["vae_format_loss"] == pytest.approx(1.5)
    assert logs["vae_weighted_format_loss"] == pytest.approx(0.15)
    assert logs["profile_format_loss/credit_card_number"] == pytest.approx(1.5)
    assert logs["profile_format_rule_loss/credit_card_number/shape"] == 0.0
    assert logs["profile_format_rule_loss/credit_card_number/luhn"] == pytest.approx(1.5)
    assert logs["profile_format_count/credit_card_number"] == 1
    assert logs["profile_format_count/credit_card_number/luhn/eligible"] == 1
