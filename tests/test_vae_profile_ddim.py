import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from hydra import compose, initialize_config_dir

from src.edit_regen.config import ProfileDDIMConfig
from src.edit_regen.data.contracts import PROFILE_KEYS, TEN_M_PROFILE_KEYS
from src.edit_regen.data.collator import VAEProfileDDIMDataCollator
from src.edit_regen.models.checkpoints import (
    load_model_checkpoint,
    save_model_checkpoint,
)
from src.edit_regen.models.vae_profile_ddim import (
    VAEProfileDDIM,
    cosine_beta_schedule,
)
from src.edit_regen.config import TextTrainingArguments
from src.edit_regen.trainer.callbacks import _console_logs
from src.edit_regen.trainer.factory import _stable_hash_subset
from src.edit_regen.trainer.vae_profile_ddim import VAEProfileDDIMTrainer


class _Encoder(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.output_dim = width
        self.output_slots = 1
        self.embedding = nn.Embedding(32, width)

    def forward(self, input_ids, attention_mask=None):
        hidden = self.embedding(input_ids).float()
        mask = (
            torch.ones_like(input_ids, dtype=torch.bool)
            if attention_mask is None
            else attention_mask.bool()
        )
        weights = mask.unsqueeze(-1).float()
        return ((hidden * weights).sum(1) / weights.sum(1)).unsqueeze(1)


class _Posterior(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.output_dim = width
        self.projection = nn.Linear(width, width)

    def forward(self, encoded, *, sample):
        assert sample is False
        return SimpleNamespace(mean=self.projection(encoded))


def _config():
    return ProfileDDIMConfig(
        latent_dim=4,
        model_width=16,
        depth=2,
        timestep_embedding_dim=8,
        layout_fields=20,
        diffusion_steps=20,
        ddim_sampling_steps=5,
    )


def _model(*, layout_fields=20):
    config = _config()
    config.layout_fields = layout_fields
    return VAEProfileDDIM(
        _Encoder(config.latent_dim),
        _Posterior(config.latent_dim),
        config,
        source_vae_path="source/model.pth",
        source_vae_sha256="a" * 64,
        source_component_hashes={"encoder": "b" * 64, "posterior": "c" * 64},
        source_metadata={
            "encoder_repository": "test/encoder",
            "encoder_revision": "revision",
        },
    )


def _conditions(batch=2):
    counts = torch.zeros(batch, 20, dtype=torch.long)
    counts[:, :2] = torch.tensor([2, 3])
    return counts, torch.full((batch,), 17, dtype=torch.long)


def test_cosine_schedule_is_finite_and_monotone():
    betas = cosine_beta_schedule(1000)
    alpha_bar = torch.cumprod(1 - betas, dim=0)
    assert betas.shape == (1000,)
    assert torch.all((betas > 0) & (betas < 1))
    assert torch.all(alpha_bar[1:] < alpha_bar[:-1])


def test_target_is_exact_frozen_posterior_mean_and_padding_invariant():
    model = _model()
    model.train()
    ids = torch.tensor([[1, 2], [1, 2]])
    padded = torch.tensor([[1, 2, 0], [1, 2, 9]])
    masks = torch.tensor([[1, 1, 0], [1, 1, 0]])
    expected = model.posterior(model.encoder(ids), sample=False).mean
    target = model.encode_target(padded, masks)
    assert torch.equal(target, expected)
    assert not target.requires_grad
    assert target.grad_fn is None
    assert not model.encoder.training
    assert not model.posterior.training


def test_v_target_and_forward_diffusion_identity():
    model = _model()
    for parameter in model.denoiser.parameters():
        parameter.data.zero_()
    target = torch.arange(8, dtype=torch.float32).view(2, 1, 4) / 10
    noise = torch.flip(target, dims=(2,))
    timesteps = torch.tensor([0, 19])
    counts, lengths = _conditions()
    output = model.diffusion_loss(
        target, counts, lengths, timesteps=timesteps, noise=noise
    )
    alpha = model.alpha_bars[timesteps].view(2, 1, 1)
    expected_noisy = alpha.sqrt() * target + (1 - alpha).sqrt() * noise
    expected_velocity = alpha.sqrt() * noise - (1 - alpha).sqrt() * target
    assert torch.allclose(output.noisy_latent, expected_noisy)
    assert torch.allclose(output.target_velocity, expected_velocity)
    assert torch.allclose(
        output.per_example_loss, expected_velocity.square().mean(dim=(1, 2))
    )


def test_eta_zero_sampling_is_deterministic_and_condition_sensitive():
    torch.manual_seed(7)
    model = _model().eval()
    counts, lengths = _conditions()
    noise = torch.randn(2, 1, 4)
    first = model.sample(counts, lengths, initial_noise=noise)
    second = model.sample(counts, lengths, initial_noise=noise)
    changed = counts.clone()
    changed[:, 4] = 5
    conditioned = model.sample(changed, lengths, initial_noise=noise)
    assert torch.equal(first, second)
    assert not torch.equal(first, conditioned)


def test_multislot_ddim_preserves_slots_and_mixes_them():
    config = ProfileDDIMConfig(
        latent_dim=4,
        latent_slots=3,
        model_width=12,
        depth=2,
        timestep_embedding_dim=8,
        layout_fields=20,
        diffusion_steps=20,
        ddim_sampling_steps=5,
    )
    encoder = _Encoder(config.latent_dim)
    encoder.output_slots = config.latent_slots

    def encode_slots(input_ids, attention_mask=None):
        base = _Encoder.forward(encoder, input_ids, attention_mask)
        return base.expand(-1, config.latent_slots, -1)

    encoder.forward = encode_slots
    model = VAEProfileDDIM(
        encoder,
        _Posterior(config.latent_dim),
        config,
        source_vae_path="source/model.pth",
        source_vae_sha256="a" * 64,
        source_component_hashes={"encoder": "b" * 64, "posterior": "c" * 64},
        source_metadata={},
    ).eval()
    counts, lengths = _conditions()
    noise = torch.randn(2, 3, 4)

    sampled = model.sample(counts, lengths, initial_noise=noise)

    assert sampled.shape == (2, 3, 4)
    assert model.denoiser.slot_embeddings.shape == (3, 12)
    assert len(model.denoiser.slot_mixers) == config.depth
    assert all(mixer.num_heads == 1 for mixer in model.denoiser.slot_mixers)


def test_ddim_checkpoint_round_trip_and_source_binding(tmp_path: Path):
    model = _model()
    checkpoint = save_model_checkpoint(model, tmp_path)
    restored = _model()
    load_model_checkpoint(restored, checkpoint)
    assert set(model.checkpoint_state_dict()) == set(restored.checkpoint_state_dict())
    for name, value in model.checkpoint_state_dict().items():
        assert torch.equal(value, restored.checkpoint_state_dict()[name])
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    payload["metadata"]["source_vae_sha256"] = "d" * 64
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="metadata does not match"):
        load_model_checkpoint(_model(), checkpoint)


def test_ddim_collator_discards_qwen_ids_and_preserves_layout_and_length():
    tokenizer = SimpleNamespace(pad_token_id=99, padding_side="right")
    collator = VAEProfileDDIMDataCollator(encoder_tokenizer=tokenizer)
    roles = [0, 2, 2, 0, 2]
    fields = [-1, 0, 0, -1, 3]
    feature = {
        "source_index": 42,
        "input_ids": [10, 11, 12, 13, 14],
        "profile_token_roles": roles,
        "profile_field_ids": fields,
        "encoder_input_ids": [1, 2, 3],
        "encoder_attention_mask": [1, 1, 1],
    }
    shorter = {
        **feature,
        "source_index": 7,
        "input_ids": [10, 11],
        "profile_token_roles": [0, 0],
        "profile_field_ids": [-1, -1],
        "encoder_input_ids": [4],
        "encoder_attention_mask": [1],
    }
    batch = collator([feature, shorter])
    assert "input_ids" not in batch
    assert batch["encoder_input_ids"].tolist() == [[1, 2, 3], [4, 99, 99]]
    assert batch["qwen_total_lengths"].tolist() == [5, 2]
    assert batch["source_indices"].tolist() == [42, 7]
    assert batch["layout_value_token_counts"][0, 0] == 2
    assert batch["layout_value_token_counts"][0, 3] == 1
    assert not batch["layout_value_token_counts"][1].any()


def test_ddim_collator_layout_width_follows_the_configured_schema():
    tokenizer = SimpleNamespace(pad_token_id=99, padding_side="right")
    collator = VAEProfileDDIMDataCollator(
        encoder_tokenizer=tokenizer, profile_keys=TEN_M_PROFILE_KEYS
    )
    feature = {
        "source_index": 3,
        "input_ids": [10, 11, 12],
        "profile_token_roles": [0, 2, 2],
        # Field 20 (`ip_address`) exists only in the 21-field pool schema.
        "profile_field_ids": [-1, 20, 20],
        "encoder_input_ids": [1, 2],
        "encoder_attention_mask": [1, 1],
    }
    batch = collator([feature])
    assert batch["layout_value_token_counts"].shape == (1, len(TEN_M_PROFILE_KEYS))
    assert batch["layout_value_token_counts"][0, 20] == 2

    privasis = VAEProfileDDIMDataCollator(encoder_tokenizer=tokenizer)
    with pytest.raises(ValueError, match="invalid field ID"):
        privasis([feature])


def test_ddim_layout_fields_must_match_a_registered_schema():
    ProfileDDIMConfig(layout_fields=21).validate()
    with pytest.raises(ValueError, match="registered profile schema"):
        ProfileDDIMConfig(layout_fields=27).validate()


def test_ddim_preset_trains_on_the_ten_m_pool():
    config_dir = Path(__file__).resolve().parents[1] / "config" / "run"
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
        config = compose(config_name="train", overrides=["preset=ddim/vae"])
    assert list(config.data.tasks) == [
        "ten_m_profiles_ours_train",
        "ten_m_profiles_mockaroo_train",
    ]
    # The layout width, the corpus, and the frozen source VAE must agree.
    assert config.model.ddim.layout_fields == len(TEN_M_PROFILE_KEYS)
    assert "10M" in config.model.architecture.vae_checkpoint_path
    # The monitor cohort mixes both held-out subsets, so template validity is
    # scored against both subsets' inventories.
    assert list(config.trainer.ddim_format_inventories) == [
        "data/format_inventory/ten_m_ours_1m.json",
        "data/format_inventory/ten_m_mockaroo_1m.json",
    ]
    assert config.trainer.ddim_format_samples >= config.trainer.ddim_decode_samples


@pytest.mark.parametrize(
    ("layout_fields", "eval_keys", "error"),
    [
        (21, TEN_M_PROFILE_KEYS, None),
        (20, TEN_M_PROFILE_KEYS, "21-field vocabulary"),
        (21, PROFILE_KEYS, "training and evaluation datasets disagree"),
        (21, tuple(reversed(TEN_M_PROFILE_KEYS)), "training and evaluation datasets disagree"),
    ],
)
def test_trainer_validates_model_and_heldout_subset_schema(
    tmp_path, layout_fields, eval_keys, error
):
    class Rows(list):
        def __init__(self, keys):
            super().__init__([{"source_index": 1}])
            self.profile_keys = keys

    train = torch.utils.data.ConcatDataset([Rows(TEN_M_PROFILE_KEYS)])
    heldout = torch.utils.data.Subset(
        torch.utils.data.ConcatDataset([Rows(eval_keys)]), [0]
    )
    kwargs = dict(
        model=_model(layout_fields=layout_fields),
        args=TextTrainingArguments(
            output_dir=str(tmp_path), use_cpu=True, report_to="none"
        ),
        train_dataset=train,
        eval_dataset=heldout,
    )
    if error is not None:
        with pytest.raises(ValueError, match=error):
            VAEProfileDDIMTrainer(**kwargs)
    else:
        trainer = VAEProfileDDIMTrainer(**kwargs)
        assert trainer.profile_field_names == TEN_M_PROFILE_KEYS
        trainer.accelerator.end_training()


def test_validation_subset_is_stable_hash_selected():
    class _Rows(torch.utils.data.Dataset):
        def __len__(self):
            return 20

        def __getitem__(self, index):
            return {"source_index": 1000 - index}

        def stable_source_indices(self):
            return tuple(1000 - index for index in range(20))

    dataset = torch.utils.data.ConcatDataset([_Rows()])
    first = _stable_hash_subset(dataset, 5, seed=17)
    second = _stable_hash_subset(dataset, 5, seed=17)
    changed = _stable_hash_subset(dataset, 5, seed=18)
    assert first.indices == second.indices
    assert first.indices != changed.indices


def test_console_hides_ddim_diagnostics_without_mutating_full_log_payload():
    logs = {
        "loss": 0.5309,
        "ddim/diffusion_loss": 0.5309,
        "ddim/timestep_mean": 510.2,
        "ddim/timestep_min": 2.0,
        "ddim/timestep_max": 997.0,
        "ddim/target_velocity_rms": 0.7293,
        "ddim/predicted_velocity_rms": 0.06699,
        "ddim/noisy_latent_rms": 0.7558,
        "ddim/posterior_mean": 0.005747,
        "ddim/posterior_std": 0.322,
        "ddim/posterior_l2_norm": 8.908,
        "ddim/active_coordinate_count": 768,
        "ddim/snr_low_loss": 0.1348,
        "ddim/snr_mid_loss": 0.5264,
        "ddim/snr_high_loss": 0.9552,
        "epoch": 0.04354,
        "learning_rate": 9.428e-5,
        "grad_norm": 0.1576,
    }
    original = dict(logs)

    assert _console_logs(logs) == {
        "loss": 0.5309,
        "epoch": 0.04354,
        "learning_rate": 9.428e-5,
        "grad_norm": 0.1576,
    }
    assert logs == original


def test_trainer_optimizer_history_and_atomic_summary(tmp_path: Path):
    model = _model()
    args = TextTrainingArguments(
        output_dir=str(tmp_path),
        use_cpu=True,
        report_to="none",
        per_device_train_batch_size=1,
    )
    trainer = VAEProfileDDIMTrainer(model=model, args=args)
    optimizer = trainer.create_optimizer()
    assert [group["name"] for group in optimizer.param_groups] == ["ddim"]
    optimized = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    assert optimized == {
        id(parameter)
        for name, parameter in model.named_parameters()
        if name.startswith("denoiser.")
    }
    trainer.state.global_step = 3
    trainer.log({"loss": 1.25, "grad_norm": 2.0, "learning_rate": 1e-4})
    history = tmp_path / "ddim_training_history.jsonl"
    assert json.loads(history.read_text().splitlines()[-1])["step"] == 3
    checkpoint = save_model_checkpoint(model, tmp_path)
    summary = trainer.finalize_training_artifacts(checkpoint)
    payload = json.loads(summary.read_text())
    assert payload["source_bindings"]["vae_sha256"] == "a" * 64
    assert payload["ddim_parameter_count"] > 0
    assert payload["final_checkpoint_sha256"]
    trainer.accelerator.end_training()


def test_rank_zero_monitor_recording_bypasses_callbacks_and_training_flush(
    tmp_path: Path,
    monkeypatch,
):
    model = _model()
    args = TextTrainingArguments(
        output_dir=str(tmp_path),
        use_cpu=True,
        report_to="none",
        per_device_train_batch_size=1,
    )
    trainer = VAEProfileDDIMTrainer(model=model, args=args)
    flush_calls = []
    monkeypatch.setattr(
        trainer._reporting_strategy,
        "flush",
        lambda **kwargs: flush_calls.append(kwargs),
    )
    trainer.state.global_step = 100
    trainer.control.should_log = True
    trainer.control.should_evaluate = True
    trainer.control.should_save = True

    trainer._record_rank_zero_monitor_metrics(
        {"ddim_monitor/parse_valid_rate": 0.8}
    )

    assert flush_calls == []
    assert trainer.control.should_log is True
    assert trainer.control.should_evaluate is True
    assert trainer.control.should_save is True
    assert trainer.state.log_history[-1]["ddim_monitor/parse_valid_rate"] == 0.8
    history = tmp_path / "ddim_training_history.jsonl"
    record = json.loads(history.read_text().splitlines()[-1])
    assert record == {
        "ddim_monitor/parse_valid_rate": 0.8,
        "epoch": 0,
        "step": 100,
    }
    trainer.accelerator.end_training()


def _parsed(text: str):
    from src.edit_regen.evaluation.generation import parse_profile_text

    return parse_profile_text(text, profile_keys=TEN_M_PROFILE_KEYS)


def _inventory():
    from src.edit_regen.evaluation.profile_reconstruction.formats import (
        InventoryScorer,
    )

    return InventoryScorer(
        {
            "schema": "10m-profiles-v1",
            "fields": {
                "cvv": {
                    "global": {"D3": 5},
                    "relaxed": {"X3": 5},
                    "by_region": {"Brazil": {"D3": 5}},
                },
                "postcode": {
                    "global": {"D5": 3, "AD2": 1},
                    "relaxed": {"X5": 3, "X4": 1},
                    "by_region": {"Brazil": {"D5": 3}, "Poland": {"AD2": 1}},
                },
            },
        }
    )


def test_field_format_summary_scores_templates_and_semantic_rules():
    from src.edit_regen.evaluation.generation import grammar_for_keys
    from src.edit_regen.evaluation.generation import field_format_summary

    grammar = grammar_for_keys(TEN_M_PROFILE_KEYS)
    render = lambda pairs: grammar.field.join(  # noqa: E731
        f"{key}{grammar.pair}{value}" for key, value in pairs
    )
    profiles = [
        # Every value valid; postcode template belongs to Brazil.
        _parsed(render([("region", "Brazil"), ("postcode", "12345"), ("cvv", "123")])),
        # Region-conditional check fails (Polish skeleton on a Brazilian row);
        # cvv passes the shape but its semantic rule sees a letter.
        _parsed(render([("region", "Brazil"), ("postcode", "AB12"), ("cvv", "12a")])),
        # No region stated: region check falls back to the global inventory.
        # A five-character cvv has no checkable layout, so it is not counted.
        _parsed(render([("postcode", "99999"), ("cvv", "12345")])),
        # Nothing scored at all.
        _parsed(render([("region", "Brazil"), ("given_name", "Ana")])),
    ]

    metrics, descriptions = field_format_summary(
        profiles,
        ("postcode", "cvv", "passport"),
        _inventory(),
        prefix="ddim_monitor/format",
    )

    assert metrics["ddim_monitor/format/values"] == 6.0
    assert metrics["ddim_monitor/format/template_rate"] == pytest.approx(4 / 6)
    assert metrics["ddim_monitor/format/relaxed_template_rate"] == pytest.approx(5 / 6)
    assert metrics["ddim_monitor/format/region_template_rate"] == pytest.approx(3 / 6)
    assert metrics["ddim_monitor/format/semantic_checked"] == 2.0
    assert metrics["ddim_monitor/format/semantic_rate"] == 0.5
    assert metrics["ddim_monitor/format/profile_template_valid_rate"] == pytest.approx(1 / 3)
    assert metrics["ddim_monitor/format/postcode/values"] == 3.0
    assert metrics["ddim_monitor/format/postcode/template_rate"] == 1.0
    assert metrics["ddim_monitor/format/postcode/region_template_rate"] == pytest.approx(2 / 3)
    assert metrics["ddim_monitor/format/postcode/semantic_checked"] == 0.0
    assert "ddim_monitor/format/postcode/semantic_rate" not in metrics
    assert metrics["ddim_monitor/format/cvv/template_rate"] == pytest.approx(1 / 3)
    assert metrics["ddim_monitor/format/cvv/semantic_rate"] == 0.5
    assert not any(key.startswith("ddim_monitor/format/passport") for key in metrics)
    assert len(descriptions) == 4
    assert json.loads(descriptions[1]) == {
        "cvv": {"template": False, "relaxed": True, "region": False, "semantic": False},
        "postcode": {"template": True, "relaxed": True, "region": False, "semantic": None},
    }
    assert json.loads(descriptions[3]) == {}


def test_field_format_summary_without_an_inventory_keeps_semantic_rates():
    from src.edit_regen.evaluation.generation import field_format_summary

    metrics, descriptions = field_format_summary(
        [_parsed("cvv:123")], ("cvv",), None, prefix="ddim_monitor/format"
    )
    assert metrics == {
        "ddim_monitor/format/values": 1.0,
        "ddim_monitor/format/semantic_checked": 1.0,
        "ddim_monitor/format/semantic_rate": 1.0,
        "ddim_monitor/format/cvv/values": 1.0,
        "ddim_monitor/format/cvv/semantic_checked": 1.0,
        "ddim_monitor/format/cvv/semantic_rate": 1.0,
    }
    assert json.loads(descriptions[0]) == {"cvv": {"semantic": True}}


def test_format_monitor_arguments_are_validated(tmp_path: Path):
    args = TextTrainingArguments(
        output_dir=str(tmp_path),
        use_cpu=True,
        report_to="none",
        ddim_format_inventories=["a.json", "b.json"],
    )
    args.validate_text()
    assert args.ddim_format_inventories == ["a.json", "b.json"]
    assert args.ddim_format_samples == 100
    with pytest.raises(ValueError, match="ddim_format_samples"):
        TextTrainingArguments(
            output_dir=str(tmp_path), use_cpu=True, report_to="none",
            ddim_decode_samples=10, ddim_format_samples=5,
        ).validate_text()
    with pytest.raises(ValueError, match="ddim_format_inventories"):
        TextTrainingArguments(
            output_dir=str(tmp_path), use_cpu=True, report_to="none",
            ddim_format_inventories="a.json",
        ).validate_text()


def test_wandb_monitor_refuses_an_inventory_missing_a_scored_field(tmp_path: Path):
    class Rows(list):
        def __init__(self):
            super().__init__([{"source_index": index} for index in range(4)])
            self.profile_keys = TEN_M_PROFILE_KEYS

    inventory = tmp_path / "inventory.json"
    inventory.write_text(json.dumps({"schema": "10m-profiles-v1", "fields": {"cvv": {}}}))
    with pytest.raises(ValueError, match="phone_number"):
        VAEProfileDDIMTrainer(
            model=_model(layout_fields=21),
            args=TextTrainingArguments(
                output_dir=str(tmp_path),
                use_cpu=True,
                report_to="wandb",
                ddim_decode_samples=1,
                ddim_format_samples=2,
                ddim_format_inventories=[str(inventory)],
            ),
            train_dataset=torch.utils.data.ConcatDataset([Rows()]),
            eval_dataset=torch.utils.data.ConcatDataset([Rows()]),
        )
