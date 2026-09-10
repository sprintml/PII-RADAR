import json
from types import SimpleNamespace

import pyarrow.ipc as ipc
import pytest
import torch

from src.edit_regen.data import DataBundle
from src.edit_regen.data.collator import VAEProfileDDIMDataCollator
from src.edit_regen.data.contracts import TEN_M_IDENTIFIER_FIELDS, TEN_M_PROFILE_KEYS
from src.edit_regen.data.profiles.serialization import annotate_offsets, render_profile
from src.edit_regen.evaluation.ddim import (
    GENERATED_PROFILE_SCHEMA,
    _representation_metrics,
    evaluate_configured_profile_ddim,
    shard_path,
)
from src.edit_regen.trainer.vae_profile_ddim import VAEProfileDDIMTrainer


def test_representation_metrics_match_identical_cohorts():
    generator = torch.Generator().manual_seed(17)
    values = torch.randn(64, 8, generator=generator)

    metrics = _representation_metrics(values, values.clone(), seed=31, projections=16)

    assert metrics["samples"] == 64
    assert metrics["dimensions"] == 8
    assert metrics["finite_sample_rate"] == 1.0
    assert metrics["normalized_mean_drift"] == 0.0
    assert metrics["diagonal_std_error"] == 0.0
    assert metrics["sliced_wasserstein_128"] == 0.0
    assert metrics["reference_sha256"] == metrics["generated_sha256"]


class _Tokenizer:
    eos_token_id = 1
    pad_token_id = 0
    padding_side = "right"

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, tokens, **kwargs):
        return "".join(map(chr, tokens))


class _Profiles(torch.utils.data.Dataset):
    profile_keys = TEN_M_PROFILE_KEYS

    def __init__(self, profiles):
        self.records = []
        for index, profile in enumerate(profiles):
            text, spans = render_profile(profile, self.profile_keys)
            roles, fields = annotate_offsets(
                [(i, i + 1) for i in range(len(text))], spans, source_index=index
            )
            self.records.append({
                "source_index": 100 + index,
                "input_ids": _Tokenizer().encode(text) + [1],
                "profile_token_roles": roles + [0],
                "profile_field_ids": fields + [-1],
                "encoder_input_ids": [index + 2, 3],
                "encoder_attention_mask": [1, 1],
            })

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.records[index]


def _decoded_logits(token_rows, lengths):
    predicted = torch.zeros(len(token_rows), int(lengths.max()), dtype=torch.long)
    for index, tokens in enumerate(token_rows):
        assert len(tokens) <= int(lengths[index])
        predicted[index, :len(tokens)] = torch.tensor(tokens)
    return SimpleNamespace(
        target_logits=torch.nn.functional.one_hot(predicted, num_classes=128).float()
    )


class _DDIM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.ddim_config = SimpleNamespace(
            layout_fields=21, latent_slots=1, latent_dim=4,
            ddim_sampling_steps=5, diffusion_steps=20, ddim_eta=0.0,
        )
        self.source_vae_path = "unused-source-vae"
        self.source_vae_sha256 = "a" * 64
        self.source_component_hashes = {}
        self.sample_calls = []

    def encode_target(self, input_ids, attention_mask):
        return input_ids[:, :1].float().unsqueeze(-1).expand(-1, 1, 4)

    def sample(self, layouts, lengths, *, initial_noise, sampling_steps=None):
        self.sample_calls.append(layouts.clone())
        return initial_noise


@pytest.fixture
def ddim_evaluation(monkeypatch, tmp_path):
    from src.edit_regen import config, models, runtime
    from src.edit_regen.evaluation import ddim
    from src.edit_regen.models import vae_profile_ddim

    full = {field: "example" for field in TEN_M_PROFILE_KEYS}
    full.update({"region": "DE", "sex": "female", "age": "32"})
    sparse = {
        "region": "DE", "national_id": "ABC123", "ip_address": "2001:db8::1"
    }
    dataset = torch.utils.data.ConcatDataset([_Profiles([full]), _Profiles([sparse])])
    dataset.datasets[1].records[0]["source_index"] = 101
    tokenizer = _Tokenizer()
    collator = VAEProfileDDIMDataCollator(
        encoder_tokenizer=tokenizer, profile_keys=TEN_M_PROFILE_KEYS
    )
    model = _DDIM()
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"mock DDIM checkpoint")
    data_args = SimpleNamespace(tasks=["train"], eval_tasks=["heldout"], num_samples=None)
    monkeypatch.setattr(config, "args_from_config", lambda _: (
        SimpleNamespace(llm_name="vae_profile_ddim", pretrained_ckpt_path=str(checkpoint)),
        data_args,
        SimpleNamespace(cache_dir=str(tmp_path)),
    ))
    monkeypatch.setattr(config, "profile_ddim_config_from_config", lambda _: model.ddim_config)
    monkeypatch.setattr(config, "experiment_name", lambda _: "test-ddim-ten-m")
    monkeypatch.setattr(
        models, "load_model_and_tokenizer", lambda *a, **kw: (model, tokenizer)
    )
    monkeypatch.setattr(runtime, "model_device", lambda: torch.device("cpu"))

    def build_bundle(args, *a, **kw):
        assert args.tasks == args.eval_tasks
        return DataBundle(dataset=dataset, collator=collator)

    monkeypatch.setattr(ddim, "build_data_bundle", build_bundle)
    tokens_by_length = {len(row["input_ids"]): row["input_ids"] for row in dataset}
    decoder = SimpleNamespace(decode_prior=lambda latents, lengths: _decoded_logits(
        [tokens_by_length[int(length)] for length in lengths], lengths
    ))
    decoder_loads = []

    def load_decoder(*a, **kw):
        decoder_loads.append(kw)
        return decoder, tokenizer

    monkeypatch.setattr(vae_profile_ddim, "load_vae_monitor_decoder", load_decoder)
    return SimpleNamespace(
        model=model, dataset=dataset, collator=collator, tokenizer=tokenizer,
        decoder=decoder, decoder_loads=decoder_loads, sparse=sparse,
    )


@pytest.mark.parametrize("batch_size", [1, 2])
def test_standalone_ddim_evaluates_full_and_sparse_ten_m_profiles(ddim_evaluation, batch_size):
    result = evaluate_configured_profile_ddim(
        config={}, batch_size=batch_size, dataloader_num_workers=0, show_progress=False
    )
    assert result["protocol"]["profile_keys"] == list(TEN_M_PROFILE_KEYS)
    generation = result["generation"]
    assert list(generation["fields"]) == list(TEN_M_PROFILE_KEYS)
    assert generation["profiles"] == 2
    assert generation["fields"]["region"]["presence"] == 2
    assert generation["fields"]["national_id"]["presence"] == 2
    assert generation["fields"]["ip_address"]["presence"] == 2
    assert generation["validity"]["parse_valid"]["rate"] == 1.0
    assert generation["validity"]["eos_valid"]["rate"] == 1.0
    assert generation["validity"]["complete_schema"]["count"] == 1
    assert result["conditioning_adherence"]["field_set_match_rate"] == 1.0
    assert result["conditioning_adherence"]["exact_ordered_layout_match_rate"] == 1.0
    assert result["examples"][0]["requested_fields"] == list(TEN_M_PROFILE_KEYS)
    assert result["examples"][1]["requested_fields"] == list(ddim_evaluation.sparse)
    assert all(layout.shape[1] == 21 for layout in ddim_evaluation.model.sample_calls)
    json.dumps(result, allow_nan=False)


def test_standalone_writes_every_generation_to_an_arrow_shard(ddim_evaluation, tmp_path):
    shard = tmp_path / "generated_profiles.arrow"
    result = evaluate_configured_profile_ddim(
        config={}, batch_size=1, dataloader_num_workers=0, show_progress=False,
        samples_path=shard,
    )
    assert result["generated_profiles"] == {
        "path": str(shard.resolve()),
        "rows": 2,
        "columns": list(GENERATED_PROFILE_SCHEMA.names),
    }
    assert not shard.with_suffix(".arrow.partial").exists()
    table = ipc.open_file(shard).read_all().to_pylist()
    assert [row["evaluation_index"] for row in table] == [0, 1]
    assert table[0]["requested_fields"] == list(TEN_M_PROFILE_KEYS)
    assert table[1]["requested_fields"] == list(ddim_evaluation.sparse)
    # The corpus carries the same parse the aggregate counted.
    for row, example in zip(table, result["examples"], strict=True):
        assert row["text"] == example["text"]
        assert row["parse_valid"] == example["parse_valid"]
        assert row["keys"] == row["requested_fields"]
        assert all(value for value in row["values"])
        assert row["exact_ordered_layout_match"] is True


def test_shards_partition_the_cohort_and_reproduce_the_unsharded_corpus(
    ddim_evaluation, tmp_path
):
    whole = evaluate_configured_profile_ddim(
        config={}, batch_size=1, dataloader_num_workers=0, show_progress=False,
        samples_path=tmp_path / "whole.arrow",
    )
    rows = []
    for index in range(2):
        result = evaluate_configured_profile_ddim(
            config={}, batch_size=1, dataloader_num_workers=0, show_progress=False,
            samples_path=tmp_path / "part.arrow",
            shard_index=index, shard_count=2,
        )
        protocol = result["protocol"]
        assert (protocol["shard_start"], protocol["shard_stop"]) == (index, index + 1)
        assert protocol["samples"] == 1 and protocol["cohort"] == 2
        shard = shard_path(tmp_path / "part.arrow", index, 2)
        assert shard.name == f"part.shard-{index:02d}of02.arrow"
        rows.extend(ipc.open_file(shard).read_all().to_pylist())

    # A row is generated from noise keyed by its own source_index, so slicing
    # the cohort changes nothing about what each row generates.
    assert rows == ipc.open_file(tmp_path / "whole.arrow").read_all().to_pylist()
    assert [row["evaluation_index"] for row in rows] == [0, 1]


@pytest.mark.parametrize("index,count", [(0, 0), (2, 2), (-1, 2)])
def test_rejects_shard_coordinates_outside_the_split(ddim_evaluation, index, count):
    with pytest.raises(ValueError, match=r"shard_index must lie inside"):
        evaluate_configured_profile_ddim(
            config={}, dataloader_num_workers=0, show_progress=False,
            shard_index=index, shard_count=count,
        )


def test_standalone_omits_the_shard_when_no_path_is_given(ddim_evaluation, tmp_path):
    result = evaluate_configured_profile_ddim(
        config={}, dataloader_num_workers=0, show_progress=False
    )
    assert "generated_profiles" not in result
    assert not list(tmp_path.glob("*.arrow*"))


def test_standalone_rejects_layout_mismatch_before_loading_decoder(ddim_evaluation):
    ddim_evaluation.model.ddim_config.layout_fields = 20
    with pytest.raises(ValueError, match="21-field vocabulary"):
        evaluate_configured_profile_ddim(
            config={}, dataloader_num_workers=0, show_progress=False
        )
    assert ddim_evaluation.decoder_loads == []
    assert ddim_evaluation.model.sample_calls == []


def test_wandb_monitor_logs_ten_m_layouts_and_invalid_generations(
    ddim_evaluation, monkeypatch
):
    import wandb

    fixture = ddim_evaluation
    canonical, _ = render_profile(fixture.sparse, TEN_M_PROFILE_KEYS)
    texts = [
        canonical,
        "region:DE; national_id:ABC123",  # Missing requested ip_address.
        # A value holding colons: the parser splits a segment at its first one.
        "national_id:ABC123; region:DE; ip_address:2001:db8::1",
        canonical.replace("national_id", "national_ii"),  # Unknown key.
        canonical + "0",  # Canonical text filling the canvas without EOS.
    ]
    token_rows = [
        fixture.tokenizer.encode(text) + ([1] if i < 4 else [])
        for i, text in enumerate(texts)
    ]
    records = _Profiles([fixture.sparse] * len(texts)).records
    logs = []
    metrics = []

    class Table:
        def __init__(self, *, columns, log_mode):
            assert log_mode == "INCREMENTAL"
            self.columns = columns
            self.data = []

        def add_data(self, *values):
            self.data.append(dict(zip(self.columns, values, strict=True)))

    monkeypatch.setattr(wandb, "Table", Table)
    monkeypatch.setattr(
        wandb, "run", SimpleNamespace(log=lambda data, **kw: logs.append((data, kw)))
    )
    trainer = object.__new__(VAEProfileDDIMTrainer)
    trainer.args = SimpleNamespace(
        device=torch.device("cpu"),
        ddim_decode_samples=len(texts),
        ddim_format_samples=len(texts),
    )
    trainer.state = SimpleNamespace(global_step=100)
    trainer.model_wrapped = fixture.model
    trainer._adapter_model = lambda model: model
    trainer._profile_field_names = TEN_M_PROFILE_KEYS
    trainer._monitor_decoder = SimpleNamespace(
        decode_prior=lambda latents, lengths: _decoded_logits(token_rows, lengths)
    )
    trainer._monitor_tokenizer = fixture.tokenizer
    trainer._monitor_table = None
    trainer._monitor_records = records
    trainer._monitor_initial_noise = torch.zeros(len(records), 1, 4)
    trainer._format_fields = tuple(
        field for field in TEN_M_IDENTIFIER_FIELDS if field in TEN_M_PROFILE_KEYS
    )
    trainer._format_scorer = None
    trainer.data_collator = fixture.collator
    trainer._record_rank_zero_monitor_metrics = metrics.append

    trainer._run_rank_zero_monitor(100)
    table = trainer._monitor_table
    assert table.columns == [
        "optimizer_step", "monitor_index", "source_index", "requested_field_layout",
        "qwen_total_length", "decoded_profile_text", "parse_valid", "schema_valid",
        "eos_valid", "field_presence_match", "exact_requested_layout_match",
        "field_format",
    ]
    assert [row["decoded_profile_text"] for row in table.data] == texts
    for index, row in enumerate(table.data):
        assert row["optimizer_step"] == 100
        assert row["monitor_index"] == index
        assert row["source_index"] == 100 + index
        assert json.loads(row["requested_field_layout"]) == [
            {"field": field, "value_tokens": len(value)}
            for field, value in fixture.sparse.items()
        ]
        assert row["qwen_total_length"] == len(canonical) + 1
    assert [row["parse_valid"] for row in table.data] == [True, True, False, False, True]
    assert [row["schema_valid"] for row in table.data] == [True, True, False, False, True]
    assert [row["eos_valid"] for row in table.data] == [True, True, True, True, False]
    assert [row["field_presence_match"] for row in table.data] == [
        True, False, True, False, True
    ]
    assert [row["exact_requested_layout_match"] for row in table.data] == [
        True, False, False, False, True
    ]
    for name, rate in {
        "parse_valid": 0.6, "schema_valid": 0.6, "eos_valid": 0.8,
        "field_presence_match": 0.6, "exact_requested_layout_match": 0.4,
    }.items():
        assert metrics[0][f"ddim_monitor/{name}_rate"] == pytest.approx(rate)
    assert logs[0] == ({"ddim_monitor/samples": table}, {"commit": False})
    assert logs[1][0] == {**metrics[0], "train/global_step": 100}

    trainer.state.global_step = 200
    trainer._run_rank_zero_monitor(200)
    assert trainer._monitor_table is table
    assert len(table.data) == 10
    assert table.data[5]["optimizer_step"] == 200
