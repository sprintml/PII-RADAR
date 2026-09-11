"""The standalone Hub model: self-containment, round trips, and the inference contract."""

import ast
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import AutoModel, ModernBertConfig, PreTrainedTokenizerFast, Qwen3Config

from src.edit_regen.hub import export as hub_export
from src.edit_regen.hub.modeling_regen import (
    PROFILE_FIELDS,
    ReGenConfig,
    ReGenModel,
    collapse_ctc,
    contiguous_spans,
    upsample,
)

MODELING_FILE = Path("src/edit_regen/hub/modeling_regen.py")
VOCAB = {"<pad>": 0, "<eos>": 1, "<unk>": 2, "[PAD]": 3, "[CLS]": 4, "[SEP]": 5}
VOCAB.update({word: 6 + index for index, word in enumerate(
    "ann lee john smith email phone call at the meeting is on monday given_name last_name : ; a b c".split()
)})


def test_modeling_file_is_standalone():
    tree = ast.parse(MODELING_FILE.read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
            assert node.level == 0, "relative imports would break the single-file Hub layout"
    assert imported <= {"math", "collections", "dataclasses", "typing", "torch", "transformers", "__future__"}


def tiny_config():
    llm = Qwen3Config(
        vocab_size=len(VOCAB), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=256,
        pad_token_id=0, eos_token_id=1, tie_word_embeddings=True,
    )
    encoder = ModernBertConfig(
        vocab_size=len(VOCAB), hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, max_position_embeddings=128, classifier_pooling="mean",
        pad_token_id=3, bos_token_id=4, eos_token_id=5, cls_token_id=4, sep_token_id=5,
    )
    return ReGenConfig(
        llm_config=llm, encoder_config=encoder, latent_dim=16, posterior_intermediate_dim=24,
        projector_intermediate_dim=24, lora_rank=4, lora_alpha=4.0, upsample_factor=2,
        slot_token_id=0, pad_token_id=0, eos_token_id=1,
        ddim_model_width=32, ddim_depth=2, ddim_timestep_embedding_dim=8, ddim_diffusion_steps=20,
        ddim_sampling_steps=5, layout_max_count=6, layout_max_overhead=10,
    )


def save_tiny_tokenizers(directory: Path) -> None:
    document = Tokenizer(models.WordLevel(VOCAB, unk_token="<unk>"))
    document.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=document, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    ).save_pretrained(directory)
    profile = Tokenizer(models.WordLevel(VOCAB, unk_token="<unk>"))
    profile.pre_tokenizer = pre_tokenizers.Whitespace()
    profile.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 4), ("[SEP]", 5)]
    )
    PreTrainedTokenizerFast(
        tokenizer_object=profile, pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]", unk_token="<unk>"
    ).save_pretrained(directory / "profile_tokenizer")


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    torch.manual_seed(0)
    directory = tmp_path_factory.mktemp("regen_tiny")
    model = ReGenModel(tiny_config()).eval()
    ReGenConfig.register_for_auto_class()
    ReGenModel.register_for_auto_class("AutoModel")
    model.save_pretrained(directory, safe_serialization=True)
    save_tiny_tokenizers(directory)
    return model, directory


def test_config_round_trip_and_bidirectional_flags(exported):
    model, directory = exported
    loaded = ReGenModel.from_pretrained(directory)
    assert loaded.config.llm_config.is_causal is False
    assert {module.is_causal for module in loaded.model.modules() if hasattr(module, "is_causal")} == {False}
    assert loaded.config.lora_targets == ("q_proj", "k_proj", "v_proj", "o_proj")
    assert loaded.config.profile_fields == PROFILE_FIELDS
    original, restored = model.state_dict(), loaded.state_dict()
    assert set(original) == set(restored)
    assert all(torch.equal(original[key], restored[key]) for key in original)
    assert loaded.tokenizer is not None and loaded.profile_tokenizer is not None
    assert loaded.tokenizer.padding_side == "left" and loaded.profile_tokenizer.padding_side == "right"


def test_auto_model_loads_remote_code(exported):
    model, directory = exported
    auto = AutoModel.from_pretrained(directory, trust_remote_code=True)
    assert type(auto).__name__ == "ReGenModel"
    ids = torch.tensor([[6, 7, 8, 1]])
    latents = model.encode_profiles(torch.tensor([[4, 6, 7, 5]]))
    assert torch.equal(auto(ids, None, latents).output_ids, model(ids, None, latents).output_ids)


def test_forward_contract(exported):
    model, _ = exported
    ids = torch.tensor([[0, 0, 6, 7, 8, 9, 1], [10, 11, 12, 13, 14, 15, 1]])
    mask = (ids != 0).long()
    profiles = torch.tensor([[4, 6, 7, 5, 3, 3], [4, 20, 21, 22, 23, 5]])
    latents = model.encode_profiles(profiles, (profiles != 3).long())
    assert latents.shape == (2, 4, 16) and latents.dtype == torch.float32
    out = model(ids, mask, latents, copy_thr=0.5)
    # Right-padded outputs; padding is never "copied".
    assert out.input_ids.tolist()[0][:5] == [6, 7, 8, 9, 1] and out.attention_mask[0].tolist() == [1, 1, 1, 1, 1, 0, 0]
    assert not out.copy_mask[~out.attention_mask.bool()].any()
    assert out.copy_probabilities.shape == out.copy_mask.shape and out.copy_probabilities.dtype == torch.float32
    for row in range(2):
        source = out.input_ids[row][out.attention_mask[row].bool()].tolist()
        copied = out.copy_mask[row][out.attention_mask[row].bool()].tolist()
        spans = contiguous_spans([not flag for flag in copied])
        assert len(spans) == len(out.edits[row])
        rebuilt, cursor = [], 0
        for (start, end), (original, replacement) in zip(spans, out.edits[row]):
            assert source[start:end] == original.tolist()
            rebuilt += source[cursor:start] + replacement.tolist()
            cursor = end
        rebuilt += source[cursor:]
        assert rebuilt == out.output_ids[row][out.output_attention_mask[row].bool()].tolist()
    everything = model(ids, mask, latents, copy_thr=1.0)
    assert not everything.copy_mask.any() and all(len(edits) == 1 for edits in everything.edits)
    nothing = model(ids, mask, latents, copy_thr=0.0)
    assert torch.equal(nothing.output_ids, nothing.input_ids) and all(edits == [] for edits in nothing.edits)
    with pytest.raises(ValueError):
        model(ids, mask, latents, copy_thr=1.5)
    with pytest.raises(ValueError):
        model(ids, mask, latents[:1])


def test_sample_profiles_and_layout_prior(exported):
    model, _ = exported
    generator = torch.Generator().manual_seed(3)
    counts, totals = model.ddim.layout_prior.sample(5, generator)
    assert counts.shape == (5, 21) and totals.shape == (5,)
    assert (counts >= 0).all() and (counts <= model.config.layout_max_count).all() and (totals >= 1).all()
    latents = model.sample_profiles(5, generator=torch.Generator().manual_seed(3))
    again = model.sample_profiles(5, generator=torch.Generator().manual_seed(3))
    assert latents.shape == (5, 4, 16) and torch.equal(latents, again)
    explicit = model.sample_profiles(5, layout_counts=counts, total_lengths=totals, steps=3)
    assert torch.isfinite(explicit).all()
    with pytest.raises(ValueError):
        model.sample_profiles(5, layout_counts=counts)
    with pytest.raises(ValueError):
        model.sample_profiles(2, layout_counts=counts, total_lengths=totals)


def test_regenerate_modes(exported):
    _, directory = exported
    model = ReGenModel.from_pretrained(directory).eval()
    docs = ["ann lee is at the meeting", "call john smith on monday"]
    profiles = ["given_name : ann ; last_name : lee", "given_name : john"]
    out = model.regenerate(docs, profiles, copy_thr=0.5, batch_size=1)
    assert out.input_ids.shape[0] == 2 and len(out.texts) == 2 and len(out.edits) == 2
    assert out.input_ids[0][out.attention_mask[0].bool()].tolist()[-1] == model.config.eos_token_id
    assert torch.equal(out.copy_mask, model.regenerate(docs, profiles, copy_thr=0.5).copy_mask)
    sampled = model.regenerate(docs, sample_profiles=True, generator=torch.Generator().manual_seed(0))
    assert sampled.profile_latents.shape == (2, 4, 16)
    with pytest.raises(ValueError):
        model.regenerate(docs, profiles[:1])
    with pytest.raises(ValueError):
        model.regenerate(docs, profiles, sample_profiles=True)
    with pytest.raises(ValueError):
        model.regenerate(docs)
    assert model.format_profile({"given_name": "Ann", "email": "", "last_name": "Lee"}) == "given_name:Ann; last_name:Lee"
    with pytest.raises(ValueError):
        model.format_profile({"nickname": "x"})


def test_span_helpers():
    assert contiguous_spans([False, True, True, False, True]) == [(1, 3), (4, 5)]
    ids, mask = upsample(torch.tensor([[0, 7, 8]]), torch.tensor([[0, 1, 1]]), 2, 0)
    assert ids.tolist() == [[0, 0, 7, 0, 8, 0]] and mask.tolist() == [[0, 0, 1, 1, 1, 1]]
    assert collapse_ctc([5, 5, 0, 6, 0], 0) == [5, 6]


def test_layout_prior_fit_from_synthetic_pool(tmp_path):
    """The exporter's histogram fit over an Arrow pool in the training cache layout."""
    import json

    import pyarrow as pa

    from src.edit_regen.data.contracts import PROFILE_TOKEN_ROLE_KEY, PROFILE_TOKEN_ROLE_VALUE, TEN_M_PROFILE_KEYS
    from src.edit_regen.data.profiles.pool import paired_arrow_schema

    fields = len(TEN_M_PROFILE_KEYS)
    for subset in hub_export.POOL_SUBSETS:
        root = tmp_path / subset
        root.mkdir()
        rows = []
        for index in range(50):
            present = [0, 2, 4] if index % 2 else [0, 1, 2, 3]
            roles, field_ids = [], []
            for field_id in present:
                roles += [PROFILE_TOKEN_ROLE_KEY] + [PROFILE_TOKEN_ROLE_VALUE] * (1 + field_id)
                field_ids += [field_id] * (2 + field_id)
            roles.append(0)
            field_ids.append(-1)
            rows.append(
                {
                    "source_index": index, "source_id": str(index), "qwen_length": len(roles),
                    "input_ids": [1] * len(roles), "profile_token_roles": roles, "profile_field_ids": field_ids,
                    "encoder_length": 3, "encoder_input_ids": [4, 1, 5],
                }
            )
        table = pa.Table.from_pylist(rows, schema=paired_arrow_schema())
        with pa.OSFile(str(root / "train.arrow"), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table, max_chunksize=16)
        (root / "manifest.json").write_text(json.dumps({
            "profile_keys": list(TEN_M_PROFILE_KEYS), "splits": {"train": {"filename": "train.arrow", "record_count": 50}},
        }))
    fitted = hub_export.fit_layout_prior(tmp_path)
    assert fitted["rows"] == 100 and fitted["max_count"] == 5
    assert fitted["count_probs"].shape == (fields, 6) and torch.allclose(fitted["count_probs"].sum(1), torch.ones(fields))
    assert fitted["count_probs"][0, 1] == 1.0  # field 0 always present with one value token
    assert torch.allclose(fitted["count_probs"][5:].sum(1), torch.ones(fields - 5)) and fitted["count_probs"][5:, 0].eq(1).all()
    assert fitted["overhead_probs"].shape[0] == fields + 1 and torch.allclose(fitted["overhead_probs"].sum(1), torch.ones(fields + 1))
    limited = hub_export.fit_layout_prior(tmp_path, max_rows=30)
    assert limited["rows"] == 30


REAL_REGEN = Path(hub_export.DEFAULT_REGEN)
REAL_DDIM = Path(hub_export.DEFAULT_DDIM)
REAL_POOL = Path(hub_export.DEFAULT_POOL)


def _real_regen_is_single_pass() -> bool:
    sidecar = REAL_REGEN.parent / "replacement_objective.json"
    if not sidecar.is_file():
        return False
    import json

    return json.loads(sidecar.read_text()).get("objective") == "single-pass-upsampled-ctc-v1"


@pytest.mark.skipif(
    not (REAL_REGEN.is_file() and REAL_DDIM.is_file() and REAL_POOL.is_dir() and _real_regen_is_single_pass()),
    reason="a single-pass ReGen checkpoint, the DDIM checkpoint and the 10M pool cache are not all on this host",
)
def test_export_parity_with_training_code(tmp_path):
    output = hub_export.export(output=tmp_path / "ReGen", layout_rows=20_000, allow_vae_mismatch=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    report = hub_export.verify_export(output, device=device)
    assert report["gate_max_abs_diff"] <= 1e-2 and report["ddim_max_abs_diff"] <= 1e-3
