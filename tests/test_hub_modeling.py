"""The standalone Hub models: self-containment, round trips, and the inference contracts."""

import ast
import json
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import AutoModel, ModernBertConfig, PreTrainedTokenizerFast, Qwen3Config

from src.edit_regen.hub import export as hub_export
from src.edit_regen.hub.modeling_regen import (
    PROFILE_FIELDS,
    LoRALinear,
    ReGenConfig,
    ReGenModel,
    ReGenTextConfig,
    ReGenTextModel,
    collapse_ctc,
    contiguous_spans,
)

MODELING_FILE = Path("src/edit_regen/hub/modeling_regen.py")
VOCAB = {"<pad>": 0, "<eos>": 1, "<unk>": 2, "[PAD]": 3, "[CLS]": 4, "[SEP]": 5}
VOCAB.update({word: 6 + index for index, word in enumerate(
    "ann lee john smith email phone call at the meeting is on monday given_name last_name : ; a b c".split()
)})
# Only torch and transformers may be imported at module level; pyarrow is imported
# lazily when a ReGen-Text model first samples pool profiles.
HARD_IMPORTS = {"math", "collections", "dataclasses", "typing", "torch", "transformers", "__future__"}
LAZY_IMPORTS = {"pyarrow"}


def _imported_modules(nodes):
    imported = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
            assert node.level == 0, "relative imports would break the single-file Hub layout"
    return imported


def test_modeling_file_is_standalone():
    tree = ast.parse(MODELING_FILE.read_text())
    assert _imported_modules(tree.body) <= HARD_IMPORTS
    assert _imported_modules(ast.walk(tree)) <= HARD_IMPORTS | LAZY_IMPORTS


def tiny_llm_config():
    return Qwen3Config(
        vocab_size=len(VOCAB), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=256,
        pad_token_id=0, eos_token_id=1, tie_word_embeddings=True,
    )


def tiny_config():
    encoder = ModernBertConfig(
        vocab_size=len(VOCAB), hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, max_position_embeddings=128, classifier_pooling="mean",
        pad_token_id=3, bos_token_id=4, eos_token_id=5, cls_token_id=4, sep_token_id=5,
    )
    return ReGenConfig(
        llm_config=tiny_llm_config(), encoder_config=encoder, latent_dim=16, posterior_intermediate_dim=24,
        projector_intermediate_dim=24, lora_rank=4, lora_alpha=4.0, upsample_factor=2,
        slot_token_id=0, pad_token_id=0, eos_token_id=1,
        ddim_model_width=32, ddim_depth=2, ddim_timestep_embedding_dim=8, ddim_diffusion_steps=20,
        ddim_sampling_steps=5, layout_max_count=6, layout_max_overhead=10,
    )


def tiny_text_config(pool_root):
    return ReGenTextConfig(
        llm_config=tiny_llm_config(), upsample_factor=2, slot_token_id=0, pad_token_id=0, eos_token_id=1,
        profile_separator_id=1, profile_pool_path=None if pool_root is None else str(pool_root),
        profile_pool_splits=("train", "validation"),
    )


def save_tiny_document_tokenizer(directory: Path) -> None:
    document = Tokenizer(models.WordLevel(VOCAB, unk_token="<unk>"))
    document.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=document, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    ).save_pretrained(directory)


def save_tiny_tokenizers(directory: Path) -> None:
    save_tiny_document_tokenizer(directory)
    profile = Tokenizer(models.WordLevel(VOCAB, unk_token="<unk>"))
    profile.pre_tokenizer = pre_tokenizers.Whitespace()
    profile.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 4), ("[SEP]", 5)]
    )
    PreTrainedTokenizerFast(
        tokenizer_object=profile, pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]", unk_token="<unk>"
    ).save_pretrained(directory / "profile_tokenizer")


# Field sets of the synthetic pool's two row kinds (indices into PROFILE_FIELDS): even rows
# state region/sex/given_name/last_name and start with the "given_name" token (19), odd rows
# state region/given_name/email and start with the "last_name" token (20).
EVEN_FIELDS, ODD_FIELDS = [0, 1, 2, 3], [0, 2, 4]
EVEN_FIRST, ODD_FIRST = 19, 20


def write_synthetic_pool(root: Path, *, splits=("train",), rows_per_split: int = 50) -> None:
    """An Arrow pool in the training cache layout, with tiny-vocab EOS-closed profile ids."""
    import pyarrow as pa

    from src.edit_regen.data.contracts import PROFILE_TOKEN_ROLE_KEY, PROFILE_TOKEN_ROLE_VALUE, TEN_M_PROFILE_KEYS
    from src.edit_regen.data.profiles.pool import paired_arrow_schema

    for subset in hub_export.POOL_SUBSETS:
        subset_root = root / subset
        subset_root.mkdir(parents=True)
        manifest_splits = {}
        for split in splits:
            rows = []
            for index in range(rows_per_split):
                present = ODD_FIELDS if index % 2 else EVEN_FIELDS
                roles, field_ids = [], []
                for field_id in present:
                    roles += [PROFILE_TOKEN_ROLE_KEY] + [PROFILE_TOKEN_ROLE_VALUE] * (1 + field_id)
                    field_ids += [field_id] * (2 + field_id)
                roles.append(0)
                field_ids.append(-1)
                first = ODD_FIRST if index % 2 else EVEN_FIRST
                input_ids = [first] + [7] * (len(roles) - 2) + [1]
                rows.append(
                    {
                        "source_index": index, "source_id": f"{subset}:{split}:{index}", "qwen_length": len(roles),
                        "input_ids": input_ids, "profile_token_roles": roles, "profile_field_ids": field_ids,
                        "encoder_length": 3, "encoder_input_ids": [4, 1, 5],
                    }
                )
            table = pa.Table.from_pylist(rows, schema=paired_arrow_schema())
            with pa.OSFile(str(subset_root / f"{split}.arrow"), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
                writer.write_table(table, max_chunksize=16)
            manifest_splits[split] = {"filename": f"{split}.arrow", "record_count": rows_per_split}
        (subset_root / "manifest.json").write_text(json.dumps({
            "profile_keys": list(TEN_M_PROFILE_KEYS), "splits": manifest_splits,
        }))
    (root / "manifest.json").write_text(json.dumps({"profile_keys": list(TEN_M_PROFILE_KEYS)}))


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


@pytest.fixture(scope="module")
def exported_text(tmp_path_factory):
    torch.manual_seed(0)
    pool = tmp_path_factory.mktemp("pool_tiny")
    write_synthetic_pool(pool, splits=("train", "validation"), rows_per_split=20)
    directory = tmp_path_factory.mktemp("regen_text_tiny")
    model = ReGenTextModel(tiny_text_config(pool)).eval()
    ReGenTextConfig.register_for_auto_class()
    ReGenTextModel.register_for_auto_class("AutoModel")
    model.save_pretrained(directory, safe_serialization=True)
    save_tiny_document_tokenizer(directory)
    return model, directory


# --------------------------------------------------------------------------
# ReGen (latent-conditioned)
# --------------------------------------------------------------------------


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


def _assert_spans_rebuild_outputs(out) -> None:
    for row in range(out.input_ids.shape[0]):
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
    assert out.profile_ids is None and out.profile_texts is None
    _assert_spans_rebuild_outputs(out)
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
    assert collapse_ctc([5, 5, 0, 6, 0], 0) == [5, 6]


# --------------------------------------------------------------------------
# ReGen-Text (text-conditioned)
# --------------------------------------------------------------------------

# Row 0: profile [20, 7] + EOS, document [6, 7, 8] + EOS, two columns of left padding.
# Row 1: profile [21, 9, 10] + EOS, document [11, 12, 13, 14] + EOS.
TEXT_ROWS = torch.tensor([[0, 0, 20, 7, 1, 6, 7, 8, 1], [21, 9, 10, 1, 11, 12, 13, 14, 1]])
TEXT_MASK = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1, 1]])
TEXT_DOCUMENT = [[0, 0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 1, 1, 1, 1, 1]]


def test_text_config_defaults_and_refusals(tmp_path):
    config = tiny_text_config(None)
    assert config.model_type == "regen_text" and config.lora_rank == 0 and config.lora_targets == ()
    assert config.profile_pool_subsets == hub_export.POOL_SUBSETS and config.profile_pool_path is None
    assert not any(key.startswith(("encoder", "ddim", "latent", "posterior", "projector")) for key in config.to_dict())
    assert ReGenTextConfig.from_dict(config.to_dict()).to_dict() == config.to_dict()
    with pytest.raises(ValueError, match="differ from PAD"):
        ReGenTextConfig(llm_config=tiny_llm_config(), slot_token_id=0, pad_token_id=0, profile_separator_id=0)
    with pytest.raises(ValueError, match="rank and targets"):
        ReGenTextConfig(llm_config=tiny_llm_config(), lora_rank=4, lora_targets=())
    with pytest.raises(ValueError, match="rank and targets"):
        ReGenTextConfig(llm_config=tiny_llm_config(), lora_rank=0, lora_targets=("q_proj",))


def test_text_round_trip_and_auto_model(exported_text):
    model, directory = exported_text
    loaded = ReGenTextModel.from_pretrained(directory)
    assert loaded.config.llm_config.is_causal is False
    assert {module.is_causal for module in loaded.model.modules() if hasattr(module, "is_causal")} == {False}
    assert not any(isinstance(module, LoRALinear) for module in loaded.modules())
    assert not hasattr(loaded, "encoder") and not hasattr(loaded, "ddim") and not hasattr(loaded, "profile_tokenizer")
    assert {key.split(".")[0] for key in loaded.state_dict()} == {"model", "copy_gate", "frame_expand"}
    original, restored = model.state_dict(), loaded.state_dict()
    assert set(original) == set(restored) and all(torch.equal(original[key], restored[key]) for key in original)
    assert loaded.tokenizer is not None and loaded.tokenizer.padding_side == "left"
    assert json.loads((directory / "config.json").read_text())["auto_map"] == {
        "AutoConfig": "modeling_regen.ReGenTextConfig", "AutoModel": "modeling_regen.ReGenTextModel",
    }
    auto = AutoModel.from_pretrained(directory, trust_remote_code=True)
    assert type(auto).__name__ == "ReGenTextModel"
    assert torch.equal(auto(TEXT_ROWS, TEXT_MASK).output_ids, model(TEXT_ROWS, TEXT_MASK).output_ids)


def test_text_forward_contract(exported_text):
    model, _ = exported_text
    assert model.document_mask(TEXT_ROWS, TEXT_MASK).int().tolist() == TEXT_DOCUMENT
    out = model(TEXT_ROWS, TEXT_MASK, copy_thr=0.5)
    # Document coordinates, right-padded: the profile is neither input nor output, and
    # padding is never "copied".
    assert out.input_ids.tolist() == [[6, 7, 8, 1, 0], [11, 12, 13, 14, 1]]
    assert out.attention_mask.tolist() == [[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]
    assert out.profile_ids.tolist() == [[20, 7, 1, 0], [21, 9, 10, 1]]
    assert out.profile_attention_mask.tolist() == [[1, 1, 1, 0], [1, 1, 1, 1]]
    assert out.profile_latents is None
    assert not out.copy_mask[~out.attention_mask.bool()].any()
    assert out.copy_probabilities.shape == out.copy_mask.shape and out.copy_probabilities.dtype == torch.float32
    _assert_spans_rebuild_outputs(out)
    everything = model(TEXT_ROWS, TEXT_MASK, copy_thr=1.0)
    assert not everything.copy_mask.any() and all(len(edits) == 1 for edits in everything.edits)
    assert [edits[0][0].tolist() for edits in everything.edits] == [[6, 7, 8, 1], [11, 12, 13, 14, 1]]
    nothing = model(TEXT_ROWS, TEXT_MASK, copy_thr=0.0)
    assert torch.equal(nothing.output_ids, nothing.input_ids) and all(edits == [] for edits in nothing.edits)
    # The profile is context: changing it changes the document's states, left padding does not.
    hidden = model._backbone(TEXT_ROWS, TEXT_MASK)
    shifted = torch.cat([torch.zeros(2, 1, dtype=torch.long), TEXT_ROWS], dim=1)
    shifted_mask = torch.cat([torch.zeros(2, 1, dtype=torch.long), TEXT_MASK], dim=1)
    torch.testing.assert_close(model._backbone(shifted, shifted_mask)[:, 1:], hidden)
    other = TEXT_ROWS.clone()
    other[0, 2] = 21
    assert not torch.allclose(model._backbone(other, TEXT_MASK)[0, 5:], hidden[0, 5:])
    with pytest.raises(ValueError, match="closed by EOS"):
        model(torch.tensor([[20, 7, 6, 7, 8]]), torch.ones(1, 5, dtype=torch.long))
    with pytest.raises(ValueError, match="no document"):
        model(torch.tensor([[20, 7, 1]]), torch.ones(1, 3, dtype=torch.long))
    with pytest.raises(ValueError):
        model(TEXT_ROWS, TEXT_MASK, copy_thr=1.5)


def test_text_regenerate_with_given_profiles(exported_text):
    _, directory = exported_text
    model = ReGenTextModel.from_pretrained(directory).eval()
    docs = ["ann lee is at the meeting", "call john smith on monday"]
    profiles = ["given_name : ann ; last_name : lee", {"given_name": "john"}]
    assert model.tokenize_profiles(profiles) == [[19, 21, 6, 22, 20, 21, 7, 1], [19, 21, 8, 1]]
    out = model.regenerate(docs, profiles, copy_thr=0.5, batch_size=1)
    assert out.input_ids.shape[0] == 2 and len(out.texts) == 2 and len(out.edits) == 2
    assert out.input_ids[0][out.attention_mask[0].bool()].tolist()[-1] == model.config.eos_token_id
    assert out.profile_ids[1][out.profile_attention_mask[1].bool()].tolist() == [19, 21, 8, 1]
    assert out.profile_texts == ["given_name : ann ; last_name : lee", "given_name : john"]
    whole = model.regenerate(docs, profiles, copy_thr=0.5)
    assert torch.equal(out.copy_mask, whole.copy_mask) and out.texts == whole.texts
    with pytest.raises(ValueError):
        model.regenerate(docs, profiles[:1])
    with pytest.raises(ValueError):
        model.regenerate(docs, profiles, sample_profiles=True)
    with pytest.raises(ValueError):
        model.regenerate(docs)
    with pytest.raises(ValueError, match="required_fields"):
        model.regenerate(docs, profiles, required_fields=["email"])
    with pytest.raises(ValueError, match="separator token"):
        model.regenerate(docs[:1], ["given_name : ann <eos>"])


def test_text_regenerate_with_sampled_profiles(exported_text):
    _, directory = exported_text
    model = ReGenTextModel.from_pretrained(directory).eval()
    docs = ["ann lee is at the meeting", "call john smith on monday", "email phone call"]
    out = model.regenerate(docs, sample_profiles=True, generator=torch.Generator().manual_seed(0))
    again = model.regenerate(docs, sample_profiles=True, generator=torch.Generator().manual_seed(0))
    assert torch.equal(out.profile_ids, again.profile_ids) and out.texts == again.texts
    assert len(model.profile_pool) == 4 * 20 and model.profile_pool is model.profile_pool
    for row, flags in zip(out.profile_ids, out.profile_attention_mask):
        prefix = row[flags.bool()].tolist()
        assert prefix[-1] == 1 and 1 not in prefix[:-1] and prefix[0] in {EVEN_FIRST, ODD_FIRST}
    constrained = model.sample_profile_ids(6, required_fields=["last_name"], generator=torch.Generator().manual_seed(1))
    assert all(prefix[0] == EVEN_FIRST for prefix in constrained)
    constrained = model.sample_profile_ids(6, required_fields=["email"], generator=torch.Generator().manual_seed(1))
    assert all(prefix[0] == ODD_FIRST for prefix in constrained)
    with pytest.raises(ValueError, match="unknown profile fields"):
        model.sample_profile_ids(1, required_fields=["nickname"])
    with pytest.raises(RuntimeError, match="required fields"):
        model.sample_profile_ids(1, required_fields=["cvv"])
    unpooled = ReGenTextModel(tiny_text_config(None)).eval()
    with pytest.raises(ValueError, match="profile_pool_path"):
        unpooled.sample_profile_ids(1)
    missing = ReGenTextModel(tiny_text_config(directory / "no-such-pool")).eval()
    assert missing(TEXT_ROWS, TEXT_MASK).output_ids.shape[0] == 2
    with pytest.raises(FileNotFoundError, match="no-such-pool"):
        missing.sample_profile_ids(1)


# --------------------------------------------------------------------------
# Exporter pieces that run without the real checkpoints
# --------------------------------------------------------------------------


def test_layout_prior_fit_from_synthetic_pool(tmp_path):
    """The exporter's histogram fit over an Arrow pool in the training cache layout."""
    from src.edit_regen.data.contracts import TEN_M_PROFILE_KEYS

    fields = len(TEN_M_PROFILE_KEYS)
    write_synthetic_pool(tmp_path)
    fitted = hub_export.fit_layout_prior(tmp_path)
    assert fitted["rows"] == 100 and fitted["max_count"] == 5
    assert fitted["count_probs"].shape == (fields, 6) and torch.allclose(fitted["count_probs"].sum(1), torch.ones(fields))
    assert fitted["count_probs"][0, 1] == 1.0  # field 0 always present with one value token
    assert torch.allclose(fitted["count_probs"][5:].sum(1), torch.ones(fields - 5)) and fitted["count_probs"][5:, 0].eq(1).all()
    assert fitted["overhead_probs"].shape[0] == fields + 1 and torch.allclose(fitted["overhead_probs"].sum(1), torch.ones(fields + 1))
    limited = hub_export.fit_layout_prior(tmp_path, max_rows=30)
    assert limited["rows"] == 30


def test_inspect_pool_checks_the_manifests(tmp_path):
    write_synthetic_pool(tmp_path, splits=("train", "validation"), rows_per_split=10)
    root = json.loads((tmp_path / "manifest.json").read_text())
    root.update({"algorithm": "test", "profile_serialization": "plain-key-value-v2",
                 "qwen_repository": "Qwen/Qwen3-0.6B", "qwen_revision": "abc"})
    (tmp_path / "manifest.json").write_text(json.dumps(root))
    pool = hub_export.inspect_pool(tmp_path, qwen_repository="Qwen/Qwen3-0.6B", qwen_revision="abc")
    assert pool["path"] == str(tmp_path.resolve()) and pool["total_rows"] == 40
    assert pool["rows"] == {subset: {"train": 10, "validation": 10} for subset in hub_export.POOL_SUBSETS}
    with pytest.raises(ValueError, match="tokenized by"):
        hub_export.inspect_pool(tmp_path, qwen_repository="Qwen/Qwen3-0.6B", qwen_revision="other")


REAL_REGEN = Path(hub_export.DEFAULT_REGEN)
REAL_TEXT_REGEN = Path(hub_export.DEFAULT_TEXT_REGEN)
REAL_DDIM = Path(hub_export.DEFAULT_DDIM)
REAL_POOL = Path(hub_export.DEFAULT_POOL)


@pytest.mark.skipif(
    not (REAL_REGEN.is_file() and REAL_DDIM.is_file() and REAL_POOL.is_dir()),
    reason="the released ReGen and DDIM checkpoints and the 10M pool cache are not all on this host",
)
def test_export_parity_with_training_code(tmp_path):
    output = hub_export.export_latent(output=tmp_path / "ReGen", layout_rows=20_000, allow_vae_mismatch=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    report = hub_export.verify_export(output, device=device)
    assert report["gate_max_abs_diff"] <= 1e-2 and report["ddim_max_abs_diff"] <= 1e-3


@pytest.mark.skipif(
    not (REAL_TEXT_REGEN.is_file() and REAL_POOL.is_dir()),
    reason="the released ReGen-Text checkpoint and the 10M pool cache are not both on this host",
)
def test_text_export_parity_with_training_code(tmp_path):
    output = hub_export.export_text(output=tmp_path / "ReGen-Text")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    report = hub_export.verify_text_export(output, device=device)
    assert report["gate_max_abs_diff"] <= 1e-2 and report["pool_draws_checked"] == 12
    assert (output / "README.md").is_file() and not (output / "profile_tokenizer").exists()
