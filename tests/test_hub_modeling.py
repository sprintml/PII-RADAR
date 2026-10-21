"""The standalone Hub model: self-containment, round trips, and the inference contracts."""

import ast
import json
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoModel, PreTrainedTokenizerFast, Qwen3Config

from src.edit_regen.hub import export as hub_export
from src.edit_regen.hub import releases
from src.edit_regen.hub.modeling_regen import (
    LEFT_TO_RIGHT_OBJECTIVE,
    PROFILE_FIELDS,
    REPLACEMENT_OBJECTIVE,
    LoRALinear,
    ReGenConfig,
    ReGenModel,
    collapse_ctc,
    contiguous_spans,
    read_left_to_right,
)

MODELING_FILE = Path("src/edit_regen/hub/modeling_regen.py")
VOCAB = {"<pad>": 0, "<eos>": 1, "<unk>": 2, "[PAD]": 3, "[CLS]": 4, "[SEP]": 5}
VOCAB.update({word: 6 + index for index, word in enumerate(
    "ann lee john smith email phone call at the meeting is on monday given_name last_name : ; a b c".split()
)})
# Only torch and transformers may be imported at module level; pyarrow is imported
# lazily when a ReGen model first samples pool profiles, safetensors when it loads
# an export of several checkpoints (transformers installs it).
HARD_IMPORTS = {"math", "collections", "dataclasses", "typing", "torch", "transformers", "__future__"}
LAZY_IMPORTS = {"pyarrow", "safetensors"}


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


def tiny_config(pool_root, **fields):
    return ReGenConfig(
        llm_config=tiny_llm_config(), upsample_factor=2, slot_token_id=0, pad_token_id=0, eos_token_id=1,
        profile_separator_id=1, profile_pool_path=None if pool_root is None else str(pool_root),
        profile_pool_splits=("train", "validation"), **fields,
    )


def save_tiny_document_tokenizer(directory: Path, vocab: dict[str, int] = VOCAB) -> None:
    document = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    document.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=document, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    ).save_pretrained(directory)


# Field sets of the synthetic pool's two row kinds (indices into PROFILE_FIELDS): even rows
# state region/sex/given_name/last_name and start with the "given_name" token (19), odd rows
# state region/given_name/email and start with the "last_name" token (20).
EVEN_FIELDS, ODD_FIELDS = [0, 1, 2, 3], [0, 2, 4]
EVEN_FIRST, ODD_FIRST = 19, 20


def write_synthetic_pool(root: Path, *, splits=("train",), rows_per_split: int = 50) -> None:
    """An Arrow pool in the training cache layout, with tiny-vocab EOS-closed profile ids."""
    import pyarrow as pa

    from src.edit_regen.data.contracts import PROFILE_TOKEN_ROLE_KEY, PROFILE_TOKEN_ROLE_VALUE, TEN_M_PROFILE_KEYS
    from src.edit_regen.data.profiles.pool import pool_arrow_schema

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
                    }
                )
            table = pa.Table.from_pylist(rows, schema=pool_arrow_schema())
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
    pool = tmp_path_factory.mktemp("pool_tiny")
    write_synthetic_pool(pool, splits=("train", "validation"), rows_per_split=20)
    directory = tmp_path_factory.mktemp("regen_tiny")
    model = ReGenModel(tiny_config(pool)).eval()
    ReGenConfig.register_for_auto_class()
    ReGenModel.register_for_auto_class("AutoModel")
    model.save_pretrained(directory, safe_serialization=True)
    save_tiny_document_tokenizer(directory)
    return model, directory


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


def test_span_helpers():
    assert contiguous_spans([False, True, True, False, True]) == [(1, 3), (4, 5)]
    assert collapse_ctc([5, 5, 0, 6, 0], 0) == [5, 6]
    # Left to right: repeats are tokens, and everything after the first PAD is unread.
    assert read_left_to_right([5, 5, 6, 0, 7, 0], 0) == [5, 5, 6]
    assert read_left_to_right([5, 6], 0) == [5, 6] and read_left_to_right([0, 5], 0) == []


# --------------------------------------------------------------------------
# ReGen (text-conditioned)
# --------------------------------------------------------------------------

# Row 0: profile [20, 7] + EOS, document [6, 7, 8] + EOS, two columns of left padding.
# Row 1: profile [21, 9, 10] + EOS, document [11, 12, 13, 14] + EOS.
TEXT_ROWS = torch.tensor([[0, 0, 20, 7, 1, 6, 7, 8, 1], [21, 9, 10, 1, 11, 12, 13, 14, 1]])
TEXT_MASK = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1, 1]])
TEXT_DOCUMENT = [[0, 0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 1, 1, 1, 1, 1]]


def test_config_defaults_and_refusals(tmp_path):
    config = tiny_config(None)
    assert config.model_type == "regen" and config.lora_rank == 0 and config.lora_targets == ()
    assert config.profile_pool_subsets == hub_export.POOL_SUBSETS and config.profile_pool_path is None
    assert not any(key.startswith(("encoder", "ddim", "latent", "posterior", "projector")) for key in config.to_dict())
    assert ReGenConfig.from_dict(config.to_dict()).to_dict() == config.to_dict()
    with pytest.raises(ValueError, match="differ from PAD"):
        ReGenConfig(llm_config=tiny_llm_config(), slot_token_id=0, pad_token_id=0, profile_separator_id=0)
    with pytest.raises(ValueError, match="rank and targets"):
        ReGenConfig(llm_config=tiny_llm_config(), lora_rank=4, lora_targets=())
    with pytest.raises(ValueError, match="rank and targets"):
        ReGenConfig(llm_config=tiny_llm_config(), lora_rank=0, lora_targets=("q_proj",))
    with pytest.raises(ValueError, match="attention_mode"):
        ReGenConfig(llm_config=tiny_llm_config(), attention_mode="sliding")
    with pytest.raises(ValueError, match="replacement_objective"):
        ReGenConfig(llm_config=tiny_llm_config(), replacement_objective="single-pass-expanded-ce-v0")


def test_round_trip_and_auto_model(exported):
    model, directory = exported
    loaded = ReGenModel.from_pretrained(directory)
    assert loaded.config.llm_config.is_causal is False
    assert {module.is_causal for module in loaded.model.modules() if hasattr(module, "is_causal")} == {False}
    assert not any(isinstance(module, LoRALinear) for module in loaded.modules())
    assert not hasattr(loaded, "encoder") and not hasattr(loaded, "ddim") and not hasattr(loaded, "profile_tokenizer")
    assert {key.split(".")[0] for key in loaded.state_dict()} == {"model", "copy_gate", "frame_expand"}
    original, restored = model.state_dict(), loaded.state_dict()
    assert set(original) == set(restored) and all(torch.equal(original[key], restored[key]) for key in original)
    assert loaded.tokenizer is not None and loaded.tokenizer.padding_side == "left"
    assert json.loads((directory / "config.json").read_text())["auto_map"] == {
        "AutoConfig": "modeling_regen.ReGenConfig", "AutoModel": "modeling_regen.ReGenModel",
    }
    auto = AutoModel.from_pretrained(directory, trust_remote_code=True)
    assert type(auto).__name__ == "ReGenModel"
    assert torch.equal(auto(TEXT_ROWS, TEXT_MASK).output_ids, model(TEXT_ROWS, TEXT_MASK).output_ids)


def test_forward_contract(exported):
    model, _ = exported
    assert model.document_mask(TEXT_ROWS, TEXT_MASK).int().tolist() == TEXT_DOCUMENT
    out = model(TEXT_ROWS, TEXT_MASK, copy_thr=0.5)
    # Document coordinates, right-padded: the profile is neither input nor output, and
    # padding is never "copied".
    assert out.input_ids.tolist() == [[6, 7, 8, 1, 0], [11, 12, 13, 14, 1]]
    assert out.attention_mask.tolist() == [[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]
    assert out.profile_ids.tolist() == [[20, 7, 1, 0], [21, 9, 10, 1]]
    assert out.profile_attention_mask.tolist() == [[1, 1, 1, 0], [1, 1, 1, 1]]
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


def test_causal_attention_reads_only_what_precedes():
    torch.manual_seed(0)
    model = ReGenModel(tiny_config(None, attention_mode="causal")).eval()
    assert model.config.llm_config.is_causal is True
    assert {module.is_causal for module in model.model.modules() if hasattr(module, "is_causal")} == {True}
    assert ReGenConfig.from_dict(model.config.to_dict()).llm_config.is_causal is True
    hidden = model._backbone(TEXT_ROWS, TEXT_MASK)
    later = TEXT_ROWS.clone()
    later[:, -2] = 22
    changed = model._backbone(later, TEXT_MASK)
    earlier = TEXT_MASK.bool().clone()
    earlier[:, -2:] = False
    torch.testing.assert_close(changed[earlier], hidden[earlier])
    assert not torch.allclose(changed[:, -2:], hidden[:, -2:])
    # Left padding stays invisible to the real tokens.
    shifted = torch.cat([torch.zeros(2, 1, dtype=torch.long), TEXT_ROWS], dim=1)
    shifted_mask = torch.cat([torch.zeros(2, 1, dtype=torch.long), TEXT_MASK], dim=1)
    valid = TEXT_MASK.bool()
    torch.testing.assert_close(model._backbone(shifted, shifted_mask)[:, 1:][valid], hidden[valid])


def test_left_to_right_export_reads_each_span_up_to_its_first_pad():
    """Every document token edited, every frame's argmax forced to the cycle 9, 9, PAD, 7."""

    def cycle(frames):
        ids = torch.tensor([9, 9, 0, 7]).repeat(frames.shape[0] // 4 + 1)[: frames.shape[0]]
        return torch.nn.functional.one_hot(ids, len(VOCAB)).float()

    replacements = {}
    for objective in (REPLACEMENT_OBJECTIVE, LEFT_TO_RIGHT_OBJECTIVE):
        model = ReGenModel(tiny_config(None, replacement_objective=objective)).eval()
        model._lm_logits = cycle
        out = model(TEXT_ROWS, TEXT_MASK, copy_thr=1.0)
        replacements[objective] = [edits[0][1].tolist() for edits in out.edits]
    # Row 0's span has 4 tokens (8 frames), row 1's has 5 (10 frames, continuing the cycle).
    assert replacements[LEFT_TO_RIGHT_OBJECTIVE] == [[9, 9], [9, 9]]
    assert replacements[REPLACEMENT_OBJECTIVE] == [[9, 7, 9, 7], [9, 7, 9, 7, 9]]


def test_unconditioned_export_reads_the_document_alone(tmp_path):
    torch.manual_seed(0)
    ReGenModel(tiny_config(None, profile_conditioned=False)).save_pretrained(tmp_path)
    save_tiny_document_tokenizer(tmp_path)
    model = ReGenModel.from_pretrained(tmp_path).eval()
    assert model.config.profile_conditioned is False
    rows = torch.tensor([[0, 6, 7, 8, 1], [11, 12, 13, 14, 1]])
    mask = torch.tensor([[0, 1, 1, 1, 1], [1, 1, 1, 1, 1]])
    assert torch.equal(model.document_mask(rows, mask), mask.bool())
    out = model(rows, mask, copy_thr=0.5)
    assert out.input_ids.tolist() == [[6, 7, 8, 1, 0], [11, 12, 13, 14, 1]]
    assert tuple(out.profile_ids.shape) == (2, 0)
    _assert_spans_rebuild_outputs(out)
    docs = ["ann lee is at the meeting", "call john smith on monday"]
    regenerated = model.regenerate(docs, copy_thr=0.5)
    assert regenerated.profile_texts == ["", ""] and len(regenerated.texts) == 2
    assert regenerated.input_ids[1][regenerated.attention_mask[1].bool()].tolist() == model._tokenize_documents(docs)[1]
    for kwargs in ({"profiles": ["given_name : ann"] * 2}, {"sample_profiles": True}):
        with pytest.raises(ValueError, match="unconditioned"):
            model.regenerate(docs, **kwargs)


def test_regenerate_with_given_profiles(exported):
    _, directory = exported
    model = ReGenModel.from_pretrained(directory).eval()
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


def test_regenerate_with_sampled_profiles(exported):
    _, directory = exported
    model = ReGenModel.from_pretrained(directory).eval()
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
    unpooled = ReGenModel(tiny_config(None)).eval()
    with pytest.raises(ValueError, match="profile_pool_path"):
        unpooled.sample_profile_ids(1)
    missing = ReGenModel(tiny_config(directory / "no-such-pool")).eval()
    assert missing(TEXT_ROWS, TEXT_MASK).output_ids.shape[0] == 2
    with pytest.raises(FileNotFoundError, match="no-such-pool"):
        missing.sample_profile_ids(1)


def test_a_several_profile_prefix_is_one_line_per_person(exported, tmp_path):
    pooled, _ = exported
    save_tiny_document_tokenizer(tmp_path)
    model = ReGenModel(tiny_config(pooled.config.profile_pool_path, prefix_profiles=3)).eval()
    model.tokenizer = PreTrainedTokenizerFast.from_pretrained(tmp_path, padding_side="left")
    assert ReGenConfig.from_dict(model.config.to_dict()).prefix_profiles == 3
    hub_export._check_modeling_constants()
    people = ["given_name : ann", {"given_name": "john"}, "last_name : lee"]
    joined = model.tokenizer("given_name : ann\ngiven_name:john\nlast_name : lee", add_special_tokens=False)["input_ids"]
    assert model.tokenize_profiles([people]) == [[*joined, 1]] == [[19, 21, 6, 19, 21, 8, 20, 21, 7, 1]]
    with pytest.raises(ValueError, match="reads 3"):
        model.tokenize_profiles(["given_name : ann"])
    with pytest.raises(ValueError, match="newline"):
        model.tokenize_profiles([["given_name : ann\nlast_name : lee", "a", "b"]])

    # Given profiles come first, in order; the lines left over are pool profiles.
    docs = ["ann lee is at the meeting", "call john smith on monday"]
    given = ["given_name : ann", ["given_name : john", "last_name : lee"]]
    out = model.regenerate(docs, given, generator=torch.Generator().manual_seed(0))
    again = model.regenerate(docs, given, generator=torch.Generator().manual_seed(0))
    assert torch.equal(out.profile_ids, again.profile_ids)
    prefixes = [row[flags.bool()].tolist() for row, flags in zip(out.profile_ids, out.profile_attention_mask)]
    for prefix, stated, pooled_lines in zip(prefixes, ([19, 21, 6], [19, 21, 8, 20, 21, 7]), (2, 1)):
        tail = prefix[len(stated) : -1]
        assert prefix[: len(stated)] == stated and prefix[-1] == 1 and 1 not in prefix[:-1]
        assert sum(token in {EVEN_FIRST, ODD_FIRST} for token in tail) == pooled_lines and tail[0] in {EVEN_FIRST, ODD_FIRST}
    sampled = model.regenerate(docs, sample_profiles=True, generator=torch.Generator().manual_seed(0))
    for row, flags in zip(sampled.profile_ids, sampled.profile_attention_mask):
        prefix = row[flags.bool()].tolist()
        assert sum(token in {EVEN_FIRST, ODD_FIRST} for token in prefix) == 3 and prefix[-1] == 1
    with pytest.raises(ValueError, match="1 to 3"):
        model.regenerate(docs[:1], [["a", "b", "c", "a"]])
    with pytest.raises(ValueError, match="prefix_profiles must be 1"):
        tiny_config(None, profile_conditioned=False, prefix_profiles=2)


# --------------------------------------------------------------------------
# Exporter pieces that run without the real checkpoints
# --------------------------------------------------------------------------


def test_inspect_pool_checks_the_manifests(tmp_path):
    pool_root = tmp_path / "pool"
    write_synthetic_pool(pool_root, splits=("train", "validation"), rows_per_split=10)
    # The pool's tokenizer, a byte-identical copy under another name (Qwen3-4B's
    # tokenizer is Qwen3-0.6B's), and a different one.
    pooled, same, other = tmp_path / "pooled", tmp_path / "same", tmp_path / "other"
    save_tiny_document_tokenizer(pooled)
    save_tiny_document_tokenizer(same)
    save_tiny_document_tokenizer(other, {**VOCAB, "extra": len(VOCAB)})
    root = json.loads((pool_root / "manifest.json").read_text())
    root.update({"algorithm": "test", "profile_serialization": "plain-key-value-v2",
                 "qwen_repository": str(pooled), "qwen_revision": None})
    (pool_root / "manifest.json").write_text(json.dumps(root))
    pool = hub_export.inspect_pool(pool_root, profile_fields=PROFILE_FIELDS, qwen_repository=str(pooled), qwen_revision=None)
    assert pool["path"] == str(pool_root.resolve()) and pool["total_rows"] == 40
    assert pool["rows"] == {subset: {"train": 10, "validation": 10} for subset in hub_export.POOL_SUBSETS}
    shared = hub_export.inspect_pool(pool_root, profile_fields=PROFILE_FIELDS, qwen_repository=str(same), qwen_revision=None)
    assert shared["qwen"] == {"repository": str(pooled), "revision": None}
    for decoder in (other, tmp_path / "missing"):
        with pytest.raises(ValueError, match="tokenized by"):
            hub_export.inspect_pool(pool_root, profile_fields=PROFILE_FIELDS, qwen_repository=str(decoder), qwen_revision=None)
    # A model reading more fields than the pool states (benchmaxx's six) samples from it;
    # one whose vocabulary the pool's does not open does not.
    extended = hub_export.inspect_pool(
        pool_root, profile_fields=(*PROFILE_FIELDS, "username", "url"), qwen_repository=str(pooled), qwen_revision=None
    )
    assert extended["profile_keys"] == list(PROFILE_FIELDS)
    with pytest.raises(ValueError, match="does not open"):
        hub_export.inspect_pool(
            pool_root, profile_fields=PROFILE_FIELDS[1:], qwen_repository=str(pooled), qwen_revision=None
        )


def test_profile_fields_follow_the_run_mixture(tmp_path):
    from src.edit_regen.data.contracts import BENCHMAXX_PROFILE_KEYS, TEN_M_PROFILE_KEYS

    run = tmp_path / "run"
    run.mkdir()
    assert hub_export.profile_fields_of(run / "model.pth") == TEN_M_PROFILE_KEYS
    (run / "resolved_config.yaml").write_text("data:\n  name: x\n")
    assert hub_export.profile_fields_of(run / "model.pth") == TEN_M_PROFILE_KEYS
    (run / "resolved_config.yaml").write_text("data:\n  mixture: benchmaxx\n")
    assert hub_export.profile_fields_of(run / "model.pth") == BENCHMAXX_PROFILE_KEYS


RELEASED = releases.resolve()
REAL_POOL = Path(RELEASED.pool)


@pytest.mark.skipif(
    not (RELEASED.checkpoint.is_file() and (REAL_POOL / "manifest.json").is_file()),
    reason="the released ReGen checkpoint and the 10M pool cache are not both on this host",
)
def test_export_parity_with_training_code(tmp_path):
    output = hub_export.export_regen(RELEASED, output=tmp_path / "ReGen")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    report = hub_export.verify_export(output, regen_path=RELEASED.checkpoint, device=device)
    assert report["gate_max_abs_diff"] <= 1e-2 and report["pool_draws_checked"] == 12
    assert (output / "README.md").is_file()


def test_checkpoint_layout_loads_trained_tensors_over_the_base(tmp_path):
    """An export of several checkpoints: no merged weights, each one loadable and swappable."""
    from safetensors.torch import save_file

    torch.manual_seed(1)
    adapters = dict(lora_rank=2, lora_alpha=4.0, lora_targets=("q_proj", "k_proj", "v_proj", "o_proj"))
    config = ReGenConfig(**{**tiny_config(None).to_dict(), **adapters})
    trained_key = lambda key: key.endswith(("lora_A", "lora_B")) or not key.startswith("model.")  # noqa: E731
    runs = []
    for step in range(2):
        model = ReGenModel(config).eval()
        if runs:  # same frozen decoder, different training
            model.load_state_dict({**runs[0].state_dict(), **{
                key: value for key, value in model.state_dict().items() if trained_key(key)
            }})
        for key, parameter in model.named_parameters():
            if key.endswith("lora_B"):
                torch.nn.init.normal_(parameter, std=0.5)
        runs.append(model)

    base = tmp_path / "base"
    base.mkdir()
    frozen = {key: value for key, value in runs[0].state_dict().items() if not trained_key(key)}
    save_file({**frozen, "lm_head.weight": frozen["model.embed_tokens.weight"].clone()}, str(base / "model.safetensors"))
    export = tmp_path / "export"
    (export / "checkpoints").mkdir(parents=True)
    for name, model in zip(("checkpoint-1", "checkpoint-2"), runs):
        save_file({key: value.contiguous() for key, value in model.state_dict().items() if trained_key(key)},
                  str(export / "checkpoints" / f"{name}.safetensors"))
    layout = ReGenConfig(**{**config.to_dict(), "checkpoints": ("checkpoint-1", "checkpoint-2"), "base_model": str(base)})
    assert layout.default_checkpoint == "checkpoint-2"
    layout.save_pretrained(export)
    save_tiny_document_tokenizer(export)
    assert not (export / "model.safetensors").exists()

    loaded = ReGenModel.from_pretrained(export, checkpoint="checkpoint-1")
    assert loaded.checkpoint == "checkpoint-1" and loaded.tokenizer is not None
    assert not any(tensor.is_meta for tensor in [*loaded.parameters(), *loaded.buffers()])
    assert torch.equal(loaded(TEXT_ROWS, TEXT_MASK).copy_probabilities, runs[0](TEXT_ROWS, TEXT_MASK).copy_probabilities)
    loaded.load_checkpoint("checkpoint-2")
    assert loaded.checkpoint == "checkpoint-2"
    assert torch.equal(loaded(TEXT_ROWS, TEXT_MASK).copy_probabilities, runs[1](TEXT_ROWS, TEXT_MASK).copy_probabilities)
    assert ReGenModel.from_pretrained(export).checkpoint == "checkpoint-2"
    with pytest.raises(ValueError, match="unknown checkpoint"):
        loaded.load_checkpoint("checkpoint-3")
    with pytest.raises(ValueError, match="not one of"):
        ReGenConfig(**{**layout.to_dict(), "default_checkpoint": "checkpoint-9"})
    with pytest.raises(ValueError, match="base_model"):
        ReGenConfig(**{**config.to_dict(), "checkpoints": ("checkpoint-1",)})

    # A stock decoder sharded behind an index, as Qwen3-4B ships, loads the same.
    sharded = tmp_path / "sharded"
    sharded.mkdir()
    names = sorted(frozen)
    shards = {"model-00001-of-00002.safetensors": names[::2], "model-00002-of-00002.safetensors": names[1::2]}
    for shard, keys in shards.items():
        save_file({key: frozen[key] for key in keys}, str(sharded / shard))
    weight_map = {key: shard for shard, keys in shards.items() for key in keys}
    (sharded / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    ReGenConfig(**{**layout.to_dict(), "base_model": str(sharded)}).save_pretrained(export)
    from_shards = ReGenModel.from_pretrained(export, checkpoint="checkpoint-1")
    assert torch.equal(from_shards(TEXT_ROWS, TEXT_MASK).copy_probabilities, runs[0](TEXT_ROWS, TEXT_MASK).copy_probabilities)
