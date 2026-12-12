"""The standalone Hub model (`hub/modeling_regen.py`): self-containment, round trips, inference contracts."""

import ast
import json

import pytest
import torch
from safetensors.torch import save_file
from transformers import AutoModel, PreTrainedTokenizerFast

from src.edit_regen.hub import export as hub_export
from src.edit_regen.hub.modeling_regen import (
    LEFT_TO_RIGHT_OBJECTIVE,
    REPLACEMENT_OBJECTIVE,
    LoRALinear,
    ReGenConfig,
    ReGenModel,
    collapse_ctc,
    contiguous_spans,
    read_left_to_right,
)
from tests.hub.builders import (
    EVEN_FIRST,
    ODD_FIRST,
    TEXT_DOCUMENT,
    TEXT_MASK,
    TEXT_ROWS,
    VOCAB,
    save_tiny_document_tokenizer,
    tiny_config,
    tiny_llm_config,
)
from tests.support.paths import SRC_DIR

MODELING_FILE = SRC_DIR / "hub" / "modeling_regen.py"
# Only torch and transformers may be imported at module level; pyarrow is imported
# lazily when a ReGen model first samples pool profiles, safetensors when it loads
# an export of several checkpoints (transformers installs it).
HARD_IMPORTS = {"math", "collections", "dataclasses", "typing", "torch", "transformers", "__future__"}
LAZY_IMPORTS = {"pyarrow", "safetensors"}

DOCS = ["ann lee is at the meeting", "call john smith on monday"]


def _imported_modules(nodes):
    imported = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
            assert node.level == 0, "relative imports would break the single-file Hub layout"
    return imported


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


def _left_padded(rows, mask):
    """The same batch with one more column of left padding."""
    zeros = torch.zeros(rows.shape[0], 1, dtype=torch.long)
    return torch.cat([zeros, rows], dim=1), torch.cat([zeros, mask], dim=1)


def _prefixes(out):
    return [row[flags.bool()].tolist() for row, flags in zip(out.profile_ids, out.profile_attention_mask)]


def test_modeling_file_is_standalone():
    tree = ast.parse(MODELING_FILE.read_text())
    assert _imported_modules(tree.body) <= HARD_IMPORTS
    assert _imported_modules(ast.walk(tree)) <= HARD_IMPORTS | LAZY_IMPORTS


def test_span_helpers():
    assert contiguous_spans([False, True, True, False, True]) == [(1, 3), (4, 5)]
    assert collapse_ctc([5, 5, 0, 6, 0], 0) == [5, 6]
    # Left to right: repeats are tokens, and everything after the first PAD is unread.
    assert read_left_to_right([5, 5, 6, 0, 7, 0], 0) == [5, 5, 6]
    assert read_left_to_right([5, 6], 0) == [5, 6] and read_left_to_right([0, 5], 0) == []


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------


def test_config_defaults_and_round_trip():
    config = tiny_config(None)
    assert config.model_type == "regen" and config.lora_rank == 0 and config.lora_targets == ()
    assert config.profile_pool_subsets == hub_export.POOL_SUBSETS and config.profile_pool_path is None
    assert not any(key.startswith(("encoder", "ddim", "latent", "posterior", "projector")) for key in config.to_dict())
    assert ReGenConfig.from_dict(config.to_dict()).to_dict() == config.to_dict()


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        pytest.param(dict(slot_token_id=0, pad_token_id=0, profile_separator_id=0), "differ from PAD", id="separator-is-pad"),
        pytest.param(dict(lora_rank=4, lora_targets=()), "rank and targets", id="rank-without-targets"),
        pytest.param(dict(lora_rank=0, lora_targets=("q_proj",)), "rank and targets", id="targets-without-rank"),
        pytest.param(dict(attention_mode="sliding"), "attention_mode", id="unknown-attention-mode"),
        pytest.param(
            dict(replacement_objective="single-pass-expanded-ce-v0"), "replacement_objective", id="retired-objective"
        ),
    ],
)
def test_config_refuses_inconsistent_fields(fields, match):
    with pytest.raises(ValueError, match=match):
        ReGenConfig(llm_config=tiny_llm_config(), **fields)


def test_a_single_profile_prefix_is_required_without_profile_conditioning():
    with pytest.raises(ValueError, match="prefix_profiles must be 1"):
        tiny_config(None, profile_conditioned=False, prefix_profiles=2)


# --------------------------------------------------------------------------
# Round trip and forward contract
# --------------------------------------------------------------------------


def test_save_and_load_round_trips_the_weights_and_the_architecture(exported):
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


def test_auto_model_loads_the_remote_code_and_agrees_with_the_model(exported):
    model, directory = exported
    assert json.loads((directory / "config.json").read_text())["auto_map"] == {
        "AutoConfig": "modeling_regen.ReGenConfig", "AutoModel": "modeling_regen.ReGenModel",
    }  # fmt: skip
    auto = AutoModel.from_pretrained(directory, trust_remote_code=True)
    assert type(auto).__name__ == "ReGenModel"
    assert torch.equal(auto(TEXT_ROWS, TEXT_MASK).output_ids, model(TEXT_ROWS, TEXT_MASK).output_ids)


def test_forward_returns_document_coordinates_without_the_profile(exported):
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


def test_the_copy_threshold_extremes_edit_everything_or_nothing(exported):
    model, _ = exported
    everything = model(TEXT_ROWS, TEXT_MASK, copy_thr=1.0)
    assert not everything.copy_mask.any() and all(len(edits) == 1 for edits in everything.edits)
    assert [edits[0][0].tolist() for edits in everything.edits] == [[6, 7, 8, 1], [11, 12, 13, 14, 1]]
    nothing = model(TEXT_ROWS, TEXT_MASK, copy_thr=0.0)
    assert torch.equal(nothing.output_ids, nothing.input_ids) and all(edits == [] for edits in nothing.edits)
    with pytest.raises(ValueError):
        model(TEXT_ROWS, TEXT_MASK, copy_thr=1.5)


def test_the_profile_is_context_for_the_document_and_left_padding_is_not(exported):
    model, _ = exported
    hidden = model._backbone(TEXT_ROWS, TEXT_MASK)
    torch.testing.assert_close(model._backbone(*_left_padded(TEXT_ROWS, TEXT_MASK))[:, 1:], hidden)
    other = TEXT_ROWS.clone()
    other[0, 2] = 21
    assert not torch.allclose(model._backbone(other, TEXT_MASK)[0, 5:], hidden[0, 5:])


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        pytest.param([[20, 7, 6, 7, 8]], "closed by EOS", id="profile-without-eos"),
        pytest.param([[20, 7, 1]], "no document", id="profile-only"),
    ],
)
def test_forward_refuses_rows_without_a_closed_profile_and_a_document(exported, rows, match):
    model, _ = exported
    with pytest.raises(ValueError, match=match):
        model(torch.tensor(rows), torch.ones(1, len(rows[0]), dtype=torch.long))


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
    valid = TEXT_MASK.bool()
    torch.testing.assert_close(model._backbone(*_left_padded(TEXT_ROWS, TEXT_MASK))[:, 1:][valid], hidden[valid])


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


# --------------------------------------------------------------------------
# regenerate: unconditioned, given profiles, sampled profiles, several-profile prefix
# --------------------------------------------------------------------------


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
    regenerated = model.regenerate(DOCS, copy_thr=0.5)
    assert regenerated.profile_texts == ["", ""] and len(regenerated.texts) == 2
    assert regenerated.input_ids[1][regenerated.attention_mask[1].bool()].tolist() == model._tokenize_documents(DOCS)[1]
    for kwargs in ({"profiles": ["given_name : ann"] * 2}, {"sample_profiles": True}):
        with pytest.raises(ValueError, match="unconditioned"):
            model.regenerate(DOCS, **kwargs)


@pytest.fixture(scope="module")
def loaded(exported):
    """The exported tiny model loaded back from disk, as a user would."""
    return ReGenModel.from_pretrained(exported[1]).eval()


GIVEN_PROFILES = ["given_name : ann ; last_name : lee", {"given_name": "john"}]


def test_regenerate_tokenizes_and_echoes_the_given_profiles(loaded):
    assert loaded.tokenize_profiles(GIVEN_PROFILES) == [[19, 21, 6, 22, 20, 21, 7, 1], [19, 21, 8, 1]]
    out = loaded.regenerate(DOCS, GIVEN_PROFILES, copy_thr=0.5, batch_size=1)
    assert out.input_ids.shape[0] == 2 and len(out.texts) == 2 and len(out.edits) == 2
    assert out.input_ids[0][out.attention_mask[0].bool()].tolist()[-1] == loaded.config.eos_token_id
    assert out.profile_ids[1][out.profile_attention_mask[1].bool()].tolist() == [19, 21, 8, 1]
    assert out.profile_texts == ["given_name : ann ; last_name : lee", "given_name : john"]


def test_regenerate_gives_the_same_result_whatever_the_batch_size(loaded):
    batched = loaded.regenerate(DOCS, GIVEN_PROFILES, copy_thr=0.5, batch_size=1)
    whole = loaded.regenerate(DOCS, GIVEN_PROFILES, copy_thr=0.5)
    assert torch.equal(batched.copy_mask, whole.copy_mask) and batched.texts == whole.texts


@pytest.mark.parametrize(
    ("docs", "arguments", "match"),
    [
        pytest.param(DOCS, dict(profiles=GIVEN_PROFILES[:1]), None, id="fewer-profiles-than-documents"),
        pytest.param(DOCS, dict(profiles=GIVEN_PROFILES, sample_profiles=True), None, id="profiles-and-sampling"),
        pytest.param(DOCS, {}, None, id="neither-profiles-nor-sampling"),
        pytest.param(DOCS, dict(profiles=GIVEN_PROFILES, required_fields=["email"]), "required_fields", id="required-fields-with-profiles"),
        pytest.param(DOCS[:1], dict(profiles=["given_name : ann <eos>"]), "separator token", id="profile-contains-the-separator"),
    ],
)
def test_regenerate_refuses_inconsistent_profile_arguments(loaded, docs, arguments, match):
    with pytest.raises(ValueError, match=match):
        loaded.regenerate(docs, **arguments)


def test_sampled_profiles_are_reproducible_and_closed_by_one_eos(loaded):
    docs = [*DOCS, "email phone call"]
    out = loaded.regenerate(docs, sample_profiles=True, generator=torch.Generator().manual_seed(0))
    again = loaded.regenerate(docs, sample_profiles=True, generator=torch.Generator().manual_seed(0))
    assert torch.equal(out.profile_ids, again.profile_ids) and out.texts == again.texts
    assert len(loaded.profile_pool) == 4 * 20 and loaded.profile_pool is loaded.profile_pool
    for prefix in _prefixes(out):
        assert prefix[-1] == 1 and 1 not in prefix[:-1] and prefix[0] in {EVEN_FIRST, ODD_FIRST}


@pytest.mark.parametrize(
    ("required", "first"),
    [("last_name", EVEN_FIRST), ("email", ODD_FIRST)],
)
def test_required_fields_restrict_the_pool_draw(loaded, required, first):
    prefixes = loaded.sample_profile_ids(6, required_fields=[required], generator=torch.Generator().manual_seed(1))
    assert all(prefix[0] == first for prefix in prefixes)


def test_sampling_refuses_unknown_unstated_or_unavailable_fields(loaded, exported):
    _, directory = exported
    with pytest.raises(ValueError, match="unknown profile fields"):
        loaded.sample_profile_ids(1, required_fields=["nickname"])
    with pytest.raises(RuntimeError, match="required fields"):
        loaded.sample_profile_ids(1, required_fields=["cvv"])
    unpooled = ReGenModel(tiny_config(None)).eval()
    with pytest.raises(ValueError, match="profile_pool_path"):
        unpooled.sample_profile_ids(1)
    missing = ReGenModel(tiny_config(directory / "no-such-pool")).eval()
    # The pool is read lazily: a model with a dead pool path still runs given profiles.
    assert missing(TEXT_ROWS, TEXT_MASK).output_ids.shape[0] == 2
    with pytest.raises(FileNotFoundError, match="no-such-pool"):
        missing.sample_profile_ids(1)


@pytest.fixture
def three_profile_model(exported, tmp_path):
    pooled, _ = exported
    save_tiny_document_tokenizer(tmp_path)
    model = ReGenModel(tiny_config(pooled.config.profile_pool_path, prefix_profiles=3)).eval()
    model.tokenizer = PreTrainedTokenizerFast.from_pretrained(tmp_path, padding_side="left")
    return model


def test_a_several_profile_prefix_is_one_line_per_person(three_profile_model):
    model = three_profile_model
    assert ReGenConfig.from_dict(model.config.to_dict()).prefix_profiles == 3
    people = ["given_name : ann", {"given_name": "john"}, "last_name : lee"]
    joined = model.tokenizer("given_name : ann\ngiven_name:john\nlast_name : lee", add_special_tokens=False)["input_ids"]
    assert model.tokenize_profiles([people]) == [[*joined, 1]] == [[19, 21, 6, 19, 21, 8, 20, 21, 7, 1]]
    with pytest.raises(ValueError, match="reads 3"):
        model.tokenize_profiles(["given_name : ann"])
    with pytest.raises(ValueError, match="newline"):
        model.tokenize_profiles([["given_name : ann\nlast_name : lee", "a", "b"]])
    with pytest.raises(ValueError, match="1 to 3"):
        model.regenerate(DOCS[:1], [["a", "b", "c", "a"]])


def test_given_profiles_come_first_and_pool_profiles_fill_the_remaining_lines(three_profile_model):
    model = three_profile_model
    given = ["given_name : ann", ["given_name : john", "last_name : lee"]]
    out = model.regenerate(DOCS, given, generator=torch.Generator().manual_seed(0))
    again = model.regenerate(DOCS, given, generator=torch.Generator().manual_seed(0))
    assert torch.equal(out.profile_ids, again.profile_ids)
    for prefix, stated, pooled_lines in zip(_prefixes(out), ([19, 21, 6], [19, 21, 8, 20, 21, 7]), (2, 1)):
        tail = prefix[len(stated) : -1]
        assert prefix[: len(stated)] == stated and prefix[-1] == 1 and 1 not in prefix[:-1]
        assert sum(token in {EVEN_FIRST, ODD_FIRST} for token in tail) == pooled_lines and tail[0] in {EVEN_FIRST, ODD_FIRST}


def test_sampled_prefixes_hold_the_configured_number_of_pool_profiles(three_profile_model):
    sampled = three_profile_model.regenerate(DOCS, sample_profiles=True, generator=torch.Generator().manual_seed(0))
    for prefix in _prefixes(sampled):
        assert sum(token in {EVEN_FIRST, ODD_FIRST} for token in prefix) == 3 and prefix[-1] == 1


# --------------------------------------------------------------------------
# Several checkpoints over one frozen base
# --------------------------------------------------------------------------


def _is_trained_key(key):
    return key.endswith(("lora_A", "lora_B")) or not key.startswith("model.")


@pytest.fixture(scope="module")
def checkpoint_export(tmp_path_factory):
    """Two LoRA runs sharing a frozen decoder, exported as `checkpoints/*.safetensors` over a base."""
    torch.manual_seed(1)
    root = tmp_path_factory.mktemp("several_checkpoints")
    adapters = dict(lora_rank=2, lora_alpha=4.0, lora_targets=("q_proj", "k_proj", "v_proj", "o_proj"))
    config = ReGenConfig(**{**tiny_config(None).to_dict(), **adapters})
    runs = []
    for _ in range(2):
        model = ReGenModel(config).eval()
        if runs:  # same frozen decoder, different training
            trained = {key: value for key, value in model.state_dict().items() if _is_trained_key(key)}
            model.load_state_dict({**runs[0].state_dict(), **trained})
        for key, parameter in model.named_parameters():
            if key.endswith("lora_B"):
                torch.nn.init.normal_(parameter, std=0.5)
        runs.append(model)

    base = root / "base"
    base.mkdir()
    frozen = {key: value for key, value in runs[0].state_dict().items() if not _is_trained_key(key)}
    save_file({**frozen, "lm_head.weight": frozen["model.embed_tokens.weight"].clone()}, str(base / "model.safetensors"))
    export = root / "export"
    (export / "checkpoints").mkdir(parents=True)
    for name, model in zip(("checkpoint-1", "checkpoint-2"), runs):
        trained = {key: value.contiguous() for key, value in model.state_dict().items() if _is_trained_key(key)}
        save_file(trained, str(export / "checkpoints" / f"{name}.safetensors"))
    layout = ReGenConfig(**{**config.to_dict(), "checkpoints": ("checkpoint-1", "checkpoint-2"), "base_model": str(base)})
    layout.save_pretrained(export)
    save_tiny_document_tokenizer(export)
    return config, layout, runs, frozen, export


def _copy_probabilities(model):
    return model(TEXT_ROWS, TEXT_MASK).copy_probabilities


def test_checkpoint_layout_loads_trained_tensors_over_the_base(checkpoint_export):
    """An export of several checkpoints: no merged weights, each one loadable and swappable."""
    _, layout, runs, _, export = checkpoint_export
    assert layout.default_checkpoint == "checkpoint-2"
    assert not (export / "model.safetensors").exists()

    loaded = ReGenModel.from_pretrained(export, checkpoint="checkpoint-1")
    assert loaded.checkpoint == "checkpoint-1" and loaded.tokenizer is not None
    assert not any(tensor.is_meta for tensor in [*loaded.parameters(), *loaded.buffers()])
    assert torch.equal(_copy_probabilities(loaded), _copy_probabilities(runs[0]))
    loaded.load_checkpoint("checkpoint-2")
    assert loaded.checkpoint == "checkpoint-2"
    assert torch.equal(_copy_probabilities(loaded), _copy_probabilities(runs[1]))
    assert ReGenModel.from_pretrained(export).checkpoint == "checkpoint-2"


def test_checkpoint_layout_refuses_unknown_checkpoints_and_a_missing_base(checkpoint_export):
    config, layout, _, _, export = checkpoint_export
    loaded = ReGenModel.from_pretrained(export, checkpoint="checkpoint-1")
    with pytest.raises(ValueError, match="unknown checkpoint"):
        loaded.load_checkpoint("checkpoint-3")
    with pytest.raises(ValueError, match="not one of"):
        ReGenConfig(**{**layout.to_dict(), "default_checkpoint": "checkpoint-9"})
    with pytest.raises(ValueError, match="base_model"):
        ReGenConfig(**{**config.to_dict(), "checkpoints": ("checkpoint-1",)})


def test_a_base_decoder_sharded_behind_an_index_loads_the_same(checkpoint_export, tmp_path):
    """A stock decoder sharded behind an index, as Qwen3-4B ships."""
    _, layout, runs, frozen, export = checkpoint_export
    sharded = tmp_path / "sharded"
    sharded.mkdir()
    names = sorted(frozen)
    shards = {"model-00001-of-00002.safetensors": names[::2], "model-00002-of-00002.safetensors": names[1::2]}
    for shard, keys in shards.items():
        save_file({key: frozen[key] for key in keys}, str(sharded / shard))
    weight_map = {key: shard for shard, keys in shards.items() for key in keys}
    (sharded / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    # A copy of the export, so the shared module-scoped one keeps its dense base.
    copy = tmp_path / "export"
    copy.mkdir()
    (copy / "checkpoints").mkdir()
    for path in (export / "checkpoints").iterdir():
        (copy / "checkpoints" / path.name).write_bytes(path.read_bytes())
    save_tiny_document_tokenizer(copy)
    ReGenConfig(**{**layout.to_dict(), "base_model": str(sharded)}).save_pretrained(copy)
    from_shards = ReGenModel.from_pretrained(copy, checkpoint="checkpoint-1")
    assert torch.equal(_copy_probabilities(from_shards), _copy_probabilities(runs[0]))
