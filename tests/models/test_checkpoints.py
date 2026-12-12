"""The model checkpoint file: one filename, strict keys, and what each ReGen refuses to restore."""

import pytest
import torch

from src.edit_regen import models
from src.edit_regen.models.checkpoints import load_model_checkpoint, save_model_checkpoint
from tests.support.regen import (
    FULL_DECODER_HEADS,
    document_batch,
    model_inputs,
    non_conditioned_model,
    text_batch,
    text_profile_model,
)


class OneWeight(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))


def assert_same_backbone_states(source, target, inputs):
    source.eval(), target.eval()
    with torch.no_grad():
        torch.testing.assert_close(
            source.forward_backbone(**inputs), target.forward_backbone(**inputs)
        )


def assert_saves_only_trained_tensors(saved):
    assert len(saved["metadata"]["state_dict_sha256"]) == 64
    assert all(
        name.startswith(("copy_gate.", "frame_expand.")) or name.endswith((".lora_A", ".lora_B"))
        for name in saved["state_dict"]
    )


def test_model_checkpoint_uses_one_filename_and_requires_matching_keys(tmp_path):
    model = OneWeight()
    checkpoint = models.save_model_checkpoint(model, tmp_path)
    assert checkpoint == tmp_path / "model.pth"
    assert models.resolve_model_checkpoint(tmp_path) == checkpoint
    assert models.load_model_checkpoint(model, tmp_path) == checkpoint

    old_name = tmp_path / "regen_state.pt"
    torch.save(model.state_dict(), old_name)
    with pytest.raises(ValueError, match="model.pth"):
        models.load_model_checkpoint(model, old_name)

    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    torch.save({"unrelated": torch.ones(1)}, bad_dir / "model.pth")
    with pytest.raises(ValueError, match="No checkpoint keys"):
        models.load_model_checkpoint(model, bad_dir)


def test_non_conditioned_checkpoint_round_trips_and_never_crosses_the_conditioned_one(tmp_path):
    torch.manual_seed(4)
    source = non_conditioned_model()
    metadata = source.checkpoint_metadata()
    assert metadata["checkpoint_type"] == "non_conditioned_regen"
    assert metadata["format_version"] == 1
    assert not any(key.startswith(("encoder", "projector", "posterior")) for key in metadata)
    assert "conditioning" not in metadata
    checkpoint = save_model_checkpoint(source, tmp_path / "naive")
    assert_saves_only_trained_tensors(torch.load(checkpoint, map_location="cpu", weights_only=True))

    torch.manual_seed(4)
    target = non_conditioned_model()
    load_model_checkpoint(target, checkpoint)
    assert_same_backbone_states(source, target, model_inputs(document_batch()))

    # The text-conditioned model refuses the naive checkpoint, and the naive
    # model refuses a text-conditioned one, before any weight is touched.
    with pytest.raises(ValueError, match="restores only text_profile_conditioned_regen"):
        load_model_checkpoint(text_profile_model(), checkpoint)
    text_checkpoint = save_model_checkpoint(text_profile_model(), tmp_path / "text")
    with pytest.raises(ValueError, match="restores only non_conditioned_regen"):
        load_model_checkpoint(non_conditioned_model(), text_checkpoint)


def test_text_conditioned_checkpoint_round_trips_and_records_its_input_layout(tmp_path):
    torch.manual_seed(5)
    source = text_profile_model()
    metadata = source.checkpoint_metadata()
    assert metadata["checkpoint_type"] == "text_profile_conditioned_regen"
    assert metadata["format_version"] == 1
    assert metadata["profile_separator_id"] == 1
    assert metadata["input_layout"] == "text-profile-prefix-v1"
    assert not any(key.startswith(("encoder", "projector", "posterior")) for key in metadata)
    checkpoint = save_model_checkpoint(source, tmp_path / "text")
    assert_saves_only_trained_tensors(torch.load(checkpoint, map_location="cpu", weights_only=True))

    torch.manual_seed(5)
    target = text_profile_model()
    load_model_checkpoint(target, checkpoint)
    assert_same_backbone_states(source, target, model_inputs(text_batch()))


def test_dense_text_checkpoint_restores_whatever_lora_it_was_merged_from(tmp_path):
    """``merged_full`` is dense on both sides, so the adapter topology an older
    full_decoder build injected and folded before training (recorded as
    ``lora_topology``) is provenance; the current build records ``None``.
    An ``explicit_lora`` checkpoint keeps the strict comparison."""
    torch.manual_seed(6)
    source = text_profile_model(FULL_DECODER_HEADS)
    assert source.checkpoint_metadata()["lora_topology"] is None
    checkpoint = save_model_checkpoint(source, tmp_path / "dense")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert payload["metadata"]["decoder_state"] == "merged_full"
    payload["metadata"]["lora_topology"] = {
        "rank": 64, "alpha": 64.0, "dropout": 0.0,
        "targets": ["q_proj", "k_proj", "v_proj", "o_proj"], "modules": 8,
    }
    torch.save(payload, checkpoint)

    torch.manual_seed(7)
    target = text_profile_model(FULL_DECODER_HEADS)
    load_model_checkpoint(target, checkpoint)
    assert_same_backbone_states(source, target, model_inputs(text_batch()))

    adapters = save_model_checkpoint(text_profile_model(), tmp_path / "adapters")
    payload = torch.load(adapters, map_location="cpu", weights_only=True)
    payload["metadata"]["lora_topology"]["rank"] = 3
    torch.save(payload, adapters)
    with pytest.raises(ValueError, match="lora_topology"):
        load_model_checkpoint(text_profile_model(), adapters)


def test_the_recipe_records_the_attention_and_objective_every_shipped_checkpoint_has():
    """Defaults are what checkpoints from before these knobs record, so they still load."""
    metadata = text_profile_model().checkpoint_metadata()
    assert metadata["qwen_attention_mode"] == "bidirectional"
    assert metadata["objective"] == "single-pass-expanded-ctc-v1"


@pytest.mark.parametrize(
    ("setting", "key", "recorded"),
    [
        pytest.param({"attention_mode": "causal"}, "qwen_attention_mode", "causal", id="attention"),
        pytest.param(
            {"replacement_objective": "left_to_right_ce"},
            "objective",
            "single-pass-expanded-left-to-right-ce-v1",
            id="objective",
        ),
    ],
)
def test_an_ablation_checkpoint_restores_only_into_its_own_ablation(
    tmp_path, setting, key, recorded
):
    torch.manual_seed(9)
    ablation = text_profile_model(**setting)
    assert ablation.checkpoint_metadata()[key] == recorded
    checkpoint = save_model_checkpoint(ablation, tmp_path / "ablation")
    load_model_checkpoint(text_profile_model(**setting), checkpoint)
    with pytest.raises(ValueError, match=key):
        load_model_checkpoint(text_profile_model(), checkpoint)
    recipe = save_model_checkpoint(text_profile_model(), tmp_path / "recipe")
    with pytest.raises(ValueError, match=key):
        load_model_checkpoint(text_profile_model(**setting), recipe)


def test_a_several_profile_checkpoint_restores_only_at_its_own_prefix_count(tmp_path):
    """One profile records nothing new, so every earlier checkpoint keeps its identity."""
    torch.manual_seed(9)
    assert "prefix_profiles" not in text_profile_model().checkpoint_metadata()
    four = text_profile_model(prefix_profiles=4)
    assert four.prefix_profiles == 4
    assert four.checkpoint_metadata()["prefix_profiles"] == 4
    checkpoint = save_model_checkpoint(four, tmp_path / "four")
    load_model_checkpoint(text_profile_model(prefix_profiles=4), checkpoint)
    with pytest.raises(ValueError, match="prefix profile"):
        load_model_checkpoint(text_profile_model(), checkpoint)
    recipe = save_model_checkpoint(text_profile_model(), tmp_path / "recipe")
    with pytest.raises(ValueError, match="prefix profile"):
        load_model_checkpoint(text_profile_model(prefix_profiles=4), recipe)
