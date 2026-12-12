"""Presets derived from `regen_new_better`: each must differ from its base only where documented."""

import pytest

from src.edit_regen.config import args_from_config, compose_config
from src.edit_regen.config import config_to_dict
from tests.config.helpers import (
    DATA_GROUP,
    PRESET_DIR,
    TEXT,
    changes_from,
    leaf_values,
    preset_leaves,
)

BACKBONE_4B = {
    "model.backbone.name": "qwen3_4b",
    "model.backbone.model_name_or_path": "Qwen/Qwen3-4B",
    "model.backbone.revision": "1cfa9a7208912126459214e8b04321603b3df60c",
}
LOSS_WEIGHT_PAIRS = [
    (1, 1), (0.1, 0.1), (0.5, 0.5), (2, 2), (5, 5), (10, 10), (0.1, 0.5), (0.1, 5), (0.1, 10),
]

# ablation preset -> the settings it writes; a None value marks a leaf that is
# dropped or recomputed (the data group) and so only has to differ from the base.
ABLATIONS = {
    "causal": {"model.architecture.attention_mode": "causal"},
    "frames3": {"model.architecture.upsample_factor": 3, **dict.fromkeys(DATA_GROUP)},
    "frames5": {"model.architecture.upsample_factor": 5, **dict.fromkeys(DATA_GROUP)},
    # Above 10 the factor-10 mixture fits as it is, so the data group stays.
    "frames30": {"model.architecture.upsample_factor": 30},
    "frames100": {"model.architecture.upsample_factor": 100},
    "left_to_right_ce": {"model.architecture.replacement_objective": "left_to_right_ce"},
    "unconditioned": {
        "model.architecture.name": "non_conditioned_regen",
        "model.architecture.llm_name": "non_conditioned_regen_qwen3",
        **dict.fromkeys(DATA_GROUP),
    },
    "qwen3_4b": {**BACKBONE_4B, "trainer.per_device_train_batch_size": 2},
    "qwen3_4b_full": {**BACKBONE_4B, "trainer.per_device_train_batch_size": 8},
    **{
        f"loss_copy{str(copy).replace('.', 'p')}_edit{str(edit).replace('.', 'p')}": {
            "trainer.lambda_copy": copy,
            "trainer.lambda_edit": edit,
        }
        for copy, edit in LOSS_WEIGHT_PAIRS
    },
}


def test_the_ablation_presets_are_exactly_the_ones_documented():
    on_disk = (PRESET_DIR / "ablation").glob("*.yaml")
    assert sorted(path.stem for path in on_disk) == sorted(ABLATIONS)


@pytest.mark.parametrize("ablation", sorted(ABLATIONS))
def test_each_ablation_changes_only_its_own_setting_of_regen_new_better(ablation):
    _, base = preset_leaves("regen_new_better")
    config, changed = changes_from("regen_new_better", f"ablation/{ablation}")
    # The runs predate the rename to regen_new_better and keep their names.
    assert config.experiment_name == f"ip_regen_lora_{ablation}"
    written = ABLATIONS[ablation]
    # A setting an ablation restates at the base's value (a loss weight of 1) is no change.
    assert set(changed) == {
        path for path, value in written.items() if value is None or base.get(path) != value
    }
    variant = leaf_values(config_to_dict(config))
    for path, value in written.items():
        if value is not None:
            assert variant[path] == value
    # The loss weights are written out, so every run's resolved config says
    # what all three were.
    assert config.trainer.lambda_token == 1.0
    args_from_config(config)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("model.architecture.attention_mode=sliding", "attention_mode"),
        ("model.architecture.replacement_objective=mse", "replacement_objective"),
    ],
)
def test_the_ablation_settings_refuse_unknown_values(override, message):
    with pytest.raises(ValueError, match=message):
        args_from_config(compose_config(overrides=[TEXT, override]))


def test_multiperson_is_regen_new_better_with_four_prefix_profiles_and_nothing_else():
    """Same recipe; only the data group, the prefix count and the run name move."""
    config, changed = changes_from("regen_new_better", "multiperson")
    assert config.experiment_name == "multiperson"
    assert set(changed) == DATA_GROUP | {"model.architecture.prefix_profiles"}


def test_an_unknown_mixture_is_refused():
    config = compose_config(overrides=[TEXT, "data.mixture=v9"])
    with pytest.raises(ValueError, match="data.mixture"):
        args_from_config(config)


def test_multiperson_trains_on_the_persons_data_with_four_prefix_profiles():
    model, data, _ = args_from_config(compose_config(overrides=["preset=multiperson"]))
    assert model.prefix_profiles == 4
    assert data.mixture == "v7"
    assert data.tasks == [
        "template_profile_multilingual_persons_train",
        "template_profile_multilingual_persons_ip_train",
    ]
    assert data.eval_tasks == ["template_profile_multilingual_persons_validation"]
    assert data.ip_eval_tasks == ["template_profile_multilingual_persons_ip_validation"]


def test_multiperson_refuses_zero_prefix_profiles():
    config = compose_config(overrides=["preset=multiperson", "model.architecture.prefix_profiles=0"])
    with pytest.raises(ValueError, match="prefix_profiles"):
        args_from_config(config)
