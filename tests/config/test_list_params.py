"""The parameter listing (`config.list_params`) must tell the truth about what composes."""

import pytest
from hydra.errors import ConfigCompositionException

from src.edit_regen.config import compose_config, config_to_dict
from src.edit_regen.config.list_params import group_options, rows
from tests.config.helpers import TEXT

# path -> whether a bare override composes ("set") or needs a leading + ("needs +").
LISTED_STATUSES = {
    "trainer.learning_rate": "set",
    "trainer.num_train_epochs": "set",
    "model.architecture.upsample_factor": "set",
    "trainer.replacement_eval_steps": "set",
    "trainer.lambda_copy": "set",
    # max_steps is the one no recipe writes.
    "trainer.max_steps": "needs +",
    "trainer.decoder_lora_learning_rate": "needs +",
}


@pytest.fixture(scope="module")
def listing():
    payload = config_to_dict(compose_config(overrides=[TEXT]))
    listed, unselected = rows(payload)
    return {path: status for path, _, _, status in listed}, unselected


def test_list_params_reports_unselected_groups_and_statuses(listing):
    statuses, unselected = listing
    # The recipe selects every model group, the LoRA one included.
    assert "model.lora" not in unselected
    assert statuses["trainer.learning_rate"] == "set"
    assert statuses["trainer.max_steps"] == "needs +"


@pytest.mark.parametrize(("path", "status"), LISTED_STATUSES.items())
def test_a_bare_override_composes_exactly_for_the_keys_listed_as_set(listing, path, status):
    statuses, _ = listing
    assert statuses[path] == status
    try:
        compose_config(overrides=[TEXT, f"{path}=1"])
        composed = True
    except ConfigCompositionException:
        composed = False
    assert composed is (status == "set")


def test_list_params_groups_match_the_config_tree():
    groups = group_options()
    assert set(groups) == {"preset", "data"}
    assert {"regen_new_better", "multiperson", "ablation/causal"} <= set(groups["preset"])
    # A nested directory is part of an option's name, not a group of its own.
    assert "preset/ablation" not in groups
    assert sorted(groups["data"]) == [
        "multilingual", "multiperson", "no_profile", "upsample3", "upsample5"]
