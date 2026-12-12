"""The task catalog and run presets that name template-profile caches agree with the build."""


import pytest
import yaml

from src.edit_regen.data.templates import ALL_LANGUAGES, cache_directory_name
from tests.support.paths import CONFIG_DIR

PRESET_DIR = CONFIG_DIR / "pii-radar" / "preset"
GROUP_DIR = CONFIG_DIR / "pii-radar" / "data"


@pytest.fixture(scope="module")
def tasks():
    return yaml.safe_load((CONFIG_DIR / "tasks" / "template_profiles.yaml").read_text())


def _data_group_overrides(preset_path):
    """The `/data` option each preset's defaults list names, if any."""
    defaults = yaml.safe_load(preset_path.read_text()).get("defaults", [])
    return [entry[key] for entry in defaults if isinstance(entry, dict)
            for key in entry if key.endswith("/data")]


def test_the_ip_top_up_is_its_own_cache_and_part_of_the_default_mixture(tasks):
    for split in ("train", "validation"):
        entry = tasks[f"template_profile_multilingual_ip_{split}"]
        assert entry["cache_path"].endswith("openpii_privasis_multilingual_v7_ip_n100000")
        assert "--insert-ip --sample-documents 100000" in entry["precompute_command"]
    group = yaml.safe_load((GROUP_DIR / "multilingual.yaml").read_text())
    assert group["tasks"] == ["template_profile_multilingual_train",
                              "template_profile_multilingual_ip_train"]
    assert group["eval_tasks"] == ["template_profile_multilingual_validation"]
    # Held-out templates, with every PII an edit and one inserted IP each.
    assert group["ip_eval_tasks"] == ["template_profile_multilingual_ip_validation"]


def test_the_default_mixture_belongs_to_the_recipe_and_multiperson_swaps_in_its_own():
    """The mixture plus the top-up is what regen_new_better trains on; every other
    preset either inherits it or swaps in a group of its own."""
    by_preset = {path.stem: _data_group_overrides(path) for path in PRESET_DIR.glob("*.yaml")}
    assert by_preset["regen_new_better"] == ["multilingual"]
    assert by_preset["multiperson"] == ["multiperson"]


@pytest.mark.parametrize("stem,flags", [
    ("multilingual", dict(language="all")),
    ("multilingual_ip", dict(language="all", insert_ip=True, sample_documents=100000)),
])
@pytest.mark.parametrize("factor", [3, 5])
def test_an_upsample_ablation_task_names_the_cache_its_build_writes(tasks, stem, flags, factor):
    name = cache_directory_name(upsample_factor=factor, **flags)
    for split in ("train", "validation"):
        entry = tasks[f"template_profile_{stem}_upsample{factor}_{split}"]
        assert entry["cache_path"] == name and entry["split"] == split
        assert f"--upsample-factor {factor}" in entry["precompute_command"]


@pytest.mark.parametrize("stem", ["multilingual", "multilingual_ip"])
@pytest.mark.parametrize("split", ["train", "validation"])
def test_a_no_profile_task_is_the_mixture_task_without_its_prefix(tasks, stem, split):
    cut = tasks[f"template_profile_{stem}_no_profile_{split}"]
    full = tasks[f"template_profile_{stem}_{split}"]
    assert cut["profile_prefix"] is False
    assert {k: v for k, v in cut.items() if k != "profile_prefix"} == full


@pytest.mark.parametrize("stem,options", [
    ("persons", dict()),
    ("persons_ip", dict(insert_ip=True, sample_documents=100000)),
])
@pytest.mark.parametrize("split", ["train", "validation"])
def test_a_persons_task_names_the_cache_its_build_writes(tasks, stem, options, split):
    name = cache_directory_name(language=ALL_LANGUAGES, persons=True, prefix_profiles=4,
                                **options)
    entry = tasks[f"template_profile_multilingual_{stem}_{split}"]
    assert entry["cache_path"] == name and entry["split"] == split
    assert "--persons-root" in entry["precompute_command"]
    assert "--prefix-profiles 4" in entry["precompute_command"]
