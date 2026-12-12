"""Task-catalog loading and task instantiation (`data.registry`)."""

from types import SimpleNamespace

import pytest
import yaml

from src.edit_regen.data.registry import (
    LazyTaskCatalog,
    TaskCatalog,
    instantiate_task,
    load_task_catalog,
    resolve_target,
)


@pytest.fixture
def capturing_target(monkeypatch):
    """Instantiate tasks into a recorder instead of a dataset constructor."""
    captured = {}

    class Dataset:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(
        "src.edit_regen.data.registry.resolve_target", lambda target: Dataset
    )
    return captured


def test_registry_rejects_duplicate_tasks(tmp_path):
    (tmp_path / "a.yaml").write_text(yaml.safe_dump({"same": {"_target_": "x"}}))
    (tmp_path / "b.yaml").write_text(yaml.safe_dump({"same": {"_target_": "y"}}))
    with pytest.raises(ValueError, match="Duplicate dataset task"):
        load_task_catalog(tmp_path)


def test_task_catalog_is_lazy_and_returns_defensive_configs(tmp_path):
    (tmp_path / "tasks.yaml").write_text(
        "task:\n  _target_: src.edit_regen.data.text_document.TextDocumentDataset\n",
        encoding="utf-8",
    )
    lazy = LazyTaskCatalog(tmp_path)
    assert lazy._catalog is None
    assert list(lazy) == ["task"]
    assert isinstance(lazy.load(), TaskCatalog)
    config = lazy["task"]
    config["changed"] = True
    assert "changed" not in lazy["task"]


def test_target_scope_is_limited_to_this_project():
    with pytest.raises(ValueError, match="must start"):
        resolve_target("os.system")


def test_a_task_carries_its_own_sample_count(capturing_target):
    args = SimpleNamespace()
    instantiate_task(
        "task",
        args=args,
        tokenizer="tokenizer",
        registry={"task": {"_target_": "src.edit_regen.data.Fake", "num_samples": 9}},
    )
    assert capturing_target["num_samples"] == 9
    assert capturing_target["tokenizer"] == "tokenizer"
    assert capturing_target["args"] is args


def test_a_task_that_names_no_sample_count_reads_everything(capturing_target):
    # No run-level cap exists to fall back on, so an unsized task is the whole split.
    instantiate_task(
        "task",
        args=SimpleNamespace(),
        registry={"task": {"_target_": "src.edit_regen.data.Fake"}},
    )
    assert "num_samples" not in capturing_target


def test_an_explicit_sample_count_sizes_a_cohort_over_the_task(capturing_target):
    instantiate_task(
        "task",
        args=SimpleNamespace(),
        num_samples=4,
        registry={"task": {"_target_": "src.edit_regen.data.Fake", "num_samples": 9}},
    )
    assert capturing_target["num_samples"] == 4
