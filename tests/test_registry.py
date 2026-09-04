from types import SimpleNamespace

import pytest
import yaml

from src.edit_regen.data import factory
from src.edit_regen.data.registry import (
    instantiate_task,
    load_task_catalog,
    resolve_target,
)


def test_registry_rejects_duplicate_tasks(tmp_path):
    (tmp_path / "a.yaml").write_text(yaml.safe_dump({"same": {"_target_": "x"}}))
    (tmp_path / "b.yaml").write_text(yaml.safe_dump({"same": {"_target_": "y"}}))
    with pytest.raises(ValueError, match="Duplicate dataset task"):
        load_task_catalog(tmp_path)


def test_task_names_reject_duplicates_and_unknowns(monkeypatch):
    monkeypatch.setattr(factory, "TASKS", {"known": {}})
    with pytest.raises(ValueError, match="Duplicate"):
        factory.task_names(SimpleNamespace(tasks="known,known"))
    with pytest.raises(KeyError, match="missing"):
        factory.task_names(SimpleNamespace(tasks="missing"))


def test_target_scope_and_num_samples_propagation(monkeypatch):
    with pytest.raises(ValueError, match="must start"):
        resolve_target("os.system")

    captured = {}

    class Dataset:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(
        "src.edit_regen.data.registry.resolve_target", lambda target: Dataset
    )
    args = SimpleNamespace(num_samples=512)
    instantiate_task(
        "task",
        args=args,
        tokenizer="tokenizer",
        registry={"task": {"_target_": "src.edit_regen.data.Fake", "num_samples": 9}},
    )
    assert captured["num_samples"] == 512
    assert captured["tokenizer"] == "tokenizer"
    assert captured["args"] is args
