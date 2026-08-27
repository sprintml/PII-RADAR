from types import SimpleNamespace

import pytest
import yaml

from src.edit_regen.data import factory
from src.edit_regen.data.reference import (
    ReferenceUserSplitMixin,
    selected_indices_for_reference,
)
from src.edit_regen.data.registry import (
    instantiate_task,
    load_dataset_registry,
    resolve_target,
)


def test_registry_rejects_duplicate_tasks(tmp_path):
    (tmp_path / "a.yaml").write_text(yaml.safe_dump({"same": {"_target_": "x"}}))
    (tmp_path / "b.yaml").write_text(yaml.safe_dump({"same": {"_target_": "y"}}))
    with pytest.raises(ValueError, match="Duplicate dataset task"):
        load_dataset_registry(tmp_path)


def test_task_names_reject_duplicates_and_unknowns(monkeypatch):
    monkeypatch.setattr(factory, "DATASETS", {"known": {}})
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
        max_length=123,
        registry={"task": {"_target_": "src.edit_regen.data.Fake", "num_samples": 9}},
    )
    assert captured["num_samples"] == 512
    assert captured["max_length"] == 123
    assert captured["args"] is args


def test_reference_halves_are_deterministic_and_complementary():
    left = selected_indices_for_reference(10, 0)
    right = selected_indices_for_reference(10, 1)
    assert left == selected_indices_for_reference(10, 0)
    assert set(left).isdisjoint(right)
    assert sorted(left + right) == list(range(10))
    assert len(selected_indices_for_reference(9, 0)) == 4


def test_reference_user_split_is_complementary():
    class Base:
        def __init__(self, **kwargs):
            pass

    class Split(ReferenceUserSplitMixin, Base):
        pass

    metadata = [{"user_id": name} for name in "abcd"]
    even = Split(args=SimpleNamespace(reference_idx=0)).get_user_to_bits(metadata)
    odd = Split(args=SimpleNamespace(reference_idx=1)).get_user_to_bits(metadata)
    assert even == odd
    assert all(sum(bits) == 1 for bits in even.values())
