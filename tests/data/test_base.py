"""The task-dataset base class (`data.base`)."""

from types import SimpleNamespace

from src.edit_regen.data.base import TaskDataset


def test_task_dataset_samples_without_replacement_then_duplicates(monkeypatch):
    monkeypatch.setattr("random.sample", lambda records, k: list(records)[:k])

    class Dataset(TaskDataset):
        def add_samples(self):
            self.samples.extend(self._select_records([{"id": i} for i in range(5)]))

    dataset = Dataset(args=SimpleNamespace(), num_samples=3, n_duplicates=2)
    assert [sample["id"] for sample in dataset.samples] == [0, 1, 2, 0, 1, 2]
