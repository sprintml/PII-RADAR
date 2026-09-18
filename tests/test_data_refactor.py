import importlib
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

import src.edit_regen.data as data
from src.edit_regen.data.base import TaskDataset
from src.edit_regen.data.cache_utils import DatasetIndex, atomic_cache_directory
from src.edit_regen.data.factory import DataBundle, DataMode, build_data_bundle
from src.edit_regen.data.registry import LazyTaskCatalog, TaskCatalog


def _tokenizer():
    backend = Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1, "a": 2}))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]"
    )


def test_every_declared_public_data_export_resolves():
    assert "SyntheticPIITextDataset" not in data.__all__
    for name in data.__all__:
        assert getattr(data, name) is not None


def test_cache_index_applies_sample_cap_before_duplicates():
    index = DatasetIndex.create(10, num_samples=3, n_duplicates=2)
    assert len(index) == 6
    assert [index.resolve(item) for item in range(6)] == [0, 1, 2, 0, 1, 2]
    assert index.repeat([4, 5, 6, 7]) == (4, 5, 6, 4, 5, 6)
    with pytest.raises(IndexError):
        index.resolve(6)


def test_cache_index_even_stride_spreads_the_cap_over_the_whole_cache():
    index = DatasetIndex.create(10, num_samples=3, n_duplicates=None, even_stride=True)
    assert index.span == 10
    assert [index.resolve(item) for item in range(3)] == [0, 3, 6]
    assert index.repeat(list(range(10))) == (0, 3, 6)


def test_cache_index_even_stride_reaches_the_last_row():
    index = DatasetIndex.create(2477661, num_samples=300000, n_duplicates=None,
                                even_stride=True)
    rows = [index.resolve(item) for item in range(len(index))]
    assert len(set(rows)) == len(rows)
    assert rows[-1] > 2477661 - 10


def test_cache_index_even_stride_is_a_no_op_without_a_cap():
    index = DatasetIndex.create(10, num_samples=None, n_duplicates=2, even_stride=True)
    assert index.span == 10
    assert [index.resolve(item) for item in range(20)] == list(range(10)) * 2


def test_atomic_cache_directory_preserves_destination_on_failure(tmp_path):
    destination = tmp_path / "cache"
    destination.mkdir()
    (destination / "old").write_text("old", encoding="utf-8")
    with pytest.raises(RuntimeError, match="boom"):
        with atomic_cache_directory(destination, force=True) as temporary:
            (temporary / "new").write_text("new", encoding="utf-8")
            raise RuntimeError("boom")
    assert (destination / "old").read_text(encoding="utf-8") == "old"
    assert not list(tmp_path.glob(".cache.building-*"))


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


def test_data_mode_builds_an_explicit_bundle(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(
        "src.edit_regen.data.factory.build_dataset",
        lambda *args, **kwargs: sentinel,
    )
    bundle = build_data_bundle(
        SimpleNamespace(tasks=["unused"]),
        _tokenizer(),
        mode=DataMode.REGEN,
        catalog={},
    )
    assert isinstance(bundle, DataBundle)
    assert bundle.dataset is sentinel
    assert type(bundle.collator).__name__ == "RegenTextDocumentDataCollator"


def test_configured_canvas_selects_the_sampled_canvas_profile_collator(monkeypatch):
    monkeypatch.setattr(
        "src.edit_regen.data.factory.build_dataset",
        lambda *args, **kwargs: object(),
    )
    data_args = SimpleNamespace(
        tasks=["unused"],
        canvas_max_length=256,
        canvas_padding_multiple=16,
        full_canvas_probability=0.2,
    )
    bundle = build_data_bundle(
        data_args,
        _tokenizer(),
        mode=DataMode.PROFILE_RECONSTRUCTION,
        encoder_tokenizer=_tokenizer(),
        catalog={},
    )

    collator = bundle.collator
    assert type(collator).__name__ == "SampledCanvasProfileTextDocumentDataCollator"
    assert collator.canvas_max_length == 256
    assert collator.canvas_padding_multiple == 16
    assert collator.full_canvas_probability == pytest.approx(0.2)


def test_canvas_collation_is_rejected_outside_profile_reconstruction(monkeypatch):
    monkeypatch.setattr(
        "src.edit_regen.data.factory.build_dataset",
        lambda *args, **kwargs: object(),
    )
    with pytest.raises(ValueError, match="canvas_max_length only applies"):
        build_data_bundle(
            SimpleNamespace(tasks=["unused"], canvas_max_length=256),
            _tokenizer(),
            mode=DataMode.REGEN,
            catalog={},
        )


def test_profile_reconstruction_keeps_padded_collation_without_a_canvas(monkeypatch):
    monkeypatch.setattr(
        "src.edit_regen.data.factory.build_dataset",
        lambda *args, **kwargs: object(),
    )
    bundle = build_data_bundle(
        SimpleNamespace(tasks=["unused"], canvas_max_length=None),
        _tokenizer(),
        mode=DataMode.PROFILE_RECONSTRUCTION,
        encoder_tokenizer=_tokenizer(),
        catalog={},
    )

    assert type(bundle.collator).__name__ == "ProfileTextDocumentDataCollator"


def test_data_core_modules_do_not_import_models():
    core_modules = (
        "base",
        "cache_utils",
        "collator",
        "contracts",
        "factory",
        "natural",
        "profiles.pool",
        "profiles.serialization",
        "registry",
        "text_document",
    )
    for module in core_modules:
        imported = importlib.import_module(f"src.edit_regen.data.{module}")
        source = getattr(imported, "__file__")
        assert source
        assert "src.edit_regen.models" not in open(
            source, encoding="utf-8"
        ).read()


def test_task_dataset_samples_without_replacement_then_duplicates(monkeypatch):
    monkeypatch.setattr("random.sample", lambda records, k: list(records)[:k])

    class Dataset(TaskDataset):
        def add_samples(self):
            self.samples.extend(self._select_records([{"id": i} for i in range(5)]))

    dataset = Dataset(
        args=SimpleNamespace(), num_samples=3, n_duplicates=2
    )
    assert [sample["id"] for sample in dataset.samples] == [0, 1, 2, 0, 1, 2]
