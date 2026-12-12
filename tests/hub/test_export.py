"""The Hub exporter (`hub/export.py`, `pool.py`, `sources.py`, `verify.py`): the pieces that run without the real
checkpoints, and parity with them."""

import json
from pathlib import Path

import pytest
import torch

from src.edit_regen.data.contracts import TEN_M_PROFILE_KEYS
from src.edit_regen.hub import export as hub_export
from src.edit_regen.hub import pool as hub_pool
from src.edit_regen.hub import releases
from src.edit_regen.hub.modeling_regen import PROFILE_FIELDS
from src.edit_regen.hub.sources import profile_fields_of
from src.edit_regen.hub.verify import verify_export
from tests.hub.builders import VOCAB, save_tiny_document_tokenizer, write_synthetic_pool


@pytest.fixture(scope="module")
def pool_with_tokenizers(tmp_path_factory):
    """A manifested pool and three decoders: the pool's tokenizer, a byte-identical copy, and another."""
    tmp_path = tmp_path_factory.mktemp("inspect_pool")
    pool_root = tmp_path / "pool"
    write_synthetic_pool(pool_root, splits=("train", "validation"), rows_per_split=10)
    # Qwen3-4B's tokenizer is Qwen3-0.6B's, so a copy under another name must be accepted.
    pooled, same, other = tmp_path / "pooled", tmp_path / "same", tmp_path / "other"
    save_tiny_document_tokenizer(pooled)
    save_tiny_document_tokenizer(same)
    save_tiny_document_tokenizer(other, {**VOCAB, "extra": len(VOCAB)})
    manifest = json.loads((pool_root / "manifest.json").read_text())
    manifest.update(
        {"algorithm": "test", "profile_serialization": "plain-key-value-v2",
         "qwen_repository": str(pooled), "qwen_revision": None}
    )  # fmt: skip
    (pool_root / "manifest.json").write_text(json.dumps(manifest))
    return pool_root, pooled, same, other, tmp_path / "missing"


def _inspect(pool_root, decoder, profile_fields=PROFILE_FIELDS):
    return hub_pool.inspect_pool(
        pool_root, profile_fields=profile_fields, qwen_repository=str(decoder), qwen_revision=None
    )


def test_inspect_pool_reports_the_manifests(pool_with_tokenizers):
    pool_root, pooled, same, _, _ = pool_with_tokenizers
    pool = _inspect(pool_root, pooled)
    assert pool["path"] == str(pool_root.resolve()) and pool["total_rows"] == 40
    assert pool["rows"] == {subset: {"train": 10, "validation": 10} for subset in hub_pool.POOL_SUBSETS}
    shared = _inspect(pool_root, same)
    assert shared["qwen"] == {"repository": str(pooled), "revision": None}


@pytest.mark.parametrize("decoder_name", ["other", "missing"])
def test_inspect_pool_refuses_a_pool_tokenized_by_another_decoder(pool_with_tokenizers, decoder_name):
    pool_root, _, _, other, missing = pool_with_tokenizers
    with pytest.raises(ValueError, match="tokenized by"):
        _inspect(pool_root, {"other": other, "missing": missing}[decoder_name])


def test_a_model_reading_more_fields_than_the_pool_states_samples_from_it(pool_with_tokenizers):
    """Benchmaxx reads six more fields; a vocabulary the pool's does not open does not sample."""
    pool_root, pooled, _, _, _ = pool_with_tokenizers
    extended = _inspect(pool_root, pooled, (*PROFILE_FIELDS, "username", "url"))
    assert extended["profile_keys"] == list(PROFILE_FIELDS)
    with pytest.raises(ValueError, match="does not open"):
        _inspect(pool_root, pooled, PROFILE_FIELDS[1:])


def test_profile_fields_follow_the_run_mixture(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    assert profile_fields_of(run / "model.pth") == TEN_M_PROFILE_KEYS
    (run / "resolved_config.yaml").write_text("data:\n  name: x\n")
    assert profile_fields_of(run / "model.pth") == TEN_M_PROFILE_KEYS
    (run / "resolved_config.yaml").write_text("data:\n  mixture: v7\n")
    assert profile_fields_of(run / "model.pth") == TEN_M_PROFILE_KEYS


def test_the_exporter_and_the_standalone_model_agree_on_their_constants():
    hub_export._check_modeling_constants()


RELEASED = releases.resolve()
REAL_POOL = Path(RELEASED.pool)


@pytest.mark.skipif(
    not (RELEASED.checkpoint.is_file() and (REAL_POOL / "manifest.json").is_file()),
    reason="the released ReGen checkpoint and the 10M pool cache are not both on this host",
)
def test_export_parity_with_training_code(tmp_path):
    output = hub_export.export_regen(RELEASED, output=tmp_path / "ReGen")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    report = verify_export(output, regen_path=RELEASED.checkpoint, device=device)
    assert report["gate_max_abs_diff"] <= 1e-2 and report["pool_draws_checked"] == 12
    assert (output / "README.md").is_file()
