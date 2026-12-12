"""Fixtures for the Hub tests: a tiny exported ReGen model with a synthetic profile pool."""

import pytest
import torch

from src.edit_regen.hub.modeling_regen import ReGenConfig, ReGenModel
from tests.hub.builders import save_tiny_document_tokenizer, tiny_config, write_synthetic_pool


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """The tiny model and the directory `save_pretrained` wrote it to, pool and tokenizer included."""
    torch.manual_seed(0)
    pool = tmp_path_factory.mktemp("pool_tiny")
    write_synthetic_pool(pool, splits=("train", "validation"), rows_per_split=20)
    directory = tmp_path_factory.mktemp("regen_tiny")
    model = ReGenModel(tiny_config(pool)).eval()
    ReGenConfig.register_for_auto_class()
    ReGenModel.register_for_auto_class("AutoModel")
    model.save_pretrained(directory, safe_serialization=True)
    save_tiny_document_tokenizer(directory)
    return model, directory
