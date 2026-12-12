"""Fixtures shared by the whole suite; area-specific ones live in each subpackage's conftest."""

import pytest
import transformers.training_args
from transformers import AutoTokenizer

from src.edit_regen.config.arguments import QWEN_REPOSITORY, QWEN_REVISION
from src.edit_regen.models.regen import RegenTokenizer
from tests.support.markers import skip_without_qwen_tokenizer


@pytest.fixture
def bf16_capable(monkeypatch):
    """Let `TrainingArguments(bf16=True)` validate on a host without an Ampere GPU.

    Config tests check what a preset composes to, not the hardware it runs on;
    the presets train in bf16, which transformers refuses to even construct on CPU.
    """
    monkeypatch.setattr(transformers.training_args, "is_torch_bf16_gpu_available", lambda: True)


@pytest.fixture(scope="session")
def qwen_tokenizer():
    """The pinned stock Qwen tokenizer, from the local Hugging Face cache only."""
    skip_without_qwen_tokenizer()
    return AutoTokenizer.from_pretrained(QWEN_REPOSITORY, revision=QWEN_REVISION, local_files_only=True)


@pytest.fixture(scope="session")
def qwen_regen_tokenizer():
    """The pinned Qwen tokenizer as ReGen loads it, from the local Hugging Face cache only."""
    skip_without_qwen_tokenizer()
    return RegenTokenizer.from_pretrained(QWEN_REPOSITORY, revision=QWEN_REVISION, local_files_only=True)
