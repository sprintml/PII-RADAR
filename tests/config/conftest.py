"""Config tests compose presets that materialize bf16 `TrainingArguments`, so every one needs a bf16-capable host."""

import pytest


@pytest.fixture(autouse=True)
def _bf16_capable_host(bf16_capable):
    """Request the shared `bf16_capable` fixture for every test in this package."""
