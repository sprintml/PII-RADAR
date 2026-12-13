"""The Privasis cleaner's instruction modes; no model is loaded."""

from __future__ import annotations

import pytest

from src.detection_bench.pii_detect.privasis_cleaner import (
    INSTRUCTION_BY_MODE,
    PRIVASIS_MODES,
    REMOVE_MODE,
    REPLACE_MODE,
    PrivasisCleaner4bScrubber,
    PrivasisCleanerScrubber,
    format_user_content,
)
from src.detection_bench.pii_detect.registry import get_spec


def test_registry_lists_the_modes_with_remove_first():
    assert get_spec("privasis_cleaner").modes == PRIVASIS_MODES == (REMOVE_MODE, REPLACE_MODE)
    assert not get_spec("privasis_cleaner").locale and get_spec("openpipe").locale


def test_instructions_ask_for_the_action_of_their_mode():
    remove, replace = INSTRUCTION_BY_MODE[REMOVE_MODE], INSTRUCTION_BY_MODE[REPLACE_MODE]
    assert remove.startswith("Remove all personally identifiable information")
    assert replace.startswith("Replace every piece of personally identifiable information")
    assert "with a different, realistic, fictitious value" in replace
    assert "fictitious" not in remove


def test_user_content_keeps_the_model_card_markers():
    content = format_user_content("Remove names.", "Ann left.")
    assert content == (
        "**Sanitization Instruction:**\nRemove names.\n"
        "Do not output any explanation or other comment than the sanitized text.\n\n"
        "**Text to sanitize:**\nAnn left.\n\n"
        "**Sanitized Text:**"
    )


def test_unknown_mode_is_refused_before_any_model_load():
    with pytest.raises(ValueError, match="mode must be one of"):
        PrivasisCleanerScrubber(mode="abstract")


def test_cache_key_and_instruction_follow_the_mode(monkeypatch: pytest.MonkeyPatch):
    """Bypass model loading: the key must change under `replace` so caches and ledgers never mix the two runs."""
    from src.detection_bench.pii_detect import generative

    monkeypatch.setattr(generative, "_try_import_vllm", lambda: None)
    monkeypatch.setattr(generative.GenerativeScrubber, "_init_transformers", lambda self: None)
    remove = PrivasisCleanerScrubber(device="cpu")
    replace = PrivasisCleanerScrubber(device="cpu", mode=REPLACE_MODE)
    assert remove.name == replace.name == "privasis_cleaner"
    assert remove.cache_key == "privasis_cleaner:nvidia/Privasis-Cleaner-0.6B:transformers"
    assert replace.cache_key == remove.cache_key + ":replace"
    assert remove._instruction == INSTRUCTION_BY_MODE[REMOVE_MODE]
    assert replace._instruction == INSTRUCTION_BY_MODE[REPLACE_MODE]
    large = PrivasisCleaner4bScrubber(device="cpu", mode=REPLACE_MODE)
    assert large.cache_key == "privasis_cleaner_4b:nvidia/Privasis-Cleaner-4B:transformers:replace"
