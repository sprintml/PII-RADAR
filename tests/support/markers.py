"""Skip markers for tests that need data or hardware a host may not have."""

import pytest
import torch

from src.edit_regen.data.profiles.synthesis import gazetteer_path

# Profile synthesis resamples cities from the pinned GeoNames snapshot, which
# lives under the gitignored data/ tree.
needs_gazetteer = pytest.mark.skipif(
    not gazetteer_path().is_file(),
    reason=f"the pinned GeoNames snapshot is not at {gazetteer_path()}",
)

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def skip_without_gazetteer() -> None:
    """The imperative form of `needs_gazetteer`, for module-scoped fixtures."""
    if not gazetteer_path().is_file():
        pytest.skip(f"the pinned GeoNames snapshot is not at {gazetteer_path()}")


def _qwen_tokenizer_cached() -> bool:
    from huggingface_hub import try_to_load_from_cache

    from src.edit_regen.config.arguments import QWEN_REPOSITORY, QWEN_REVISION

    hit = try_to_load_from_cache(QWEN_REPOSITORY, "tokenizer.json", revision=QWEN_REVISION)
    return isinstance(hit, str)


# The real tokenizer is loaded with `local_files_only`, so a host without it in
# the Hugging Face cache skips these tests instead of failing them.
needs_qwen_tokenizer = pytest.mark.skipif(
    not _qwen_tokenizer_cached(), reason="the pinned Qwen tokenizer is not in the local Hugging Face cache"
)


def skip_without_qwen_tokenizer() -> None:
    """The imperative form of `needs_qwen_tokenizer`, for fixtures."""
    if not _qwen_tokenizer_cached():
        pytest.skip("the pinned Qwen tokenizer is not in the local Hugging Face cache")
