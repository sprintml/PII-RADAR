"""Profile datasets: the 10.67M-pool paired cache and the Privasis-Zero benchmark."""

from .evaluation import PrivasisEvalDataset, format_profile
from .pool import (
    CachedPooledProfileDataset,
    build_pooled_profile_cache,
    paired_arrow_schema,
    verify_pool_sources,
)
from .serialization import annotate_offsets, render_profile

__all__ = [
    "CachedPooledProfileDataset",
    "PrivasisEvalDataset",
    "annotate_offsets",
    "build_pooled_profile_cache",
    "format_profile",
    "paired_arrow_schema",
    "render_profile",
    "verify_pool_sources",
]
