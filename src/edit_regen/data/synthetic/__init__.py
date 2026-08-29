"""Synthetic PII generation, cache, and profile-conditioned datasets."""

from .cache import CachedSyntheticPIITextDataset, build_cache
from .conditioned import (
    CachedProfileConditionedSyntheticDataset,
    ProfileConditionedSyntheticEvaluationDataset,
    build_profile_conditioned_cache,
    format_target_profile,
)
from .generator import (
    SyntheticPIIEvaluationDataset,
    SyntheticPIIGenerator,
    SyntheticPIITrainingDataset,
)
from .profiles import load_story_templates, load_synthetic_profiles

__all__ = [
    "CachedProfileConditionedSyntheticDataset",
    "CachedSyntheticPIITextDataset",
    "ProfileConditionedSyntheticEvaluationDataset",
    "SyntheticPIIEvaluationDataset",
    "SyntheticPIIGenerator",
    "SyntheticPIITrainingDataset",
    "build_cache",
    "build_profile_conditioned_cache",
    "format_target_profile",
    "load_story_templates",
    "load_synthetic_profiles",
]
