from pathlib import Path
from types import MappingProxyType

from ..common.env import DATA_UNIVERSE  # noqa: F401
from ..common.labels import (  # noqa: F401
    ADDRESS_LABEL,
    AGE_LABEL,
    ARTIFACT_PATTERNS,
    DATE_LABEL,
    GOVERNMENT_ID_LABELS,
    GOVERNMENT_ID_NAMESPACE,
    ID_LABELS,
    NAME_LABEL_SET,
    NAME_LABELS,
    PRIVASIS_KEY_TO_LABEL,
    PRIVASIS_NAME_KEY_KIND,
    TARGET_LABELS,
    THIRD_PARTY_LABEL_BY_SUFFIX,
    UNIFIED_NAME_LABEL,
    UNIQUE_LABELS,
)
from ..common.paths import CORPORA_DIR as DEFAULT_CORPORA_DIR  # noqa: F401
from ..common.paths import DATA_DIR, PRIVASIS_DIR

DATASET_NAME = "ai4privacy/pii-masking-openpii-1.5m"
TEMPLATE_SPLIT = "train"

# regen_train port: pii_masker read these relative to its repo root; they now point at its data directory.
DEFAULT_ATTRIBUTES_PATH = DATA_DIR / "src" / "openpii_attributes_by_script_language_label.json"
DEFAULT_PRIVASIS_DIR = PRIVASIS_DIR

DEFAULT_TEMPLATE_LANGUAGE = "en"
DEFAULT_SCRIPT = "Latn"
# Every language OpenPII carries, in descending row count. All are Latn except those listed below.
ALL_LANGUAGES = (
    "en",
    "fr",
    "de",
    "es",
    "it",
    "bg",
    "pl",
    "cs",
    "sk",
    "lt",
    "et",
    "sv",
    "lv",
    "hu",
    "el",
    "fi",
    "ro",
    "da",
    "sl",
    "sr",
    "hr",
    "nl",
    "pt",
    "ko",
    "vi",
    "ms",
    "zh",
    "ja",
    "id",
    "tl",
)
NON_LATIN_SCRIPT_BY_LANGUAGE = MappingProxyType(
    {"bg": "Cyrl", "el": "Grek", "ko": "Hang", "zh": "Hans", "ja": "Jpan"}
)

ENGLISH_LANGUAGES = ("en",)
NON_ENGLISH_LANGUAGES = tuple(lang for lang in ALL_LANGUAGES if lang != "en")
LANGUAGE_GROUPS = MappingProxyType(
    {
        "english": ENGLISH_LANGUAGES,
        "non-english": NON_ENGLISH_LANGUAGES,
        "non_english": NON_ENGLISH_LANGUAGES,
        "all": ALL_LANGUAGES,
    }
)

# Non-unique fillers: shared values across personas are acceptable, only diversity matters.
FILLER_LABELS = frozenset({"BUILDINGNUM", "STREET", "CITY", "ZIPCODE", "AGE"})

# A smaller unique pool cannot issue distinct values per persona; a smaller filler pool is near-constant.
MIN_UNIQUE_POOL_SIZE = 1000
MIN_FILLER_POOL_SIZE = 20
MIN_LABEL_SUPPLY = 50

DEFAULT_MIN_AGE = 18
DEFAULT_MAX_AGE = 90

# `id_number` is routed through these keywords on the profile's `id_type`.
ID_LABEL_BY_KEYWORD = (
    ("driver", "DRIVERLICENSENUM"),
    ("driving", "DRIVERLICENSENUM"),
    ("social security", "SOCIALNUM"),
    ("national insurance", "SOCIALNUM"),
)
DEFAULT_ID_LABEL = "IDCARDNUM"
