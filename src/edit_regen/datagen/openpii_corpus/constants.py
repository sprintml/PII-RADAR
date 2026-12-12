"""OpenPII's language table and the default input locations of the contact-profile builders."""

from types import MappingProxyType

from ..common.paths import DATA_DIR, PRIVASIS_DIR

# regen_train port: pii_masker read these relative to its repo root; they now point at its data directory.
DEFAULT_ATTRIBUTES_PATH = DATA_DIR / "src" / "openpii_attributes_by_script_language_label.json"
DEFAULT_PRIVASIS_DIR = PRIVASIS_DIR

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
