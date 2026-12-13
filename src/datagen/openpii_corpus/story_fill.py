"""Placeholder tables and the filler that turns a story template into one profile's story.

Templates carry the five PII placeholders a contact profile supplies plus pronoun placeholders that need a grammatical
gender; the gender comes from the source profile where there is one and from a deterministic per-profile draw
otherwise, never from the name.
"""

import hashlib
from collections.abc import Iterable, Mapping
from itertools import islice
from pathlib import Path

from ..synth_profiles.constants import SEX_VALUES, SEX_WEIGHTS

FIELD_BY_PII_PLACEHOLDER = {
    "[NAME]": "name", "[EMAIL]": "email", "[PHONE]": "phone_number", "[IP]": "ip_address",
    "[CREDIT_CARD]": "credit_card_number",
}
PRONOUN_FORMS = (
    "SUBJECT_PRONOUN", "OBJECT_PRONOUN", "POSSESSIVE_DETERMINER", "POSSESSIVE_PRONOUN", "REFLEXIVE_PRONOUN"
)
WORDS_BY_SEX = {
    "female": ("she", "her", "her", "hers", "herself"),
    "male": ("he", "him", "his", "his", "himself"),
    "non-binary": ("they", "them", "their", "theirs", "themselves"),
}
# Placeholder -> word per sex, the `_WITH_LARGE` variant carrying the sentence-initial capital.
PRONOUNS_BY_GENDER = {
    sex: {
        placeholder: text
        for form, word in zip(PRONOUN_FORMS, words)
        for placeholder, text in ((f"[{form}]", word), (f"[{form}_WITH_LARGE]", word.capitalize()))
    }
    for sex, words in WORDS_BY_SEX.items()
}
KNOWN_PLACEHOLDERS = (*FIELD_BY_PII_PLACEHOLDER, *PRONOUNS_BY_GENDER["female"])


def sex_for(profile: Mapping[str, object]) -> str:
    """The profile's own gender, or one drawn from a hash of `profile_id`, so it is the same in any order or run."""
    declared = str(profile.get("sex", "")).strip().lower()
    if declared in WORDS_BY_SEX:
        return declared
    digest = hashlib.blake2b(str(profile["profile_id"]).encode("utf-8"), digest_size=8).digest()
    draw = int.from_bytes(digest, "big") / 2**64
    cumulative = 0.0
    for candidate, weight in zip(SEX_VALUES, SEX_WEIGHTS):
        cumulative += weight
        if draw < cumulative:
            return candidate
    return SEX_VALUES[-1]


def load_templates(stories_paths: Iterable[Path]) -> tuple[list[str], int]:
    """Unique valid template lines across the files, in order, plus the number dropped.

    Valid: each PII placeholder exactly once, and no bracket left once the known placeholders are stripped.
    """
    templates: dict[str, None] = {}
    dropped = 0
    for path in stories_paths:
        for line in filter(None, (line.strip() for line in path.read_text(encoding="utf-8").splitlines())):
            stripped = line
            for placeholder in KNOWN_PLACEHOLDERS:
                stripped = stripped.replace(placeholder, "")
            valid = all(line.count(pii) == 1 for pii in FIELD_BY_PII_PLACEHOLDER)
            if valid and "[" not in stripped and "]" not in stripped and line not in templates:
                templates[line] = None
            else:
                dropped += 1
    return list(templates), dropped


def fill_stories(
    templates: list[str], users: Mapping[str, Mapping[str, object]], *, unique_templates: bool = False
) -> list[dict[str, str]]:
    """Fill template `i % len(templates)` with user `i`'s PII (verbatim, never reformatted) and pronouns.

    With `unique_templates` the users past the end of the template list get no story, so no template is ever told
    twice with a second identity.
    """
    records: list[dict[str, str]] = []
    assigned = islice(users.items(), len(templates)) if unique_templates else users.items()
    for i, (user_id, user) in enumerate(assigned):
        template = text = templates[i % len(templates)]
        for placeholder, field_name in FIELD_BY_PII_PLACEHOLDER.items():
            text = text.replace(placeholder, str(user[field_name]))
        for placeholder, word in PRONOUNS_BY_GENDER[sex_for(user)].items():
            text = text.replace(placeholder, word)
        assert "[" not in text and "]" not in text, f"Unresolved placeholder for user {user_id}: {text}"
        records.append({"user_id": user_id, "template": template, "text": text})
    return records
