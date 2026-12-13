"""Placeholder tables and the filler that turns a story template into one profile's story.

Templates carry the five PII placeholders a contact profile supplies plus pronoun placeholders that
need a grammatical gender; the gender comes from the source profile where there is one and from a
deterministic per-profile draw otherwise, never from the name.
"""

import hashlib
from collections.abc import Iterable, Mapping
from itertools import islice
from pathlib import Path

FIELD_BY_PII_PLACEHOLDER = {
    "[NAME]": "name",
    "[EMAIL]": "email",
    "[PHONE]": "phone_number",
    "[IP]": "ip_address",
    "[CREDIT_CARD]": "credit_card_number",
}
STORY_PII_PLACEHOLDERS = tuple(FIELD_BY_PII_PLACEHOLDER)


# Grammatical genders, weighted to the Privasis-Zero source distribution (~60 / 39 / 1) so the
# OpenPII sets, whose sources carry no usable gender, stay comparable with the Privasis ones.
SEXES = ("female", "male", "non-binary")
SEX_WEIGHTS = (0.60, 0.39, 0.01)

PRONOUN_FORMS = (
    "SUBJECT_PRONOUN",
    "OBJECT_PRONOUN",
    "POSSESSIVE_DETERMINER",
    "POSSESSIVE_PRONOUN",
    "REFLEXIVE_PRONOUN",
)
WORDS_BY_SEX = {
    "female": ("she", "her", "her", "hers", "herself"),
    "male": ("he", "him", "his", "his", "himself"),
    "non-binary": ("they", "them", "their", "theirs", "themselves"),
}


def _pronoun_map(words: tuple[str, ...]) -> dict[str, str]:
    """Placeholder -> word, with the `_WITH_LARGE` variant carrying the sentence-initial capital."""
    return {
        placeholder: word
        for form, word in zip(PRONOUN_FORMS, words)
        for placeholder, word in (
            (f"[{form}]", word),
            (f"[{form}_WITH_LARGE]", word.capitalize()),
        )
    }


PRONOUNS_BY_GENDER = {sex: _pronoun_map(words) for sex, words in WORDS_BY_SEX.items()}


def sex_for(profile: Mapping[str, object]) -> str:
    """The profile's own gender, or a stable one derived from its id.

    The draw is a hash of `profile_id`, so the same profile gets the same pronouns in any order or run.
    """
    declared = str(profile.get("sex", "")).strip().lower()
    if declared in WORDS_BY_SEX:
        return declared
    digest = hashlib.blake2b(
        str(profile["profile_id"]).encode("utf-8"), digest_size=8
    ).digest()
    draw = int.from_bytes(digest, "big") / 2**64
    cumulative = 0.0
    for candidate, weight in zip(SEXES, SEX_WEIGHTS):
        cumulative += weight
        if draw < cumulative:
            return candidate
    return SEXES[-1]


def fill_story_template(template: str, profile: Mapping[str, object]) -> str:
    """Substitute one profile's PII (verbatim, never reformatted) and pronouns into a story template."""
    text = template
    for placeholder, field_name in FIELD_BY_PII_PLACEHOLDER.items():
        text = text.replace(placeholder, str(profile[field_name]))
    for placeholder, word in PRONOUNS_BY_GENDER[sex_for(profile)].items():
        text = text.replace(placeholder, word)
    return text


KNOWN_PLACEHOLDERS: tuple[str, ...] = STORY_PII_PLACEHOLDERS + tuple(PRONOUNS_BY_GENDER["female"])


def is_valid_template(template: str) -> bool:
    """Each PII placeholder exactly once, and no bracket left once the known placeholders are stripped."""
    if any(template.count(pii) != 1 for pii in STORY_PII_PLACEHOLDERS):
        return False
    stripped = template
    for placeholder in KNOWN_PLACEHOLDERS:
        stripped = stripped.replace(placeholder, "")
    return "[" not in stripped and "]" not in stripped


def load_templates(stories_paths: Iterable[Path]) -> tuple[list[str], int]:
    """Unique valid template lines across the files, in order, plus the number dropped."""
    templates: list[str] = []
    seen: set[str] = set()
    dropped = 0
    for path in stories_paths:
        for line in (line.strip() for line in path.read_text(encoding="utf-8").splitlines()):
            if not line:
                continue
            if is_valid_template(line) and line not in seen:
                seen.add(line)
                templates.append(line)
            else:
                dropped += 1
    return templates, dropped


def fill_stories(
    templates: list[str],
    users: Mapping[str, Mapping[str, object]],
    *,
    unique_templates: bool = False,
) -> list[dict[str, str]]:
    """Assign template `i % len(templates)` to user `i` and fill it with that user's data.

    With `unique_templates` the surplus users past the end of the template list get no story, so no
    template is ever told twice with a second identity.
    """
    records: list[dict[str, str]] = []
    assigned = islice(users.items(), len(templates)) if unique_templates else users.items()
    for i, (user_id, user) in enumerate(assigned):
        template = templates[i % len(templates)]
        text = fill_story_template(template, user)
        assert "[" not in text and "]" not in text, f"Unresolved placeholder for user {user_id}: {text}"
        records.append({"user_id": user_id, "template": template, "text": text})
    return records
