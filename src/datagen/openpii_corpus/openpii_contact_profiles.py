"""Contact profiles synthesized from OpenPII's cleaned per-language attribute pools.

Names, phones and credit cards are pool draws; the e-mail is rebuilt from the profile's own name on the domain of a
drawn pool address, the IP address is synthesized, and the gender is a stable hash of the profile id (OpenPII's SEX
pool is not tied to names). The same pools, merged across languages, backfill what Privasis profiles lack.
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from ..common.paths import DATA_DIR
from ..synth_profiles.emails import load_email_mix
from .cleaning import clean_pools
from .constants import DEFAULT_SCRIPT, NON_LATIN_SCRIPT_BY_LANGUAGE
from .contact_profiles import (
    CONTACT_LABELS, IP_FIELD, ProfileSet, ProfileTally, contact_profile, draw_distinct, name_derived_email, synth_ipv4,
)
from .story_fill import sex_for

# Labels whose value must identify exactly one profile within a set.
UNIQUE_CONTACT_LABELS = ("EMAIL", "TELEPHONENUM", "CREDITCARDNUMBER")
DEFAULT_CONTACT_POOL_CACHE = DATA_DIR / "src" / "openpii_contact_pools.json"
# Names are drawn with replacement from pools of thousands, so a collision run this long is vanishingly rare.
NAME_DRAW_ATTEMPTS = 64

LanguagePools = Mapping[str, Mapping[str, Sequence[str]]]


def load_contact_pools(
    attributes_path: Path, cache_path: Path = DEFAULT_CONTACT_POOL_CACHE
) -> dict[str, dict[str, tuple[str, ...]]]:
    """Cleaned `language -> label -> values` pools for `CONTACT_LABELS`, memoized until the source file changes."""
    stat = attributes_path.stat()
    fingerprint = {"path": str(attributes_path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("source") == fingerprint:
            return {
                language: {label: tuple(values) for label, values in sorted(labels.items())}
                for language, labels in sorted(cached["pools"].items())
            }
    cleaned = clean_pools(json.loads(attributes_path.read_text(encoding="utf-8")))
    pools = {
        language: kept
        for _, languages in sorted(cleaned.items())
        for language, labels in sorted(languages.items())
        if (kept := {label: labels[label] for label in CONTACT_LABELS if label in labels})
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    lists = {language: {label: list(values) for label, values in labels.items()} for language, labels in pools.items()}
    cache_path.write_text(json.dumps({"source": fingerprint, "pools": lists}, ensure_ascii=False), encoding="utf-8")
    return pools


def pooled_fallback(pool_by_language: LanguagePools, languages: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """Merge several languages' pools into one, for the values Privasis profiles cannot supply."""
    pools = [pool_by_language.get(language, {}) for language in languages]
    merged = {
        label: tuple(sorted({value for pool in pools for value in pool.get(label, ())})) for label in CONTACT_LABELS
    }
    if missing := [label for label, values in merged.items() if not values]:
        raise RuntimeError(f"no cleaned values for {missing} across {list(languages)}")
    return merged


def _language_capacity(labels: Mapping[str, Sequence[str]]) -> int:
    """How many profiles a language's pools can supply with all unique fields distinct."""
    if not all(label in labels for label in CONTACT_LABELS):
        return 0
    return min(len(labels[label]) for label in UNIQUE_CONTACT_LABELS)


def allocate_per_language(languages: Sequence[str], total: int, pool_by_language: LanguagePools) -> dict[str, int]:
    """Split `total` evenly across `languages`; a language's shortfall moves to languages with spare capacity."""
    capacity = {language: _language_capacity(pool_by_language.get(language, {})) for language in languages}
    usable = [language for language in languages if capacity[language] > 0]
    if not usable:
        raise RuntimeError("no requested language has complete contact pools")
    if (supply := sum(capacity[language] for language in usable)) < total:
        raise RuntimeError(f"requested {total:,} profiles but the pools supply at most {supply:,}")
    # Per-language capacities double-count values shared between languages; the union is the real bound.
    for label in UNIQUE_CONTACT_LABELS:
        union = len({value for language in usable for value in pool_by_language[language].get(label, ())})
        if union < total:
            raise RuntimeError(
                f"requested {total:,} profiles but only {union:,} distinct {label} values exist across {list(usable)}"
            )
    share, remainder = divmod(total, len(usable))
    allocated = {
        language: min(capacity[language], share + (1 if i < remainder else 0)) for i, language in enumerate(usable)
    }
    while (missing := total - sum(allocated.values())) > 0:
        spare = [language for language in usable if allocated[language] < capacity[language]]
        if not spare:
            raise RuntimeError(f"cannot place {missing:,} profiles: every language is at capacity")
        for language in spare:
            if missing <= 0:
                break
            take = min(missing, capacity[language] - allocated[language])
            allocated[language] += take
            missing -= take
    return allocated


def openpii_profiles(
    pool_by_language: LanguagePools, languages: Sequence[str], total: int, rng: np.random.Generator, group: str
) -> tuple[list[dict[str, object]], ProfileTally]:
    """Synthesize contact profiles from OpenPII's cleaned per-language attribute pools."""
    allocated = allocate_per_language(languages, total, pool_by_language)
    email_mix = load_email_mix()
    built = ProfileSet()
    used_ips: set[str] = set()
    # Unique values are distinct across languages too, since the per-language pools overlap. The scarcest language
    # draws first, so a small pool claims its shared values before a large one drains them.
    used_by_label: dict[str, set[str]] = {label: set() for label in UNIQUE_CONTACT_LABELS}
    draw_order = sorted(
        (language for language in languages if allocated.get(language, 0) > 0),
        key=lambda language: (_language_capacity(pool_by_language[language]), language),
    )
    drawn_by_language = {
        language: {
            label: draw_distinct(pool_by_language[language][label], allocated[language], rng, used_by_label[label])
            for label in UNIQUE_CONTACT_LABELS
        }
        for language in draw_order
    }
    # Reserving every pool address up front keeps name-derived e-mails from colliding with later pool addresses.
    used_emails = {str(email) for drawn in drawn_by_language.values() for email in drawn["EMAIL"]}

    for language in languages:
        labels = pool_by_language.get(language, {})
        for index in range(allocated.get(language, 0)):
            built.tally.candidates_examined += 1
            for _ in range(NAME_DRAW_ATTEMPTS):
                given = str(labels["GIVENNAME"][int(rng.integers(len(labels["GIVENNAME"])))])
                surname = str(labels["SURNAME"][int(rng.integers(len(labels["SURNAME"])))])
                if f"{given} {surname}" not in built.used["name"]:
                    break
            else:
                raise RuntimeError(f"exhausted unique full names for {language}")
            profile_id = f"openpii_{language}_{index:05d}"
            drawn = drawn_by_language[language]
            pool_email = str(drawn["EMAIL"][index])
            email = name_derived_email(
                profile_id, given, surname, pool_email.rsplit("@", 1)[1], used_emails, mix=email_mix, language=language
            )
            if email is not None:
                used_emails.add(email)
            built.add(contact_profile(
                profile_id, source="openpii", group=group, language=language,
                script=NON_LATIN_SCRIPT_BY_LANGUAGE.get(language, DEFAULT_SCRIPT), given_name=given, last_name=surname,
                sex=sex_for({"profile_id": profile_id}), email=email or pool_email,
                phone_number=drawn["TELEPHONENUM"][index], credit_card_number=drawn["CREDITCARDNUMBER"][index],
                ip=synth_ipv4(rng, used_ips), synthesized=[IP_FIELD] if email is None else ["email", IP_FIELD],
            ))
    return built.profiles, built.tally
