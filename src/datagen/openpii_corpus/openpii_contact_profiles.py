"""Contact profiles synthesized from OpenPII's cleaned per-language attribute pools.

Names, phones and credit cards are pool draws; the e-mail is rebuilt from the profile's own name on the domain of a
drawn pool address, the IP address is synthesized, and the gender is a stable hash of the profile id (OpenPII's SEX
pool is not tied to names). The same pools, merged across languages, backfill what Privasis profiles lack
(`pooled_fallback`).
"""

import json
from collections.abc import Mapping, Sequence
from itertools import chain
from pathlib import Path

import numpy as np

from ..common.paths import DATA_DIR
from ..synth_profiles.emails import load_email_mix
from .cleaning import clean_pools
from .constants import DEFAULT_SCRIPT, NON_LATIN_SCRIPT_BY_LANGUAGE
from .contact_profiles import (
    CONTACT_LABELS,
    IP_FIELD,
    ProfileSet,
    ProfileTally,
    contact_profile,
    draw_distinct,
    name_derived_email,
    synth_ipv4,
)
from .story_fill import sex_for

# Labels whose value must identify exactly one profile within a set.
UNIQUE_CONTACT_LABELS = ("EMAIL", "TELEPHONENUM", "CREDITCARDNUMBER")
# regen_train port: was repo-relative `data/src/...`; the memoized pools stay in pii_masker's data directory.
DEFAULT_CONTACT_POOL_CACHE = DATA_DIR / "src" / "openpii_contact_pools.json"
# Names are drawn with replacement from pools of thousands, so a collision run this long is vanishingly rare.
NAME_DRAW_ATTEMPTS = 64


def script_for(language: str) -> str:
    """OpenPII script a language is written in."""
    return NON_LATIN_SCRIPT_BY_LANGUAGE.get(language, DEFAULT_SCRIPT)


def load_contact_pools(
    attributes_path: Path,
    cache_path: Path = DEFAULT_CONTACT_POOL_CACHE,
) -> dict[str, dict[str, tuple[str, ...]]]:
    """Cleaned `language -> label -> values` pools for `CONTACT_LABELS`, memoized on disk.

    The cache is reused until the source file's size or mtime changes.
    """
    stat = attributes_path.stat()
    fingerprint = {
        "path": str(attributes_path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("source") == fingerprint:
            return {
                language: {
                    label: tuple(values) for label, values in sorted(labels.items())
                }
                for language, labels in sorted(cached["pools"].items())
            }

    cleaned = clean_pools(json.loads(attributes_path.read_text(encoding="utf-8")))
    pools = {
        language: kept
        for script, languages in sorted(cleaned.items())
        for language, labels in sorted(languages.items())
        if (
            kept := {
                label: labels[label] for label in CONTACT_LABELS if label in labels
            }
        )
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(
            {
                "source": fingerprint,
                "pools": {
                    lang: {lab: list(v) for lab, v in labels.items()}
                    for lang, labels in pools.items()
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return pools


def pooled_fallback(
    pool_by_language: Mapping[str, Mapping[str, Sequence[str]]], languages: Sequence[str]
) -> dict[str, tuple[str, ...]]:
    """Merge several languages' pools into one, for the values Privasis profiles cannot supply."""
    merged = {
        label: tuple(
            sorted(
                set(
                    chain.from_iterable(
                        pool_by_language.get(language, {}).get(label, ())
                        for language in languages
                    )
                )
            )
        )
        for label in CONTACT_LABELS
    }
    missing = [label for label, values in merged.items() if not values]
    if missing:
        raise RuntimeError(f"no cleaned values for {missing} across {list(languages)}")
    return merged


def _language_capacity(labels: Mapping[str, Sequence[str]]) -> int:
    """How many profiles a language's pools can supply with all unique fields distinct."""
    if not all(label in labels for label in CONTACT_LABELS):
        return 0
    return min(len(labels[label]) for label in UNIQUE_CONTACT_LABELS)


def allocate_per_language(
    languages: Sequence[str],
    total: int,
    pool_by_language: Mapping[str, Mapping[str, Sequence[str]]],
) -> dict[str, int]:
    """Split `total` profiles evenly across `languages`, redistributing any language's shortfall.

    A language that cannot cover its share keeps what it can; the rest moves to languages with spare capacity.
    """
    capacity_by_language = {
        language: _language_capacity(pool_by_language.get(language, {}))
        for language in languages
    }
    usable = [language for language in languages if capacity_by_language[language] > 0]
    if not usable:
        raise RuntimeError("no requested language has complete contact pools")
    if sum(capacity_by_language[language] for language in usable) < total:
        raise RuntimeError(
            f"requested {total:,} profiles but the pools supply at most "
            f"{sum(capacity_by_language[language] for language in usable):,}"
        )
    # Per-language capacities double-count values shared between languages; the union is the real bound.
    for label in UNIQUE_CONTACT_LABELS:
        union = len(
            set().union(
                *(set(pool_by_language[language].get(label, ())) for language in usable)
            )
        )
        if union < total:
            raise RuntimeError(
                f"requested {total:,} profiles but only {union:,} distinct {label} values exist "
                f"across {list(usable)}"
            )

    share, remainder = divmod(total, len(usable))
    allocated = {
        language: min(
            capacity_by_language[language], share + (1 if i < remainder else 0)
        )
        for i, language in enumerate(usable)
    }
    # One pass is enough because the total is known to fit.
    while (missing := total - sum(allocated.values())) > 0:
        spare = [
            lang for lang in usable if allocated[lang] < capacity_by_language[lang]
        ]
        if not spare:
            raise RuntimeError(
                f"cannot place {missing:,} profiles: every language is at capacity"
            )
        for language in spare:
            if missing <= 0:
                break
            take = min(missing, capacity_by_language[language] - allocated[language])
            allocated[language] += take
            missing -= take
    return allocated


def _draw_unique_values(
    pool_by_language: Mapping[str, Mapping[str, Sequence[str]]],
    allocated: Mapping[str, int],
    languages: Sequence[str],
    rng: np.random.Generator,
) -> dict[str, dict[str, list[str]]]:
    """Every language's `allocated` distinct values per unique label, distinct across languages too."""
    # Shared across languages, because the per-language pools overlap.
    used_by_label: dict[str, set[str]] = {label: set() for label in UNIQUE_CONTACT_LABELS}
    # Scarcest language first, so a small pool claims its shared values before a large one drains them.
    draw_order = sorted(
        (language for language in languages if allocated.get(language, 0) > 0),
        key=lambda language: (_language_capacity(pool_by_language[language]), language),
    )
    return {
        language: {
            label: draw_distinct(
                pool_by_language[language][label],
                allocated[language],
                rng,
                used_by_label[label],
            )
            for label in UNIQUE_CONTACT_LABELS
        }
        for language in draw_order
    }


def _draw_full_name(
    given_pool: Sequence[str],
    surname_pool: Sequence[str],
    used_names: set[str],
    rng: np.random.Generator,
    language: str,
) -> tuple[str, str]:
    for _ in range(NAME_DRAW_ATTEMPTS):
        given = str(given_pool[int(rng.integers(len(given_pool)))])
        surname = str(surname_pool[int(rng.integers(len(surname_pool)))])
        if f"{given} {surname}" not in used_names:
            return given, surname
    raise RuntimeError(f"exhausted unique full names for {language}")


def openpii_profiles(
    pool_by_language: Mapping[str, Mapping[str, Sequence[str]]],
    languages: Sequence[str],
    total: int,
    rng: np.random.Generator,
    group: str,
) -> tuple[list[dict[str, object]], ProfileTally]:
    """Synthesize contact profiles from OpenPII's cleaned per-language attribute pools."""
    allocated = allocate_per_language(languages, total, pool_by_language)
    email_mix = load_email_mix()
    built = ProfileSet()
    used_ips: set[str] = set()
    drawn_by_language = _draw_unique_values(pool_by_language, allocated, languages, rng)
    # Reserving every pool address up front keeps name-derived e-mails from colliding with later pool addresses.
    used_emails = {
        str(email) for drawn in drawn_by_language.values() for email in drawn["EMAIL"]
    }

    for language in languages:
        count = allocated.get(language, 0)
        if count == 0:
            continue
        labels = pool_by_language[language]
        drawn_by_label = drawn_by_language[language]
        for index in range(count):
            built.tally.candidates_examined += 1
            given, surname = _draw_full_name(labels["GIVENNAME"], labels["SURNAME"], built.names, rng, language)
            profile_id = f"openpii_{language}_{index:05d}"
            pool_email = str(drawn_by_label["EMAIL"][index])
            email = name_derived_email(
                profile_id, given, surname, pool_email.rsplit("@", 1)[1], used_emails,
                mix=email_mix, language=language,
            )
            if email is not None:
                used_emails.add(email)
            built.add(contact_profile(
                profile_id,
                source="openpii",
                group=group,
                language=language,
                script=script_for(language),
                given_name=given,
                last_name=surname,
                # OpenPII's SEX pool is not tied to names, so the gender is a stable hash of the id.
                sex=sex_for({"profile_id": profile_id}),
                email=email or pool_email,
                phone_number=drawn_by_label["TELEPHONENUM"][index],
                credit_card_number=drawn_by_label["CREDITCARDNUMBER"][index],
                ip=synth_ipv4(rng, used_ips),
                synthesized=[IP_FIELD] if email is None else ["email", IP_FIELD],
            ))
    return built.profiles, built.tally
