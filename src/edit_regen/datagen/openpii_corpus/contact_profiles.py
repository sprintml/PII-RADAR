"""Standalone contact profiles: one identity per record, no documents and no gold spans.

Each profile carries e-mail, given name + last name, IP address, credit card number and phone number,
for the four sets `{openpii, privasis} x {english, non_english}`. Values follow the document corpora's
sources and cleaning rules, except that IP addresses are synthesized, Privasis credit cards (and
colliding Privasis phones) come from the OpenPII pools, and OpenPII e-mails are rebuilt from the
profile's own name on the pool address's domain. Uniqueness is exact-value, not substring-strict.
"""

import json
import os
from collections.abc import Iterator, Mapping, Sequence
from itertools import chain
from dataclasses import dataclass, field
from datetime import date, timedelta
from ipaddress import IPv4Address, ip_address
from pathlib import Path

import numpy as np

from ..common.hashing import derive_seed
from ..common.jsonl import read_jsonl, write_jsonl
from ..common.labels import CONTACT_FIELD_BY_LABEL as FIELD_BY_LABEL, PRIVASIS_KEY_BY_LABEL
from ..common.paths import DATA_DIR
from ..common.paths import PROFILES_DIR as DEFAULT_PROFILES_DIR  # noqa: F401
from ..common.text import ascii_name_token
from ..synth_profiles.emails import UNIQUIFIER_SPACE, EmailMix, load_email_mix, plan_local_part
from .cleaning import clean_pools, clean_value
from .constants import NON_ENGLISH_LANGUAGES, NON_LATIN_SCRIPT_BY_LANGUAGE
from .story_fill import sex_for

CONTACT_LABELS = tuple(FIELD_BY_LABEL)
# Labels whose value must identify exactly one profile within a set.
UNIQUE_CONTACT_LABELS = ("EMAIL", "TELEPHONENUM", "CREDITCARDNUMBER")
IP_FIELD = "ip_address"
# regen_train port: was repo-relative `data/src/...`; the memoized pools stay in pii_masker's data directory.
DEFAULT_CONTACT_POOL_CACHE = DATA_DIR / "src" / "openpii_contact_pools.json"
DEFAULT_N_PROFILES = 25_000
# Names are drawn with replacement from pools of thousands, so a collision run this long is vanishingly rare.
NAME_DRAW_ATTEMPTS = 64
# Bytes read per step when streaming a multi-hundred-MB JSON array of corpus rows.
STREAM_CHUNK_BYTES = 8 << 20
MAX_REPORTED_FAILURES = 50


# Bounds of the hash-derived pseudo birth year feeding e-mail digit runs; no DOB field exists to contradict it.
EMAIL_BIRTH_MIN_AGE = 18
EMAIL_BIRTH_MAX_AGE = 77
EMAIL_BIRTH_REFERENCE_YEAR = 2026


def script_for(language: str) -> str:
    """OpenPII script a language is written in."""
    return NON_LATIN_SCRIPT_BY_LANGUAGE.get(language, "Latn")


def _pseudo_birthdate(profile_id: str) -> date:
    """A stable, plausible birth date for a record that carries none; only the e-mail digit runs read it."""
    span = EMAIL_BIRTH_MAX_AGE - EMAIL_BIRTH_MIN_AGE + 1
    age = EMAIL_BIRTH_MIN_AGE + derive_seed("contact-email-age", profile_id) % span
    day_of_year = derive_seed("contact-email-day", profile_id) % 365
    return date(EMAIL_BIRTH_REFERENCE_YEAR - age, 1, 1) + timedelta(days=day_of_year)


def name_derived_email(
    profile_id: str,
    given: str,
    surname: str,
    domain: str,
    used: set[str],
    *,
    mix: EmailMix,
    language: str = "en",
) -> str | None:
    """E-mail whose localpart is built from the profile's name, on the pool address's domain.

    Shape and decoration are sampled from the measured reference mix; on contention the plan's digit
    ladder is walked until an address absent from `used` turns up. Every draw is hash-derived from
    `profile_id`, so the shared RNG stream is untouched. Returns None when either name part folds to
    nothing ASCII.
    """
    given_token, surname_token = ascii_name_token(given), ascii_name_token(surname)
    if not given_token or not surname_token:
        return None
    plan = plan_local_part(
        profile_id,
        given=given_token,
        family=surname_token,
        born=_pseudo_birthdate(profile_id),
        unique=derive_seed("contact-email-unique", profile_id) % UNIQUIFIER_SPACE,
        mix=mix,
        # The profile has a language, not a region; `cell` falls back to the pooled row where none matches.
        cell=mix.cell(language.upper(), domain),
        salt="contact-profiles",
    )
    for digits in plan.options():
        email = f"{plan.assemble(digits)}@{domain}"
        if email not in used:
            return email
    raise AssertionError("unreachable: the digit ladder is infinite")


def draw_distinct(
    values: Sequence[str],
    k: int,
    rng: np.random.Generator,
    used: set[str],
) -> list[str]:
    """Take `k` values absent from `used`, in a seed-determined order, adding them to `used`.

    `used` is shared across languages because the per-language pools overlap.
    """
    drawn: list[str] = []
    for index in rng.permutation(len(values)):
        value = str(values[int(index)])
        if value in used:
            continue
        drawn.append(value)
        used.add(value)
        if len(drawn) == k:
            return drawn
    raise ValueError(
        f"pool of {len(values)} values supplied only {len(drawn)} of {k} unused ones"
    )


def draw_without_replacement(
    values: Sequence[str], k: int, rng: np.random.Generator
) -> list[str]:
    """Take `k` distinct values in a seed-determined order; raises when the pool is too small."""
    if k > len(values):
        raise ValueError(
            f"pool of {len(values)} values cannot supply {k} distinct ones"
        )
    return draw_distinct(values, k, rng, set())


def synth_ipv4(rng: np.random.Generator, used: set[str]) -> str:
    """Draw an unused, globally routable IPv4 address.

    `IPv4Address.is_global` rejects private, loopback, link-local, shared, benchmarking, multicast,
    reserved and documentation blocks.
    """
    while True:
        address = IPv4Address(int(rng.integers(1 << 32)))
        if address.is_global and str(address) not in used:
            used.add(str(address))
            return str(address)


@dataclass
class ProfileTally:
    """Per-set counters carried into the metadata sidecar."""

    profiles_by_language: dict[str, int] = field(default_factory=dict)
    synthesized_by_field: dict[str, int] = field(default_factory=dict)
    rejected_by_reason: dict[str, int] = field(default_factory=dict)
    candidates_examined: int = 0

    def count_profile(self, language: str, synthesized: Sequence[str]) -> None:
        self.profiles_by_language[language] = (
            self.profiles_by_language.get(language, 0) + 1
        )
        for name in synthesized:
            self.synthesized_by_field[name] = self.synthesized_by_field.get(name, 0) + 1

    def reject(self, reason: str) -> None:
        self.rejected_by_reason[reason] = self.rejected_by_reason.get(reason, 0) + 1

    def as_dict(self) -> dict[str, object]:
        return {
            "candidates_examined": self.candidates_examined,
            "profiles_by_language": dict(sorted(self.profiles_by_language.items())),
            "synthesized_by_field": dict(sorted(self.synthesized_by_field.items())),
            "rejected_by_reason": dict(sorted(self.rejected_by_reason.items())),
        }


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

    raw_pools = json.loads(attributes_path.read_text(encoding="utf-8"))
    cleaned, _report = clean_pools(raw_pools)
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


def language_capacity(labels: Mapping[str, Sequence[str]]) -> int:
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
        language: language_capacity(pool_by_language.get(language, {}))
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
    tally = ProfileTally()
    used_ips: set[str] = set()
    used_names: set[str] = set()
    # Shared across languages, because the per-language pools overlap.
    used_by_label: dict[str, set[str]] = {
        label: set() for label in UNIQUE_CONTACT_LABELS
    }
    profiles: list[dict[str, object]] = []

    # Scarcest language first, so a small pool claims its shared values before a large one drains them.
    draw_order = sorted(
        (language for language in languages if allocated.get(language, 0) > 0),
        key=lambda language: (language_capacity(pool_by_language[language]), language),
    )
    drawn_by_language = {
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
        given_pool, surname_pool = labels["GIVENNAME"], labels["SURNAME"]

        for index in range(count):
            tally.candidates_examined += 1
            for _ in range(NAME_DRAW_ATTEMPTS):
                given = str(given_pool[int(rng.integers(len(given_pool)))])
                surname = str(surname_pool[int(rng.integers(len(surname_pool)))])
                if f"{given} {surname}" not in used_names:
                    break
            else:
                raise RuntimeError(f"exhausted unique full names for {language}")
            used_names.add(f"{given} {surname}")

            profile_id = f"openpii_{language}_{index:05d}"
            pool_email = str(drawn_by_label["EMAIL"][index])
            email = name_derived_email(
                profile_id, given, surname, pool_email.rsplit("@", 1)[1], used_emails,
                mix=email_mix, language=language,
            )
            if email is not None:
                used_emails.add(email)
            record = {
                "profile_id": profile_id,
                "source": "openpii",
                "group": group,
                "language": language,
                "script": script_for(language),
                "given_name": given,
                "last_name": surname,
                "name": f"{given} {surname}",
                # OpenPII's SEX pool is not tied to names, so the gender is a stable hash of the id.
                "sex": sex_for({"profile_id": profile_id}),
                **{
                    FIELD_BY_LABEL[label]: drawn_by_label[label][index]
                    for label in UNIQUE_CONTACT_LABELS
                },
                "email": email or pool_email,
                IP_FIELD: synth_ipv4(rng, used_ips),
                "synthesized": (
                    [IP_FIELD] if email is None else sorted(["email", IP_FIELD])
                ),
            }
            profiles.append(record)
            tally.count_profile(language, record["synthesized"])
    return profiles, tally


def _iter_json_array_objects(path: Path) -> Iterator[dict[str, object]]:
    """Yield the objects of a JSON array too large to parse in one piece.

    The read position is an index into the buffer; re-slicing after every object would copy the buffer per object.
    """
    decoder = json.JSONDecoder()
    buffer = ""
    position = 0
    started = False
    with path.open(encoding="utf-8") as handle:
        while True:
            chunk = handle.read(STREAM_CHUNK_BYTES)
            buffer = buffer[position:] + chunk
            position = 0
            if not started:
                stripped = buffer.lstrip()
                if not stripped:
                    if not chunk:
                        return
                    buffer = stripped
                    continue
                if not stripped.startswith("["):
                    raise ValueError(f"{path} is not a JSON array")
                buffer, started = stripped[1:], True
            while True:
                while position < len(buffer) and buffer[position] in " \t\r\n,":
                    position += 1
                if position >= len(buffer) or buffer[position] == "]":
                    break
                try:
                    obj, position = decoder.raw_decode(buffer, position)
                except ValueError:
                    # The object is cut off at the chunk boundary; read more before retrying.
                    break
                else:
                    yield obj
            if not chunk:
                return


def load_privasis_profiles(path: Path) -> dict[str, dict[str, object]]:
    """Load `record_id -> profile` from either on-disk Privasis shape, caching the expensive one.

    Accepts a `{record_id: profile}` mapping (`*_profiles.json`) or a JSON array of raw corpus rows whose
    `row["profile"]` is a JSON string wrapping `{"profile": {...}}`; arrays are streamed and cached next
    to the source as `<stem>_profiles.json`.
    """
    with path.open(encoding="utf-8") as handle:
        first = handle.read(1)
    if first == "{":
        return json.loads(path.read_text(encoding="utf-8"))
    if first != "[":
        raise ValueError(f"{path} is neither a profile mapping nor a JSON array")

    cache_path = path.with_name(f"{path.stem}_profiles.json")
    if cache_path.exists() and cache_path.stat().st_mtime_ns >= path.stat().st_mtime_ns:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    profile_by_id: dict[str, dict[str, object]] = {}
    for row in _iter_json_array_objects(path):
        record_id = row.get("id")
        raw_profile = row.get("profile")
        if not record_id or not isinstance(raw_profile, str):
            continue
        try:
            profile = json.loads(raw_profile).get("profile")
        except json.JSONDecodeError:
            continue
        if isinstance(profile, dict):
            profile_by_id[str(record_id)] = profile
    # Write via a temporary file so an interrupted run never leaves a truncated cache behind.
    temporary = cache_path.with_suffix(".json.partial")
    temporary.write_text(
        json.dumps(profile_by_id, ensure_ascii=False), encoding="utf-8"
    )
    os.replace(temporary, cache_path)
    return profile_by_id


def privasis_profiles(
    profile_by_id: Mapping[str, Mapping[str, object]],
    fallback_pools: Mapping[str, Sequence[str]],
    total: int,
    rng: np.random.Generator,
    group: str,
    profile_language: str,
) -> tuple[list[dict[str, object]], ProfileTally]:
    """Build contact profiles from Privasis-Zero profiles, backfilling what the source lacks.

    `fallback_pools` supplies every credit card and the phone of any profile whose own number was taken;
    `profile_language` "en" forces ASCII names, anything else accepts every script.
    """
    profile_script = "Latn" if profile_language == "en" else "Any"
    # Phones are only needed for collisions, but the source recycles numbers heavily, so reserve a full queue.
    card_queue = draw_without_replacement(
        fallback_pools["CREDITCARDNUMBER"], total, rng
    )
    phone_queue = draw_without_replacement(fallback_pools["TELEPHONENUM"], total, rng)
    card_cursor = phone_cursor = 0

    tally = ProfileTally()
    used_ips: set[str] = set()
    used_names: set[str] = set()
    used_by_field: dict[str, set[str]] = {
        field_name: set() for field_name in ("email", "phone_number")
    }
    profiles: list[dict[str, object]] = []

    record_ids = sorted(profile_by_id)
    for position in rng.permutation(len(record_ids)):
        if len(profiles) >= total:
            break
        record_id = record_ids[int(position)]
        profile = profile_by_id[record_id]
        tally.candidates_examined += 1

        cleaned_by_label = {
            label: (
                None
                if (raw := profile.get(key)) in (None, "")
                else clean_value(label, raw, profile_language, profile_script)
            )
            for label, key in PRIVASIS_KEY_BY_LABEL.items()
        }
        if cleaned_by_label["GIVENNAME"] is None or cleaned_by_label["SURNAME"] is None:
            tally.reject("name_failed_cleaning")
            continue
        if cleaned_by_label["EMAIL"] is None:
            tally.reject("email_failed_cleaning")
            continue
        full_name = f"{cleaned_by_label['GIVENNAME']} {cleaned_by_label['SURNAME']}"
        if full_name in used_names:
            tally.reject("duplicate_name")
            continue
        if cleaned_by_label["EMAIL"] in used_by_field["email"]:
            tally.reject("duplicate_email")
            continue

        synthesized = [IP_FIELD, "credit_card_number"]
        phone = cleaned_by_label["TELEPHONENUM"]
        if phone is None or phone in used_by_field["phone_number"]:
            while (
                phone_cursor < len(phone_queue)
                and phone_queue[phone_cursor] in used_by_field["phone_number"]
            ):
                phone_cursor += 1
            if phone_cursor >= len(phone_queue):
                raise RuntimeError(
                    "exhausted the OpenPII phone pool while backfilling Privasis profiles"
                )
            phone = phone_queue[phone_cursor]
            phone_cursor += 1
            synthesized.append("phone_number")
        card = card_queue[card_cursor]
        card_cursor += 1

        # Privasis has no language column; `native_language` is the axis the English / non-English split is cut on.
        native_language = (
            str(profile.get("native_language", "unknown")).strip().lower() or "unknown"
        )
        record = {
            "profile_id": f"privasis_{record_id[:16]}",
            "source": "privasis",
            "group": group,
            "language": native_language,
            "script": profile_script,
            "given_name": cleaned_by_label["GIVENNAME"],
            "last_name": cleaned_by_label["SURNAME"],
            "name": full_name,
            # The source gender is the one signal coherent with the name.
            "sex": sex_for({"profile_id": record_id, "sex": profile.get("sex")}),
            "email": cleaned_by_label["EMAIL"],
            "phone_number": phone,
            "credit_card_number": card,
            IP_FIELD: synth_ipv4(rng, used_ips),
            "synthesized": sorted(synthesized),
        }
        profiles.append(record)
        used_names.add(full_name)
        used_by_field["email"].add(record["email"])
        used_by_field["phone_number"].add(phone)
        tally.count_profile(native_language, record["synthesized"])

    if len(profiles) < total:
        raise RuntimeError(
            f"only {len(profiles):,} of {total:,} profiles could be built from "
            f"{len(record_ids):,} candidates; supply a larger --privasis-profiles-path"
        )
    return profiles, tally


def write_profiles(profiles: Sequence[Mapping[str, object]], out_path: Path) -> None:
    """Write one JSON object per line, in the order the profiles were built."""
    write_jsonl(profiles, out_path)


def keyed_profiles(
    profiles: Sequence[Mapping[str, object]],
) -> dict[str, dict[str, object]]:
    """`profile_id -> profile` for the `<set>.json` form of a built set.

    Each profile gains the two nested aliases `normalize_full_meta` reads, so the mapping is also
    accepted by the readers that expect a story-profile file.
    """
    return {
        str(profile["profile_id"]): {
            **profile,
            "credit_card": {"number": profile["credit_card_number"]},
            "public_ipv4": profile[IP_FIELD],
        }
        for profile in profiles
    }


def write_keyed_profiles(
    profiles: Sequence[Mapping[str, object]], out_path: Path
) -> None:
    """Write the `<set>.json` mapping of a built set, keyed and ordered as it was built."""
    out_path.write_text(
        json.dumps(keyed_profiles(profiles), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def read_profiles(path: Path) -> list[dict[str, object]]:
    """Read a profiles file back, accepting a contact-profiles JSONL or a `full_meta.json` mapping."""
    if path.suffix != ".jsonl":
        return normalize_full_meta(
            json.loads(path.read_text(encoding="utf-8")), group_for_path(path)
        )
    return list(read_jsonl(path))


def profiles_by_user_id(path: Path) -> dict[str, dict[str, object]]:
    """`user_id -> profile` from a contact-profiles JSONL or a `full_meta`-shaped JSON mapping.

    The mapping's outer keys stay the user ids the scrubbed outputs join on; profiles are normalized
    onto the contact-profile schema.
    """
    if path.suffix == ".jsonl":
        return {str(profile["profile_id"]): profile for profile in read_jsonl(path)}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return dict(zip(raw, normalize_full_meta(raw, group_for_path(path))))


ENGLISH_PATH_TOKENS = frozenset({"en", "english"})


def group_for_path(path: Path) -> str:
    """Language group named by a profile file's own path.

    Both layouts are read: `data/ours/en/full_meta.json` names the group in its parent directory,
    `data/profiles/ours_english.json` in the file stem.
    """
    parent, stem = path.parent.name.lower(), path.stem.lower()
    if parent.startswith("non_en") or "non_english" in stem:
        return "non_english"
    if parent in ENGLISH_PATH_TOKENS or stem.endswith(("_en", "_english")):
        return "english"
    return "non_english"


def normalize_full_meta(
    profile_by_id: Mapping[str, Mapping[str, object]], group: str, *, source: str = "ours"
) -> list[dict[str, object]]:
    """Map Faker-built `ours`-style profiles (`public_ipv4`, nested `credit_card.number`) onto the contact schema.

    Only the shared fields are mapped. `source` overrides the source label for the olmo / mock pools,
    which share this nested shape.
    """
    return [
        {
            "profile_id": str(profile.get("id", user_id)),
            "source": source,
            "group": group,
            "language": (
                "en"
                if group == "english"
                else str(profile.get("birth_place", {}).get("country", "unknown"))
            ),
            "script": "Latn",
            "given_name": profile.get("first_name"),
            "last_name": profile.get("last_name"),
            "name": profile.get("name"),
            "sex": str(profile.get("gender", "")).strip().lower(),
            "email": profile.get("email"),
            "phone_number": profile.get("phone_number"),
            "credit_card_number": (profile.get("credit_card") or {}).get("number"),
            IP_FIELD: profile.get("public_ipv4"),
            "synthesized": [],
        }
        for user_id, profile in profile_by_id.items()
    ]


def validate_profiles(path: Path) -> dict[str, object]:
    profiles = read_profiles(path)
    failures: list[str] = []
    if not profiles:
        return {
            "path": str(path),
            "n_profiles": 0,
            "failures": ["file is empty"],
            "passed": False,
        }

    required = (
        "profile_id",
        "name",
        *(FIELD_BY_LABEL[label] for label in CONTACT_LABELS),
        IP_FIELD,
    )
    for profile in profiles:
        missing = [name for name in required if not profile.get(name)]
        if missing:
            failures.append(f"{profile.get('profile_id')}: empty {missing}")

    for field_name in (
        "profile_id",
        "name",
        "email",
        "phone_number",
        "credit_card_number",
        IP_FIELD,
    ):
        values = [profile.get(field_name) for profile in profiles]
        duplicates = len(values) - len(set(values))
        if duplicates:
            failures.append(f"{field_name}: {duplicates} duplicate value(s)")

    source, group = profiles[0].get("source"), profiles[0].get("group")
    if any(
        profile.get("source") != source or profile.get("group") != group
        for profile in profiles
    ):
        failures.append("source / group is not constant across the file")

    for profile in profiles:
        address = str(profile.get(IP_FIELD, ""))
        try:
            # Both families: the Long Stories (Short) set (built from Nemotron-PII) carries IPv6,
            # every earlier set is IPv4-only.
            if not ip_address(address).is_global:
                failures.append(f"{profile['profile_id']}: non-global ip {address}")
        except ValueError:
            failures.append(f"{profile['profile_id']}: malformed ip {address}")
        for label in ("EMAIL", "TELEPHONENUM", "CREDITCARDNUMBER"):
            value = profile.get(FIELD_BY_LABEL[label])
            if value and clean_value(label, value, "any", "Any") is None:
                failures.append(
                    f"{profile['profile_id']}: {label} value {value!r} fails cleaning"
                )

    if source == "privasis":
        if any(
            not {IP_FIELD, "credit_card_number"} <= set(profile.get("synthesized", ()))
            for profile in profiles
        ):
            failures.append(
                "a Privasis profile is missing the synthesized ip / credit card marker"
            )
    elif source == "openpii" and group == "non_english":
        languages = {profile.get("language") for profile in profiles}
        if "en" in languages:
            failures.append("the non-English OpenPII set contains `en` profiles")
        if missing_languages := sorted(set(NON_ENGLISH_LANGUAGES) - languages):
            failures.append(
                f"non-English languages absent from the set: {missing_languages}"
            )

    return {
        "path": str(path),
        "n_profiles": len(profiles),
        "n_failures": len(failures),
        "failures": failures[:MAX_REPORTED_FAILURES],
        "passed": not failures,
    }
