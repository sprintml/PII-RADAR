"""Standalone contact profiles: one identity per record, no documents and no gold spans.

Every set shares one schema: given name + last name, e-mail, phone number, credit card number and IP address, plus
where the profile came from (`source`, `group`, `language`, `script`), a grammatical `sex` for the story pronouns,
and the fields the build `synthesized` instead of taking them from its source. One builder per identity source fills
it: `openpii_contact_profiles` and `privasis_contact_profiles` (the four sets `{openpii, privasis} x {english,
non_english}`), `nemotron_contact_profiles` (Long Stories (Short)) and `mockaroo_contact_profiles`. This module holds
what they share: the record, the set under construction, the draws, the files, and validation. Uniqueness is
exact-value, not substring-strict.
"""

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from ipaddress import IPv4Address, ip_address
from pathlib import Path
from typing import TypeVar

import numpy as np

from ..common.hashing import derive_seed
from ..common.jsonl import read_jsonl, write_jsonl
from ..common.labels import CONTACT_FIELD_BY_LABEL as FIELD_BY_LABEL
from ..common.text import ascii_name_token
from ..synth_profiles.emails import UNIQUIFIER_SPACE, EmailMix, plan_local_part
from .cleaning import clean_value
from .constants import NON_ENGLISH_LANGUAGES

CONTACT_LABELS = tuple(FIELD_BY_LABEL)
IP_FIELD = "ip_address"
DEFAULT_N_PROFILES = 25_000
MAX_REPORTED_FAILURES = 50
# Labels whose value must still pass cleaning in a built set, whatever its source.
REVALIDATED_LABELS = ("EMAIL", "TELEPHONENUM", "CREDITCARDNUMBER")
# Fields every profile must fill, and fields no two profiles of a set may share.
REQUIRED_FIELDS = ("profile_id", "name", *(FIELD_BY_LABEL[label] for label in CONTACT_LABELS), IP_FIELD)
DISTINCT_FIELDS = ("profile_id", "name", "email", "phone_number", "credit_card_number", IP_FIELD)

# Bounds of the hash-derived pseudo birth year feeding e-mail digit runs; no DOB field exists to contradict it.
EMAIL_BIRTH_MIN_AGE = 18
EMAIL_BIRTH_MAX_AGE = 77
EMAIL_BIRTH_REFERENCE_YEAR = 2026

ENGLISH_PATH_TOKENS = frozenset({"en", "english"})

Candidate = TypeVar("Candidate")


def contact_profile(
    profile_id: str,
    *,
    source: str,
    group: str,
    language: str,
    script: str,
    given_name: str,
    last_name: str,
    sex: str,
    email: str,
    phone_number: str,
    credit_card_number: str,
    ip: str,
    synthesized: Sequence[str],
) -> dict[str, object]:
    """One profile on the shared schema, keys in file order; `name` is the two name parts joined."""
    return {
        "profile_id": profile_id,
        "source": source,
        "group": group,
        "language": language,
        "script": script,
        "given_name": given_name,
        "last_name": last_name,
        "name": f"{given_name} {last_name}",
        "sex": sex,
        "email": email,
        "phone_number": phone_number,
        "credit_card_number": credit_card_number,
        IP_FIELD: ip,
        "synthesized": sorted(synthesized),
    }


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


@dataclass
class ProfileSet:
    """A set under construction: its profiles in build order, the values they claimed, and the tally.

    `unique_fields` are the fields whose values `add` claims for `taken`; full names are always claimed.
    """

    unique_fields: tuple[str, ...] = ()
    profiles: list[dict[str, object]] = field(default_factory=list)
    names: set[str] = field(default_factory=set)
    used_by_field: dict[str, set[str]] = field(init=False)
    tally: ProfileTally = field(default_factory=ProfileTally)

    def __post_init__(self) -> None:
        self.used_by_field = {name: set() for name in self.unique_fields}

    def candidates(self, pool: Sequence[Candidate], total: int, rng: np.random.Generator) -> Iterator[Candidate]:
        """`pool` in a seed-determined order, each counted as examined, until the set holds `total` profiles."""
        for position in rng.permutation(len(pool)):
            if len(self.profiles) >= total:
                return
            self.tally.candidates_examined += 1
            yield pool[int(position)]

    def taken(self, field_name: str, value: object) -> bool:
        return value in self.used_by_field[field_name]

    def add(self, profile: dict[str, object]) -> None:
        self.profiles.append(profile)
        self.names.add(str(profile["name"]))
        for name in self.unique_fields:
            self.used_by_field[name].add(profile[name])
        self.tally.count_profile(str(profile["language"]), profile["synthesized"])

    def require(self, total: int, built_from: str) -> tuple[list[dict[str, object]], ProfileTally]:
        """The finished set and its tally; raises when fewer than `total` profiles could be built."""
        if len(self.profiles) < total:
            raise RuntimeError(
                f"only {len(self.profiles):,} of {total:,} profiles could be built from {built_from}"
            )
        return self.profiles, self.tally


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


def _keyed_profiles(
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


def write_profile_set(
    out_dir: Path,
    name: str,
    profiles: Sequence[Mapping[str, object]],
    metadata: Mapping[str, object],
    *,
    keyed: bool,
) -> Path:
    """Write `<name>.jsonl` (one profile per line, in build order), with `keyed` its `<name>.json` mapping, and the
    `<name>.metadata.json` sidecar; returns the JSONL path."""
    jsonl_path = out_dir / f"{name}.jsonl"
    write_jsonl(profiles, jsonl_path)
    if keyed:
        (out_dir / f"{name}.json").write_text(
            json.dumps(_keyed_profiles(profiles), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    (out_dir / f"{name}.metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return jsonl_path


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
    """Re-check a built set (or a `full_meta`-shaped mapping): complete, unique, one set, clean values."""
    profiles = read_profiles(path)
    if not profiles:
        return {
            "path": str(path),
            "n_profiles": 0,
            "failures": ["file is empty"],
            "passed": False,
        }
    failures = [
        *_empty_field_failures(profiles),
        *_duplicate_failures(profiles),
        *_mixed_set_failures(profiles),
        *_value_failures(profiles),
        *_source_failures(profiles),
    ]
    return {
        "path": str(path),
        "n_profiles": len(profiles),
        "n_failures": len(failures),
        "failures": failures[:MAX_REPORTED_FAILURES],
        "passed": not failures,
    }


def _empty_field_failures(profiles: Sequence[Mapping[str, object]]) -> Iterator[str]:
    for profile in profiles:
        missing = [name for name in REQUIRED_FIELDS if not profile.get(name)]
        if missing:
            yield f"{profile.get('profile_id')}: empty {missing}"


def _duplicate_failures(profiles: Sequence[Mapping[str, object]]) -> Iterator[str]:
    for field_name in DISTINCT_FIELDS:
        values = [profile.get(field_name) for profile in profiles]
        duplicates = len(values) - len(set(values))
        if duplicates:
            yield f"{field_name}: {duplicates} duplicate value(s)"


def _mixed_set_failures(profiles: Sequence[Mapping[str, object]]) -> Iterator[str]:
    source, group = profiles[0].get("source"), profiles[0].get("group")
    if any(
        profile.get("source") != source or profile.get("group") != group
        for profile in profiles
    ):
        yield "source / group is not constant across the file"


def _value_failures(profiles: Sequence[Mapping[str, object]]) -> Iterator[str]:
    for profile in profiles:
        address = str(profile.get(IP_FIELD, ""))
        try:
            # Both families: the Long Stories (Short) set (built from Nemotron-PII) carries IPv6,
            # every earlier set is IPv4-only.
            if not ip_address(address).is_global:
                yield f"{profile['profile_id']}: non-global ip {address}"
        except ValueError:
            yield f"{profile['profile_id']}: malformed ip {address}"
        for label in REVALIDATED_LABELS:
            value = profile.get(FIELD_BY_LABEL[label])
            if value and clean_value(label, value, "any", "Any") is None:
                yield f"{profile['profile_id']}: {label} value {value!r} fails cleaning"


def _source_failures(profiles: Sequence[Mapping[str, object]]) -> Iterator[str]:
    """The promises particular to one source's sets."""
    source, group = profiles[0].get("source"), profiles[0].get("group")
    if source == "privasis":
        if any(
            not {IP_FIELD, "credit_card_number"} <= set(profile.get("synthesized", ()))
            for profile in profiles
        ):
            yield "a Privasis profile is missing the synthesized ip / credit card marker"
    elif source == "openpii" and group == "non_english":
        languages = {profile.get("language") for profile in profiles}
        if "en" in languages:
            yield "the non-English OpenPII set contains `en` profiles"
        if missing_languages := sorted(set(NON_ENGLISH_LANGUAGES) - languages):
            yield f"non-English languages absent from the set: {missing_languages}"
