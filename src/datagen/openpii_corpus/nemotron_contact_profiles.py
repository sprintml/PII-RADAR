"""Contact profiles built from `nvidia/Nemotron-PII`.

A Nemotron document almost never carries a whole identity (eight of the 200k mention all five contact fields), so the
fields are harvested into pools and reassembled. Name and e-mail always come from the *same* document, one naming a
single person, so the pairing a profile claims is one the source states. Its cards are 90% Luhn-invalid, so cards are
Faker-generated; its IP pool is far too small for a 25k set, so addresses come from `ai4privacy/pii-masking-300k`.
Both are recorded in `synthesized`, as `privasis_english.jsonl` does for its backfilled card and IP.
"""

from __future__ import annotations

import dataclasses
import ipaddress
import json
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain, count
from pathlib import Path

import numpy as np

from ..common.hf_data import hf_dataset_files, iter_parquet_rows
from ..common.paths import DATA_DIR
from ..pii_quality.adapters.parsing import parse_python_repr_list
from ..synth_profiles.emails import EmailMix
from .cleaning import clean_value
from .contact_profiles import (
    IP_FIELD, ProfileSet, ProfileTally, contact_profile, draw_without_replacement, name_derived_email,
)
from .story_fill import sex_for

NEMOTRON_REPO_ID = "nvidia/Nemotron-PII"
PII_MASKING_300K_REPO_ID = "ai4privacy/pii-masking-300k"
# The 300k label for an IP address; its own spelling, not the eval taxonomy's.
PII_MASKING_300K_IP_LABEL = "IP"
# Upstream Nemotron span labels this build reads, with the contact-label spelling `clean_value` expects.
CONTACT_LABEL_BY_NEMOTRON_LABEL = {
    "first_name": "GIVENNAME", "last_name": "SURNAME", "email": "EMAIL", "phone_number": "TELEPHONENUM"
}
IP_LABELS = frozenset({"ipv4", "ipv6"})
HARVESTED_LABELS = frozenset({*CONTACT_LABEL_BY_NEMOTRON_LABEL, "gender", *IP_LABELS})

DEFAULT_NEMOTRON_POOL_CACHE = DATA_DIR / "src" / "nemotron_profile_pools.json"
SOURCE = "nemotron"
GROUP = "english"
# Every Nemotron document is English; `locale` splits us / intl, which the sidecar records instead.
LANGUAGE = "en"
SCRIPT = "Latn"


def _folded(value: str) -> str:
    """The lowercase ASCII letters of a name part or local part (`Yasmine El Fassi` vs `yasmin.elfassi@...`)."""
    decomposed = unicodedata.normalize("NFKD", value)
    return re.sub(r"[^a-z]", "", "".join(char for char in decomposed if not unicodedata.combining(char)).lower())


def email_matches_name(given: str, family: str, email: str) -> bool:
    """Whether the address's local part is recognizably built from this name.

    Both parts in either order, one part with the other's initial, or a single part alone: family-only and given-only
    are about a quarter of real addresses, so excluding them would shrink the pool and misrepresent real mailboxes.
    """
    local = _folded(email.split("@", 1)[0])
    given_token, family_token = _folded(given), _folded(family)
    if not local or not given_token or not family_token:
        return False
    return (
        (given_token in local and family_token in local)
        or (family_token in local and local.startswith(given_token[0]))
        or (given_token in local and local.endswith(family_token[0]))
        or local in (given_token + family_token, family_token + given_token)
        or local.startswith((given_token, family_token))
    )


@dataclass(frozen=True)
class NemotronHarvest:
    """Everything one pass over Nemotron-PII yields, already cleaned and deduplicated."""

    matched_pairs: tuple[tuple[str, str, str], ...]
    full_names: tuple[tuple[str, str], ...]
    phones: tuple[str, ...]
    email_domains: tuple[str, ...]
    ip_addresses: tuple[str, ...]
    sex_by_name: Mapping[str, str]
    count_by_locale: Mapping[str, int]


def _global_ip(value: str) -> str | None:
    """The address if it is globally routable (either family), else None."""
    try:
        address = ipaddress.ip_address(value.strip())
    except ValueError:
        return None
    return str(address) if address.is_global else None


def harvest_nemotron(rows: Iterable[Mapping[str, object]]) -> NemotronHarvest:
    """Harvest every pool this build needs in one pass over Nemotron rows.

    Span offsets are authoritative (thousands of spans disagree with their own `text` key, some hold an int), so each
    value is sliced out of the document. Names and e-mails are paired only in documents naming exactly one person, so
    a multi-person document can never contribute a crossed pair.
    """
    matched_pairs, full_names, phones, domains, addresses = set(), set(), set(), set(), set()
    sex_by_name: dict[str, str] = {}
    count_by_locale: Counter[str] = Counter()
    for row in rows:
        text = str(row.get("text") or "")
        count_by_locale[str(row.get("locale") or "unknown")] += 1
        values_by_label: defaultdict[str, set[str]] = defaultdict(set)
        for span in parse_python_repr_list(row.get("spans")):
            label = str(span.get("label") or "")
            if label not in HARVESTED_LABELS:
                continue
            raw = text[int(span["start"]) : int(span["end"])].strip()
            if label in IP_LABELS:
                cleaned = _global_ip(raw)
            elif label in CONTACT_LABEL_BY_NEMOTRON_LABEL:
                cleaned = clean_value(CONTACT_LABEL_BY_NEMOTRON_LABEL[label], raw, LANGUAGE, SCRIPT)
            else:
                cleaned = raw
            if cleaned:
                values_by_label[label].add(cleaned)
        phones |= values_by_label["phone_number"]
        addresses |= values_by_label["ipv4"] | values_by_label["ipv6"]
        domains |= {value.rsplit("@", 1)[1] for value in values_by_label["email"] if "@" in value}
        givens, families = values_by_label["first_name"], values_by_label["last_name"]
        full_names |= {(given, family) for given in givens for family in families}
        if len(givens) != 1 or len(families) != 1:
            continue
        given, family = next(iter(givens)), next(iter(families))
        genders, emails = values_by_label["gender"], values_by_label["email"]
        if len(genders) == 1:
            sex_by_name.setdefault(f"{given} {family}", next(iter(genders)).lower())
        if len(emails) == 1:
            email = next(iter(emails))
            if email_matches_name(given, family, email):
                matched_pairs.add((given, family, email))
    # Positional, in field order: the five pools sorted, then the two mappings.
    pools = (tuple(sorted(values)) for values in (matched_pairs, full_names, phones, domains, addresses))
    return NemotronHarvest(*pools, dict(sorted(sex_by_name.items())), dict(sorted(count_by_locale.items())))


def harvest_ai4privacy_ips(paths: Sequence[Path] | None = None) -> tuple[str, ...]:
    """Globally routable IP addresses from `ai4privacy/pii-masking-300k`.

    Nemotron's own pool cannot fill a 25k set (its addresses and every other benchmark's together reach 24,347), so
    the 300k train split, which nothing else in the repo reads yet, supplies them.
    """
    addresses: set[str] = set()
    for path in paths if paths is not None else _ai4privacy_paths():
        with path.open(encoding="utf-8") as handle:
            for line in filter(str.strip, handle):
                for span in json.loads(line).get("privacy_mask") or ():
                    if str(span.get("label") or "") != PII_MASKING_300K_IP_LABEL:
                        continue
                    if address := _global_ip(str(span.get("value") or "")):
                        addresses.add(address)
    return tuple(sorted(addresses))


def _ai4privacy_paths() -> list[Path]:
    """The cached 300k JSONL files, downloading the train split the first time it is needed."""
    import os

    from ..common.env import DEFAULT_HF_HOME

    os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)
    from huggingface_hub import snapshot_download

    allow_patterns = ["data/train/*", "data/validation/*", "README.md"]
    root = Path(snapshot_download(repo_id=PII_MASKING_300K_REPO_ID, repo_type="dataset", allow_patterns=allow_patterns))
    paths = sorted(path for pattern in ("data/train/*.jsonl", "data/validation/*.jsonl") for path in root.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no 300k JSONL files under {root}")
    return paths


def load_nemotron_pools(cache_path: Path = DEFAULT_NEMOTRON_POOL_CACHE) -> tuple[NemotronHarvest, tuple[str, ...]]:
    """The Nemotron harvest and the 300k IP pool, memoized on disk (both read hundreds of thousands of documents)."""
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        pools = cached["nemotron"]
        harvest = NemotronHarvest(
            matched_pairs=tuple(map(tuple, pools["matched_pairs"])), full_names=tuple(map(tuple, pools["full_names"])),
            phones=tuple(pools["phones"]), email_domains=tuple(pools["email_domains"]),
            ip_addresses=tuple(pools["ip_addresses"]), sex_by_name=pools["sex_by_name"],
            count_by_locale=pools["count_by_locale"],
        )
        return harvest, tuple(cached["ai4privacy_ips"])
    rows = iter_parquet_rows(hf_dataset_files(NEMOTRON_REPO_ID), columns=("text", "spans", "locale"))
    harvest = harvest_nemotron(rows)
    ip_pool = harvest_ai4privacy_ips()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # Write through a temporary file so an interrupted run never leaves a truncated cache behind.
    temporary = cache_path.with_suffix(".json.partial")
    payload = {"nemotron": dataclasses.asdict(harvest), "ai4privacy_ips": list(ip_pool)}
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    temporary.replace(cache_path)
    return harvest, ip_pool


def faker_cards(total: int, seed: int) -> list[str]:
    """`total` distinct Luhn-valid card numbers: only 10.3% of Nemotron's 13,233 pass Luhn and the 300k has none."""
    from faker import Faker

    faker = Faker()
    faker.seed_instance(seed)
    cards: dict[str, None] = {}
    while len(cards) < total:
        cards[faker.credit_card_number()] = None
    return list(cards)


def matching_derived_email(
    profile_id: str, given: str, family: str, domain: str, used: set[str], *, mix: EmailMix
) -> str | None:
    """A name-derived address the match rule recognizes, or None when the name folds to nothing ASCII.

    The reference mix includes initials-only, truncated and opaque shapes the rule cannot read a name back out of;
    their shape is hash-fixed per profile, so those fall back to a plain `given.family` address. Name-matching is the
    one property this set promises, so it is enforced rather than sampled.
    """
    sampled = name_derived_email(profile_id, given, family, domain, used, mix=mix, language=LANGUAGE)
    if sampled is not None and email_matches_name(given, family, sampled):
        return sampled
    given_token, family_token = _folded(given), _folded(family)
    if not given_token or not family_token:
        return None
    for suffix in chain([""], map(str, count(1))):
        candidate = f"{given_token}.{family_token}{suffix}@{domain}"
        if candidate not in used:
            return candidate
    raise AssertionError("unreachable: the digit ladder is infinite")


def nemotron_profiles(
    harvest: NemotronHarvest, ip_pool: Sequence[str], total: int, rng: np.random.Generator, group: str, *,
    mix: EmailMix, card_seed: int = 0,
) -> tuple[list[dict[str, object]], ProfileTally]:
    """Assemble `total` contact profiles from a Nemotron harvest.

    The stated pairs are consumed first and the rest built from a Nemotron name with an address derived from that
    name, so the share of stated pairs stays at its measured ceiling instead of being thinned by the shuffle.
    """
    phone_queue = draw_without_replacement(harvest.phones, total, rng)
    ip_queue = draw_without_replacement(ip_pool, total, rng)
    card_queue = faker_cards(total, card_seed)
    built = ProfileSet(unique_fields=("email",))

    def add(given: str, family: str, email: str, derived: bool) -> None:
        index = len(built.profiles)
        profile_id = f"{SOURCE}_{index:05d}"
        sex = sex_for({"profile_id": profile_id, "sex": harvest.sex_by_name.get(f"{given} {family}")})
        built.add(contact_profile(
            profile_id, source=SOURCE, group=group, language=LANGUAGE, script=SCRIPT, given_name=given,
            last_name=family, sex=sex, email=email, phone_number=phone_queue[index],
            credit_card_number=card_queue[index], ip=ip_queue[index],
            synthesized=["credit_card_number", IP_FIELD] + (["email"] if derived else []),
        ))

    for given, family, email in built.candidates(harvest.matched_pairs, total, rng):
        if rejection := built.duplicate(name=f"{given} {family}", email=email):
            built.tally.reject(rejection)
        else:
            add(given, family, email, derived=False)
    for given, family in built.candidates(harvest.full_names, total, rng):
        if rejection := built.duplicate(name=f"{given} {family}"):
            built.tally.reject(rejection)
            continue
        domain = harvest.email_domains[int(rng.integers(len(harvest.email_domains)))]
        profile_id = f"{SOURCE}_{len(built.profiles):05d}"
        email = matching_derived_email(profile_id, given, family, domain, built.used["email"], mix=mix)
        if email is None:
            built.tally.reject("name_without_ascii")
            continue
        add(given, family, email, derived=True)
    names = f"{len(harvest.matched_pairs):,} matched pairs and {len(harvest.full_names):,} names"
    return built.require(total, names)
