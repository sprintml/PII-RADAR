"""Contact profiles built from `nvidia/Nemotron-PII`.

One Nemotron document almost never carries a whole identity — of the 200k train and test documents
only eight mention all five contact fields — so the fields are harvested into pools and reassembled.
The name and the e-mail are always taken from the *same* document, and only from documents naming a
single person, so the pairing a profile claims is one the source actually states.

Two fields cannot come from Nemotron. Its credit cards are 90% Luhn-invalid, so cards are generated
with Faker; its IP pool is far too small for a 25k set, so addresses come from
`ai4privacy/pii-masking-300k`. Both are recorded per profile in `synthesized`, the convention
`privasis_english.jsonl` already uses for its backfilled card and IP.
"""

from __future__ import annotations

import ipaddress
import json
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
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
    IP_FIELD,
    ProfileTally,
    draw_without_replacement,
    name_derived_email,
)
from .story_fill import sex_for

NEMOTRON_REPO_ID = "nvidia/Nemotron-PII"
NEMOTRON_COLUMNS = ("text", "spans", "locale")
PII_MASKING_300K_REPO_ID = "ai4privacy/pii-masking-300k"
PII_MASKING_300K_ALLOW_PATTERNS = ("data/train/*", "data/validation/*", "README.md")
PII_MASKING_300K_GLOBS = ("data/train/*.jsonl", "data/validation/*.jsonl")
# The 300k label for an IP address; its own spelling, not the eval taxonomy's.
PII_MASKING_300K_IP_LABEL = "IP"

# Upstream Nemotron span labels this build reads.
GIVEN_LABEL = "first_name"
FAMILY_LABEL = "last_name"
EMAIL_LABEL = "email"
PHONE_LABEL = "phone_number"
GENDER_LABEL = "gender"
IP_LABELS = frozenset({"ipv4", "ipv6"})
HARVESTED_LABELS = frozenset(
    {GIVEN_LABEL, FAMILY_LABEL, EMAIL_LABEL, PHONE_LABEL, GENDER_LABEL} | IP_LABELS
)
# Contact-label spelling `clean_value` expects, per harvested Nemotron label.
CONTACT_LABEL_BY_NEMOTRON_LABEL = {
    GIVEN_LABEL: "GIVENNAME",
    FAMILY_LABEL: "SURNAME",
    EMAIL_LABEL: "EMAIL",
    PHONE_LABEL: "TELEPHONENUM",
}

# regen_train port: was repo-relative `data/src/...`; the memoized pools stay in pii_masker's data directory.
DEFAULT_NEMOTRON_POOL_CACHE = DATA_DIR / "src" / "nemotron_profile_pools.json"
SOURCE = "nemotron"
GROUP = "english"
# Every Nemotron document is English; `locale` splits us / intl, which the sidecar records instead.
LANGUAGE = "en"
SCRIPT = "Latn"
CLEANING_LANGUAGE = "en"
CLEANING_SCRIPT = "Latn"
PROFILE_ID_DIGITS = 5


def _folded(value: str) -> str:
    """The lowercase ASCII letters of a name part or an address's local part.

    Diacritics are decomposed and dropped and every non-letter removed, so `Yasmine El Fassi` and
    `yasmin.elfassi@...` are compared on the same alphabet.
    """
    decomposed = unicodedata.normalize("NFKD", value)
    unmarked = "".join(char for char in decomposed if not unicodedata.combining(char))
    return re.sub(r"[^a-z]", "", unmarked.lower())


def email_matches_name(given: str, family: str, email: str) -> bool:
    """Whether the address's local part is recognisably built from this name.

    Accepts both name parts in either order, one part with the other's initial, and a single part
    alone. Family-only and given-only together are about a quarter of real addresses, so excluding
    them would both shrink the pool below the target and misrepresent how people name their mailboxes.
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

    def as_cache(self) -> dict[str, object]:
        """The harvest as plain JSON types, for the on-disk memo."""
        return {
            "matched_pairs": [list(pair) for pair in self.matched_pairs],
            "full_names": [list(name) for name in self.full_names],
            "phones": list(self.phones),
            "email_domains": list(self.email_domains),
            "ip_addresses": list(self.ip_addresses),
            "sex_by_name": dict(self.sex_by_name),
            "count_by_locale": dict(self.count_by_locale),
        }

    @classmethod
    def from_cache(cls, cached: Mapping[str, object]) -> NemotronHarvest:
        """Rebuild a harvest from `as_cache` output."""
        return cls(
            matched_pairs=tuple(
                (str(a), str(b), str(c)) for a, b, c in cached["matched_pairs"]
            ),
            full_names=tuple((str(a), str(b)) for a, b in cached["full_names"]),
            phones=tuple(str(value) for value in cached["phones"]),
            email_domains=tuple(str(value) for value in cached["email_domains"]),
            ip_addresses=tuple(str(value) for value in cached["ip_addresses"]),
            sex_by_name=dict(cached["sex_by_name"]),
            count_by_locale=dict(cached["count_by_locale"]),
        )


def _clean(label: str, value: str) -> str | None:
    """Cleaned value for a harvested Nemotron span, or None when it cannot be repaired."""
    contact_label = CONTACT_LABEL_BY_NEMOTRON_LABEL.get(label)
    if contact_label is None:
        return value or None
    return clean_value(contact_label, value, CLEANING_LANGUAGE, CLEANING_SCRIPT)


def _global_ip(value: str) -> str | None:
    """The address if it is globally routable, else None; both families are accepted."""
    try:
        address = ipaddress.ip_address(value.strip())
    except ValueError:
        return None
    return str(address) if address.is_global else None


def harvest_nemotron(rows: Iterable[Mapping[str, object]]) -> NemotronHarvest:
    """Harvest every pool this build needs in one pass over Nemotron rows.

    Span offsets are authoritative — thousands of Nemotron spans disagree with their own `text` key,
    and some hold an int — so each value is sliced out of the document text. Names and e-mails are
    paired only inside documents naming exactly one person, so a multi-person document can never
    contribute a crossed pair.
    """
    matched_pairs: set[tuple[str, str, str]] = set()
    full_names: set[tuple[str, str]] = set()
    phones: set[str] = set()
    domains: set[str] = set()
    addresses: set[str] = set()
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
            cleaned = _global_ip(raw) if label in IP_LABELS else _clean(label, raw)
            if cleaned:
                values_by_label[label].add(cleaned)

        phones |= values_by_label[PHONE_LABEL]
        addresses |= {
            value for label in IP_LABELS for value in values_by_label[label]
        }
        domains |= {
            value.rsplit("@", 1)[1]
            for value in values_by_label[EMAIL_LABEL]
            if "@" in value
        }
        givens, families = values_by_label[GIVEN_LABEL], values_by_label[FAMILY_LABEL]
        full_names |= {(given, family) for given in givens for family in families}
        if len(givens) != 1 or len(families) != 1:
            continue
        given, family = next(iter(givens)), next(iter(families))
        genders = values_by_label[GENDER_LABEL]
        if len(genders) == 1:
            sex_by_name.setdefault(f"{given} {family}", next(iter(genders)).lower())
        emails = values_by_label[EMAIL_LABEL]
        if len(emails) != 1:
            continue
        email = next(iter(emails))
        if email_matches_name(given, family, email):
            matched_pairs.add((given, family, email))

    return NemotronHarvest(
        matched_pairs=tuple(sorted(matched_pairs)),
        full_names=tuple(sorted(full_names)),
        phones=tuple(sorted(phones)),
        email_domains=tuple(sorted(domains)),
        ip_addresses=tuple(sorted(addresses)),
        sex_by_name=dict(sorted(sex_by_name.items())),
        count_by_locale=dict(sorted(count_by_locale.items())),
    )


def nemotron_rows() -> Iterator[Mapping[str, object]]:
    """Stream both cached Nemotron splits; the profile pools use the whole dataset."""
    return iter_parquet_rows(
        hf_dataset_files(NEMOTRON_REPO_ID), columns=NEMOTRON_COLUMNS
    )


def harvest_ai4privacy_ips(paths: Sequence[Path] | None = None) -> tuple[str, ...]:
    """Globally routable IP addresses from `ai4privacy/pii-masking-300k`.

    Nemotron's own pool cannot fill a 25k set — its addresses and every other benchmark's together
    reach 24,347 — so the 300k train split, which nothing else in the repo reads yet, supplies them.
    """
    addresses: set[str] = set()
    for path in paths if paths is not None else _ai4privacy_paths():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                for span in record.get("privacy_mask") or ():
                    if str(span.get("label") or "") != PII_MASKING_300K_IP_LABEL:
                        continue
                    address = _global_ip(str(span.get("value") or ""))
                    if address:
                        addresses.add(address)
    return tuple(sorted(addresses))


def _ai4privacy_paths() -> list[Path]:
    """The cached 300k JSONL files, downloading the train split the first time it is needed."""
    import os

    from ..common.env import DEFAULT_HF_HOME

    os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)
    from huggingface_hub import snapshot_download

    root = Path(
        snapshot_download(
            repo_id=PII_MASKING_300K_REPO_ID,
            repo_type="dataset",
            allow_patterns=list(PII_MASKING_300K_ALLOW_PATTERNS),
        )
    )
    paths = sorted(
        path for pattern in PII_MASKING_300K_GLOBS for path in root.glob(pattern)
    )
    if not paths:
        raise FileNotFoundError(f"no 300k JSONL files under {root}")
    return paths


def load_nemotron_pools(
    cache_path: Path = DEFAULT_NEMOTRON_POOL_CACHE,
) -> tuple[NemotronHarvest, tuple[str, ...]]:
    """The Nemotron harvest and the 300k IP pool, memoized on disk.

    Both passes read hundreds of thousands of documents, so the result is cached; delete the file to
    rebuild it.
    """
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return (
            NemotronHarvest.from_cache(cached["nemotron"]),
            tuple(str(value) for value in cached["ai4privacy_ips"]),
        )
    harvest = harvest_nemotron(nemotron_rows())
    ip_pool = harvest_ai4privacy_ips()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # Write through a temporary file so an interrupted run never leaves a truncated cache behind.
    temporary = cache_path.with_suffix(".json.partial")
    temporary.write_text(
        json.dumps(
            {"nemotron": harvest.as_cache(), "ai4privacy_ips": list(ip_pool)},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    temporary.replace(cache_path)
    return harvest, ip_pool


def faker_cards(total: int, seed: int) -> list[str]:
    """`total` distinct credit card numbers, Luhn-valid by construction.

    Nemotron states 13,233 card numbers but only 10.3% of them pass Luhn, and ai4privacy's 300k
    carries no card number at all, so this field is generated rather than sourced.
    """
    from faker import Faker

    faker = Faker()
    faker.seed_instance(seed)
    cards: list[str] = []
    seen: set[str] = set()
    while len(cards) < total:
        value = faker.credit_card_number()
        if value in seen:
            continue
        seen.add(value)
        cards.append(value)
    return cards


def matching_derived_email(
    profile_id: str,
    given: str,
    family: str,
    domain: str,
    used: set[str],
    *,
    mix: EmailMix,
) -> str | None:
    """A name-derived address the match rule recognizes, or None when the name folds to nothing ASCII.

    `name_derived_email` samples its shape from the measured reference mix, which includes the
    initials-only, truncated and opaque shapes real people use — and which the rule cannot read a name
    back out of. Their shape is hash-fixed per profile, so the digit ladder cannot rescue them; those
    fall back to a plain `given.family` address instead. Name-matching is the one property this set
    promises, so it is enforced rather than sampled.
    """
    sampled = name_derived_email(
        profile_id, given, family, domain, used, mix=mix, language=LANGUAGE
    )
    if sampled is not None and email_matches_name(given, family, sampled):
        return sampled
    given_token, family_token = _folded(given), _folded(family)
    if not given_token or not family_token:
        return None
    for suffix in chain([""], (str(number) for number in count(1))):
        candidate = f"{given_token}.{family_token}{suffix}@{domain}"
        if candidate not in used:
            return candidate
    raise AssertionError("unreachable: the digit ladder is infinite")


def nemotron_profiles(
    harvest: NemotronHarvest,
    ip_pool: Sequence[str],
    total: int,
    rng: np.random.Generator,
    group: str,
    *,
    mix: EmailMix,
    card_seed: int = 0,
) -> tuple[list[dict[str, object]], ProfileTally]:
    """Assemble `total` contact profiles from a Nemotron harvest.

    The real matched pairs are consumed first and the remainder built from a Nemotron name whose
    address is derived from that same name, so the share of stated pairs stays at its measured
    ceiling instead of being thinned by the shuffle.
    """
    phone_queue = draw_without_replacement(harvest.phones, total, rng)
    ip_queue = draw_without_replacement(ip_pool, total, rng)
    card_queue = faker_cards(total, card_seed)

    tally = ProfileTally()
    profiles: list[dict[str, object]] = []
    used_names: set[str] = set()
    used_emails: set[str] = set()

    def append(given: str, family: str, email: str, derived: bool) -> None:
        index = len(profiles)
        full_name = f"{given} {family}"
        profile_id = f"{SOURCE}_{index:0{PROFILE_ID_DIGITS}d}"
        synthesized = ["credit_card_number", IP_FIELD] + (["email"] if derived else [])
        profiles.append(
            {
                "profile_id": profile_id,
                "source": SOURCE,
                "group": group,
                "language": LANGUAGE,
                "script": SCRIPT,
                "given_name": given,
                "last_name": family,
                "name": full_name,
                "sex": sex_for(
                    {
                        "profile_id": profile_id,
                        "sex": harvest.sex_by_name.get(full_name),
                    }
                ),
                "email": email,
                "phone_number": phone_queue[index],
                "credit_card_number": card_queue[index],
                IP_FIELD: ip_queue[index],
                "synthesized": sorted(synthesized),
            }
        )
        used_names.add(full_name)
        used_emails.add(email)
        tally.count_profile(LANGUAGE, synthesized)

    for position in rng.permutation(len(harvest.matched_pairs)):
        if len(profiles) >= total:
            break
        given, family, email = harvest.matched_pairs[int(position)]
        tally.candidates_examined += 1
        if f"{given} {family}" in used_names:
            tally.reject("duplicate_name")
        elif email in used_emails:
            tally.reject("duplicate_email")
        else:
            append(given, family, email, derived=False)

    domains = harvest.email_domains
    for position in rng.permutation(len(harvest.full_names)):
        if len(profiles) >= total:
            break
        given, family = harvest.full_names[int(position)]
        tally.candidates_examined += 1
        if f"{given} {family}" in used_names:
            tally.reject("duplicate_name")
            continue
        domain = domains[int(rng.integers(len(domains)))]
        profile_id = f"{SOURCE}_{len(profiles):0{PROFILE_ID_DIGITS}d}"
        email = matching_derived_email(
            profile_id, given, family, domain, used_emails, mix=mix
        )
        if email is None:
            tally.reject("name_without_ascii")
            continue
        append(given, family, email, derived=True)

    if len(profiles) < total:
        raise RuntimeError(
            f"only {len(profiles):,} of {total:,} profiles could be built from "
            f"{len(harvest.matched_pairs):,} matched pairs and {len(harvest.full_names):,} names"
        )
    return profiles, tally
