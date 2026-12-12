"""Real (name, address) pairs, PubMed author affiliations and Debian maintainers, folded into the `email_patterns`
reference table (`commands.fetch_pii_reference_data --what email_patterns` builds it from these)."""

from __future__ import annotations

import gzip
import json
import lzma
import re
from collections import Counter
from collections.abc import Iterator
from datetime import date
from pathlib import Path

from ..common.countries import region_from_country_name
from ..common.hashing import digest64

from . import email_patterns as patterns

PUBMED_BASELINE_URL = "https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/"

PUBMED_FILE_RE = re.compile(r"pubmed\d+n\d+\.xml\.gz")
# An address inside free text; looser than `value_patterns.EMAIL_RE` about the domain, which is not fullmatched.
EMAIL_IN_TEXT_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# NLM appends `Electronic address: ...` after the country, so it must be stripped before the place is read.
ELECTRONIC_ADDRESS_RE = re.compile(r"\bElectronic address\s*:.*$", re.IGNORECASE)
DEBIAN_MAINTAINER_RE = re.compile(r"^(?:Maintainer|Uploaders):\s*(.+)$")
DEBIAN_PAIR_RE = re.compile(r"([^,<]+?)\s*<([^>]+@[^>]+)>")

PUBMED_COUNTRY_ALIASES = {
    "pr china": "CN",
    "p.r. china": "CN",
    "p. r. china": "CN",
    "prchina": "CN",
    "people's republic of china": "CN",
    "peoples republic of china": "CN",
    "mainland china": "CN",
    "republic of korea": "KR",
    "korea": "KR",
    "south korea": "KR",
    "republic of china": "TW",
    "the netherlands": "NL",
    "holland": "NL",
    "usa": "US",
    "u.s.a": "US",
    "u.s.a.": "US",
    "united states of america": "US",
    "uk": "GB",
    "u.k": "GB",
    "u.k.": "GB",
    "england": "GB",
    "scotland": "GB",
    "wales": "GB",
    "northern ireland": "GB",
    "great britain": "GB",
    "russia": "RU",
    "russian federation": "RU",
    "iran": "IR",
    "vietnam": "VN",
    "viet nam": "VN",
    "taiwan": "TW",
    "hong kong": "HK",
    "macau": "MO",
    "macao": "MO",
    "czech republic": "CZ",
    "czechia": "CZ",
    "republic of ireland": "IE",
    "turkiye": "TR",
    "türkiye": "TR",
    "turkey": "TR",
    "republic of singapore": "SG",
    "kingdom of saudi arabia": "SA",
    "uae": "AE",
    "united arab emirates": "AE",
    "bolivia": "BO",
    "venezuela": "VE",
    "tanzania": "TZ",
    "syria": "SY",
    "moldova": "MD",
    "brunei": "BN",
    "laos": "LA",
    "ivory coast": "CI",
    "cote d'ivoire": "CI",
    "democratic republic of congo": "CD",
    "republic of congo": "CG",
}

# Longer than any country name; a longer chunk is a department, not a place.
MAX_COUNTRY_NAME = 40
CCTLD_LENGTH = 2
# Real country codes sold as generic domains worldwide, so they say nothing about location.
VANITY_CCTLDS = frozenset(
    {
        "me",
        "io",
        "co",
        "tv",
        "cc",
        "ai",
        "ly",
        "sh",
        "gg",
        "to",
        "is",
        "st",
        "am",
        "fm",
        "ws",
    }
)


def _region_for(candidate: str) -> str | None:
    text = candidate.strip().strip(".,;:").strip()
    if not text or len(text) > MAX_COUNTRY_NAME:
        return None
    return PUBMED_COUNTRY_ALIASES.get(text.casefold()) or region_from_country_name(text)


def region_from_cctld(address: str) -> str | None:
    """The country a domain's ccTLD names, or None when the suffix does not name one.

    `region_from_country_name` validates the two letters against ISO-3166, so `.uk` and `.eu` resolve to
    nothing rather than a fabricated region; the vanity ccTLDs are excluded separately so `.io` does not
    place a British university in the Indian Ocean Territory.
    """
    suffix = patterns.domain_of(address).rsplit(".", 1)[-1].lower()
    if len(suffix) != CCTLD_LENGTH or not suffix.isalpha() or suffix in VANITY_CCTLDS:
        return None
    return "GB" if suffix == "uk" else region_from_country_name(suffix.upper())


def country_from_affiliation(affiliation: str, address: str) -> str | None:
    """The alpha-2 region an affiliation names, or the one its email domain implies.

    The last comma-separated component is tried first (after stripping the appended address), then the trailing
    words of comma-free affiliations. The ccTLD is the last resort because it says nothing about the local
    part, so it cannot circularly influence the shape distribution it conditions.
    """
    text = EMAIL_IN_TEXT_RE.sub("", ELECTRONIC_ADDRESS_RE.sub("", affiliation)).strip()
    for chunk in reversed(text.split(",")[-3:]):
        region = _region_for(chunk)
        if region:
            return region
    words = text.strip(".,;: ").split()
    for size in (1, 2, 3):
        if len(words) >= size:
            region = _region_for(" ".join(words[-size:]))
            if region:
                return region
    return region_from_cctld(address)


def pubmed_file_names() -> list[str]:
    """The baseline file list, read from the directory index because NLM changes the year prefix annually."""
    import urllib.request

    with urllib.request.urlopen(PUBMED_BASELINE_URL) as response:  # noqa: S310
        index = response.read().decode("utf-8", errors="replace")
    return sorted(set(PUBMED_FILE_RE.findall(index)))


def pubmed_pairs(name: str) -> Iterator[tuple[str, str, str | None]]:
    """Stream one baseline file straight from HTTP, yielding (name, address, region).

    Nothing is written to disk, so no raw record about a person survives the build. Only addresses on
    exactly one author of an article are kept: a corresponding author's address is often copied into every
    co-author's affiliation, which would pair it with a dozen unrelated names.
    """
    import urllib.request
    from xml.etree import ElementTree

    url = f"{PUBMED_BASELINE_URL}{name}"
    with urllib.request.urlopen(url) as response:  # noqa: S310
        with gzip.GzipFile(fileobj=response) as stream:
            for _, element in ElementTree.iterparse(stream, events=("end",)):
                if element.tag != "PubmedArticle":
                    continue
                found: list[tuple[str, str, str]] = []
                for author in element.iter("Author"):
                    fore = author.findtext("ForeName")
                    last = author.findtext("LastName")
                    if not fore or not last:
                        continue
                    for affiliation in author.iter("Affiliation"):
                        text = affiliation.text or ""
                        for address in EMAIL_IN_TEXT_RE.findall(text):
                            # The ForeName/LastName labeling is discarded because the corpora carry
                            # only a single name string, so both sides of the comparison must be
                            # classified by the same positional rule.
                            found.append((f"{fore} {last}", address.rstrip("."), text))
                occurrences = Counter(address for _, address, _ in found)
                for person, address, affiliation in found:
                    if occurrences[address] == 1:
                        yield person, address, country_from_affiliation(
                            affiliation, address
                        )
                element.clear()


def debian_pairs(archive: Path) -> Iterator[tuple[str, str, str | None]]:
    """Maintainer and uploader fields from the Debian source index. Country from ccTLD only."""
    for line in lzma.open(archive, "rt", encoding="utf-8", errors="replace"):
        match = DEBIAN_MAINTAINER_RE.match(line)
        if not match:
            continue
        for person, address in DEBIAN_PAIR_RE.findall(match.group(1)):
            person = person.strip().strip('"')
            if " " not in person:
                continue
            yield person, address.strip(), region_from_cctld(address)


def classify_pairs(pairs: Iterator[tuple[str, str, str | None]]) -> dict[int, str]:
    """Classify pairs, keyed by person so duplicates collapse across the whole corpus.

    PubMed's baseline is cut chronologically, so a prolific author turns up in dozens of chunks and counting
    each appearance would let a few thousand people dominate a population distribution. The key is a hash
    and the value carries no name, only the pattern the pair fell into.
    """
    classified: dict[int, str] = {}
    for person, address, region in pairs:
        # An unresolved country still counts towards the pooled distribution, which is the fallback
        # for every country the reference covers too thinly to score on its own.
        code = region or "XX"
        pattern = patterns.classify(person, address)
        classified[person_key(person, address)] = "\t".join(
            (
                pattern.cell(code),
                f"{code}|{pattern.domain_class}|{pattern.decoration.key()}",
                code,
            )
        )
    return classified


def person_key(person: str, address: str) -> int:
    """A stable identity key. `hash()` is salted per process, which would break pooled dedup."""
    return digest64(f"{patterns.fold(person)}\0{address.lower()}")


class PatternTable:
    """The shape, decoration, domain and per-region count tables, folded from the per-file classifications."""

    def __init__(self) -> None:
        self.sources: dict[str, dict[str, int]] = {}
        self.files_done: list[str] = []
        self.classified: dict[int, str] = {}

    def merge(self, classified: dict[int, str]) -> None:
        self.classified.update(classified)

    def _counters(self) -> tuple[Counter, Counter, Counter, Counter]:
        shape: Counter = Counter()
        decoration: Counter = Counter()
        totals: Counter = Counter()
        for packed in self.classified.values():
            cell, decoration_key, code = packed.split("\t")
            shape[cell] += 1
            decoration[decoration_key] += 1
            totals[code] += 1
        domain: Counter = Counter()
        for cell, count in shape.items():
            code, _, rest = cell.partition("|")
            domain[f"{code}|{rest.partition('|')[0]}"] += count
        return shape, decoration, domain, totals

    def as_dict(self) -> dict[str, object]:
        shape, decoration, domain, totals = self._counters()
        return {
            "built": date.today().isoformat(),
            "sources": self.sources,
            "files_done": sorted(self.files_done),
            "shape": dict(shape),
            "decoration": dict(decoration),
            "domain": dict(domain),
            "totals": dict(totals),
        }

    def write(self) -> None:
        """Write the table where `email_patterns.load_reference` reads it."""
        path = patterns.reference_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.as_dict(), indent=1, sort_keys=True), encoding="utf-8"
        )
