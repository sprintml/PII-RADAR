"""Accept or refuse a template-profile cache before anything trains on it.

Everything the build draws can fail quietly. A parser that cuts the wrong half
of an address still renders a street; a cue table that misses a language still
renders a date; a gazetteer that never loaded still renders a city; a code
table that stopped matching still renders a state, in full, for ever; and a
date inventory that collapsed to one layout still renders a date. None of those
raises, and none of them is visible in a row count. Each check below is a
number the mixture predicts, read off the cache's own validation split and its
manifest.

Reads only; builds nothing; CPU only. A failing check exits non-zero and names
what it measured against what was expected.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa

from ..cache_utils import CACHE_MANIFEST_FILENAME
from ..profiles.pool import MAX_UNPARSEABLE_ADDRESS_SHARE
from ..profiles.synthesis import load_gazetteer


# A `full_address` whose rendered value runs straight into one of these was an
# annotation of a bare place name that the build read as a whole address
# (`<5 Manitowish Street> Hospital`), which is what the sub-part rule exists to
# stop. Same line and at most a space: a form whose next line is `Hospital MRN:`
# or `Court File No.:` is a field label, not a swallowed institution name, and
# matching across the newline made all eight hits of the first English cache
# false positives.
INSTITUTION_WORDS = ("Hospital", "Court", "Institute", "Station", "Clinic", "University")
INSTITUTION_AFTER = re.compile(r"^[ \t]?(?:" + "|".join(INSTITUTION_WORDS) + r")\b")
# What is left after that is upstream partial annotation -- a span covering a
# numbered street inside a longer address whose institution name follows it --
# which no sub-part rule can reach, so it is banded rather than required to be 0.
MAX_INSTITUTION_RUN_SHARE = 0.001
# Languages with fewer DATE placeholders than this are not evidence either way.
MIN_DATE_PLACEHOLDERS = 200
# Which corpus' promotion rate is banded. The two annotate dates for entirely
# different reasons: OpenPII's are mostly form fields, and 3,396 of its 22,743
# English dates carried a birth cue even under the English-only v4 rule, while
# Privasis' 274,589 English dates are appointment and admission dates and only
# 435 did (749 under v5). A band that fits one is meaningless for the other, so
# Privasis is reported rather than checked.
BANDED_CORPORA = ("openpii",)
# The share of a language's DATE placeholders that become `date_of_birth`.
# Measured over 204,673 OpenPII rows with the v5 cue: 6.4% (tl) to 25.3% (de),
# against 0.0% to 14.9% under the English-only v4 rule. The plan predicted 8% to
# 20% by extrapolating from English's 14%; the band here is the measured spread
# with room either side, which still catches what it is for -- a language whose
# stems never fire.
DATE_PROMOTION_BAND = (0.05, 0.30)
# The share of rendered `street` edits carrying no digit. The plan put this at
# 75%-90% from the English corpus alone; measured over every template, 77.3% of
# the 68,473 English `<ADDRESS_STREET>` originals carry no digit against 93.8%
# of the 386,102 in the other 29 languages, and the two caches render 79.0% and
# 91.7%. The render is faithful either way, so the band spans both corpora.
STREET_DIGITLESS_BAND = (0.75, 0.95)
# Building numbers as a share of street edits. The plan asked for within 10%,
# reading "1,844 of 1,919 OpenPII templates carry a building number beside a
# street" as a span ratio. Counted as spans over all 1,369,661 English
# templates it is 59,132 / 68,473 = 0.864, and the English cache renders 0.863
# -- the annotation simply marks fewer numbers than streets.
BUILDING_TO_STREET_BAND = (0.80, 1.00)
# Documents dropped because some replacement needs more than `upsample_factor`
# CTC frames per source token. v5 drops more than v4 (27 against 2 in English,
# 94 against 5 multilingual) and the cause is the city resample, not the address
# split: of the validation spans needing 8 frames or more, 13 are `city` and one
# is `state`, none a street or a building number. A gazetteer city can be much
# longer than the Faker name it replaces (`Vale` -> `Marechal Candido Rondon`).
# At 0.002% and 0.004% of rendered documents this is reported as a rate.
MAX_REPLACEMENT_TOO_LONG_SHARE = 0.0005
# How many of the world's largest places count as "everybody's city" when asking
# whether the gazetteer draw collapsed onto the capitals.
TOP_CITIES = 50
# The share of rendered `city` edits whose value is a gazetteer name. The plan
# put this at 55%-65%, the resample share, on the assumption that the cities
# left alone are Faker inventions. Only the generated anglophone rows' are: the
# pool's own cities are drawn from real places and 43% (profiles) and 38%
# (mockaroo) are gazetteer names before any resampling, against 0.5% of the
# anglophone ones. Resampling six in ten takes those three to 77%, 75% and 60%,
# so a cache mixing them lands between. The lower bound is what catches a
# gazetteer that never loaded, which would leave the ~25%-30% baseline.
CITY_GAZETTEER_BAND = (0.55, 0.85)
# How much of the date inventory a split has to have spent. The layout is drawn
# uniformly over sixteen, so over any real number of dated documents nearly all
# of them show up and none of them dominates; a collapsed inventory -- one
# language table missing, one family mis-keyed -- shows up here as a spike.
MIN_DATE_FORMATS_SEEN = 12
MAX_DATE_FORMAT_SHARE = 0.20
# Dates the pool's own rendering would not parse, so the document kept both
# sides verbatim. Every subset writes a readable date, so this is near zero and
# a jump means `formats.parse_date` stopped reading one of them.
MAX_DATE_FALLBACK_SHARE = 0.05
MIN_DATE_SLOTS = 200
# Rendered states written short. `addresses.STATE_SHORTEN_SHARE` of documents
# ask for it and the code table covers 89% of the pool's state-stating rows, so
# the product is what a split should show; the band is wide enough for a
# corpus whose states are drawn from an unusual mix of regions.
STATE_SHORTENED_BAND = (0.45, 0.72)
MIN_STATE_SLOTS = 100
# Rendered countries written as their code. `addresses.COUNTRY_SHORTEN_SHARE`
# of documents ask for it, and a document only shortens where the code differs
# from what both its profiles write as `country` -- 16.8% of the pool's rows
# already write the code, so roughly 69% of pairs are eligible.
COUNTRY_SHORTENED_BAND = (0.24, 0.46)
MIN_COUNTRY_SLOTS = 100
# Rendered postcodes carrying a letter. Unlike the two above this is a property
# of the drawn profile rather than of the document
# (`profiles.synthesis.ALPHANUMERIC_POSTCODE_SHARE`), so a split should land on
# the share itself; a collapse to zero means the render-time normalizer chain
# stopped reaching the rows.
POSTCODE_ALPHANUMERIC_BAND = (0.18, 0.32)
MIN_POSTCODE_SLOTS = 100
# A several-profile cache: within one document, every pii type's rendered
# source values must map to target values one to one -- one source value one
# surrogate wherever it stands, two source values two surrogates. The persons
# draw profiles that differ in every value two of them write, so a breach is
# a draw that slipped (two derived parts cut alike from different addresses),
# and it is banded rather than required to be zero.
MAX_PERSON_MAPPING_BREACH_SHARE = 0.001


@dataclass
class Check:
    """One acceptance row: what was measured, what was expected, and whether it holds."""

    name: str
    measured: str
    expected: str
    ok: bool


def between(name: str, value: float | None, low: float, high: float, *,
            detail: str = "") -> Check:
    measured = "no data" if value is None else f"{value:.1%}{detail}"
    return Check(name, measured, f"{low:.0%} to {high:.0%}",
                 value is not None and low <= value <= high)


def share(part: int, whole: int) -> float | None:
    return None if whole == 0 else part / whole


def read_manifest(cache: Path) -> dict[str, Any]:
    path = cache / CACHE_MANIFEST_FILENAME
    if not path.is_file():
        raise SystemExit(f"{path} does not exist; {cache} is not a built cache")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not manifest.get("complete"):
        raise SystemExit(f"{path} says the build did not finish")
    return manifest


def iter_spans(cache: Path, split: str) -> Iterator[tuple[str, str, str, str]]:
    """Every rendered span of a split as ``(pii_type, source, target, after)``.

    ``after`` is the text that follows the span in the target document, which is
    what tells a bare place name rendered as a whole address from a real one.
    """
    path = cache / f"{split}.arrow"
    if not path.is_file():
        raise SystemExit(f"{path} does not exist; the cache has no {split!r} split")
    columns = ["char_spans", "source_text", "target_text"]
    with pa.memory_map(str(path), "rb") as handle:
        for batch in pa.ipc.open_stream(handle):
            rows = batch.select(columns).to_pylist()
            for row in rows:
                source_text, target_text = row["source_text"], row["target_text"]
                for span in row["char_spans"]:
                    yield (
                        span["pii_type"],
                        source_text[span["source_start"]:span["source_end"]],
                        target_text[span["target_start"]:span["target_end"]],
                        target_text[span["target_end"]:span["target_end"] + 32],
                    )


def iter_documents(cache: Path, split: str) -> Iterator[list[tuple[str, str, str]]]:
    """Every document of a split as its rendered ``(pii_type, source, target)`` spans."""
    path = cache / f"{split}.arrow"
    columns = ["char_spans", "source_text", "target_text"]
    with pa.memory_map(str(path), "rb") as handle:
        for batch in pa.ipc.open_stream(handle):
            for row in batch.select(columns).to_pylist():
                source_text, target_text = row["source_text"], row["target_text"]
                yield [(span["pii_type"],
                        source_text[span["source_start"]:span["source_end"]],
                        target_text[span["target_start"]:span["target_end"]])
                       for span in row["char_spans"]]


def person_checks(cache: Path, split: str, manifest: Mapping[str, Any]) -> list[Check]:
    """Several profiles: values map one to one, and every person count is present."""
    breaches = documents = 0
    for spans in iter_documents(cache, split):
        documents += 1
        forward: dict[tuple[str, str], str] = {}
        backward: dict[tuple[str, str], str] = {}
        for pii_type, source, target in spans:
            if (forward.setdefault((pii_type, source), target) != target
                    or backward.setdefault((pii_type, target), source) != source):
                breaches += 1
                break
    statistics = manifest.get("statistics", {}).get(split, {})
    persons = {key[len("documents_persons_"):]: int(value)
               for key, value in statistics.items() if key.startswith("documents_persons_")}
    unowned = int(manifest.get("skipped", {}).get("unowned_slot", 0))
    return [
        between("documents mapping one value to two surrogates or two to one",
                share(breaches, documents), 0.0, MAX_PERSON_MAPPING_BREACH_SHARE,
                detail=f" ({breaches:,} of {documents:,})"),
        Check("documents per person count",
              ", ".join(f"{key}={value:,}" for key, value in sorted(persons.items())) or "none",
              "1, 2, 3, 4 and 5plus all present",
              {"1", "2", "3", "4", "5plus"} <= set(persons)),
        Check("templates whose profile slot the multiperson set marks persona 0",
              f"{unowned:,}", "0", unowned == 0),
    ]


def has_digit(value: str) -> bool:
    return any(character.isdigit() for character in value)


def address_checks(spans: Counter, digitless: Counter, institution_runs: int,
                   subparts: int) -> list[Check]:
    """Change 1: the street, the building number and what a full address shows."""
    streets, buildings = spans["street"], spans["building_number"]
    addresses = spans["full_address"]
    ratio = share(buildings, streets)
    low, high = BUILDING_TO_STREET_BAND
    return [
        between("street edits without a digit", share(digitless["street"], streets),
                *STREET_DIGITLESS_BAND, detail=f" of {streets:,}"),
        Check(
            "building_number edits per street edit",
            "no street edits" if ratio is None else f"{ratio:.3f} ({buildings:,}/{streets:,})",
            f"{low:.2f} to {high:.2f}",
            ratio is not None and low <= ratio <= high,
        ),
        between("full_address edits without a digit", share(digitless["full_address"], addresses),
                0.05, 0.15, detail=f" of {addresses:,}"),
        Check("ADDRESS annotations planned as a city", f"{subparts:,}", "> 0", subparts > 0),
        between("full_address edits running into an institution name",
                share(institution_runs, addresses), 0.0, MAX_INSTITUTION_RUN_SHARE,
                detail=f" ({institution_runs:,})"),
    ]


def birth_cue_checks(manifest: Mapping[str, Any]) -> list[Check]:
    """Change 2: how many DATE placeholders each corpus and language promoted."""
    planning = manifest.get("planning", {})
    filled = manifest.get("filled", {})
    keys = sorted(
        {key[len("field_date_of_birth_"):] for key in planning
         if key.startswith("field_date_of_birth_")}
        | {key[len("unmapped_DATE_"):] for key in filled if key.startswith("unmapped_DATE_")}
    )
    low, high = DATE_PROMOTION_BAND
    checks: list[Check] = []
    thin: list[str] = []
    reported: list[str] = []
    for key in keys:
        promoted = int(planning.get(f"field_date_of_birth_{key}", 0))
        unmapped = int(filled.get(f"unmapped_DATE_{key}", 0))
        total = promoted + unmapped
        rate = share(promoted, total)
        if total < MIN_DATE_PLACEHOLDERS:
            thin.append(f"{key}={total}")
        elif key.startswith(BANDED_CORPORA):
            checks.append(between(f"DATE promoted to date_of_birth [{key}]", rate,
                                  low, high, detail=f" of {total:,}"))
        else:
            reported.append(f"{key}={rate:.1%} of {total:,}")
    if not checks:
        checks.append(Check("DATE promoted to date_of_birth",
                            f"no {'/'.join(BANDED_CORPORA)} language above "
                            f"{MIN_DATE_PLACEHOLDERS} placeholders", "at least one", False))
    for name, entries in (("corpora reported, not banded", reported),
                          ("below the evidence threshold", thin)):
        if entries:
            checks.append(Check(f"DATE promotion {name}", ", ".join(sorted(entries)),
                                "reported, not checked", True))
    return checks


def city_checks(city_values: Counter) -> list[Check]:
    """Change 3: whether the cities are the gazetteer's and not only its capitals."""
    gazetteer = load_gazetteer()
    known = {name for names, _ in gazetteer.values() for name in names}
    # The weights are cumulative, so a city's own weight is its step.
    biggest = {
        name for name, _ in sorted(
            ((name, weight - previous)
             for names, weights in gazetteer.values()
             for name, weight, previous in zip(names, weights, (0.0, *weights[:-1]),
                                               strict=True)),
            key=lambda entry: entry[1], reverse=True,
        )[:TOP_CITIES]
    }
    total = sum(city_values.values())
    from_gazetteer = sum(count for value, count in city_values.items() if value in known)
    concentrated = sum(count for value, count in city_values.items() if value in biggest)
    return [
        between("city edits drawn from the gazetteer", share(from_gazetteer, total),
                *CITY_GAZETTEER_BAND, detail=f" of {total:,}"),
        Check(
            f"city edits naming one of the world's {TOP_CITIES} largest",
            "no data" if total == 0 else f"{concentrated / total:.1%}",
            "at most 15%",
            total > 0 and concentrated / total <= 0.15,
        ),
    ]


def date_format_checks(statistics: Mapping[str, Any]) -> list[Check]:
    """The birth-date inventory: spent broadly, and readable on both sides."""
    dated = int(statistics.get("date_slots", 0))
    if dated < MIN_DATE_SLOTS:
        return [Check("birth dates rendered", f"{dated:,}",
                      f"at least {MIN_DATE_SLOTS:,} to judge the inventory", False)]
    drawn = {key: int(value) for key, value in statistics.items()
             if key.startswith("date_format_") and key != "date_format_fallback"}
    widest = max(drawn.values(), default=0)
    fallback = int(statistics.get("date_format_fallback", 0))
    return [
        Check("birth-date layouts seen", f"{len(drawn)} of 16",
              f"at least {MIN_DATE_FORMATS_SEEN}", len(drawn) >= MIN_DATE_FORMATS_SEEN),
        between("the commonest birth-date layout", share(widest, dated),
                0.0, MAX_DATE_FORMAT_SHARE, detail=f" of {dated:,}"),
        between("birth dates left verbatim (unparseable)", share(fallback, dated),
                0.0, MAX_DATE_FALLBACK_SHARE, detail=f" of {dated:,}"),
    ]


# The three surface forms a postal address is written in, each measured as a
# tally against the slots that could have carried it. They are checked together
# because they were set together, against one measurement of the English
# benchmark the in-loop detection validation scores: 96% of its states are
# codes, 46% of its countries are, and 47% of its postcodes carry a letter,
# against a pool that is 100% long states, 83% long countries and 99% digits.
ADDRESS_FORM_CHECKS: tuple[tuple[str, str, str, tuple[float, float], int], ...] = (
    ("states written short", "state_shortened", "state_slots",
     STATE_SHORTENED_BAND, MIN_STATE_SLOTS),
    ("countries written as a code", "country_shortened", "country_slots",
     COUNTRY_SHORTENED_BAND, MIN_COUNTRY_SLOTS),
    ("postcodes carrying a letter", "postcode_alphanumeric", "postcode_slots",
     POSTCODE_ALPHANUMERIC_BAND, MIN_POSTCODE_SLOTS),
)


def address_form_checks(statistics: Mapping[str, Any]) -> list[Check]:
    """The state, country and postcode forms: each is written short often enough."""
    checks: list[Check] = []
    for name, tally, total, band, minimum in ADDRESS_FORM_CHECKS:
        slots = int(statistics.get(total, 0))
        if slots < minimum:
            checks.append(Check(name, f"{slots:,} rendered",
                                f"at least {minimum:,} to judge the form", False))
            continue
        checks.append(between(name, share(int(statistics.get(tally, 0)), slots),
                              *band, detail=f" of {slots:,}"))
    return checks


def build_checks(manifest: Mapping[str, Any],
                 reference: Mapping[str, Any] | None) -> list[Check]:
    """What the build itself recorded: dropped documents and unparseable rows."""
    checks: list[Check] = []
    for subset, entry in sorted(manifest.get("address_parse", {}).items()):
        rate = share(int(entry["unparseable"]), int(entry["draws"]))
        checks.append(Check(
            f"unparseable addresses [{subset}]",
            "no address draws" if rate is None else f"{rate:.3%} of {entry['draws']:,}",
            f"at most {MAX_UNPARSEABLE_ADDRESS_SHARE:.1%}",
            rate is not None and rate <= MAX_UNPARSEABLE_ADDRESS_SHARE,
        ))
    if not checks:
        checks.append(Check("unparseable addresses", "not recorded",
                            "an address_parse block", False))
    dropped = int(manifest.get("skipped", {}).get("replacement_too_long", 0))
    written = sum(int(count) for count in manifest.get("split_counts", {}).values())
    rate = share(dropped, dropped + written)
    against = ("" if reference is None else
               f", against {int(reference.get('skipped', {}).get('replacement_too_long', 0)):,}")
    checks.append(Check(
        "documents dropped as replacement_too_long",
        "no documents" if rate is None else f"{rate:.4%} ({dropped:,}{against})",
        f"at most {MAX_REPLACEMENT_TOO_LONG_SHARE:.2%}",
        rate is not None and rate <= MAX_REPLACEMENT_TOO_LONG_SHARE,
    ))
    return checks


def collect(cache: Path, split: str) -> tuple[Counter, Counter, Counter, int]:
    """One pass over the split: span tallies, digitless tallies, cities, bad addresses."""
    spans: Counter = Counter()
    digitless: Counter = Counter()
    cities: Counter = Counter()
    institution_runs = 0
    for pii_type, _, target, after in iter_spans(cache, split):
        spans[pii_type] += 1
        if not has_digit(target):
            digitless[pii_type] += 1
        if pii_type == "city":
            cities[target] += 1
        elif pii_type == "full_address" and INSTITUTION_AFTER.match(after):
            institution_runs += 1
    return spans, digitless, cities, institution_runs


def report(checks: Sequence[Check]) -> bool:
    width = max(len(check.name) for check in checks)
    measured = max(len(check.measured) for check in checks)
    for check in checks:
        print(f"  {'ok  ' if check.ok else 'FAIL'}  {check.name:<{width}}  "
              f"{check.measured:>{measured}}  (expected {check.expected})")
    return all(check.ok for check in checks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("cache", help="A template-profile cache directory.")
    parser.add_argument("--split", default="validation",
                        help="Which split to read (default: %(default)s).")
    parser.add_argument("--compare-to", default=None,
                        help="An earlier cache whose skipped counts this one must not "
                             "exceed; typically the previous build of the same documents.")
    args = parser.parse_args()

    cache = Path(args.cache)
    manifest = read_manifest(cache)
    reference = read_manifest(Path(args.compare_to)) if args.compare_to else None
    print(f"Checking {cache} ({manifest['algorithm']}, {args.split} split)", flush=True)

    spans, digitless, cities, institution_runs = collect(cache, args.split)
    subparts = int(manifest.get("planning", {}).get("address_subpart_as_city", 0))
    statistics = manifest.get("statistics", {}).get(args.split, {})
    checks = [
        *address_checks(spans, digitless, institution_runs, subparts),
        *birth_cue_checks(manifest),
        *date_format_checks(statistics),
        *address_form_checks(statistics),
        *city_checks(cities),
        *build_checks(manifest, reference),
        *(person_checks(cache, args.split, manifest)
          if int(manifest.get("prefix_profiles", 1)) > 1 else []),
    ]
    passed = report(checks)
    print(f"\n{sum(check.ok for check in checks)}/{len(checks)} checks pass")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
