"""Structural checks for values with no mechanical ground truth.

Nothing here returns INVALID on a shape heuristic alone; the only INVALID outcomes are a generation
artifact inside the value and a value that is definitively a different kind.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from types import MappingProxyType

from ...common.labels import ARTIFACT_PATTERNS
from ...common.value_patterns import CREDITCARD_RE, EMAIL_RE, has_artifacts, letters_for, normalize_text

from .. import gazetteers
from ..registry import register
from ..taxonomy import Kind
from ..verdict import CheckResult, Status, ValueContext

MAX_NAME_LENGTH = 80
MAX_PLACE_LENGTH = 120
MAX_FREE_TEXT_LENGTH = 300
DOTTED_QUAD_RE = re.compile(r"\d{1,3}(?:\.\d{1,3}){3}")

# Kinds whose values should not look like a machine identifier.
NAME_LIKE_KINDS = frozenset({Kind.PERSON_NAME, Kind.CITY, Kind.STREET, Kind.ORGANIZATION, Kind.OCCUPATION})

MAX_LENGTH_BY_KIND = {
    Kind.PERSON_NAME: MAX_NAME_LENGTH,
    Kind.CITY: MAX_PLACE_LENGTH,
    Kind.STREET: MAX_PLACE_LENGTH,
    Kind.ADDRESS: MAX_FREE_TEXT_LENGTH,
    Kind.ORGANIZATION: MAX_PLACE_LENGTH,
    Kind.OCCUPATION: MAX_PLACE_LENGTH,
    Kind.USERNAME: MAX_NAME_LENGTH,
    Kind.FREE_TEXT: MAX_FREE_TEXT_LENGTH,
}


# Thoroughfare types by language. A miss is only ever SUSPECT (`Broadway`), and languages absent
# from the table are not judged.
STREET_TYPES_BY_LANGUAGE = MappingProxyType(
    {
        # USPS Publication 28 suffixes, taken from the postal standard rather than Faker's list so
        # the check does not score a generator against its own vocabulary.
        "en": frozenset(
            "alley anex annex arcade avenue bayou beach bend bluff bluffs bottom boulevard branch "
            "bridge brook brooks burg burgs bypass camp canyon cape causeway center centers circle "
            "circles cliff cliffs club common commons corner corners course court courts cove coves "
            "creek crescent crest crossing crossroad crossroads curve dale dam divide drive drives "
            "estate estates expressway extension extensions fall falls ferry field fields flat "
            "flats ford fords forest forge forges fork forks fort freeway garden gardens gateway "
            "glen glens green greens grove groves harbor harbors haven heights highway hill hills "
            "hollow inlet island islands isle junction junctions key keys knoll knolls lake lakes "
            "land landing lane light lights loaf lock locks lodge loop mall manor manors meadow "
            "meadows mews mill mills mission motorway mount mountain mountains neck orchard oval "
            "overpass park parks parkway parkways pass passage path pike pine pines place plain "
            "plains plaza point points port ports prairie radial ramp ranch rapid rapids rest ridge "
            "ridges river road roads route row rue run shoal shoals shore shores skyway spring "
            "springs spur spurs square squares station stravenue stream street streets summit "
            "terrace throughway trace track trafficway trail trailer tunnel turnpike underpass "
            "union unions valley valleys viaduct view views village villages ville vista walk walks "
            "wall way ways well wells "
            "st ave av blvd rd ln dr ct pl ter cir hwy pkwy sq trl xing pt mt jct".split()
        ),
        "fr": frozenset("rue avenue boulevard impasse allee allée chemin place quai route cours voie".split()),
        "de": frozenset(
            "strasse straße str weg allee platz gasse ring damm ufer chaussee steig pfad".split()
        ),
        "es": frozenset("calle avenida avda plaza paseo camino carretera ronda travesia travesía via".split()),
        "it": frozenset("via viale piazza corso vicolo strada largo lungomare piazzale".split()),
        "pl": frozenset("ulica ul aleja al plac osiedle os bulwar rondo".split()),
        "nl": frozenset("straat laan weg plein singel gracht kade dijk dreef".split()),
        "pt": frozenset("rua avenida travessa largo praca praça estrada alameda".split()),
        "sv": frozenset("gatan gata vagen vägen granden gränden torget allen allén".split()),
        "da": frozenset("gade vej alle allé plads boulevard".split()),
        "cs": frozenset("ulice namesti náměstí trida třída nabrezi nábřeží".split()),
        "fi": frozenset("katu tie kuja polku puistotie raitti".split()),
    }
)

# O*NET is an English-language taxonomy, so occupations are only looked up for English records.
OCCUPATION_LOOKUP_LANGUAGES = frozenset({"en", None})


def _street_type_check(text: str, context: ValueContext) -> CheckResult | None:
    """Whether the value contains a thoroughfare type from the record's language."""
    types = STREET_TYPES_BY_LANGUAGE.get((context.language or "").lower())
    if types is None:
        return None
    tokens = set(gazetteers.fold(text).split())
    hit = tokens & types
    if hit:
        return CheckResult("street_type", Status.VALID, evidence={"type": sorted(hit)[0]})
    return CheckResult("street_type", Status.SUSPECT, f"no {context.language} thoroughfare type in the value")


def _name_known_check(text: str) -> CheckResult | None:
    """Whether the whole value or any of its tokens is a recorded given or family name."""
    tokens = [t for t in gazetteers.fold(text).split() if len(t) > 1]
    if not tokens:
        return None
    candidates = [text, *tokens]
    given = gazetteers.any_contains(gazetteers.GIVEN_NAMES, candidates)
    family = gazetteers.any_contains(gazetteers.FAMILY_NAMES, candidates)
    if given is None and family is None:
        return None
    if given or family:
        source = "given" if given else "family"
        return CheckResult("name_known", Status.VALID, evidence={"matched": source})
    return CheckResult("name_known", Status.SUSPECT, "no part of the value is a recorded personal name")


def _lookup_check(name: str, check_name: str, text: str, detail: str) -> CheckResult | None:
    """One membership test against a reference set, or None when the set is unavailable."""
    found = gazetteers.contains(name, text)
    if found is None:
        return None
    return CheckResult(check_name, Status.VALID) if found else CheckResult(check_name, Status.SUSPECT, detail)


def _authority_checks(text: str, context: ValueContext) -> list[CheckResult]:
    """Reference-data lookups for the kinds that have an authority to consult."""
    if context.kind is Kind.PERSON_NAME:
        result = _name_known_check(text)
        return [result] if result is not None else []
    if context.kind is Kind.CITY:
        result = _lookup_check(gazetteers.CITIES, "city_known", text, "not a place in the world gazetteer")
        return [result] if result is not None else []
    if context.kind is Kind.OCCUPATION and (context.language or None) in OCCUPATION_LOOKUP_LANGUAGES:
        result = _lookup_check(gazetteers.OCCUPATIONS, "occupation_known", text, "not an O*NET occupation title")
        return [result] if result is not None else []
    if context.kind is Kind.STREET:
        result = _street_type_check(text, context)
        return [result] if result is not None else []
    return []


def _misclassified_as(text: str) -> str | None:
    """Name the kind this value obviously is, if it is obviously not the kind it was labelled."""
    if EMAIL_RE.fullmatch(text):
        return "EMAIL"
    if DOTTED_QUAD_RE.fullmatch(text):
        return "IPV4"
    if CREDITCARD_RE.fullmatch(text) and sum(c.isdigit() for c in text) >= 12:
        return "CREDIT_CARD"
    return None


@register(
    Kind.PERSON_NAME,
    Kind.USERNAME,
    Kind.STREET,
    Kind.CITY,
    Kind.ADDRESS,
    Kind.ORGANIZATION,
    Kind.OCCUPATION,
    Kind.FREE_TEXT,
)
def check_textlike(value: str, context: ValueContext) -> Sequence[CheckResult]:
    text = normalize_text(value).strip()
    checks: list[CheckResult] = []

    if has_artifacts(text, ARTIFACT_PATTERNS):
        checks.append(CheckResult("artifact_in_value", Status.INVALID, "generation leftover inside the value"))
        return checks
    checks.append(CheckResult("artifact_in_value", Status.VALID))

    mistaken = _misclassified_as(text)
    if mistaken is not None:
        checks.append(
            CheckResult("label_kind_mismatch", Status.INVALID, f"labelled {context.label} but is a {mistaken}")
        )
        return checks
    checks.append(CheckResult("label_kind_mismatch", Status.VALID))

    limit = MAX_LENGTH_BY_KIND.get(context.kind, MAX_FREE_TEXT_LENGTH)
    if len(text) > limit:
        checks.append(CheckResult("length_bounds", Status.SUSPECT, f"{len(text)} characters"))
    else:
        checks.append(CheckResult("length_bounds", Status.VALID))

    if context.kind in NAME_LIKE_KINDS and context.script:
        checks.append(_script_consistency(text, context))

    authority = _authority_checks(text, context)
    if authority:
        checks.extend(authority)
        return checks
    # A placeholder that a later cross-field corroboration supersedes.
    checks.append(CheckResult("no_value_validator", Status.UNCHECKED, "no authority for this kind"))
    return checks


def _script_consistency(text: str, context: ValueContext) -> CheckResult:
    """Whether the value's letters belong to the script the record claims."""
    letters = letters_for(context.script or "Latn", context.language or "")
    stripped = re.sub(rf"[^{letters}]", "", text)
    alphabetic = [c for c in text if c.isalpha()]
    if not alphabetic:
        return CheckResult("script_consistency", Status.SUSPECT, "no letters in value")
    share = len(stripped) / len(alphabetic)
    if share >= 1.0:
        return CheckResult("script_consistency", Status.VALID)
    return CheckResult(
        "script_consistency",
        Status.SUSPECT,
        f"{1 - share:.0%} of letters outside {context.script}",
        {"script": context.script or ""},
    )
