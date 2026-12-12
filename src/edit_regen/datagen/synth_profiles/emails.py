"""How an e-mail local part is built from a name, aimed at a measured real-world distribution.

Shape and decoration are sampled per `(region, domain class)` from the `email_patterns` reference;
uniqueness is resolved on contention (`LocalPartPlan`), not with a suffix. Three shapes are never emitted:
- `foreign_name`: a local part naming someone other than the record, which is a defect.
- `partial`: needs a third name token, and every name here has exactly two.
- `cross_script`: the classifier reporting its own alignment failure, not a form anyone writes.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import MappingProxyType

from ..pii_quality import email_patterns as patterns
from ..pii_quality.email_patterns import Decoration

from .constants import DEFAULT_PACK_DIR
from .rng import derive_seed, feistel, feistel_key

# Ordered so the sampling tables are built deterministically.
EMITTED_SHAPES = (
    patterns.GIVEN_FAMILY,
    patterns.FAMILY_GIVEN,
    patterns.INITIAL_FAMILY,
    patterns.FAMILY_INITIAL,
    patterns.GIVEN_INITIAL,
    patterns.INITIALS,
    patterns.GIVEN_ONLY,
    patterns.FAMILY_ONLY,
    patterns.TRUNCATED,
    patterns.OPAQUE,
)

# Reference cells thinner than this fall back to the pooled `XX` row for their domain class.
MIN_REFERENCE_PAIRS = 400
POOLED_REGION = "XX"

SEPARATOR_BY_NAME = MappingProxyType(
    {name: char for char, name in patterns.SEPARATOR_BY_CHAR.items()} | {"none": "", "mixed": "."}
)
# Digit classes of the reference's decoration axis, and the widths each admits.
WIDTHS_BY_DIGIT_CLASS = MappingProxyType(
    {"none": (0,), "1-2": (1, 2), "3-4": (3, 4), "5+": (5, 6, 7, 8)}
)

# Eight digits covers a 10M build; the permutation keeps a digit tail from reading as a counter.
UNIQUIFIER_SPACE = 10**8

# Always concatenated, never one word alone: most English nouns are somebody's surname and read as `foreign_name`.
HANDLE_WORDS = (
    "amber", "anchor", "arcade", "aurora", "banjo", "beacon", "blizzard", "bramble", "breeze",
    "cactus", "canyon", "cedar", "cinder", "citrus", "clover", "cobalt", "comet", "compass",
    "copper", "coral", "crimson", "cypress", "dazzle", "delta", "denim", "dorsal", "dusk",
    "ember", "fable", "fathom", "fern", "flint", "frost", "galaxy", "garnet", "gizmo", "glacier",
    "granite", "gravel", "harbour", "hazel", "hollow", "indigo", "ivory", "jade", "jasper",
    "juniper", "kettle", "lagoon", "lantern", "lattice", "lichen", "lumen", "magma", "maple",
    "marble", "meadow", "meteor", "mosaic", "nebula", "nickel", "nimbus", "nomad", "novel",
    "obsidian", "onyx", "opal", "orbit", "otter", "pebble", "pepper", "pewter", "pixel", "plasma",
    "prism", "pumice", "quartz", "quiver", "radish", "rapid", "ripple", "rocket", "rubble",
    "saffron", "sable", "sapphire", "scarlet", "shadow", "silver", "solstice", "spruce",
    "tandem", "thistle", "thunder", "timber", "topaz", "trellis", "tundra", "umber", "velvet",
    "vertex", "vinyl", "walnut", "willow", "zenith", "zephyr", "zigzag",
)
HANDLE_PARTICLES = ("the", "my", "not", "so", "ur", "one", "two", "big", "old", "new")

# Alphabetic material beyond the name, filling the `extra=1` decoration half; one initial is not enough.
AFFIXES = ("pro", "web", "box", "net", "grp", "xx", "zz", "qx", "vv", "kk")

# Share of digit runs spelled from the birth date rather than the uniquifier; each such draw costs uniqueness.
BIRTH_DIGIT_SHARE = 0.55

MAX_LOCAL_LENGTH = 64
MIN_TRUNCATION = patterns.MIN_TRUNCATION


@dataclass(frozen=True)
class EmailMix:
    """Per-`(region, domain class)` cumulative sampling tables, with a pooled `XX` row per domain class."""

    shape_cdf_by_cell: Mapping[str, tuple[tuple[str, float], ...]]
    decoration_cdf_by_cell: Mapping[str, tuple[tuple[str, float], ...]]
    domain_class_by_domain: Mapping[str, str]

    def cell(self, region: str, domain: str) -> str:
        """The table row this record draws from, after the thin-region fallback."""
        domain_class = self.domain_class_by_domain.get(domain, patterns.OTHER)
        key = f"{region}|{domain_class}"
        return key if key in self.shape_cdf_by_cell else f"{POOLED_REGION}|{domain_class}"

    def shape_for(self, cell: str, profile_id: str, salt: object) -> str:
        return _draw(self.shape_cdf_by_cell[cell], "email-shape", salt, profile_id)

    def decoration_for(self, cell: str, profile_id: str, salt: object) -> Decoration:
        key = _draw(self.decoration_cdf_by_cell[cell], "email-decoration", salt, profile_id)
        return Decoration.from_key(key)


# Fine enough that a 0.1% reference cell is reachable.
_DRAW_RESOLUTION = 1_000_000


def _draw(cdf: Sequence[tuple[str, float]], *seed_parts: object) -> str:
    """The entry a hash of `seed_parts` lands on; hash-derived so the e-mail does not shift later fields."""
    point = (derive_seed(*seed_parts) % _DRAW_RESOLUTION) / _DRAW_RESOLUTION
    for value, ceiling in cdf:
        if point < ceiling:
            return value
    return cdf[-1][0]


def _cdf(weight_by_value: Mapping[str, float]) -> tuple[tuple[str, float], ...]:
    """Cumulative distribution over sorted keys, normalized. Empty input yields an empty tuple."""
    total = sum(weight_by_value.values())
    if total <= 0:
        return ()
    cumulative = 0.0
    out: list[tuple[str, float]] = []
    for value in sorted(weight_by_value):
        cumulative += weight_by_value[value] / total
        out.append((value, cumulative))
    return tuple(out)


def provenance_for(shape: str) -> str:
    """`handle:opaque` for the one shape carrying no identity, else `name_derived:<shape>`."""
    return "handle:opaque" if shape == patterns.OPAQUE else f"name_derived:{shape}"


def uniquifier(global_index: int, *, seed: object = 0, salt: object = 0) -> int:
    """A scattered but injective stand-in for the record's index in `[0, 10**8)`, for a fixed `salt`."""
    return feistel(
        global_index % UNIQUIFIER_SPACE,
        feistel_key("email-uniquifier", seed, salt),
        UNIQUIFIER_SPACE,
    )


def _digits_for(
    decoration: Decoration, born: date, unique: int, profile_id: str, salt: object
) -> str:
    """The digit run, from the birth date or the uniquifier, at a width drawn inside the sampled class."""
    widths = WIDTHS_BY_DIGIT_CLASS[decoration.digits]
    width = widths[derive_seed("email-width", salt, profile_id) % len(widths)]
    if width == 0:
        return ""
    from_birth = (derive_seed("email-digit-source", salt, profile_id) % 1000) / 1000 < BIRTH_DIGIT_SHARE
    if from_birth:
        if width == 2:
            return f"{born.year % 100:02d}"
        if width == 4:
            return str(born.year)
        if width == 3:
            return f"{born.timetuple().tm_yday:03d}"
    return f"{unique % 10**width:0{width}d}"


def _handle(profile_id: str, salt: object) -> str:
    """An `opaque` local part: two pieces run together, never a bare word (see `HANDLE_WORDS`)."""
    word = HANDLE_WORDS[derive_seed("handle-word", salt, profile_id) % len(HANDLE_WORDS)]
    others = [other for other in HANDLE_WORDS if other != word]
    second = others[derive_seed("handle-second", salt, profile_id) % len(others)]
    particle = HANDLE_PARTICLES[derive_seed("handle-particle", salt, profile_id) % len(HANDLE_PARTICLES)]
    style = derive_seed("handle-style", salt, profile_id) % 5
    if style == 0:
        return f"{word}{second}"
    if style == 1:
        return f"{particle}{word}"
    if style == 2:
        return f"{word}{particle}"
    if style == 3:
        return f"{particle}{word}{second}"
    return f"{word}{second}{particle}"


def _truncate(given: str, family: str, profile_id: str, salt: object) -> str | None:
    """A prefix of one name part no shorter than `MIN_TRUNCATION`, with the other part absent, or None."""
    candidates = [token for token in (family, given) if len(token) > MIN_TRUNCATION + 1]
    if not candidates:
        return None
    token = candidates[derive_seed("truncate-token", salt, profile_id) % len(candidates)]
    widths = range(MIN_TRUNCATION, len(token))
    return token[: widths[derive_seed("truncate-width", salt, profile_id) % len(widths)]]


def _core(
    shape: str, given: str, family: str, separator: str, profile_id: str, salt: object
) -> tuple[str, str]:
    """The name material for a shape and the shape actually realised; they differ only when a name is too short."""
    given_initial, family_initial = given[:1], family[:1]
    if shape == patterns.GIVEN_FAMILY:
        return f"{given}{separator}{family}", shape
    if shape == patterns.FAMILY_GIVEN:
        return f"{family}{separator}{given}", shape
    if shape == patterns.INITIAL_FAMILY:
        # The initial must open the local part; `_initial_beside` only reads a run starting at position 0.
        return f"{given_initial}{separator}{family}", shape
    if shape == patterns.FAMILY_INITIAL:
        return f"{family}{separator}{given_initial}", shape
    if shape == patterns.GIVEN_INITIAL:
        return f"{given}{separator}{family_initial}", shape
    if shape == patterns.INITIALS:
        return f"{given_initial}{family_initial}", shape
    if shape == patterns.GIVEN_ONLY:
        return given, shape
    if shape == patterns.FAMILY_ONLY:
        return family, shape
    if shape == patterns.TRUNCATED:
        truncated = _truncate(given, family, profile_id, salt)
        if truncated is None:
            return family, patterns.FAMILY_ONLY
        return truncated, shape
    if shape == patterns.OPAQUE:
        return _handle(profile_id, salt), shape
    raise ValueError(f"unknown shape {shape!r}")


def _tidy(local: str) -> str:
    """Strip the separator artifacts `check_email` rejects outright."""
    while ".." in local:
        local = local.replace("..", ".")
    return local.strip("._-")[:MAX_LOCAL_LENGTH]


@dataclass(frozen=True)
class LocalPartPlan:
    """A local part split at the digit run, so contention can be resolved without redrawing it.

    Short-token shapes collide by design, as real handles do; the caller, which sees the whole
    column, takes the first run on the ladder nobody in the same stem has taken. `ladder[0]` is the
    sampled decoration, so an uncontested stem keeps exactly what the reference drew.
    """

    stem: str
    shape: str
    sampled_digits: str
    born: date
    unique: int

    def assemble(self, digits: str) -> str:
        # The stem yields, the digits stay, or the cap would collapse the whole ladder to one address.
        return _tidy(f"{self.stem[:MAX_LOCAL_LENGTH - len(digits)]}{digits}")

    @property
    def preferred(self) -> str:
        """The address this record would take if nobody else wanted its stem."""
        return self.assemble(self.sampled_digits)

    def options(self) -> Iterator[str]:
        """Digit runs in the order a person would try them: birth-date runs first, then an endless uniquifier tail."""
        seen: set[str] = set()

        def fresh(candidate: str) -> bool:
            if candidate in seen:
                return False
            seen.add(candidate)
            return True

        for candidate in (
            self.sampled_digits,
            f"{self.born.year % 100:02d}",
            str(self.born.year),
            f"{self.born.day:02d}{self.born.month:02d}",
            f"{self.born.timetuple().tm_yday:03d}",
            *(f"{self.unique % 10**width:0{width}d}" for width in range(2, 9)),
        ):
            if fresh(candidate):
                yield candidate
        attempt = 1
        while True:
            candidate = f"{(self.unique + attempt) % UNIQUIFIER_SPACE:08d}"
            if fresh(candidate):
                yield candidate
            attempt += 1


def plan_local_part(
    profile_id: str,
    *,
    given: str,
    family: str,
    born: date,
    unique: int,
    mix: EmailMix,
    cell: str,
    salt: object = 0,
) -> LocalPartPlan:
    """Sample a shape and a decoration for one record and build everything but the digit run."""
    shape = mix.shape_for(cell, profile_id, salt)
    decoration = mix.decoration_for(cell, profile_id, salt)
    separator = SEPARATOR_BY_NAME.get(decoration.separator, "")

    core, realised = _core(shape, given, family, separator, profile_id, salt)

    # An affix on an `initials` local part would stop it classifying as one.
    affix = ""
    if decoration.extra_alpha and realised not in (patterns.INITIALS, patterns.OPAQUE):
        chosen = AFFIXES[derive_seed("email-affix", salt, profile_id) % len(AFFIXES)]
        affix = f"{separator}{chosen}"

    return LocalPartPlan(
        stem=f"{core}{affix}",
        shape=realised,
        sampled_digits=_digits_for(decoration, born, unique, profile_id, salt),
        born=born,
        unique=unique,
    )


def build_email_mix(domains: Sequence[str]) -> dict[str, object]:
    """Slice the measured reference into sampling tables; raises rather than falling back to a uniform mix."""
    reference = patterns.load_reference()
    if reference is None:
        raise FileNotFoundError(
            f"no email pattern reference at {patterns.reference_path()}; "
            "run python -m src.edit_regen.datagen.commands.fetch_pii_reference_data --what email_patterns first"
        )
    shape_counts, decoration_counts = reference["shape"], reference["decoration"]

    domain_class_by_domain = {domain: patterns.classify_domain(f"x@{domain}") for domain in domains}
    classes = sorted(set(domain_class_by_domain.values()))
    regions = sorted({key.partition("|")[0] for key in shape_counts})

    shape_cdf: dict[str, tuple[tuple[str, float], ...]] = {}
    decoration_cdf: dict[str, tuple[tuple[str, float], ...]] = {}
    for domain_class in classes:
        for region in [*regions, POOLED_REGION]:
            pooled = region == POOLED_REGION
            shapes = _emittable(
                patterns.slice_shapes(shape_counts, None if pooled else region, domain_class)
            )
            if sum(shapes.values()) < MIN_REFERENCE_PAIRS and not pooled:
                continue
            decorations = _decoration_slice(
                decoration_counts, None if pooled else region, domain_class
            )
            if not shapes or not decorations:
                continue
            cell = f"{region}|{domain_class}"
            shape_cdf[cell] = _cdf(shapes)
            decoration_cdf[cell] = _cdf(decorations)
    return {
        "shape": {cell: [list(entry) for entry in cdf] for cell, cdf in shape_cdf.items()},
        "decoration": {cell: [list(entry) for entry in cdf] for cell, cdf in decoration_cdf.items()},
        "domain_class": domain_class_by_domain,
    }


def _emittable(shapes: Mapping[str, float]) -> dict[str, float]:
    """The reference's shape distribution restricted to `EMITTED_SHAPES`; the excluded mass is renormalized away."""
    return {shape: shapes.get(shape, 0.0) for shape in EMITTED_SHAPES if shapes.get(shape, 0.0) > 0}


def _decoration_slice(
    counts: Mapping[str, int], region: str | None, domain_class: str
) -> dict[str, float]:
    """Collapse the `region|domain_class|decoration` table to a decoration distribution."""
    out: dict[str, float] = {}
    for key, count in counts.items():
        key_region, _, rest = key.partition("|")
        key_class, _, key_decoration = rest.partition("|")
        if region is not None and key_region != region:
            continue
        if key_class != domain_class:
            continue
        out[key_decoration] = out.get(key_decoration, 0.0) + count
    return out


def email_mix_from_dict(payload: Mapping[str, object]) -> EmailMix:
    return EmailMix(
        shape_cdf_by_cell={
            cell: tuple((value, float(ceiling)) for value, ceiling in rows)
            for cell, rows in payload["shape"].items()  # type: ignore[union-attr]
        },
        decoration_cdf_by_cell={
            cell: tuple((value, float(ceiling)) for value, ceiling in rows)
            for cell, rows in payload["decoration"].items()  # type: ignore[union-attr]
        },
        domain_class_by_domain=dict(payload["domain_class"]),  # type: ignore[arg-type]
    )


EMAIL_MIX_FILENAME = "email_shapes.json"


def load_email_mix(pack_dir: Path = DEFAULT_PACK_DIR) -> EmailMix:
    """The measured local-part distribution; raises when absent rather than falling back to templates."""
    path = pack_dir / EMAIL_MIX_FILENAME
    if not path.exists():
        raise FileNotFoundError(
            f"no e-mail mix at {path}; run python -m src.edit_regen.datagen.commands.build_synth_profile_resources first"
        )
    return email_mix_from_dict(json.loads(path.read_text(encoding="utf-8")))
