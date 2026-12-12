"""Re-spelling values without changing them.

Each record renders each field in one of several valid spellings and keeps the canonical value
alongside. Nothing here constructs or alters a value, and every variant must reach the same
verdict as the canonical form. The variant is chosen by hashing the profile id outside the RNG
stream, so adding a variant does not shift any other field. `postcode` and `passport` vary in
case only and `driver_license` not at all, because the validator compares those as raw strings.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import date
from types import MappingProxyType

from ..common.email_forms import OBFUSCATED_AT_TOKENS

from .financial import format_card, format_iban
from .network import format_mac
from .phones import format_variants as phone_variants
from .rng import variant_choice
from .tables import FAMILY_NAME_FIRST_REGIONS

# Indexed modulo by the variant choice: changing this tuple re-spells every synthetic DOB. Only
# formats `checks.temporal.PARSE_FORMATS` parses on its fast path; anything else costs a millisecond.
RENDER_DATE_FORMATS = ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d.%m.%Y", "%d-%m-%Y", "%Y/%m/%d", "%d %b %Y")

CARD_STYLES = ("space", "hyphen", "bare")
IBAN_STYLES = ("compact", "grouped", "compact", "lower")
MAC_STYLES = ("colon", "hyphen", "cisco", "upper")
COUNTRY_STYLES = ("name", "name", "alpha2")
NAME_STYLES = ("plain", "plain", "comma", "initial")


def _render_email(value: str, index: int) -> str:
    """Plain, or one of the obfuscations `contact.deobfuscate_email` recovers."""
    if index == 0 or "@" not in value:
        return value
    token = OBFUSCATED_AT_TOKENS[(index - 1) % len(OBFUSCATED_AT_TOKENS)]
    local, _, domain = value.partition("@")
    if index % 4 == 3:
        domain = domain.replace(".", "[dot]")
    return f"{local}{token}{domain}"


def _render_date(value: str, index: int) -> str:
    return date.fromisoformat(value).strftime(RENDER_DATE_FORMATS[index % len(RENDER_DATE_FORMATS)])


def _name_parts(value: str, region: str, given: str | None, family: str | None) -> tuple[str, str] | None:
    """`(given, family)` for a full name, or None when it cannot be established.

    Splitting must honour `FAMILY_NAME_FIRST_REGIONS`, or the family name gets initialised.
    """
    if given and family:
        return given, family
    tokens = value.split()
    if len(tokens) != 2:
        return None
    return (tokens[1], tokens[0]) if region in FAMILY_NAME_FIRST_REGIONS else (tokens[0], tokens[1])


def _render_name(
    value: str, index: int, *, region: str, given: str | None = None, family: str | None = None
) -> str:
    style = NAME_STYLES[index % len(NAME_STYLES)]
    if style == "plain":
        return value
    parts = _name_parts(value, region, given, family)
    if parts is None:
        return value
    given_part, family_part = parts
    if style == "comma":
        return f"{family_part}, {given_part}"
    return f"{given_part[:1]}. {family_part}" if given_part else value


def _render_postcode(value: str, index: int) -> str:
    """Case only; anything else changes the folded key the postal registry is searched by."""
    return value.upper() if index % 2 else value


def _render_url(value: str, index: int) -> str:
    style = index % 4
    if style == 1:
        return value.replace("https://", "")
    if style == 2:
        return value.replace("www.", "")
    if style == 3:
        return f"{value}/about"
    return value


def _render_passport(value: str, index: int) -> str:
    return value.lower() if index % 3 == 1 else value


def _render_identifier(value: str, index: int) -> str:
    """Separator conventions the validator strips before comparison."""
    if index % 3 == 0 or not value.isdigit() or len(value) < 6:
        return value
    third = len(value) // 3
    separator = "-" if index % 3 == 1 else " "
    return separator.join((value[:third], value[third : 2 * third], value[2 * third :]))


def _render_country(value: str, index: int, region: str) -> str:
    return region if COUNTRY_STYLES[index % len(COUNTRY_STYLES)] == "alpha2" else value


# `field -> (n_variants, renderer)`; a field absent here is emitted verbatim.
RENDERER_BY_FIELD: Mapping[str, tuple[int, Callable[[str, int], str]]] = MappingProxyType(
    {
        "email": (5, _render_email),
        "date_of_birth": (len(RENDER_DATE_FORMATS), _render_date),
        "postcode": (2, _render_postcode),
        "url": (4, _render_url),
        "passport": (3, _render_passport),
        "national_id": (3, _render_identifier),
        "tax_id": (3, _render_identifier),
        "credit_card_number": (len(CARD_STYLES), lambda v, i: format_card(v, CARD_STYLES[i % len(CARD_STYLES)])),
        "iban": (len(IBAN_STYLES), lambda v, i: format_iban(v, IBAN_STYLES[i % len(IBAN_STYLES)])),
        "mac_address": (len(MAC_STYLES), lambda v, i: format_mac(v, MAC_STYLES[i % len(MAC_STYLES)])),
    }
)

# `name`, `phone_number` and `country` need the region too, so they are rendered outside the table.
VARIANT_FIELDS = tuple(sorted({*RENDERER_BY_FIELD, "name", "phone_number", "country", "address"}))


def render(
    field: str,
    value: str | None,
    *,
    profile_id: str,
    region: str,
    seed: object = 0,
    given_name: str | None = None,
    last_name: str | None = None,
) -> str | None:
    """One valid spelling of `value`, chosen deterministically from the profile id."""
    if value is None or value == "":
        return value
    if field == "phone_number":
        variants = tuple(phone_variants(value, region))
        return variants[variant_choice(profile_id, field, len(variants), salt=seed)]
    if field == "country":
        return _render_country(value, variant_choice(profile_id, field, len(COUNTRY_STYLES), salt=seed), region)
    if field == "name":
        index = variant_choice(profile_id, field, len(NAME_STYLES), salt=seed)
        return _render_name(value, index, region=region, given=given_name, family=last_name)
    entry = RENDERER_BY_FIELD.get(field)
    if entry is None:
        return value
    n_variants, renderer = entry
    return renderer(value, variant_choice(profile_id, field, n_variants, salt=seed))


def render_all(
    values: Mapping[str, str | None], *, profile_id: str, region: str, seed: object = 0
) -> dict[str, str | None]:
    """Every field re-spelled, with the address recomposed so its rendered components still appear in it verbatim."""
    rendered = {
        name: render(
            name,
            value,
            profile_id=profile_id,
            region=region,
            seed=seed,
            given_name=values.get("given_name"),
            last_name=values.get("last_name"),
        )
        for name, value in values.items()
    }
    if values.get("address"):
        from .geo import compose_address

        components = {
            name: rendered[name]
            for name in ("building_number", "street", "city", "state", "postcode", "country")
            if rendered.get(name)
        }
        rendered["address"] = compose_address(components, region)
    return rendered


def canonical_field(field: str) -> str:
    return f"{field}_canonical"

