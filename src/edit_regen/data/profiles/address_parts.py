"""A pool row's ``address``, cut into the parts a placeholder can ask for.

The pool states one whole ``address`` per row -- ``street, number, postcode,
city, country`` for ``profiles`` and ``number street`` for the other subsets --
and keeps it. A street, a building number and the region-joined street line
are cut out of it here, when a document asks for one.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


# The trailing parts a `profiles` address restates from the row's own
# columns. They are left in the profile -- the pool states the whole address
# and so does every rendering of it -- and cut off only when the street and
# the building number are read out of it (`address_body`).
ADDRESS_SUFFIX_FIELDS = ("postcode", "city", "country")
# How many of a subset's drawn rows may state an address the parser cannot cut
# into a street and a number before the template build refuses its own output.
# Measured at 0 of 400,000 rows over both pool subsets, so anything above this
# means the source changed shape, not that a few rows are odd.
MAX_UNPARSEABLE_ADDRESS_SHARE = 0.001

# A secondary unit written in front of the street, which is what
# `anglophone.AnglophoneProfiles` puts there for one row in eight (`Flat 12B,
# 5 High St`). It belongs to neither part: a `<ADDRESS_STREET>` placeholder is
# never a unit and no corpus has a placeholder for one, so it is cut off before
# the number is found and put back only by `street_line`, which is what a
# composed `full_address` renders.
ADDRESS_UNIT_PREFIX = re.compile(
    r"(?i)^(?:flat|apt\.?|apartment|unit|suite|ste\.?|room|rm\.?)\s+\S+,\s*"
)
# A building number, as the three subsets write one: digits, possibly with a
# letter, a slash or a dash after them (`217`, `12A`, `12/14`, `115-117`).
ADDRESS_NUMBER = re.compile(r"^\d[\w./-]*$")
# How a street and its building number are written together, by the region the
# row states. `profiles` renders every locale as `street, number`, so without
# this a German row would keep saying `Lübsstraße, 115`; a region outside the
# table keeps the order its own `address` was written in, which is the only
# evidence the pool offers for the regions only `mockaroo_profiles` covers.
STREET_LINE_ORDERS: dict[str, str] = {
    **{region: "{number} {street}"
       for region in ("US", "GB", "IE", "CA", "AU", "BR", "FR")},
    **{region: "{street} {number}"
       for region in ("DE", "NL", "PL", "SE", "DK")},
    **{region: "{street}, {number}" for region in ("ES", "IT", "PT")},
}


class UnparseableAddress(ValueError):
    """A row states an address that is neither `street, number` nor `number street`.

    Raised rather than passed through: a build that silently rendered the
    whole address where a bare street was asked for would teach the gate that a
    street carries a postcode. The build counts these per subset
    (`statistics.unparseable_address_<subset>`) and refuses above
    :data:`MAX_UNPARSEABLE_ADDRESS_SHARE`.
    """


@dataclass(frozen=True)
class AddressParts:
    """One row's ``address`` cut into the parts a placeholder can ask for.

    ``unit`` is the secondary designator and its separator, verbatim and
    including the trailing comma and space, or ``""``. ``order`` is the join
    the row itself was written with, used where :data:`STREET_LINE_ORDERS` does
    not name the region.
    """

    unit: str
    building_number: str
    street: str
    order: str


def address_body(row: Mapping[str, Any]) -> str:
    """The row's ``address`` without the parts it restates from its own columns.

    The ``profiles`` subset writes every address as ``street, number, postcode,
    city, country``, where the last three parts are the row's own ``postcode``,
    ``city`` and ``country`` verbatim (checked over all 7,161,502 rows: no
    exception). The profile keeps that whole string -- it is what the pool
    states, so it is what a rendered profile shows and what a document may be
    asked to reproduce -- and only the readers that want a street or a building
    number cut the suffix off, which is what this does.

    The suffix is matched against the row's fields rather than split on commas:
    one country name ("Netherlands, Kingdom Of The") contains a comma itself.
    An address that does not carry it is returned unchanged, which is both the
    ``number street`` the mockaroo and generated rows write and the honest
    answer for a row whose columns disagree with its address.
    """
    address = str(row.get("address") or "")
    parts = [
        "" if row.get(field) is None else str(row[field])
        for field in ADDRESS_SUFFIX_FIELDS
    ]
    if not any(parts):
        return address
    suffix = ", " + ", ".join(parts)
    if address.endswith(suffix) and len(address) > len(suffix):
        return address[: -len(suffix)]
    return address


def parse_address(row: Mapping[str, Any]) -> AddressParts:
    """Cut a row's ``address`` into its unit, building number and street.

    The three subsets write two forms between them -- ``street, number`` for
    ``profiles``, behind the ``postcode, city, country`` the row also states in
    its own columns, and ``number street`` for ``mockaroo_profiles`` and the
    generated anglophone rows, the latter behind an occasional unit.

    The restated suffix is cut first (:func:`address_body`), before either
    layout is tried, and that order is what makes the full form safe to read: a
    street beginning with a digit (`3 Maja` in Polish) would otherwise match the
    space form against the whole address and yield building number `3` with the
    postcode, city and country swept into the street. With the suffix gone the
    comma form matches first, which is why it is tried first at all -- a
    building number is never a whole comma-separated tail of several words.
    """
    address = str(row.get("address") or "")
    if not address:
        raise UnparseableAddress("row states no address")
    unit = ""
    body = address_body(row)
    match = ADDRESS_UNIT_PREFIX.match(body)
    if match is not None:
        unit, body = body[: match.end()], body[match.end():]
    street, separator, number = body.rpartition(", ")
    if separator and street and ADDRESS_NUMBER.match(number):
        return AddressParts(unit, number, street, "{street}, {number}")
    number, separator, street = body.partition(" ")
    if separator and street and ADDRESS_NUMBER.match(number):
        return AddressParts(unit, number, street, "{number} {street}")
    raise UnparseableAddress(
        f"address {address!r} is neither `street, number` nor `number street`"
    )


def split_address(row: Mapping[str, Any]) -> tuple[str, str]:
    """The row's building number and street, without any secondary unit."""
    parts = parse_address(row)
    return parts.building_number, parts.street


def street_line(row: Mapping[str, Any]) -> str:
    """The row's street and building number written together, region-correctly.

    The unit prefix is put back in front, so a composed ``full_address`` still
    shows the ``Flat 12B,`` a bare ``<ADDRESS_STREET>`` drops.
    """
    parts = parse_address(row)
    order = STREET_LINE_ORDERS.get(str(row.get("region") or "").upper(), parts.order)
    return parts.unit + order.format(number=parts.building_number, street=parts.street)


__all__ = [
    "ADDRESS_NUMBER",
    "ADDRESS_SUFFIX_FIELDS",
    "ADDRESS_UNIT_PREFIX",
    "AddressParts",
    "MAX_UNPARSEABLE_ADDRESS_SHARE",
    "STREET_LINE_ORDERS",
    "UnparseableAddress",
    "address_body",
    "parse_address",
    "split_address",
    "street_line",
]
