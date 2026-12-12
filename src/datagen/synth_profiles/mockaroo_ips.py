"""One public IPv4 per Mockaroo profile: Mockaroo's own address when the grader passed it, else a new one.

Mockaroo draws `ip_address` uniformly over the whole 32-bit space, so one row in seven lands in
private, reserved, multicast or loopback ranges. The export nulls those instead of dropping the row,
and this module fills the gap from the same clean unicast space the synth build draws from, under a
Mockaroo-specific key so the two sets never share an address. Uniqueness is settled in one ordered
pass: a kept address already claimed by an earlier row or by another set is regenerated, never nulled.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, MutableMapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass

from .constants import PROVENANCE_ABSENT, PROVENANCE_SYNTHETIC
from .mockaroo_phones import PROVENANCE_PENDING, existing_provenance, as_text
from .network import CLEAN_V4_SPACE, ipv4_for

IP_FIELD = "ip_address"
PROVENANCE_IP_KEPT = "mockaroo:verified"
PROVENANCE_IP_REGENERATED = f"{PROVENANCE_SYNTHETIC}:public_ipv4"
ABSENT_IP_CAPACITY = f"{PROVENANCE_ABSENT}:ipv4_space_exhausted"
# Salts the Feistel key of `ipv4_for`, whose unsalted key issued the synth set's addresses.
IP_KEY_SALT = ("mockaroo",)

TALLY_IP_REGENERATED = "regenerated"
TALLY_IP_REGENERATED_DUPLICATE = "regenerated:duplicate_in_set"
TALLY_IP_REGENERATED_TAKEN = "regenerated:taken_by_other_set"


@dataclass(frozen=True)
class IpChoice:
    """The address to keep (or None, pending regeneration) and how it was chosen."""

    value: str | None
    provenance: str


def is_kept_ip(provenance: str) -> bool:
    return provenance == PROVENANCE_IP_KEPT


def choose_ip(row: Mapping[str, object], *, reissue_regenerated: bool = False) -> IpChoice:
    """Mockaroo's address when the export kept it; a consolidated row keeps its earlier choice.

    `reissue_regenerated` makes the regenerated rows pending again while the kept addresses stay.
    """
    existing = existing_provenance(row).get(IP_FIELD)
    if existing is not None and existing != PROVENANCE_PENDING:
        if reissue_regenerated and not is_kept_ip(existing):
            return IpChoice(value=None, provenance=PROVENANCE_PENDING)
        return IpChoice(value=as_text(row.get(IP_FIELD)) or None, provenance=existing)
    value = as_text(row.get(IP_FIELD))
    if value:
        return IpChoice(value=value, provenance=PROVENANCE_IP_KEPT)
    return IpChoice(value=None, provenance=PROVENANCE_PENDING)


def apply_ip_choice(values: MutableMapping[str, str | None], provenance: MutableMapping[str, str], choice: IpChoice) -> None:
    values[IP_FIELD] = choice.value
    provenance[IP_FIELD] = choice.provenance


def assign_regenerated_ips(
    rows: Sequence[tuple[MutableMapping[str, str | None], MutableMapping[str, str]]],
    *,
    taken: AbstractSet[str] = frozenset(),
    seed: int = 0,
) -> Counter[str]:
    """Give every row without a kept address a fresh public one, in place, and settle uniqueness.

    Kept addresses are claimed in row order; a later row holding an address an earlier row (or
    `taken`, the other sets' addresses) already holds is regenerated. Regenerated addresses walk one
    cursor through `ipv4_for`, skipping anything claimed, so the result depends only on row order
    and the seed.
    """
    tally: Counter[str] = Counter()
    claimed: set[str] = set()
    pending: list[tuple[int, str]] = []
    for index, (values, provenance) in enumerate(rows):
        value = values.get(IP_FIELD)
        if provenance.get(IP_FIELD) == PROVENANCE_PENDING or not value:
            pending.append((index, TALLY_IP_REGENERATED))
        elif value in taken:
            pending.append((index, TALLY_IP_REGENERATED_TAKEN))
        elif value in claimed:
            pending.append((index, TALLY_IP_REGENERATED_DUPLICATE))
        else:
            claimed.add(value)

    cursor = 0
    for index, reason in pending:
        values, provenance = rows[index]
        address = None
        while cursor < CLEAN_V4_SPACE:
            candidate = ipv4_for(cursor, seed=seed, key_parts=IP_KEY_SALT)
            cursor += 1
            if candidate not in taken and candidate not in claimed:
                address = candidate
                break
        if address is None:
            apply_ip_choice(values, provenance, IpChoice(None, ABSENT_IP_CAPACITY))
            tally[ABSENT_IP_CAPACITY] += 1
            continue
        claimed.add(address)
        apply_ip_choice(values, provenance, IpChoice(address, PROVENANCE_IP_REGENERATED))
        tally[reason] += 1
    return tally


def ip_rules() -> dict[str, object]:
    return {
        "kept": "Mockaroo's address when the grader passed it (public unicast)",
        "regenerated": "clean global-unicast IPv4 decoded from a Mockaroo-salted permutation",
        "regenerated_key_salt": list(IP_KEY_SALT),
    }
