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
from .mockaroo_phones import PROVENANCE_PENDING, Enriched, as_text, claim_kept, existing_provenance, next_free
from .record import CLEAN_V4_SPACE, ipv4_for

IP_FIELD = "ip_address"
PROVENANCE_IP_KEPT = "mockaroo:verified"
PROVENANCE_IP_REGENERATED = f"{PROVENANCE_SYNTHETIC}:public_ipv4"
ABSENT_IP_CAPACITY = f"{PROVENANCE_ABSENT}:ipv4_space_exhausted"
# Salts the Feistel key of `ipv4_for`, whose unsalted key issued the synth set's addresses.
IP_KEY_SALT = ("mockaroo",)


@dataclass(frozen=True)
class IpChoice:
    """The address to keep (or None, pending regeneration) and how it was chosen."""

    value: str | None
    provenance: str


def choose_ip(row: Mapping[str, object], *, reissue_regenerated: bool = False) -> IpChoice:
    """Mockaroo's address when the export kept it; a consolidated row keeps its earlier choice.

    `reissue_regenerated` makes the regenerated rows pending again while the kept addresses stay.
    """
    existing = existing_provenance(row).get(IP_FIELD)
    if existing is not None and existing != PROVENANCE_PENDING:
        if reissue_regenerated and existing != PROVENANCE_IP_KEPT:
            return IpChoice(None, PROVENANCE_PENDING)
        return IpChoice(as_text(row.get(IP_FIELD)) or None, existing)
    value = as_text(row.get(IP_FIELD))
    return IpChoice(value, PROVENANCE_IP_KEPT) if value else IpChoice(None, PROVENANCE_PENDING)


def apply_ip_choice(
    values: MutableMapping[str, str | None], provenance: MutableMapping[str, str], choice: IpChoice
) -> None:
    values[IP_FIELD] = choice.value
    provenance[IP_FIELD] = choice.provenance


def assign_regenerated_ips(
    rows: Sequence[Enriched], *, taken: AbstractSet[str] = frozenset(), seed: int = 0
) -> Counter[str]:
    """Give every row without a kept address a fresh public one, in place, and settle uniqueness.

    Regenerated addresses walk one cursor through `ipv4_for`, skipping anything claimed, so the result depends
    only on row order and the seed.
    """
    tally: Counter[str] = Counter()
    claimed, pending = claim_kept(rows, field=IP_FIELD, value_field=IP_FIELD, taken=taken)
    cursors: Counter[str] = Counter()
    for index, reason in pending:
        values, provenance = rows[index]
        address = next_free(
            cursors, IP_FIELD, CLEAN_V4_SPACE, lambda i: ipv4_for(i, seed=seed, key_parts=IP_KEY_SALT), (taken, claimed)
        )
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
