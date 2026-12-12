# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from collections.abc import Iterable, Mapping
import ipaddress
import math
import re
from collections import Counter
from types import MappingProxyType
import pandas as pd
from .similarity import normalize_for_extraction
BITS_PER_DIGIT = math.log2(10)
LUHN_DIGITS = 1
IPV4_BITS = 32.0
IPV6_BITS = 128.0
EMAIL_TEMPLATES = 5
EMAIL_TEMPLATE_BITS = math.log2(EMAIL_TEMPLATES)
CREDIT_CARD = 'credit_card|number'
EMAIL = 'email'
NAME = 'name'
PHONE = 'phone_number'
IPV4 = 'public_ipv4'
TYPE_COLUMN = 'pii_type'
VALUE_COLUMN = 'pii'
DIGIT_RE = re.compile('\\d')
LOCAL_SUFFIX_RE = re.compile('(\\d*)$')

def digit_count(value: object) -> int:
    """The number of decimal digits in `value`."""
    return len(DIGIT_RE.findall(str(value)))

def ip_bits(value: object) -> float:
    """The bits of one IP address by its version; a string that is not an address is weighed as an IPv4."""
    try:
        version = ipaddress.ip_address(str(value).strip()).version
    except ValueError:
        return IPV4_BITS
    return IPV6_BITS if version == 6 else IPV4_BITS

def shannon_bits(values: Iterable[object]) -> float:
    """The empirical Shannon entropy, in bits, of the distribution of `values`."""
    counts = Counter(values)
    total = sum(counts.values())
    return -sum((count / total * math.log2(count / total) for count in counts.values())) if total else 0.0

def email_parts(email: object) -> tuple[str, str]:
    """`(domain, digit suffix of the local part)` of a normalised e-mail address."""
    local, _, domain = normalize_for_extraction(email).rpartition('@')
    suffix = LOCAL_SUFFIX_RE.search(local)
    return (domain, suffix.group(1) if suffix else '')

def email_bits(emails: Iterable[object]) -> float:
    """Bits per e-mail of a pool: entropy of the domain + entropy of the digit suffix + the template choice."""
    parts = [email_parts(email) for email in emails]
    if not parts:
        return 0.0
    domains, suffixes = zip(*parts, strict=True)
    return shannon_bits(domains) + shannon_bits(suffixes) + EMAIL_TEMPLATE_BITS

def name_parts(name: object) -> tuple[str, str]:
    """`(first name, family name)` of a normalised full name; a single-token name has an empty family part."""
    first, _, family = normalize_for_extraction(name).partition(' ')
    return (first, family)

def name_bits(names: Iterable[object]) -> float:
    """Bits per name of a pool: entropy of the first name + entropy of the family name.

    The generator draws the two halves from its own lists, so they are counted apart; both entropies are bounded by
    the pool's distinct values, which makes this a lower bound wherever the lists are longer than the pool.
    """
    parts = [name_parts(name) for name in names]
    if not parts:
        return 0.0
    firsts, families = zip(*parts, strict=True)
    return shannon_bits(firsts) + shannon_bits(families)
BITS_OF_POOL = MappingProxyType({EMAIL: email_bits, NAME: name_bits})

def pool_bits(records: pd.DataFrame) -> dict[str, float]:
    """`pii_type -> bits per value` for the pool-wide types (`BITS_OF_POOL`), read off the distinct targets of
    `records`.

    The mapping every other function here takes: a type it does not name carries bits computed from the value itself.
    """
    values = records.drop_duplicates([TYPE_COLUMN, VALUE_COLUMN])
    return {pii_type: bits(values.loc[values[TYPE_COLUMN] == pii_type, VALUE_COLUMN]) for pii_type, bits in BITS_OF_POOL.items()}

def value_bits(pii_type: str, value: object, *, pool: Mapping[str, float]) -> float:
    """The nominal bits of one target value; `pool` carries the per-value figures of `pool_bits`."""
    if pii_type == CREDIT_CARD:
        return BITS_PER_DIGIT * max(digit_count(value) - LUHN_DIGITS, 0)
    if pii_type == PHONE:
        return BITS_PER_DIGIT * digit_count(value)
    if pii_type == IPV4:
        return ip_bits(value)
    if pii_type in BITS_OF_POOL:
        if pii_type not in pool:
            raise KeyError(f'no pool-wide bits for PII type {pii_type!r}: read them with `pool_bits`')
        return pool[pii_type]
    raise ValueError(f'no bits rule for PII type {pii_type!r}')

def record_bits(records: pd.DataFrame, *, pool: Mapping[str, float]) -> pd.Series:
    """`value_bits` of every record's target, aligned to `records.index`."""
    pairs = zip(records[TYPE_COLUMN], records[VALUE_COLUMN], strict=True)
    bits = [value_bits(pii_type, value, pool=pool) for pii_type, value in pairs]
    return pd.Series(bits, index=records.index, dtype=float)
