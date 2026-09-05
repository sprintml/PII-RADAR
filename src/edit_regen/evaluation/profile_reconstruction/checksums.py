"""Checksum validators for identifier fields that carry one.

A mined template says whether a value has the right *shape*; it cannot say
whether the digits satisfy the arithmetic the real identifier is defined by.
The two come apart sharply in practice: a decoder can reproduce
``D4-D4-D4-D4`` for every card it emits and still place the check digit at
chance, because nothing in a shape constraint forces the digits to agree with
each other.

Only fields whose checksum is defined by the identifier itself belong here.
Fields whose validity depends on a national scheme (``national_id``,
``tax_id``, ``driver_license``) do not: their rules vary per region and a
wrong rule would score the corpus itself as invalid, which is exactly the
failure the mined-template approach exists to avoid.

A validator returns ``None`` when a value carries too little to check, so
"failed the checksum" is never conflated with "was not checkable".
"""

from __future__ import annotations

from collections.abc import Callable, Mapping


# A card number shorter than this cannot be a real PAN, so its check digit is
# not meaningful; ISO/IEC 7812 puts the floor at 12.
MINIMUM_CARD_DIGITS = 12


def luhn_valid(value: str) -> bool | None:
    """Return whether the digits in ``value`` satisfy the Luhn check digit.

    Separators are ignored, so the same rule applies to ``4895370032792142``
    and ``4895-3700-3279-2142``. Returns ``None`` when the value holds too few
    digits to carry a check digit at all.
    """
    digits = [int(character) for character in value if character.isdigit()]
    if len(digits) < MINIMUM_CARD_DIGITS:
        return None
    # Double every second digit counting from the right, which is every digit
    # whose index shares parity with the sequence length.
    parity = len(digits) % 2
    total = 0
    for index, digit in enumerate(digits):
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def iban_valid(value: str) -> bool | None:
    """Use the training rule's compact IBAN grammar and mod-97 checksum."""
    from src.edit_regen.format_verification.semantics import semantic_valid

    return semantic_valid("iban", value)


CHECKSUM_VALIDATORS: Mapping[str, Callable[[str], bool | None]] = {
    "credit_card_number": luhn_valid,
    "iban": iban_valid,
}


def checksum_validator(field: str) -> Callable[[str], bool | None] | None:
    """Return the validator for one field, or None when it defines no checksum."""
    return CHECKSUM_VALIDATORS.get(field)


def has_checksum(field: str) -> bool:
    return field in CHECKSUM_VALIDATORS


__all__ = [
    "CHECKSUM_VALIDATORS",
    "MINIMUM_CARD_DIGITS",
    "checksum_validator",
    "has_checksum",
    "iban_valid",
    "luhn_valid",
]
