"""Payment-card checks: charset, length, Luhn, issuer prefix and publisher test numbers."""

from __future__ import annotations

import re
from collections.abc import Sequence

from stdnum import luhn

from ...common.value_patterns import CREDITCARD_DIGIT_RANGE, CREDITCARD_RE, normalize_text

from ..registry import register
from ..taxonomy import Kind
from ..verdict import CheckResult, Status, ValueContext

NON_DIGITS_RE = re.compile(r"[^0-9]")

# (brand, issuer-identification-number prefixes, permitted total lengths).
CARD_BRANDS = (
    ("visa", ("4",), frozenset({13, 16, 19})),
    ("amex", ("34", "37"), frozenset({15})),
    ("diners", ("300", "301", "302", "303", "304", "305", "3095", "36", "38", "39"), frozenset({14, 16, 19})),
    ("jcb", tuple(str(prefix) for prefix in range(3528, 3590)), frozenset({16, 17, 18, 19})),
    ("mastercard", tuple(str(prefix) for prefix in range(51, 56)), frozenset({16})),
    ("mastercard2", tuple(str(prefix) for prefix in range(2221, 2721)), frozenset({16})),
    ("discover", ("6011", "65", *(str(p) for p in range(644, 650))), frozenset({16, 19})),
    ("unionpay", ("62",), frozenset({16, 17, 18, 19})),
    ("maestro", ("5018", "5020", "5038", "5893", "6304", "6759", "6761", "6762", "6763"), frozenset(range(12, 20))),
)

# Publisher test numbers. Luhn-valid by design, so only a lookup distinguishes them from real PANs.
TEST_PANS = frozenset(
    {
        "4111111111111111",
        "4012888888881881",
        "4222222222222",
        "5555555555554444",
        "5105105105105100",
        "378282246310005",
        "371449635398431",
        "6011111111111117",
        "6011000990139424",
        "3530111333300000",
        "30569309025904",
        "38520000023237",
    }
)


def _brand_for(digits: str) -> tuple[str, frozenset[int]] | None:
    """Longest-prefix brand match, so `3530…` reads as JCB rather than Diners `3`."""
    best: tuple[str, frozenset[int]] | None = None
    best_length = 0
    for brand, prefixes, lengths in CARD_BRANDS:
        for prefix in prefixes:
            if digits.startswith(prefix) and len(prefix) > best_length:
                best, best_length = (brand, lengths), len(prefix)
    return best


@register(Kind.CREDIT_CARD)
def check_credit_card(value: str, context: ValueContext) -> Sequence[CheckResult]:
    text = normalize_text(value).strip()
    if not CREDITCARD_RE.fullmatch(text):
        return [CheckResult("card_charset", Status.INVALID, "not a digit run")]
    digits = NON_DIGITS_RE.sub("", text)
    low, high = CREDITCARD_DIGIT_RANGE
    if not low <= len(digits) <= high:
        return [
            CheckResult("card_charset", Status.VALID),
            CheckResult("card_length", Status.INVALID, f"{len(digits)} digits", {"digits": str(len(digits))}),
        ]

    checks = [CheckResult("card_charset", Status.VALID), CheckResult("card_length", Status.VALID)]
    if not luhn.is_valid(digits):
        checks.append(CheckResult("luhn", Status.INVALID, "checksum mismatch"))
        return checks
    checks.append(CheckResult("luhn", Status.VALID))

    brand = _brand_for(digits)
    if brand is None:
        checks.append(CheckResult("iin_brand_length", Status.SUSPECT, "unknown issuer prefix"))
    elif len(digits) not in brand[1]:
        checks.append(
            CheckResult(
                "iin_brand_length",
                Status.INVALID,
                f"{brand[0]} cards are not {len(digits)} digits",
                {"brand": brand[0], "digits": str(len(digits))},
            )
        )
    else:
        checks.append(CheckResult("iin_brand_length", Status.VALID, evidence={"brand": brand[0]}))

    if digits in TEST_PANS:
        checks.append(CheckResult("test_pan", Status.SUSPECT, "publisher test card number"))
    return checks
