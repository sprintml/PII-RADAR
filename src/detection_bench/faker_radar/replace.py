"""Recover the values behind a masker's `[MASKED_*]` tags and swap Faker surrogates in for them.

Masking is a pure span substitution (`pii_detect.masking_utils.mask_text_with_detections`): every character a
masker did not detect is copied verbatim. So the literal runs between two tags anchor in the original text, left
to right, and each tag's gap is exactly the value it hid. `FakePIIGenerator.get_fake_value` memoizes per
(category, original), so one value gets one surrogate throughout a document.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..pii_detect.base import replacements_column
from ..random_split.leak_metrics import MASK_TOKEN_RE
from .categories import FAKER_CATEGORY_BY_MASK_LABEL

# Same four-key entry shape as `openpipe_replacements`, so `benchmarks.radar.parse_ledger` reads it unchanged.
REPLACEMENTS_COLUMN = "faker_replacements"


class MaskAlignmentError(ValueError):
    """A scrubbed text whose unmasked runs do not appear in the original, i.e. prose that was rewritten."""


@dataclass(frozen=True)
class Replacement:
    """One surrogate substitution: the mask label, the Faker category, the value hidden and the fake."""

    label: str
    category: str | None
    original: str
    replacement: str

    def as_ledger_entry(self) -> dict[str, str]:
        """The `openpipe_replacements` entry shape: `tag` is the Faker category, `pii_type` the mask label."""
        return {
            "original": self.original,
            "replacement": self.replacement,
            "tag": self.category or "",
            "pii_type": self.label,
        }


def _surrogate(generator: Any, label: str, original: str) -> Replacement:
    """One tag's surrogate for the value it hid, keeping that value's outer whitespace around it."""
    category = FAKER_CATEGORY_BY_MASK_LABEL.get(label)
    core = original.strip()
    if core and category:
        fake = generator.get_fake_value(category, core)
    else:
        # An untyped mask has no category to memoize under, and adjacent tags leave a gap that cannot be split:
        # either way the surrogate is drawn fresh.
        fake = getattr(generator, f"_generate_{category or 'generic'}")("")
    lead = original[: len(original) - len(original.lstrip())]
    trail = original[len(original.rstrip()) :]
    return Replacement(label=label, category=category, original=core, replacement=f"{lead}{fake}{trail}")


def replace_masks(text: str, scrubbed_text: str, generator: Any) -> tuple[str, tuple[Replacement, ...]]:
    """The scrubbed text with every `[MASKED_*]` tag replaced by a Faker surrogate, plus the ledger.

    Masking only substitutes interior spans, so the leading run is a prefix of the original and the trailing run
    a suffix. Pinning both ends keeps a short run (a lone `.`) from matching too early and swallowing part of the
    value before it.

    Raises:
        MaskAlignmentError: the scrubbed text is not `text` with spans masked (a rewriting scrubber).
    """
    segments = MASK_TOKEN_RE.split(scrubbed_text)
    literals, labels = segments[0::2], segments[1::2]
    if not labels:
        return scrubbed_text, ()
    first, last = literals[0], literals[-1]
    if not text.startswith(first):
        raise MaskAlignmentError(f"leading run {first[:40]!r} is not a prefix of the original text")
    if not text.endswith(last):
        raise MaskAlignmentError(f"trailing run {last[:40]!r} is not a suffix of the original text")
    cursor, tail_start = len(first), len(text) - len(last)
    if tail_start < cursor:
        raise MaskAlignmentError("unmasked runs overlap: the scrubbed text is not a masking of the original")
    hidden = []
    for literal in literals[1:-1]:
        start = text.find(literal, cursor, tail_start)
        if start == -1:
            raise MaskAlignmentError(f"unmasked run {literal[:40]!r} does not occur in the original text")
        hidden.append(text[cursor:start])
        cursor = start + len(literal)
    hidden.append(text[cursor:tail_start])
    replacements = tuple(_surrogate(generator, label, value) for label, value in zip(labels, hidden))
    segments[1::2] = [replacement.replacement for replacement in replacements]
    return "".join(segments), replacements


def faker_scrubber_name(scrubber: str) -> str:
    """`presidio` -> `presidio_faker`, the name its surrogate outputs are filed under."""
    return f"{scrubber}_faker"


def replace_records(
    records: Iterator[Mapping[str, object]],
    generator: Any,
    *,
    text_column: str = "text",
    scrubbed_column: str = "scrubbed_text",
    id_columns: Sequence[str] = ("sample_id", "user_id", "id", "doc_idx"),
) -> Iterator[dict[str, object]]:
    """Stream records through the surrogate pass, each from empty memory and a seed hashed from its own id."""
    for row_index, record in enumerate(records):
        key = next((str(record[column]) for column in id_columns if record.get(column) is not None), str(row_index))
        for bucket in generator.memory.values():
            bucket.clear()
        digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
        generator.faker.seed_instance(int.from_bytes(digest, "big"))
        text, scrubbed = str(record[text_column]), str(record[scrubbed_column])
        faked, replacements = replace_masks(text, scrubbed, generator)
        (ledger,) = replacements_column([[replacement.as_ledger_entry() for replacement in replacements]])
        yield {**record, scrubbed_column: faked, REPLACEMENTS_COLUMN: ledger}
