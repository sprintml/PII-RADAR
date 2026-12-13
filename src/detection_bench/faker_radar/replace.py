"""Recover the values behind a masker's `[MASKED_*]` tags and swap Faker surrogates in for them.

Masking is a pure span substitution (`pii_detect.masking_utils.mask_text_with_detections`): every
character a masker did not detect is copied verbatim. So the literal runs between two tags anchor
uniquely in the original text, left to right, and each tag's gap is exactly the value it hid. That
makes the surrogate pass a post-processing step over the scrubbed files, with no detector re-run.

Consistency follows `pii_redaction`: `FakePIIGenerator.get_fake_value` memoizes per (category, original), so
one value gets one surrogate throughout a document, and the memory is cleared between documents.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..pii_detect.base import replacements_column
from ..random_split.leak_metrics import MASK_TOKEN_RE
from .categories import faker_category

# Side column written next to `scrubbed_text`, same four-key entry shape as `openpipe_replacements`
# so `benchmarks.radar.parse_ledger` reads it unchanged.
REPLACEMENTS_COLUMN = "faker_replacements"

# Suffix marking a masker's surrogate pass: `presidio` -> `presidio_faker`.
FAKER_SUFFIX = "_faker"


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


def _anchor_literals(text: str, literals: Sequence[str]) -> list[tuple[int, int]]:
    """Locate each unmasked run in the original text, in order.

    Masking only ever substitutes interior spans, so the scrubbed text's leading run is a prefix of the
    original and its trailing run a suffix. Pinning those two ends is what disambiguates a short run
    (a lone `.`) that would otherwise match too early and swallow part of the value before it; with a
    single tag the two pins determine the hidden value outright.
    """
    first, last = literals[0], literals[-1]
    if not text.startswith(first):
        raise MaskAlignmentError(f"leading run {first[:40]!r} is not a prefix of the original text")
    if not text.endswith(last):
        raise MaskAlignmentError(f"trailing run {last[:40]!r} is not a suffix of the original text")
    tail_start = len(text) - len(last)
    spans: list[tuple[int, int]] = [(0, len(first))]
    cursor = len(first)
    for literal in literals[1:-1]:
        if not literal:
            spans.append((cursor, cursor))
            continue
        start = text.find(literal, cursor, tail_start)
        if start == -1:
            raise MaskAlignmentError(f"unmasked run {literal[:40]!r} does not occur in the original text")
        cursor = start + len(literal)
        spans.append((start, cursor))
    if len(literals) > 1:
        if tail_start < cursor:
            raise MaskAlignmentError("unmasked runs overlap: the scrubbed text is not a masking of the original")
        spans.append((tail_start, len(text)))
    return spans


def recover_masked_spans(text: str, scrubbed_text: str) -> tuple[tuple[str, str], ...]:
    """`(mask_label, original_value)` per tag, the value carrying whatever whitespace the span took in."""
    segments = MASK_TOKEN_RE.split(scrubbed_text)
    literals, labels = segments[0::2], segments[1::2]
    if not labels:
        return ()
    spans = _anchor_literals(text, literals)
    return tuple(
        (label, text[spans[index][1] : spans[index + 1][0]])
        for index, label in enumerate(labels)
    )


def _fresh_value(generator: Any, category: str | None) -> str:
    """A surrogate drawn outside the generator's memory, for a value that could not be isolated."""
    method = getattr(generator, f"_generate_{category.lower()}", None) if category else None
    return str((method or generator._generate_generic)(""))


def _surrogate(generator: Any, label: str, original: str) -> Replacement:
    """One tag's surrogate, keeping the hidden value's outer whitespace around it."""
    category = faker_category(label)
    core = original.strip()
    if not core:
        # Tags with no literal text between them: the gap cannot be split, so the value is unknown and
        # the surrogate cannot be memoized against it.
        fake = _fresh_value(generator, category)
    elif category is None:
        fake = _fresh_value(generator, category)
    else:
        fake = str(generator.get_fake_value(category, core))
    lead = original[: len(original) - len(original.lstrip())]
    trail = original[len(original.rstrip()) :]
    return Replacement(label=label, category=category, original=core, replacement=f"{lead}{fake}{trail}")


def document_seed(key: str) -> int:
    """A stable 64-bit seed for one document, so a rerun reproduces its surrogates exactly."""
    return int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "big")


def reset_generator(generator: Any, seed: int | None = None) -> None:
    """Clear the per-document surrogate memory and, when seeded, pin the draws."""
    for bucket in generator.memory.values():
        bucket.clear()
    if seed is not None:
        generator.faker.seed_instance(seed)


def replace_masks(text: str, scrubbed_text: str, generator: Any) -> tuple[str, tuple[Replacement, ...]]:
    """The scrubbed text with every `[MASKED_*]` tag replaced by a Faker surrogate, plus the ledger.

    Raises:
        MaskAlignmentError: the scrubbed text is not `text` with spans masked (a rewriting scrubber).
    """
    segments = MASK_TOKEN_RE.split(scrubbed_text)
    literals, labels = segments[0::2], segments[1::2]
    if not labels:
        return scrubbed_text, ()
    recovered = recover_masked_spans(text, scrubbed_text)
    replacements = tuple(_surrogate(generator, label, original) for label, original in recovered)
    pieces = [literals[0]]
    for replacement, literal in zip(replacements, literals[1:]):
        pieces.append(replacement.replacement)
        pieces.append(literal)
    return "".join(pieces), replacements


def faker_scrubber_name(scrubber: str) -> str:
    """`presidio` -> `presidio_faker`, the name its surrogate outputs are filed under."""
    return f"{scrubber}{FAKER_SUFFIX}"


def replace_records(
    records: Iterator[Mapping[str, object]],
    generator: Any,
    *,
    text_column: str = "text",
    scrubbed_column: str = "scrubbed_text",
    id_columns: Sequence[str] = ("sample_id", "user_id", "id", "doc_idx"),
) -> Iterator[dict[str, object]]:
    """Stream records through the surrogate pass, seeding each document from its own id."""
    for row_index, record in enumerate(records):
        key = next((str(record[column]) for column in id_columns if record.get(column) is not None), str(row_index))
        reset_generator(generator, document_seed(key))
        text, scrubbed = str(record[text_column]), str(record[scrubbed_column])
        faked, replacements = replace_masks(text, scrubbed, generator)
        (ledger,) = replacements_column([[replacement.as_ledger_entry() for replacement in replacements]])
        yield {**record, scrubbed_column: faked, REPLACEMENTS_COLUMN: ledger}
