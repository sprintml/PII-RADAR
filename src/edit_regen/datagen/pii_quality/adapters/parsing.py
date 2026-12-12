"""Shared parsing helpers: Python-repr span lists and CoNLL token-BIO to character offsets."""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Iterator, Sequence

# Punctuation that attaches to the preceding token, and openers that attach to the following one.
NO_SPACE_BEFORE = frozenset({",", ".", ";", ":", "!", "?", ")", "]", "}", "%", "'s", "n't", "''"})
NO_SPACE_AFTER = frozenset({"(", "[", "{", "$", "#", "``"})
CONTINUATION_RE = re.compile(r"^##")

# Byte-level BPE marks a leading space on the token itself rather than marking continuations, so
# reading it as WordPiece would fragment every email and date.
BPE_SPACE_MARKER = "Ġ"
BPE_NEWLINE_MARKER = "Ċ"


def is_byte_bpe(tokens: Sequence[str]) -> bool:
    """Whether a token sequence uses byte-level BPE markers rather than WordPiece continuations."""
    return any(token.startswith(BPE_SPACE_MARKER) or BPE_NEWLINE_MARKER in token for token in tokens)


def detokenize_byte_bpe(tokens: Sequence[str]) -> tuple[str, list[tuple[int, int]]]:
    """Join byte-BPE tokens, where a leading marker means the token was preceded by a space."""
    pieces: list[str] = []
    offsets: list[tuple[int, int]] = []
    position = 0
    for token in tokens:
        text = token.replace(BPE_NEWLINE_MARKER, "\n")
        if text.startswith(BPE_SPACE_MARKER):
            text = " " + text[len(BPE_SPACE_MARKER) :]
        text = text.replace(BPE_SPACE_MARKER, " ")
        # The span starts after any leading space, so an annotation never includes it.
        leading = len(text) - len(text.lstrip(" ")) if text.strip() else 0
        pieces.append(text)
        offsets.append((position + leading, position + len(text)))
        position += len(text)
    return "".join(pieces), offsets


def parse_python_repr_list(raw: object, *, json_first: bool = False) -> list[dict[str, object]]:
    """Parse a span list that may be JSON, a Python literal, or already a list; unparseable rows yield []."""
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [dict(item) for item in raw if isinstance(item, dict)]
    text = str(raw).strip()
    if not text:
        return []
    parsers = (json.loads, ast.literal_eval) if json_first else (ast.literal_eval, json.loads)
    for parser in parsers:
        try:
            parsed = parser(text)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            continue
        if isinstance(parsed, (list, tuple)):
            return [dict(item) for item in parsed if isinstance(item, dict)]
        if isinstance(parsed, dict):
            return [parsed]
    return []


def read_conll(path) -> Iterator[tuple[list[str], list[str]]]:
    """Yield (tokens, tags) per blank-line-separated sentence in a CoNLL file."""
    tokens: list[str] = []
    tags: list[str] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            stripped = line.rstrip("\n")
            if not stripped.strip() or stripped.startswith("-DOCSTART-"):
                if tokens:
                    yield tokens, tags
                    tokens, tags = [], []
                continue
            parts = stripped.split()
            if len(parts) < 2:
                continue
            tokens.append(parts[0])
            tags.append(parts[-1])
    if tokens:
        yield tokens, tags


def detokenize(tokens: Sequence[str]) -> tuple[str, list[tuple[int, int]]]:
    """Join tokens into text and return each token's character span.

    WordPiece spacing is approximate, so callers mark the documents `detokenized`; byte-BPE input
    is reconstructed exactly.
    """
    if is_byte_bpe(tokens):
        return detokenize_byte_bpe(tokens)

    pieces: list[str] = []
    offsets: list[tuple[int, int]] = []
    position = 0
    previous: str | None = None
    for token in tokens:
        continuation = bool(CONTINUATION_RE.match(token))
        cleaned = CONTINUATION_RE.sub("", token) if continuation else token
        needs_space = (
            pieces
            and not continuation
            and cleaned not in NO_SPACE_BEFORE
            and previous not in NO_SPACE_AFTER
            and not cleaned.startswith("'")
        )
        if needs_space:
            pieces.append(" ")
            position += 1
        start = position
        pieces.append(cleaned)
        position += len(cleaned)
        offsets.append((start, position))
        previous = cleaned
    return "".join(pieces), offsets


def bio_to_spans(
    tags: Sequence[str], offsets: Sequence[tuple[int, int]], text: str
) -> tuple[list[dict[str, object]], int]:
    """Convert BIO or BILOU tags into character spans.

    An `I-X` with no preceding `B-X` starts a new entity rather than being dropped, and is counted
    as ill-formed.
    """
    spans: list[dict[str, object]] = []
    ill_formed = 0
    current_label: str | None = None
    current_start = 0
    current_end = 0

    def flush() -> None:
        if current_label is not None:
            spans.append(
                {
                    "label": current_label,
                    "start": current_start,
                    "end": current_end,
                    "value": text[current_start:current_end],
                }
            )

    for tag, (start, end) in zip(tags, offsets):
        prefix, _, label = tag.partition("-")
        if prefix in ("B", "U", "S"):
            flush()
            current_label, current_start, current_end = label, start, end
            if prefix in ("U", "S"):
                flush()
                current_label = None
        elif prefix in ("I", "L", "E"):
            if current_label == label:
                current_end = end
            else:
                ill_formed += 1
                flush()
                current_label, current_start, current_end = label, start, end
            if prefix in ("L", "E"):
                flush()
                current_label = None
        else:
            flush()
            current_label = None
    flush()
    return spans, ill_formed
