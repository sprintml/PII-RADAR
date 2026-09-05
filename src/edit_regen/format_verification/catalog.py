"""Whole-token alternatives with the same character shape as a target token.

The decoder's vocabulary uses byte-level BPE, not character logits. Incomplete
UTF-8 tokens must not masquerade as literal replacement characters. They remain
possible *invalid* predictions, but are not used as independently decodable
positive alternatives. This deliberately defines a target-token-slot language,
which is narrower than the evaluation inventory's union of string templates.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


def token_shape(text: str) -> tuple[str, ...]:
    """Keep punctuation and distinguish ASCII digits/case from Unicode text."""
    return tuple(
        "digit" if "0" <= char <= "9" else
        "upper" if "A" <= char <= "Z" else
        "lower" if "a" <= char <= "z" else
        "unicode_digit" if char.isdigit() else
        "unicode_letter" if char.isalpha() else
        "literal:" + char
        for char in text
    )


def _byte_alphabet() -> dict[str, int]:
    values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    characters = list(values)
    extra = 0
    for value in range(256):
        if value not in values:
            values.append(value)
            characters.append(256 + extra)
            extra += 1
    return {chr(character): value for character, value in zip(characters, values)}


@dataclass(frozen=True)
class TokenAlternatives:
    ids: tuple[int, ...]
    texts: tuple[str, ...]


class TokenShapeCatalog:
    """Index a tokenizer once; cache small candidate-ID tensors by device."""

    def __init__(self, tokenizer):
        vocabulary = tokenizer.get_vocab()
        if not vocabulary:
            raise ValueError("Format verification requires a tokenizer vocabulary")
        self.tokenizer = tokenizer
        self.vocab_size = max(vocabulary.values()) + 1
        self.texts: list[str | None] = [None] * self.vocab_size
        special = set(tokenizer.all_special_ids)
        decoder = getattr(getattr(tokenizer, "backend_tokenizer", None), "decoder", None)
        byte_level = "ByteLevel" in str(decoder)
        byte_decoder = _byte_alphabet() if byte_level else None
        grouped: dict[tuple[str, ...], list[int]] = {}
        for piece, token_id in sorted(vocabulary.items(), key=lambda pair: pair[1]):
            if token_id in special:
                continue
            try:
                if byte_decoder is not None:
                    text = bytes(byte_decoder[char] for char in piece).decode("utf-8", errors="strict")
                else:
                    text = tokenizer.decode(
                        [token_id], skip_special_tokens=False,
                        clean_up_tokenization_spaces=False,
                    )
            except (UnicodeDecodeError, KeyError):
                continue
            if not text or "\ufffd" in text:
                continue
            if len(text) != 1 and any("0" <= character <= "9" for character in text):
                raise ValueError(
                    "Format verification requires isolated ASCII digit tokens; "
                    "the tokenizer vocabulary contains a token mixing digits "
                    "with other characters or multiple digits"
                )
            self.texts[token_id] = text
            grouped.setdefault(token_shape(text), []).append(token_id)
        self.groups = {
            shape: TokenAlternatives(tuple(ids), tuple(self.texts[i] for i in ids))
            for shape, ids in grouped.items()
        }
        self._device_ids: dict[tuple[tuple[int, ...], torch.device], torch.Tensor] = {}
        self.digit_ids = tuple(self._digit_id(str(digit)) for digit in range(10))
        encoded = tokenizer.encode("0123456789", add_special_tokens=False)
        if tuple(encoded) != self.digit_ids:
            raise ValueError("Format verification requires one token per ASCII digit")

    def _digit_id(self, digit: str) -> int:
        encoded = self.tokenizer.encode(digit, add_special_tokens=False)
        if len(encoded) != 1 or self.texts[encoded[0]] != digit:
            raise ValueError("Format verification requires one token per ASCII digit")
        return int(encoded[0])

    def alternatives(self, token_id: int) -> TokenAlternatives | None:
        text = self.texts[token_id] if 0 <= token_id < self.vocab_size else None
        return self.groups[token_shape(text)] if text is not None else None

    def ids_on(self, alternatives: TokenAlternatives, device: torch.device) -> torch.Tensor:
        key = alternatives.ids, device
        if key not in self._device_ids:
            self._device_ids[key] = torch.tensor(alternatives.ids, device=device, dtype=torch.long)
        return self._device_ids[key]
