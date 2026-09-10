"""Token-position bookkeeping for PII spans in cached and evaluation text."""

from typing import Any, Dict, List, Mapping, Sequence, Tuple


# The PII vocabulary the ReGen collators and trainers report per-type metrics
# over; cached `pii_positions` maps are keyed by these names.
PII_KEYS = ("name", "email", "phone_number", "ip_address", "credit_card|number")

CharacterSpan = Tuple[int, int]
Offset = Tuple[int, int]


def normalize_pii_positions(value: Any) -> Dict[str, List[int]]:
    """Normalize mappings and Arrow map values to plain token-position lists."""
    if isinstance(value, Mapping):
        items = value.items()
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        items = value
    else:
        raise ValueError("pii_positions must be a mapping")

    normalized: Dict[str, List[int]] = {}
    try:
        for raw_key, raw_positions in items:
            if not isinstance(raw_positions, Sequence) or isinstance(
                raw_positions, (str, bytes)
            ):
                raise ValueError("PII token positions must be integer sequences")
            positions = []
            for raw_position in raw_positions:
                if isinstance(raw_position, bool) or not isinstance(raw_position, int):
                    raise ValueError("PII token positions must contain integers")
                positions.append(int(raw_position))
            normalized[str(raw_key)] = sorted(set(positions))
    except (TypeError, ValueError) as error:
        if isinstance(error, ValueError) and str(error).startswith("PII token"):
            raise
        raise ValueError("pii_positions must contain key-position pairs") from error
    return normalized


def token_positions_for_spans(
    offset_mapping: Sequence[Offset],
    spans_by_key: Mapping[str, Sequence[CharacterSpan]],
) -> Dict[str, List[int]]:
    """Map character spans to indices of every overlapping token.

    The key set comes from the supplied spans, so an external annotation
    vocabulary is aligned as-is rather than projected onto :data:`PII_KEYS`.
    """

    return {
        str(key): sorted(
            {
                token_index
                for token_index, (token_start, token_end) in enumerate(offset_mapping)
                for span_start, span_end in spans
                if token_start < span_end and token_end > span_start
            }
        )
        for key, spans in spans_by_key.items()
    }
