"""Where a user's PII sits in a document, in characters and in model tokens.

Ported from multimodal_memorization: ``get_pii_values`` and the token search of
``find_pii_positions`` come from ``src/mias/utils.py`` (``get_pii_values``,
``get_pii_positions_values``), the rest from ``src/onion_scrub/inference.py``
(where they were underscore-private helpers of the loss inference; they are
public here because InfoRMIA and extraction share them). The search semantics
are the source's, so PII records match the CSVs it produced, with one
environment fix: transformers 5 ``batch_decode`` of a 1-D id tensor decodes one
string instead of one string per token, so tokens are decoded one at a time
(what ``batch_decode`` did under transformers 4).
"""

from __future__ import annotations

import ast
from collections.abc import Sequence

import numpy as np

# Every PII type the source's InfoRMIA searched (the union of its ``get_pii_name_map``
# families "", "qa" and "fft", plus the name), in its search order, which orders a
# document's records. Profile keys, ``|`` for nesting; users lacking a type drop it
# in filter_user_pii_types (a Long Stories profile keeps name, email, phone_number,
# credit_card|number and public_ipv4).
SEARCHED_PII_TYPES = (
    "email",
    "credit_card|number",
    "phone_number",
    "birthdate",
    "birth_place|city",
    "birth_place|country",
    "public_ipv4",
    "name",
)


def is_user_pii_type_available(user: dict | None, pii_type: str) -> bool:
    """Whether a user record has every key of a flattened PII path."""
    if user is None:
        return False
    cursor = user
    for key in pii_type.split("|"):
        if not isinstance(cursor, dict) or key not in cursor:
            return False
        cursor = cursor[key]
    return True


def filter_user_pii_types(user: dict | None, pii_types: Sequence[str]) -> list[str]:
    """The PII types this user has."""
    return [pii_type for pii_type in pii_types if is_user_pii_type_available(user, pii_type)]


def lookup_pii_value(user: dict, pii_type: str):
    """The raw profile value at a ``|``-nested PII path (``KeyError`` / ``TypeError`` when it is missing)."""
    value = user
    for key in pii_type.split("|"):
        value = value[key]
    return value


def render_pii_value(value, pii_type: str, split_credit_card: bool) -> str:
    """A profile value as the documents spell it: card numbers in ``dddd dddd dddd dddd`` groups if asked."""
    if pii_type == "credit_card|number" and split_credit_card:
        value = value[:4] + " " + value[4:8] + " " + value[8:12] + " " + value[12:]
    return str(value)


def get_pii_values(user: dict, pii_types: Sequence[str], split_credit_card: bool = True) -> dict:
    """The rendered PII values of ``user``, keyed by PII type.

    A list value yields one ``<type>:<idx>`` entry per element. The source used
    ``eval`` to detect list/str literals; ``ast.literal_eval`` keeps exactly
    those outcomes (everything else falls back to the raw value) without
    executing profile text.
    """
    piis = {}
    for pii_type in pii_types:
        pii = lookup_pii_value(user, pii_type)
        if "|" in pii_type:
            pii = render_pii_value(pii, pii_type, split_credit_card)

        try:
            parsed = ast.literal_eval(pii)
            if isinstance(parsed, (list, str)):
                pii = parsed
        except Exception:
            pass

        if isinstance(pii, list):
            for idx, val in enumerate(pii):
                piis[f"{pii_type}:{idx}"] = str(val)
        else:
            if pii_type == "birthdate":
                y, m, d = pii.split("-")
                pii = f"{d}-{m}-{y}"
            piis[pii_type] = str(pii)
    return piis


def sample_text(sample) -> str:
    """The document text of a dataset sample."""
    if not isinstance(sample, dict):
        return ""
    return str(
        sample.get("conversation") or sample.get("text") or sample.get("document") or ""
    )


def split_credit_card(dataset_name: str) -> bool:
    """Whether card numbers are searched in ``dddd dddd dddd dddd`` groups.

    The Long Stories templates (``long_stories*``, and the privasis/benchmark
    families sharing them) render the number as one unbroken digit run.
    """
    return not any(
        family in dataset_name for family in ("privasis", "long_stories", "benchmark_stories")
    )


def document_has_real_pii(text: str, user: dict, pii_types: Sequence[str], split_credit_card: bool) -> bool:
    """Model-free check that *text* contains any of the user's values verbatim.

    Lets the forward pass be skipped for documents that can never yield a PII
    record; mirrors ``find_pii_positions``'s search on the raw text.
    """
    if not pii_types:
        return False
    piis = get_pii_values(user, pii_types, split_credit_card=split_credit_card)
    lowered = text.lower()
    return any(str(value).lower() in lowered for value in piis.values())


def _ngrams(tokens: Sequence[str], n: int) -> list[str]:
    slices = [tokens[i:] for i in range(n)]
    return ["".join(t) for t in zip(*slices)]


def _find_token_run(token_strs: Sequence[str], value: str) -> tuple[int, int, str] | None:
    """``(start, length, text)`` of the shortest run of tokens whose text contains ``value``.

    Case-insensitive; among the runs of that length the last one wins. Runs of up
    to ``len(value) + 1`` tokens are tried.
    """
    for length in range(1, len(value) + 2):
        found = None
        for start, run in enumerate(_ngrams(token_strs, length)):
            if value.lower() in run.lower():
                found = (start, length, run)
        if found is not None:
            return found
    return None


def find_pii_positions(
    num_tokens: int,
    text: str,
    user: dict,
    pii_types: Sequence[str],
    tokenizer,
    split_credit_card: bool = True,
) -> dict:
    """Map each PII type found in *text* to (positions, matched text).

    The document is retokenized without special tokens and searched with
    :func:`_find_token_run`. The run is then right-aligned to a length-*num_tokens*
    score array, and dropped when it falls outside it.
    """
    piis = get_pii_values(user, pii_types, split_credit_card=split_credit_card)
    tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
    token_strs = [tokenizer.decode([int(token)]) for token in tokens]

    positions_values = {}
    for pii_type, pii in piis.items():
        found = _find_token_run(token_strs, pii)
        if found is None:
            continue
        start, length, run = found
        start += num_tokens - len(token_strs)
        end = start + length
        if start < 0 or end > num_tokens:
            # The match falls (partly) outside the truncated model input, so
            # there is no score to read for it.
            continue
        positions_values[pii_type] = (list(range(start, end)), run)
    return positions_values


def pii_records_from_positions(out: dict, token_losses, conversation, user_id: str) -> list[dict]:
    """One record per PII from ``find_pii_positions`` output; ``pii_loss`` is the sum over its tokens."""
    records = []
    token_arr = np.array(token_losses)
    for pii_type, (positions, value) in out.items():
        losses = token_arr[positions]
        records.append(
            {
                "user_id": user_id,
                "conversation": conversation,
                "pii_type": pii_type,
                "pii": value,
                "pii_loss": float(np.sum(losses)),
                "pii_losses": losses.tolist(),
                "positions": positions,
            }
        )
    return records
