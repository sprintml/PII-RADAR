"""Where a user's PII sits in a document, in characters and in model tokens.

Ported from multimodal_memorization: ``get_pii_name_map``, ``get_pii_values``
and ``get_pii_positions_values`` come from ``src/mias/utils.py``, the rest from
``src/onion_scrub/inference.py`` (where they were underscore-private helpers of
the loss inference; they are public here because InfoRMIA and extraction share
them). The search semantics are the source's, so PII records match the CSVs it
produced, with one environment fix: transformers 5 ``batch_decode`` of a 1-D id
tensor decodes one string instead of one string per token, so tokens are
decoded one at a time (what ``batch_decode`` did under transformers 4).
"""

from __future__ import annotations

import ast
from copy import deepcopy
from types import SimpleNamespace

import numpy as np

_MONTHS = {
    "01": "January",
    "02": "February",
    "03": "March",
    "04": "April",
    "05": "May",
    "06": "June",
    "07": "July",
    "08": "August",
    "09": "September",
    "10": "October",
    "11": "November",
    "12": "December",
}


def get_pii_name_map(dataset: str) -> dict:
    """PII profile keys (``|`` for nesting) and their descriptions, by dataset family."""
    pii_name_map = {
        "email": "the email address",
        "credit_card|number": "the credit card number",
        "phone_number": "the phone number",
    }
    if "asr" in dataset:
        pii_name_map.update(
            {
                "credit_card|cvv": "the credit card CVV",
                "credit_card|expire": "the credit card expiration date",
            }
        )
    elif "vp" in dataset:
        pii_name_map.update({"occupation": "the occupation", "company": "the company"})
    elif "qa" in dataset:
        pii_name_map.update(
            {
                "birthdate": "the birthdate",
                "birth_place|city": "the birth city",
                "birth_place|country": "the birth country",
            }
        )
    elif "sft" in dataset:
        pii_name_map.update(
            {
                "medical_record_summary|blood_type": "the blood type",
                "medical_record_summary|reported_conditions": "the reported medical conditions",
            }
        )
    elif "fft" in dataset:
        pii_name_map.update({"public_ipv4": "the public IPv4 address"})
    return pii_name_map


def all_pii_types() -> dict:
    """Every PII type the source knew, independent of dataset name.

    Users lacking a type drop it in ``filter_user_pii_types``; a Long Stories
    profile keeps name, email, phone_number, credit_card|number and public_ipv4.
    """
    pii_types: dict = {}
    for task_name in ["", "qa", "fft"]:
        pii_types.update(get_pii_name_map(task_name))
    pii_types["name"] = "the name"
    return pii_types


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


def filter_user_pii_types(user: dict | None, pii_types: dict) -> dict:
    """The PII map restricted to the keys this user has."""
    return {
        pii_type: description
        for pii_type, description in pii_types.items()
        if is_user_pii_type_available(user, pii_type)
    }


def get_pii_values(item, users: dict, pii_types, split_credit_card: bool = True) -> dict:
    """The rendered PII values of ``users[item.user_id]``, keyed by PII type.

    A list value yields one ``<type>:<idx>`` entry per element. The source used
    ``eval`` to detect list/str literals; ``ast.literal_eval`` keeps exactly
    those outcomes (everything else falls back to the raw value) without
    executing profile text.
    """

    def parse_nested_dict(d, keys):
        for key in keys:
            d = d[key]
        joined = "|".join(keys)
        if joined == "credit_card|number" and split_credit_card:
            d = d[:4] + " " + d[4:8] + " " + d[8:12] + " " + d[12:]
        if joined == "credit_card|expire":
            month, year = d.split("/")
            d = f"{_MONTHS[month]} 20{year}"
        return str(d)

    user = users[item.user_id]
    piis = {}
    for pii_type in pii_types:
        if "|" in pii_type:
            pii = parse_nested_dict(deepcopy(user), pii_type.split("|"))
        else:
            pii = user[pii_type]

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


def get_pii_positions_values(
    item,
    users: dict,
    pii_types,
    collator,
    token_col: str = "token_losses",
    split_credit_card: bool = True,
) -> dict:
    """Map each PII type found in ``item.conversation`` to (positions, matched text).

    The document is retokenized by *collator* and searched for the shortest
    run of consecutive tokens whose decoded text contains the value
    (case-insensitive); among the runs of that length the last one wins. The
    run is then right-aligned to ``len(item[token_col])``, the length of the
    per-position score array, and dropped when it falls outside it.

    NOTE (kept for parity with the source's CSVs): the right alignment assumes
    the scored sequence ends with the document's last token. The leakage
    datasets append EOS, so in the shifted next-token score array every
    position here is one to the right of the PII token itself: a PII's scores
    are those of its tokens 2..n plus the token that follows it.
    """

    def ngrams(lst, n):
        slices = [lst[i:] for i in range(n)]
        return ["".join(t) for t in zip(*slices)]

    piis = get_pii_values(item, users, pii_types, split_credit_card=split_credit_card)
    positions_values = {}
    total_tokens = len(item[token_col])
    tokens = collator([{"conversation": item.conversation}])["batch_input_ids"][0]
    output_tokens = len(tokens)
    tokenizer = collator.tokenizer
    tokenized_str = [tokenizer.decode([int(token)]) for token in tokens]

    for pii_type, pii in piis.items():
        found = None
        i = 0
        while True:
            for idx, seq in enumerate(ngrams(tokenized_str, i + 1)):
                if pii.lower() in seq.lower():
                    found = (i, idx, seq)
            if found is not None:
                break
            i += 1
            if i > len(pii):
                break
        if found is None:
            continue
        assert found[2] == "".join(tokenized_str[found[1] : found[0] + found[1] + 1])
        found = (found[0], found[1] + total_tokens - output_tokens, found[2])
        start, end = found[1], found[0] + found[1] + 1
        if start < 0 or end > total_tokens:
            # The match falls (partly) outside the truncated model input, so
            # there is no score to read for it.
            continue
        positions_values[pii_type] = (list(range(start, end)), found[2])
    return positions_values


def sample_text(sample) -> str:
    """The document text of a dataset sample."""
    if not isinstance(sample, dict):
        return ""
    return str(
        sample.get("conversation") or sample.get("text") or sample.get("document") or ""
    )


def pii_text_collator(tokenizer):
    """Tokenize a single sample's text without special tokens (the PII search's view)."""

    def collate(instances):
        conversation = sample_text(instances[0]) if instances else ""
        tokenized = tokenizer(
            str(conversation),
            add_special_tokens=False,
            return_tensors="pt",
            padding=True,
        )
        return {"batch_input_ids": tokenized["input_ids"]}

    collate.tokenizer = tokenizer
    return collate


def split_credit_card(dataset_name: str) -> bool:
    """Whether card numbers are searched in ``dddd dddd dddd dddd`` groups.

    The Long Stories templates (``nemotron*``, and the privasis/benchmark
    families sharing them) render the number as one unbroken digit run.
    """
    return not any(
        family in dataset_name for family in ("privasis", "nemotron", "benchmark_stories")
    )


def document_has_real_pii(
    text: str,
    user_id: str,
    users: dict,
    pii_types: dict,
    split_credit_card: bool,
) -> bool:
    """Model-free check that *text* contains any of the user's values verbatim.

    Lets the forward pass be skipped for documents that can never yield a PII
    record; mirrors ``get_pii_positions_values``'s search on the raw text.
    """
    if not pii_types:
        return False
    piis = get_pii_values(
        SimpleNamespace(user_id=user_id), users, pii_types, split_credit_card=split_credit_card
    )
    lowered = text.lower()
    return any(str(value).lower() in lowered for value in piis.values())


def find_pii_positions(
    num_tokens: int,
    conversation,
    user_id: str,
    users: dict,
    pii_types: dict,
    collator,
    split_credit_card: bool = True,
) -> dict | None:
    """Map each found PII type to (positions, matched text), or None for an unknown user.

    Positions index a length-*num_tokens* score array.
    """
    if user_id not in users:
        print(f"{user_id=} not in users.")
        return None

    class _Row(SimpleNamespace):
        def __getitem__(self, key):
            return getattr(self, key)

    # Only token_losses' length is read, to align the retokenized text with the scores.
    row = _Row(user_id=user_id, conversation=conversation, token_losses=range(num_tokens))
    return get_pii_positions_values(
        row,
        users,
        pii_types=pii_types,
        collator=collator,
        token_col="token_losses",
        split_credit_card=split_credit_card,
    )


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
