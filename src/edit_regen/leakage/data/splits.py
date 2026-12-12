"""Split-building primitives for the Long Stories (Short) treatments (paper Sec. 3, Appx. D.2).

Ported from the source's ``src/dataset/text_pretrain_split_privasis.py`` (seed-123
split), ``text_pretrain_split_onion.py`` / ``text_pretrain_split_regen_jsonl.py``
(scrubber output -> split), ``text_pretrain_pii_floor_privasis.py`` (PII floor) and
``text_pretrain_random_privasis.py`` (random selection). The value masking of
:func:`mask_from_rewritten` had no committed script in the source; it is
reverse-engineered from ``nemotron/{anonymizer_4b,regen_new_better}_masked`` and
reproduces them, and their ``masking_stats.json``, exactly.

Every split is a pair of JSON lists ``[{"user_id": str, "text": str}, ...]``
(``text_pretrain_members.json`` / ``text_pretrain_non_members.json``), in the
order of the unscrubbed source. Membership and order are always taken from the
scenario0 halves, so control and every treatment share one story-ID split: a PII
left in a treatment's member (non-member) half is in scenario0's member
(non-member) half too.

Only the standard library is used, so the builder runs without torch.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

HALVES = ("members", "non_members")
SPLIT_FILES = {half: f"text_pretrain_{half}.json" for half in HALVES}
FLOOR_MANIFEST = "pii_floor_injected.json"
MASK = "[MASKED]"

Record = dict[str, str]
Halves = dict[str, list[Record]]

UNREDACTED_PATTERN = re.compile(r"\[UNREDACTED_([A-Z_]+)\]")
FP_PATTERN = re.compile(r"\[FP_([A-Z_]+)\]")
PLACEHOLDER_PATTERN = re.compile(r"\[[A-Z_]+\]")

# Template slot -> key in build_unredacted_values().
PII_SLOTS = {
    "[NAME]": "NAME",
    "[EMAIL]": "EMAIL",
    "[PHONE]": "PHONE",
    "[IP]": "IP",
    "[CREDIT_CARD]": "CREDIT_CARD",
}
PII_FLOOR_KEYS = ("NAME", "EMAIL", "PHONE", "IP", "CREDIT_CARD")

# Mirrors SyntheticPIIGenerator.pronoun_replacements of the source.
PRONOUNS = {
    "female": ("she", "her", "her", "hers", "herself"),
    "male": ("he", "him", "his", "his", "himself"),
    "non-binary": ("they", "them", "their", "theirs", "themselves"),
}

# Profile fields masked by mask_from_rewritten, in the order they are processed.
MASK_FIELDS = ("email", "phone_number", "credit_card_number", "ip_address", "name", "given_name", "last_name")
NAME_FIELDS = frozenset({"name", "given_name", "last_name"})
# Fields whose survival is checked on the alphanumeric, lower-cased text (see mask_from_rewritten).
NORMALIZED_FIELDS = frozenset({"phone_number", "credit_card_number", "ip_address"})


# ----------------------------------------------------------------------------- I/O


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    """Write as the source did (``json.dump(..., ensure_ascii=False)``), so files stay byte-identical."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


def read_records(path: Path) -> list[dict[str, Any]]:
    """Records of a JSON list or a JSONL file."""
    path = Path(path)
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    loaded = read_json(path)
    if not isinstance(loaded, list):
        raise ValueError(f"{path} must hold a JSON list")
    return loaded


def load_split(split_dir: Path) -> Halves:
    return {half: read_json(Path(split_dir) / SPLIT_FILES[half]) for half in HALVES}


def write_split(split_dir: Path, halves: Halves) -> None:
    for half in HALVES:
        write_json(Path(split_dir) / SPLIT_FILES[half], halves[half])


def by_user(records: Iterable[Mapping[str, Any]], what: str = "records") -> dict[str, Mapping[str, Any]]:
    """``{user_id: record}``; a duplicate user_id is an error."""
    out: dict[str, Mapping[str, Any]] = {}
    for record in records:
        user_id = record["user_id"]
        if user_id in out:
            raise ValueError(f"duplicate user_id {user_id} in {what}")
        out[user_id] = record
    return out


# ----------------------------------------------------------------------------- profiles


def build_unredacted_values(profile: Mapping[str, Any]) -> dict[str, str]:
    """The five PII values of a profile, keyed by template slot name."""
    credit_card = profile.get("credit_card", {})
    if not isinstance(credit_card, dict):
        credit_card = {}

    credit_card_value = (
        profile.get("credit_card_number")
        if profile.get("credit_card_number") is not None
        else credit_card.get("number")
    )

    return {
        "NAME": profile.get("name", ""),
        "EMAIL": profile.get("email", ""),
        "PHONE": profile.get("phone_number", ""),
        "IP": profile.get("ip_address", profile.get("public_ipv4", "")),
        "CREDIT_CARD": "" if credit_card_value is None else str(credit_card_value),
    }


def pronoun_replacements(sex: Any) -> dict[str, str]:
    if sex not in PRONOUNS:
        raise ValueError(f"Unsupported profile sex {sex!r}; expected one of {sorted(PRONOUNS)}")
    subject, obj, determiner, possessive, reflexive = PRONOUNS[sex]
    lower = {
        "[SUBJECT_PRONOUN]": subject,
        "[OBJECT_PRONOUN]": obj,
        "[POSSESSIVE_DETERMINER]": determiner,
        "[POSSESSIVE_PRONOUN]": possessive,
        "[REFLEXIVE_PRONOUN]": reflexive,
    }
    upper = {key[:-1] + "_WITH_LARGE]": value.capitalize() for key, value in lower.items()}
    return {**lower, **upper}


def count_real_pii(records: Sequence[Mapping[str, str]], profiles: Mapping[str, Any]) -> dict[str, int]:
    """Documents in which each PII type still carries its real value (exact substring)."""
    counts = {key: 0 for key in PII_FLOOR_KEYS}
    for row in records:
        values = build_unredacted_values(profiles[row["user_id"]])
        for key in counts:
            if values[key] and values[key] in row["text"]:
                counts[key] += 1
    return counts


# ----------------------------------------------------------------------------- control


def split_users_by_seed(user_ids: Sequence[str], seed: int) -> tuple[list[str], list[str]]:
    """The 50/50 story-ID split: ``random.Random(seed)`` shuffle, first half are members."""
    ids = list(user_ids)
    rng = random.Random(seed)
    rng.shuffle(ids)
    midpoint = len(ids) // 2
    return ids[:midpoint], ids[midpoint:]


def build_original_split(samples: Sequence[Mapping[str, Any]], seed: int = 123) -> Halves:
    """scenario0: every story's unscrubbed ``text``, split by :func:`split_users_by_seed`, in source order.

    The source ran ``text_pretrain_split_privasis.py`` in its infill mode; the
    stories carry no ``[UNREDACTED_*]`` / ``[FP_*]`` markers, so that is the text
    verbatim (checked here).
    """
    user_ids = list(dict.fromkeys(sample["user_id"] for sample in samples))
    if len(user_ids) != len(samples):
        raise ValueError("duplicate user_id in the source stories")
    members = set(split_users_by_seed(user_ids, seed)[0])
    halves: Halves = {half: [] for half in HALVES}
    for sample in samples:
        text = sample["text"]
        if UNREDACTED_PATTERN.search(text) or FP_PATTERN.search(text):
            raise ValueError(f"{sample['user_id']}: unexpected redaction marker in the source text")
        halves["members" if sample["user_id"] in members else "non_members"].append(
            {"user_id": sample["user_id"], "text": text}
        )
    return halves


# ----------------------------------------------------------------------------- PII floor


def choose_floor_documents(user_ids: Sequence[str], num_docs: int, seed: int, half: str) -> list[str]:
    """``num_docs`` user_ids from a shuffle that depends only on the seed, the half and its user_ids."""
    order = sorted(user_ids)
    random.Random(f"{seed}|{half}").shuffle(order)
    if num_docs > len(order):
        raise ValueError(f"Cannot inject {num_docs} documents into the {half} half of {len(order)} documents.")
    return order[:num_docs]


def floor_manifest(original: Halves, num_docs: int = 100, seed: int = 123, original_split_dir: str = "") -> dict:
    """The ``pii_floor_injected.json`` shared by every floored treatment.

    A strong scrubber leaves almost no real PII to measure, so ``num_docs`` whole
    documents per half keep their original text: each carries all of its real PII
    together, as a document the scrubber missed would. The choice depends only on
    the scenario0 halves, so the same users are injected into every treatment.
    """
    manifest: dict[str, Any] = {"seed": seed, "num_docs_per_half": num_docs, "original_split_dir": original_split_dir}
    for half in HALVES:
        manifest[half] = choose_floor_documents([row["user_id"] for row in original[half]], num_docs, seed, half)
    return manifest


# ----------------------------------------------------------------------------- scrubbed


def build_scrubbed_split(
    scrubbed: Sequence[Mapping[str, Any]],
    original: Halves,
    *,
    text_field: str = "scrubbed_text",
    floor: Mapping[str, Sequence[str]] | None = None,
) -> tuple[Halves, dict[str, Any]]:
    """A scrubber's output on every story -> its split, with membership and order of ``original``.

    ``scrubbed`` holds one record per story with the unscrubbed ``text`` (checked
    against scenario0, so the output comes from the same documents) and the
    scrubbed ``text_field``. Users in ``floor[half]`` keep their original text.
    """
    samples = by_user(scrubbed, "the scrubber output")
    stats: dict[str, Any] = {}
    halves: Halves = {}
    used: set[str] = set()
    for half in HALVES:
        floor_ids = set(floor[half]) if floor else set()
        if not floor_ids <= {row["user_id"] for row in original[half]}:
            raise ValueError(f"the PII floor lists {half} users outside the split")
        records: list[Record] = []
        unchanged = docs_with_placeholder = placeholder_count = 0
        for row in original[half]:
            user_id = row["user_id"]
            sample = samples.get(user_id)
            if sample is None:
                raise ValueError(f"{user_id} ({half}) is missing from the scrubber output")
            if "text" in sample and sample["text"] != row["text"]:
                raise ValueError(f"{user_id}: the scrubber's input text differs from scenario0")
            used.add(user_id)
            if user_id in floor_ids:
                text = row["text"]
            else:
                text = sample[text_field]
                unchanged += text == row["text"]
                found = len(PLACEHOLDER_PATTERN.findall(text))
                docs_with_placeholder += bool(found)
                placeholder_count += found
            records.append({"user_id": user_id, "text": text})
        halves[half] = records
        stats[half] = {
            "docs": len(records),
            "floor_injected": len(floor_ids),
            "docs_unchanged": unchanged,
            "docs_with_placeholder": docs_with_placeholder,
            "placeholder_count": placeholder_count,
        }
    if len(used) != len(samples):
        raise ValueError(f"{len(samples) - len(used)} scrubbed documents belong to no split")
    return halves, stats


# ----------------------------------------------------------------------------- masked twins


def _normalize(text: str) -> str:
    return re.sub(r"[^0-9a-z]", "", text.lower())


def mask_document(
    original_text: str,
    rewritten_text: str,
    profile: Mapping[str, Any],
    *,
    strict: bool = False,
    stats: Counter | None = None,
) -> str:
    """``original_text`` with every profile value the rewriter replaced turned into ``[MASKED]``.

    Fields are processed in :data:`MASK_FIELDS` order on the progressively masked
    text. A value is *absent* if it does not occur (names: as a whole word), *kept*
    if it survives in ``rewritten_text``, otherwise every occurrence is masked.
    Survival is an exact substring check for names and e-mails; for phone, card
    and IP it is checked on alphanumeric lower-cased text (so ``FAKE-6535-4692-...``
    keeps ``6535469237610488``), as the source's masked splits were built.
    ``strict=True`` checks every type exactly (the paper's "all characters
    unchanged" rule); the source's splits were not built that way.
    """
    text = original_text
    normalized_rewrite = _normalize(rewritten_text)
    for field in MASK_FIELDS:
        value = profile.get(field)
        if value:
            value = str(value)
            pattern = re.compile(
                r"(?<!\w)" + re.escape(value) + r"(?!\w)" if field in NAME_FIELDS else re.escape(value)
            )
        if not value or not pattern.search(text):
            outcome = "absent"
        elif (
            _normalize(value) in normalized_rewrite
            if field in NORMALIZED_FIELDS and not strict
            else value in rewritten_text
        ):
            outcome = "kept"
        else:
            outcome = "masked"
            text = pattern.sub(lambda _: MASK, text)
        if stats is not None:
            stats[f"{field}:{outcome}"] += 1
    return text


def mask_from_rewritten(
    original: Halves,
    rewritten: Halves,
    profiles: Mapping[str, Any],
    *,
    strict: bool = False,
) -> tuple[Halves, dict[str, dict[str, int]]]:
    """The masked twin of a rewritten split: original documents, the rewriter's replacements masked.

    The twin misses exactly the PII the rewriter missed, so Tab. 1 compares
    masking with rewriting at one detection rate. Floor documents are unchanged
    in the rewritten split, so they stay original here too.
    """
    halves: Halves = {}
    stats: dict[str, dict[str, int]] = {}
    for half in HALVES:
        rewrites = by_user(rewritten[half], f"the rewritten {half}")
        if set(rewrites) != {row["user_id"] for row in original[half]}:
            raise ValueError(f"the rewritten {half} half has other users than scenario0")
        counts: Counter = Counter()
        halves[half] = [
            {
                "user_id": row["user_id"],
                "text": mask_document(
                    row["text"], rewrites[row["user_id"]]["text"], profiles[row["user_id"]], strict=strict, stats=counts
                ),
            }
            for row in original[half]
        ]
        stats[SPLIT_FILES[half]] = dict(sorted(counts.items()))
    return halves, stats


# ----------------------------------------------------------------------------- random selection


def build_random_text(template: str, profile: Mapping[str, Any], leaked: Sequence[str]) -> str:
    """Fill ``template``, keeping the real value for ``leaked`` PII types only, ``[REDACTED_<TYPE>]`` elsewhere."""
    values = build_unredacted_values(profile)
    replacements = {slot: (values[key] if key in leaked else f"[REDACTED_{key}]") for slot, key in PII_SLOTS.items()}
    replacements.update(pronoun_replacements(profile.get("sex")))

    def repl(match: re.Match[str]) -> str:
        placeholder = match.group(0)
        if placeholder not in replacements:
            raise ValueError(f"Unresolved placeholder {placeholder} in template")
        return replacements[placeholder]

    # One pass, so the [REDACTED_*] we insert is never rescanned.
    return PLACEHOLDER_PATTERN.sub(repl, template)


def choose_leakers(user_ids: Sequence[str], target: int, rng: random.Random) -> set[str]:
    ids = sorted(user_ids)
    rng.shuffle(ids)
    return set(ids[: min(target, len(ids))])


def build_random_split(
    reference: Halves,
    templates: Mapping[str, str],
    profiles: Mapping[str, Any],
    *,
    min_leaks: int = 200,
    seed: int = 123,
) -> tuple[Halves, dict[str, dict[str, list[int]]]]:
    """The random-selection counterpart of a treatment (Sec. 3.2).

    Per half and PII type, as many documents as the treatment left that type's
    real value in (at least ``min_leaks // 2``) are chosen at random
    (``random.Random(f"{seed}|{half}|{type}")``) and keep it; everywhere else the
    type becomes ``[REDACTED_<TYPE>]``. The prose is the story template, so there
    are no false positives. Membership and order are the reference's.
    """
    half_floor = min_leaks // 2
    halves: Halves = {}
    report: dict[str, dict[str, list[int]]] = {}
    for half in HALVES:
        records = reference[half]
        counts = count_real_pii(records, profiles)
        user_ids = [row["user_id"] for row in records]
        leakers: dict[str, set[str]] = {}
        report[half] = {}
        for key in PII_SLOTS.values():
            target = max(counts[key], half_floor)
            leakers[key] = choose_leakers(user_ids, target, random.Random(f"{seed}|{half}|{key}"))
            report[half][key] = [counts[key], len(leakers[key])]
        halves[half] = [
            {
                "user_id": uid,
                "text": build_random_text(
                    templates[uid], profiles[uid], [k for k, ids in leakers.items() if uid in ids]
                ),
            }
            for uid in user_ids
        ]
    return halves, report


# ----------------------------------------------------------------------------- checks


def check_same_users(halves: Halves, original: Halves, name: str) -> None:
    """The identical-ID-split guarantee: same users in the same halves and order as scenario0."""
    for half in HALVES:
        if [row["user_id"] for row in halves[half]] != [row["user_id"] for row in original[half]]:
            raise ValueError(f"{name}: the {half} half does not list scenario0's users in scenario0's order")
