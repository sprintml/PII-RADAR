"""Turn our stories and the benchmark documents into fill-in templates for the CTC length check.

The length check (pii_masker's `scripts.ctc_length_bias`, not ported) needs documents where every replacement target
is known. The stories and the benchmarks have no targets. So each piece of personal data with a clear type is cut out
and replaced by a placeholder such as `<EMAIL>`. The training code's data builder then fills every placeholder twice:
once with the value the model reads (the source) and once with the value it should write (the target). The rest of the
text stays as it is.

Words used here:
- Template: a document with placeholders, in the format of `/storage4/scronion/dataset_templates`.
- Placeholder type: the kind of value a placeholder stands for, one of the builder's types (`datagen.templates.types`).
- Kept value: an IP address or an age. The builder leaves the original value as the source and takes only the
  target from the profile.

Writes `<out_root>/<dataset>/openpii/parquet/part-00000-of-00001.parquet`. The folder is called `openpii` because the
builder accepts only its own two source names. Run it with `python -m src.edit_regen.datagen.commands.length_check_templates`.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..benchmarks import registry
from ..common.paths import BENCHMARKS_DIR as PII_MASKER_BENCHMARKS_DIR
from ..common.paths import DATA_DIR
from . import types as tt
from .dataset import arrow_schema
from .render import Slot, render

STORIES: Final = "stories"
# pii_masker's data directory (repo-relative `data/` there), read where it is.
STORIES_FILE: Final = DATA_DIR / "ours" / "all_stories_models.csv"
BENCHMARKS_DIR: Final = PII_MASKER_BENCHMARKS_DIR
OUT_ROOT: Final = Path("/data3/bartekmarek/tmp/ctc_length_bias/templates")
# The builder reads `<root>/<source>/parquet/*.parquet` and accepts only its own source names.
BUILDER_SOURCE: Final = "openpii"
SHARD: Final = "part-00000-of-00001.parquet"
DEFAULT_MAX_DOCUMENTS: Final = 20_000
SEED: Final = 0
# Labels the builder keeps in the text as the source and replaces from the profile.
KEPT_IP: Final = "IPV4"
KEPT_AGE: Final = "AGE"
KEPT_LABELS: Final = frozenset({KEPT_IP, KEPT_AGE})

# Each benchmark's own label for a span, and the placeholder type or kept label it becomes. Only labels with one
# clear meaning are listed; every other span stays in the text unchanged.
TYPE_BY_LABEL_BY_BENCHMARK: Final = MappingProxyType(
    {
        registry.NEMOTRON_TEST: MappingProxyType(
            {
                "first_name": tt.GIVEN_NAME,
                "last_name": tt.SURNAME,
                "email": tt.EMAIL,
                "phone_number": tt.PHONE,
                "city": tt.ADDRESS_CITY,
                "state": tt.ADDRESS_STATE,
                "country": tt.ADDRESS_COUNTRY,
                "postcode": tt.ADDRESS_ZIPCODE,
                "date_of_birth": tt.DOB,
                "credit_debit_card": tt.CREDIT_CARD,
                "ssn": tt.NATIONAL_ID,
                "tax_id": tt.TAX_ID,
                "ipv4": KEPT_IP,
                "age": KEPT_AGE,
            }
        ),
        registry.PII_MASKING_300K_VALIDATION: MappingProxyType(
            {
                "GIVENNAME1": tt.GIVEN_NAME,
                "GIVENNAME2": tt.GIVEN_NAME,
                "LASTNAME1": tt.SURNAME,
                "LASTNAME2": tt.SURNAME,
                "LASTNAME3": tt.SURNAME,
                "EMAIL": tt.EMAIL,
                "TEL": tt.PHONE,
                "BOD": tt.DOB,
                "IDCARD": tt.NATIONAL_ID,
                "SOCIALNUMBER": tt.NATIONAL_ID,
                "DRIVERLICENSE": tt.DRIVER_LICENSE,
                "PASSPORT": tt.PASSPORT,
                "STREET": tt.ADDRESS_STREET,
                "BUILDING": tt.ADDRESS_BUILDINGNUM,
                "CITY": tt.ADDRESS_CITY,
                "STATE": tt.ADDRESS_STATE,
                "POSTCODE": tt.ADDRESS_ZIPCODE,
                "COUNTRY": tt.ADDRESS_COUNTRY,
                "IP": KEPT_IP,
            }
        ),
        registry.SPY_LEGAL: MappingProxyType(
            {"NAME": tt.FULL_NAME, "EMAIL": tt.EMAIL, "PHONE_NUM": tt.PHONE, "ADDRESS": tt.ADDRESS}
        ),
        registry.SPY_MEDICAL: MappingProxyType(
            {"NAME": tt.FULL_NAME, "EMAIL": tt.EMAIL, "PHONE_NUM": tt.PHONE, "ADDRESS": tt.ADDRESS}
        ),
        registry.REDACT_FULL: MappingProxyType(
            {
                "Full_Name": tt.FULL_NAME,
                "First_Given_Name": tt.GIVEN_NAME,
                "Last_Family_Name": tt.SURNAME,
                "Work_Email_Address": tt.EMAIL,
                "Personal_Email_Address": tt.EMAIL,
                "Telephone_Numbers_Personal": tt.PHONE,
                "Telephone_Numbers_Work": tt.PHONE,
                "Date_of_Birth": tt.DOB,
                "National_Identification_Number": tt.NATIONAL_ID,
                "Credit_Card_Numbers": tt.CREDIT_CARD,
                "Passport_Number": tt.PASSPORT,
                "Driving_License_Number": tt.DRIVER_LICENSE,
                "Tax_Reference_Number": tt.TAX_ID,
                "City": tt.ADDRESS_CITY,
                "State": tt.ADDRESS_STATE,
                "Country_of_Residence": tt.ADDRESS_COUNTRY,
                "Address_Personal": tt.ADDRESS,
                "Address_Work": tt.ADDRESS,
                "Static_IP_Address": KEPT_IP,
                "Age": KEPT_AGE,
            }
        ),
    }
)
DATASETS: Final = (STORIES, *TYPE_BY_LABEL_BY_BENCHMARK)

# A story marks its personal data with `[NAME]`-style marks, one of each per story.
STORY_TYPE_BY_MARK: Final = MappingProxyType(
    {"NAME": tt.FULL_NAME, "EMAIL": tt.EMAIL, "PHONE": tt.PHONE, "CREDIT_CARD": tt.CREDIT_CARD, "IP": KEPT_IP}
)
# A story also marks pronouns; one of these sets fills them. A mark that ends in `_WITH_LARGE` starts a sentence.
PRONOUN_SETS: Final = (
    MappingProxyType(
        {
            "SUBJECT_PRONOUN": "she",
            "OBJECT_PRONOUN": "her",
            "POSSESSIVE_DETERMINER": "her",
            "POSSESSIVE_PRONOUN": "hers",
            "REFLEXIVE_PRONOUN": "herself",
        }
    ),
    MappingProxyType(
        {
            "SUBJECT_PRONOUN": "he",
            "OBJECT_PRONOUN": "him",
            "POSSESSIVE_DETERMINER": "his",
            "POSSESSIVE_PRONOUN": "his",
            "REFLEXIVE_PRONOUN": "himself",
        }
    ),
)
CAPITAL_SUFFIX: Final = "_WITH_LARGE"
STORY_MARK: Final = re.compile(r"\[([A-Z_]+)\]")
STORY_LANGUAGE: Final = "en"
STORY_SCRIPT: Final = "Latn"
PERSON: Final = 1

# The template layout of v1 and v2: no `value_id`.
SCHEMA: Final = arrow_schema(tt.TEMPLATE_VERSION_V2)


@dataclass(frozen=True)
class Piece:
    """One piece of personal data in a document: where it is, its value, and what it becomes."""

    start: int
    end: int
    value: str
    source_label: str
    kind: str


def without_overlaps(pieces: Sequence[Piece]) -> list[Piece]:
    """The pieces in reading order; a piece that overlaps an earlier, longer one is dropped."""
    kept: list[Piece] = []
    for piece in sorted(pieces, key=lambda piece: (piece.start, -piece.end)):
        if not kept or piece.start >= kept[-1].end:
            kept.append(piece)
    return kept


def template_row(*, text: str, pieces: Sequence[Piece], source_id: str, row_idx: int, language: str) -> dict:
    """One template: each piece becomes a `<TYPE>` placeholder, or stays in the text if its label is a kept one."""
    rendered = render(text, [
        Slot(start=piece.start, end=piece.end, type=piece.kind, source_label=piece.source_label, persona=PERSON,
             kept=piece.kind in KEPT_LABELS)
        for piece in without_overlaps(pieces)
    ])
    return {
        "source": BUILDER_SOURCE,
        "source_id": source_id,
        "row_idx": row_idx,
        "language": language,
        "script": STORY_SCRIPT if language == STORY_LANGUAGE else None,
        "template": rendered.template,
        "spans": list(rendered.spans),
        "kept_pii": list(rendered.kept_pii),
        "unlocated": [],
        "possible_leak": False,
        "n_masked": len(rendered.spans),
    }


def story_text_and_pieces(story: str, rng: random.Random) -> tuple[str, list[Piece]]:
    """A story with its pronoun marks filled, and its personal-data marks as pieces. The IP mark gets a random
    address, because the builder keeps the original IP address as the source."""
    pronouns = rng.choice(PRONOUN_SETS)
    parts: list[str] = []
    pieces: list[Piece] = []
    cursor = 0
    length = 0
    for match in STORY_MARK.finditer(story):
        mark = match.group(1)
        pronoun = pronouns.get(mark.removesuffix(CAPITAL_SUFFIX))
        if mark not in STORY_TYPE_BY_MARK and pronoun is None:
            raise ValueError(f"unknown mark [{mark}] in a story")
        before = story[cursor : match.start()]
        kind = STORY_TYPE_BY_MARK.get(mark)
        written = (
            (pronoun.capitalize() if mark.endswith(CAPITAL_SUFFIX) else pronoun)
            if kind is None
            else ".".join(str(rng.randint(1, 254)) for _ in range(4))
            if kind == KEPT_IP
            else match.group(0)
        )
        start = length + len(before)
        if kind is not None:
            pieces.append(Piece(start=start, end=start + len(written), value=written, source_label=mark, kind=kind))
        parts += [before, written]
        length = start + len(written)
        cursor = match.end()
    return "".join([*parts, story[cursor:]]), pieces


def story_rows() -> Iterator[dict]:
    """One template per kept story."""
    stories = pd.read_csv(STORIES_FILE)
    for row_idx, (story_index, story) in enumerate(zip(stories["story_index"], stories["template"], strict=True)):
        text, pieces = story_text_and_pieces(story, random.Random(f"{SEED}:{story_index}"))
        yield template_row(
            text=text, pieces=pieces, source_id=f"story{story_index}", row_idx=row_idx, language=STORY_LANGUAGE
        )


def benchmark_rows(benchmark: str, type_by_label: Mapping[str, str]) -> Iterator[dict]:
    """One template per benchmark document that has at least one piece with a listed label."""
    path = BENCHMARKS_DIR / benchmark / registry.DOCUMENTS_FILENAME
    with path.open() as handle:
        for row_idx, line in enumerate(handle):
            document = json.loads(line)
            pieces = [
                Piece(
                    start=span["start"],
                    end=span["end"],
                    value=document["text"][span["start"] : span["end"]],
                    source_label=span["source_label"],
                    kind=type_by_label[span["source_label"]],
                )
                for span in document["spans"]
                if span["source_label"] in type_by_label
            ]
            if pieces:
                yield template_row(
                    text=document["text"],
                    pieces=pieces,
                    source_id=str(document["sample_id"]).replace(":", "_"),
                    row_idx=row_idx,
                    language=document["language"],
                )


def write_templates(dataset: str, out_root: Path, max_documents: int) -> tuple[list[dict], Path]:
    """Write the templates of one dataset, a random sample of `max_documents` when it has more; the rows and the
    shard's path."""
    rows = list(story_rows() if dataset == STORIES else benchmark_rows(dataset, TYPE_BY_LABEL_BY_BENCHMARK[dataset]))
    if len(rows) > max_documents:
        rows = [rows[index] for index in sorted(random.Random(SEED).sample(range(len(rows)), max_documents))]
    path = out_root / dataset / BUILDER_SOURCE / "parquet" / SHARD
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), path)
    return rows, path
