"""Turn our stories and the benchmark documents into fill-in templates for the CTC length check.

The length check needs documents where every replacement target is known, and the stories and the benchmarks have
none. So each piece of personal data with a clear type is cut out and replaced by a `<TYPE>` placeholder, and the
training code's data builder fills every placeholder twice: once with the value the model reads (the source) and once
with the value it should write (the target). A kept value (an IP address or an age) stays in the text as the source;
the builder takes only its target from the profile.

Writes `<out_root>/<dataset>/openpii/parquet/part-00000-of-00001.parquet`, in the v1/v2 template layout (no
`value_id`): the folder is called `openpii` because the builder accepts only its own two source names. Run it with
`python -m src.datagen.commands.length_check_templates`.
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
from ..common.paths import BENCHMARKS_DIR as DATA_BENCHMARKS_DIR
from ..common.paths import DATA_DIR
from . import types as tt
from .dataset import arrow_schema
from .render import Slot, render

STORIES: Final = "stories"
STORIES_FILE: Final = DATA_DIR / "ours" / "all_stories_models.csv"
BENCHMARKS_DIR: Final = DATA_BENCHMARKS_DIR
OUT_ROOT: Final = DATA_DIR / "ctc_length_bias" / "templates"
BUILDER_SOURCE: Final = "openpii"
SHARD: Final = "part-00000-of-00001.parquet"
DEFAULT_MAX_DOCUMENTS: Final = 20_000
SEED: Final = 0
KEPT_IP: Final = "IPV4"
KEPT_AGE: Final = "AGE"
KEPT_LABELS: Final = frozenset({KEPT_IP, KEPT_AGE})

# Each benchmark's own label for a span, and the placeholder type or kept label it becomes. Only labels with one
# clear meaning are listed; every other span stays in the text unchanged.
SPY_TYPES: Final = MappingProxyType({"NAME": tt.FULL_NAME, "EMAIL": tt.EMAIL, "PHONE_NUM": tt.PHONE,
                                     "ADDRESS": tt.ADDRESS})
TYPE_BY_LABEL_BY_BENCHMARK: Final = MappingProxyType({
    registry.NEMOTRON_TEST: MappingProxyType({
        "first_name": tt.GIVEN_NAME, "last_name": tt.SURNAME, "email": tt.EMAIL, "phone_number": tt.PHONE,
        "city": tt.ADDRESS_CITY, "state": tt.ADDRESS_STATE, "country": tt.ADDRESS_COUNTRY,
        "postcode": tt.ADDRESS_ZIPCODE, "date_of_birth": tt.DOB, "credit_debit_card": tt.CREDIT_CARD,
        "ssn": tt.NATIONAL_ID, "tax_id": tt.TAX_ID, "ipv4": KEPT_IP, "age": KEPT_AGE,
    }),
    registry.PII_MASKING_300K_VALIDATION: MappingProxyType({
        "GIVENNAME1": tt.GIVEN_NAME, "GIVENNAME2": tt.GIVEN_NAME, "LASTNAME1": tt.SURNAME, "LASTNAME2": tt.SURNAME,
        "LASTNAME3": tt.SURNAME, "EMAIL": tt.EMAIL, "TEL": tt.PHONE, "BOD": tt.DOB, "IDCARD": tt.NATIONAL_ID,
        "SOCIALNUMBER": tt.NATIONAL_ID, "DRIVERLICENSE": tt.DRIVER_LICENSE, "PASSPORT": tt.PASSPORT,
        "STREET": tt.ADDRESS_STREET, "BUILDING": tt.ADDRESS_BUILDINGNUM, "CITY": tt.ADDRESS_CITY,
        "STATE": tt.ADDRESS_STATE, "POSTCODE": tt.ADDRESS_ZIPCODE, "COUNTRY": tt.ADDRESS_COUNTRY, "IP": KEPT_IP,
    }),
    registry.SPY_LEGAL: SPY_TYPES,
    registry.SPY_MEDICAL: SPY_TYPES,
    registry.REDACT_FULL: MappingProxyType({
        "Full_Name": tt.FULL_NAME, "First_Given_Name": tt.GIVEN_NAME, "Last_Family_Name": tt.SURNAME,
        "Work_Email_Address": tt.EMAIL, "Personal_Email_Address": tt.EMAIL, "Telephone_Numbers_Personal": tt.PHONE,
        "Telephone_Numbers_Work": tt.PHONE, "Date_of_Birth": tt.DOB, "National_Identification_Number": tt.NATIONAL_ID,
        "Credit_Card_Numbers": tt.CREDIT_CARD, "Passport_Number": tt.PASSPORT,
        "Driving_License_Number": tt.DRIVER_LICENSE, "Tax_Reference_Number": tt.TAX_ID, "City": tt.ADDRESS_CITY,
        "State": tt.ADDRESS_STATE, "Country_of_Residence": tt.ADDRESS_COUNTRY, "Address_Personal": tt.ADDRESS,
        "Address_Work": tt.ADDRESS, "Static_IP_Address": KEPT_IP, "Age": KEPT_AGE,
    }),
})
DATASETS: Final = (STORIES, *TYPE_BY_LABEL_BY_BENCHMARK)

# A story marks its personal data with `[NAME]`-style marks, one of each per story.
STORY_TYPE_BY_MARK: Final = MappingProxyType(
    {"NAME": tt.FULL_NAME, "EMAIL": tt.EMAIL, "PHONE": tt.PHONE, "CREDIT_CARD": tt.CREDIT_CARD, "IP": KEPT_IP}
)
# A story also marks pronouns; one of these sets fills them. A mark that ends in `_WITH_LARGE` starts a sentence.
PRONOUN_SETS: Final = tuple(
    MappingProxyType(dict(zip(("SUBJECT_PRONOUN", "OBJECT_PRONOUN", "POSSESSIVE_DETERMINER", "POSSESSIVE_PRONOUN",
                               "REFLEXIVE_PRONOUN"), words)))
    for words in (("she", "her", "her", "hers", "herself"), ("he", "him", "his", "his", "himself"))
)
CAPITAL_SUFFIX: Final = "_WITH_LARGE"
STORY_MARK: Final = re.compile(r"\[([A-Z_]+)\]")
STORY_LANGUAGE: Final = "en"


@dataclass(frozen=True)
class Piece:
    """One piece of personal data in a document: where it is, its value, and what it becomes."""

    start: int
    end: int
    value: str
    source_label: str
    kind: str


def template_row(*, text: str, pieces: Sequence[Piece], source_id: str, row_idx: int, language: str) -> dict:
    """One template: each piece becomes a `<TYPE>` placeholder, or stays in the text if its label is a kept one; a
    piece that overlaps an earlier, longer one is dropped."""
    slots: list[Slot] = []
    for piece in sorted(pieces, key=lambda piece: (piece.start, -piece.end)):
        if not slots or piece.start >= slots[-1].end:
            slots.append(Slot(piece.start, piece.end, piece.kind, piece.source_label, 1, piece.kind in KEPT_LABELS))
    rendered = render(text, slots)
    return {
        "source": BUILDER_SOURCE, "source_id": source_id, "row_idx": row_idx, "language": language,
        "script": "Latn" if language == STORY_LANGUAGE else None, "template": rendered["template"],
        "spans": list(rendered["spans"]), "kept_pii": list(rendered["kept_pii"]), "unlocated": [],
        "possible_leak": False, "n_masked": len(rendered["spans"]),
    }


def story_text_and_pieces(story: str, rng: random.Random) -> tuple[str, list[Piece]]:
    """A story with its pronoun marks filled, and its personal-data marks as pieces. The IP mark gets a random
    address, because the builder keeps the original IP address as the source."""
    pronouns = rng.choice(PRONOUN_SETS)
    parts: list[str] = []
    pieces: list[Piece] = []
    cursor = length = 0
    for match in STORY_MARK.finditer(story):
        mark = match.group(1)
        pronoun = pronouns.get(mark.removesuffix(CAPITAL_SUFFIX))
        kind = STORY_TYPE_BY_MARK.get(mark)
        if kind is None and pronoun is None:
            raise ValueError(f"unknown mark [{mark}] in a story")
        before = story[cursor:match.start()]
        if kind is None:
            written = pronoun.capitalize() if mark.endswith(CAPITAL_SUFFIX) else pronoun
        elif kind == KEPT_IP:
            written = ".".join(str(rng.randint(1, 254)) for _ in range(4))
        else:
            written = match.group(0)
        start = length + len(before)
        if kind is not None:
            pieces.append(Piece(start, start + len(written), written, mark, kind))
        parts += [before, written]
        length = start + len(written)
        cursor = match.end()
    return "".join([*parts, story[cursor:]]), pieces


def story_rows() -> Iterator[dict]:
    stories = pd.read_csv(STORIES_FILE)
    for row_idx, (story_index, story) in enumerate(zip(stories["story_index"], stories["template"], strict=True)):
        text, pieces = story_text_and_pieces(story, random.Random(f"{SEED}:{story_index}"))
        yield template_row(text=text, pieces=pieces, source_id=f"story{story_index}", row_idx=row_idx,
                           language=STORY_LANGUAGE)


def benchmark_rows(benchmark: str, type_by_label: Mapping[str, str]) -> Iterator[dict]:
    """One template per benchmark document that has at least one piece with a listed label."""
    with (BENCHMARKS_DIR / benchmark / registry.DOCUMENTS_FILENAME).open() as handle:
        for row_idx, line in enumerate(handle):
            document = json.loads(line)
            text = document["text"]
            pieces = [Piece(span["start"], span["end"], text[span["start"]:span["end"]], span["source_label"],
                            type_by_label[span["source_label"]])
                      for span in document["spans"] if span["source_label"] in type_by_label]
            if pieces:
                yield template_row(text=text, pieces=pieces, source_id=str(document["sample_id"]).replace(":", "_"),
                                   row_idx=row_idx, language=document["language"])


def write_templates(dataset: str, out_root: Path, max_documents: int) -> tuple[list[dict], Path]:
    """Write the templates of one dataset, a random sample of `max_documents` when it has more; the rows and the
    shard's path."""
    rows = list(story_rows() if dataset == STORIES else benchmark_rows(dataset, TYPE_BY_LABEL_BY_BENCHMARK[dataset]))
    if len(rows) > max_documents:
        rows = [rows[index] for index in sorted(random.Random(SEED).sample(range(len(rows)), max_documents))]
    path = out_root / dataset / BUILDER_SOURCE / "parquet" / SHARD
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=arrow_schema(tt.TEMPLATE_VERSION_V2)), path)
    return rows, path
