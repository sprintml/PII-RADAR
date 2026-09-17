"""Placeholder templates paired with independently sampled 10M profiles.

The OpenPII and Privasis-Zero template corpora carry ``<TYPE>`` placeholders
where the upstream annotation found PII. One template becomes one training row:
the *subject* persona's placeholders take the source profile's values in the
input document and the target profile's values in the target document, so
each row is a real edit with its own variable-length replacements. Every other
placeholder -- third-party personas, and the types the 10M schema has no field
for -- takes its original template value in both documents, which is copy
supervision: PII that is not the subject's stays.

``single_persona`` builds the variant of the same corpus that keeps only the
templates annotating nobody but the subject, so every placeholder in the
document is an edit and no third-party PII is present to copy.
``ignore_personas`` builds the variant that reads the whole document as one
person's: every mapped placeholder is an edit, so the personas a template tells
apart share the source profile's values in the input and the target profile's
in the target.

``per_persona`` builds the variant that gives every person in the document
their own pair of profiles. It is the one that teaches a generator what the
other three teach against: under ``ignore_personas`` every name in a document
is one person's, so a model learns to write one identity per document, and
under the default and ``single_persona`` the other people are copies. Three
further rules only this mode applies, each supervising something no other cache
says:

* the personas are the ones the *document* distinguishes, which for Privasis
  means splitting its catch-all persona 0 by the attribute key each annotation
  was found under (``therapist_email`` and ``therapist_name`` are one person,
  ``spouse_name`` another) -- see :func:`persona_key`;
* a persona's two profiles agree on sex, and a document that states a person's
  sex draws both profiles from that class, so a surrogate never contradicts the
  pronouns and titles around it that the model must leave alone (the sex word
  itself is filled identically on both sides, which makes it a copy anchor);
* a target value is written in the source value's format wherever that is exact
  (:mod:`src.edit_regen.data.formats`), so "keep the document's conventions" is
  supervised rather than hoped for, and a target equal to its source is redrawn
  rather than teaching the model to copy.

None of this is an inference-time mechanism: the final model reads a document
and writes replacements itself, with no pool, no persona rule and no format
table. These rules shape the training targets only.

Templates are rendered whole: no excerpting, windowing or text-length cap.
Two documents are rejected rather than kept: one whose replacement, in any
field, needs more than ``upsample_factor`` CTC frames per source token (the
model decodes a replacement from the frames its own span expands into), and
one that would not fit Qwen3's 40,960 positions.

The profiles are the pool's, rewritten as they are drawn
(:mod:`src.edit_regen.data.profiles.synthesis`): an ``ours`` street is redrawn
from its region's lexicon instead of repeating the city, half of every subset's
``ip_address`` is rewritten as IPv6 (every subset states a dotted quad, so
without it a cache carried no v6 address at all), and a generated anglophone
subset is drawn alongside the two real ones, because the pool is 1.35%
anglophone and the English benchmarks are ~100% UK/US. No rewrite touches the
10M parquet or the paired pool cache.

Rows share the natural cache's Arrow layout and reader
(:mod:`src.edit_regen.data.natural`); only the manifest algorithm differs.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from string import Formatter
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from src.edit_regen.config.arguments import (
    MODERNBERT_REPOSITORY,
    MODERNBERT_REVISION,
    QWEN_REPOSITORY,
    QWEN_REVISION,
)

from .cache_utils import (
    CACHE_MANIFEST_FILENAME,
    ArrowRows,
    atomic_cache_directory,
    read_json,
    source_identity,
    tokenizer_fingerprint,
)
from .contracts import (
    COMPOSED_FIELDS,
    DERIVED_FIELDS,
    PII_TAXONOMY_FIELDS,
    TEN_M_PROFILE_SCHEMA,
    source_fields,
)
from .formats import (
    DATE_ORDERS,
    DAY_FIRST_ANGLOPHONE_REGIONS,
    FORMAT_TRANSFER_FIELDS,
    SLASHED_DATE_ORDERS,
    transfer_format,
    value_origin,
)
from .natural import (
    NATURAL_SCHEMA_VERSION,
    CachedNaturalProfileDataset,
    Replacement,
    natural_arrow_schema,
    normalize_pii_positions,
    render_replacements,
    required_upsample_factor,
    tokenize_pair,
)
from .profiles.pool import (
    DEFAULT_SOURCE_ROOT,
    DEFAULT_SPLIT_SEED,
    DEFAULT_SUBSETS,
    DEFAULT_VALIDATION_SIZE,
    IDENTITY_COLUMN,
    MAX_UNPARSEABLE_ADDRESS_SHARE,
    STREET_LINE_ORDERS,
    UnparseableAddress,
    bounded_imap,
    parse_address,
    require_source_columns,
    split_address,
    street_line,
    subset_shards,
    validation_flags,
)
from .profiles.serialization import render_profile
from .profiles.synthesis import (
    ANGLOPHONE_SUBSET,
    DEFAULT_ANGLOPHONE_SEED,
    AnglophoneProfiles,
    anglophone_manifest,
    render_row_normalizer,
)

# Every generation's version was bumped once more for the v5 mixture: a street
# and its building number are two targeted spans cut out of the profile's
# `address` instead of one merged `<ADDRESS_STREET>`, the birth cue reads the
# other 29 languages of the multilingual cache, and the profiles' cities are
# redrawn from a population-weighted gazetteer. Like the IPv6 and v3 -> v4 bumps
# before it this changed only what the rendered documents say, so each
# generation's earlier versions still satisfy the row layout and the upsampling
# contract their reader checks and stay trainable side by side. Which render
# produced a given cache is in its manifest, under
# `subsets.<name>.row_normalizer` -- the chain now ends
# `+city-population-weighted-v1+ip-address-v6-half-v1` -- and under
# `templates.address_parts` and `templates.birth_cue`.
#
# The `_v4`/`_v5` in the cache directory names is the mixture generation and is
# not the algorithm version; a directory's suffix has never tracked it.
TEMPLATE_ALGORITHM = "template-profile-independent-spans-v6"
TEMPLATE_ALGORITHMS = ("template-profile-independent-spans-v3",
                       "template-profile-independent-spans-v4",
                       "template-profile-independent-spans-v5", TEMPLATE_ALGORITHM)
# The text-conditioned generation renders the same documents, but every row is
# ``[target profile in Qwen tokens, EOS, document, EOS]`` with labels -100 over
# the profile. Its row layout differs, so only its own reader loads it.
TEXT_PROFILE_TEMPLATE_ALGORITHM = "template-profile-text-prefix-v3"
TEXT_PROFILE_TEMPLATE_ALGORITHMS = ("template-profile-text-prefix-v1",
                                    "template-profile-text-prefix-v2",
                                    TEXT_PROFILE_TEMPLATE_ALGORITHM)
# The per-persona generation pairs every person in a document with their own two
# profiles and records which person each span belongs to, so its `char_spans`
# carry one field the other generations' do not and its own readers load it.
PER_PERSONA_TEMPLATE_ALGORITHM = "template-profile-per-persona-v7"
PER_PERSONA_TEMPLATE_ALGORITHMS = ("template-profile-per-persona-v5",
                                   "template-profile-per-persona-v6",
                                   PER_PERSONA_TEMPLATE_ALGORITHM)
# Its text-conditioned sibling: every persona's target profile in the prefix,
# the document's subject first, newline-joined and closed by one EOS.
PER_PERSONA_TEXT_PROFILE_TEMPLATE_ALGORITHM = "template-profile-per-persona-text-prefix-v3"
PER_PERSONA_TEXT_PROFILE_TEMPLATE_ALGORITHMS = (
    "template-profile-per-persona-text-prefix-v1",
    "template-profile-per-persona-text-prefix-v2",
    PER_PERSONA_TEXT_PROFILE_TEMPLATE_ALGORITHM,
)
PROFILE_PREFIX_SEPARATOR = "\n"
DEFAULT_TEMPLATES_ROOT = "/storage4/scronion/dataset_templates"
DEFAULT_TEMPLATE_SOURCES = ("openpii", "privasis")
DEFAULT_LANGUAGE = "en"
# `--language all`: render every language the shards carry instead of one.
# OpenPII is 30 languages and only 163,740 of its 1.31M rows are English;
# Privasis is English throughout. Nothing but the language filter changes, so
# a multilingual cache is the same generation as its English sibling, carries
# the same algorithm and loads through the same reader. Which languages a
# cache actually holds is in `statistics.<split>.documents_language_<code>`.
ALL_LANGUAGES = "all"
DEFAULT_VALIDATION_PERCENT = 1
DEFAULT_SEED = 20260910
DEFAULT_CHUNK_SIZE = 256
# The model reads each document once, one position per source token, and
# decodes a replacement from the upsample_factor CTC frames each of its span's
# tokens expands into. A document whose replacement in any field needs a larger
# factor than this is rejected (skipped.replacement_too_long), so the cache
# loads at model.architecture.upsample_factor equal to it.
DEFAULT_UPSAMPLE_FACTOR = 2
# Qwen3 has 40,960 positions; the profile prefix takes a few of them. A document
# longer than this is dropped (skipped.document_too_long) rather than aborting a
# run hours in. No real template comes close. 0 disables.
DEFAULT_MAX_DOCUMENT_TOKENS = 40_000
# Renders per template: one independent pair of profile draws each, so the
# corpus grows without new documents. The pool is 10.67M profiles (plus the
# generated anglophone rows) against 2.5M multilingual templates, so a
# one-render cache draws a quarter as many identities as the pool holds and
# four renders draw as many. The renders of a document share its split, so no
# template ever straddles train and validation, and render 0 keeps the bare
# document id and the seed derived from it: a one-render cache is byte for
# byte the cache it was before this existed.
DEFAULT_RENDERS_PER_DOCUMENT = 1
# Generated anglophone profiles drawn alongside the pool's 10.67M rows, which
# are 1.35% anglophone against English benchmarks that are ~100% UK/US. At this
# size a quarter of the draws are en_GB/en_US/en_CA/en_AU/en_IE. 0 draws none.
DEFAULT_ANGLOPHONE_PROFILES = 3_500_000
DEFAULT_PROFILE_CACHE = (
    "data/10M_profiles/cache/"
    "10M_profiles_modernbert_enc_qwen3_0.6B_dec_profile_reconstruction"
)
TEMPLATE_COLUMNS = ("source_id", "row_idx", "language", "possible_leak",
                    "template", "spans", "kept_pii")
SPLITS = ("train", "validation")

# OpenPII numbers personas from 1 in order of appearance; Privasis marks the
# record's subject 1 and everyone else 0. Persona 1 is therefore "the person
# this document is about" in both corpora.
SUBJECT_PERSONA = 1
# ... and Privasis persona 0 is therefore not a person but "everybody else",
# several different people per record. The per-persona build tells them apart
# by the attribute key the annotation was found under (`persona_key`).
PRIVASIS_SOURCE = "privasis"
PRIVASIS_UNATTRIBUTED_PERSONA = 0
# Persona-0 keys that name an attribute and no role, so they say nothing about
# whose attribute it is: two of them in one record are usually two people (two
# `city` annotations, two `email_regex` matches), and the value is the only
# thing that can tell them apart. Every other key carries a role prefix
# (`therapist_name`, `mission_director_email`) and the prefix is the person.
# Checked against the key tallies in
# `/storage4/scronion/dataset_templates/privasis/privasis_key_report.json`.
PRIVASIS_CATCHALL_LABELS = frozenset({
    "email_regex", "full_name", "first_name", "last_name", "name", "email",
    "email_address", "phone", "phone_number", "telephone", "mobile", "address",
    "street", "city", "state", "province", "municipality", "hometown",
    "country", "postal_code", "postcode", "zip_code", "date", "dates",
    "datetime", "deadline", "dob", "date_of_birth", "birth_date", "id_number",
    "passport", "passport_number", "national_id", "tax_id", "driver_license",
    "credit_card", "credit_card_number", "signature", "pan",
})
_LABEL_NOISE = re.compile(r"[^a-z0-9]+")
_VALUE_WHITESPACE = re.compile(r"\s+")
# Where `plan_template` parks an annotation's persona key while it works; the
# upstream rows never carry it.
PERSONA_KEY_FIELD = "_persona_key"

# Sex as the corpora spell it, mapped to the class a source and a target
# profile have to agree on. The pool states `male`, `female` and a long tail
# (`non-binary`, `genderqueer`, `polygender`, `bigender`, ...), and the
# annotations add single letters and other languages; everything outside the
# two named classes is `other`, which is an open set and so is matched by class
# rather than by value.
SEX_MALE, SEX_FEMALE, SEX_OTHER = "male", "female", "other"
SEX_CLASSES: dict[str, str] = {
    **{form: SEX_MALE for form in (
        "m", "male", "man", "boy", "masculine", "masculino", "masculin",
        "mannlich", "männlich", "maschile", "mezczyzna", "mężczyzna",
    )},
    **{form: SEX_FEMALE for form in (
        "f", "female", "woman", "girl", "feminine", "feminino", "femenino",
        "feminin", "féminin", "weiblich", "femmina", "kobieta",
    )},
}


def sex_class(value: str) -> str:
    """Which of the three classes a spelled-out sex belongs to.

    Unknown spellings are :data:`SEX_OTHER` rather than an error: the class is
    only ever used to make a source and a target profile agree, and a pair that
    agrees on "neither male nor female" is exactly what the tail needs.

    Accents are folded before the lookup, so ``féminin`` and ``männlich`` are
    the classes their languages mean rather than two more unknown spellings.
    """
    folded = unicodedata.normalize("NFKD", str(value).casefold())
    normalized = _LABEL_NOISE.sub("", "".join(
        character for character in folded if not unicodedata.combining(character)
    ))
    return SEX_CLASSES.get(normalized, SEX_OTHER)


def _normalize_label(label: str) -> str:
    return _LABEL_NOISE.sub("_", str(label).casefold()).strip("_")


def persona_key(item: Mapping[str, Any], source: str) -> str | None:
    """Which person one annotation belongs to, as a key stable within a document.

    OpenPII numbers its personas, and Privasis numbers its subject, so both are
    ``persona:<n>``. Privasis writes every other person as persona 0 and keeps
    the attribute key it found the value under; that key is what tells those
    people apart: a role prefix names the person (``therapist_name`` and
    ``therapist_email`` are one ``role:therapist``), and a key that names only
    an attribute falls back to the value itself (``value:<value>``), which
    keeps two ``city`` annotations of two different people apart and merges the
    repeated mentions of one.

    ``None`` means the annotation cannot be attributed to anybody: a persona-0
    ``kept_pii`` item carries its taxonomy label (``AGE``, ``SEX``) and no
    attribute key at all, so its value stays in both documents as a copy.
    """
    persona = int(item["persona"])
    if source != PRIVASIS_SOURCE or persona != PRIVASIS_UNATTRIBUTED_PERSONA:
        return f"persona:{persona}"
    label = _normalize_label(item.get("source_label") or "")
    if not label:
        return None
    if label in PRIVASIS_CATCHALL_LABELS:
        return f"value:{_VALUE_WHITESPACE.sub(' ', str(item.get('value') or '')).strip().casefold()}"
    role, _, _ = label.rpartition("_")
    return f"role:{role or label}"

# The taxonomy types the corpora annotate as verbatim `kept_pii` rather than as
# a placeholder, and which the build still rewrites from the profile.
KEPT_TYPES = ("AGE", "SEX", "IP_ADDRESS")
# The placeholder types rendered from a profile, and the profile field each
# takes its value from: the shared taxonomy minus what the build keeps verbatim
# (KEPT_TYPES above) and minus the two types it never rewrites outright
# (a standalone ADDRESS_BUILDINGNUM, a DATE without a birth cue).
SPAN_FIELDS: dict[str, str] = {
    pii_type: field
    for pii_type, field in PII_TAXONOMY_FIELDS.items()
    if pii_type not in KEPT_TYPES
}
# Verbatim (`kept_pii`) labels the 10M schema does have a field for, keyed by
# the label each corpus writes rather than by the taxonomy type: Privasis says
# `SEX` and `IP_ADDRESS`, OpenPII says `GENDER` for the same value spelled as a
# word (`Female`, `Two-spirit`) next to a `SEX` of `M`/`F`, and `IPV4` for an
# IP address. A label left out of this map is copy supervision, so the subject's
# own gender word or IP would never become an edit.
KEPT_FIELDS: dict[str, str] = {
    "AGE": PII_TAXONOMY_FIELDS["AGE"],
    "SEX": PII_TAXONOMY_FIELDS["SEX"],
    "GENDER": PII_TAXONOMY_FIELDS["SEX"],
    "IP_ADDRESS": PII_TAXONOMY_FIELDS["IP_ADDRESS"],
    "IPV4": PII_TAXONOMY_FIELDS["IP_ADDRESS"],
}
# OpenPII labels birth dates DATE like any other date -- no BOD label exists
# upstream -- so a DATE is a birth date only when the text around it says so,
# in the document's own language. A stem is matched case-insensitively and
# needs a word boundary in front of it, which is what keeps `ur.` from firing
# inside a word; the CJK stems are matched as plain substrings, because every
# CJK character is a word character and nothing separates them.
BIRTH_CUE_STEMS: dict[str, tuple[str, ...]] = {
    "en": ("birth", "born", "birthday", "birthdate"),
    "de": ("geburtsdatum", "geburtstag", "geboren", "geb."),
    "fr": ("naissance", "né(e) le", "née le", "né le"),
    "es": ("nacimiento", "nacido", "nacida", "nació", "f. nac"),
    "pt": ("nascimento", "nascido", "nascida", "nasceu"),
    "it": ("nascita", "nato il", "nata il", "nacque"),
    "nl": ("geboortedatum", "geboren", "geb."),
    "da": ("fødselsdato", "født", "fødselsdag"),
    "sv": ("födelsedatum", "född", "födelsedag"),
    "fi": ("syntymäaika", "syntynyt", "synt."),
    "et": ("sünniaeg", "sündinud", "sünnikuupäev"),
    "lv": ("dzimšanas", "dzimis", "dzimusi", "dz."),
    "lt": ("gimimo", "gimė", "gim."),
    "pl": ("urodzenia", "urodzony", "urodzona", "urodził", "ur."),
    "cs": ("narození", "narozen", "narozena", "nar."),
    "sk": ("narodenia", "narodený", "narodená", "nar."),
    "sl": ("rojstva", "rojen", "rojena", "rojstni"),
    "hr": ("rođenja", "rođen", "rođena", "rodjenja", "rođ."),
    "sr": ("rođenja", "rođen", "rođena", "rodjenja", "rođ.",
           "рођења", "рођен", "рођена"),
    "bg": ("рождена", "роден", "родена", "дата на раждане", "рождение"),
    "ro": ("naștere", "nașterii", "născut", "născută", "nasterii"),
    "hu": ("születés", "született", "szül."),
    "el": ("γέννησης", "γεννήθηκε", "γεννηθείς", "ημερομηνία γέννησης"),
    "id": ("lahir", "tanggal lahir", "kelahiran"),
    "ms": ("lahir", "tarikh lahir", "kelahiran"),
    "tl": ("kapanganakan", "ipinanganak", "kaarawan"),
    "vi": ("ngày sinh", "sinh ngày", "sinh nhật", "năm sinh"),
    "ja": ("生年月日", "誕生日", "生まれ"),
    "ko": ("생년월일", "생일", "출생"),
    "zh": ("出生日期", "出生", "生日", "生於", "生于"),
}
# Added to every language: the corpora write the English abbreviation inside
# non-English forms (`DOB:` on a German registration card).
BIRTH_CUE_UNIVERSAL_STEMS = ("dob", "d.o.b")
# Languages whose stems have no word boundary to anchor to.
BIRTH_CUE_SUBSTRING_LANGUAGES = frozenset({"ja", "ko", "zh"})
BIRTH_CUE_ALL = "all"
# Code points searched before the date, on its own line. 48 rather than 40
# because `Ημερομηνία γέννησης:` and `Tanggal lahir yang tercatat:` overflow 40.
BIRTH_CUE_WINDOW = 48
# ... and after it, on its own line, for `12/03/1970 (date of birth)` and
# `</strong>: Date of Birth`, which is 1% of the English BOD spans.
BIRTH_CUE_TRAILING_WINDOW = 24
# When a date stands alone on its line -- only whitespace or markup in front of
# it -- the line above is its label (`<birth_date>` above a bare value, a form's
# `Date of birth:` then the value), another 1%.
BIRTH_CUE_BARE_LINE = re.compile(r"^(?:<[^<>]*>|[\s*#|>`\-])*$")


def _compile_birth_cue(stems: Sequence[str], *,
                       substrings: Sequence[str] = ()) -> re.Pattern:
    """One language's cue: bounded stems, plus unbounded ones where needed."""
    def body(items: Sequence[str]) -> str:
        return "|".join(re.escape(item)
                        for item in sorted(set(items), key=len, reverse=True))

    branches = [rf"(?<!\w)(?:{body([*stems, *BIRTH_CUE_UNIVERSAL_STEMS])})"]
    if substrings:
        branches.append(f"(?:{body(substrings)})")
    return re.compile("|".join(branches), re.IGNORECASE)


BIRTH_CUE: dict[str, re.Pattern] = {
    language: _compile_birth_cue(
        () if language in BIRTH_CUE_SUBSTRING_LANGUAGES else stems,
        substrings=stems if language in BIRTH_CUE_SUBSTRING_LANGUAGES else (),
    )
    for language, stems in BIRTH_CUE_STEMS.items()
}
# The fallback for a row whose language the table does not name: every stem of
# every language at once. It is what a caller with no language gets.
BIRTH_CUE[BIRTH_CUE_ALL] = _compile_birth_cue(
    [stem for language, stems in BIRTH_CUE_STEMS.items() for stem in stems
     if language not in BIRTH_CUE_SUBSTRING_LANGUAGES],
    substrings=[stem for language in sorted(BIRTH_CUE_SUBSTRING_LANGUAGES)
                for stem in BIRTH_CUE_STEMS[language]],
)


def birth_cue(language: str | None) -> re.Pattern:
    """The cue pattern one document's language is read with."""
    return BIRTH_CUE.get(str(language or "").lower(), BIRTH_CUE[BIRTH_CUE_ALL])


def has_birth_cue(template: str, start: int, end: int, cue: re.Pattern) -> bool:
    """Does the text around ``template[start:end]`` say this date is a birth date?

    Three places are read, all bounded so that a form's `Date of Birth:` label
    cannot claim an unrelated date further down: the same line before the date,
    the same line after it, and -- only where the date stands alone on its line
    -- the line above.
    """
    line_start = template.rfind("\n", 0, start) + 1
    if cue.search(template[max(line_start, start - BIRTH_CUE_WINDOW):start]):
        return True
    newline = template.find("\n", end)
    line_end = len(template) if newline == -1 else newline
    if cue.search(template[end:min(line_end, end + BIRTH_CUE_TRAILING_WINDOW)]):
        return True
    if line_start and BIRTH_CUE_BARE_LINE.match(template[line_start:start]):
        previous = template.rfind("\n", 0, line_start - 1) + 1
        return bool(cue.search(template[previous:line_start - 1]))
    return False


# A Privasis ADDRESS annotation whose value is one or two words with no digit is
# a sub-part of the record's address -- a bare city, a district -- not the whole
# thing. Rendering it as a `full_address` produced `<5 Manitowish Street>
# Hospital` in every shard inspected, so it is planned as a `city` slot instead.
ADDRESS_SUBPART_WORDS = 2
# How a `full_address` placeholder is laid out, and how often. The first cache
# rendered every one of its 1.2M ADDRESS edits as `street, postcode, city,
# country` (the last shape here), so the model only ever saw an address written
# one way and scored 0.025 on an AI4Privacy benchmark whose addresses are
# mostly a bare street. A shape is drawn per address instead (see
# `address_shapes`), weighted towards the bare street the benchmarks carry.
#
# A shape naming a field either profile leaves unstated is not drawn (the
# mockaroo half of the pool states `state` for 16% of its rows and `postcode`
# for 23%), so no address is rendered with an empty part. `{address}` names
# only a field every full_address slot already requires, so a shape can always
# be drawn.
#
# The seven original layouts are written over `{street_line}` -- the street and
# its building number joined the way the row's region writes them -- rather
# than over the raw `address`, which said `Lübsstraße, 115` whatever the locale.
# Four more came with the part split: a bare `{street}`, the two orders of a
# street and a number written apart, and a two-line European form. The original
# weights are renormalised by the 1.25 the four add.
ADDRESS_SHAPES: tuple[tuple[str, float], ...] = (
    ("{street_line}", 0.24),
    ("{street_line}, {city}", 0.12),
    ("{street_line}, {city}, {postcode}", 0.08),
    ("{street_line}, {postcode} {city}", 0.08),
    ("{street_line}, {city}, {state} {postcode}", 0.08),
    ("{street_line}\n{city}, {state} {postcode}\n{country}", 0.04),
    ("{street_line}, {postcode}, {city}, {country}", 0.16),
    ("{street}", 0.08),
    ("{street} {building_number}", 0.04),
    ("{building_number}, {street}", 0.04),
    ("{street_line}\n{postcode} {city}", 0.04),
)
ADDRESS_SHAPE_FIELDS: dict[str, tuple[str, ...]] = {
    shape: tuple(field for _, field, _, _ in Formatter().parse(shape) if field)
    for shape, _ in ADDRESS_SHAPES
}
# What a shape asks a profile to state. `street_line`, `street` and
# `building_number` are cut out of `address` at render time, so a shape naming
# them requires nothing that the bare `address` did not.
ADDRESS_SHAPE_SOURCE_FIELDS: dict[str, tuple[str, ...]] = {
    shape: tuple(dict.fromkeys(source for field in fields
                               for source in source_fields(field)))
    for shape, fields in ADDRESS_SHAPE_FIELDS.items()
}
ADDRESS_SHAPE_INDEX: dict[str, int] = {
    shape: index for index, (shape, _) in enumerate(ADDRESS_SHAPES)
}
# Punctuation, case and whitespace are not what tells two annotated addresses
# apart, so they are flattened before one value is looked for inside another.
# Letters of any script survive: an English Privasis record quite often carries
# its address in the subject's own alphabet.
ADDRESS_VALUE_NOISE = re.compile(r"\W+")


@dataclass(frozen=True)
class Slot:
    """One subject span to fill from a profile, in filled-template coordinates.

    ``original`` is the value the upstream annotation found there -- the
    template itself holds a placeholder at ``start:end``. It is what the
    surface form of a rendered `sex` is matched to, and what tells two
    annotations of one address apart from two different addresses.

    ``persona`` is which person in the document the slot belongs to, numbered
    from the subject at 1 (:func:`plan_template`). Only the per-persona build
    distinguishes them; every other build renders one person, so the default
    leaves existing four-argument slots equal to the ones it plans.
    """

    start: int
    end: int
    pii_type: str
    original: str
    persona: int = SUBJECT_PERSONA


def required_fields(pii_type: str) -> tuple[str, ...]:
    return source_fields(pii_type)


def _recase(value: str, like: str) -> str:
    if like.isupper():
        return value.upper()
    if like[:1].isupper():
        return value[:1].upper() + value[1:]
    return value


def address_shape(rng: random.Random, *profiles: Mapping[str, Any]) -> str:
    """Draw one `ADDRESS_SHAPES` layout every given profile can fill.

    Every profile has to state the shape's fields, because the caller renders
    the source and the target address with the one shape it gets back.
    """
    eligible = [
        (shape, weight)
        for shape, weight in ADDRESS_SHAPES
        if all(
            profile.get(field) not in (None, "")
            for field in ADDRESS_SHAPE_SOURCE_FIELDS[shape]
            for profile in profiles
        )
    ]
    if not eligible:
        raise ValueError("No address shape fits the profiles; none states `address`")
    return rng.choices([shape for shape, _ in eligible],
                       weights=[weight for _, weight in eligible])[0]


def address_groups(slots: Sequence[Slot]) -> list[int | None]:
    """Group the ``full_address`` slots that annotate one address; ``None`` elsewhere.

    Two annotations are the same address when their values normalize equal, or
    when one contains the other: Privasis annotates a record's address in
    several surface variants (`12 High St` and `12 High St, Apt 4, Leeds LS1
    1AA` both marked ADDRESS, often back to back), and each would otherwise
    draw its own layout. Every ``full_address`` slot in a document renders the
    same profile's address anyway, so the grouping decides layout, never
    content. The group is the index of its first slot.
    """
    indices = [index for index, slot in enumerate(slots) if slot.pii_type == "full_address"]
    keys = {index: f" {ADDRESS_VALUE_NOISE.sub(' ', slots[index].original.casefold()).strip()} "
            for index in indices}
    parent = {index: index for index in indices}

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for position, index in enumerate(indices):
        for other in indices[position + 1:]:
            one, two = keys[index], keys[other]
            if one.strip() and two.strip() and (one in two or two in one):
                parent[find(other)] = find(index)
    return [find(index) if index in parent else None for index in range(len(slots))]


def address_shapes(rng: random.Random, slots: Sequence[Slot],
                   *profiles: Mapping[str, Any]) -> list[str | None]:
    """One shape per annotated address per document, ``None`` for every other slot.

    A shape is handed to both renderings of a slot: the source and the target
    address differ in their values, never in their layout. A source written as
    a bare street and a target as four comma-separated parts would not fit the
    frame-expanded source span the CTC target decodes from, and the document
    would be dropped (skipped.replacement_too_long) -- or, worse where it did
    fit, teach the editor to reshape an address it cannot see the shape of.

    It is drawn once per address rather than once per slot (`address_groups`),
    so a record that annotates one address four times over does not render it
    in four different layouts in a row.
    """
    shapes: list[str | None] = [None] * len(slots)
    drawn: dict[int, str] = {}
    for index, group in enumerate(address_groups(slots)):
        if group is None:
            continue
        if group not in drawn:
            drawn[group] = address_shape(rng, *profiles)
        shapes[index] = drawn[group]
    return shapes


def address_part(profile: Mapping[str, Any], field: str) -> str:
    """One derived half of a profile's address, or the two of them joined."""
    if field == "street_line":
        return street_line(profile)
    building_number, street = split_address(profile)
    return building_number if field == "building_number" else street


def slot_value(profile: Mapping[str, Any], slot: Slot, shape: str | None = None) -> str:
    """Render the profile's value for a slot, matching the template's surface form."""
    if slot.pii_type == "name":
        return f"{profile['given_name']} {profile['last_name']}"
    if slot.pii_type == "full_address":
        if shape is None:
            raise ValueError("A full_address slot needs a shape from `address_shape`")
        return shape.format_map({
            field: address_part(profile, field) if field in DERIVED_FIELDS
            else str(profile[field])
            for field in ADDRESS_SHAPE_FIELDS[shape]
        })
    if slot.pii_type in DERIVED_FIELDS:
        # The 17% of `<ADDRESS_STREET>` annotations whose original already
        # carried the number keep the shape their author gave them; the rest
        # are the bare street the upstream corpora annotate four times in five.
        if slot.pii_type == "street" and any(char.isdigit() for char in slot.original):
            return street_line(profile)
        return address_part(profile, slot.pii_type)
    value = str(profile[slot.pii_type])
    if slot.pii_type == "sex":
        if len(slot.original) == 1:
            # OpenPII writes `M` / `F` / `O`; pool values are words.
            letter = {"male": "M", "female": "F"}.get(value.lower(), "O")
            return letter if slot.original.isupper() else letter.lower()
        return _recase(value, slot.original)
    return value


def _kept_eligible(field: str, value: str) -> bool:
    if field == "age":
        return value.isdigit()
    if field == "sex":
        return value.replace("-", "").isalpha()
    return bool(value)


def _is_subject(persona: Any, subject: int | None) -> bool:
    """Whose placeholder becomes an edit; ``subject=None`` means everybody's."""
    return subject is None or int(persona) == subject


def _span_persona(span: Mapping[str, Any]) -> Any:
    """Whose span this is: the persona key under per-persona, else the number."""
    return span[PERSONA_KEY_FIELD] if PERSONA_KEY_FIELD in span else span["persona"]


def annotates_other_personas(row: Mapping[str, Any], *, subject: int = SUBJECT_PERSONA) -> bool:
    """Does the upstream annotation attribute any PII to someone but the subject?"""
    return any(
        int(item["persona"]) != subject
        for item in (*row["spans"], *row["kept_pii"])
    )


def address_subpart_is_city(value: str) -> bool:
    """Is this ADDRESS annotation a bare place name rather than a whole address?"""
    words = value.split()
    return (0 < len(words) <= ADDRESS_SUBPART_WORDS
            and not any(character.isdigit() for character in value))


def mapped_field(span: Mapping[str, Any], template: str,
                 language: str | None = None) -> str | None:
    """Which profile field replaces one annotated span, if any.

    ``language`` selects the birth-cue vocabulary the surrounding text is read
    with; without one every language's stems are tried at once.
    """
    if span["type"] == "DATE":
        return ("date_of_birth"
                if has_birth_cue(template, span["start"], span["end"], birth_cue(language))
                else None)
    field = SPAN_FIELDS.get(span["type"])
    if field == "full_address" and address_subpart_is_city(str(span.get("value") or "")):
        return "city"
    return field


def persona_numbers(keys: Sequence[str]) -> dict[str, int]:
    """Number the persona keys of one document, the subject first.

    The subject is 1 wherever the document has one, and everybody else follows
    in order of first appearance. The numbers are the document's own: nothing
    outside it compares them, and the key they stand for is recorded in the
    manifest's persona policy, not per row.
    """
    subject_key = f"persona:{SUBJECT_PERSONA}"
    ordered = [subject_key] if subject_key in keys else []
    for key in keys:
        if key not in ordered:
            ordered.append(key)
    return {key: number for number, key in enumerate(ordered, start=1)}


def plan_template(template: str, spans: Sequence[Mapping[str, Any]],
                  kept_pii: Sequence[Mapping[str, Any]], *,
                  subject: int | None = SUBJECT_PERSONA,
                  source: str | None = None,
                  language: str | None = None,
                  corpus: str | None = None) -> tuple[str, list[Slot], Counter]:
    """Fill every placeholder that is not the subject's with its template value.

    Returns the filled text, the subject slots left to render from a profile
    (placeholders of a mapped type plus eligible kept AGE/SEX/IP values), and
    counts of what was filled: third-party PII of a mapped type
    (``third_party_mapped``) and unmapped placeholder types (``unmapped_<TYPE>``).

    ``subject=None`` reads the document as one person's: every mapped
    placeholder becomes a slot, whichever persona the annotation named.

    ``language`` is the code the template row carries. It selects the birth-cue
    vocabulary a ``DATE`` is read against (:func:`birth_cue`); without one every
    language's stems are tried at once. With ``corpus``, the row's source, it is
    also what the ``field_date_of_birth_<corpus>_<lang>`` and
    ``unmapped_DATE_<corpus>_<lang>`` tallies are keyed on. Both are needed to
    read them: the two corpora annotate dates for entirely different reasons --
    15% of OpenPII's English dates are birth dates against 0.3% of Privasis',
    whose records are mostly appointment and admission dates -- so one rate over
    both says nothing about whether the cue fired.

    ``source`` names the corpus and turns on the per-persona reading: every
    mapped placeholder still becomes a slot, but each carries the person it
    belongs to (:func:`persona_key`, :func:`persona_numbers`), and an
    annotation that belongs to nobody is filled and counted
    (``unattributed_kept``). It implies ``subject=None``.
    """
    counts: Counter = Counter()
    per_persona = source is not None
    if per_persona:
        subject = None
    items: list[tuple[int, int, str, str, str, str | None]] = []
    ordered = sorted((dict(span) for span in spans), key=lambda s: (s["start"], s["end"]))
    if per_persona:
        for span in ordered:
            span[PERSONA_KEY_FIELD] = persona_key(span, source)
    tag = "_".join(part for part in (corpus, language or ALL_LANGUAGES) if part)
    for span in ordered:
        field = mapped_field(span, template, language)
        if field is not None and _is_subject(span["persona"], subject):
            # A Privasis ADDRESS annotation that is really a bare place name
            # (`address_subpart_is_city`); counted so the build says how many
            # `<5 Manitowish Street> Hospital` renders it stopped producing.
            if field == "city" and span["type"] == "ADDRESS":
                counts["address_subpart_as_city"] += 1
            if field == "date_of_birth" and span["type"] == "DATE":
                counts[f"field_date_of_birth_{tag}"] += 1
            items.append((span["start"], span["end"], "slot", field,
                          str(span.get("value") or ""), span.get(PERSONA_KEY_FIELD)))
        else:
            items.append((span["start"], span["end"], "fill", span["value"], "", None))
            if field is None:
                counts[f"unmapped_{span['type']}"] += 1
                if span["type"] == "DATE":
                    counts[f"unmapped_DATE_{tag}"] += 1
            else:
                counts["third_party_mapped"] += 1
    for kept in kept_pii:
        field = KEPT_FIELDS.get(kept["label"])
        if not field or not _is_subject(kept["persona"], subject) or not _kept_eligible(field, kept["value"]):
            continue
        key = persona_key(kept, source) if per_persona else None
        if per_persona and key is None:
            # Privasis persona 0 states an age or a sex under no attribute key,
            # so it belongs to nobody the document names: it stays as it is.
            counts["unattributed_kept"] += 1
            continue
        items.append((kept["start"], kept["end"], "slot", field, kept["value"], key))
    items.sort(key=lambda item: (item[0], item[1]))
    numbers = persona_numbers([item[5] for item in items if item[5] is not None])

    parts: list[str] = []
    slots: list[Slot] = []
    cursor = delta = 0
    for start, end, kind, payload, original, key in items:
        if start < cursor or end > len(template):
            raise ValueError("Template annotations overlap or fall outside the text")
        parts.append(template[cursor:start])
        if kind == "fill":
            parts.append(payload)
            delta += len(payload) - (end - start)
        else:
            persona = SUBJECT_PERSONA if key is None else numbers[key]
            slots.append(Slot(start + delta, end + delta, payload, original, persona))
            parts.append(template[start:end])
        cursor = end
    parts.append(template[cursor:])
    return "".join(parts), slots, counts


def fill_slots(text: str, slots: Sequence[Slot],
               fills: Mapping[int, str]) -> tuple[str, list[Slot]]:
    """Splice a value over some slots and return the text and the slots left.

    ``fills`` maps a slot's index to the text that replaces it. The filled
    slots leave the list, the rest keep their order and are re-offset, exactly
    as :func:`plan_template` offsets the slots it keeps past the placeholders
    it fills. This is how a sex annotation becomes plain text on both sides of
    the pair: an edit whose replacement equals its source is not a copy anchor
    (``tests/test_natural_data.py``), so the value has to be in the document
    rather than in a replacement.
    """
    parts: list[str] = []
    kept: list[Slot] = []
    cursor = delta = 0
    for index, slot in enumerate(slots):
        if slot.start < cursor:
            raise ValueError("Slots overlap or are out of order")
        parts.append(text[cursor:slot.start])
        fill = fills.get(index)
        if fill is None:
            kept.append(Slot(slot.start + delta, slot.end + delta, slot.pii_type,
                             slot.original, slot.persona))
            parts.append(text[slot.start:slot.end])
        else:
            parts.append(fill)
            delta += len(fill) - (slot.end - slot.start)
        cursor = slot.end
    parts.append(text[cursor:])
    return "".join(parts), kept


# --------------------------------------------------------------------------
# Profile pool access (workers)
# --------------------------------------------------------------------------


class ProfilePool:
    """Uniform draws from one split of the materialized pool and its generated rows.

    ``generated`` subsets (``AnglophoneProfiles``) are read like the
    materialized ones -- a row count and a row per ordinal -- and are split
    train/validation the same way, so a document never renders from a profile
    the other split also renders from. A draw is uniform over every row of
    every subset, so a generated subset's size is its share of the pool.
    """

    def __init__(self, paths: Mapping[str, Path], *, validation_size: int, split_seed: int,
                 generated: Mapping[str, Any] | None = None):
        self._rows: dict[str, Any] = {subset: ArrowRows(path)
                                      for subset, path in sorted(paths.items())}
        self._rows.update(sorted((generated or {}).items()))
        self._ordinals: dict[str, dict[str, Any]] = {split: {} for split in SPLITS}
        for subset, rows in self._rows.items():
            held_out = validation_flags(len(rows), validation_size, split_seed)
            self._ordinals["validation"][subset] = held_out.nonzero()[0]
            self._ordinals["train"][subset] = (~held_out).nonzero()[0]
        self._normalizers = {subset: render_row_normalizer(subset)[1] for subset in self._rows}
        # Address draws and the ones the parser could not cut, per subset. A
        # worker drains this into its chunk's statistics (`_render_chunk`), so
        # the build can refuse a source whose addresses stopped having the
        # shape `split_address` reads without walking the pool twice.
        self.counts: Counter = Counter()

    def row(self, subset: str, ordinal: int) -> tuple[str, dict[str, Any]]:
        row = self._rows[subset][int(ordinal)]
        normalize = self._normalizers[subset]
        if normalize is not None:
            row = normalize(row)
        return f"{subset}:{row[IDENTITY_COLUMN]}", row

    def split_size(self, split: str) -> int:
        """How many profiles the split holds over every subset."""
        return sum(len(ordinals) for ordinals in self._ordinals[split].values())

    def nth(self, split: str, index: int) -> tuple[str, dict[str, Any]]:
        """The ``index``-th profile of the split, subsets in name order.

        Enumerating ``range(split_size(split))`` visits every profile of the
        split exactly once, which is what a caller drawing *without*
        replacement needs and :meth:`sample` cannot give.
        """
        remaining = int(index)
        if remaining < 0:
            raise IndexError(index)
        for subset, ordinals in self._ordinals[split].items():
            if remaining < len(ordinals):
                return self.row(subset, ordinals[remaining])
            remaining -= len(ordinals)
        raise IndexError(f"index {int(index)} outside the {self.split_size(split)} {split} profiles")

    def sample(self, rng: random.Random, split: str, required: Sequence[str], *,
               exclude: str | Collection[str] | None = None,
               match: Callable[[Mapping[str, Any]], bool] | None = None,
               attempts: int = 1000) -> tuple[str, dict[str, Any]]:
        """Draw a profile stating every required field, distinct from ``exclude``.

        ``exclude`` is one identity or a collection of them (a document that
        pairs several people keeps every profile it has already drawn out of
        the next draw). ``match`` is an extra condition on the row itself,
        which a caller needs when the condition is not "states this field":
        the sex classes are an open set, so "same class as this source" cannot
        be written as a required field or a value to match.
        """
        excluded = frozenset(
            () if exclude is None else ((exclude,) if isinstance(exclude, str) else exclude)
        )
        subsets = list(self._ordinals[split])
        sizes = [len(self._ordinals[split][subset]) for subset in subsets]
        total = sum(sizes)
        for _ in range(attempts):
            draw = rng.randrange(total)
            for subset, size in zip(subsets, sizes, strict=True):
                if draw < size:
                    break
                draw -= size
            identity, row = self.row(subset, self._ordinals[split][subset][draw])
            if identity in excluded:
                continue
            if any(row.get(field) in (None, "") for field in required):
                continue
            # Every address slot -- a bare street, a building number, and every
            # `ADDRESS_SHAPES` layout -- is rendered from the parts cut out of
            # `address`, so a row whose address will not cut is not usable
            # wherever one is required, and is redrawn rather than rendered
            # whole (`pool.UnparseableAddress`).
            if "address" in required:
                self.counts[f"address_draws_{subset}"] += 1
                try:
                    parse_address(row)
                except UnparseableAddress:
                    self.counts[f"unparseable_address_{subset}"] += 1
                    continue
            if match is not None and not match(row):
                continue
            return identity, row
        constraint = f" matching {getattr(match, 'description', 'the caller')}" if match is not None else ""
        raise RuntimeError(
            f"No {split} profile with {sorted(required)}{constraint} in {attempts} draws"
        )


def materialize_pool(source_root: Path, subsets: Sequence[str], destination: Path,
                     keys: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Copy each subset's parquet into one memory-mappable Arrow stream.

    Random row access is what the pairing needs and what parquet cannot give;
    an IPC file is shared read-only by every worker through the page cache.
    """
    columns = [IDENTITY_COLUMN, *keys]
    materialized = {}
    for subset in subsets:
        shards = subset_shards(source_root, subset)
        require_source_columns(shards, columns)
        table = pq.read_table([str(path) for path in shards], columns=columns)
        path = destination / f"{subset}.arrow"
        with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
        materialized[subset] = {
            "path": path,
            "record_count": table.num_rows,
            "shards": [source_identity(shard, include_hash=True) for shard in shards],
        }
    return materialized


# --------------------------------------------------------------------------
# One pair of profiles per person (the per-persona build)
# --------------------------------------------------------------------------

# Target draws per persona before the document is given up. A draw is rejected
# only when it repeats a value the source already states, which is rare enough
# that exhausting this means a persona whose every slot is a near-constant.
MAX_TARGET_REDRAWS = 64


@dataclass(frozen=True)
class PersonaPair:
    """The two profiles one person in a document is rendered from, and the values.

    ``source_values`` and ``target_values`` are parallel to the slots the pair
    was drawn for: the source's, and the target's already written in the
    source's format wherever that was exact.
    """

    persona: int
    source_identity: str
    source: Mapping[str, Any]
    target_identity: str
    target: Mapping[str, Any]
    shapes: tuple[str | None, ...]
    source_values: tuple[str, ...]
    target_values: tuple[str, ...]
    redraws: int
    counts: Counter


def persona_order(slots: Sequence[Slot]) -> list[int]:
    """The personas a plan names, the subject first and the rest ascending."""
    personas = sorted({slot.persona for slot in slots})
    if SUBJECT_PERSONA in personas:
        personas.remove(SUBJECT_PERSONA)
        personas.insert(0, SUBJECT_PERSONA)
    return personas


def persona_sex(slots: Sequence[Slot]) -> tuple[str | None, int]:
    """The sex class a document states for these slots, and conflicting restatements.

    The first annotation wins: OpenPII writes both ``SEX: F`` and ``GENDER:
    Non-binary`` for one person in 372 of the 1,229 documents that state a sex
    at all, and there is no third reading that satisfies both. Both spans are
    still filled with the drawn profile's own value, so the document stays
    internally consistent whichever was chosen.
    """
    classes = [sex_class(slot.original) for slot in slots if slot.pii_type == "sex"]
    if not classes:
        return None, 0
    return classes[0], sum(other != classes[0] for other in classes[1:])


def render_persona_values(slots: Sequence[Slot], shapes: Sequence[str | None],
                          source_identity: str, source: Mapping[str, Any],
                          target_identity: str, target: Mapping[str, Any]
                          ) -> tuple[list[str], list[str], Counter]:
    """Render one persona's slots from both profiles, moving formats across.

    The target's value is written in the source value's format wherever the two
    are compatible (:func:`src.edit_regen.data.formats.transfer_format`); where
    they are not, the target keeps its own and the fallback is counted, so the
    manifest says how much of the format supervision is real.
    """
    source_origin = value_origin(source_identity, source)
    target_origin = value_origin(target_identity, target)
    counts: Counter = Counter()
    source_values: list[str] = []
    target_values: list[str] = []
    for slot, shape in zip(slots, shapes, strict=True):
        source_value = slot_value(source, slot, shape)
        target_value, transferred = transfer_format(
            slot.pii_type, source_value, slot_value(target, slot, shape),
            source_origin=source_origin, target_origin=target_origin,
        )
        if slot.pii_type in FORMAT_TRANSFER_FIELDS:
            counts["format_transfer_spans"] += 1
            counts[f"format_transfer_{slot.pii_type}_"
                   f"{'kept' if transferred else 'fallback'}"] += 1
        source_values.append(source_value)
        target_values.append(target_value)
    return source_values, target_values, counts


def shared_slot_values(source_values: Sequence[str], target_values: Sequence[str],
                       slots: Sequence[Slot]) -> list[str]:
    """The slots whose target value is its source value, as their types.

    A replacement that reproduces its source rewards copying, which is the one
    thing the replacement head must not learn; the warmup cache redraws on the
    same rule (``replacement_warmup.shared_values``).
    """
    return [slot.pii_type for slot, source_value, target_value
            in zip(slots, source_values, target_values, strict=True)
            if source_value == target_value]


def sample_persona_pair(pool: ProfilePool, rng: random.Random, split: str,
                        slots: Sequence[Slot], *, persona: int, sex: str | None,
                        exclude: Collection[str], shape_seed: str,
                        max_target_redraws: int = MAX_TARGET_REDRAWS) -> PersonaPair | None:
    """Draw one person's source and target profiles, or ``None`` if none fits.

    The source matches the sex the document states for this person, when it
    states one; the target matches the source's own class whatever that is, so
    a surrogate never contradicts the pronouns and titles left standing around
    it. Both are distinct from every profile the document has already drawn,
    and the target is redrawn while it repeats any of the source's values.

    The address layouts are drawn from their own stream, re-seeded identically
    for every candidate target, so how many times a target was redrawn cannot
    change how the addresses are laid out. A rejected target is not excluded
    from the next draw: over a pool of millions it would never come back
    anyway, and excluding it would turn "this person's values are all
    near-constant" into "the pool ran out", which is a different failure.
    """
    required = sorted({field for slot in slots for field in required_fields(slot.pii_type)}
                      | {"sex"})
    source_match = None if sex is None else (lambda row: sex_class(row["sex"]) == sex)
    source_identity, source = pool.sample(rng, split, required,
                                          exclude=exclude, match=source_match)
    source_sex = sex_class(source["sex"])
    excluded = {*exclude, source_identity}
    for redraws in range(max_target_redraws):
        target_identity, target = pool.sample(
            rng, split, required, exclude=excluded,
            match=lambda row: sex_class(row["sex"]) == source_sex,
        )
        shapes = tuple(address_shapes(random.Random(shape_seed), slots, source, target))
        source_values, target_values, counts = render_persona_values(
            slots, shapes, source_identity, source, target_identity, target
        )
        if not shared_slot_values(source_values, target_values, slots):
            counts[f"sex_class_{source_sex}"] += 1
            if sex is not None:
                counts["sex_constrained_personas"] += 1
            return PersonaPair(persona, source_identity, source, target_identity, target,
                               shapes, tuple(source_values), tuple(target_values),
                               redraws, counts)
    return None


# --------------------------------------------------------------------------
# Worker side
# --------------------------------------------------------------------------

_WORKER: dict[str, Any] = {}


def _init_worker(config: Mapping[str, Any]) -> None:
    from src.edit_regen.models.regen import RegenTokenizer

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    qwen = RegenTokenizer.from_pretrained(QWEN_REPOSITORY, revision=QWEN_REVISION, use_fast=True)
    encoder = None if config["text_profile"] else AutoTokenizer.from_pretrained(
        MODERNBERT_REPOSITORY, revision=MODERNBERT_REVISION, use_fast=True, padding_side="right"
    )
    anglophone = int(config["anglophone_profiles"])
    pool = ProfilePool(
        {subset: Path(path) for subset, path in config["pool_paths"].items()},
        validation_size=int(config["validation_size"]),
        split_seed=int(config["split_seed"]),
        generated={ANGLOPHONE_SUBSET: AnglophoneProfiles(
            anglophone, seed=int(config["anglophone_seed"]))} if anglophone else None,
    )
    _WORKER.update(qwen=qwen, encoder=encoder, pool=pool, keys=tuple(config["keys"]),
                   seed=int(config["seed"]), validation_percent=int(config["validation_percent"]),
                   upsample_factor=int(config["upsample_factor"]),
                   renders_per_document=int(config["renders_per_document"]),
                   max_document_tokens=int(config["max_document_tokens"]),
                   single_persona=bool(config["single_persona"]),
                   text_profile=bool(config["text_profile"]),
                   per_persona=bool(config["per_persona"]),
                   max_target_redraws=int(config["max_target_redraws"]),
                   subject=None if (config["ignore_personas"] or config["per_persona"])
                   else SUBJECT_PERSONA)


def render_ids(document_id: str, renders: int) -> Iterator[str]:
    """Document ids for one template's renders: the id, then ``<id>#<k>``.

    The first render keeps the bare id, so its profile draws and address
    shapes are the ones a single-render build made. Every id is distinct, and
    :func:`document_split` is read from the bare id so the renders of one
    template land in one split.
    """
    yield document_id
    for replica in range(1, renders):
        yield f"{document_id}#{replica}"


def document_split(document_id: str, validation_percent: int) -> str:
    digest = hashlib.sha256(document_id.encode("utf-8")).hexdigest()
    return "validation" if int(digest, 16) % 100 < validation_percent else "train"


def text_profile_arrow_schema() -> pa.Schema:
    """The natural row layout with the profile inside the sequence.

    ``labels`` is signed so ``-100`` can mark the profile, ``encoder_input_ids``
    is gone (the profile is in ``input_ids``) and ``profile_length`` records
    where the document starts. ``edit_spans`` and ``pii_positions`` stay in
    document coordinates: the model resolves them against the columns after
    the profile's EOS, and the gate evaluators measure their padding offset
    from the label masks, which exclude the profile.
    """
    fields = []
    for field in natural_arrow_schema():
        if field.name == "labels":
            fields.append(pa.field("labels", pa.list_(pa.int32())))
        elif field.name == "encoder_input_ids":
            fields.append(pa.field("profile_length", pa.uint32()))
        else:
            fields.append(field)
    return pa.schema(fields)


def _with_span_persona(schema: pa.Schema) -> pa.Schema:
    """The same row layout with ``char_spans`` carrying the person each span is.

    The column is the audit trail of the per-persona build: it is what says
    that two names in one document were two different people, which no other
    generation of this cache records. The collator passes ``char_spans``
    through untouched, so the extra field costs the model nothing.
    """
    fields = []
    for field in schema:
        if field.name == "char_spans":
            struct = field.type.value_type
            fields.append(pa.field("char_spans", pa.list_(pa.struct([
                *struct, pa.field("persona", pa.uint16()),
            ]))))
        else:
            fields.append(field)
    return pa.schema(fields)


def per_persona_arrow_schema() -> pa.Schema:
    return _with_span_persona(natural_arrow_schema())


def per_persona_text_profile_arrow_schema() -> pa.Schema:
    return _with_span_persona(text_profile_arrow_schema())


def qwen_profiles_ids(profiles: Sequence[Mapping[str, Any]], qwen, keys, *,
                      grammar=None) -> list[int]:
    """Qwen ids of every profile, one per line, closed by a single EOS.

    A document with several people carries several target profiles, the
    subject's first. One EOS closes the whole prefix, because that is what the
    model splits the row on (``TextProfileConditionedQwen3RegenLM.document_mask``
    cuts at the row's *first* EOS); the profiles are separated by
    :data:`PROFILE_PREFIX_SEPARATOR`, which costs one token and no special id.
    """
    if qwen.eos_token_id is None:
        raise RuntimeError("The Qwen tokenizer must define an EOS token")
    if not profiles:
        raise ValueError("a text-profile row needs at least one profile")
    text = PROFILE_PREFIX_SEPARATOR.join(
        render_profile(profile, keys, grammar=grammar)[0] for profile in profiles
    )
    ids = [int(value) for value in qwen(text, add_special_tokens=False)["input_ids"]]
    return [*ids, int(qwen.eos_token_id)]


def qwen_profile_ids(profile: Mapping[str, Any], qwen, keys, *, grammar=None) -> list[int]:
    """Qwen ids of ``profile`` rendered over ``keys`` in that order, closed by EOS.

    Built exactly as the 10M pool cache builds its ``input_ids``, so a pool row
    can stand in for this prefix when a benchmark is conditioned at evaluation.
    """
    return qwen_profiles_ids([profile], qwen, keys, grammar=grammar)


def encoder_profile_ids(profile: Mapping[str, Any], encoder, keys, *, grammar=None) -> list[int]:
    """ModernBERT ids of ``profile`` rendered over ``keys`` in that order.

    ``grammar`` defaults to the grammar of the schema owning ``keys``; a caller
    rendering a subset or permutation of a schema's keys must name it, since
    the lookup is by exact key tuple.
    """
    text, _ = render_profile(profile, keys, grammar=grammar)
    ids = [int(value) for value in encoder(text, add_special_tokens=True)["input_ids"]]
    if ids[0] != encoder.cls_token_id or ids[-1] != encoder.sep_token_id:
        raise RuntimeError("ModernBERT native special-token framing changed")
    return ids


@dataclass(frozen=True)
class PreparedDocument:
    """One document's profiles and the replacements they render, ready to tokenize.

    ``slots`` is parallel to ``replacements`` and to the ``char_spans``
    tokenization returns, so the person a span belongs to survives into the row.
    """

    text: str
    slots: tuple[Slot, ...]
    replacements: tuple[Replacement, ...]
    source_identity: str
    target_identity: str
    target_profile: Mapping[str, Any]
    target_profiles: tuple[Mapping[str, Any], ...]
    shapes: tuple[str | None, ...]
    personas: int
    counts: Counter


def _shape_counts(slots: Sequence[Slot], shapes: Sequence[str | None]) -> Counter:
    counts: Counter = Counter()
    groups = address_groups(slots)
    counts["address_slots"] += sum(group is not None for group in groups)
    counts["address_values"] += len({group for group in groups if group is not None})
    for shape in shapes:
        # The weights are nominal: a shape naming a field either profile
        # leaves unstated is never drawn, so only the build knows the mix.
        if shape is not None:
            counts[f"address_shape_{ADDRESS_SHAPE_INDEX[shape]}"] += 1
    return counts


def prepare_one_person(text: str, slots: Sequence[Slot], *, pool: ProfilePool,
                       rng: random.Random, split: str, shape_seed: str
                       ) -> tuple[PreparedDocument | None, Counter]:
    """The historical pairing: one source and one target profile per document."""
    required = sorted({field for slot in slots for field in required_fields(slot.pii_type)})
    try:
        source_identity, source_profile = pool.sample(rng, split, required)
        target_identity, target_profile = pool.sample(rng, split, required,
                                                      exclude=source_identity)
    except RuntimeError:
        return None, Counter({"skipped_no_profile_with_required_fields": 1})
    # Drawn from its own stream so the address layouts cannot shift which
    # profiles a document is paired with.
    shapes = tuple(address_shapes(random.Random(shape_seed), slots,
                                  source_profile, target_profile))
    replacements = tuple(
        Replacement(slot.start, slot.end, slot.pii_type,
                    slot_value(source_profile, slot, shape),
                    slot_value(target_profile, slot, shape))
        for slot, shape in zip(slots, shapes, strict=True)
    )
    counts = _shape_counts(slots, shapes)
    counts[f"source_profiles_{source_identity.split(':', 1)[0]}"] += 1
    counts[f"target_profiles_{target_identity.split(':', 1)[0]}"] += 1
    return PreparedDocument(
        text, tuple(slots), replacements, source_identity, target_identity,
        target_profile, (target_profile,), shapes, 1, counts,
    ), Counter()


def prepare_personas(text: str, slots: Sequence[Slot], *, pool: ProfilePool,
                     rng: random.Random, split: str, shape_seed: str,
                     max_target_redraws: int = MAX_TARGET_REDRAWS
                     ) -> tuple[PreparedDocument | None, Counter]:
    """Draw every person in the document their own pair and render their slots.

    The people are the ones :func:`plan_template` found, the subject first.
    Each draws from the profiles the document has not used yet, so two people
    are never the same person; each matches the sex the document states for
    them; and each person's sex annotations become plain text taken from their
    own source profile, identical on both sides, which makes them copy anchors
    instead of edits that rewrite a pronoun's antecedent.
    """
    counts: Counter = Counter()
    pairs: dict[int, tuple[PersonaPair, list[int]]] = {}
    drawn: set[str] = set()
    order = persona_order(slots)
    for persona in order:
        indexed = [(index, slot) for index, slot in enumerate(slots) if slot.persona == persona]
        sex, conflicts = persona_sex([slot for _, slot in indexed])
        counts["sex_conflicts"] += conflicts
        replaced = [(index, slot) for index, slot in indexed if slot.pii_type != "sex"]
        try:
            pair = sample_persona_pair(
                pool, rng, split, [slot for _, slot in replaced], persona=persona, sex=sex,
                exclude=drawn, shape_seed=f"{shape_seed}:{persona}",
                max_target_redraws=max_target_redraws,
            )
        except RuntimeError:
            return None, Counter({"skipped_no_profile_with_required_fields": 1})
        if pair is None:
            return None, Counter({"skipped_no_distinct_target": 1})
        drawn.update((pair.source_identity, pair.target_identity))
        counts.update(pair.counts)
        counts["target_redraws"] += pair.redraws
        counts["personas"] += 1
        counts[f"source_profiles_{pair.source_identity.split(':', 1)[0]}"] += 1
        counts[f"target_profiles_{pair.target_identity.split(':', 1)[0]}"] += 1
        pairs[persona] = (pair, [index for index, _ in replaced])
        # Counted per person: two people's addresses are never one address,
        # however alike the annotated values look.
        counts.update(_shape_counts([slot for _, slot in replaced], pair.shapes))

    fills = {index: slot_value(pairs[slot.persona][0].source, slot)
             for index, slot in enumerate(slots) if slot.pii_type == "sex"}
    counts["sex_fills"] += len(fills)
    filled_text, kept_slots = fill_slots(text, slots, fills)
    source_values: dict[int, str] = {}
    target_values: dict[int, str] = {}
    shape_by_index: dict[int, str | None] = {}
    for pair, indices in pairs.values():
        for index, source_value, target_value, shape in zip(
            indices, pair.source_values, pair.target_values, pair.shapes, strict=True
        ):
            source_values[index] = source_value
            target_values[index] = target_value
            shape_by_index[index] = shape
    kept_indices = [index for index in range(len(slots)) if index not in fills]
    shapes = tuple(shape_by_index[index] for index in kept_indices)
    replacements = tuple(
        Replacement(slot.start, slot.end, slot.pii_type,
                    source_values[index], target_values[index])
        for index, slot in zip(kept_indices, kept_slots, strict=True)
    )
    if len(pairs) > 1:
        counts["multi_persona_documents"] += 1
    subject, _ = pairs[order[0]]
    return PreparedDocument(
        filled_text, tuple(kept_slots), replacements, subject.source_identity,
        subject.target_identity, subject.target,
        tuple(pairs[persona][0].target for persona in order), shapes, len(pairs), counts,
    ), Counter()


def _render_chunk(payload: tuple[int, list[dict[str, Any]]]):
    """Pair, render, tokenize one chunk; return records per split and counts."""
    chunk_index, rows = payload
    qwen, encoder, pool, keys = (_WORKER[k] for k in ("qwen", "encoder", "pool", "keys"))
    records: dict[str, list[dict]] = {split: [] for split in SPLITS}
    counts: Counter = Counter()
    maxima: dict[str, dict[str, int]] = {split: {} for split in SPLITS}

    def bump(split: str, key: str, value: int) -> None:
        if value > maxima[split].get(key, 0):
            maxima[split][key] = value

    for row in rows:
        if _WORKER["single_persona"] and annotates_other_personas(row):
            counts["skipped_other_persona_pii"] += 1
            continue
        template_id = f"{row['source']}:{row['row_idx']}:{row['source_id']}"
        split = document_split(template_id, _WORKER["validation_percent"])
        per_persona = _WORKER["per_persona"]
        try:
            text, slots, plan_counts = plan_template(
                row["template"], row["spans"], row["kept_pii"], subject=_WORKER["subject"],
                source=row["source"] if per_persona else None,
                language=row["language"], corpus=row["source"],
            )
        except ValueError:
            counts["skipped_overlapping_annotations"] += 1
            continue
        counts.update(plan_counts)
        if not slots and not plan_counts["third_party_mapped"]:
            counts["skipped_no_mapped_pii"] += 1
            continue
        # The plan is the template's, so it is read once however many renders
        # draw profiles against it.
        for document_id in render_ids(template_id, _WORKER["renders_per_document"]):
            rng = random.Random(f"{_WORKER['seed']}:{document_id}")
            shape_seed = f"{_WORKER['seed']}:{document_id}:address"
            if per_persona:
                prepared, prepare_counts = prepare_personas(
                    text, slots, pool=pool, rng=rng, split=split, shape_seed=shape_seed,
                    max_target_redraws=_WORKER["max_target_redraws"],
                )
            else:
                prepared, prepare_counts = prepare_one_person(
                    text, slots, pool=pool, rng=rng, split=split, shape_seed=shape_seed,
                )
            counts.update(prepare_counts)
            if prepared is None:
                continue
            source_text, target_text, char_spans = render_replacements(prepared.text,
                                                                       prepared.replacements)
            try:
                pair = tokenize_pair(source_text, target_text, char_spans, qwen)
            except (ValueError, AssertionError):
                counts["skipped_token_alignment"] += 1
                continue
            edits = pair["edit_spans"]
            # The text-conditioned row carries every persona's target profile
            # before the document, so the position cap counts both.
            profile_ids = (qwen_profiles_ids(prepared.target_profiles, qwen, keys)
                           if _WORKER["text_profile"] else [])
            document_tokens = len(profile_ids) + len(pair["input_ids"])
            if _WORKER["max_document_tokens"] and document_tokens > _WORKER["max_document_tokens"]:
                counts["skipped_document_too_long"] += 1
                continue
            required_factor = max((required_upsample_factor(edit) for edit in edits), default=0)
            if required_factor > _WORKER["upsample_factor"]:
                counts["skipped_replacement_too_long"] += 1
                continue
            record = {
                "source_index": int(row["_source_index"]), "document_id": document_id,
                "input_profile_id": prepared.source_identity,
                "label_profile_id": prepared.target_identity,
                "length": pair["length"], "input_ids": pair["input_ids"], "labels": pair["labels"],
                "target_input_ids": pair["target_input_ids"],
                "pii_positions": list(pair["pii_positions"].items()),
                "edit_spans": edits, "char_spans": pair["char_spans"],
                "source_text": source_text, "target_text": target_text,
            }
            if per_persona:
                # `render_replacements` records one span per replacement, in the
                # order it rendered them, which is the slot order.
                record["char_spans"] = [
                    {**span, "persona": int(slot.persona)}
                    for span, slot in zip(pair["char_spans"], prepared.slots, strict=True)
                ]
            if _WORKER["text_profile"]:
                # -100 is the ignore index: the profile is context, never a gate
                # target. Spans and positions keep their document coordinates.
                record.update(
                    input_ids=[*profile_ids, *pair["input_ids"]],
                    labels=[-100] * len(profile_ids) + pair["labels"],
                    length=len(profile_ids) + pair["length"],
                    profile_length=len(profile_ids),
                )
            else:
                record["encoder_input_ids"] = encoder_profile_ids(prepared.target_profile,
                                                                  encoder, keys)
            records[split].append(record)
            prefix = f"{split}/"
            for key, value in prepared.counts.items():
                counts[prefix + key] += value
            bump(split, "max_personas", prepared.personas)
            counts[prefix + "documents"] += 1
            if profile_ids:
                counts[prefix + "profile_tokens"] += len(profile_ids)
                bump(split, "max_profile_tokens", len(profile_ids))
            counts[prefix + f"documents_{row['source']}"] += 1
            counts[prefix + f"documents_language_{row['language']}"] += 1
            counts[prefix + "source_tokens"] += len(pair["input_ids"])
            counts[prefix + "target_tokens"] += len(pair["target_input_ids"])
            counts[prefix + "edit_spans"] += len(edits)
            counts[prefix + "third_party_mapped_spans"] += plan_counts["third_party_mapped"]
            if len(pair["input_ids"]) != len(pair["target_input_ids"]):
                counts[prefix + "unequal_document_token_lengths"] += 1
            if not edits:
                counts[prefix + "copy_only_documents"] += 1
            for edit in edits:
                counts[prefix + f"field_{edit['pii_type']}"] += 1
                if len(edit["target_ids"]) != edit["source_end"] - edit["source_start"]:
                    counts[prefix + "unequal_edit_token_lengths"] += 1
            bump(split, "max_required_upsample_factor", required_factor)
            bump(split, "max_edit_spans", len(edits))
            bump(split, "max_source_tokens", len(pair["input_ids"]))
            bump(split, "max_target_tokens", len(pair["target_input_ids"]))
            bump(split, "max_document_tokens", document_tokens)
    # Per-subset address draws and parse failures, accumulated over every draw
    # this chunk made (`ProfilePool.sample`).
    counts.update(pool.counts)
    pool.counts.clear()
    return chunk_index, records, counts, maxima


# --------------------------------------------------------------------------
# Parent side
# --------------------------------------------------------------------------


def template_shards(templates_root: Path, source: str) -> list[Path]:
    shards = sorted((templates_root / source / "parquet").glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No parquet shards under {templates_root / source / 'parquet'}")
    return shards


def _iter_template_chunks(shards_by_source: Mapping[str, Sequence[Path]], *, language: str,
                          chunk_size: int, limit: int | None) -> Iterator[tuple[int, list[dict]]]:
    """Yield chunks of leak-free templates of one language in stable source order.

    ``language`` is the code the shards write (``en``), or :data:`ALL_LANGUAGES`
    to keep every language they carry.

    ``_source_index`` is the row's ordinal over every source's shards before
    filtering, so it identifies the upstream row whatever the filter.
    """
    chunk_index = source_index = 0
    pending: list[dict] = []
    for source, shards in shards_by_source.items():
        taken = 0
        for path in shards:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=chunk_size, columns=list(TEMPLATE_COLUMNS)):
                mask = pc.invert(batch["possible_leak"])
                if language != ALL_LANGUAGES:
                    mask = pc.and_(pc.equal(batch["language"], language), mask)
                offsets = np.flatnonzero(mask.to_numpy(zero_copy_only=False))
                for row, offset in zip(batch.filter(mask).to_pylist(), offsets, strict=True):
                    if limit is not None and taken >= limit:
                        break
                    row["source"] = source
                    row["_source_index"] = source_index + int(offset)
                    pending.append(row)
                    taken += 1
                source_index += batch.num_rows
                while len(pending) >= chunk_size:
                    yield chunk_index, pending[:chunk_size]
                    pending = pending[chunk_size:]
                    chunk_index += 1
                if limit is not None and taken >= limit:
                    break
            if limit is not None and taken >= limit:
                break
    if pending:
        yield chunk_index, pending


def profile_cache_manifests(profile_cache: Path | None, subsets: Sequence[str], *,
                             validation_size: int, split_seed: int,
                             record_counts: Mapping[str, int]) -> dict[str, Any]:
    """Record, and check against, the paired 10M cache the profiles are split like."""
    recorded: dict[str, Any] = {}
    if profile_cache is None:
        return recorded
    for subset in subsets:
        path = profile_cache / subset / CACHE_MANIFEST_FILENAME
        if not path.is_file():
            continue
        manifest = read_json(path, description=str(path))
        expected = {"validation_size": validation_size, "split_seed": split_seed}
        actual = {key: manifest.get(key) for key in expected}
        if actual != expected or manifest.get("source", {}).get("record_count") != record_counts[subset]:
            raise ValueError(
                f"{path} splits the pool with {actual} over "
                f"{manifest.get('source', {}).get('record_count')} rows; this build uses "
                f"{expected} over {record_counts[subset]}. The two would not share "
                "a validation split."
            )
        recorded[subset] = source_identity(path, include_hash=True)
    return recorded


def build_template_profile_cache(
    *,
    cache_path: str | Path,
    templates_root: str | Path = DEFAULT_TEMPLATES_ROOT,
    sources: Sequence[str] = DEFAULT_TEMPLATE_SOURCES,
    language: str = DEFAULT_LANGUAGE,
    profile_root: str | Path = DEFAULT_SOURCE_ROOT,
    subsets: Sequence[str] = DEFAULT_SUBSETS,
    profile_cache: str | Path | None = DEFAULT_PROFILE_CACHE,
    validation_size: int = DEFAULT_VALIDATION_SIZE,
    split_seed: int = DEFAULT_SPLIT_SEED,
    validation_percent: int = DEFAULT_VALIDATION_PERCENT,
    seed: int = DEFAULT_SEED,
    anglophone_profiles: int = DEFAULT_ANGLOPHONE_PROFILES,
    anglophone_seed: int = DEFAULT_ANGLOPHONE_SEED,
    workers: int = 16,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    renders_per_document: int = DEFAULT_RENDERS_PER_DOCUMENT,
    upsample_factor: int = DEFAULT_UPSAMPLE_FACTOR,
    max_document_tokens: int = DEFAULT_MAX_DOCUMENT_TOKENS,
    single_persona: bool = False,
    ignore_personas: bool = False,
    per_persona: bool = False,
    text_profile: bool = False,
    max_target_redraws: int = MAX_TARGET_REDRAWS,
    limit_per_source: int | None = None,
    force: bool = False,
    build_command: str = "bash bash_scripts/regen/precompute_template_profiles.bash",
) -> dict[str, Any]:
    """Build the template-profile cache and publish it atomically.

    ``text_profile`` writes the text-conditioned generation: the target profile
    in Qwen tokens, closed by EOS, before each document in ``input_ids``, with
    no ModernBERT column (see :func:`text_profile_arrow_schema`).

    ``per_persona`` writes the per-persona generation: one pair of profiles per
    person in the document, sexes matched, formats transferred, and the person
    recorded on every ``char_spans`` entry (see
    :func:`per_persona_arrow_schema`). It is exclusive with the other two
    persona policies, and under it a text-profile row carries every persona's
    target profile.
    """
    from src.edit_regen.models.regen import RegenTokenizer

    if not sources or not subsets:
        raise ValueError("at least one template source and one profile subset are required")
    policies = [name for name, chosen in (("single_persona", single_persona),
                                          ("ignore_personas", ignore_personas),
                                          ("per_persona", per_persona)) if chosen]
    if len(policies) > 1:
        raise ValueError(f"persona policies are exclusive; got {policies}")
    if isinstance(max_target_redraws, bool) or int(max_target_redraws) < 1:
        raise ValueError("max_target_redraws must be a positive integer")
    if not 0 <= int(validation_percent) < 100:
        raise ValueError("validation_percent must be in [0, 100)")
    if int(chunk_size) <= 0:
        raise ValueError("chunk_size must be positive")
    if isinstance(upsample_factor, bool) or int(upsample_factor) < 1:
        raise ValueError("upsample_factor must be a positive integer")
    if isinstance(renders_per_document, bool) or int(renders_per_document) < 1:
        raise ValueError("renders_per_document must be a positive integer")
    if int(max_document_tokens) < 0:
        raise ValueError("max_document_tokens must be non-negative (0 disables the cap)")
    if int(anglophone_profiles) < 0:
        raise ValueError("anglophone_profiles must be non-negative (0 draws none)")
    templates_root = Path(templates_root).resolve()
    profile_root = Path(profile_root).resolve()
    destination = Path(cache_path).resolve()
    schema = TEN_M_PROFILE_SCHEMA
    workers = max(1, int(workers))

    qwen = RegenTokenizer.from_pretrained(QWEN_REPOSITORY, revision=QWEN_REVISION, use_fast=True)
    encoder = None if text_profile else AutoTokenizer.from_pretrained(
        MODERNBERT_REPOSITORY, revision=MODERNBERT_REVISION, use_fast=True, padding_side="right"
    )
    shards_by_source = {source: template_shards(templates_root, source) for source in sources}
    arrow_schema, algorithm = {
        (False, False): (natural_arrow_schema, TEMPLATE_ALGORITHM),
        (False, True): (text_profile_arrow_schema, TEXT_PROFILE_TEMPLATE_ALGORITHM),
        (True, False): (per_persona_arrow_schema, PER_PERSONA_TEMPLATE_ALGORITHM),
        (True, True): (per_persona_text_profile_arrow_schema,
                       PER_PERSONA_TEXT_PROFILE_TEMPLATE_ALGORITHM),
    }[(bool(per_persona), bool(text_profile))]
    arrow_schema = arrow_schema()
    started = time.monotonic()

    with atomic_cache_directory(destination, force=force) as staging, \
            tempfile.TemporaryDirectory(prefix=".pool-", dir=destination.parent) as pool_dir:
        print("Materializing the profile pool for random access ...", flush=True)
        pool = materialize_pool(profile_root, subsets, Path(pool_dir), schema.keys)
        cache_manifests = profile_cache_manifests(
            None if profile_cache is None else Path(profile_cache), subsets,
            validation_size=int(validation_size), split_seed=int(split_seed),
            record_counts={subset: entry["record_count"] for subset, entry in pool.items()},
        )
        worker_config = {
            "pool_paths": {subset: str(entry["path"]) for subset, entry in pool.items()},
            "keys": list(schema.keys), "validation_size": int(validation_size),
            "split_seed": int(split_seed), "seed": int(seed),
            "validation_percent": int(validation_percent),
            "renders_per_document": int(renders_per_document),
            "upsample_factor": int(upsample_factor),
            "max_document_tokens": int(max_document_tokens),
            "single_persona": bool(single_persona),
            "ignore_personas": bool(ignore_personas),
            "per_persona": bool(per_persona),
            "max_target_redraws": int(max_target_redraws),
            "text_profile": bool(text_profile),
            "anglophone_profiles": int(anglophone_profiles),
            "anglophone_seed": int(anglophone_seed),
        }
        counts: Counter = Counter()
        maxima: dict[str, dict[str, int]] = {split: {} for split in SPLITS}
        written = {split: 0 for split in SPLITS}
        sinks = {split: pa.OSFile(str(staging / f"{split}.arrow"), "wb") for split in SPLITS}
        writers = {split: pa.ipc.new_stream(sinks[split], arrow_schema) for split in SPLITS}
        bar = tqdm(desc="rendering templates", unit="doc", unit_scale=True, smoothing=0.05,
                   mininterval=2.0, dynamic_ncols=True, file=sys.stderr)

        def consume(results) -> None:
            expected_chunk = 0
            for chunk_index, records, chunk_counts, chunk_maxima in results:
                if chunk_index != expected_chunk:
                    raise RuntimeError(f"Results out of order: expected chunk {expected_chunk}, got {chunk_index}")
                expected_chunk += 1
                counts.update(chunk_counts)
                for split in SPLITS:
                    for key, value in chunk_maxima[split].items():
                        maxima[split][key] = max(maxima[split].get(key, 0), value)
                    if records[split]:
                        writers[split].write_batch(pa.RecordBatch.from_pylist(records[split], schema=arrow_schema))
                        written[split] += len(records[split])
                bar.update(sum(len(records[split]) for split in SPLITS)
                           + sum(value for key, value in chunk_counts.items() if key.startswith("skipped_")))

        chunks = _iter_template_chunks(shards_by_source, language=language,
                                       chunk_size=int(chunk_size), limit=limit_per_source)
        try:
            with bar:
                if workers == 1:
                    _init_worker(worker_config)
                    consume(map(_render_chunk, chunks))
                else:
                    process_pool = get_context("spawn").Pool(
                        processes=workers, initializer=_init_worker, initargs=(worker_config,)
                    )
                    try:
                        consume(bounded_imap(process_pool, _render_chunk, chunks, window=workers * 2))
                    except BaseException:
                        process_pool.terminate()
                        raise
                    else:
                        process_pool.close()
                    finally:
                        process_pool.join()
        finally:
            for split in SPLITS:
                writers[split].close()
                sinks[split].close()

        for split in SPLITS:
            if len(ArrowRows(staging / f"{split}.arrow")) != written[split]:
                raise RuntimeError(f"{split}: Arrow row count changed after reopening")

        statistics = {
            split: {
                **{key[len(split) + 1:]: int(value) for key, value in sorted(counts.items())
                   if key.startswith(f"{split}/")},
                **maxima[split],
            }
            for split in SPLITS
        }
        # The draws are made per document, not per split, so they are reported
        # once for the build rather than under either split.
        address_parse = {
            subset: {
                "draws": int(counts[f"address_draws_{subset}"]),
                "unparseable": int(counts[f"unparseable_address_{subset}"]),
            }
            for subset in sorted(
                key[len("address_draws_"):] for key in counts if key.startswith("address_draws_")
            )
        }
        refused = {
            subset: entry["unparseable"] / entry["draws"]
            for subset, entry in address_parse.items()
            if entry["draws"] and entry["unparseable"] / entry["draws"]
            > MAX_UNPARSEABLE_ADDRESS_SHARE
        }
        if refused:
            raise RuntimeError(
                "The pool's addresses no longer have the shape `split_address` reads: "
                + "; ".join(f"{subset} {share:.3%} unparseable" for subset, share in
                            sorted(refused.items()))
                + f" (at most {MAX_UNPARSEABLE_ADDRESS_SHARE:.1%} allowed). Every street, "
                "building number and address shape is rendered from those parts, so this "
                "would silently drop the rows it cannot cut."
            )
        manifest = {
            "complete": True,
            "schema_version": NATURAL_SCHEMA_VERSION,
            "algorithm": algorithm,
            "build_command": build_command,
            "split_counts": dict(written),
            "seed": int(seed),
            "qwen_repository": QWEN_REPOSITORY,
            "qwen_revision": QWEN_REVISION,
            "qwen_tokenizer_fingerprint": tokenizer_fingerprint(qwen),
            **(
                {
                    "profile_tokenizer": "qwen",
                    "profile_separator_id": int(qwen.eos_token_id),
                    "input_layout": (
                        (
                            "every persona's target profile, the subject's first, joined by "
                            f"{PROFILE_PREFIX_SEPARATOR!r}, then one EOS, then the document "
                            "and its EOS"
                            if per_persona else
                            "profile EOS document EOS"
                        )
                        + "; labels -100 over the profile and its "
                        "EOS; edit_spans and pii_positions in document coordinates"
                    ),
                }
                if text_profile else {
                    "encoder_repository": MODERNBERT_REPOSITORY,
                    "encoder_revision": MODERNBERT_REVISION,
                    "encoder_tokenizer_fingerprint": tokenizer_fingerprint(encoder),
                }
            ),
            "profile_schema": schema.name,
            "profile_keys": list(schema.keys),
            "profile_serialization": schema.serialization,
            "templates": {
                "root": str(templates_root),
                "language": language,
                "possible_leak": False,
                "subject_persona": None if (ignore_personas or per_persona) else SUBJECT_PERSONA,
                "span_fields": SPAN_FIELDS,
                "kept_fields": KEPT_FIELDS,
                "address_shapes": [{"shape": shape, "weight": weight}
                                   for shape, weight in ADDRESS_SHAPES],
                "address_shape_policy": (
                    "one shape per annotated address per document (annotations whose "
                    "values normalize equal, or contain one another, share it), drawn "
                    "from the shapes both profiles state every field of"
                ),
                "composed_fields": {key: list(value) for key, value in COMPOSED_FIELDS.items()},
                "renders_per_document": int(renders_per_document),
                "single_persona": bool(single_persona),
                "ignore_personas": bool(ignore_personas),
                "per_persona": bool(per_persona),
                "text_profile": bool(text_profile),
                **({
                    "persona_policy": {
                        "rule": (
                            "one source and one target profile per person in the document, "
                            "every identity distinct within the document; OpenPII personas "
                            "are the upstream numbering and Privasis persona 1 is the "
                            "subject, while Privasis persona 0 is split by the attribute "
                            "key each annotation carries: a key with a role prefix is that "
                            "role's person (therapist_name, therapist_email -> "
                            "role:therapist) and a key that names only an attribute falls "
                            "back to the value itself (value:<value>)"
                        ),
                        "catchall_labels": sorted(PRIVASIS_CATCHALL_LABELS),
                        "span_persona": (
                            "char_spans.persona numbers the people of one document, the "
                            "subject at 1 and the rest by first appearance"
                        ),
                        "limitations": (
                            "a list-valued Privasis key (children, attendees) maps several "
                            "people to one role; a persona-0 kept AGE/SEX/IP item carries no "
                            "attribute key and stays verbatim (filled.unattributed_kept); "
                            "an email_regex match belonging to an organisation still receives "
                            "a person's email"
                        ),
                    },
                    "sex_policy": {
                        "classes": [SEX_MALE, SEX_FEMALE, SEX_OTHER],
                        "surface_forms": dict(sorted(SEX_CLASSES.items())),
                        "source": (
                            "matches the class the document states for that person, when it "
                            "states one (statistics.sex_constrained_personas)"
                        ),
                        "target": "always matches the source profile's own class",
                        "fills": (
                            "a SEX/GENDER annotation is filled with the source profile's "
                            "value on both sides (statistics.sex_fills), so it is a copy "
                            "anchor and never an edit"
                        ),
                        "conflicts": (
                            "a person annotated with two different classes takes the first "
                            "(statistics.sex_conflicts)"
                        ),
                    },
                    "format_transfer": {
                        "fields": list(FORMAT_TRANSFER_FIELDS),
                        "policy": (
                            "the target value is written in the source value's format when "
                            "their alphanumeric streams agree class for class, and a date is "
                            "re-rendered in the source's order, separators and month spelling; "
                            "otherwise the target keeps its own format "
                            "(statistics.format_transfer_<field>_kept|fallback)"
                        ),
                        "date_orders": {template: list(orders)
                                        for template, orders in DATE_ORDERS.items()},
                        "slashed_date_orders": {subset: list(orders) for subset, orders
                                                in SLASHED_DATE_ORDERS.items()},
                        "day_first_anglophone_regions": sorted(DAY_FIRST_ANGLOPHONE_REGIONS),
                    },
                    "max_target_redraws": int(max_target_redraws),
                } if per_persona else {}),
                "birth_cue": {
                    "stems": {language: list(stems)
                              for language, stems in sorted(BIRTH_CUE_STEMS.items())},
                    "universal_stems": list(BIRTH_CUE_UNIVERSAL_STEMS),
                    "substring_languages": sorted(BIRTH_CUE_SUBSTRING_LANGUAGES),
                    "window": BIRTH_CUE_WINDOW,
                    "trailing_window": BIRTH_CUE_TRAILING_WINDOW,
                    "policy": (
                        "a DATE placeholder becomes date_of_birth when a stem of the "
                        "row's own language (plus DOB/D.O.B everywhere) occurs in the "
                        f"{BIRTH_CUE_WINDOW} code points before it on its line, the "
                        f"{BIRTH_CUE_TRAILING_WINDOW} after it on its line, or -- only "
                        "where nothing but whitespace or markup precedes it on its line "
                        "-- on the line above; a row whose language is not in the table "
                        "is read with every language's stems at once "
                        "(statistics.field_date_of_birth_<lang>, unmapped_DATE_<lang>)"
                    ),
                },
                "address_parts": {
                    "derived_fields": {field: list(sources)
                                       for field, sources in DERIVED_FIELDS.items()},
                    "street_line_orders": dict(sorted(STREET_LINE_ORDERS.items())),
                    "policy": (
                        "ADDRESS_STREET renders the bare street and ADDRESS_BUILDINGNUM "
                        "the number, both cut out of the row's `address` "
                        "(profiles.pool.split_address); a street whose upstream original "
                        "already carried a digit renders the region-joined street line "
                        "instead, so the document keeps the shape its author gave it; a "
                        "secondary unit is dropped from both parts and shown only through "
                        "a composed full_address; a row whose address will not cut is "
                        "redrawn (statistics.unparseable_address_<subset> against "
                        "address_draws_<subset>)"
                    ),
                    "address_subpart_as_city": (
                        "an ADDRESS annotation of at most "
                        f"{ADDRESS_SUBPART_WORDS} words with no digit is a bare place "
                        "name and is planned as a city slot "
                        "(statistics.address_subpart_as_city)"
                    ),
                },
                "limit_per_source": limit_per_source,
                "shards": {source: [source_identity(path, include_hash=True) for path in shards]
                           for source, shards in shards_by_source.items()},
            },
            "profiles": {
                "root": str(profile_root),
                "validation_size": int(validation_size),
                "split_seed": int(split_seed),
                "subsets": {
                    **{subset: {"record_count": entry["record_count"], "shards": entry["shards"],
                                "row_normalizer": render_row_normalizer(subset)[0]}
                       for subset, entry in pool.items()},
                    **({ANGLOPHONE_SUBSET: anglophone_manifest(
                        AnglophoneProfiles(int(anglophone_profiles), seed=int(anglophone_seed)))}
                       if anglophone_profiles else {}),
                },
                "cache_manifests": cache_manifests,
            },
            "profile_sampling": (
                "uniform draws over every subset of the pool split matching the document's "
                "split, one source and one target per person in the document, conditioned on "
                "the required fields and sex being stated; the source matches the annotated "
                "sex class and the target matches the source's; every identity in a document "
                "is distinct; a target repeating any of its source's rendered values is "
                f"redrawn up to {int(max_target_redraws)} times and the document is dropped "
                "if none differs (skipped.no_distinct_target); no length filtering"
                if per_persona else
                "independent uniform draws over every subset of the pool split matching the "
                "document's split, conditioned only on the required fields being stated; "
                "distinct identities; no length filtering"
            ) + (
                ""
                if int(renders_per_document) == 1 else
                f"; drawn afresh for each of the {int(renders_per_document)} renders of "
                "a template, which share nothing but the document"
            ),
            "upsampling": {
                "factor": int(upsample_factor),
                "max_document_tokens": int(max_document_tokens) or None,
                "policy": (
                    "documents whose replacement in any field needs more than factor "
                    "CTC frames per source token are dropped (skipped.replacement_too_long); "
                    "documents longer than max_document_tokens are dropped "
                    "(skipped.document_too_long)"
                ),
            },
            "document_split": f"sha256(document_id) modulo 100 < {int(validation_percent)} validation",
            "document_id": (
                "<source>:<row_idx>:<source_id>, and <document_id>#<k> for the second "
                "and later renders of a template; the split is read from the bare id"
            ),
            "source_index": "row ordinal over the concatenated source shards before filtering",
            "third_party_policy": (
                "every mapped placeholder is an edit, and each persona the document "
                "distinguishes is replaced by their own surrogate"
                if per_persona else
                "every mapped placeholder is an edit whatever persona it was "
                "annotated to, so the personas share one source and one target profile"
                if ignore_personas else
                "templates annotating any persona but the subject are dropped "
                "(skipped.other_persona_pii)"
                if single_persona else
                "placeholders of personas other than the subject, and of unmapped types, "
                "take their template value in both documents"
            ),
            "skipped": {key[len("skipped_"):]: int(value) for key, value in sorted(counts.items())
                        if key.startswith("skipped_")},
            "filled": {key: int(value) for key, value in sorted(counts.items())
                       if key.startswith(("unmapped_", "third_party_mapped",
                                          "unattributed_kept"))},
            # Decided once per template, before any profile is drawn, so these
            # are counts of upstream annotations rather than of rendered rows
            # and do not multiply with `renders_per_document`.
            "planning": {key: int(value) for key, value in sorted(counts.items())
                         if key.startswith(("address_subpart_as_city",
                                            "field_date_of_birth_"))},
            "statistics": statistics,
            "address_parse": address_parse,
            "upsample_factor": int(upsample_factor),
            "max_required_upsample_factor": max(
                (maxima[split].get("max_required_upsample_factor", 0) for split in SPLITS), default=0
            ),
        }
        (staging / CACHE_MANIFEST_FILENAME).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    total = sum(written.values())
    elapsed = time.monotonic() - started
    print(
        f"{total:,} rows ({written['train']:,} train / {written['validation']:,} validation), "
        f"{sum(manifest['skipped'].values()):,} templates skipped, in {elapsed / 60:.1f} min "
        f"-> {destination}",
        flush=True,
    )
    return manifest


class CachedTemplateProfileDataset(CachedNaturalProfileDataset):
    """The natural reader over a template-built cache, of either generation."""

    algorithm = TEMPLATE_ALGORITHM
    readable_algorithms = TEMPLATE_ALGORITHMS

    def __init__(self, *args, precompute_command: str = "bash bash_scripts/regen/precompute_template_profiles.bash", **kwargs):
        self.precompute_command = precompute_command
        super().__init__(*args, **kwargs)

    def _fail(self, message):
        raise RuntimeError(
            f"Template profile cache at {self.cache_path}: {message}. Build it with:\n  {self.precompute_command}"
        )


class CachedTextProfileTemplateDataset(CachedTemplateProfileDataset):
    """The reader over a text-conditioned template cache: the profile is in the row.

    Only the text-conditioned ReGen reads these rows correctly, and it reads no
    other cache: the model and this reader both declare ``profile_prefix`` and
    the data bundle refuses a mismatch.
    """

    algorithm = TEXT_PROFILE_TEMPLATE_ALGORITHM
    readable_algorithms = TEXT_PROFILE_TEMPLATE_ALGORITHMS
    arrow_schema = staticmethod(text_profile_arrow_schema)
    profile_prefix = True

    def __getitem__(self, index):
        row = self._rows[self._index.resolve(index)]
        return {**row, "user_id": row["input_profile_id"], "label_user_id": row["label_profile_id"],
                "pii_positions": normalize_pii_positions(row["pii_positions"])}


class CachedPerPersonaTemplateDataset(CachedTemplateProfileDataset):
    """The reader over a per-persona cache: every span says whose it is.

    Its rows differ from the v4 generation's by the ``persona`` field on every
    ``char_spans`` entry, so the two readers refuse each other's caches and a
    run cannot silently train the per-persona documents as if they were one
    person's.
    """

    algorithm = PER_PERSONA_TEMPLATE_ALGORITHM
    readable_algorithms = PER_PERSONA_TEMPLATE_ALGORITHMS
    arrow_schema = staticmethod(per_persona_arrow_schema)


class CachedPerPersonaTextProfileTemplateDataset(CachedTextProfileTemplateDataset):
    """The per-persona cache with every persona's target profile in the row."""

    algorithm = PER_PERSONA_TEXT_PROFILE_TEMPLATE_ALGORITHM
    readable_algorithms = PER_PERSONA_TEXT_PROFILE_TEMPLATE_ALGORITHMS
    arrow_schema = staticmethod(per_persona_text_profile_arrow_schema)


__all__ = [
    "ADDRESS_SHAPES",
    "ADDRESS_SHAPE_FIELDS",
    "ADDRESS_SHAPE_SOURCE_FIELDS",
    "ADDRESS_SUBPART_WORDS",
    "ALL_LANGUAGES",
    "BIRTH_CUE",
    "BIRTH_CUE_ALL",
    "BIRTH_CUE_STEMS",
    "BIRTH_CUE_SUBSTRING_LANGUAGES",
    "BIRTH_CUE_TRAILING_WINDOW",
    "BIRTH_CUE_UNIVERSAL_STEMS",
    "BIRTH_CUE_WINDOW",
    "COMPOSED_FIELDS",
    "DERIVED_FIELDS",
    "DEFAULT_RENDERS_PER_DOCUMENT",
    "DEFAULT_TEMPLATES_ROOT",
    "DEFAULT_TEMPLATE_SOURCES",
    "KEPT_FIELDS",
    "KEPT_TYPES",
    "MAX_TARGET_REDRAWS",
    "PER_PERSONA_TEMPLATE_ALGORITHM",
    "PER_PERSONA_TEMPLATE_ALGORITHMS",
    "PER_PERSONA_TEXT_PROFILE_TEMPLATE_ALGORITHM",
    "PER_PERSONA_TEXT_PROFILE_TEMPLATE_ALGORITHMS",
    "PRIVASIS_CATCHALL_LABELS",
    "PROFILE_PREFIX_SEPARATOR",
    "SEX_CLASSES",
    "SEX_FEMALE",
    "SEX_MALE",
    "SEX_OTHER",
    "SPAN_FIELDS",
    "SUBJECT_PERSONA",
    "TEMPLATE_ALGORITHM",
    "TEMPLATE_ALGORITHMS",
    "TEXT_PROFILE_TEMPLATE_ALGORITHM",
    "TEXT_PROFILE_TEMPLATE_ALGORITHMS",
    "CachedPerPersonaTemplateDataset",
    "CachedPerPersonaTextProfileTemplateDataset",
    "CachedTemplateProfileDataset",
    "CachedTextProfileTemplateDataset",
    "PersonaPair",
    "PreparedDocument",
    "ProfilePool",
    "Slot",
    "address_part",
    "address_subpart_is_city",
    "annotates_other_personas",
    "birth_cue",
    "build_template_profile_cache",
    "has_birth_cue",
    "document_split",
    "encoder_profile_ids",
    "fill_slots",
    "materialize_pool",
    "per_persona_arrow_schema",
    "per_persona_text_profile_arrow_schema",
    "persona_key",
    "persona_numbers",
    "persona_order",
    "persona_sex",
    "prepare_one_person",
    "prepare_personas",
    "qwen_profile_ids",
    "qwen_profiles_ids",
    "render_ids",
    "render_persona_values",
    "sample_persona_pair",
    "sex_class",
    "shared_slot_values",
    "text_profile_arrow_schema",
    "profile_cache_manifests",
    "plan_template",
    "address_groups",
    "address_shape",
    "address_shapes",
    "required_fields",
    "slot_value",
]
