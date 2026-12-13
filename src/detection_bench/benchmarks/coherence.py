"""Cross-field coherence of a rewriter's surrogates, read from the population files' `(gold, surrogate)` pairs.

Three rates per (benchmark, rewriter), each over the documents or pairs where the question can be asked:

- `consistency`: a gold value regenerated in two or more spans of one document got one surrogate every time
  (share of such repeated values). A person renamed differently mid-document is not one person any more.
- `name_email_link`: among documents where both a name and an e-mail were regenerated, the share whose surrogate
  e-mail carries one of the surrogate names in its local part (`pii_quality.email_patterns.classify_shape`, any
  shape but opaque / foreign name / cross-script). `name_email_link_gold` is the same rate on the gold values of the
  same documents, the reference the rewriter should match.
- `phone_region_kept`: among regenerated phones whose original and surrogate both name a country through their
  `+` prefix (`pii_quality.regions.region_from_phone`), the share where the country is the same.

Rates with an empty denominator are NaN.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd

from ..common.plot_utils import FANCY_NAMES
from ..common.scrubber_names import is_rewrite_scrubber
from ..pii_quality.email_patterns import (
    CROSS_SCRIPT,
    FOREIGN_NAME,
    OPAQUE,
    classify_shape,
)
from ..pii_quality.regions import region_from_phone
from .populations import GENERATED, GOLD_COLUMN, load_populations

NAME_LABEL = "PERSON_NAME"
EMAIL_LABEL = "EMAIL"
PHONE_LABEL = "PHONE"
# E-mail shapes that do not tie the address to the name.
UNLINKED_SHAPES = frozenset({OPAQUE, FOREIGN_NAME, CROSS_SCRIPT})
CONSISTENCY = "consistency"
NAME_EMAIL_LINK = "name_email_link"
NAME_EMAIL_LINK_GOLD = "name_email_link_gold"
PHONE_REGION_KEPT = "phone_region_kept"
RATES = (CONSISTENCY, NAME_EMAIL_LINK, NAME_EMAIL_LINK_GOLD, PHONE_REGION_KEPT)
COHERENCE_COLUMNS = (
    "n_repeated",
    CONSISTENCY,
    "n_name_email_docs",
    NAME_EMAIL_LINK,
    NAME_EMAIL_LINK_GOLD,
    "n_phone_pairs",
    PHONE_REGION_KEPT,
)


def _rate(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else math.nan


def generated_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    """The generated rows with a gold value: `sample_id`, `label`, `gold`, `surrogate`."""
    rows = frame.loc[(frame.population == GENERATED) & frame[GOLD_COLUMN].notna()]
    return pd.DataFrame(
        {
            "sample_id": rows.sample_id.astype(str),
            "label": rows.label.astype(str),
            GOLD_COLUMN: rows[GOLD_COLUMN].astype(str).str.strip(),
            "surrogate": rows.value.astype(str).str.strip(),
        }
    ).reset_index(drop=True)


def consistency_stats(pairs: pd.DataFrame) -> dict[str, float]:
    """`n_repeated` gold values with two or more spans in one document, and the share that got one surrogate."""
    surrogates = pairs.groupby(["sample_id", "label", GOLD_COLUMN])["surrogate"].agg(["size", "nunique"])
    repeated = surrogates.loc[surrogates["size"] >= 2]
    return {"n_repeated": len(repeated), CONSISTENCY: _rate(int((repeated["nunique"] == 1).sum()), len(repeated))}


def is_linked(names: Iterable[str], addresses: Iterable[str]) -> bool:
    """Whether any address carries any of the names in its local part."""
    addresses = list(addresses)
    return any(classify_shape(name, address) not in UNLINKED_SHAPES for name in names for address in addresses)


def name_email_stats(pairs: pd.DataFrame) -> dict[str, float]:
    """Documents with a regenerated name and a regenerated e-mail: the linked share on the surrogate side and, for
    the same documents, on the gold side."""
    contact = pairs.loc[pairs.label.isin((NAME_LABEL, EMAIL_LABEL))]
    n_docs = linked = linked_gold = 0
    for _, document in contact.groupby("sample_id", sort=False):
        names, addresses = document.loc[document.label == NAME_LABEL], document.loc[document.label == EMAIL_LABEL]
        if names.empty or addresses.empty:
            continue
        n_docs += 1
        linked += is_linked(set(names.surrogate), set(addresses.surrogate))
        linked_gold += is_linked(set(names[GOLD_COLUMN]), set(addresses[GOLD_COLUMN]))
    return {
        "n_name_email_docs": n_docs,
        NAME_EMAIL_LINK: _rate(linked, n_docs),
        NAME_EMAIL_LINK_GOLD: _rate(linked_gold, n_docs),
    }


def phone_region_stats(pairs: pd.DataFrame) -> dict[str, float]:
    """Regenerated phones where both numbers name a country: the share that name the same one."""
    phones = pairs.loc[pairs.label == PHONE_LABEL].drop_duplicates(subset=[GOLD_COLUMN, "surrogate"])
    n_pairs = kept = 0
    for gold, surrogate in zip(phones[GOLD_COLUMN], phones.surrogate, strict=True):
        gold_region, surrogate_region = region_from_phone([gold]), region_from_phone([surrogate])
        if gold_region is None or surrogate_region is None:
            continue
        n_pairs += 1
        kept += gold_region == surrogate_region
    return {"n_phone_pairs": n_pairs, PHONE_REGION_KEPT: _rate(kept, n_pairs)}


def coherence_stats(frame: pd.DataFrame) -> dict[str, float]:
    """All `COHERENCE_COLUMNS` of one population frame."""
    pairs = generated_pairs(frame)
    return {**consistency_stats(pairs), **name_email_stats(pairs), **phone_region_stats(pairs)}


def coherence_frame(paths: Iterable[Path], *, fancy_names: Mapping[str, str] = FANCY_NAMES) -> pd.DataFrame:
    """One row per rewriter population file (benchmark, scrubber) with its coherence rates.

    A masker's file has no surrogates and would only add a row of empty denominators; files of scrubbers without
    a display name are skipped too.
    """
    rows = []
    for path in paths:
        frame = load_populations([path])
        if frame.empty:
            continue
        raw_scrubber = frame.scrubber.iloc[0]
        if raw_scrubber not in fancy_names or not is_rewrite_scrubber(raw_scrubber):
            continue
        rows.append(
            {
                "benchmark": frame.benchmark.iloc[0],
                "scrubber": fancy_names[raw_scrubber],
                **coherence_stats(frame),
            }
        )
    return pd.DataFrame(rows, columns=["benchmark", "scrubber", *COHERENCE_COLUMNS])
