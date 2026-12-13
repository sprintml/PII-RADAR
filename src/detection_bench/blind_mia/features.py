"""Count features of one blind-MIA cell, built once and sliced per split.

The attackers all work on n-gram counts of the same strings, and the `CountVectorizer` that produces them is by far
the most expensive step of a run (`run_attack` fits every attacker on fifteen splits of one cell). So a cell is
vectorised once, into full-vocabulary matrices of both views, and every fit sees a row slice. Feature selection stays
where sklearn's `max_features` put it, on the training rows: `top_features` reproduces the rule of
`CountVectorizer._limit_features` (the `limit` most frequent n-grams by total count) on the columns present in the
training rows, so the models see the features a per-split vectorizer would have given them, up to tie-breaking at
the cut.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

# Whole-profile attack: one document per profile, treated as just another field.
PROFILE_FIELD = "profile"

# Fallback for any datatype without a tuned entry (benchmark kinds such as URL, DATE or ADDRESS): the mixed
# letters-and-digits setting of the whole-profile attack.
TEXT_FIELD = "text"

VECTORIZER_PARAMS_BY_FIELD: Mapping[str, Mapping[str, object]] = MappingProxyType(
    {
        # Mixed letters and digits: no lowercasing (casing and digit grouping are signal), no word boundaries.
        PROFILE_FIELD: MappingProxyType({"analyzer": "char", "ngram_range": (2, 4), "lowercase": False}),
        TEXT_FIELD: MappingProxyType({"analyzer": "char", "ngram_range": (2, 4), "lowercase": False}),
        "name": MappingProxyType({"analyzer": "char_wb", "ngram_range": (2, 4), "lowercase": True}),
        "email": MappingProxyType({"analyzer": "char", "ngram_range": (2, 4), "lowercase": True}),
        "phone_number": MappingProxyType({"analyzer": "char", "ngram_range": (1, 3), "lowercase": False}),
        "credit_card_number": MappingProxyType({"analyzer": "char", "ngram_range": (1, 4), "lowercase": False}),
        "ip_address": MappingProxyType({"analyzer": "char", "ngram_range": (1, 3), "lowercase": False}),
    }
)
# Word tokens for the token-level typicality: an email splits into local part, domain and TLD, a name into its parts.
TOKEN_PATTERN = r"(?u)\b\w+\b"
TOKEN_VECTORIZER_PARAMS: Mapping[str, object] = MappingProxyType(
    {"analyzer": "word", "token_pattern": TOKEN_PATTERN, "ngram_range": (1, 1), "lowercase": True}
)
MAX_FEATURES = 1000

CHAR_VIEW = "char"
TOKEN_VIEW = "token"
VIEWS = (CHAR_VIEW, TOKEN_VIEW)


def vectorizer_params(field: str) -> Mapping[str, object]:
    """The tuned n-gram setting of a datatype, `TEXT_FIELD`'s for one without an entry."""
    return VECTORIZER_PARAMS_BY_FIELD.get(field, VECTORIZER_PARAMS_BY_FIELD[TEXT_FIELD])


@dataclass(frozen=True)
class CellFeatures:
    """Full-vocabulary count matrices of one cell, one row per value: the field's char n-grams and word tokens."""

    char: sp.csr_matrix
    token: sp.csr_matrix

    def __post_init__(self) -> None:
        if self.char.shape[0] != self.token.shape[0]:
            raise ValueError(f"views disagree on the row count: {self.char.shape[0]} char vs {self.token.shape[0]} token")

    def __len__(self) -> int:
        return int(self.char.shape[0])

    def __getitem__(self, rows: np.ndarray | Sequence[int]) -> CellFeatures:
        return CellFeatures(char=self.char[rows], token=self.token[rows])

    def view(self, name: str) -> sp.csr_matrix:
        if name not in VIEWS:
            raise ValueError(f"unknown feature view {name!r}; expected one of {VIEWS}")
        return getattr(self, name)


def _full_vocabulary_counts(values: Sequence[str], params: Mapping[str, object]) -> sp.csr_matrix:
    """Counts over every n-gram of `values`; a corpus without a single token yields an empty-column matrix."""
    try:
        return sp.csr_matrix(CountVectorizer(**params).fit_transform(values))
    except ValueError as error:
        if "empty vocabulary" not in str(error):
            raise
        return sp.csr_matrix((len(values), 0), dtype=np.int64)


def featurise(values: Sequence[str], field: str) -> CellFeatures:
    """The one vectorisation of a cell: both views over the full vocabulary of `values`."""
    values = list(values)
    return CellFeatures(
        char=_full_vocabulary_counts(values, vectorizer_params(field)),
        token=_full_vocabulary_counts(values, TOKEN_VECTORIZER_PARAMS),
    )


def top_features(counts: sp.spmatrix, limit: int = MAX_FEATURES) -> np.ndarray:
    """Column indices of the `limit` most frequent n-grams present in `counts` (the training rows).

    Same rule as `CountVectorizer(max_features=limit)`: rank by total count, keep everything when fewer than `limit`
    columns occur. Columns absent from these rows are dropped, as a vectorizer fitted on them would never have seen
    those n-grams; keeping them would hand the smoothing an extra pseudo-count per absent column.
    """
    term_frequencies = np.asarray(counts.sum(axis=0)).ravel()
    present = np.flatnonzero(term_frequencies)
    if len(present) <= limit:
        return present
    order = np.argsort(-term_frequencies[present], kind="stable")[:limit]
    return present[order]
