"""Restrict the profiles PII-RADAR samples its surrogate identity from to a named subset of its training pool.

PII-RADAR draws one profile per document uniformly from ``config.profile_pool_path`` (10.67M rows). For some corpora
only part of that pool fits: the Nemotron stories are English, so their surrogates should be English people with
an e-mail spelled with a plain ``@`` and ``.`` -- the generated ``profiles`` subset holds only continental-European
and Brazilian regions and writes ~80 % of its e-mails obfuscated (``maria35(at)terra[dot]com[dot]br``).

``FilteredProfilePool`` wraps the export's own pool object and draws from an allowed list of its global row indices,
so the conditioning prefix stays exactly the cached token ids the model was trained on. The allowed list is built
once per pool and filter by reading only the value tokens of the fields the filter needs, and cached as ``.npy``.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

import numpy as np
import torch

from ..blind_mia.radar_profiles import ENGLISH_REGIONS
from ..common.paths import OUTPUTS_DIR

logger = logging.getLogger(__name__)

ENGLISH_PLAIN_EMAIL = "english_plain_email"
PROFILE_FILTERS: tuple[str, ...] = (ENGLISH_PLAIN_EMAIL,)
CACHE_DIR_ENV = "RADAR_PROFILE_FILTER_CACHE"
DEFAULT_CACHE_DIR = OUTPUTS_DIR / "radar_pool_filters"
# Field ids in the pool's `profile_field_ids` column: positions in the export's `profile_fields`.
REGION_FIELD = "region"
EMAIL_FIELD = "email"
# `profile_token_roles`: 0 separator, 1 key, 2 value. A value's first token may carry the `:` it follows (`:F`).
VALUE_ROLE = 2
PROFILE_DRAW_ATTEMPTS = 64
POOL_MANIFEST = "manifest.json"

# A plain address: one `@`, no whitespace, brackets or parentheses, and a dotted host.
PLAIN_EMAIL_RE = re.compile(r"[^\s@\[\]()]+@[^\s@\[\]()]+\.[^\s@\[\]().]+")


def is_plain_email(email: str) -> bool:
    """Whether ``email`` is spelled with a literal ``@`` and ``.``, not an ``[at]`` / ``(dot)`` obfuscation."""
    return PLAIN_EMAIL_RE.fullmatch(email.strip()) is not None


def is_english_plain_email(region: str, email: str) -> bool:
    """The `english_plain_email` rule: an English-speaking region and a plain e-mail."""
    return region.strip().upper() in ENGLISH_REGIONS and is_plain_email(email)


class BasePool(Protocol):
    """The part of the export's ``ProfilePool`` this module reads."""

    columns: list[tuple[Any, Any]]
    sizes: list[int]
    total: int

    def row(self, index: int) -> list[int]: ...


class FilteredProfilePool:
    """A drop-in for the export's ``ProfilePool`` that samples only the rows in ``allowed``.

    ``allowed`` holds global row indices of ``base`` (its files concatenated in order). ``sample`` keeps the base
    signature -- ``regenerate(sample_profiles=True)`` calls it unchanged -- and draws with the caller's generator,
    so a run is reproducible for a fixed batch order just as with the unfiltered pool.
    """

    def __init__(self, base: BasePool, allowed: np.ndarray) -> None:
        if len(allowed) == 0:
            raise ValueError("the profile filter allows no pool row")
        if int(allowed.max()) >= base.total or int(allowed.min()) < 0:
            raise ValueError(f"allowed row indices fall outside the pool of {base.total} rows")
        self.base = base
        self.allowed = np.asarray(allowed, dtype=np.int64)
        self.columns = base.columns
        self.sizes = base.sizes
        self.total = len(self.allowed)

    def __len__(self) -> int:
        return self.total

    def row(self, index: int) -> list[int]:
        """Row ``index`` of the filtered pool, i.e. base row ``allowed[index]``."""
        return self.base.row(int(self.allowed[index]))

    def _fields(self, global_index: int) -> set[int]:
        for (_, fields), size in zip(self.base.columns, self.base.sizes):
            if global_index < size:
                return set(fields[global_index].as_py())
            global_index -= size
        raise IndexError(global_index)

    def sample(
        self, n: int, *, required: set[int] = frozenset(), generator: torch.Generator | None = None
    ) -> list[list[int]]:
        """Draw ``n`` allowed profiles uniformly; each states every field id in ``required``."""
        if n <= 0:
            raise ValueError("n must be positive")
        device = generator.device if generator is not None else torch.device("cpu")
        rows: list[list[int]] = []
        for _ in range(n):
            draws = torch.randint(self.total, (PROFILE_DRAW_ATTEMPTS,), generator=generator, device=device)
            for draw in draws.tolist():
                global_index = int(self.allowed[draw])
                if not required or set(required) <= self._fields(global_index):
                    rows.append(self.base.row(global_index))
                    break
            else:
                raise RuntimeError(f"no allowed pool profile stating the required fields in {PROFILE_DRAW_ATTEMPTS} draws")
        return rows


def _flat(column: Any) -> np.ndarray:
    """The list column's child values covered by this batch (a sliced batch shares its parent's buffer)."""
    offsets = column.offsets.to_numpy()
    return column.values.to_numpy()[offsets[0] : offsets[-1]]


def _row_values(batch: Any, field_id: int, token_text: np.ndarray) -> list[str]:
    """Per row of an Arrow record batch, the concatenated text of ``field_id``'s value tokens."""
    offsets = batch.column("input_ids").offsets.to_numpy()
    start = offsets[0]
    flat_ids, roles, fields = (_flat(batch.column(name)) for name in ("input_ids", "profile_token_roles", "profile_field_ids"))
    positions = np.flatnonzero((roles == VALUE_ROLE) & (fields == field_id))
    row_of = np.searchsorted(offsets[1:] - start, positions, side="right")
    values = [""] * len(offsets[:-1])
    if len(positions) == 0:
        return values
    # Each row's value tokens are contiguous, so one run per row: its boundaries are where the row id changes.
    boundaries = np.flatnonzero(np.diff(row_of)) + 1
    starts = np.concatenate(([0], boundaries))
    texts = np.add.reduceat(token_text[flat_ids[positions]], starts)
    for row, text in zip(row_of[starts], texts):
        values[row] = str(text).lstrip(":").strip()
    return values


def _token_table(tokenizer: Any) -> np.ndarray:
    """The decoded text of every token id, for joining a field's tokens without a tokenizer call per row."""
    size = max(len(tokenizer), int(getattr(tokenizer, "vocab_size", 0) or 0))
    return np.array([tokenizer.decode([index]) for index in range(size)], dtype=object)


def compute_allowed(
    pool_root: str,
    subsets: Sequence[str],
    splits: Sequence[str],
    field_names: Sequence[str],
    tokenizer: Any,
    rule: Callable[[str, str], bool],
) -> np.ndarray:
    """Global indices of the pool rows whose region and e-mail satisfy ``rule``, in ``ProfilePool``'s file order.

    The region is decoded through a per-token table (ASCII codes, exact); the e-mail of the rows whose region could
    pass is then decoded with the tokenizer proper, since a byte-level token alone may be half a UTF-8 character.
    """
    import pyarrow as pa

    region_id = list(field_names).index(REGION_FIELD)
    email_id = list(field_names).index(EMAIL_FIELD)
    token_text = _token_table(tokenizer)
    allowed: list[int] = []
    base = 0
    for subset in subsets:
        for split in splits:
            path = f"{pool_root}/{subset}/{split}.arrow"
            reader = pa.ipc.open_stream(pa.memory_map(path, "r"))
            kept = 0
            for batch in reader:
                regions = _row_values(batch, region_id, token_text)
                candidates = [row for row, region in enumerate(regions) if region.upper() in ENGLISH_REGIONS]
                if candidates:
                    emails = _field_texts(batch.take(pa.array(candidates)), email_id, tokenizer)
                    for row, email in zip(candidates, emails):
                        if rule(regions[row], email):
                            allowed.append(base + row)
                            kept += 1
                base += batch.num_rows
            logger.info("profile filter: %s kept %d rows (pool offset now %d)", path, kept, base)
    return np.asarray(allowed, dtype=np.int64)


def _field_texts(batch: Any, field_id: int, tokenizer: Any) -> list[str]:
    """``field_id``'s value per row, decoded with the tokenizer as one sequence."""
    texts = []
    for ids, roles, fields in zip(
        batch.column("input_ids").to_pylist(),
        batch.column("profile_token_roles").to_pylist(),
        batch.column("profile_field_ids").to_pylist(),
    ):
        value = [token for token, role, field in zip(ids, roles, fields) if role == VALUE_ROLE and field == field_id]
        texts.append(tokenizer.decode(value).lstrip(":").strip())
    return texts


RULE_BY_FILTER: Mapping[str, Callable[[str, str], bool]] = MappingProxyType(
    {ENGLISH_PLAIN_EMAIL: is_english_plain_email}
)


def cache_path(pool_root: str, subsets: Sequence[str], splits: Sequence[str], profile_filter: str) -> Path:
    """Where the allowed index of this pool + filter lives; the pool's manifest content keys it."""
    manifest = Path(pool_root) / POOL_MANIFEST
    digest = hashlib.sha256()
    digest.update(manifest.read_bytes() if manifest.exists() else pool_root.encode())
    digest.update("|".join((*subsets, "/", *splits)).encode())
    cache_dir = Path(os.environ.get(CACHE_DIR_ENV) or DEFAULT_CACHE_DIR)
    return cache_dir / f"{profile_filter}.{digest.hexdigest()[:16]}.npy"


def load_allowed(
    pool_root: str,
    subsets: Sequence[str],
    splits: Sequence[str],
    field_names: Sequence[str],
    tokenizer: Any,
    profile_filter: str,
) -> np.ndarray:
    """The cached allowed index, computed and written (atomically) on first use."""
    if profile_filter not in RULE_BY_FILTER:
        raise ValueError(f"profile_filter must be one of {PROFILE_FILTERS}, got {profile_filter!r}")
    path = cache_path(pool_root, subsets, splits, profile_filter)
    if path.exists():
        return np.load(path)
    logger.info("profile filter %s: building %s", profile_filter, path)
    allowed = compute_allowed(pool_root, subsets, splits, field_names, tokenizer, RULE_BY_FILTER[profile_filter])
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f".{os.getpid()}.partial.npy")
    np.save(partial, allowed)
    partial.replace(path)
    return allowed
