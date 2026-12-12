"""Base dataset primitives for the leakage pipeline.

Ported from ``src/onion_scrub/data/base.py``. ``args`` is any data-arguments
object; the datasets only read ``reference_idx`` / ``num_reference`` from it
(see :class:`~src.edit_regen.leakage.data.text_document.TextDocumentReferenceDataset`),
so the source's MOKA ``DataArguments`` is not needed.
"""

import random
from collections.abc import Sequence
from typing import Any

from torch.utils.data import Dataset


class TaskDataset(Dataset):
    """Lightweight base dataset for text-only samples."""

    def __init__(
        self,
        args: Any,
        metadata_paths: list[str] | None = None,
        num_samples: int | None = None,
        **kwargs,
    ):
        self.samples: list[dict[str, Any]] = []
        self.args = args
        self.metadata_paths = metadata_paths
        self.num_samples = None if num_samples is None else int(num_samples)
        if self.num_samples is not None and self.num_samples < 0:
            raise ValueError("num_samples must be non-negative")
        self.kwargs = kwargs

        self.add_samples()
        self._finalize_samples()

    def add_samples(self):
        raise NotImplementedError

    def _select_records(self, records: Sequence[Any]) -> list[Any]:
        """Select raw records before expensive preprocessing."""
        if self.num_samples is None:
            return list(records)
        sample_count = self.num_samples
        if len(records) <= sample_count:
            return list(records)
        return random.choices(records, k=sample_count)

    def _finalize_samples(self) -> None:
        duplicates = max(1, int(self.kwargs.get("n_duplicates", 1) or 1))
        if duplicates > 1:
            self.samples *= duplicates
        if self.num_samples is not None:
            self.samples = self.samples[: int(self.num_samples)]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int):
        return self.samples[index]
