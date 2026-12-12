"""The row layout a template cache is written in, and the reader that loads it.

A row is a source and a target document with their aligned, variable-length
edits (:mod:`src.radar.data.natural`) and the profile inside the
sequence: ``[target profile in Qwen tokens, EOS, document, EOS]``, labels
``-100`` over the profile. Only the text-conditioned PII-RADAR
model reads these rows correctly and it reads no other cache -- the model and this
reader both declare ``profile_prefix`` and the data bundle refuses a mismatch.
A task can ask the reader to cut the prefix off (``profile_prefix: false``),
which is how the unconditioned ablation trains on the same documents.

A prefix may hold several target profiles, one per line (the manifest's
``prefix_profiles``; caches written before it carry one). The model reads them
as one prefix all the same, but a model trained on one count is refused a
cache built with another, as it is refused a cache without the prefix.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
from torch.utils.data import Dataset

from ..cache_utils import (
    ArrowRows,
    DatasetIndex,
    read_cache_manifest,
    require_manifest_values,
    tokenizer_fingerprint,
)
from ..contracts import DEFAULT_MIXTURE
from ..natural import pii_spans_from_edits
from ..pii_positions import normalize_pii_positions

# What this package builds, and what it will still load.
#
# `v4` is the mixture before the postal surface forms were widened: numeric
# postcodes, states written short 40% of the time, countries always spelled
# out. Its row layout is this one exactly -- same schema, same prefix, same
# upsample factor -- so it is a corpus that differs only in what its documents
# say, which is the one kind of older generation worth keeping loadable: it is
# the before-picture any claim about the change is measured against. Nothing
# defaults to it. `config/tasks/template_profiles.yaml` names it under its own
# `_v6` tasks, and a run has to ask for them.
#
# Everything earlier stays refused rather than listed -- the encoder-column,
# single-persona, per-persona and subject-only caches, and the text-prefix
# caches built before the drawn date formats and the unpruned profile address.
# Those changed the row contract or the profile itself, so a run that silently
# trained on one would not be comparing two corpora but two experiments.
TEMPLATE_ALGORITHM = "template-profile-text-prefix-v5"
PREVIOUS_TEMPLATE_ALGORITHM = "template-profile-text-prefix-v4"
# The version of the row contract below, which every generation above shares.
TEMPLATE_SCHEMA_VERSION = 1
PRECOMPUTE_COMMAND = "bash bash_scripts/cache/precompute_template_profiles.bash"


def text_profile_arrow_schema() -> pa.Schema:
    """The row layout: a document pair, its edits, and the profile inside the sequence.

    ``labels`` is signed so ``-100`` can mark the profile, and ``profile_length``
    records where the document starts. ``edit_spans`` and ``pii_positions`` stay
    in document coordinates: the model resolves them against the columns after
    the profile's EOS, and the gate evaluators measure their padding offset from
    the label masks, which exclude the profile.

    The field order is the one every cache on disk was written in:
    ``profile_length`` sits where the natural-document layout this one grew out
    of once carried its encoder column, after ``target_input_ids``.
    """
    uints = pa.list_(pa.uint32())
    return pa.schema([
        pa.field("source_index", pa.uint32()), pa.field("document_id", pa.string()),
        pa.field("input_profile_id", pa.string()), pa.field("label_profile_id", pa.string()),
        pa.field("length", pa.uint32()), pa.field("input_ids", uints),
        pa.field("labels", pa.list_(pa.int32())),
        pa.field("target_input_ids", uints),
        pa.field("profile_length", pa.uint32()),
        pa.field("pii_positions", pa.map_(pa.string(), uints)),
        pa.field("edit_spans", pa.list_(pa.struct([
            pa.field("source_start", pa.uint32()), pa.field("source_end", pa.uint32()),
            pa.field("target_ids", uints), pa.field("pii_type", pa.string())]))),
        pa.field("char_spans", pa.list_(pa.struct([
            pa.field("source_start", pa.uint32()), pa.field("source_end", pa.uint32()),
            pa.field("target_start", pa.uint32()), pa.field("target_end", pa.uint32()),
            pa.field("pii_type", pa.string())]))),
        pa.field("source_text", pa.string()), pa.field("target_text", pa.string()),
    ])


class CachedTextProfileTemplateDataset(Dataset):
    """Placeholder templates rendered with 10M profiles, the profile in the row.

    Memory-mapped rows with source-side gate labels and variable-length edits.
    ``profile_prefix=False`` reads the same cache without the prefix: each row
    starts at its document, which is what the unconditioned PII-RADAR model trains on.
    The profile and its EOS are cut at ``profile_length``; nothing else moves,
    since spans and positions are in document coordinates already.
    """

    carries_edit_spans = True
    # Every generation this reader loads; a fresh build writes the first. A
    # cache built differently is refused at load time, while an older
    # generation that changed what the documents say and not the row contract
    # stays trainable beside the current one.
    readable_algorithms = (TEMPLATE_ALGORITHM, PREVIOUS_TEMPLATE_ALGORITHM)

    def __init__(self, args=None, *, cache_path, tokenizer=None, qwen_tokenizer=None,
                 split="train", num_samples=None, even_stride=False,
                 precompute_command: str = PRECOMPUTE_COMMAND, profile_prefix: bool = True,
                 **kwargs):
        self.precompute_command = precompute_command
        self.profile_prefix = bool(profile_prefix)
        self.cache_path = Path(cache_path)
        self.manifest = read_cache_manifest(self.cache_path, fail=self._fail)
        expected = dict(complete=True, schema_version=TEMPLATE_SCHEMA_VERSION)
        tokenizer = qwen_tokenizer if qwen_tokenizer is not None else tokenizer
        if tokenizer is not None:
            expected["qwen_tokenizer_fingerprint"] = tokenizer_fingerprint(tokenizer)
        require_manifest_values(self.manifest, expected, fail=self._fail)
        if self.manifest.get("algorithm") not in self.readable_algorithms:
            self._fail(f"manifest algorithm={self.manifest.get('algorithm')!r}, expected one of "
                       f"{list(self.readable_algorithms)}")
        if "max_required_upsample_factor" not in self.manifest:
            self._fail("manifest predates the upsampling contract; rebuild the cache")
        self._rows = ArrowRows(self.cache_path / f"{split}.arrow")
        if len(self._rows) != self.manifest["split_counts"][split]:
            self._fail("Incorrect record count")
        if not self._rows._table.schema.equals(text_profile_arrow_schema()):
            self._fail("Incorrect Arrow schema")
        # `even_stride` is for a cache whose rows are in source order: a prefix
        # of one would be the first corpus in the first few languages, while a
        # stride holds the whole cache's mixture (src.radar.data.cache_utils).
        self._index = DatasetIndex.create(len(self._rows), num_samples=num_samples,
                                          n_duplicates=kwargs.get("n_duplicates"),
                                          even_stride=bool(even_stride))
        self.sequence_lengths = self._index.repeat(self._rows.column_values("length", self._index.span))
        # A cache predating mixtures is v7's. A run naming another mixture would
        # score its benchmarks under a taxonomy this cache did not train.
        built = self.manifest.get("mixture", DEFAULT_MIXTURE)
        wanted = getattr(args, "mixture", None)
        if wanted is not None and wanted != built:
            self._fail(f"built for mixture {built!r}, but the run names data.mixture={wanted!r}")
        self.prefix_profiles = int(self.manifest.get("prefix_profiles", 1))
        if not self.profile_prefix:
            prefixes = self._index.repeat(
                self._rows.column_values("profile_length", self._index.span))
            self.sequence_lengths = tuple(
                length - prefix for length, prefix in zip(self.sequence_lengths, prefixes,
                                                          strict=True))

    def _fail(self, message):
        raise RuntimeError(
            f"Template profile cache at {self.cache_path}: {message}. "
            f"Build it with:\n  {self.precompute_command}"
        )

    def validate_upsample_factor(self, upsample_factor: int) -> None:
        """Refuse a model with fewer CTC frames than this cache's widest edit needs.

        The bound is a property of the cache, recorded when it was built, so it
        is read rather than recomputed. Nothing is dropped or truncated here:
        the builder already rejected every document beyond its own factor.
        """
        required = int(self.manifest["max_required_upsample_factor"])
        if required > int(upsample_factor):
            self._fail(
                f"needs upsample_factor >= {required}; the model is configured with "
                f"{int(upsample_factor)}. Rebuild the cache at the model's factor or "
                "raise model.architecture.upsample_factor"
            )

    def __len__(self):
        return len(self._index)

    def set_epoch(self, epoch):
        if int(epoch) < 0:
            raise ValueError("epoch must be non-negative")

    def __getitem__(self, index):
        row = self._rows[self._index.resolve(index)]
        if not self.profile_prefix:
            cut = row["profile_length"]
            row = {**row, "input_ids": row["input_ids"][cut:], "labels": row["labels"][cut:],
                   "length": row["length"] - cut, "profile_length": 0}
        return {**row, "user_id": row["input_profile_id"],
                "label_user_id": row["label_profile_id"],
                "pii_positions": normalize_pii_positions(row["pii_positions"]),
                "pii_spans": pii_spans_from_edits(row["edit_spans"])}


__all__ = [
    "PRECOMPUTE_COMMAND",
    "PREVIOUS_TEMPLATE_ALGORITHM",
    "TEMPLATE_ALGORITHM",
    "TEMPLATE_SCHEMA_VERSION",
    "CachedTextProfileTemplateDataset",
    "text_profile_arrow_schema",
]
