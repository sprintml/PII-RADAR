"""Variable-length profile edits in real documents, with auditable alignment.

The source-side labels supervise detection only. ``edit_spans`` carry the true,
independently tokenized replacement sequence. A replacement is decoded from the CTC
frames its own span's token states expand into, a fixed number per token, so a
builder rejects a document whose replacement needs more than
``upsample_factor`` frames per source token (:func:`required_upsample_factor`)
and records the widest factor it kept in the manifest; the reader refuses a
model whose factor is narrower.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
from torch.utils.data import Dataset

from .cache_utils import ArrowRows, DatasetIndex, read_cache_manifest, require_manifest_values, tokenizer_fingerprint
from .pii_positions import normalize_pii_positions

NATURAL_SCHEMA_VERSION = 1
NATURAL_ALGORITHM = "natural-profile-independent-spans-v2"


@dataclass(frozen=True)
class Replacement:
    start: int
    end: int
    pii_type: str
    source_value: str
    target_value: str


def pii_spans_from_edits(edit_spans) -> dict[str, list[list[int]]]:
    """One token span per edit, under each type it carries, in document coordinates.

    What span-level detection scoring (``evaluation.regen.masks``) counts as
    one PII. An edit whose values touched in the source is one span typed
    ``a+b``; it is one PII of each, which is also how ``pii_positions`` lists
    its tokens.
    """
    spans: dict[str, list[list[int]]] = {}
    for edit in edit_spans:
        positions = list(range(int(edit["source_start"]), int(edit["source_end"])))
        for pii_type in str(edit["pii_type"]).split("+"):
            spans.setdefault(pii_type, []).append(positions)
    return spans


def render_replacements(text: str, replacements: Sequence[Replacement]):
    """Render both documents while recording every occurrence, including repeats."""
    source_parts, target_parts, spans = [], [], []
    cursor = source_cursor = target_cursor = 0
    for item in sorted(replacements, key=lambda x: (x.start, x.end)):
        if not cursor <= item.start <= item.end <= len(text):
            raise ValueError("Replacement spans overlap or fall outside the document")
        if not item.source_value or not item.target_value:
            raise ValueError("Both profile values must be nonempty")
        unchanged = text[cursor:item.start]
        source_parts.extend((unchanged, item.source_value))
        target_parts.extend((unchanged, item.target_value))
        source_cursor += len(unchanged)
        target_cursor += len(unchanged)
        spans.append(dict(pii_type=item.pii_type, source_start=source_cursor,
                          source_end=source_cursor + len(item.source_value),
                          target_start=target_cursor, target_end=target_cursor + len(item.target_value)))
        source_cursor += len(item.source_value)
        target_cursor += len(item.target_value)
        cursor = item.end
    source_parts.append(text[cursor:])
    target_parts.append(text[cursor:])
    return "".join(source_parts), "".join(target_parts), spans


def align_token_edits(source_ids, source_offsets, target_ids, target_offsets, char_spans):
    """Find exact copy anchors outside annotated edits in two tokenizations.

    Anchors require identical token ID *and* equivalent character coordinates.
    This handles BPE boundary merges, repeated values and multi-token Unicode
    offsets without a heuristic sequence aligner. Gaps between anchors form
    edits; splicing their target IDs into the source must exactly reconstruct
    the complete target token sequence. Adjacent character edits can merge.
    """
    if len(source_ids) != len(source_offsets) or len(target_ids) != len(target_offsets):
        raise ValueError("IDs and offsets disagree")
    spans = sorted(char_spans, key=lambda s: s["source_start"])
    target_locations = defaultdict(list)
    for index, ((start, end), token) in enumerate(zip(target_offsets, target_ids, strict=True)):
        target_locations[(int(start), int(end), int(token))].append(index)
    anchors = [(-1, -1)]
    previous_target = -1
    for index, ((start, end), token) in enumerate(zip(source_offsets, source_ids, strict=True)):
        if end <= start:
            continue
        if any(start < span["source_end"] and end > span["source_start"] for span in spans):
            continue
        delta = 0
        for span in spans:
            if span["source_end"] <= start:
                delta = span["target_end"] - span["source_end"]
            else:
                break
        locations = target_locations.get((int(start + delta), int(end + delta), int(token)), ())
        match = next((position for position in locations if position > previous_target), None)
        if match is not None:
            anchors.append((index, match))
            previous_target = match
    anchors.append((len(source_ids), len(target_ids)))
    edits, rebuilt = [], []
    pii_positions = defaultdict(list)
    for (left_source, left_target), (right_source, right_target) in zip(anchors, anchors[1:]):
        start, stop = left_source + 1, right_source
        target_start, target_stop = left_target + 1, right_target
        if start != stop or target_start != target_stop:
            if start == stop:
                raise ValueError("Target-only token gap has no source-side edit span")
            char_start, char_stop = source_offsets[start][0], source_offsets[stop - 1][1]
            types = sorted({span["pii_type"] for span in spans
                            if char_start < span["source_end"] and char_stop > span["source_start"]})
            if not types:
                raise ValueError("Unaligned copy tokens outside all annotated PII")
            replacement_ids = list(target_ids[target_start:target_stop])
            if not replacement_ids:
                raise ValueError("Nonempty profile replacement produced no target tokens")
            edits.append(dict(source_start=start, source_end=stop,
                              target_ids=replacement_ids, pii_type="+".join(types)))
            for pii_type in types:
                pii_positions[pii_type].extend(range(start, stop))
            rebuilt.extend(replacement_ids)
        if right_source < len(source_ids):
            rebuilt.append(source_ids[right_source])
    if list(target_ids) != rebuilt:
        raise AssertionError("Token edit splice does not reproduce the exact target document")
    return edits, dict(pii_positions)


def ctc_minimum_length(ids: Sequence[int]) -> int:
    return len(ids) + sum(left == right for left, right in zip(ids, ids[1:]))


def required_upsample_factor(edit: Mapping[str, Any]) -> int:
    """Return the smallest CTC-frames-per-token factor that fits one edit's target."""
    span_length = int(edit["source_end"]) - int(edit["source_start"])
    if span_length <= 0:
        raise ValueError("An edit span must cover at least one source token")
    return -(-ctc_minimum_length(edit["target_ids"]) // span_length)


def tokenize_pair(source_text: str, target_text: str, char_spans, tokenizer) -> dict[str, Any]:
    encoded = tokenizer([source_text, target_text], add_special_tokens=False, return_offsets_mapping=True)
    return tokenized_pair(source_text, target_text, char_spans,
                          encoded["input_ids"][0], encoded["offset_mapping"][0],
                          encoded["input_ids"][1], encoded["offset_mapping"][1], tokenizer)


def tokenized_pair(source_text, target_text, char_spans, source_ids, source_offsets,
                   target_ids, target_offsets, tokenizer):
    edits, positions = align_token_edits(source_ids, source_offsets, target_ids, target_offsets, char_spans)
    labels = [int(tokenizer.copy_token_id)] * (len(source_ids) + 1)
    for edit in edits:
        for position in range(edit["source_start"], edit["source_end"]):
            labels[position] = int(source_ids[position])
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer needs EOS")
    return dict(input_ids=[*source_ids, int(tokenizer.eos_token_id)], labels=labels,
                target_input_ids=[*target_ids, int(tokenizer.eos_token_id)],
                edit_spans=edits, pii_positions=positions, char_spans=char_spans,
                source_text=source_text, target_text=target_text, length=len(labels))


def natural_arrow_schema() -> pa.Schema:
    uints = pa.list_(pa.uint32())
    return pa.schema([
        pa.field("source_index", pa.uint32()), pa.field("document_id", pa.string()),
        pa.field("input_profile_id", pa.string()), pa.field("label_profile_id", pa.string()),
        pa.field("length", pa.uint32()), pa.field("input_ids", uints), pa.field("labels", uints),
        pa.field("target_input_ids", uints),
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


class CachedNaturalProfileDataset(Dataset):
    """Memory-mapped natural documents with source-side gates and variable edits."""
    carries_edit_spans = True
    # `algorithm` is what a fresh build writes; `readable_algorithms` is every
    # generation this reader loads. Caches that share this row layout but were
    # built differently (src.edit_regen.data.templates) subclass and override
    # both, so a foreign cache is still refused at load time -- while an older
    # generation of the same builder, which changed what the documents say and
    # not the row contract, stays trainable beside the current one.
    algorithm = NATURAL_ALGORITHM
    readable_algorithms: tuple[str, ...] = (NATURAL_ALGORITHM,)
    # The row layout a cache must match exactly; a generation that changes it
    # (the text-conditioned templates) subclasses and overrides this too.
    arrow_schema = staticmethod(natural_arrow_schema)

    def __init__(self, args=None, *, cache_path, tokenizer=None, qwen_tokenizer=None,
                 split="train", num_samples=None, even_stride=False, **kwargs):
        del args
        self.cache_path = Path(cache_path)
        self.manifest = read_cache_manifest(self.cache_path, fail=self._fail)
        expected = dict(complete=True, schema_version=NATURAL_SCHEMA_VERSION)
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
        if not self._rows._table.schema.equals(self.arrow_schema()):
            self._fail("Incorrect Arrow schema")
        # `even_stride` is for a cache whose rows are in source order: a prefix
        # of one would be the first corpus in the first few languages, while a
        # stride holds the whole cache's mixture (src.edit_regen.data.cache_utils).
        self._index = DatasetIndex.create(len(self._rows), num_samples=num_samples,
                                          n_duplicates=kwargs.get("n_duplicates"),
                                          even_stride=bool(even_stride))
        self.sequence_lengths = self._index.repeat(self._rows.column_values("length", self._index.span))

    def _fail(self, message):
        raise RuntimeError(f"Natural profile cache at {self.cache_path}: {message}")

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
        return {**row, "user_id": row["input_profile_id"], "label_user_id": row["label_profile_id"],
                "pii_positions": normalize_pii_positions(row["pii_positions"]),
                "pii_spans": pii_spans_from_edits(row["edit_spans"])}
