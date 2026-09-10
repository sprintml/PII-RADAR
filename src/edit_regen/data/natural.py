"""Variable-length profile edits in real documents, with auditable alignment.

The source-side labels supervise detection only. ``edit_spans`` carry the true,
independently tokenized replacement sequence and may have any target length.
No profile pair is accepted/rejected on the basis of token length.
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
NATURAL_ALGORITHM = "natural-profile-independent-spans-v1"


@dataclass(frozen=True)
class Replacement:
    start: int
    end: int
    pii_type: str
    source_value: str
    target_value: str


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
        pa.field("target_input_ids", uints), pa.field("encoder_input_ids", uints),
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
    requires_variable_length_objective = True
    # The manifest algorithm a cache must declare. Caches that share this row
    # layout but were built differently (src.edit_regen.data.templates) subclass
    # and override it, so a foreign cache is still refused at load time.
    algorithm = NATURAL_ALGORITHM

    def __init__(self, args=None, *, cache_path, tokenizer=None, qwen_tokenizer=None,
                 encoder_tokenizer=None, split="train", num_samples=None, **kwargs):
        del args
        self.cache_path = Path(cache_path)
        self.manifest = read_cache_manifest(self.cache_path, fail=self._fail)
        expected = dict(complete=True, schema_version=NATURAL_SCHEMA_VERSION, algorithm=self.algorithm)
        tokenizer = qwen_tokenizer if qwen_tokenizer is not None else tokenizer
        if tokenizer is not None:
            expected["qwen_tokenizer_fingerprint"] = tokenizer_fingerprint(tokenizer)
        if encoder_tokenizer is not None:
            expected["encoder_tokenizer_fingerprint"] = tokenizer_fingerprint(encoder_tokenizer)
        require_manifest_values(self.manifest, expected, fail=self._fail)
        self._rows = ArrowRows(self.cache_path / f"{split}.arrow")
        if len(self._rows) != self.manifest["split_counts"][split]:
            self._fail("Incorrect record count")
        if not self._rows._table.schema.equals(natural_arrow_schema()):
            self._fail("Incorrect Arrow schema")
        self._index = DatasetIndex.create(len(self._rows), num_samples=num_samples, n_duplicates=kwargs.get("n_duplicates"))
        self.sequence_lengths = self._index.repeat(self._rows.column_values("length", self._index.base_length))

    def _fail(self, message):
        raise RuntimeError(f"Natural profile cache at {self.cache_path}: {message}")

    def required_canvas_slots(self, objective: str) -> int:
        """Return the widest canvas any cached row needs under ``objective``.

        CTC capacity bounds the target length; CE additionally supervises one
        stop label per span. The bound is a property of the cache, recorded by
        the data audit, so it is read rather than recomputed.
        """
        if objective not in {"ce", "ctc"}:
            raise ValueError(f"Unknown replacement objective: {objective}")
        required = int(self.manifest["max_ctc_required_slots"])
        return required + 1 if objective == "ce" else required

    def validate_canvas_capacity(self, canvas_slots: int, objective: str) -> None:
        """Reject a canvas too narrow for this cache. Never drop or truncate.

        Unequal source/target lengths are the point of this dataset, so a
        capacity shortfall is a configuration error, not a filter criterion.
        """
        required = self.required_canvas_slots(objective)
        if required > int(canvas_slots):
            self._fail(
                f"needs up to {required} {objective} slots; configured "
                f"{int(canvas_slots)}. Increase the canvas capacity; do not "
                "drop unequal-length examples"
            )

    def edit_span_counts(self) -> tuple[int, ...]:
        """Return each sampled row's edit-span count, in dataset order."""
        return self._index.repeat(
            self._rows.list_lengths("edit_spans", self._index.base_length)
        )

    def expanded_sequence_lengths(self, canvas_slots: int) -> tuple[int, ...]:
        """Return each row's second-pass length, for the length-grouped sampler.

        The canvas appends ``canvas_slots`` output slots per edit span, so the
        replacement pass is longer than the source the cache records. Grouping
        on the source length alone would mis-bin the batch that actually runs.
        """
        if int(canvas_slots) <= 0:
            raise ValueError("canvas_slots must be positive")
        return tuple(
            length + int(canvas_slots) * spans
            for length, spans in zip(
                self.sequence_lengths, self.edit_span_counts(), strict=True
            )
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
                "encoder_attention_mask": [1] * len(row["encoder_input_ids"])}
