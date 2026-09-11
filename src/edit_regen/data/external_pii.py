"""Shared machinery for ReGen evaluation on externally annotated PII corpora.

Privasis-Zero, AI4Privacy and SPY differ only in how a record is located and
parsed. Everything downstream of that — decoder tokenization with offsets,
character-span-to-token alignment, copy/edit label construction and profile
encoding — is identical, and is owned here so the three tasks cannot drift
apart.

A subclass supplies:

``add_samples``
    The :class:`~src.edit_regen.data.base.TaskDataset` hook. It populates
    ``self.samples`` with whatever the subclass wants to index (parsed records,
    or bare row indices for a lazily materialized table) and maintains
    ``skipped_record_count``.

``_resolve_record``
    Turns one ``self.samples`` entry into a :class:`ResolvedRecord`: the text to
    evaluate, the annotated character spans grouped by PII type, and the
    conditioning profile text.

``targeted_fields``
    Which of its annotation labels the editor actually rewrites, and from which
    profile field. Everything else the corpus annotates is PII the editor is
    trained to *copy*, and is scored as such.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from transformers import PreTrainedTokenizer, PreTrainedTokenizerBase

from src.edit_regen.config import DataArguments

from .base import TaskDataset
from .pii_positions import CharacterSpan, token_positions_for_spans


@dataclass(frozen=True)
class ResolvedRecord:
    """One evaluation record, already parsed but not yet tokenized."""

    record_id: str
    text: str
    spans_by_type: Mapping[str, Sequence[CharacterSpan]]
    profile_text: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)


class ExternalPIIEvalDataset(TaskDataset):
    """Token-aligned copy/edit targets from an externally annotated corpus.

    The source and target PII values are intentionally identical: these datasets
    supply detection spans, not token-aligned alternative profiles. They are
    therefore suitable for gate TPR/TNR evaluation, while a conditioned run's
    replacement accuracy over them is only same-value reconstruction.
    """

    # Provenance surfaced into the result JSON by
    # ``evaluate_configured_regen``. A subclass must set
    # ``conditioning_profile_serialization`` explicitly: declaring it here means
    # the caller's ``getattr`` default no longer applies.
    annotation_source: str | None = None
    conditioning_profile_serialization: str | None = None

    # These corpora supply detection spans, so each annotated position's target
    # is its own source token. A missed edit that copies the input still matches
    # the target, which makes replacement accuracy reward copying. The artifact
    # manifest records this so a report cannot quote that number unqualified.
    same_value_targets = True

    # AI4Privacy and SPY guarantee at least one annotated span per retained
    # record, so a record that tokenizes to no PII position is a bug. Privasis
    # validates spans while collecting instead, and keeps empty per-attribute
    # position lists in its ``pii_positions`` mapping.
    require_tokenized_pii = True

    # Annotation label -> the profile field whose value replaces it. A label
    # absent from this map is PII the editor never rewrites: the training
    # templates keep such placeholders verbatim in both renderings, which is
    # copy supervision. Scoring it as a missed edit would penalize the model
    # for doing what it was trained to do, so it is a copy target here too and
    # is reported separately as an off-target edit.
    targeted_fields: Mapping[str, str] = {}

    def __init__(
        self,
        args: DataArguments,
        tokenizer: PreTrainedTokenizer,
        *,
        encoder_tokenizer: PreTrainedTokenizerBase | None = None,
        dataset_name: str,
        revision: str | None,
        canonical_dataset_name: str | None = None,
        pinned_revision: str | None = None,
        cache_dir: str | None = None,
        metadata_paths: list[str] | None = None,
        num_samples: int | None = None,
        **kwargs,
    ) -> None:
        name = type(self).__name__
        if tokenizer is None:
            raise ValueError(f"tokenizer is required for {name}")
        copy_token_id = getattr(tokenizer, "copy_token_id", None)
        if copy_token_id is None:
            raise ValueError(
                f"{name} requires a tokenizer with copy_token_id; load the "
                "tokenizer through RegenTokenizer"
            )
        if not dataset_name:
            raise ValueError(f"dataset_name is required for {name}")
        if (
            canonical_dataset_name is not None
            and dataset_name == canonical_dataset_name
            and revision != pinned_revision
        ):
            raise ValueError(
                f"{canonical_dataset_name} must use revision {pinned_revision}"
            )

        self.tokenizer = tokenizer
        self.encoder_tokenizer = encoder_tokenizer
        self.copy_token_id = int(copy_token_id)
        self.dataset_name = str(dataset_name)
        self.revision = revision
        self.cache_dir = cache_dir
        self.skipped_record_count = 0
        super().__init__(
            args=args,
            metadata_paths=metadata_paths,
            num_samples=num_samples,
            **kwargs,
        )

    def _resolve_record(self, index: int) -> ResolvedRecord:
        raise NotImplementedError

    @classmethod
    def targeted_field(cls, pii_type: str) -> str | None:
        """The profile field a label is rewritten from, or ``None`` if copied."""
        return cls.targeted_fields.get(str(pii_type))

    @property
    def targeted_pii_types(self) -> list[str]:
        """The annotation labels this task scores as edits (artifact provenance)."""
        return sorted(self.targeted_fields)

    def _tokenize(
        self,
        text: str,
        *,
        record_id: str,
    ) -> tuple[list[int], list[tuple[int, int]]]:
        """Tokenize with offsets, then append EOS outside the offset mapping.

        EOS is added after the offsets are read so it can never be selected as a
        PII position, which keeps it a guaranteed copy target.
        """
        name = type(self).__name__
        try:
            tokenized = self.tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
        except (NotImplementedError, TypeError, ValueError) as error:
            raise ValueError(
                f"{name} requires a fast tokenizer that supports "
                "return_offsets_mapping=True"
            ) from error
        offsets = tokenized.get("offset_mapping")
        if offsets is None:
            raise ValueError(
                f"{name} requires a tokenizer that returns offset_mapping when "
                "return_offsets_mapping=True"
            )
        input_ids = [int(value) for value in tokenized["input_ids"]]
        try:
            normalized_offsets = [
                (int(token_start), int(token_end))
                for token_start, token_end in offsets
            ]
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Tokenizer returned invalid offsets for record {record_id!r}"
            ) from error
        if len(input_ids) != len(normalized_offsets):
            raise ValueError(
                f"Tokenizer returned misaligned IDs and offsets for record "
                f"{record_id!r}"
            )
        if self.tokenizer.eos_token_id is not None:
            input_ids.append(int(self.tokenizer.eos_token_id))
        return input_ids, normalized_offsets

    def _encode_profile_text(
        self,
        profile_text: str | None,
        *,
        record_id: str,
    ) -> list[int]:
        if self.encoder_tokenizer is None:
            raise ValueError("encoder_tokenizer is required to encode a profile")
        if not profile_text:
            raise ValueError(f"Record {record_id!r} has an empty conditioning profile")
        tokenized = self.encoder_tokenizer(
            profile_text,
            add_special_tokens=True,
            padding=False,
            truncation=False,
        )
        input_ids = [int(value) for value in tokenized["input_ids"]]
        if not input_ids:
            raise ValueError(
                f"Encoder tokenizer returned no profile tokens for {record_id!r}."
            )
        return input_ids

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self._resolve_record(index)
        input_ids, offsets = self._tokenize(record.text, record_id=record.record_id)
        pii_positions = token_positions_for_spans(offsets, record.spans_by_type)
        edit_positions = {
            position
            for pii_type, positions in pii_positions.items()
            if self.targeted_field(pii_type) is not None
            for position in positions
        }
        # A token an off-target span shares with a targeted one is an edit: the
        # replacement rewrites it, so it cannot also be scored as copied. This
        # keeps every annotated type either wholly inside the edit mask or
        # wholly outside it, which is what the evaluation masks assert.
        pii_positions = {
            pii_type: (
                positions
                if self.targeted_field(pii_type) is not None
                else [p for p in positions if p not in edit_positions]
            )
            for pii_type, positions in pii_positions.items()
        }
        if self.require_tokenized_pii and not edit_positions:
            raise ValueError(
                f"Record {record.record_id!r} has no tokenized targeted PII positions"
            )
        labels = [
            token_id if position in edit_positions else self.copy_token_id
            for position, token_id in enumerate(input_ids)
        ]
        sample: dict[str, Any] = {
            "record_id": record.record_id,
            "text": record.text,
            "input_ids": input_ids,
            "labels": labels,
            "pii_positions": pii_positions,
        }
        sample.update(record.extra)
        if self.encoder_tokenizer is not None:
            encoder_input_ids = self._encode_profile_text(
                record.profile_text, record_id=record.record_id
            )
            sample.update(
                {
                    "encoder_input_ids": encoder_input_ids,
                    "encoder_attention_mask": [1] * len(encoder_input_ids),
                }
            )
        return sample


__all__ = ["ExternalPIIEvalDataset", "ResolvedRecord"]
