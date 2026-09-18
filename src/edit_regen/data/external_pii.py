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
    evaluate and the annotated character spans grouped by PII type.

``label_types``
    How its own annotation labels map onto the shared PII taxonomy
    (:data:`~src.edit_regen.data.contracts.PII_TAXONOMY_FIELDS`). Spans are
    reported and scored under the taxonomy type, and whether the editor
    rewrites that type follows from the taxonomy alone: a type with no profile
    field is PII the editor is trained to *copy*, and is scored as such.

The conditioning profile is not one of those differences and is owned here:
every corpus is conditioned on a profile drawn from the 10M pool's validation
split, the way training conditions on an independently drawn target profile.
None of these corpora ships a second identity to rewrite towards, and a profile
assembled from the record's own annotation is not one the model has ever seen
-- it states a handful of fields, in values already present in the text. What
the model gets here is a complete, valid profile of a stranger, so its four
profile positions carry what they carry in training. The draw is keyed by
record id, so it is the same profile whatever the sample count or read order.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from transformers import PreTrainedTokenizer, PreTrainedTokenizerBase

from src.edit_regen.config import DataArguments
from src.edit_regen.config.arguments import PROJECT_ROOT

from .base import TaskDataset
from .cache_utils import read_json
from .contracts import PII_TAXONOMY_FIELDS, TEN_M_PROFILE_SCHEMA, source_fields
from .pii_positions import CharacterSpan, token_positions_for_spans

# The profiles an evaluation record is conditioned on.
#
# These benchmarks annotate documents, not identities: AI4Privacy and SPY say
# where the PII is, never who the person should become. A profile-conditioned
# model still needs one, so the record is paired with a drawn profile, and that
# profile only has to be a plausible identity stating the fields the record's
# annotation asks the editor to write.
#
# The cohort is a few hundred of them, pinned as text and rendered in flight.
# It used to be two splits of the 10M pool cache, which made every external
# benchmark -- and so the in-loop detection validation that selects a
# checkpoint -- refuse to start until a 21 GB cache had been built, to read a
# few hundred rows out of 10.6M. Pinning them also makes the conditioning
# reproducible: it is the same cohort whatever cache happens to be on the host,
# and it is drawn from the pool's *validation* split, so no identity here was
# ever a training target.
CONDITIONING_PROFILES_PATH = PROJECT_ROOT / "config" / "benchmarks" / "conditioning_profiles.json"
# A field's index in the schema is its id in a cached profile's field vector,
# which is how a drawn profile is checked for the fields it must state.
TEN_M_FIELD_IDS = {key: index for index, key in enumerate(TEN_M_PROFILE_SCHEMA.keys)}

# What a record contributes to a benchmark.
#
# ``targeted``
#     Annotates at least one type the profile schema has a field for, so the
#     record carries ground-truth edits.
# ``untargeted_only``
#     Annotates PII, but only types the editor is trained to copy. Every token
#     is a copy target.
# ``no_pii``
#     Annotates nothing at all.
#
# The last two are the documents that ask whether the editor leaves text it was
# not asked to rewrite alone, which is what the false-positive and off-target
# rates measure. They are evaluation records like any other, so no corpus drops
# them; :meth:`ExternalPIIEvalDataset.record_kind` reports which is which and
# the count reaches the result artifact.
RECORD_KINDS = ("targeted", "untargeted_only", "no_pii")


@dataclass(frozen=True)
class ResolvedRecord:
    """One evaluation record, already parsed but not yet tokenized."""

    record_id: str
    text: str
    # Keyed by taxonomy type, not by the corpus' own annotation label.
    spans_by_type: Mapping[str, Sequence[CharacterSpan]]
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
    # One profile story for every external corpus: a 10M pool row, rendered and
    # tokenized by the pool cache exactly as training rendered its targets.
    conditioning_profile_serialization: str | None = TEN_M_PROFILE_SCHEMA.serialization
    conditioning_profile_fields: tuple[str, ...] = TEN_M_PROFILE_SCHEMA.keys

    # These corpora supply detection spans, so each annotated position's target
    # is its own source token. A missed edit that copies the input still matches
    # the target, which makes replacement accuracy reward copying. The artifact
    # manifest records this so a report cannot quote that number unqualified.
    same_value_targets = True

    # A document with nothing to rewrite is a document the editor must leave
    # alone, and the only kind on which a false-positive rate means anything.
    # Every corpus here keeps them, so a record tokenizing to no targeted PII
    # position is ordinary rather than a bug. Set this on a task that must hold
    # edits in every record -- it is how the pre-negatives benchmarks are
    # reproduced, and nothing else should want it.
    require_tokenized_pii = False

    # Why a source record did not make it into the benchmark. Only ``malformed``
    # is data the parser cannot read; a subclass extends this with the reasons
    # its own task scope adds. Counting reasons apart is what keeps a change in
    # benchmark membership visible instead of silent -- a single total cannot
    # distinguish a filter that moved from a corpus that changed.
    SKIP_REASONS: tuple[str, ...] = ("malformed",)

    # Annotation label -> the taxonomy type it is reported and scored as.
    # Corpora name the same PII differently (`TEL`, `PHONE_NUM`,
    # `phone_number`), and a per-type metric is only comparable across tasks,
    # and only relatable to what training replaces, once they agree.
    #
    # A taxonomy type with no profile field is PII the editor never rewrites:
    # the training templates keep such placeholders verbatim in both
    # renderings, which is copy supervision. Scoring it as a missed edit would
    # penalize the model for doing what it was trained to do, so it is a copy
    # target here too and is reported separately as an off-target edit.
    label_types: Mapping[str, str] = {}

    def __init__(
        self,
        args: DataArguments,
        tokenizer: PreTrainedTokenizer,
        *,
        encoder_tokenizer: PreTrainedTokenizerBase | None = None,
        profile_prefix: bool = False,
        dataset_name: str,
        revision: str | None,
        canonical_dataset_name: str | None = None,
        pinned_revision: str | None = None,
        cache_dir: str | None = None,
        metadata_paths: list[str] | None = None,
        num_samples: int | None = None,
        conditioning_profiles: str | Path | None = None,
        profile_seed: int = 0,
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

        if profile_prefix and encoder_tokenizer is not None:
            raise ValueError(
                f"{name} conditions either through an encoder tokenizer or by "
                "prefixing the profile in decoder tokens, not both"
            )
        self.tokenizer = tokenizer
        self.encoder_tokenizer = encoder_tokenizer
        # The text-conditioned ReGen reads ``[profile, EOS, document, EOS]``:
        # the drawn pool row's Qwen ids go before the document, labels ignore
        # them, and pii_positions stay in document coordinates.
        self.profile_prefix = bool(profile_prefix)
        self.copy_token_id = int(copy_token_id)
        self.dataset_name = str(dataset_name)
        self.revision = revision
        self.cache_dir = cache_dir
        self.skipped_record_count = 0
        self.skipped_reasons: dict[str, int] = dict.fromkeys(type(self).SKIP_REASONS, 0)
        self.record_kind_counts: dict[str, int] = dict.fromkeys(RECORD_KINDS, 0)
        # A string, because it is reported as artifact provenance.
        self.conditioning_profiles_path = str(
            CONDITIONING_PROFILES_PATH if conditioning_profiles is None
            else conditioning_profiles
        )
        self.profile_seed = int(profile_seed)
        self._conditioning: list[dict[str, Any]] | None = None
        super().__init__(
            args=args,
            metadata_paths=metadata_paths,
            num_samples=num_samples,
            **kwargs,
        )

    def _resolve_record(self, index: int) -> ResolvedRecord:
        raise NotImplementedError

    def _skip_record(self, reason: str) -> None:
        """Record that one source record is not in the benchmark, and why."""
        if reason not in self.skipped_reasons:
            raise ValueError(f"{type(self).__name__} declares no skip reason {reason!r}")
        self.skipped_record_count += 1
        self.skipped_reasons[reason] += 1

    @classmethod
    def record_kind(
        cls, spans_by_type: Mapping[str, Sequence[Any]]
    ) -> str:
        """Classify one record by what its annotation asks the editor to do.

        Only a type with at least one located span counts: a corpus that keeps
        empty per-attribute position lists annotates a value that never occurs
        literally, which leaves nothing to rewrite at any position.
        """
        annotated = [pii_type for pii_type, spans in spans_by_type.items() if len(spans)]
        if any(cls.targeted_field(pii_type) is not None for pii_type in annotated):
            return "targeted"
        return "untargeted_only" if annotated else "no_pii"

    @classmethod
    def canonical_type(cls, label: str) -> str:
        """The taxonomy type an annotation label is reported under."""
        return cls.label_types.get(str(label), str(label))

    @classmethod
    def targeted_field(cls, pii_type: str) -> str | None:
        """The profile field a type is rewritten from, or ``None`` if copied."""
        return PII_TAXONOMY_FIELDS.get(str(pii_type))

    @property
    def targeted_pii_types(self) -> list[str]:
        """The taxonomy types this task scores as edits (artifact provenance)."""
        return sorted(
            {
                pii_type
                for pii_type in self.label_types.values()
                if pii_type in PII_TAXONOMY_FIELDS
            }
        )

    def _conditioning_profiles(self) -> list[dict[str, Any]]:
        """The pinned cohort, rendered with this dataset's own tokenizers.

        Rendered once per dataset and exactly as the 10M cache renders a row
        (:func:`~.profiles.serialization.qwen_profile_ids`), so a prefix built
        here is the prefix the model was trained to read.
        """
        if self._conditioning is None:
            from .profiles.serialization import encoder_profile_ids, qwen_profile_ids

            pinned = read_json(Path(self.conditioning_profiles_path),
                               description=self.conditioning_profiles_path)
            keys = tuple(pinned["keys"])
            if keys != TEN_M_PROFILE_SCHEMA.keys:
                raise ValueError(
                    f"{self.conditioning_profiles_path} states {list(keys)}, which is "
                    f"not the {TEN_M_PROFILE_SCHEMA.name} field order the models read"
                )
            rendered = []
            for profile in pinned["profiles"]:
                entry: dict[str, Any] = {
                    "source_id": str(profile["source_id"]),
                    # A field is "stated" when it carries a value, which is what
                    # decides whether this profile can be the target of a record
                    # whose annotation asks for it.
                    "stated": frozenset(
                        TEN_M_FIELD_IDS[key] for key in keys
                        if str(profile.get(key) or "")
                    ),
                }
                if self.profile_prefix:
                    entry["input_ids"] = qwen_profile_ids(profile, self.tokenizer, keys)
                if self.encoder_tokenizer is not None:
                    ids = encoder_profile_ids(profile, self.encoder_tokenizer, keys)
                    entry["encoder_input_ids"] = ids
                    entry["encoder_attention_mask"] = [1] * len(ids)
                rendered.append(entry)
            if not rendered:
                raise ValueError(f"{self.conditioning_profiles_path} holds no profiles")
            self._conditioning = rendered
        return self._conditioning

    def _required_fields(
        self, spans_by_type: Mapping[str, Sequence[CharacterSpan]]
    ) -> list[str]:
        """The profile fields a record's annotation asks the editor to write."""
        fields: set[str] = set()
        for pii_type in spans_by_type:
            field_name = self.targeted_field(pii_type)
            if field_name is not None:
                fields.update(source_fields(field_name))
        return sorted(fields)

    def _draw_profile(
        self, record_id: str, required: Sequence[str]
    ) -> dict[str, Any]:
        """Draw the profile this record is rewritten towards.

        Uniform over the profiles that state every field the record needs -- a
        row with no postcode cannot be the target of a document whose postcode
        the editor must replace. The draw is seeded from the record id, so a
        record is conditioned on the same identity in every run.
        """
        wanted = frozenset(TEN_M_FIELD_IDS[field_name] for field_name in required)
        eligible = [profile for profile in self._conditioning_profiles()
                    if wanted <= profile["stated"]]
        if not eligible:
            raise RuntimeError(
                f"No profile in {self.conditioning_profiles_path} states "
                f"{sorted(required)}, which record {record_id!r} asks the editor to write"
            )
        rng = random.Random(f"{self.profile_seed}:{record_id}")
        return eligible[rng.randrange(len(eligible))]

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
        if self.encoder_tokenizer is not None or self.profile_prefix:
            profile = self._draw_profile(
                record.record_id, self._required_fields(record.spans_by_type)
            )
            sample["profile_id"] = profile["source_id"]
            if self.profile_prefix:
                prefix = [int(value) for value in profile["input_ids"]]
                if not prefix or prefix[-1] != self.tokenizer.eos_token_id:
                    raise ValueError(
                        f"Profile {profile['source_id']!r} does not end in EOS, "
                        "which closes the profile before the document"
                    )
                sample["input_ids"] = [*prefix, *input_ids]
                sample["labels"] = [-100] * len(prefix) + labels
            else:
                sample.update(
                    {
                        "encoder_input_ids": profile["encoder_input_ids"],
                        "encoder_attention_mask": profile["encoder_attention_mask"],
                    }
                )
        return sample


__all__ = [
    "CONDITIONING_PROFILES_PATH",
    "RECORD_KINDS",
    "ExternalPIIEvalDataset",
    "ResolvedRecord",
]
