"""Synthetic PII story rendering and on-the-fly dataset support."""

from __future__ import annotations

import hashlib
import heapq
import math
import random
import re
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import torch
from transformers import PreTrainedTokenizer

from src.edit_regen.config import DataArguments

from ..base import TaskDataset
from ..pii_positions import (
    CharacterSpan,
    PII_KEYS,
    PII_PLACEHOLDER_KEYS,
    replace_placeholders_with_spans,
    token_positions_for_pii_spans,
)
from .profiles import (
    load_story_templates,
    load_synthetic_profiles,
    pii_template_replacements,
)


class SyntheticPIIGenerator:
    """Render profiles and construct deterministic token-aligned story pairs."""

    _PLACEHOLDER_PATTERN = re.compile(r"\[[A-Z_]+\]")

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        profiles: Mapping[str, Mapping[str, Any]],
        *,
        seed: int = 123,
        label_candidate_batch_size: int = 512,
        prepare_pair_index: bool = False,
    ) -> None:
        if tokenizer is None:
            raise ValueError("tokenizer is required for SyntheticPIIGenerator")
        copy_token_id = getattr(tokenizer, "copy_token_id", None)
        if copy_token_id is None:
            raise ValueError(
                "SyntheticPIIGenerator requires a tokenizer with copy_token_id; "
                "load the tokenizer through RegenTokenizer"
            )
        if not profiles:
            raise ValueError("profiles must contain at least one profile")

        label_candidate_batch_size = int(label_candidate_batch_size)
        if label_candidate_batch_size <= 0:
            raise ValueError("label_candidate_batch_size must be positive")

        self.tokenizer = tokenizer
        self.profiles = {key: dict(value) for key, value in profiles.items()}
        self.profile_ids = sorted(self.profiles)
        self.seed = int(seed)
        self.copy_token_id = int(copy_token_id)
        self.label_candidate_batch_size = label_candidate_batch_size
        # Shared memory keeps persistent DataLoader workers synchronized.
        self._epoch = torch.zeros((), dtype=torch.long).share_memory_()
        self._profile_group_by_id: dict[str, tuple[str, ...]] | None = None
        if prepare_pair_index:
            self.prepare_pair_index()

    def set_epoch(self, epoch: int) -> None:
        epoch = int(epoch)
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self._epoch.fill_(epoch)

    def profile_id_for_index(self, index: int) -> str:
        key = f"{self.seed}:{int(self._epoch.item())}:{index}".encode("utf-8")
        value = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
        return self.profile_ids[value % len(self.profile_ids)]

    def _profile_ids_for_runtime(self, index: int) -> list[str]:
        initial_profile_id = self.profile_id_for_index(index)
        retry_profile_ids = [
            profile_id
            for profile_id in self.profile_ids
            if profile_id != initial_profile_id
        ]
        retry_key = f"{self.seed}:{int(self._epoch.item())}:{index}:input-retry"
        retry_seed = int.from_bytes(
            hashlib.sha256(retry_key.encode("utf-8")).digest()[:8], "big"
        )
        random.Random(retry_seed).shuffle(retry_profile_ids)
        return [initial_profile_id, *retry_profile_ids]

    def _profile_ids_for_pair_search(self, index: int) -> Iterator[str]:
        """Yield a deterministic profile permutation without allocating a list."""
        profile_count = len(self.profile_ids)
        start_key = f"{self.seed}:0:{index}".encode("utf-8")
        start = int.from_bytes(hashlib.sha256(start_key).digest()[:8], "big")
        start %= profile_count

        if profile_count == 1:
            yield self.profile_ids[start]
            return

        step_key = f"{self.seed}:0:{index}:pair-step".encode("utf-8")
        step = int.from_bytes(hashlib.sha256(step_key).digest()[:8], "big")
        step = 1 + step % (profile_count - 1)
        while math.gcd(step, profile_count) != 1:
            step = 1 + step % (profile_count - 1)

        for offset in range(profile_count):
            yield self.profile_ids[(start + offset * step) % profile_count]

    def pii_replacements(self, profile: Mapping[str, Any]) -> dict[str, Any]:
        return pii_template_replacements(profile)

    @staticmethod
    def pronoun_replacements(sex: Any) -> dict[str, str]:
        pronouns = {
            "female": ("she", "her", "her", "hers", "herself"),
            "male": ("he", "him", "his", "his", "himself"),
            "non-binary": ("they", "them", "their", "theirs", "themselves"),
        }
        if sex not in pronouns:
            raise ValueError(
                f"Unsupported profile sex {sex!r}; expected one of {sorted(pronouns)}"
            )
        subject, obj, determiner, possessive, reflexive = pronouns[sex]
        return {
            "[SUBJECT_PRONOUN]": subject,
            "[SUBJECT_PRONOUN_WITH_LARGE]": subject.capitalize(),
            "[OBJECT_PRONOUN]": obj,
            "[OBJECT_PRONOUN_WITH_LARGE]": obj.capitalize(),
            "[POSSESSIVE_DETERMINER]": determiner,
            "[POSSESSIVE_DETERMINER_WITH_LARGE]": determiner.capitalize(),
            "[POSSESSIVE_PRONOUN]": possessive,
            "[POSSESSIVE_PRONOUN_WITH_LARGE]": possessive.capitalize(),
            "[REFLEXIVE_PRONOUN]": reflexive,
            "[REFLEXIVE_PRONOUN_WITH_LARGE]": reflexive.capitalize(),
        }

    def fill_template(
        self,
        template: str,
        profile_id: str,
        profile: Mapping[str, Any] | None = None,
    ) -> str:
        text, _ = self.fill_template_with_pii_spans(
            template, profile_id, profile=profile
        )
        return text

    def fill_template_with_pii_spans(
        self,
        template: str,
        profile_id: str,
        profile: Mapping[str, Any] | None = None,
    ) -> tuple[str, dict[str, list[CharacterSpan]]]:
        profile = self.profiles[profile_id] if profile is None else profile
        replacements = self.pii_replacements(profile)
        pronoun_keys = self.pronoun_replacements("female")
        if any(placeholder in template for placeholder in pronoun_keys):
            replacements.update(self.pronoun_replacements(profile.get("sex")))

        for placeholder, value in replacements.items():
            if placeholder in template and (value is None or str(value) == ""):
                raise ValueError(
                    f"Profile {profile_id!r} has no value for {placeholder}"
                )

        text, pii_spans = replace_placeholders_with_spans(
            template,
            {placeholder: str(value) for placeholder, value in replacements.items()},
        )
        unresolved = sorted(set(self._PLACEHOLDER_PATTERN.findall(text)))
        if unresolved:
            raise ValueError(
                f"Unresolved placeholders for profile {profile_id!r}: {unresolved}"
            )
        return text, pii_spans

    def _tokenize(self, text_or_texts):
        kwargs: dict[str, Any] = {
            "add_special_tokens": False,
            "return_offsets_mapping": True,
        }
        try:
            tokenized = self.tokenizer(text_or_texts, **kwargs)
        except (NotImplementedError, TypeError, ValueError) as error:
            raise ValueError(
                "SyntheticPIIGenerator requires a fast tokenizer that supports "
                "return_offsets_mapping=True"
            ) from error
        if "offset_mapping" not in tokenized or tokenized["offset_mapping"] is None:
            raise ValueError(
                "SyntheticPIIGenerator requires a tokenizer that returns "
                "offset_mapping when return_offsets_mapping=True"
            )
        return tokenized

    def _finalize_tokenized_sequence(
        self, input_ids, offset_mapping
    ) -> tuple[list[int], list[tuple[int, int]]]:
        input_ids = list(input_ids)
        try:
            offsets = [
                (int(token_start), int(token_end))
                for token_start, token_end in offset_mapping
            ]
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Tokenizer returned an invalid offset_mapping; expected one "
                "(start, end) pair per input token"
            ) from error
        if len(offsets) != len(input_ids):
            raise ValueError(
                "Tokenizer returned different numbers of input IDs and offset mappings"
            )
        if self.tokenizer.eos_token_id is not None:
            input_ids.append(self.tokenizer.eos_token_id)
        return input_ids, offsets

    def tokenize_with_offsets(
        self, texts: str | Sequence[str]
    ) -> tuple[list[int], list[tuple[int, int]]] | list[
        tuple[list[int], list[tuple[int, int]]]
    ]:
        is_batch = not isinstance(texts, str)
        if is_batch and not texts:
            return []
        tokenized = self._tokenize(texts)
        if not is_batch:
            return self._finalize_tokenized_sequence(
                tokenized["input_ids"], tokenized["offset_mapping"]
            )

        if len(tokenized["input_ids"]) != len(texts) or len(
            tokenized["offset_mapping"]
        ) != len(texts):
            raise ValueError(
                "Tokenizer returned a different batch size than the candidate texts"
            )
        return [
            self._finalize_tokenized_sequence(input_ids, offsets)
            for input_ids, offsets in zip(
                tokenized["input_ids"], tokenized["offset_mapping"]
            )
        ]

    def _copy_masked_labels(
        self,
        label_ids: Sequence[int],
        label_pii_positions: Mapping[str, Sequence[int]],
    ) -> list[int]:
        pii_positions = {
            position
            for positions in label_pii_positions.values()
            for position in positions
        }
        return [
            token_id if index in pii_positions else self.copy_token_id
            for index, token_id in enumerate(label_ids)
        ]

    @staticmethod
    def _used_pii_placeholders(index: int, template: str) -> tuple[str, ...]:
        placeholders = tuple(
            placeholder
            for placeholder in PII_PLACEHOLDER_KEYS
            if placeholder in template
        )
        if not placeholders:
            raise ValueError(
                f"Story at index {index} has no PII placeholders from which to "
                "build alternative labels"
            )
        return placeholders

    def _label_candidate_for_input(
        self,
        *,
        index: int,
        template: str,
        input_profile_id: str,
        input_ids: Sequence[int],
        input_pii_positions: Mapping[str, Sequence[int]],
    ) -> tuple[str, str, list[int]] | None:
        used_placeholders = self._used_pii_placeholders(index, template)
        input_values = self.pii_replacements(self.profiles[input_profile_id])
        candidate_profile_ids = [
            profile_id
            for profile_id in self.profile_ids
            if profile_id != input_profile_id
        ]
        selection_key = (
            f"{self.seed}:{int(self._epoch.item())}:{index}:label".encode("utf-8")
        )
        randomizer = random.Random(
            int.from_bytes(hashlib.sha256(selection_key).digest()[:8], "big")
        )
        randomizer.shuffle(candidate_profile_ids)

        for start in range(
            0, len(candidate_profile_ids), self.label_candidate_batch_size
        ):
            candidate_records = []
            for profile_id in candidate_profile_ids[
                start : start + self.label_candidate_batch_size
            ]:
                profile = self.profiles[profile_id]
                candidate_values = self.pii_replacements(profile)
                if all(
                    str(candidate_values[key]) == str(input_values[key])
                    for key in used_placeholders
                ):
                    continue
                try:
                    text, spans = self.fill_template_with_pii_spans(
                        template, profile_id, profile
                    )
                except ValueError:
                    continue
                candidate_records.append((profile_id, text, spans))

            tokenized_candidates = self.tokenize_with_offsets(
                [record[1] for record in candidate_records]
            )
            aligned_candidates = []
            for (profile_id, text, spans), (candidate_ids, offsets) in zip(
                candidate_records, tokenized_candidates
            ):
                positions = token_positions_for_pii_spans(offsets, spans)
                if (
                    len(candidate_ids) == len(input_ids)
                    and positions == input_pii_positions
                ):
                    aligned_candidates.append(
                        (
                            profile_id,
                            text,
                            self._copy_masked_labels(candidate_ids, positions),
                        )
                    )
            if aligned_candidates:
                return randomizer.choice(aligned_candidates)
        return None

    def build_runtime_sample(self, index: int, template: str) -> dict[str, Any]:
        """Build an epoch-dependent pair, resampling the input when necessary."""
        for profile_id in self._profile_ids_for_runtime(index):
            profile = self.profiles[profile_id]
            try:
                text, spans = self.fill_template_with_pii_spans(
                    template, profile_id, profile
                )
            except ValueError:
                continue
            input_ids, offsets = self.tokenize_with_offsets(text)
            positions = token_positions_for_pii_spans(offsets, spans)
            label_candidate = self._label_candidate_for_input(
                index=index,
                template=template,
                input_profile_id=profile_id,
                input_ids=input_ids,
                input_pii_positions=positions,
            )
            if label_candidate is None:
                continue
            label_profile_id, label_text, labels = label_candidate
            return {
                "user_id": profile_id,
                "template": template,
                "text": text,
                "input_ids": input_ids,
                "pii_positions": positions,
                "label_user_id": label_profile_id,
                "label_text": label_text,
                "labels": labels,
            }
        raise ValueError(
            "No alternative profile produced token-aligned labels for story "
            f"index {index} after retrying all input profiles. Alignment requires "
            "equal sequence lengths and identical PII token positions."
        )

    def build_input_sample(self, index: int, template: str) -> dict[str, Any]:
        """Render one profile without searching for an alternative label profile.

        PII tokens carry in-vocabulary labels (edit), while all other tokens
        carry the tokenizer's copy token. This isolates copy-gate evaluation
        from replacement-token quality.
        """
        for profile_id in self._profile_ids_for_runtime(index):
            profile = self.profiles[profile_id]
            try:
                text, spans = self.fill_template_with_pii_spans(
                    template, profile_id, profile
                )
            except ValueError:
                continue
            input_ids, offsets = self.tokenize_with_offsets(text)
            positions = token_positions_for_pii_spans(offsets, spans)
            return {
                "user_id": profile_id,
                "template": template,
                "text": text,
                "input_ids": input_ids,
                "pii_positions": positions,
                "labels": self._copy_masked_labels(input_ids, positions),
            }
        raise ValueError(
            f"No profile could render story index {index} after retrying all profiles."
        )

    def prepare_pair_index(self) -> None:
        """Pre-index profiles by PII token lengths for fast offline pairing."""
        if self._profile_group_by_id is not None:
            return

        eligible_profiles = []
        values_to_tokenize = []
        placeholders = tuple(PII_PLACEHOLDER_KEYS)
        for profile_id in self.profile_ids:
            profile = self.profiles[profile_id]
            values = self.pii_replacements(profile)
            try:
                self.pronoun_replacements(profile.get("sex"))
            except ValueError:
                continue
            if any(
                values[key] is None or str(values[key]) == ""
                for key in placeholders
            ):
                continue
            eligible_profiles.append(profile_id)
            values_to_tokenize.extend(str(values[key]) for key in placeholders)

        token_lengths = []
        for start in range(0, len(values_to_tokenize), 2048):
            tokenized = self.tokenizer(
                values_to_tokenize[start : start + 2048],
                add_special_tokens=False,
            )
            token_lengths.extend(len(ids) for ids in tokenized["input_ids"])

        groups: dict[tuple[Any, ...], list[str]] = {}
        width = len(placeholders)
        for profile_index, profile_id in enumerate(eligible_profiles):
            start = profile_index * width
            signature = (
                *token_lengths[start : start + width],
                self.profiles[profile_id].get("sex"),
            )
            groups.setdefault(signature, []).append(profile_id)
        compatible_groups = sorted(
            tuple(profile_ids)
            for profile_ids in groups.values()
            if len(profile_ids) >= 2
        )
        self._profile_group_by_id = {
            profile_id: group
            for group in compatible_groups
            for profile_id in group
        }

    @staticmethod
    def _alignment_signature(
        input_ids: Sequence[int], positions: Mapping[str, Sequence[int]]
    ) -> tuple[int, tuple[tuple[int, ...], ...]]:
        return len(input_ids), tuple(tuple(positions[key]) for key in PII_KEYS)

    def _render_profiles(
        self,
        template: str,
        profile_ids: Sequence[str],
        used_placeholders: tuple[str, ...],
        profile_batch_size: int,
    ) -> dict[str, dict[str, Any]]:
        """Render and tokenize a bounded candidate set exactly once."""
        rendered: dict[str, dict[str, Any]] = {}
        for start in range(0, len(profile_ids), profile_batch_size):
            pending = []
            for profile_id in profile_ids[start : start + profile_batch_size]:
                profile = self.profiles[profile_id]
                try:
                    text, spans = self.fill_template_with_pii_spans(
                        template, profile_id, profile
                    )
                except ValueError:
                    continue
                pending.append((profile_id, profile, text, spans))
            if not pending:
                continue

            tokenized = self.tokenize_with_offsets(
                [record[2] for record in pending]
            )
            for (profile_id, profile, _text, spans), (input_ids, offsets) in zip(
                pending, tokenized, strict=True
            ):
                positions = token_positions_for_pii_spans(offsets, spans)
                values = self.pii_replacements(profile)
                rendered[profile_id] = {
                    "profile_id": profile_id,
                    "sex": profile.get("sex"),
                    "input_ids": input_ids,
                    "pii_positions": positions,
                    "alignment_signature": self._alignment_signature(
                        input_ids, positions
                    ),
                    "used_values": tuple(
                        str(values[key]) for key in used_placeholders
                    ),
                }
        return rendered

    def _pair_compatible_renderings(
        self,
        *,
        index: int,
        renderings: Sequence[dict[str, Any]],
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """Build a maximum-size deterministic random matching without no-op pairs."""
        selection_key = f"{self.seed}:0:{index}:multi-pair".encode("utf-8")
        randomizer = random.Random(
            int.from_bytes(hashlib.sha256(selection_key).digest()[:8], "big")
        )
        by_values: dict[tuple[str, ...], list[dict[str, Any]]] = {}
        for rendering in renderings:
            by_values.setdefault(rendering["used_values"], []).append(rendering)

        value_groups = list(by_values.values())
        randomizer.shuffle(value_groups)
        heap: list[tuple[int, float, int, list[dict[str, Any]]]] = []
        serial = 0
        for group in value_groups:
            randomizer.shuffle(group)
            heapq.heappush(
                heap, (-len(group), randomizer.random(), serial, group)
            )
            serial += 1

        pairs = []
        while len(heap) >= 2:
            first = heapq.heappop(heap)
            second = heapq.heappop(heap)
            first_group = first[3]
            second_group = second[3]
            pair = (first_group.pop(), second_group.pop())
            if randomizer.getrandbits(1):
                pair = pair[::-1]
            pairs.append(pair)
            for group in (first_group, second_group):
                if group:
                    heapq.heappush(
                        heap,
                        (-len(group), randomizer.random(), serial, group),
                    )
                    serial += 1
        randomizer.shuffle(pairs)
        return pairs

    def _pairs_for_source(
        self,
        *,
        index: int,
        source_profile_id: str,
        rendered: Mapping[str, dict[str, Any]],
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        source = rendered.get(source_profile_id)
        if source is None:
            return []
        compatible = [source]
        compatible.extend(
            candidate
            for profile_id, candidate in rendered.items()
            if profile_id != source_profile_id
            and candidate["sex"] == source["sex"]
            and candidate["alignment_signature"] == source["alignment_signature"]
            and candidate["used_values"] != source["used_values"]
        )
        if len(compatible) < 2:
            return []
        return self._pair_compatible_renderings(
            index=index, renderings=compatible
        )

    def build_aligned_pairs(
        self,
        index: int,
        template: str,
        profile_batch_size: int = 64,
    ) -> list[dict[str, Any]]:
        """Build deterministic disjoint aligned pairs for one offline story."""
        profile_batch_size = int(profile_batch_size)
        if profile_batch_size <= 0:
            raise ValueError("profile_batch_size must be positive")
        used_placeholders = self._used_pii_placeholders(index, template)
        self.prepare_pair_index()
        profile_group_by_id = self._profile_group_by_id or {}
        rendered_groups: dict[
            tuple[str, ...], dict[str, dict[str, Any]]
        ] = {}

        profile_order = tuple(self._profile_ids_for_pair_search(index))
        for source_profile_id in profile_order:
            group = profile_group_by_id.get(source_profile_id)
            if group is None:
                continue
            rendered = rendered_groups.get(group)
            if rendered is None:
                rendered = self._render_profiles(
                    template,
                    group,
                    used_placeholders,
                    profile_batch_size,
                )
                rendered_groups[group] = rendered
            pairs = self._pairs_for_source(
                index=index,
                source_profile_id=source_profile_id,
                rendered=rendered,
            )
            if pairs:
                return [
                    {
                        "source_index": index,
                        "input_profile_id": source["profile_id"],
                        "label_profile_id": target["profile_id"],
                        "input_ids": source["input_ids"],
                        "pii_positions": source["pii_positions"],
                        "labels": self._copy_masked_labels(
                            target["input_ids"], target["pii_positions"]
                        ),
                    }
                    for source, target in pairs
                ]

        # Preserve the previous exhaustive fallback for unusual tokenizer-context
        # alignments that are not captured by standalone PII token lengths.
        rendered = self._render_profiles(
            template,
            self.profile_ids,
            used_placeholders,
            profile_batch_size,
        )
        for source_profile_id in profile_order:
            pairs = self._pairs_for_source(
                index=index,
                source_profile_id=source_profile_id,
                rendered=rendered,
            )
            if pairs:
                return [
                    {
                        "source_index": index,
                        "input_profile_id": source["profile_id"],
                        "label_profile_id": target["profile_id"],
                        "input_ids": source["input_ids"],
                        "pii_positions": source["pii_positions"],
                        "labels": self._copy_masked_labels(
                            target["input_ids"], target["pii_positions"]
                        ),
                    }
                    for source, target in pairs
                ]
        raise ValueError(
            "No compatible profiles produced token-aligned pairs for story "
            f"index {index}. Alignment requires equal sequence lengths, "
            "identical PII token positions, matching sex, and changed PII values."
        )


class _SyntheticPIIDatasetBase(TaskDataset):
    """Shared story/profile loading for synthetic PII datasets."""

    def __init__(
        self,
        args: DataArguments,
        tokenizer: PreTrainedTokenizer,
        stories_path: str,
        profiles_path: str,
        seed: int = 123,
        num_samples: int | None = None,
        label_candidate_batch_size: int = 512,
        **kwargs,
    ) -> None:
        if not stories_path:
            raise ValueError("stories_path is required for synthetic PII datasets")
        if not profiles_path:
            raise ValueError("profiles_path is required for synthetic PII datasets")
        self.stories_path = stories_path
        self.generator = SyntheticPIIGenerator(
            tokenizer=tokenizer,
            profiles=load_synthetic_profiles(profiles_path),
            seed=seed,
            label_candidate_batch_size=label_candidate_batch_size,
        )
        super().__init__(
            args=args,
            metadata_paths=[stories_path],
            num_samples=num_samples,
            **kwargs,
        )

    def add_samples(self) -> None:
        self.samples.extend(
            {"template": template}
            for template in load_story_templates(self.stories_path)
        )

    def set_epoch(self, epoch: int) -> None:
        self.generator.set_epoch(epoch)


class SyntheticPIITrainingDataset(_SyntheticPIIDatasetBase):
    """Build training pairs using an aligned alternative profile as the target."""

    def __getitem__(self, index: int) -> dict[str, Any]:
        template = self.samples[index]["template"]
        return self.generator.build_runtime_sample(index=index, template=template)


class SyntheticPIIEvaluationDataset(_SyntheticPIIDatasetBase):
    """Build single-profile examples for evaluating copy/edit decisions."""

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.generator.build_input_sample(
            index=index,
            template=self.samples[index]["template"],
        )


# Preserve the original public name for existing dataset configurations.
SyntheticPIITextDataset = SyntheticPIITrainingDataset
