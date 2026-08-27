"""Synthetic PII story rendering and on-the-fly dataset support."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from transformers import PreTrainedTokenizer

from src.edit_regen.text_config import DataArguments

from .base import TaskDataset
from .pii_positions import (
    CharacterSpan,
    PII_KEYS,
    PII_PLACEHOLDER_KEYS,
    replace_placeholders_with_spans,
    token_positions_for_pii_spans,
)


def load_story_templates(path: str | Path) -> list[str]:
    """Load and validate synthetic story templates."""
    with Path(path).open("r", encoding="utf-8") as fd:
        stories = json.load(fd)
    if not isinstance(stories, list):
        raise ValueError("stories_path must contain a JSON list")

    templates = []
    for index, story in enumerate(stories):
        template = story.get("template") if isinstance(story, dict) else None
        if not isinstance(template, str) or not template.strip():
            raise ValueError(
                f"Story at index {index} must contain a non-empty 'template'"
            )
        templates.append(template)
    return templates


def load_synthetic_profiles(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load and validate the profile mapping used to fill templates."""
    with Path(path).open("r", encoding="utf-8") as fd:
        profiles = json.load(fd)
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError("profiles_path must contain a non-empty user mapping")

    invalid_ids = [
        profile_id
        for profile_id, profile in profiles.items()
        if not isinstance(profile_id, str) or not isinstance(profile, dict)
    ]
    if invalid_ids:
        raise ValueError(
            "Each profile must be a JSON object keyed by a string user ID; "
            f"invalid IDs include {invalid_ids[:5]}"
        )
    return profiles


class SyntheticPIIGenerator:
    """Render profiles and construct deterministic token-aligned story pairs."""

    _PLACEHOLDER_PATTERN = re.compile(r"\[[A-Z_]+\]")

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        profiles: Mapping[str, Mapping[str, Any]],
        *,
        seed: int = 123,
        max_length: int | None = None,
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
        self.max_length = max_length
        self.copy_token_id = int(copy_token_id)
        self.label_candidate_batch_size = label_candidate_batch_size
        # Shared memory keeps persistent DataLoader workers synchronized.
        self._epoch = torch.zeros((), dtype=torch.long).share_memory_()
        self._profile_groups: list[tuple[str, ...]] | None = None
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

    @staticmethod
    def _profile_value(
        profile: Mapping[str, Any],
        primary_key: str,
        fallback_key: str | None = None,
    ) -> Any:
        value = profile.get(primary_key)
        if value is None and fallback_key is not None:
            value = profile.get(fallback_key)
        return value

    def pii_replacements(self, profile: Mapping[str, Any]) -> dict[str, Any]:
        credit_card = profile.get("credit_card")
        if not isinstance(credit_card, Mapping):
            credit_card = {}
        credit_card_number = profile.get("credit_card_number")
        if credit_card_number is None:
            credit_card_number = credit_card.get("number")
        return {
            "[NAME]": profile.get("name"),
            "[EMAIL]": profile.get("email"),
            "[PHONE]": profile.get("phone_number"),
            "[IP]": self._profile_value(profile, "ip_address", "public_ipv4"),
            "[CREDIT_CARD]": credit_card_number,
        }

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
        if self.max_length is not None:
            kwargs.update({"truncation": True, "max_length": self.max_length})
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
        if self._profile_groups is not None:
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
        self._profile_groups = sorted(
            tuple(profile_ids)
            for profile_ids in groups.values()
            if len(profile_ids) >= 2
        )

    def _profile_groups_for_index(self, index: int) -> Iterable[tuple[str, ...]]:
        self.prepare_pair_index()
        groups = self._profile_groups or []
        if not groups:
            return
        start_key = f"{self.seed}:0:{index}:group-start".encode("utf-8")
        start = int.from_bytes(hashlib.sha256(start_key).digest()[:8], "big")
        start %= len(groups)
        if len(groups) == 1:
            yield groups[0]
            return

        step_key = f"{self.seed}:0:{index}:group-step".encode("utf-8")
        step = int.from_bytes(hashlib.sha256(step_key).digest()[:8], "big")
        step = 1 + step % (len(groups) - 1)
        while math.gcd(step, len(groups)) != 1:
            step = 1 + step % (len(groups) - 1)
        for offset in range(len(groups)):
            yield groups[(start + offset * step) % len(groups)]

    def _profile_pair_from_group(
        self,
        index: int,
        group: tuple[str, ...],
        used_placeholders: tuple[str, ...],
    ) -> tuple[str, str] | None:
        pair_key = f"{self.seed}:0:{index}:group-pair:{group[0]}".encode("utf-8")
        first = int.from_bytes(hashlib.sha256(pair_key).digest()[:8], "big")
        first %= len(group)
        input_profile_id = group[first]
        input_values = self.pii_replacements(self.profiles[input_profile_id])
        input_signature = tuple(
            str(input_values[key]) for key in used_placeholders
        )
        for offset in range(1, len(group)):
            label_profile_id = group[(first + offset) % len(group)]
            label_values = self.pii_replacements(self.profiles[label_profile_id])
            if (
                tuple(str(label_values[key]) for key in used_placeholders)
                != input_signature
            ):
                return input_profile_id, label_profile_id
        return None

    @staticmethod
    def _alignment_signature(
        input_ids: Sequence[int], positions: Mapping[str, Sequence[int]]
    ) -> tuple[int, tuple[tuple[int, ...], ...]]:
        return len(input_ids), tuple(tuple(positions[key]) for key in PII_KEYS)

    def _try_indexed_pair(
        self, index: int, template: str, used_placeholders: tuple[str, ...]
    ) -> dict[str, Any] | None:
        for group in self._profile_groups_for_index(index):
            pair = self._profile_pair_from_group(index, group, used_placeholders)
            if pair is None:
                continue
            records = []
            for profile_id in pair:
                try:
                    text, spans = self.fill_template_with_pii_spans(
                        template, profile_id
                    )
                except ValueError:
                    break
                records.append((profile_id, text, spans))
            if len(records) != 2:
                continue

            exact_records = []
            tokenized = self.tokenize_with_offsets([record[1] for record in records])
            for (profile_id, _text, spans), (input_ids, offsets) in zip(
                records, tokenized
            ):
                positions = token_positions_for_pii_spans(offsets, spans)
                exact_records.append(
                    (
                        profile_id,
                        input_ids,
                        positions,
                        self._alignment_signature(input_ids, positions),
                    )
                )
            input_record, label_record = exact_records
            if input_record[3] != label_record[3]:
                continue
            return {
                "source_index": index,
                "input_profile_id": input_record[0],
                "label_profile_id": label_record[0],
                "input_ids": input_record[1],
                "labels": self._copy_masked_labels(
                    label_record[1], label_record[2]
                ),
            }
        return None

    def _find_pair_exhaustively(
        self,
        index: int,
        template: str,
        used_placeholders: tuple[str, ...],
        profile_batch_size: int,
    ) -> dict[str, Any]:
        seen_signatures = {}
        profile_ids = iter(self._profile_ids_for_pair_search(index))
        while True:
            records = []
            for _ in range(profile_batch_size):
                try:
                    profile_id = next(profile_ids)
                except StopIteration:
                    break
                profile = self.profiles[profile_id]
                try:
                    text, spans = self.fill_template_with_pii_spans(
                        template, profile_id, profile
                    )
                except ValueError:
                    continue
                records.append((profile_id, profile, text, spans))
            if not records:
                break

            tokenized = self.tokenize_with_offsets([record[2] for record in records])
            for (profile_id, profile, _text, spans), (input_ids, offsets) in zip(
                records, tokenized
            ):
                positions = token_positions_for_pii_spans(offsets, spans)
                signature = self._alignment_signature(input_ids, positions)
                values = self.pii_replacements(profile)
                used_values = tuple(str(values[key]) for key in used_placeholders)
                previous = seen_signatures.get(signature)
                if previous is not None and previous[2] != used_values:
                    input_profile_id, cached_input_ids, _ = previous
                    return {
                        "source_index": index,
                        "input_profile_id": input_profile_id,
                        "label_profile_id": profile_id,
                        "input_ids": cached_input_ids,
                        "labels": self._copy_masked_labels(input_ids, positions),
                    }
                if previous is None:
                    seen_signatures[signature] = (
                        profile_id,
                        input_ids,
                        used_values,
                    )
        raise ValueError(
            "No pair of profiles produced token-aligned stories for story "
            f"index {index}. Alignment requires equal sequence lengths and "
            "identical PII token positions."
        )

    def build_aligned_pair(
        self,
        index: int,
        template: str,
        profile_batch_size: int = 64,
    ) -> dict[str, Any]:
        """Build one deterministic aligned pair for an offline token cache."""
        profile_batch_size = int(profile_batch_size)
        if profile_batch_size <= 0:
            raise ValueError("profile_batch_size must be positive")
        used_placeholders = self._used_pii_placeholders(index, template)
        indexed = self._try_indexed_pair(index, template, used_placeholders)
        if indexed is not None:
            return indexed
        return self._find_pair_exhaustively(
            index, template, used_placeholders, profile_batch_size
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
        max_length: int | None = None,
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
            max_length=max_length,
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
