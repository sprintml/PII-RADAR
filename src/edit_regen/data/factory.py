"""Dataset construction helpers for Edit ReGen."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from torch.utils.data import ConcatDataset
from transformers import PreTrainedTokenizerBase

from .contracts import resolve_profile_keys
from .collator import (
    ProfileConditionedRegenDataCollator,
    ReplacementRegenDataCollator,
    ProfileTextDocumentDataCollator,
    RegenTextDocumentDataCollator,
    SampledCanvasProfileTextDocumentDataCollator,
    TextDocumentDataCollator,
    VAEProfileDDIMDataCollator,
)
from .registry import TASKS, instantiate_task


class DataMode(str, Enum):
    """The sample/collator contract required by one training pipeline."""

    TEXT = "text"
    REGEN = "regen"
    PROFILE_RECONSTRUCTION = "profile_reconstruction"
    PROFILE_CONDITIONED_REGEN = "profile_conditioned_regen"
    REPLACEMENT_REGEN = "replacement_regen"
    VAE_PROFILE_DDIM = "vae_profile_ddim"


@dataclass(frozen=True)
class DataBundle:
    dataset: ConcatDataset
    collator: Any


@dataclass(frozen=True)
class ConfiguredTask:
    name: str
    config: dict[str, Any]


def task_names(args, *, catalog=None) -> list[str]:
    """Normalize configured tasks and reject empty, duplicate, or unknown names."""
    catalog = TASKS if catalog is None else catalog
    if isinstance(args.tasks, str):
        names = [task.strip() for task in args.tasks.split(",") if task.strip()]
    elif isinstance(args.tasks, (list, tuple)):
        names = [task.strip() for task in args.tasks if isinstance(task, str)]
        if len(names) != len(args.tasks) or any(not task for task in names):
            raise ValueError("data_args.tasks must contain non-empty task names")
    else:
        raise ValueError("data_args.tasks must be a task name or list of names")
    if not names:
        raise ValueError("data_args.tasks must contain at least one dataset name")
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Duplicate dataset task names: {duplicates}")
    unknown = sorted(name for name in names if name not in catalog)
    if unknown:
        raise KeyError(f"Unknown dataset task names: {unknown}")
    return names


def build_dataset(
    args,
    tokenizer: PreTrainedTokenizerBase | None = None,
    encoder_tokenizer: PreTrainedTokenizerBase | None = None,
    *,
    catalog=None,
) -> ConcatDataset:
    catalog = TASKS if catalog is None else catalog
    datasets = [
        instantiate_task(
            name,
            args=args,
            tokenizer=tokenizer,
            encoder_tokenizer=encoder_tokenizer,
            registry=catalog,
        )
        for name in task_names(args, catalog=catalog)
    ]
    return ConcatDataset(datasets)


def resolve_single_task(
    args,
    *,
    required: tuple[str, ...] = (),
    purpose: str = "This operation",
    catalog=None,
) -> ConfiguredTask:
    """Resolve one configured task and validate operation-specific fields."""
    catalog = TASKS if catalog is None else catalog
    names = task_names(args, catalog=catalog)
    if len(names) != 1:
        raise ValueError(f"{purpose} requires exactly one dataset task")
    name = names[0]
    config = catalog[name]
    missing = [field for field in required if not config.get(field)]
    if missing:
        raise ValueError(f"Dataset task {name!r} is missing {missing}")
    return ConfiguredTask(name=name, config=config)


_COLLATORS = {
    DataMode.TEXT: TextDocumentDataCollator,
    DataMode.REGEN: RegenTextDocumentDataCollator,
    DataMode.PROFILE_RECONSTRUCTION: ProfileTextDocumentDataCollator,
    DataMode.PROFILE_CONDITIONED_REGEN: ProfileConditionedRegenDataCollator,
    DataMode.REPLACEMENT_REGEN: ReplacementRegenDataCollator,
    DataMode.VAE_PROFILE_DDIM: VAEProfileDDIMDataCollator,
}


def _prepare_replacement_children(children, *, objective: str, canvas_slots: int):
    """Reject a too-narrow canvas, then group on the real second-pass length.

    Both are per-cache facts, so they belong to the dataset. Grouping on the
    source length alone would size batches for the first pass and then run the
    longer canvas pass in them.
    """
    for child in children:
        child.validate_canvas_capacity(canvas_slots, objective)
        child.sequence_lengths = child.expanded_sequence_lengths(canvas_slots)


def build_data_bundle(
    data_args,
    tokenizer,
    *,
    mode: DataMode | str = DataMode.TEXT,
    encoder_tokenizer=None,
    catalog=None,
    replacement_objective: str | None = None,
    replacement_canvas_slots: int = 64,
) -> DataBundle:
    """Build a configured dataset and the collator for its explicit contract."""
    catalog = TASKS if catalog is None else catalog
    try:
        mode = DataMode(mode)
    except ValueError as error:
        raise ValueError(f"Unknown data mode {mode!r}") from error
    if mode in {
        DataMode.PROFILE_RECONSTRUCTION,
        DataMode.PROFILE_CONDITIONED_REGEN,
        DataMode.REPLACEMENT_REGEN,
    } and encoder_tokenizer is None:
        # Scratch profile reconstruction deliberately uses Qwen inputs for both
        # sides, but conditioned ReGen always requires a native encoder tokenizer.
        if mode is not DataMode.PROFILE_RECONSTRUCTION:
            raise ValueError("Profile-conditioned ReGen requires encoder_tokenizer")
    if mode is DataMode.VAE_PROFILE_DDIM and encoder_tokenizer is None:
        raise ValueError("Profile DDIM requires encoder_tokenizer")
    dataset = build_dataset(
        data_args,
        # DDIM consumes cached Qwen annotations but must not load or validate a
        # Qwen tokenizer in its ordinary training path.
        tokenizer=None if mode is DataMode.VAE_PROFILE_DDIM else tokenizer,
        encoder_tokenizer=encoder_tokenizer,
        catalog=catalog,
    )
    children = getattr(dataset, "datasets", (dataset,))
    variable_length = [
        getattr(child, "requires_variable_length_objective", False)
        for child in children
    ]
    if mode is DataMode.REPLACEMENT_REGEN:
        if not all(variable_length):
            raise ValueError(
                "The replacement objective needs a dataset that stores its "
                "replacement targets separately from the detection labels; "
                "select data/conditioned=natural_500k, templates or natural_templates."
            )
        if replacement_objective is None:
            raise ValueError(
                "Replacement collation requires model.architecture."
                "replacement_objective to be 'ce' or 'ctc'"
            )
        _prepare_replacement_children(
            children,
            objective=replacement_objective,
            canvas_slots=replacement_canvas_slots,
        )
    elif any(variable_length):
        raise ValueError(
            "This dataset stores variable-length replacement targets separately from "
            "detection labels. Select model.architecture.replacement_objective=ce|ctc; "
            "the aligned trainers cannot consume its replacement objective."
        )
    if mode is DataMode.VAE_PROFILE_DDIM:
        return DataBundle(
            dataset=dataset,
            collator=VAEProfileDDIMDataCollator(
                encoder_tokenizer=encoder_tokenizer,
                profile_keys=resolve_profile_keys(dataset),
            ),
        )
    kwargs = {"tokenizer": tokenizer, "mlm": False}
    if mode in {
        DataMode.PROFILE_RECONSTRUCTION,
        DataMode.PROFILE_CONDITIONED_REGEN,
        DataMode.REPLACEMENT_REGEN,
    }:
        kwargs["encoder_tokenizer"] = encoder_tokenizer
    collator_class = _COLLATORS[mode]
    canvas_max_length = getattr(data_args, "canvas_max_length", None)
    if canvas_max_length is not None:
        # A configured canvas width selects the sampled shared canvas, which is
        # a profile-reconstruction collation contract only.
        if mode is not DataMode.PROFILE_RECONSTRUCTION:
            raise ValueError(
                "canvas_max_length only applies to profile reconstruction; "
                f"got mode {mode.value!r}"
            )
        collator_class = SampledCanvasProfileTextDocumentDataCollator
        kwargs["canvas_max_length"] = int(canvas_max_length)
        kwargs["canvas_padding_multiple"] = int(
            getattr(data_args, "canvas_padding_multiple", 8)
        )
        kwargs["full_canvas_probability"] = float(
            getattr(data_args, "full_canvas_probability", 0.15)
        )
    return DataBundle(dataset=dataset, collator=collator_class(**kwargs))


def get_dataset_and_collator(
    data_args,
    tokenizer,
    *,
    regen: bool = False,
    profile_encoding: bool = False,
    profile_conditioned_regen: bool = False,
    encoder_tokenizer=None,
):
    """Compatibility wrapper for the former boolean-mode construction API."""
    if sum((regen, profile_encoding, profile_conditioned_regen)) > 1:
        raise ValueError("Text collator modes are mutually exclusive")
    if profile_conditioned_regen:
        mode = DataMode.PROFILE_CONDITIONED_REGEN
    elif regen:
        mode = DataMode.REGEN
    elif profile_encoding:
        mode = DataMode.PROFILE_RECONSTRUCTION
    else:
        mode = DataMode.TEXT
    bundle = build_data_bundle(
        data_args,
        tokenizer,
        mode=mode,
        encoder_tokenizer=encoder_tokenizer,
    )
    return bundle.dataset, bundle.collator
