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
    num_samples: int | None = None,
) -> ConcatDataset:
    """Concatenate the configured tasks, each at the size the task names.

    ``num_samples`` is for a caller sizing a *cohort* -- the held-out split
    under ``data.eval_num_samples``, an evaluation entry point's own cap -- and
    it applies per task, so a cohort drawn from several tasks keeps the
    corpus's mixture. Training never passes it: a training task's size is on
    the task entry, where it is part of the corpus's identity.
    """
    catalog = TASKS if catalog is None else catalog
    datasets = [
        instantiate_task(
            name,
            args=args,
            tokenizer=tokenizer,
            encoder_tokenizer=encoder_tokenizer,
            registry=catalog,
            num_samples=num_samples,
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
    DataMode.VAE_PROFILE_DDIM: VAEProfileDDIMDataCollator,
}


def build_data_bundle(
    data_args,
    tokenizer,
    *,
    mode: DataMode | str = DataMode.TEXT,
    encoder_tokenizer=None,
    catalog=None,
    upsample_factor: int | None = None,
    profile_prefix: bool = False,
    num_samples: int | None = None,
) -> DataBundle:
    """Build a configured dataset and the collator for its explicit contract.

    A cache that stores variable-length replacement targets beside its
    detection labels is checked against the model's ``upsample_factor``: the
    cache records the widest factor any of its edits needs. ``profile_prefix``
    is whether the model reads the target profile as tokens of the row itself;
    a paired cache must have been built the same way, or the profile would be
    trained as document (or the document read as profile). ``num_samples`` caps
    each task, for a caller building a cohort rather than naming a corpus (see
    :func:`build_dataset`).
    """
    catalog = TASKS if catalog is None else catalog
    try:
        mode = DataMode(mode)
    except ValueError as error:
        raise ValueError(f"Unknown data mode {mode!r}") from error
    # Scratch profile reconstruction deliberately uses Qwen inputs for both
    # sides, and a non-conditioned ReGen reads the caches' encoder column not at
    # all, so neither mode needs an encoder tokenizer; the collators drop or
    # mirror the encoder fields accordingly.
    if mode is DataMode.VAE_PROFILE_DDIM and encoder_tokenizer is None:
        raise ValueError("Profile DDIM requires encoder_tokenizer")
    dataset = build_dataset(
        data_args,
        # DDIM consumes cached Qwen annotations but must not load or validate a
        # Qwen tokenizer in its ordinary training path.
        tokenizer=None if mode is DataMode.VAE_PROFILE_DDIM else tokenizer,
        encoder_tokenizer=encoder_tokenizer,
        catalog=catalog,
        num_samples=num_samples,
    )
    children = getattr(dataset, "datasets", (dataset,))
    edit_span_children = [
        child for child in children if getattr(child, "carries_edit_spans", False)
    ]
    if edit_span_children and mode is not DataMode.PROFILE_CONDITIONED_REGEN:
        raise ValueError(
            "This dataset stores variable-length replacement targets beside its "
            "detection labels; only profile-conditioned ReGen consumes them"
        )
    if upsample_factor is not None:
        for child in edit_span_children:
            child.validate_upsample_factor(upsample_factor)
    for child in edit_span_children:
        if bool(getattr(child, "profile_prefix", False)) != bool(profile_prefix):
            raise ValueError(
                f"{type(child).__name__} at {getattr(child, 'cache_path', '?')} "
                f"{'carries' if not profile_prefix else 'does not carry'} the target "
                "profile inside input_ids, but the model "
                f"{'does not read' if not profile_prefix else 'reads'} it there; "
                "select the cache built for this architecture"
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
