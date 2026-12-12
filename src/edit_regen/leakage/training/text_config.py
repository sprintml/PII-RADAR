"""Arguments and the model-config registry of the leakage LLM training.

Ported from multimodal_memorization's ``src/onion_scrub/text_config.py`` and the
parts of ``src/moka/configs/unified_config.py`` it relied on. A run is named by
``--method`` (a YAML file ``config/leakage/models/<method>.yaml``) and
``--config`` (an entry in it). An entry names one of the file's ``defaults``
blocks and adds its own ``model_args`` / ``data_args`` / ``training_args``::

    defaults:
      olmo_base:
        model_args: {llm_name: default_olmo2, model_name_or_path: allenai/OLMo-2-0425-1B}
        training_args: {learning_rate: 1.0e-5, ...}
    olmo_long_stories_presidio_ref:
      default: olmo_base
      data_args: {tasks: long_stories_presidio_ref}

Precedence is command line > config entry > its defaults block > dataclass
default. (The source overwrote a command-line value with the YAML one whenever
it equalled the dataclass default; here an explicitly passed flag always wins.)
"""

# No ``from __future__ import annotations``: HfArgumentParser reads these
# dataclasses' field types at runtime.
import copy
import json
import os
from dataclasses import asdict, dataclass, field, fields
from functools import cache
from pathlib import Path
from typing import Any, Optional

import transformers
import yaml

from src.edit_regen.leakage.paths import CONFIG_ROOT

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
MODEL_CONFIG_DIR = CONFIG_ROOT / "models"
SECTIONS = ("model_args", "data_args", "training_args")

_MODEL_MAX_LENGTH_SENTINEL = 1_000_000
_DEFAULT_MODEL_MAX_LENGTH = 4096


@dataclass
class GeneralArgs:
    config: Optional[str] = field(
        default=None, metadata={"help": "Entry of the method's YAML file."}
    )
    method: Optional[str] = field(
        default=None,
        metadata={"help": "YAML file name under config/leakage/models/, no suffix."},
    )


@dataclass
class TextModelArguments:
    model_name_or_path: Optional[str] = field(default=None)
    llm_name: Optional[str] = field(
        default=None,
        metadata={"help": "Key of models.model_to_llm_for_causal_cls."},
    )
    pretrained_ckpt_path: Optional[str] = field(
        default=None,
        metadata={"help": "non_lora_trainables.bin loaded over the base weights."},
    )


@dataclass
class TextDataArguments:
    tasks: Optional[str] = field(
        default=None,
        metadata={"help": "Comma-separated dataset task names (config/leakage/datasets)."},
    )
    reference_idx: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "Which half of the reference split to train on. Indices 2k and "
                "2k+1 are complementary halves of one random split of the story "
                "IDs (seed 42 + k)."
            )
        },
    )
    num_samples: Optional[int] = field(default=None)
    is_test: bool = field(default=False)


@dataclass
class TextTrainingArguments(transformers.TrainingArguments):
    model_max_length: int = field(
        default=_DEFAULT_MODEL_MAX_LENGTH,
        metadata={"help": "Token cap per document (also capped by the model)."},
    )
    cache_dir: Optional[str] = field(default=None)
    # The datasets return whole story records beside input_ids; the collator
    # keeps the non-model fields apart, so nothing must be dropped before it.
    remove_unused_columns: bool = field(default=False)
    optim: str = field(default="adamw_torch")
    save_full_model_every_epochs: int = field(
        default=0,
        metadata={
            "help": "If > 0, write epoch_<k>/non_lora_trainables.bin every k epochs."
        },
    )
    save_full_model_at_epochs: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Comma-separated epochs that also write "
                "epoch_<k>/non_lora_trainables.bin, e.g. '10,15'."
            )
        },
    )

    def full_model_save_epochs(self) -> tuple[int, ...]:
        if not self.save_full_model_at_epochs:
            return ()
        return tuple(
            int(epoch)
            for epoch in str(self.save_full_model_at_epochs).split(",")
            if epoch.strip()
        )


_DATACLASS_OF_SECTION = {
    "model_args": TextModelArguments,
    "data_args": TextDataArguments,
    "training_args": TextTrainingArguments,
}


# --------------------------------------------------------------------------- #
# Model-config registry
# --------------------------------------------------------------------------- #


def available_methods() -> list[str]:
    """Method names, i.e. the YAML files under config/leakage/models."""
    return sorted(
        path.stem for path in (REPOSITORY_ROOT / MODEL_CONFIG_DIR).glob("*.yaml")
    )


@cache
def _load_method_config(method: str) -> dict:
    path = REPOSITORY_ROOT / MODEL_CONFIG_DIR / f"{method}.yaml"
    if not path.is_file():
        raise KeyError(
            f"Unknown method {method!r}: no {MODEL_CONFIG_DIR / (method + '.yaml')}. "
            f"Available: {available_methods()}"
        )
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_method_config(method: str) -> dict:
    """The raw YAML of one method (a copy, safe to modify)."""
    return copy.deepcopy(_load_method_config(method))


def _merge(parent: dict, child: dict) -> dict:
    """Deep-merge child over parent without modifying either."""
    merged = copy.deepcopy(parent)
    for key, value in child.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def resolve_config(method: str, config_name: str) -> dict[str, dict[str, Any]]:
    """Merge one entry over its defaults block: ``{section: {field: value}}``."""
    method_cfg = _load_method_config(method)
    if config_name == "defaults" or config_name not in method_cfg:
        entries = sorted(name for name in method_cfg if name != "defaults")
        raise KeyError(
            f"Config {config_name!r} not found in method {method!r}. "
            f"Available: {entries}"
        )
    entry = dict(method_cfg[config_name] or {})
    default_name = entry.pop("default", None)
    if default_name is not None:
        defaults = method_cfg.get("defaults") or {}
        if default_name not in defaults:
            raise KeyError(
                f"{method}/{config_name} names default {default_name!r}, which "
                f"is not in the file's defaults: {sorted(defaults)}"
            )
        entry = _merge(defaults[default_name], entry)

    unknown_sections = set(entry) - set(SECTIONS)
    if unknown_sections:
        raise ValueError(
            f"{method}/{config_name}: unknown sections {sorted(unknown_sections)}; "
            f"expected {list(SECTIONS)}"
        )
    resolved = {section: dict(entry.get(section) or {}) for section in SECTIONS}
    for section, values in resolved.items():
        known = {f.name for f in fields(_DATACLASS_OF_SECTION[section])}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(
                f"{method}/{config_name}: unknown {section} keys {unknown}"
            )
    return resolved


def args_from_config(
    method: str, config_name: str
) -> tuple[TextModelArguments, TextDataArguments, TextTrainingArguments]:
    """Build the three argument objects of one config without a command line.

    For inference: the model, its tokenizer and dtype (``training_args.bf16``)
    come out exactly as in training. ``training_args.output_dir`` is left unset.
    """
    resolved = resolve_config(method, config_name)
    return (
        TextModelArguments(**resolved["model_args"]),
        TextDataArguments(**resolved["data_args"]),
        TextTrainingArguments(**resolved["training_args"]),
    )


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #


def _parser() -> transformers.HfArgumentParser:
    return transformers.HfArgumentParser(
        (GeneralArgs, TextModelArguments, TextDataArguments, TextTrainingArguments)
    )


def parse_args(
    args: Optional[list[str]] = None,
) -> tuple[TextModelArguments, TextDataArguments, TextTrainingArguments]:
    """Parse ``--method/--config`` plus any argument overrides."""
    general, _ = transformers.HfArgumentParser(GeneralArgs).parse_args_into_dataclasses(
        args=args, return_remaining_strings=True
    )
    if general.method is None or general.config is None:
        raise ValueError("Pass both --method <yaml name> and --config <entry name>.")
    resolved = resolve_config(general.method, general.config)

    parser = _parser()
    # The config's values become argparse defaults, so a flag given on the
    # command line still wins. argparse converts string defaults with the
    # field's type, so YAML strings such as "1e-5" are parsed as on the CLI.
    parser.set_defaults(
        **{key: value for section in resolved.values() for key, value in section.items()}
    )
    _, model_args, data_args, training_args = parser.parse_args_into_dataclasses(
        args=args
    )

    if training_args.process_index == 0:
        print(f"method={general.method} config={general.config}")
        print("model_args:", model_args)
        print("data_args:", data_args)
        print("training_args:", training_args)
        save_args(model_args, data_args, training_args, general=general)
    return model_args, data_args, training_args


def save_args(model_args, data_args, training_args, general=None) -> None:
    """Write ``<output_dir>/saved_config.json`` (the source's layout)."""
    saved_config = {
        "model_args": asdict(model_args),
        "data_args": asdict(data_args),
        "training_args": training_args.to_dict(),
    }
    if general is not None:
        saved_config["general_args"] = asdict(general)
    os.makedirs(training_args.output_dir, exist_ok=True)
    path = os.path.join(training_args.output_dir, "saved_config.json")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(saved_config, indent=4, default=str))


# --------------------------------------------------------------------------- #
# Sequence length
# --------------------------------------------------------------------------- #


def _coerce_max_length(value: Optional[Any]) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        length = int(value)
    except (TypeError, ValueError):
        return None
    if length <= 0 or length >= _MODEL_MAX_LENGTH_SENTINEL:
        return None
    return length


def infer_model_max_length(
    model: Any,
    tokenizer: Optional[Any] = None,
    requested_length: Optional[int] = None,
    fallback_length: int = _DEFAULT_MODEL_MAX_LENGTH,
    default_requested_length: Optional[int] = None,
) -> int:
    """The requested length, capped by the model's and tokenizer's limits."""
    config = getattr(model, "config", None)
    if config is None:
        config = getattr(getattr(model, "module", None), "config", None)

    candidates = []
    if config is not None:
        for key in ("max_position_embeddings", "n_positions", "seq_length", "n_ctx"):
            value = _coerce_max_length(getattr(config, key, None))
            if value is not None:
                candidates.append(value)

    if tokenizer is not None:
        token_limit = _coerce_max_length(tokenizer.model_max_length)
        if token_limit is not None:
            candidates.append(token_limit)

    inferred_max_length = min(candidates) if candidates else None
    explicit = _coerce_max_length(requested_length)
    if default_requested_length is not None and explicit == default_requested_length:
        explicit = None
    if explicit is None:
        resolved = inferred_max_length
    else:
        resolved = explicit
        if inferred_max_length is not None and explicit > inferred_max_length:
            resolved = inferred_max_length
    if resolved is None:
        resolved = fallback_length
    return resolved


__all__ = [
    "GeneralArgs",
    "MODEL_CONFIG_DIR",
    "TextDataArguments",
    "TextModelArguments",
    "TextTrainingArguments",
    "args_from_config",
    "available_methods",
    "infer_model_max_length",
    "load_method_config",
    "parse_args",
    "resolve_config",
    "save_args",
]
