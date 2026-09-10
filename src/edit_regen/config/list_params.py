"""List every overridable config path for a composed run.

    python -m src.edit_regen.config.list_params preset=regen/ctc

Prints one line per setting: the exact path to type on the command line, its
type, its resolved value, and whether Hydra will accept a bare
``path=value`` override or needs the ``+path=value`` form (which is required
whenever no selected YAML file writes the key).

    --all                 include the inherited transformers.TrainingArguments
                          fields under trainer.*
    --filter SUBSTRING    only paths containing SUBSTRING
    --groups              list the selectable config groups and their options
    --config-name NAME    root config to compose (default: train)
"""

from __future__ import annotations

import re
import sys
from collections.abc import Mapping
from dataclasses import fields
from pathlib import Path
from typing import Any

from transformers import TrainingArguments as HFTrainingArguments

from ._argument_constants import CONFIG_DIR
from ._argument_helpers import SECTION_SCHEMAS
from ._argument_parsing import compose_config, config_to_dict
from ._argument_types import TextTrainingArguments

# Inherited Hugging Face settings this project tunes often enough that hiding
# them behind --all is the wrong default. `gradient_accumulation_steps` is
# deliberately absent: Python derives it from trainer.global_train_batch_size.
_NOTABLE_HF_FIELDS = frozenset(
    {
        "max_steps",
        "resume_from_checkpoint",
        "weight_decay",
        "warmup_ratio",
        "max_grad_norm",
        "eval_strategy",
        "eval_steps",
        "save_steps",
        "save_total_limit",
        "gradient_checkpointing",
    }
)

# Fields TextTrainingArguments declares itself, as opposed to the ~180 it
# inherits from Hugging Face. Only these are shown unless --all is passed.
_PROJECT_TRAINING_FIELDS = (
    frozenset(TextTrainingArguments.__annotations__)
    | (
        frozenset(f.name for f in fields(TextTrainingArguments))
        - frozenset(f.name for f in fields(HFTrainingArguments))
    )
    | _NOTABLE_HF_FIELDS
)


# model.architecture and model.backbone share one dataclass; the backbone group
# carries only the checkpoint identity, so every other field of the pair belongs
# under model.architecture and is listed there.
_PRESENT_ONLY_SECTIONS = frozenset({"model.backbone"})

# The pretrained identity is the backbone group's job. An architecture may pin
# it too (vae_profile_ddim does), so show it under model.architecture only when
# that architecture actually sets it.
_PRESENT_ONLY_FIELDS = frozenset(
    {("model.architecture", "model_name_or_path"), ("model.architecture", "revision")}
)


def _section(payload: Mapping[str, Any], path: str) -> Any | None:
    node: Any = payload
    for part in path.split("."):
        if not isinstance(node, Mapping):
            return None
        node = node.get(part)
    return node


def _render(value: Any) -> str:
    text = repr(getattr(value, "value", value))
    return text if len(text) <= 44 else text[:41] + "..."


def _type_name(annotation: Any) -> str:
    text = annotation if isinstance(annotation, str) else getattr(
        annotation, "__name__", str(annotation)
    )
    text = text.replace("tuple[str, ...]", "list[str]")
    # HF annotates several settings as `Enum | str`; the string form is the one
    # a command line can express.
    for enum_form, plain in (
        ("transformers.trainer_utils.SchedulerType | str", "str"),
        ("transformers.trainer_utils.SaveStrategy | str", "str"),
        ("transformers.trainer_utils.IntervalStrategy | str", "str"),
        ("None | str | list[str]", "str | list[str]"),
        ("str | list[str] | None", "str | list[str]"),
    ):
        text = text.replace(enum_form, plain)
    return text


def rows(
    payload: Mapping[str, Any],
    *,
    show_all: bool = False,
) -> tuple[list[tuple[str, str, str, str]], list[str]]:
    """Return (setting rows, names of sections this run does not select)."""
    listed: list[tuple[str, str, str, str]] = []
    unselected: list[str] = []
    for section, schema in SECTION_SCHEMAS.items():
        present = _section(payload, section)
        if present is None:
            unselected.append(section)
            continue
        for field in fields(schema):
            if not field.init or field.name == "name":
                continue
            if field.name not in present and (
                section in _PRESENT_ONLY_SECTIONS
                or (section, field.name) in _PRESENT_ONLY_FIELDS
            ):
                continue
            if (
                section == "trainer"
                and not show_all
                and field.name not in _PROJECT_TRAINING_FIELDS
                and field.name not in present
            ):
                continue
            if field.name in present:
                value, status = present[field.name], "set"
            else:
                value = schema(**{}).__dict__.get(field.name, field.default)
                status = "needs +"
            listed.append(
                (
                    f"{section}.{field.name}",
                    _type_name(field.type),
                    _render(value),
                    status,
                )
            )
    return listed, unselected


_DEFAULTS_GROUP = re.compile(r"^\s*-\s*(?:override\s+)?/?(?P<group>[A-Za-z0-9_/]+):\s")


def group_options(config_dir: Path = CONFIG_DIR) -> dict[str, list[str]]:
    """Return every selectable Hydra group and its options, from the config tree.

    A group is the shallowest directory below ``config_dir`` that either holds
    option files itself or is selected by name in some defaults list. ``preset``
    holds only nested families and is selected as ``preset=regen/ctc``, so its
    options are nested paths; ``data/`` and ``model/`` hold only subdirectories
    and are never selected, so their children are the groups (``data/conditioned``).
    """
    files = [
        path
        for path in sorted(config_dir.rglob("*.yaml"))
        if not any(part.startswith("_") for part in path.relative_to(config_dir).parts)
    ]
    selected = set()
    for path in config_dir.rglob("*.yaml"):
        for line in path.read_text().splitlines():
            match = _DEFAULTS_GROUP.match(line)
            if match and (config_dir / match.group("group")).is_dir():
                selected.add(match.group("group"))
    groups: dict[str, list[str]] = {}
    for path in files:
        relative = path.relative_to(config_dir)
        if len(relative.parts) < 2:
            continue
        for depth in range(1, len(relative.parts)):
            group = "/".join(relative.parts[:depth])
            if group in selected or any(
                not item.name.startswith("_")
                for item in (config_dir / group).glob("*.yaml")
            ):
                break
        groups.setdefault(group, []).append(
            str(Path(*relative.parts[depth:]).with_suffix(""))
        )
    return groups


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    show_all = "--all" in argv
    show_groups = "--groups" in argv
    argv = [item for item in argv if item not in {"--all", "--groups"}]
    needle = None
    config_name = "train"
    overrides = []
    index = 0
    while index < len(argv):
        item = argv[index]
        if item == "--filter" and index + 1 < len(argv):
            needle = argv[index + 1]
            index += 2
        elif item == "--config-name" and index + 1 < len(argv):
            config_name = argv[index + 1]
            index += 2
        elif item.startswith("--"):
            print(__doc__)
            return 2
        else:
            overrides.append(item)
            index += 1

    if show_groups:
        for group, options in sorted(group_options().items()):
            print(f"{group}=")
            for option in options:
                print(f"    {option}")
        return 0

    payload = config_to_dict(compose_config(config_name, overrides))
    listed, unselected = rows(payload, show_all=show_all)
    if needle:
        listed = [row for row in listed if needle in row[0]]

    width = max((len(row[0]) for row in listed), default=0)
    type_width = min(max((len(row[1]) for row in listed), default=0), 18)
    print(f"experiment_name = {payload.get('experiment_name')!r}\n")
    current = None
    for path, type_name, value, status in listed:
        section = path.rsplit(".", 1)[0]
        if section != current:
            if current is not None:
                print()
            current = section
        marker = "" if status == "set" else "  needs +"
        print(f"  {path:<{width}}  {type_name:<{type_width}}  {value}{marker}")

    if not show_all and any(row[0].startswith("trainer.") for row in listed):
        hidden = len(
            [
                f
                for f in fields(TextTrainingArguments)
                if f.init and f.name not in _PROJECT_TRAINING_FIELDS
            ]
        )
        print(
            f"\n  +{hidden} inherited transformers.TrainingArguments fields under "
            "trainer.* (--all to show)"
        )
    if unselected:
        print("\nNot selected by this run (add with a group selection, e.g. +model/vae=base):")
        for section in unselected:
            print(f"  {section}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
