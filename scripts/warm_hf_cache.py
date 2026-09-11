"""Fetch every pinned model and evaluation file an offline run will read.

A compute node without outbound network can only use what the Hugging Face
cache already holds, so run this where there *is* network -- a login node --
with ``HF_HOME`` pointing at the cache the job will read, and set
``HF_HUB_OFFLINE=1`` for the job itself.

``load_dataset`` is not a substitute. ``mks-logic/SPY`` ships an ``SPY.py``
loading script, which ``datasets`` 5 refuses to run, and every evaluation task
pins its own revision and reads the raw files itself (see
:mod:`src.edit_regen.data.external_pii`). This walks the task catalog instead,
so it stays correct when a task's revision or file list changes.

    python -m scripts.warm_hf_cache            # what the gate evaluations read
    python -m scripts.warm_hf_cache --all      # every external corpus in the catalog
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from typing import Any

from huggingface_hub import hf_hub_download, snapshot_download

from src.edit_regen.config.arguments import (
    MODERNBERT_REPOSITORY,
    MODERNBERT_REVISION,
    QWEN_REPOSITORY,
    QWEN_REVISION,
)
from src.edit_regen.data.registry import load_task_catalog
from src.edit_regen.evaluation.regen.gate import (
    DETECTION_TASKS,
    HOLDOUT_TASK,
    VALIDATION_TASK,
)

EXTERNAL_TARGETS = (
    "src.edit_regen.data.pii_masking.AI4PrivacyEvalDataset",
    "src.edit_regen.data.spy.SPYEvalDataset",
    "src.edit_regen.data.profiles.evaluation.PrivasisEvalDataset",
)
GATE_TASKS = (VALIDATION_TASK, HOLDOUT_TASK, *DETECTION_TASKS)


def task_files(config: Mapping[str, Any]) -> list[str]:
    """The repository files one task reads, named the way its loader names them."""
    if config.get("data_files"):
        return list(config["data_files"])
    if config.get("data_file"):
        return [str(config["data_file"])]
    # PrivasisEvalDataset derives the filename from its subset and split.
    split = str(config.get("split", "train"))
    split_name = "valid" if split == "validation" else split
    return [f"{config['subset']}_{split_name}.parquet"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true",
                        help="every external corpus in the catalog, not just the gate tasks")
    parser.add_argument("--streaming", action="store_true",
                        help="also fetch the files of tasks that stream them at load time")
    parser.add_argument("--dry-run", action="store_true", help="list what would be fetched")
    args = parser.parse_args()

    catalog = load_task_catalog()
    tasks = sorted(catalog) if args.all else list(GATE_TASKS)
    wanted: dict[tuple[str, str], set[str]] = {}
    for task in tasks:
        config = catalog[task]
        if config.get("_target_") not in EXTERNAL_TARGETS:
            continue
        if config.get("streaming") and not args.streaming:
            # Reads row groups over the network at load time; the whole file is
            # a large download that an offline run needs but nothing else does.
            print(f"skip  {task}: streams at load time (--streaming to fetch it)")
            continue
        key = (str(config["dataset_name"]), str(config["revision"]))
        wanted.setdefault(key, set()).update(task_files(config))

    for (repository, revision), files in sorted(wanted.items()):
        for filename in sorted(files):
            print(f"data  {repository}@{revision[:8]}  {filename}")
            if not args.dry_run:
                hf_hub_download(repo_id=repository, filename=filename,
                                repo_type="dataset", revision=revision)
    for repository, revision in (
        (QWEN_REPOSITORY, QWEN_REVISION),
        (MODERNBERT_REPOSITORY, MODERNBERT_REVISION),
    ):
        print(f"model {repository}@{revision[:8]}")
        if not args.dry_run:
            snapshot_download(repo_id=repository, revision=revision)


if __name__ == "__main__":
    main()
