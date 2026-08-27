"""Evaluate ReGen copy/edit decisions on freshly rendered synthetic PII stories."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.edit_regen.data.collator import RegenTextDocumentDataCollator
from src.edit_regen.data.synthetic_pii import SyntheticPIIEvaluationDataset
from src.edit_regen.models.regen import _label_masks


@dataclass
class CopyEditMetrics:
    """Token-level confusion counts with edit treated as the positive class."""

    true_positives: int = 0
    true_negatives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    sample_count: int = 0

    @staticmethod
    def _rate(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    @property
    def edit_count(self) -> int:
        return self.true_positives + self.false_negatives

    @property
    def copy_count(self) -> int:
        return self.true_negatives + self.false_positives

    @property
    def token_count(self) -> int:
        return self.edit_count + self.copy_count

    @property
    def tpr(self) -> float | None:
        return self._rate(self.true_positives, self.edit_count)

    @property
    def fnr(self) -> float | None:
        return self._rate(self.false_negatives, self.edit_count)

    @property
    def tnr(self) -> float | None:
        return self._rate(self.true_negatives, self.copy_count)

    @property
    def fpr(self) -> float | None:
        return self._rate(self.false_positives, self.copy_count)

    def update(
        self,
        *,
        predicted_copy: torch.Tensor,
        copy_mask: torch.Tensor,
        edit_mask: torch.Tensor,
    ) -> None:
        """Accumulate one batch of operation predictions and ground truth."""
        if not (predicted_copy.shape == copy_mask.shape == edit_mask.shape):
            raise ValueError("Prediction and target masks must have matching shapes.")
        self.false_negatives += int((predicted_copy & edit_mask).sum().item())
        self.true_positives += int((~predicted_copy & edit_mask).sum().item())
        self.false_positives += int((~predicted_copy & copy_mask).sum().item())
        self.true_negatives += int((predicted_copy & copy_mask).sum().item())
        self.sample_count += int(predicted_copy.shape[0])

    def to_dict(self) -> dict[str, int | float | None]:
        """Return counts and rates in a JSON-serializable mapping."""
        return {
            **asdict(self),
            "edit_count": self.edit_count,
            "copy_count": self.copy_count,
            "token_count": self.token_count,
            "tpr": self.tpr,
            "tnr": self.tnr,
            "fpr": self.fpr,
            "fnr": self.fnr,
        }


@torch.inference_mode()
def evaluate_regen_copy_gate(
    *,
    model,
    dataset,
    collator,
    device: torch.device | str,
    batch_size: int = 16,
    dataloader_num_workers: int = 1,
    copy_threshold: float = 0.5,
    show_progress: bool = True,
) -> CopyEditMetrics:
    """Evaluate copy/edit decisions produced by ``RegenLM.generate``."""
    batch_size = int(batch_size)
    dataloader_num_workers = int(dataloader_num_workers)
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if dataloader_num_workers < 0:
        raise ValueError("dataloader_num_workers must be non-negative")
    if not 0.0 <= copy_threshold <= 1.0:
        raise ValueError("copy_threshold must be between 0 and 1")

    copy_token_id = getattr(model, "copy_token_id", None)
    if copy_token_id is None:
        raise ValueError("ReGen evaluation requires model.copy_token_id")
    unembedding = model.get_output_embeddings()
    vocab_size = getattr(unembedding, "out_features", None)
    if vocab_size is None:
        raise ValueError("ReGen evaluation requires an output embedding vocabulary")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=dataloader_num_workers,
        collate_fn=collator,
        pin_memory=torch.cuda.is_available(),
    )
    device = torch.device(device)
    metrics = CopyEditMetrics()
    model.eval()

    for batch in tqdm(loader, desc="Evaluating ReGen gate", disable=not show_progress):
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        generation = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            copy_threshold=copy_threshold,
        )
        predicted_ids = getattr(generation, "predicted_ids", None)
        if predicted_ids is None or predicted_ids.shape != labels.shape:
            raise ValueError(
                "ReGen generation must return predicted_ids matching the labels"
            )
        copy_mask, edit_mask = _label_masks(
            labels=labels,
            attention_mask=attention_mask,
            vocab_size=int(vocab_size),
            copy_token_id=int(copy_token_id),
        )
        metrics.update(
            predicted_copy=predicted_ids.eq(int(copy_token_id)),
            copy_mask=copy_mask,
            edit_mask=edit_mask,
        )
    return metrics


@dataclass(frozen=True)
class _SyntheticTask:
    name: str
    stories_path: str
    profiles_path: str
    configured_seed: int


def _resolve_synthetic_task(
    data_args, dataset_configs: Mapping[str, Any]
) -> _SyntheticTask:
    task_names = [
        name.strip() for name in str(data_args.tasks).split(",") if name.strip()
    ]
    if len(task_names) != 1:
        raise ValueError("ReGen evaluation requires exactly one configured task")
    task_name = task_names[0]
    task_config = dataset_configs.get(task_name)
    if not isinstance(task_config, Mapping):
        raise KeyError(f"Dataset task {task_name!r} was not found")
    missing = [
        name for name in ("stories_path", "profiles_path") if not task_config.get(name)
    ]
    if missing:
        raise ValueError(f"Dataset task {task_name!r} is missing {missing}")
    return _SyntheticTask(
        name=task_name,
        stories_path=str(task_config["stories_path"]),
        profiles_path=str(task_config["profiles_path"]),
        configured_seed=int(task_config.get("seed", 123)),
    )


def evaluate_configured_regen(
    *,
    method: str,
    model_name: str,
    dataset_task: str | None = None,
    target_ckpt_path: str | None = None,
    seed: int = 42,
    batch_size: int = 16,
    dataloader_num_workers: int = 1,
    copy_threshold: float = 0.5,
    num_samples: int | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Load a configured ReGen checkpoint and evaluate one dataset task."""
    from src.edit_regen import models
    from src.edit_regen.data.registry import DATASETS, instantiate_task
    from src.edit_regen.text_config import (
        args_from_config,
        infer_model_max_length,
        resolve_named_config,
    )
    from src.edit_regen.utils import model_device, set_seed

    model_args, data_args, training_args = args_from_config(method, model_name)
    seed = int(seed)
    task = None
    task_config = None
    if dataset_task is None:
        task = _resolve_synthetic_task(data_args, DATASETS)
        if seed == task.configured_seed:
            raise ValueError(
                f"Evaluation seed {seed} matches the configured cache seed; choose "
                "a different seed to rematch story templates and profiles."
            )
    else:
        task_config = DATASETS.get(dataset_task)
        if not isinstance(task_config, Mapping):
            raise KeyError(f"Dataset task {dataset_task!r} was not found")
    if target_ckpt_path is not None:
        model_args.pretrained_ckpt_path = target_ckpt_path

    set_seed(seed)
    model, tokenizer = models.load_model_and_tokenizer(model_args, training_args)
    device = model_device()
    model = model.to(device)
    try:
        model.gradient_checkpointing_disable()
    except Exception:
        pass
    model.eval()
    model.config.use_cache = True
    configured_training_args = resolve_named_config(method, model_name).get(
        "training_args", {}
    )
    requested_model_max_length = configured_training_args.get("model_max_length", 4096)
    model_max_length = infer_model_max_length(
        model=model,
        tokenizer=tokenizer,
        requested_length=requested_model_max_length,
    )
    if task_config is None:
        dataset = SyntheticPIIEvaluationDataset(
            args=data_args,
            tokenizer=tokenizer,
            stories_path=task.stories_path,
            profiles_path=task.profiles_path,
            seed=seed,
            max_length=model_max_length,
            num_samples=num_samples,
        )
        dataset_metadata = {
            "task": task.name,
            "stories_path": task.stories_path,
            "profiles_path": task.profiles_path,
            "configured_seed": task.configured_seed,
        }
    else:
        dataset = instantiate_task(
            dataset_task,
            args=data_args,
            tokenizer=tokenizer,
            max_length=model_max_length,
            num_samples=num_samples,
        )
        dataset_metadata = {
            "task": dataset_task,
            "dataset_name": task_config.get("dataset_name"),
            "subset": task_config.get("subset"),
            "split": task_config.get("split"),
            "sample_count": len(dataset),
            "skipped_record_count": getattr(dataset, "skipped_record_count", 0),
        }
    collator = RegenTextDocumentDataCollator(tokenizer=tokenizer, mlm=False)
    metrics = evaluate_regen_copy_gate(
        model=model,
        dataset=dataset,
        collator=collator,
        device=device,
        batch_size=batch_size,
        dataloader_num_workers=dataloader_num_workers,
        copy_threshold=copy_threshold,
        show_progress=show_progress,
    )
    return {
        "schema_version": 1,
        "evaluator": "regen_copy_edit",
        "method": method,
        "model_name": model_name,
        "base_model": model_args.model_name_or_path,
        "checkpoint_path": model_args.pretrained_ckpt_path,
        "dataset": dataset_metadata,
        "evaluation": {
            "seed": seed,
            "copy_threshold": copy_threshold,
            "batch_size": batch_size,
            "num_samples": num_samples,
            "model_max_length": model_max_length,
        },
        "metrics": metrics.to_dict(),
    }


def _format_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6f}"


def _print_results(result: Mapping[str, Any]) -> None:
    metrics = result["metrics"]
    print(
        " ".join(
            (
                f"TP={metrics['true_positives']}",
                f"TN={metrics['true_negatives']}",
                f"FP={metrics['false_positives']}",
                f"FN={metrics['false_negatives']}",
            )
        )
    )
    print(
        " ".join(
            (
                f"TPR={_format_rate(metrics['tpr'])}",
                f"TNR={_format_rate(metrics['tnr'])}",
                f"FPR={_format_rate(metrics['fpr'])}",
                f"FNR={_format_rate(metrics['fnr'])}",
            )
        )
    )


def _output_path(
    output_dir: str,
    model_name: str,
    checkpoint_path: str | None,
    dataset_task: str | None,
) -> Path:
    run_name = model_name
    if checkpoint_path:
        checkpoint = Path(checkpoint_path)
        run_name = checkpoint.parent.name or checkpoint.stem
    evaluation_name = dataset_task or "fresh_synthetic"
    return Path(output_dir) / run_name / f"{evaluation_name}_copy_edit_metrics.json"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True)
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--dataset_task")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--target_ckpt_path")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--dataloader_num_workers", type=int, default=1)
    parser.add_argument("--copy_threshold", type=float, default=0.5)
    parser.add_argument("--num_samples", type=int)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = evaluate_configured_regen(
        method=args.method,
        model_name=args.model_name,
        dataset_task=args.dataset_task,
        target_ckpt_path=args.target_ckpt_path,
        seed=args.seed,
        batch_size=args.batch_size,
        dataloader_num_workers=args.dataloader_num_workers,
        copy_threshold=args.copy_threshold,
        num_samples=args.num_samples,
    )
    _print_results(result)
    output_path = _output_path(
        args.output_dir,
        args.model_name,
        result["checkpoint_path"],
        args.dataset_task,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fd:
        json.dump(result, fd, indent=2, sort_keys=True, allow_nan=False)
        fd.write("\n")
    print(f"Saved evaluation results to {output_path}")


if __name__ == "__main__":
    main()
