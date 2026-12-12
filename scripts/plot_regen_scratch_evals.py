#!/usr/bin/env python3
"""Regenerate the lightweight ReGen evaluation heatmaps.

Usage:
    python scripts/plot_regen_scratch_evals.py
    python scripts/plot_regen_scratch_evals.py --eval-root outputs/evaluation \
        --output outputs/plots/regen_scratch_evals --threshold 0.5

The input is the JSON written by ``src.edit_regen.evaluation.regen``.  No
checkpoint, tokenizer, GPU, or W&B connection is needed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_TASKS = [
    "ai4privacy_english_10k_holdout",
    "ai4privacy_pii_masking_300k_english_validation",
    "ai4privacy_pii_masking_300k_validation",
    "privasis_zero_corpus_10k",
    "privasis_zero_hard_validation",
    "privasis_zero_vanilla_validation",
    "spy_legal_questions",
    "spy_medical_consultations",
]

# Edit this list to control the rendered columns. Set it to None to render all
# available checkpoints. Comment/uncomment entries as needed, then run the
# script without any arguments.
# RENDER_MODELS = None
RENDER_MODELS = [
    # "regen_warmed_up",
    # "regen_text_mult_ip_10",
    # "regen_text_fft",
    # "regen_text_profile_ctc_multilingual_300k",
    # "regen_mult_300k_eq",
    # "regen_text_profile_ctc_multilingual_300k_lora",
    # "regen_mult_300k_lora_eq",
    # "regen_text_fft_0.9",
    # "regen_text_profile_ctc_multilingual_300k_0.9",
    # "regen_mult_300k_eq_0.9",
    # "regen_text_profile_ctc_multilingual_300k_lora_0.9",
    # "regen_mult_300k_lora_eq_0.9",
    "regen_mult_300k_lora_new",
    # "regen_mult_300k_lora_eq_new",
    # "regen_text_profile_ctc_multilingual",
    # "regen_text_profile_ctc_multilingual_lora",
    # "regen_text_profile_ctc_multilingual_lora_eq",
    # "regen_text_up10_ip_4x_mult",
    # "mult_300k_lora8",
    "mult_300k_lora8_2x",
    "mult_lora8_2x",
    "mult_300k_lora_2x_edit",
    "mult_lora_2x",
    "mult_lora8_10x",
    "mult_lora8_10x_2k",
]


def read_inputs(root: Path, tasks: list[str] | None, threshold: float):
    paths = sorted(root.glob("*/*_detection_metrics.json"))
    if tasks:
        wanted = set(tasks)
        paths = [p for p in paths if p.stem.removesuffix("_detection_metrics") in wanted]
    data = {}
    for path in paths:
        task = path.stem.removesuffix("_detection_metrics")
        try:
            payload = json.loads(path.read_text())
            candidates = payload.get("thresholds", [])
            row = min(candidates, key=lambda x: abs(float(x["copy_threshold"]) - threshold))
            data.setdefault(task, {})[path.parent.name] = row
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Could not read {path}: {exc}") from exc
    if not data:
        raise FileNotFoundError(f"No *_detection_metrics.json files found under {root}")
    return data


def model_order(data, requested=None):
    available = sorted({model for task in data.values() for model in task})
    if not requested:
        return available
    missing = [model for model in requested if model not in available]
    if missing:
        raise ValueError(
            "Unknown model/checkpoint column(s): " + ", ".join(missing)
            + "\nAvailable columns: " + ", ".join(available)
        )
    # Preserve the order supplied on the command line.
    return list(dict.fromkeys(requested))


def heatmap(ax, values, rows, cols, title, *, cmap="Blues", vmin=0, vmax=1,
            annotate=True, colorbar=True):
    arr = np.asarray(values, dtype=float)
    im = ax.imshow(np.ma.masked_invalid(arr), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_title(title)
    ax.set_xticks(range(len(cols)), cols, rotation=28, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            if np.isfinite(arr[i, j]) and annotate:
                ax.text(j, i, f"{arr[i, j]:.2f}", ha="center", va="center",
                        color="white" if arr[i, j] > 0.58 else "black", fontsize=8)
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
    if colorbar:
        ax.figure.colorbar(im, ax=ax, fraction=.046, pad=.04, label="score")


def save_dataset_plots(data, models, out: Path):
    for task, by_model in data.items():
        types = sorted({t for row in by_model.values() for t in row.get("pii_type_metrics", {})})
        if not types:
            continue
        values, labels = [], []
        for pii in types:
            samples = sum(int(by_model.get(m, {}).get("pii_type_metrics", {}).get(pii, {}).get("sample_count", 0)) for m in models)
            labels.append(f"{pii} (n={samples})")
            values.append([by_model.get(m, {}).get("pii_type_metrics", {}).get(pii, {}).get("recall", np.nan) for m in models])
        fig, ax = plt.subplots(figsize=(max(7, 1.45 * len(models)), max(2.6, .42 * len(types) + 1.2)))
        heatmap(ax, values, labels, models, f"Per-type recall — {task}", colorbar=True)
        fig.tight_layout(); fig.savefig(out / f"{task}.png", dpi=180); plt.close(fig)


def save_summary(data, models, out: Path):
    tasks = sorted(data)
    metrics = ["precision", "recall", "f1"]
    fig, axes = plt.subplots(1, 3, figsize=(max(13, 2.1 * len(models)), max(5, .52 * len(tasks) + 1.8)), sharey=True)
    for ax, metric in zip(axes, metrics):
        values = [[data[t].get(m, {}).get(metric, np.nan) for m in models] for t in tasks]
        avg = np.nanmean(values, axis=0)
        values.append(avg)
        heatmap(ax, values, tasks + ["AVERAGE"], models, metric, colorbar=ax is axes[-1])
        ax.axhline(len(tasks) - .5, color="black", linewidth=1.5)
    # With sharey=True, changing tick labels on a later axis also changes the
    # first axis. Set the benchmark labels only after all three panels exist.
    axes[0].set_yticks(range(len(tasks) + 1), tasks + ["AVERAGE"])
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False)
    fig.suptitle("Dataset-level precision / recall / F1 across checkpoints", y=1.01)
    fig.tight_layout(); fig.savefig(out / "dataset_level_precision_recall_f1.png", dpi=180, bbox_inches="tight"); plt.close(fig)

    types = sorted({t for by_model in data.values() for row in by_model.values() for t in row.get("pii_type_metrics", {})})
    values = []
    for pii in types:
        per_model = []
        for m in models:
            recalls, weights = [], []
            for by_model in data.values():
                entry = by_model.get(m, {}).get("pii_type_metrics", {}).get(pii)
                if entry:
                    recalls.append(float(entry["recall"])); weights.append(int(entry.get("sample_count", 1)))
            per_model.append(np.average(recalls, weights=weights) if recalls else np.nan)
        values.append(per_model)
    fig, ax = plt.subplots(figsize=(max(7, 1.45 * len(models)), max(4, .34 * len(types) + 1.5)))
    heatmap(ax, values, types, models, "Per-type recall (weighted average across datasets)", colorbar=True)
    fig.tight_layout(); fig.savefig(out / "dataset_level_recall_NAIVE_per_type_avg.png", dpi=180); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-root", type=Path, default=Path("outputs/evaluation"))
    parser.add_argument("--output", type=Path, default=Path("outputs/plots/regen_scratch_evals"))
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--task", action="append", dest="tasks", help="Limit to a task; repeatable")
    parser.add_argument(
        "--model", action="append", dest="models",
        help="Render only this checkpoint column; repeatable (default: all columns)",
    )
    parser.add_argument(
        "--models",
        dest="models_csv",
        help="Comma-separated checkpoint columns, equivalent to repeated --model",
    )
    args = parser.parse_args()
    data = read_inputs(args.eval_root, args.tasks or DEFAULT_TASKS, args.threshold)
    requested_models = list(RENDER_MODELS or [])
    requested_models.extend(args.models or [])
    if args.models_csv:
        requested_models.extend(part.strip() for part in args.models_csv.split(",") if part.strip())
    models = model_order(data, requested_models)
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 12})
    save_summary(data, models, args.output)
    save_dataset_plots(data, models, args.output)
    print(f"Wrote {len(data) + 2} plots for {len(data)} tasks and {len(models)} checkpoints to {args.output}")


if __name__ == "__main__":
    main()
