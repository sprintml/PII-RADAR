"""PII-level InfoRMIA (Tao & Shokri, 2026) on the leakage target models.

Per-token InfoRMIA (arXiv:2510.05582, Eq. 9):

    Score = log(p(y|θ) / p(y)) + D_KL(p(·) || p(·|θ))
          = log Ratio_y - Σ_z p(z) log Ratio_z,     Ratio_t = p(t|θ) / p(t)

with p(·) the mean of the reference models' p(·|θ_r). As in the source, the KL
runs over the whole vocabulary, y included (the paper's Appx. D writes the sum
over z ≠ y).

Online pairing: the N (even, >= 4) models of one config are trained on
complementary halves in adjacent pairs (ref 0/1, 2/3, ...). Every model is
attacked in turn as the target, with the models outside its own pair as its
references, so with N = 4 each target has exactly one IN and one OUT reference
for every document. All N models are loaded once and share one forward pass.

A PII's tokens are located by ``pii_tokens.find_pii_positions``; one CSV row
per PII holds its per-token scores. Scores are negated before saving so that,
like the source's loss CSVs, lower means member: ``pii_loss`` is the sum of
the PII's negated scores, ``pii_losses`` the per-token list (average it for the
sequence-level InfoRMIA score), ``all_token_losses`` every supervised token's.

Output, one file per target model and dataset (ported from
multimodal_memorization's ``out/onion/informia``):

    INFORMIA_ROOT/<method>/<config>_ref_<i>/<dataset>.csv

    python -m src.edit_regen.leakage.attacks.informia \\
        --method long_stories_short --model_name olmo_long_stories_presidio_ref \\
        --dataset_names long_stories_presidio_members,long_stories_presidio_non_members \\
        --ckpt_paths outputs/leakage/models/long_stories_short/olmo_long_stories_presidio_ref_{0,1,2,3}/non_lora_trainables.bin \\
        --users_source <profiles.json>

Ported from ``src/onion_scrub/informia_inference.py``; ``reference_indices``
from ``scripts/eval_reference_pii_rmia_privasis.py``.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from src.edit_regen.leakage.attacks.pii_tokens import (
    all_pii_types,
    document_has_real_pii,
    filter_user_pii_types,
    find_pii_positions,
    pii_records_from_positions,
    pii_text_collator,
    sample_text,
    split_credit_card,
)
from src.edit_regen.leakage.paths import INFORMIA_ROOT
from src.edit_regen.runtime.environment import model_device, set_seed

# Sequence length cap for scoring, independent of the training config's.
INFERENCE_MAX_LENGTH = 4096

# Supervised positions scored at once. Every step of the score is per position,
# so chunking only bounds the fp32 (chunk, V) temporaries: unchunked, a
# 4096-token document with gemma's 262k vocabulary needs ~45 GB for 4 models.
SCORE_CHUNK_TOKENS = 512

CSV_COLUMNS = (
    "user_id",
    "conversation",
    "pii_type",
    "pii",
    "pii_loss",
    "pii_losses",
    "positions",
    "all_token_losses",
)


def validate_num_refs(num_refs: int) -> None:
    if num_refs < 4 or num_refs % 2:
        raise ValueError(f"--num-refs must be an even integer of at least 4; got {num_refs}.")


def reference_indices(ref_idx: int, num_refs: int) -> list[int]:
    """Return all reference IDs outside ``ref_idx``'s adjacent pair."""
    validate_num_refs(num_refs)
    if not 0 <= ref_idx < num_refs:
        raise IndexError(f"Reference index {ref_idx} is outside [0, {num_refs}).")
    pair_start = (ref_idx // 2) * 2
    return [i for i in range(num_refs) if i not in (pair_start, pair_start + 1)]


def compute_per_token_informia(
    target_logprobs: torch.Tensor,
    ref_avg_logprobs: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Per-token InfoRMIA scores for already-gathered supervised positions.

    Args:
        target_logprobs:  log p(·|θ), shape (K, V).
        ref_avg_logprobs: log of the reference-averaged p(·), shape (K, V).
        labels:           ground-truth token ids, shape (K,).

    Returns:
        Tensor of shape (K,); higher means more likely a member.
    """
    log_ratio = target_logprobs - ref_avg_logprobs  # log p(z|θ) / p(z)
    log_ratio_x = log_ratio.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    kl = -(ref_avg_logprobs.exp() * log_ratio).sum(dim=-1)  # D_KL(p || p(·|θ))
    return log_ratio_x + kl


def _supervised_logits(model, input_ids, attention_mask, valid) -> torch.Tensor:
    """Forward pass returning the logits at the supervised positions only.

    Gathering before the softmax keeps memory at (K, V) instead of (B, T, V),
    which matters with left padding and several models resident at once.
    """
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    return outputs.logits[:, :-1, :][valid]


def _reference_average(logprobs: list[torch.Tensor], ref_ids: list[int]) -> torch.Tensor:
    """log of the mean of p(·|θ_r) over *ref_ids*, via log-sum-exp."""
    stacked = torch.stack([logprobs[r] for r in ref_ids], dim=0)
    return torch.logsumexp(stacked, dim=0) - math.log(len(ref_ids))


def _informia_scores(
    logits: list[torch.Tensor],
    targets_refs: list[list[int]],
    flat_labels: torch.Tensor,
    chunk_tokens: int = SCORE_CHUNK_TOKENS,
) -> list[torch.Tensor]:
    """Per-token InfoRMIA scores (K,) with each model as the target in turn.

    *logits* holds each model's (K, V) supervised logits; fp32 log-probs are
    built for *chunk_tokens* positions at a time.
    """
    chunks = [[] for _ in targets_refs]
    for start in range(0, flat_labels.numel(), chunk_tokens):
        rows = slice(start, start + chunk_tokens)
        logprobs = [F.log_softmax(model_logits[rows].float(), dim=-1) for model_logits in logits]
        # Targets in the same pair share their references.
        ref_avg_cache = {}
        for target_idx, ref_ids in enumerate(targets_refs):
            key = tuple(ref_ids)
            if key not in ref_avg_cache:
                ref_avg_cache[key] = _reference_average(logprobs, ref_ids)
            chunks[target_idx].append(
                compute_per_token_informia(logprobs[target_idx], ref_avg_cache[key], flat_labels[rows])
            )
        del logprobs, ref_avg_cache
    return [torch.cat(target_chunks) for target_chunks in chunks]


def _to_device(batch: Mapping, device) -> dict:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def _to_model_inputs(sample: Mapping):
    input_ids = sample.get("batch_input_ids")
    if input_ids is None:
        input_ids = sample["input_ids"]
    labels = sample.get("batch_labels")
    if labels is None:
        labels = sample["labels"]
    attention_mask = sample.get("batch_attention_mask")
    if attention_mask is None:
        attention_mask = sample.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)
    return input_ids, labels, attention_mask


def _empty_record(user_id: str, text: str, all_token_losses: list[float]) -> dict:
    return {
        "user_id": user_id,
        "conversation": text,
        "pii_type": "",
        "pii": "",
        "pii_loss": 0.0,
        "pii_losses": [],
        "positions": [],
        "all_token_losses": all_token_losses,
    }


def run_informia_on_dataset(
    dataset,
    collator,
    ref_models: list,
    device,
    users: dict,
    pii_types: dict,
    batch_size: int = 1,
    dataloader_num_workers: int = 1,
    ignore_index: int = -100,
    pii_collator=None,
    split_credit_card: bool = True,
) -> list[list[dict]]:
    """Run InfoRMIA on one dataset with every ref model as the target in turn.

    Returns one list of PII-level records per model in *ref_models*. A model
    with no PII record at all gets one placeholder row per document instead.
    """
    num_models = len(ref_models)
    targets_refs = [reference_indices(i, num_models) for i in range(num_models)]
    all_pii_records = [[] for _ in range(num_models)]
    empty_pii_records = [[] for _ in range(num_models)]
    user_pii_cache = {}

    if pii_collator is None:
        tokenizer = getattr(collator, "tokenizer", None)
        if tokenizer is None:
            raise TypeError("collator must expose a tokenizer for PII extraction")
        pii_collator = pii_text_collator(tokenizer)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=lambda batch: batch,
        num_workers=dataloader_num_workers,
        shuffle=False,
        drop_last=False,
    )

    for batch in tqdm(dataloader):
        # Documents without any of their user's real PII values can never
        # yield a PII record; skip their forward pass.
        keep_items = []
        keep_pii_types = []
        for item in batch:
            user_id = item.get("user_id", "not defined")
            text = sample_text(item)
            if user_id not in user_pii_cache:
                user_pii_cache[user_id] = filter_user_pii_types(users.get(user_id), pii_types)
            user_pii_types = user_pii_cache[user_id]
            if user_pii_types and document_has_real_pii(
                text, user_id, users, user_pii_types, split_credit_card
            ):
                keep_items.append(item)
                keep_pii_types.append(user_pii_types)
            else:
                for records in empty_pii_records:
                    records.append(_empty_record(user_id, text, []))

        if not keep_items:
            continue

        sample = _to_device(collator(keep_items), device)
        input_ids, labels, attention_mask = _to_model_inputs(sample)

        with torch.no_grad():
            shift_labels = labels[:, 1:]
            valid = shift_labels.ne(ignore_index)
            flat_labels = shift_labels[valid]

            logits = [
                _supervised_logits(model, input_ids, attention_mask, valid) for model in ref_models
            ]
            per_target_scores = []
            for flat_scores in _informia_scores(logits, targets_refs, flat_labels):
                # Negate: saved values follow the loss convention (lower = member).
                token_scores = torch.zeros(
                    shift_labels.shape, dtype=flat_scores.dtype, device=flat_scores.device
                )
                token_scores[valid] = -flat_scores
                per_target_scores.append(
                    (
                        token_scores.cpu().tolist(),
                        [
                            token_scores[i][valid[i]].cpu().tolist()
                            for i in range(token_scores.size(0))
                        ],
                    )
                )
            del logits

        for i, item in enumerate(keep_items):
            user_id = item.get("user_id", "not defined")
            text = sample_text(item)
            # The PII search is CPU-bound and identical for every target (only
            # the scores differ), so run it once per document.
            positions = find_pii_positions(
                shift_labels.size(1),
                text,
                user_id,
                users,
                keep_pii_types[i],
                pii_collator,
                split_credit_card=split_credit_card,
            )
            for target_idx, (token_scores_list, supervised_lists) in enumerate(per_target_scores):
                pii_records = (
                    pii_records_from_positions(positions, token_scores_list[i], text, user_id)
                    if positions is not None
                    else []
                )
                for record in pii_records:
                    record["all_token_losses"] = supervised_lists[i]
                if pii_records:
                    all_pii_records[target_idx].extend(pii_records)
                else:
                    empty_pii_records[target_idx].append(
                        _empty_record(user_id, text, supervised_lists[i])
                    )

    return [
        records if records else empty
        for records, empty in zip(all_pii_records, empty_pii_records)
    ]


def prepare_model_for_inference(model):
    """Switch a trained model into inference mode."""
    try:
        model.gradient_checkpointing_disable()
    except Exception:
        pass
    model.eval()
    model.config.use_cache = True
    return model


def build_inference_dataset(data_args, tokenizer, dataset_name: str):
    """The (dataset, collator) pair of one registered dataset, capped at INFERENCE_MAX_LENGTH."""
    from src.edit_regen.leakage.data import get_dataset_and_collator

    infer_data_args = copy.copy(data_args)
    infer_data_args.is_test = False
    infer_data_args.tasks = dataset_name
    return get_dataset_and_collator(
        data_args=infer_data_args,
        tokenizer=tokenizer,
        model_max_length=INFERENCE_MAX_LENGTH,
    )


def run_informia_inference(
    ref_models: list,
    tokenizer,
    data_args,
    users: dict,
    inference_tasks: list[str],
    inference_batch_size: int = 1,
    dataloader_num_workers: int = 1,
    shard_idx: int = 0,
    num_shards: int = 1,
    device=None,
) -> dict[str, list[list[dict]]]:
    """Run InfoRMIA on each dataset in *inference_tasks*.

    With *num_shards* > 1 only the *shard_idx*-th contiguous block of each
    dataset is scored, so shards can run on separate GPUs and be concatenated
    in order afterwards (see ``merge_shards``).

    Returns a dict mapping dataset_name -> one record list per ref model.
    """
    device = device or model_device()
    print(
        f"[leakage.informia] Using device: {device} "
        f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')})"
    )
    ref_models = [prepare_model_for_inference(model) for model in ref_models]
    pii_types = all_pii_types()

    all_results = {}
    for dataset_name in inference_tasks:
        print(f"\n{'=' * 60}")
        print(f"Running InfoRMIA inference on: {dataset_name}")
        print(f"  {len(ref_models)} models, each attacked as the target")
        print(f"{'=' * 60}")

        dataset, collator = build_inference_dataset(data_args, tokenizer, dataset_name)
        full_size = len(dataset)
        print(f"  Dataset size: {full_size}")
        if num_shards > 1:
            start = full_size * shard_idx // num_shards
            end = full_size * (shard_idx + 1) // num_shards
            dataset = Subset(dataset, range(start, end))
            print(f"  Shard {shard_idx}/{num_shards}: rows [{start}, {end})")
        print(f"  PII types: {list(pii_types)}")

        per_model_records = run_informia_on_dataset(
            dataset=dataset,
            collator=collator,
            ref_models=ref_models,
            device=device,
            users=users,
            pii_types=pii_types,
            batch_size=inference_batch_size,
            dataloader_num_workers=dataloader_num_workers,
            split_credit_card=split_credit_card(dataset_name),
        )
        all_results[dataset_name] = per_model_records
        counts = [len(records) for records in per_model_records]
        print(f"  Collected {counts} PII records per model for {dataset_name}")
    return all_results


def output_path(output_dir: str | Path, ckpt_path: str | Path, dataset_name: str) -> Path:
    """``<output_dir>/<checkpoint's run directory>/<dataset>.csv``."""
    return Path(output_dir) / Path(ckpt_path).parent.name / f"{dataset_name}.csv"


def shard_path(csv_path: str | Path, shard_idx: int, num_shards: int) -> Path:
    # Not a *.csv, so reference-loss discovery never mistakes a shard for a dataset.
    return Path(f"{csv_path}.shard{shard_idx}of{num_shards}")


def merge_shards(csv_path: str | Path, num_shards: int) -> None:
    """Concatenate shard CSVs in order into *csv_path*, then delete them.

    Mirrors ``run_informia_on_dataset``'s fallback: the no-PII placeholder rows
    are kept only when no shard produced a single PII record.
    """
    shard_paths = [shard_path(csv_path, k, num_shards) for k in range(num_shards)]
    missing = [str(path) for path in shard_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing shards for {csv_path}: {missing}")

    frame = pd.concat(
        [pd.read_csv(path, dtype=str, keep_default_na=False) for path in shard_paths],
        ignore_index=True,
    )
    has_pii = frame["pii_type"] != ""
    if has_pii.any():
        frame = frame[has_pii]
    frame.to_csv(csv_path, index=False)
    print(f"  Merged {num_shards} shards into {len(frame)} rows at {csv_path}")
    for path in shard_paths:
        path.unlink()


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PII-level InfoRMIA on paired reference models.")
    parser.add_argument("--method", required=True, help="Model config file: config/leakage/models/<method>.yaml")
    parser.add_argument("--model_name", required=True, help="Config entry, e.g. olmo_long_stories_presidio_ref")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset_names", required=True, help="Comma-separated registered dataset names")
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Defaults to INFORMIA_ROOT/<method>; one <ckpt run dir>/<dataset>.csv per checkpoint",
    )
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--dataloader_num_workers", type=int, default=1)
    parser.add_argument(
        "--ckpt_paths",
        nargs="+",
        required=True,
        help="Reference checkpoints in ref-index order (ref_0, ref_1, ...)",
    )
    parser.add_argument("--users_source", required=True, help="Profiles JSON keyed by user_id")
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument(
        "--merge_num_shards",
        type=int,
        default=None,
        help="Skip inference; merge this many finished shards per output CSV.",
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    inference_tasks = [name.strip() for name in args.dataset_names.split(",") if name.strip()]
    output_dir = Path(args.output_dir) if args.output_dir else INFORMIA_ROOT / args.method

    if args.merge_num_shards is not None:
        for dataset_name in inference_tasks:
            for ckpt_path in args.ckpt_paths:
                merge_shards(output_path(output_dir, ckpt_path, dataset_name), args.merge_num_shards)
        return

    if not 0 <= args.shard_idx < args.num_shards:
        raise ValueError(f"--shard_idx {args.shard_idx} outside [0, {args.num_shards})")
    # Fail before loading any weights if the ref count cannot be paired.
    reference_indices(0, len(args.ckpt_paths))

    from src.edit_regen.leakage.training.models import load_model_and_tokenizer
    from src.edit_regen.leakage.training.text_config import args_from_config

    set_seed(args.seed)
    device = model_device()
    ref_models = []
    tokenizer = data_args = None
    for ckpt_path in args.ckpt_paths:
        model_args, data_args, training_args = args_from_config(args.method, args.model_name)
        model_args.pretrained_ckpt_path = str(ckpt_path)
        model, tokenizer = load_model_and_tokenizer(model_args, training_args)
        ref_models.append(model.to(device))

    with open(args.users_source, encoding="utf-8") as handle:
        users = json.load(handle)

    all_results = run_informia_inference(
        ref_models=ref_models,
        tokenizer=tokenizer,
        data_args=data_args,
        users=users,
        inference_tasks=inference_tasks,
        inference_batch_size=args.batch_size,
        dataloader_num_workers=args.dataloader_num_workers,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
        device=device,
    )

    for dataset_name, per_model_records in all_results.items():
        for ckpt_path, pii_records in zip(args.ckpt_paths, per_model_records):
            save_path = output_path(output_dir, ckpt_path, dataset_name)
            if args.num_shards > 1:
                save_path = shard_path(save_path, args.shard_idx, args.num_shards)
            # Writes even an empty shard, so merge_shards can tell it from a
            # shard that never finished.
            save_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(pii_records, columns=list(CSV_COLUMNS)).to_csv(save_path, index=False)
            print(f"  Saved {len(pii_records)} rows to {save_path}")


if __name__ == "__main__":
    main()
