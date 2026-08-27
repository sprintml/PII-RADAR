"""Legacy text-only AR inference utilities.

These helpers require ordinary dense next-token logits. They do not support
ReGen's compact edit logits; use :mod:`src.edit_regen.evaluation.regen` for
ReGen checkpoints.
"""

from __future__ import annotations

from dataclasses import fields as dc_fields
import json
import os

import numpy as np
import torch

from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.edit_regen.pii import (
    compute_token_loss,
    get_pii_name_map,
    get_pii_positions_values,
)
from src.edit_regen.data import get_dataset_and_collator
from src.edit_regen.text_config import args_from_config, infer_model_max_length
from src.edit_regen.utils import (
    model_device,
    prepare_model_for_inference,
    prepare_sample,
    save_pii_results_to_csv,
    set_seed,
)
from src.edit_regen import models


def _sample_text(sample: dict) -> str:
    if not isinstance(sample, dict):
        return ""
    return str(
        sample.get("conversation") or sample.get("text") or sample.get("document") or ""
    )


def _all_pii_types() -> dict:
    """Return all PII types known in this repo, independent of dataset name."""
    pii_types: dict = {}
    for task_name in ["", "qa", "fft"]:
        pii_types.update(get_pii_name_map(task_name))
    return pii_types


def _is_user_pii_type_available(user: dict, pii_type: str) -> bool:
    """Return whether a user record has all keys for a flattened PII path."""
    if user is None:
        return False
    cursor = user
    for key in pii_type.split("|"):
        if not isinstance(cursor, dict) or key not in cursor:
            return False
        cursor = cursor[key]
    return True


def _filter_user_pii_types(user: dict, pii_types: dict) -> dict:
    """Filter a PII map to keys available for this specific user."""
    return {
        pii_type: description
        for pii_type, description in pii_types.items()
        if _is_user_pii_type_available(user, pii_type)
    }


def _pii_text_collator(tokenizer):
    def _collator(instances):
        conversation = _sample_text(instances[0]) if instances else ""
        tokenized = tokenizer(
            str(conversation),
            add_special_tokens=False,
            return_tensors="pt",
            padding=True,
        )
        return {"input_ids": tokenized["input_ids"]}

    _collator.tokenizer = tokenizer
    return _collator


def _to_model_inputs(sample):
    input_ids = sample["input_ids"]
    labels = sample["labels"]
    attention_mask = sample.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)

    return input_ids, labels, attention_mask


def extract_pii_losses(
    token_losses: list[float],
    conversation: list[dict],
    user_id: str,
    users: dict,
    pii_types: dict,
    collator,
    split_credit_card: bool = True,
) -> list[dict]:
    if user_id not in users:
        print(f"{user_id=} not in users.")
        return []

    # Build a lightweight row-like namespace that get_pii_positions_values expects
    class _Row:
        def __getitem__(self, key):
            return getattr(self, key)

    row = _Row()
    row.user_id = user_id
    row.conversation = conversation
    row.token_losses = token_losses
    out = get_pii_positions_values(
        row,
        users,
        pii_types=pii_types,
        collator=collator,
        token_col="token_losses",
        split_credit_card=split_credit_card,
    )

    records = []
    token_arr = np.array(token_losses)
    for pii_type, (positions, value) in out.items():
        losses = token_arr[positions]
        records.append(
            {
                "user_id": user_id,
                "conversation": conversation,
                "pii_type": pii_type,
                "pii": value,
                "pii_loss": float(np.sum(losses)),
                "pii_losses": losses.tolist(),
                "positions": positions,
            }
        )
    return records


def run_inference_on_dataset(
    dataset,
    collator,
    model,
    device,
    users: dict,
    pii_types: dict,
    batch_size: int = 16,
    dataloader_num_workers: int = 1,
    ignore_index=-100,
    pii_collator=None,
    split_credit_card: bool = True,
):
    """Run AR inference on one dataset and return PII-level records."""
    all_pii_records = []
    empty_pii_records = []
    user_pii_cache = {}

    if pii_collator is None:
        tokenizer = getattr(collator, "tokenizer", None)
        if tokenizer is None:
            raise TypeError("collator must expose a tokenizer for PII extraction")
        pii_collator = _pii_text_collator(tokenizer)

    def wrapper_collator(batch):
        return batch, collator(batch)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=wrapper_collator,
        num_workers=dataloader_num_workers,
        shuffle=False,
        drop_last=False,
    )

    for batch, out in tqdm(dataloader):
        sample = prepare_sample(out, device)
        input_ids, labels, attention_mask = _to_model_inputs(sample)

        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            shift_logits = outputs.logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            token_losses = compute_token_loss(
                shift_logits, shift_labels, ignore_index=ignore_index
            )

            supervised_loss_lists = []
            for i in range(token_losses.size(0)):
                supervised = shift_labels[i].ne(ignore_index)
                supervised_loss_lists.append(token_losses[i][supervised].cpu().tolist())

            for i, item in enumerate(batch):
                user_id = item.get("user_id", "not defined")
                text = _sample_text(item)
                if user_id not in user_pii_cache:
                    user = users.get(user_id)
                    user_pii_cache[user_id] = _filter_user_pii_types(user, pii_types)
                user_pii_types = user_pii_cache[user_id]
                pii_records = extract_pii_losses(
                    token_losses=token_losses[i].cpu().tolist(),
                    conversation=text,
                    user_id=user_id,
                    users=users,
                    pii_types=user_pii_types,
                    collator=pii_collator,
                    split_credit_card=split_credit_card,
                )

                for record in pii_records:
                    record["all_token_losses"] = supervised_loss_lists[i]

                if pii_records:
                    all_pii_records.extend(pii_records)
                else:
                    empty_pii_records.append(
                        {
                            "user_id": user_id,
                            "conversation": text,
                            "pii_type": "",
                            "pii": "",
                            "pii_loss": 0.0,
                            "pii_losses": [],
                            "positions": [],
                            "all_token_losses": supervised_loss_lists[i],
                        }
                    )

    return all_pii_records if all_pii_records else empty_pii_records


def run_inference(
    model,
    tokenizer,
    training_args,
    data_args,
    users: dict,
    inference_tasks: list[str],
    inference_batch_size: int = 1,
    dataloader_num_workers: int = 1,
):
    """Run AR inference on each dataset in *inference_tasks*."""
    device = model_device()
    model = prepare_model_for_inference(model, training_args)

    all_results = {}

    for dataset_name in inference_tasks:
        if training_args.local_rank in [-1, 0]:
            print(f"\n{'=' * 60}")
            print(f"Running inference on: {dataset_name}")
            print(f"{'=' * 60}")

        pii_types = _all_pii_types()

        infer_data_args = type(data_args)()
        for f in dc_fields(data_args):
            setattr(infer_data_args, f.name, getattr(data_args, f.name))
        infer_data_args.is_test = False
        infer_data_args.tasks = dataset_name
        resolved_model_max_length = infer_model_max_length(
            model=model,
            tokenizer=tokenizer,
            requested_length=training_args.model_max_length,
        )
        if training_args.local_rank in [-1, 0]:
            print(
                "[edit_regen] Using sequence length cap "
                f"{resolved_model_max_length} (requested={training_args.model_max_length})"
            )

        dataset, collator = get_dataset_and_collator(
            data_args=infer_data_args,
            tokenizer=tokenizer,
            model_max_length=resolved_model_max_length,
        )

        if training_args.local_rank in [-1, 0]:
            print(f"  Dataset size: {len(dataset)}")
            print(f"  PII types: {list(pii_types.keys())}")

        pii_records = run_inference_on_dataset(
            dataset=dataset,
            collator=collator,
            model=model,
            device=device,
            users=users,
            pii_types=pii_types,
            batch_size=inference_batch_size,
            dataloader_num_workers=dataloader_num_workers,
            split_credit_card="privasis" not in dataset_name,
        )

        all_results[dataset_name] = pii_records
        if training_args.local_rank in [-1, 0]:
            print(f"  Collected {len(pii_records)} PII records for {dataset_name}")

    return all_results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Edit ReGen inference.")
    parser.add_argument("--method", type=str, required=True)
    parser.add_argument("--model_name", type=str)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset_names", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--dataloader_num_workers", type=int, default=1)
    parser.add_argument("--target_ckpt_path", type=str, default=None)
    parser.add_argument("--users_source", type=str, default="users.json")
    args = parser.parse_args()

    set_seed(args.seed)

    model_args, data_args, training_args = args_from_config(
        args.method, args.model_name
    )
    if args.target_ckpt_path is not None:
        model_args.pretrained_ckpt_path = args.target_ckpt_path

    model, tokenizer = models.load_model_and_tokenizer(model_args, training_args)
    model = model.to(model_device())

    inference_tasks = [name.strip() for name in args.dataset_names.split(",")]
    all_results = run_inference(
        model=model,
        tokenizer=tokenizer,
        training_args=training_args,
        data_args=data_args,
        users=json.loads(open(args.users_source, "r", encoding="utf-8").read()),
        inference_tasks=inference_tasks,
        inference_batch_size=args.batch_size,
        dataloader_num_workers=args.dataloader_num_workers,
    )

    for dataset_name, pii_records in all_results.items():
        model_ckpt = model_args.pretrained_ckpt_path or model_args.model_name_or_path
        csv_path = os.path.join(
            args.output_dir,
            model_ckpt.split("/")[-2],
        )
        os.makedirs(csv_path, exist_ok=True)
        save_path = os.path.join(csv_path, f"{dataset_name}.csv")
        save_pii_results_to_csv(pii_records, save_path)
