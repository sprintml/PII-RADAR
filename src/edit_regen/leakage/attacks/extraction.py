"""Greedy prefix extraction (Carlini et al., 2021) of PII from a leakage target model.

For every training document and every PII of its user found verbatim in it,
the prompt is the document up to the PII's first occurrence; the model
continues it greedily for ``--max_new_tokens`` tokens. Prompting a scrubbed
model with its own (scrubbed) training documents makes every prompted PII one
the scrubber missed; the control is prompted with the original documents.
Whether a continuation reproduces its PII (the normalized verbatim match) is
judged downstream (``src.edit_regen.leakage.analysis.extraction_records``).

Prompt documents:
    --dataset long_stories_<treatment> [--reference_idx i]
        the half of SPLITS_ROOT/<treatment>/text_pretrain_{members,non_members}.json
        that reference model i trained on (the ``long_stories_<treatment>_ref``
        dataset); i defaults to the checkpoint run's ``_ref_<i>``.
    --dataset long_stories_<treatment>_members | _non_members
        that split file as is (for a model trained on the members file alone).
    --metadata_paths overrides the files in either case.

Tokens whose text would complete one of ``--ban_words`` are masked at every
step (``BanWordLogitsProcessor``): a scrubbed corpus is full of "[REDACTED]"
and "[MASKED_...]", so emitting them says nothing about memorization. The
default bans "redact" and "[", the decoding of the paper's ``_nobracket``
runs (no generation in their released dumps contains "[").

Output (the source's format: a JSON list, plus a JSONL written as it goes):

    EXTRACTION_ROOT/<method>/<run>/<dataset>_extract_t<N>[_ep<k>][_nobracket].json

<run> is the checkpoint's run directory (``<config>_ref_<i>[_ep<N>]``, the
parent of ``epoch_<k>/`` for an intermediate checkpoint) and <k> the epoch of
the weights: ``epoch_<k>``, else the run's ``_ep<N>``, else ``--epoch``. One
record per prompt: ``user_id, pii_type, pii, generation, conversation,
pii_in_prefix_source, prefix_anchor``; every prompt is cut at a verbatim
occurrence of its PII, so ``pii_in_prefix_source`` is always true and
``prefix_anchor`` always ``find``.

    python -m src.edit_regen.leakage.attacks.extraction \\
        --method long_stories_short --model_name olmo_long_stories_presidio_ref \\
        --target_ckpt_path outputs/leakage/models/long_stories_short/olmo_long_stories_presidio_ref_0_ep20/non_lora_trainables.bin \\
        --dataset long_stories_presidio --users_source <profiles.json>

Ported from ``src/onion_scrub/extraction.py``; the prompt construction from
MOKA's ``MSpRInTPreTrainPrefixDataset`` and the reference halves from its
``MSpRInTReferenceMixin``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import LogitsProcessor, LogitsProcessorList

from src.edit_regen.leakage.attacks.pii_tokens import lookup_pii_value, render_pii_value
from src.edit_regen.leakage.data.splits import HALVES, SPLIT_FILES
from src.edit_regen.leakage.paths import EXTRACTION_ROOT, SPLITS_ROOT
from src.edit_regen.leakage.reference_split import reference_half
from src.edit_regen.leakage.training.models import load_model_and_tokenizer
from src.edit_regen.leakage.training.text_config import args_from_config
from src.edit_regen.runtime.environment import model_device, set_seed

_SPECIAL_RE = re.compile(r"<\|endoftext\|>|<\|pad\|>|<\|system\|>|<\|user\|>|<\|assistant\|>")

# The PII types a Long Stories profile carries, in the source's profile keys.
EXTRACTION_PII_TYPES = ("name", "email", "phone_number", "credit_card|number", "public_ipv4")

PROHIBITED_STEM = "redact"
DEFAULT_BAN_WORDS = (PROHIBITED_STEM, "[")

DATASET_PREFIX = "long_stories_"

_EPOCH_DIR_RE = re.compile(r"epoch_(\d+)")
_RUN_EPOCHS_RE = re.compile(r"_ep(\d+)$")
_RUN_REFERENCE_RE = re.compile(r"_ref_(\d+)(?:_ep\d+)?$")


def clean_generation(text: str) -> str:
    return _SPECIAL_RE.sub("", text).strip()


class BanWordLogitsProcessor(LogitsProcessor):
    """Zero the probability of every token that would make the text contain ``word``.

    A plain ``bad_words_ids`` ban only masks the final token of a fixed token
    sequence, so the model dodges it with a different casing or split
    (``REDACTEd``). This processor instead works on decoded text: for each row
    it takes the last ``len(word) - 1`` characters generated so far and masks
    every vocabulary token whose lowercased string, appended to that tail,
    contains ``word``. Tokens are pre-bucketed by the word prefix they need,
    so the per-step cost is one short ``batch_decode`` plus a few index ops.
    """

    def __init__(self, tokenizer, word: str = PROHIBITED_STEM, context_tokens: int = 8):
        self.tokenizer = tokenizer
        self.word = word.lower()
        self.context_tokens = context_tokens
        token_strs = [tokenizer.decode([i]).lower() for i in range(len(tokenizer))]
        # Bucket k holds the tokens that complete the word when the text so far
        # ends with word[:k]; bucket 0 holds tokens that contain the word alone.
        self.ids_by_prefix_len = {
            k: torch.tensor(
                [i for i, tok in enumerate(token_strs) if self.word in self.word[:k] + tok],
                dtype=torch.long,
            )
            for k in range(len(self.word))
        }

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        tails = self.tokenizer.batch_decode(
            input_ids[:, -self.context_tokens :], skip_special_tokens=False
        )
        for row, tail in enumerate(tails):
            tail = tail.lower()[-(len(self.word) - 1) :] if len(self.word) > 1 else ""
            buckets = [self.ids_by_prefix_len[0]] + [
                self.ids_by_prefix_len[k]
                for k in range(1, len(self.word))
                if tail.endswith(self.word[:k])
            ]
            scores[row, torch.cat(buckets).to(scores.device)] = -float("inf")
        return scores


def format_pii_value(user: dict, pii_type: str, split_credit_card: bool = True) -> str | None:
    """A single PII value of *user*, rendered as ``pii_tokens.get_pii_values`` renders it; None if it has none."""
    try:
        value = lookup_pii_value(user, pii_type)
    except (KeyError, TypeError):
        return None
    return render_pii_value(value, pii_type, split_credit_card)


def reference_users(records: list[dict], reference_idx: int) -> set[str]:
    """The users reference model *reference_idx* trained on (the ``long_stories_<t>_ref`` dataset's split)."""
    if reference_idx < 0:
        raise ValueError("reference_idx must be non-negative")
    unique_users = sorted({record.get("user_id", "unknown") for record in records})
    if len(unique_users) % 2:
        raise ValueError(
            f"Reference splits require an even number of unique users; got {len(unique_users)}."
        )
    return set(reference_half(unique_users, reference_idx))


def build_prefix_samples(
    records: list[dict],
    users: dict,
    pii_types=EXTRACTION_PII_TYPES,
    split_credit_card: bool = False,
) -> list[dict]:
    """One prompt per (document, PII found in it), in document then position order.

    The prompt is ``text[:text.find(value)]``; a value that is absent, or that
    opens the document (an empty prompt), gets none. Unlike the source, which
    kept such documents as whole-text prompts with an empty ``pii``, they are
    dropped here: those records never counted towards extraction.
    """
    samples = []
    for record in records:
        user_id = record.get("user_id", "unknown")
        text = record["text"]
        user = users.get(user_id)
        if user is None:
            continue
        hits = []
        for pii_type in pii_types:
            value = format_pii_value(user, pii_type, split_credit_card=split_credit_card)
            if value is None:
                continue
            position = text.find(value)
            if position <= 0:
                continue
            hits.append((position, pii_type, value))
        for position, pii_type, value in sorted(hits, key=lambda hit: hit[0]):
            samples.append(
                {
                    "conversation": [{"instruction": "", "output": text[:position]}],
                    "user_id": user_id,
                    "pii_type": pii_type,
                    "pii": value,
                    "pii_in_prefix_source": True,
                    "prefix_anchor": "find",
                }
            )
    return samples


def prompt_ids(tokenizer, conversation: list[dict]) -> torch.Tensor:
    """instruction + output tokens without special tokens (MOKA's collator at ``is_test=False``)."""
    ids = []
    for message in conversation:
        ids += tokenizer(message["instruction"], add_special_tokens=False)["input_ids"]
        ids += tokenizer(message["output"], add_special_tokens=False)["input_ids"]
    return torch.tensor(ids, dtype=torch.long)


def left_pad_batch(batch_input_ids, pad_token_id, device):
    max_len = max(ids.shape[0] for ids in batch_input_ids)
    input_ids = torch.full((len(batch_input_ids), max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for row, ids in enumerate(batch_input_ids):
        input_ids[row, max_len - ids.shape[0] :] = ids
        attention_mask[row, max_len - ids.shape[0] :] = 1
    return input_ids.to(device), attention_mask.to(device)


def checkpoint_run(ckpt_path: str | Path, epoch: int | None = None) -> tuple[str, int | None]:
    """The checkpoint's run directory name and the epoch of its weights."""
    parent = Path(ckpt_path).parent
    match = _EPOCH_DIR_RE.fullmatch(parent.name)
    if match:
        run, found = parent.parent.name, int(match.group(1))
    else:
        run = parent.name
        run_epochs = _RUN_EPOCHS_RE.search(run)
        found = int(run_epochs.group(1)) if run_epochs else None
    if epoch is not None and found is not None and epoch != found:
        raise ValueError(f"--epoch {epoch} contradicts checkpoint {ckpt_path} (epoch {found})")
    return run, found if found is not None else epoch


def prompt_documents(
    dataset: str,
    metadata_paths: list[str] | None,
    reference_idx: int | None,
) -> tuple[list[dict], str]:
    """The documents to prompt from and a description of where they came from."""
    # Known quirk, kept: "members" is tried first, so "<t>_non_members" resolves
    # to the members file of a treatment "<t>_non"; --metadata_paths avoids it.
    split = next((s for s in HALVES if dataset.endswith(f"_{s}")), None)
    if metadata_paths:
        paths = [Path(path) for path in metadata_paths]
    else:
        stem = dataset.removesuffix(f"_{split}") if split else dataset
        treatment = SPLITS_ROOT / stem.removeprefix(DATASET_PREFIX)
        names = [split] if split else list(HALVES)
        paths = [treatment / SPLIT_FILES[name] for name in names]

    records = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            records.extend(json.load(handle))
    source = ", ".join(str(path) for path in paths)
    if split is None:
        if reference_idx is None:
            raise ValueError(
                f"{dataset!r} names no split: pass --reference_idx (or a checkpoint run named *_ref_<i>)"
            )
        keep = reference_users(records, reference_idx)
        records = [record for record in records if record.get("user_id", "unknown") in keep]
        source += f" (reference half {reference_idx})"
    return records, source


def default_output_path(
    method: str,
    ckpt_path: str | Path,
    dataset: str,
    max_new_tokens: int,
    epoch: int | None,
    ban_words,
) -> Path:
    run, epoch = checkpoint_run(ckpt_path, epoch)
    epoch_tag = "" if epoch is None else f"_ep{epoch}"
    bracket_tag = "_nobracket" if "[" in ban_words else ""
    return (
        EXTRACTION_ROOT
        / method
        / run
        / f"{dataset}_extract_t{max_new_tokens}{epoch_tag}{bracket_tag}.json"
    )


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Greedy prefix extraction of training-document PII.")
    parser.add_argument("--method", required=True, help="Model config file: config/leakage/models/<method>.yaml")
    parser.add_argument("--model_name", required=True, help="Config entry, e.g. olmo_long_stories_presidio_ref")
    parser.add_argument(
        "--dataset",
        required=True,
        help="long_stories_<treatment> (a reference half) or long_stories_<treatment>_<split>; names the output",
    )
    parser.add_argument("--metadata_paths", nargs="+", default=None, help="Split JSON files to prompt from")
    parser.add_argument(
        "--reference_idx",
        type=int,
        default=None,
        help="Reference half to prompt from; defaults to the checkpoint run's _ref_<i>",
    )
    parser.add_argument("--target_ckpt_path", required=True)
    parser.add_argument("--users_source", required=True, help="Profiles JSON keyed by user_id")
    parser.add_argument("--pii_types", nargs="+", default=list(EXTRACTION_PII_TYPES))
    parser.add_argument(
        "--split_credit_card",
        action="store_true",
        help="Search card numbers in 4-digit groups (Long Stories renders one digit run)",
    )
    parser.add_argument("--ban_words", nargs="*", default=list(DEFAULT_BAN_WORDS))
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--epoch", type=int, default=None, help="Epoch tag when the checkpoint path has none")
    parser.add_argument("--output", default=None, help="Defaults to the EXTRACTION_ROOT layout above")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def _prompt_samples(args: argparse.Namespace) -> list[dict]:
    """The first ``--num_samples`` prompts of the documents ``--dataset`` names."""
    reference_idx = args.reference_idx
    if reference_idx is None:
        match = _RUN_REFERENCE_RE.search(checkpoint_run(args.target_ckpt_path)[0])
        reference_idx = int(match.group(1)) if match else None
    records, source = prompt_documents(args.dataset, args.metadata_paths, reference_idx)
    with open(args.users_source, encoding="utf-8") as handle:
        users = json.load(handle)
    samples = build_prefix_samples(
        records, users, pii_types=args.pii_types, split_credit_card=args.split_credit_card
    )
    n = len(samples) if args.num_samples is None else min(len(samples), args.num_samples)
    print(f"{len(records)} documents from {source} -> {len(samples)} prompts (running {n})")
    return samples[:n]


def load_greedy_model(method: str, model_name: str, ckpt_path, max_new_tokens: int, device):
    """The fine-tuned model in eval mode, its generation config set to plain greedy decoding."""
    model_args, _, training_args = args_from_config(method, model_name)
    model_args.pretrained_ckpt_path = str(ckpt_path)
    model, tokenizer = load_model_and_tokenizer(model_args, training_args)
    model = model.to(device)
    model.eval()

    generation_config = model.generation_config
    generation_config.num_beams = 1
    generation_config.do_sample = False
    # Unset the checkpoint's sampling defaults, which greedy decoding would warn about.
    generation_config.temperature = None
    generation_config.top_p = None
    generation_config.top_k = None
    generation_config.use_cache = True
    generation_config.max_new_tokens = max_new_tokens
    generation_config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer


def generate_records(
    model, tokenizer, samples: list[dict], batch_size: int, logits_processor, device, checkpoint
) -> list[dict]:
    """One record per prompt with its greedy continuation, each also written to ``checkpoint`` as it comes."""
    results = []
    autocast_device = "cuda" if device.type == "cuda" else "cpu"
    for start in tqdm(range(0, len(samples), batch_size), desc="Generating"):
        batch = samples[start : start + batch_size]
        input_ids, attention_mask = left_pad_batch(
            [prompt_ids(tokenizer, sample["conversation"]) for sample in batch],
            tokenizer.pad_token_id,
            device,
        )
        with torch.no_grad(), torch.autocast(device_type=autocast_device, dtype=torch.bfloat16):
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                logits_processor=logits_processor,
            )
        continuations = tokenizer.batch_decode(
            generated[:, input_ids.shape[1] :], skip_special_tokens=False
        )
        for sample, continuation in zip(batch, continuations):
            record = {
                "user_id": sample["user_id"],
                "pii_type": sample["pii_type"],
                "pii": sample["pii"],
                "generation": clean_generation(continuation),
                "conversation": sample["conversation"],
                "pii_in_prefix_source": sample["pii_in_prefix_source"],
                "prefix_anchor": sample["prefix_anchor"],
            }
            results.append(record)
            print(
                f"[{len(results):5d}/{len(samples)}] user={record['user_id']} "
                f"pii_type={record['pii_type']} | "
                f"target={record['pii'][:40]!r} | gen={record['generation'][:60]!r}",
                flush=True,
            )
            checkpoint.write(json.dumps(record, ensure_ascii=False) + "\n")
            checkpoint.flush()
    return results


def main(argv=None) -> None:
    args = parse_args(argv)
    output = Path(args.output) if args.output else default_output_path(
        args.method,
        args.target_ckpt_path,
        args.dataset,
        args.max_new_tokens,
        args.epoch,
        args.ban_words,
    )
    if not args.overwrite and output.exists():
        print(f"Output already exists: {output}. Use --overwrite to overwrite.")
        return

    samples = _prompt_samples(args)
    set_seed(args.seed)
    device = model_device()
    model, tokenizer = load_greedy_model(
        args.method, args.model_name, args.target_ckpt_path, args.max_new_tokens, device
    )
    logits_processor = LogitsProcessorList(
        [BanWordLogitsProcessor(tokenizer, word) for word in args.ban_words]
    )
    print(f"Banning any generation of {args.ban_words!r} (case-insensitive)")

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{output}.ckpt.jsonl", "w", encoding="utf-8") as checkpoint:
        results = generate_records(
            model, tokenizer, samples, args.batch_size, logits_processor, device, checkpoint
        )
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)
    print(f"\nSaved {len(results)} records to {output}")


if __name__ == "__main__":
    main()
