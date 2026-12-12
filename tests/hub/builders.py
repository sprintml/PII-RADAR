"""Synthetic ReGen models, tokenizers and profile pools for the Hub tests.

The Hub vocabulary (`<pad>`, `<eos>`, `<unk>` first) is saved to disk next to
each export, so it is built here rather than with `tests.support.tokenizers`,
whose specials are fixed to `[PAD]`/`[UNK]`.
"""

import json
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config

from src.edit_regen.hub import export as hub_export
from src.edit_regen.hub.modeling_regen import ReGenConfig

VOCAB = {"<pad>": 0, "<eos>": 1, "<unk>": 2, "[PAD]": 3, "[CLS]": 4, "[SEP]": 5}
VOCAB.update(
    {
        word: 6 + index
        for index, word in enumerate(
            "ann lee john smith email phone call at the meeting is on monday given_name last_name : ; a b c".split()
        )
    }
)

# Row 0: profile [20, 7] + EOS, document [6, 7, 8] + EOS, two columns of left padding.
# Row 1: profile [21, 9, 10] + EOS, document [11, 12, 13, 14] + EOS.
TEXT_ROWS = torch.tensor([[0, 0, 20, 7, 1, 6, 7, 8, 1], [21, 9, 10, 1, 11, 12, 13, 14, 1]])
TEXT_MASK = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1, 1]])
TEXT_DOCUMENT = [[0, 0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 1, 1, 1, 1, 1]]

# Field sets of the synthetic pool's two row kinds (indices into PROFILE_FIELDS): even rows
# state region/sex/given_name/last_name and start with the "given_name" token (19), odd rows
# state region/given_name/email and start with the "last_name" token (20).
EVEN_FIELDS, ODD_FIELDS = [0, 1, 2, 3], [0, 2, 4]
EVEN_FIRST, ODD_FIRST = 19, 20


def tiny_llm_config():
    return Qwen3Config(
        vocab_size=len(VOCAB), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=256,
        pad_token_id=0, eos_token_id=1, tie_word_embeddings=True,
    )  # fmt: skip


def tiny_config(pool_root, **fields):
    return ReGenConfig(
        llm_config=tiny_llm_config(), upsample_factor=2, slot_token_id=0, pad_token_id=0, eos_token_id=1,
        profile_separator_id=1, profile_pool_path=None if pool_root is None else str(pool_root),
        profile_pool_splits=("train", "validation"), **fields,
    )  # fmt: skip


def save_tiny_document_tokenizer(directory: Path, vocab: dict[str, int] = VOCAB) -> None:
    document = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    document.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=document, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    ).save_pretrained(directory)


def write_synthetic_pool(root: Path, *, splits=("train",), rows_per_split: int = 50) -> None:
    """An Arrow pool in the training cache layout, with tiny-vocab EOS-closed profile ids."""
    import pyarrow as pa

    from src.edit_regen.data.contracts import (
        PROFILE_TOKEN_ROLE_KEY,
        PROFILE_TOKEN_ROLE_VALUE,
        TEN_M_PROFILE_KEYS,
    )
    from src.edit_regen.data.profiles.pool_cache import pool_arrow_schema

    for subset in hub_export.POOL_SUBSETS:
        subset_root = root / subset
        subset_root.mkdir(parents=True)
        manifest_splits = {}
        for split in splits:
            rows = []
            for index in range(rows_per_split):
                present = ODD_FIELDS if index % 2 else EVEN_FIELDS
                roles, field_ids = [], []
                for field_id in present:
                    roles += [PROFILE_TOKEN_ROLE_KEY] + [PROFILE_TOKEN_ROLE_VALUE] * (1 + field_id)
                    field_ids += [field_id] * (2 + field_id)
                roles.append(0)
                field_ids.append(-1)
                first = ODD_FIRST if index % 2 else EVEN_FIRST
                input_ids = [first] + [7] * (len(roles) - 2) + [1]
                rows.append(
                    {
                        "source_index": index, "source_id": f"{subset}:{split}:{index}",
                        "qwen_length": len(roles), "input_ids": input_ids,
                        "profile_token_roles": roles, "profile_field_ids": field_ids,
                    }
                )  # fmt: skip
            table = pa.Table.from_pylist(rows, schema=pool_arrow_schema())
            with pa.OSFile(str(subset_root / f"{split}.arrow"), "wb") as sink, pa.ipc.new_stream(
                sink, table.schema
            ) as writer:
                writer.write_table(table, max_chunksize=16)
            manifest_splits[split] = {"filename": f"{split}.arrow", "record_count": rows_per_split}
        manifest = {"profile_keys": list(TEN_M_PROFILE_KEYS), "splits": manifest_splits}
        (subset_root / "manifest.json").write_text(json.dumps(manifest))
    (root / "manifest.json").write_text(json.dumps({"profile_keys": list(TEN_M_PROFILE_KEYS)}))
