"""Tiny word-level tokenizers and tokenizer stand-ins.

Every tokenizer splits on whitespace and numbers its vocabulary in order:
the special tokens first, then the given words.
"""

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

BASE_SPECIALS = ("[PAD]", "[UNK]")
RADAR_SPECIALS = ("[PAD]", "[UNK]", "[EOS]", "[COPY]")


def word_level_tokenizer(*words, specials=BASE_SPECIALS, padding_side="right"):
    """A fast tokenizer over `specials + words`, with ids in that order.

    `[EOS]` becomes the EOS token and `[COPY]` sets `copy_token_id` when they
    are among the specials.
    """
    vocab = {token: index for index, token in enumerate((*specials, *words))}
    if len(vocab) != len(specials) + len(words):
        raise ValueError("the vocabulary repeats a token")
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    named = {"pad_token": "[PAD]", "unk_token": "[UNK]"}
    if "[EOS]" in vocab:
        named["eos_token"] = "[EOS]"
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, **named)
    tokenizer.padding_side = padding_side
    if "[COPY]" in vocab:
        tokenizer.copy_token_id = vocab["[COPY]"]
    return tokenizer


def radar_tokenizer(*words):
    """The PII-RADAR document tokenizer's shape: PAD 0, UNK 1, EOS 2, COPY 3, left padding."""
    return word_level_tokenizer(*words, specials=RADAR_SPECIALS, padding_side="left")


class RecordingEncoderTokenizer:
    """Stands in for a detector's encoder tokenizer: records each text, returns fixed ids.

    It asserts the call shape the evaluation datasets must use, so a dataset
    that pads, truncates or drops special tokens fails loudly.
    """

    INPUT_IDS = [101, 17, 102]

    def __init__(self):
        self.texts = []

    def __call__(self, text, **kwargs):
        assert kwargs == {"add_special_tokens": True, "padding": False, "truncation": False}
        self.texts.append(text)
        return {"input_ids": list(self.INPUT_IDS)}
