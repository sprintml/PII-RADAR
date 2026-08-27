"""Lightweight ReGen tokenizer definition shared by models and preprocessing."""

from transformers import AutoTokenizer


COPY_TOKEN = "[COPY]"


class RegenTokenizer(AutoTokenizer):
    """Load a tokenizer with the tokenizer-only copy token registered."""

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *inputs, **kwargs):
        tokenizer = super().from_pretrained(
            pretrained_model_name_or_path,
            *inputs,
            **kwargs,
        )
        tokenizer.add_special_tokens(
            {"additional_special_tokens": [COPY_TOKEN]},
            replace_extra_special_tokens=False,
        )
        tokenizer.copy_token_id = tokenizer.convert_tokens_to_ids(COPY_TOKEN)
        return tokenizer
