"""Text-only data collation for the leakage datasets.

Ported from multimodal_memorization's ``src/onion_scrub/data/collator.py``
(without the MOKA batch-key aliases and the ReGen collator).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

from transformers import DataCollatorForLanguageModeling


class TextDocumentDataCollator(DataCollatorForLanguageModeling):
    """Pad the model inputs; collect every other record field separately.

    Returns ``input_ids``, ``attention_mask`` and causal-LM ``labels`` (pad
    positions set to -100), plus ``other_fields``: a dict mapping each non-model
    key of the samples (story text, PII annotations, ...) to the list of its
    per-sample values.
    """

    def __init__(self, tokenizer, mlm: bool = False, **kwargs):
        super().__init__(tokenizer=tokenizer, mlm=mlm, **kwargs)
        self._model_fields = set(tokenizer.model_input_names or [])
        self._model_fields.update({"labels"})

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        model_features: List[Dict[str, Any]] = []
        other_fields: Dict[str, list] = {}

        for feature in features:
            if not isinstance(feature, Mapping):
                model_features.append(feature)
                continue
            model_features.append(
                {
                    key: value
                    for key, value in feature.items()
                    if key in self._model_fields and key != "labels"
                }
            )
            for key, value in feature.items():
                if key not in self._model_fields:
                    other_fields.setdefault(key, []).append(value)

        batch = super().__call__(model_features)
        if other_fields:
            batch["other_fields"] = other_fields
        return batch


__all__ = ["TextDocumentDataCollator"]
