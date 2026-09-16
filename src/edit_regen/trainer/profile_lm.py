"""Trainer for the autoregressive profile LM.

The objective is Hugging Face's own: `LlamaForCausalLM` shifts the labels and
returns the token-mean cross entropy, so there is no `compute_loss` override
and no loss weighting to configure.  What this class adds is what a bare
`Trainer` cannot do here:

* length-grouped batching over the cache's precomputed lengths.  Profiles run
  ~246 +/- 15 tokens, so grouping cuts padding to nearly nothing without any
  packing -- and a bare `Trainer` under `train_sampling_strategy:
  group_by_length` would instead iterate the whole dataset on every rank to
  recover lengths it already has on disk;
* a `profile_lm_objective.json` sidecar next to the final `model.pth`, so the
  sampling evaluation can refuse a checkpoint trained on a different schema,
  grammar or key-order policy than the one it is about to score;
* dropping the collator's ragged `other_fields` before the forward pass, so
  neither the training step nor the evaluation loop relies on the backbone's
  `**kwargs` tolerating an unexpected keyword.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from transformers import Trainer

from .sampling import PrecomputedLengthGroupedSamplerMixin


PROFILE_LM_OBJECTIVE_FILENAME = "profile_lm_objective.json"
# What the sidecar's `objective` string means: one causal pass over one
# profile, every token supervised, key order drawn per profile at cache build.
PROFILE_LM_OBJECTIVE = "profile-lm-shuffled-keys-v1"


class ProfileLMTrainer(PrecomputedLengthGroupedSamplerMixin, Trainer):
    """Teacher-forced causal LM over serialized profiles."""

    def _prepare_inputs(self, inputs):
        """Drop the collator's ragged metadata before the forward pass.

        `TextDocumentDataCollator` keeps every non-model column under
        `other_fields` -- here the token roles, field ids and drawn key order,
        which the generation validation reads off the cache directly. A stock
        `LlamaForCausalLM` tolerates the extra keyword, but only because its
        forward ends in `**kwargs`; dropping it here means neither the training
        step nor the evaluation loop depends on that.
        """
        if isinstance(inputs, dict) and "other_fields" in inputs:
            inputs = {
                name: value
                for name, value in inputs.items()
                if name != "other_fields"
            }
        return super()._prepare_inputs(inputs)

    def _cache_manifests(self) -> list[dict[str, Any]]:
        """Every training cache's manifest, in dataset order.

        The sidecar records what the model was actually trained against rather
        than what the config asked for, so a run started from an overridden
        `data.tasks` still describes itself correctly.
        """
        from torch.utils.data import ConcatDataset, Subset

        def walk(dataset) -> list[dict[str, Any]]:
            if isinstance(dataset, ConcatDataset):
                return [entry for child in dataset.datasets for entry in walk(child)]
            if isinstance(dataset, Subset):
                return walk(dataset.dataset)
            manifest = getattr(dataset, "manifest", None)
            return [manifest] if isinstance(manifest, dict) else []

        return walk(self.train_dataset)

    def finalize_training_artifacts(self, checkpoint_path: str | Path) -> Path:
        """Write the objective sidecar next to the final checkpoint."""
        checkpoint_path = Path(checkpoint_path)
        manifests = self._cache_manifests()
        first = manifests[0] if manifests else {}
        # Several caches (the pool's two subsets) are one corpus only while
        # they agree on the contract; disagreement is recorded, not averaged.
        def unique(name: str) -> Any:
            values = {
                json.dumps(manifest.get(name), sort_keys=True)
                for manifest in manifests
            }
            return first.get(name) if len(values) <= 1 else "<mixed>"

        payload = {
            "objective": PROFILE_LM_OBJECTIVE,
            "profile_schema": unique("profile_schema"),
            "profile_keys": unique("profile_keys"),
            "profile_serialization": unique("profile_serialization"),
            "key_order": unique("key_order"),
            "key_order_seed": unique("key_order_seed"),
            "key_order_policy": unique("key_order_policy"),
            "input_layout": unique("input_layout"),
            "cache_algorithm": unique("algorithm"),
            "lm_repository": unique("lm_repository"),
            "lm_revision": unique("lm_revision"),
            "lm_tokenizer_fingerprint": unique("lm_tokenizer_fingerprint"),
            "lm_special_tokens": unique("lm_special_tokens"),
            "train_caches": [
                {
                    "subset": manifest.get("subset"),
                    "rows": (manifest.get("splits", {}).get("train") or {}).get(
                        "record_count"
                    ),
                }
                for manifest in manifests
            ],
            "final_checkpoint": str(checkpoint_path.resolve()),
        }
        destination = Path(self.args.output_dir) / PROFILE_LM_OBJECTIVE_FILENAME
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".json.tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, destination)
        return destination


__all__ = [
    "PROFILE_LM_OBJECTIVE",
    "PROFILE_LM_OBJECTIVE_FILENAME",
    "ProfileLMTrainer",
]
