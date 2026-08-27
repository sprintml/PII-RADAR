# Standalone Edit ReGen

This repository contains only the text-only Edit ReGen training,
preprocessing, legacy autoregressive inference helpers, and copy/edit
evaluation code migrated from source commit
`2a341601660c6e57eb728e2ef48ba8146acff38f`.

It intentionally contains no MOKA, MIAS, DeepSpeed, custom masked-attention
models, or multimodal dependencies. Standard Llama, OLMo, Gemma, Falcon, Smol,
and ReGen/Qwen loading goes through public Hugging Face auto classes with native
SDPA.

## Environment

```bash
uv sync --frozen
```

Python 3.12, PyTorch 2.13.0 from the CUDA 12.6 wheel index, and Transformers
5.15.1 are locked in `uv.lock`.

## Cluster execution

CUDA model loading, GPU checks, training, and evaluation must be submitted to
Slurm. The login node is limited to file work, dependency setup, static checks,
and CPU-only tests. Single-GPU stages run on `sprint4`; see `slurm/README.md`
for the submission chain.

`src/edit_regen/inference.py` is retained as standalone legacy AR inference.
It expects ordinary dense causal-LM logits and is not compatible with ReGen's
compact edit logits. ReGen checkpoints are evaluated with
`python -m src.edit_regen.evaluation.regen`.
