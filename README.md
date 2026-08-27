# Standalone Edit ReGen

## Environment

```bash
uv sync --frozen
source .venv/bin/activate
```

Python 3.12, PyTorch 2.13.0 from the CUDA 12.6 wheel index, and Transformers
5.15.1 are locked in `uv.lock`.

## Commands

The package has two main entry points:

```bash
# Fine-tune a configured model.
torchrun --standalone --nproc_per_node=1 --module src.edit_regen.finetune \
  recipe/regen=low_lr

# Evaluate a checkpoint's copy/edit decisions.
python -m src.edit_regen.evaluate \
  evaluation.dataset_task=privasis_zero_vanilla_validation
```

Runs compose independent architecture, backbone, dataset, and training-recipe
groups directly—there is no one-file-per-experiment layer. See
[`config/README.md`](config/README.md) for the layout, overrides, cache
preprocessing, and adding new components.

Reusable code is grouped under `config`, `data`, `evaluation`, `models`,
`runtime`, and `trainer`; the root command modules only orchestrate those APIs.
