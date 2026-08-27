# Slurm pipeline

Submit the complete dependency chain from the repository root:

```bash
bash slurm/submit_pipeline.bash
```

Submit from an activated Python environment. Slurm inherits that environment,
and the jobs invoke `python` and `torchrun` directly.

The default selects the bounded smoke data configuration. Pass any Hydra group
selections or value overrides without editing the job files:

```bash
bash slurm/submit_pipeline.bash \
  backbone=qwen3_0_6b \
  dataset/privasis_synthetic=full \
  recipe/regen=low_lr
```

The jobs run in this order: eight-CPU cache rebuild, one-GPU BF16
forward/backward preflight, training, then six bounded evaluations. The default
smoke data configuration trains on 512 samples; another data selection controls
its own sample count. All single-GPU stages are pinned to `sprint4`.
The composed config controls architecture, backbone, dataset, recipe, and
evaluation settings; the job files only control cluster resources. Evaluation covers a fresh
synthetic rematch, vanilla validation/test, hard validation/test, and a bounded
stream of the corpus parquet.

Inspect status and logs without Slurm accounting:

```bash
squeue -u "$USER"
tail -f slurm/logs/regen-cache-JOBID.out
```
