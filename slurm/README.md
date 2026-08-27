# Slurm pipeline

Submit the complete dependency chain from the repository root:

```bash
bash slurm/submit_pipeline.bash
```

The jobs run in this order: eight-CPU cache rebuild, one-GPU BF16
forward/backward preflight, 512-sample training, then six 16-sample evaluations.
All single-GPU stages are pinned to `sprint4`.
Training uses 32 samples per microbatch and gradient accumulation 4, yielding 16
microbatches and four optimizer steps on one GPU. Evaluation covers a fresh
synthetic rematch, vanilla validation/test, hard validation/test, and a bounded
stream of the corpus parquet.

Inspect status and logs without Slurm accounting:

```bash
squeue -u "$USER"
tail -f slurm/logs/regen-cache-JOBID.out
```
