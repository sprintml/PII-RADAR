"""ReGen detection evaluation.

The ReGen models are scored on detection alone: whether the copy gate marks the
PII the editor targets, over the benchmarks in ``config/tasks/regen_eval.yaml``.
Nothing here decodes what the editor would write. The one measurement of
replacement quality is the gold-span CTC diagnostic the training loop records
beside its validation (``trainer.replacement_callbacks``); it is a training
signal, not a benchmark.

    python -m src.edit_regen.evaluate preset=regen_new_better \
        evaluation.phase=detection evaluation.target_ckpt_path=...

``phase=detection`` scores the transfer benchmarks, or the tasks named;
``phase=gate`` scores one AI4Privacy task and selects a threshold on English
validation only. Both record the whole copy-threshold grid -- the sweep is a
broadcast axis over probabilities the same forward pass produced -- so every
aggregate and every per-type recall is a curve rather than one number, and only
selection is restricted. Every task writes its own
``<task>_<phase>_metrics.json``.

``gate`` scores the copy gate over whole PII at every threshold, ``masks``
aligns a batch's PII annotations with its tokens, and ``detection`` runs a
phase end to end and writes its artifacts.
"""
