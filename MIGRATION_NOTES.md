# Migration provenance

- Source repository: `/storage1/antoni/multimodal_memorization`
- Source commit: `2a341601660c6e57eb728e2ef48ba8146acff38f`
- Copied scope: `src/edit_regen`, `bash_scripts/regen`,
  `config/models/regen_naive.yaml`, `config/datasets/privasis.yaml`, and
  `config/datasets/regen_eval.yaml`.
- The source checkout is not modified by this migration.

## Unmodified-copy import baseline

Before standalone changes, the copied modules failed as expected because the
MOKA/MIAS trees were deliberately not copied:

```text
src.edit_regen.text_config: ModuleNotFoundError: No module named 'src.moka'
src.edit_regen.data.factory: ModuleNotFoundError: No module named 'src.moka'
src.edit_regen.inference: ModuleNotFoundError: No module named 'src.moka'
src.edit_regen.finetune: ModuleNotFoundError: No module named 'src.moka'
```

With Transformers 5.15.1, the unmodified `RegenTokenizer` then failed at the
public API boundary:

```text
TypeError: PreTrainedTokenizerBase.add_special_tokens() got an unexpected
keyword argument 'replace_additional_special_tokens'
```

Transformers 5 renamed that keyword to `replace_extra_special_tokens`; the
standalone tokenizer uses the new public API.

The next reproduced boundary was the removal of `TrainingArguments.warmup_ratio`.
Transformers 5.15.1 accepts a fractional `warmup_steps` value and computes its
ceiling against total steps, so the copied `0.03` ratio is represented as
`warmup_steps: 0.03` without changing scheduler behavior.

The first Slurm training launch also demonstrated that merely unsetting
`VIRTUAL_ENV` does not remove an inherited environment's `bin` directory from
`PATH`: bare `torchrun` selected the source checkout's Python 3.10 environment.
The standalone wrapper therefore launches `uv run --frozen torchrun`, ensuring
that distributed workers use this repository's locked Python 3.12 environment.

The locked launch then reproduced another Transformers 5 removal:
`TrainingArguments.half_precision_backend`. BF16 is selected directly, so the
obsolete `--half_precision_backend auto` flag was removed.

The first completed optimizer step reached custom metric logging and reproduced
the removal of Trainer's private `_nested_gather` helper. ReGen logging now uses
the public `Accelerator.gather` API for the same cross-rank sums.
