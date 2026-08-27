# Validation record

Validated on 2026-08-27.

## Login-node checks

- `uv sync --frozen`: passed with Python 3.12.12.
- Runtime pins: PyTorch 2.13.0+cu126, CUDA wheel runtime 12.6,
  Transformers 5.15.1.
- `python scripts/audit_standalone.py`: passed for 28 Python modules.
- `pytest -q`: 18 passed.
- Full Edit ReGen module import sweep: passed without CUDA model loading.
- No `src/moka` or `src/mias` directory, forbidden import, custom masked model,
  or legacy `batch_*` model key remains.
- No direct DeepSpeed, FlashAttention, Triton, PEFT, Whisper, pandas, sklearn,
  torchvision, or torchaudio dependency. Pandas is also absent transitively.

## Data and Slurm checks

| Stage | Final job | Result |
|---|---:|---|
| Arrow cache | 473856 | 22,646 rows; fingerprint `93150efaed12` |
| GPU preflight | 473863 | sprint4 NVIDIA L40; CUDA 12.6; BF16 forward/backward passed |
| Training | 473870 | epoch 1.0; global step 4; 16 microbatches |
| Evaluation | 473871 | six 16-sample evaluations passed |

The full checkpoint reload matched 313 keys with zero missing and zero
unexpected keys. Training wrote Hugging Face model/tokenizer files,
`regen_state.pt`, `trainer_state.json`, `training_args.bin`, and
`saved_config.json` under `models/smoke/regen_naive/regen_qwen3_0.6B`.

## Evaluation outputs

| Task | Tokens | TPR | TNR |
|---|---:|---:|---:|
| fresh synthetic | 13,377 | 0.993355 | 0.153279 |
| vanilla validation | 8,493 | 0.952628 | 0.306777 |
| vanilla test | 12,608 | 0.897284 | 0.216098 |
| hard validation | 15,635 | 0.956317 | 0.264296 |
| hard test | 14,457 | 0.946888 | 0.265545 |
| streamed corpus | 18,151 | 0.974684 | 0.119657 |

All JSON files passed count, rate, sample-count, and checkpoint-path invariants.

## Source-checkout note

The migration read source only from commit
`2a341601660c6e57eb728e2ef48ba8146acff38f`. The source checkout was already
dirty at the start and was not used as a write target. During validation, a
concurrent modification appeared in its `src/edit_regen/inference.py`; it was
not copied back, reverted, or otherwise touched by this migration.
