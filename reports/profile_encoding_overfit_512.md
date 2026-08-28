# Profile-Encoding Overfit-512 Run Report

Date: 2026-08-28  
Run: `profile_encoding_overfit_512`  
Checkpoint: `models/profile_encoding_overfit_512/model.pth`

## Executive summary

The run completed and the loading, optimization, and adapter-checkpoint paths
worked correctly. The saved checkpoint reloads exactly and contains updates to
the encoder, projector, shared canvas, and trainable profile-key output rows.

The intended overfit result was not achieved. Evaluation on the 512 training
profiles reached 14.49% overall token accuracy, 34.66% key-token accuracy,
11.31% value-token accuracy, and 0% exact profile match. Results on 512 held-out
profiles were effectively identical.

A conditioning ablation on 128 training profiles circularly reassigned each
projected profile representation to another target in the same batch. This
changed loss by only 0.000003 and did not reduce token accuracy. The trained
system therefore makes little meaningful use of profile identity. This does
not prove that every output is bit-for-bit identical, nor does it locate the
collapse specifically in the encoder or decoder path; it shows that changing
the supplied profile representation has negligible effect on the evaluated
objective.

## Run configuration and completion

The resolved run used:

- 512 fixed training profiles
- Effective global batch size: 512
- Per-device micro-batch size: 32
- Gradient accumulation steps recorded at runtime: 8
- Maximum optimizer steps: 500
- Constant learning rate: 0.001
- BF16 training
- Profile-encoder dropout: 0.1
- Frozen Qwen transformer backbone

The recorded gradient accumulation implies two training ranks:
`32 x 8 x 2 = 512`. The trainer reached global step 500 and epoch 500, which
confirms one effective pass over the fixed 512-profile set per optimizer step.
Runtime was 1,205.69 seconds (about 20 minutes), at 0.415 optimizer steps per
second.

Selected training trajectory:

| Step | Loss | Overall token accuracy | Exact match |
|---:|---:|---:|---:|
| 1 | 12.6725 | 0.00% | 0.00% |
| 50 | 6.7491 | 12.66% | 0.00% |
| 100 | 6.5068 | 16.27% | 0.00% |
| 200 | 6.1741 | 15.15% | 0.00% |
| 300 | 6.0451 | 13.50% | 0.00% |
| 400 | 6.0522 | 13.33% | 0.00% |
| 500 | 6.0225 | 14.31% | 0.00% |

Loss decreased substantially, but improvement largely plateaued around step
300 and exact match remained zero throughout training. The run predates the
key/value metric split, so its historical trainer state contains only overall
token accuracy and exact match. Key and value metrics below were calculated by
the post-run evaluation.

## Loading and checkpoint validation

All model evaluations were executed on the current node with
`CUDA_VISIBLE_DEVICES=0`. PyTorch saw exactly one GPU: physical GPU 0, an
NVIDIA L40.

The checkpoint validation found:

- File size: 9,575,730 bytes
- Checkpoint type: `profile_encoder_decoder_adapter`
- Format version: 1
- Saved adapter tensors: 61
- Saved adapter parameters: 4,777,729
- Matched adapter keys on reload: 61
- Unexpected keys: 0
- Metadata equality after reload: exact
- Saved-versus-reloaded adapter tensor equality: exact for every tensor

The loader reports 312 missing state keys. This is expected for this checkpoint
format: the frozen Qwen backbone is deliberately omitted from the adapter and
reloaded from `Qwen/Qwen3-0.6B`. The adapter loader separately validates that
the checkpoint contains exactly the expected trainable adapter keys.

No incomplete temporary checkpoint was left behind. The canonical checkpoint,
resolved configuration, saved arguments, and trainer state are all present.

## Reconstruction evaluation

The seeded, untrained profile stack and the trained adapter were evaluated on
the same 512 training profiles. The trained adapter was also evaluated on the
first 512 profiles of the held-out validation split.

| Model and split | Profiles | Tokens | Loss | Overall accuracy | Key accuracy | Value accuracy | Exact match |
|---|---:|---:|---:|---:|---:|---:|---:|
| Seeded untrained, train | 512 | 69,342 | 12.7496 | 0.00% | 0.00% | 0.00% | 0.00% |
| Trained, train | 512 | 69,342 | 6.0305 | 14.49% | 34.66% | 11.31% | 0.00% |
| Trained, held out | 512 | 69,699 | 6.0074 | 14.56% | 35.35% | 11.29% | 0.00% |

The trained checkpoint clearly differs from initialization and learned enough
to halve cross-entropy loss. However, training and held-out results are nearly
the same. The model did not memorize the fixed training profiles.

## Conditioning ablation

The ablation used 128 training profiles (17,337 target tokens). For each
micro-batch, the normally projected encoder representations were compared with
the same representations circularly shifted by one row while retaining each
row's original reconstruction target and output length.

| Conditioning | Loss | Overall token accuracy |
|---|---:|---:|
| Correct profile representation | 6.041377 | 14.54% |
| Representation from another profile | 6.041380 | 14.65% |

The loss increase was approximately `0.000003`. Accuracy did not deteriorate;
small logit changes instead increased it by about 0.12 percentage points. This
is strong evidence that the evaluated predictions are effectively
profile-independent.

This result has three possible, non-exclusive explanations:

1. The encoder/projector outputs have collapsed to nearly identical vectors.
2. The frozen transformer path is insensitive to the differences that remain
   between projected vectors.
3. The projected vectors affect logits slightly, but not enough to change the
   loss or selected tokens meaningfully.

The current ablation establishes the functional failure of conditioning but
does not distinguish those internal causes. Direct representation variance,
pairwise cosine similarity, and per-logit sensitivity measurements would do
so.

## What is and is not frozen

It is imprecise to describe the entire decoder output path as frozen.

The Qwen transformer and its original embedding/unembedding parameters are
frozen. Dense logits for ordinary vocabulary tokens, including PII value
tokens, use the frozen Qwen unembedding rows.

To accommodate the new profile field markers, the model clones the output rows
for the 20 `[KEY]` tokens into a separate trainable
`profile_output_weight` parameter (and a trainable marker bias if the original
output layer has a bias). During logit construction, the logits at those marker
IDs are overwritten with logits from the trainable rows. Consequently:

- `[KEY]` predictions use trainable output rows.
- PII value predictions use frozen Qwen output rows.
- The profile encoder, projector, shared canvas, marker input offsets, and
  key-specific output rows are part of the trainable adapter.

This distinction helps explain why key accuracy can improve more readily than
value accuracy without demonstrating successful profile conditioning.

## Evidence that optimization updated the stack

The saved adapter was compared with a deterministically seeded untrained stack.
Relative L2 parameter changes were:

| Component | Changed tensors | Relative L2 change |
|---|---:|---:|
| Encoder | 44 / 53 | 0.1376 |
| Projector | 5 / 6 | 0.2388 |
| Shared canvas | 1 / 1 | 0.8639 |
| Profile-key output weights | 1 / 1 | 1.8980 |

Thus gradients and optimizer updates reached every major trainable component.
The failure is not explained by the adapter remaining at initialization or by
the saved checkpoint omitting trained state. Instead, optimization converged to
a solution dominated by shared, profile-independent information such as canvas
content, output position, and marginal token/key statistics.

## Conclusion and recommended next checks

The mechanical training pipeline passed: configuration composition, pretrained
backbone loading, adapter optimization, atomic saving, metadata validation, and
checkpoint restoration all behaved as designed.

The learning proof failed. The run did not overfit the 512 profiles, and the
conditioning ablation shows that the model does not meaningfully depend on the
profile representation.

Before another 512-profile run, the most informative next checks are:

1. Overfit one profile, followed by eight profiles, with encoder dropout set to
   zero. A one-profile run should reach exact match if alignment and capacity
   are sound.
2. Measure encoder and projected-vector variance, pairwise cosine similarity,
   and per-sample logit changes under shuffled conditioning.
3. Track gradient norms separately for the encoder, projector, canvas, and
   profile-key output rows.
4. Compare normal and shuffled conditioning during training, not only after
   convergence, so collapse is visible immediately.
5. If the tiny canary still ignores conditioning, constrain or ablate the
   shared canvas/profile-independent path before increasing dataset size or
   training duration.
