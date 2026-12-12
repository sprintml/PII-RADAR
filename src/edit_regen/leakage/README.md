# Leakage of missed PII (paper Sec. 3, Appx. D/F)

Ported from `/storage1/antoni/multimodal_memorization` (`src/onion_scrub`, `src/dataset/text_pretrain_*`,
`scripts/{prepare_reference_losses,eval_reference_pii_rmia_privasis}.py`, `bash_scripts/onion/`) and the
extraction-gain code of `pii_masker`. Internal names keep the source's spelling: Long Stories (Short) is
`nemotron`, the unscrubbed control is `scenario0`, a model config is `<arch>_nemotron_<treatment>_ref`.
On-disk formats (split JSON, checkpoint `non_lora_trainables.bin`, InfoRMIA CSV, reference pickles,
result CSVs) are the source's, so existing artifacts can be dropped in. Roots are in [`paths.py`](paths.py).

| Stage | Code | Drivers | Writes |
|---|---|---|---|
| 1. Splits | `data/` (`build_splits`, dataset classes, registry) + `config/leakage/datasets/` | `bash_scripts/leakage/data/` | `data/leakage/long_stories_short/<treatment>/text_pretrain_{members,non_members}.json` |
| 2. Training | `training/` (`finetune`) + `config/leakage/models/`, `config/leakage/deepspeed_stage2_constant.json` | `bash_scripts/leakage/training/` | `outputs/leakage/<method>/<config>_ref_<i>[_ep<N>]/` |
| 3. Attacks | `attacks/informia.py`, `attacks/extraction.py` | `bash_scripts/leakage/attacks/` | `evaluation_outputs/leakage/{informia,extraction}/<method>/...` |
| 4. Analysis | `analysis/` (pickles, MIA bootstrap, detection rates, extraction gain) | `bash_scripts/leakage/analysis/` | `evaluation_outputs/leakage/results/<method>/...` |

## Running it

```bash
# 1. Inputs (scrubber outputs, profiles, DCLM) into data/leakage/, then all splits.
bash bash_scripts/leakage/data/fetch_inputs.bash            # SPLITS=1 also copies the source's built splits
bash bash_scripts/leakage/data/build_splits.bash            # COMPARE=<source nemotron dir> checks, writes nothing

# 2. Four models per treatment (reference_idx 0..3; 2k/2k+1 are the two halves of one shuffle).
bash bash_scripts/leakage/training/submit.bash bash_scripts/leakage/training/manifests/olmo1b.txt     # 1 epoch, InfoRMIA
REFS=0 EPOCHS=20 SAVE_EPOCHS=10,15 TIME=2-00:00:00 \
  bash bash_scripts/leakage/training/submit.bash bash_scripts/leakage/training/manifests/olmo1b.txt   # extraction
GPUS=4 PARTITION=tmp LOCAL_BATCH_SIZE=4 TIME=06:00:00 \
  bash bash_scripts/leakage/training/submit.bash bash_scripts/leakage/training/manifests/olmo7b.txt   # Tab. 16, 7B
# one model: EPOCHS=1 bash bash_scripts/leakage/training/train.bash nemotron_short olmo_nemotron_presidio 0

# 3. Attacks (same manifests; each ref attacked as target against the refs outside its pair).
bash bash_scripts/leakage/attacks/submit_informia.bash bash_scripts/leakage/training/manifests/olmo1b.txt
bash bash_scripts/leakage/attacks/link_control.bash informia nemotron_short nemotron_short_random
CKPT_EPOCHS="10 15 20" bash bash_scripts/leakage/attacks/submit_extraction.bash bash_scripts/leakage/training/manifests/olmo1b.txt

# 4. Bootstrap and gains.
sbatch bash_scripts/leakage/analysis/informia_pickles_and_eval.bash nemotron_short
sbatch bash_scripts/leakage/analysis/extraction_gain.bash nemotron --prompt-cut tokalign
```

Drivers launch through `bash_scripts/{cispa,sprint}_run.bash` (`CLUSTER=sprint`, `--dry-run`).
Training defaults to DeepSpeed ZeRO-2 as in the paper; `deepspeed` is not in `pyproject.toml`
(install it into the environment, or use `DEEPSPEED=none` for 1B). The analysis needs pandas
(`uv sync --extra plots`).

## Recipe

OLMo-2-0425-1B (7B: OLMo-2-1124-7B), constant LR 1e-5, no warmup, weight decay 0, effective batch 64,
bf16, gradient checkpointing, max length 4096, seed 2137 for every model: the paper's four "training
seeds" are the four `reference_idx` member draws. InfoRMIA uses the 1-epoch models; extraction uses
ref 0 trained 20 epochs (1B, checkpoints at 10/15/20) or 10 epochs (7B, 5/7/10).
MIA: per-PII mean of per-token InfoRMIA scores, TPR@5%FPR within PII type, 500 bootstrap draws.
Extraction gain: Dirichlet (Jeffreys) intervals, plus the "one hit flipped" range of Tab. 16.

## Feeding the paper figures

`src/edit_regen/visualization` reads `plot_data/`, whose links still point into multimodal_memorization.
To read this pipeline's results instead:

```bash
ln -sfn ../../evaluation_outputs/leakage/results/nemotron_short plot_data/informia/nemotron_short   # likewise *_random, olmo7b, dclm
ln -sfn ../../evaluation_outputs/leakage/results/nemotron/extraction plot_data/extraction/nemotron
```

`analysis/detection_rates.py` recomputes Fig. 2's x-axis into `results/<method>/detection_rates.yaml`;
the figures still read the recorded `config/visualization/mia_detection.yaml`.

## Known deviations kept from the source (they change numbers if fixed)

- InfoRMIA PII positions are off by one token: the position code assumes the document's last token ends
  the input, but the datasets append EOS, so a PII is scored on its tokens 2..n plus the next token
  (`attacks/pii_tokens.get_pii_positions_values`, marked NOTE).
- The InfoRMIA KL term sums over the whole vocabulary, including y (Appx. D writes z != y).
- `anonymizer_4b_masked` counts a reformatted phone/card/IP as missed; `build_splits --strict-masking`
  applies the paper's "all characters unchanged" rule.
- The paper's extraction runs came from an extended `extraction.py` not on disk; the port reproduces
  its survivor prompts and bans `redact` and `[` (`_nobracket`). By default it prompts from the
  reference half the 20-epoch model trained on; `--dataset nemotron_<t>_members` prompts from members.

Not ported: mockaroo / faker / `regen_lora_2x` / `regen_final` / `ip_gurom` variants. Splits for the
Tab. 14 ablations (`config/leakage/datasets/nemotron_appx_c8.yaml`) exist without model configs.
