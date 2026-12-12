# Leakage of missed PII (paper Sec. 3, Appx. D/F)

Ported from `/storage1/antoni/multimodal_memorization` (`src/onion_scrub`, `src/dataset/text_pretrain_*`,
`scripts/{prepare_reference_losses,eval_reference_pii_rmia_privasis}.py`, `bash_scripts/onion/`) and the
extraction-gain code of `pii_masker`. Long Stories (Short) is `long_stories` here (the source called it
`nemotron`, a name its paths and file names keep), the unscrubbed control is `scenario0`, a model config is
`<arch>_long_stories_<treatment>_ref`. On-disk formats (split JSON, checkpoint `non_lora_trainables.bin`, InfoRMIA CSV, reference pickles,
result CSVs) are the source's, so existing artifacts can be dropped in. Roots are in [`paths.py`](paths.py);
the drivers' copy of them is `bash_scripts/leakage/training/common.bash` (plus the attack roots in
`bash_scripts/leakage/attacks/common.bash`).

| Stage | Code | Drivers | Writes |
|---|---|---|---|
| 1. Splits | `data/` (`build_splits`, dataset classes, registry) + `config/leakage/datasets/` | `bash_scripts/leakage/data/` | `outputs/leakage/splits/<treatment>/text_pretrain_{members,non_members}.json` |
| 2. Training | `training/` (`finetune`) + `config/leakage/models/`, `config/leakage/deepspeed_stage2_constant.json` | `bash_scripts/leakage/training/` | `outputs/leakage/models/<method>/<config>_ref_<i>[_ep<N>]/` |
| 3. Attacks | `attacks/informia.py`, `attacks/extraction.py` | `bash_scripts/leakage/attacks/` | `outputs/leakage/{informia,extraction}/<method>/...` |
| 4. Analysis | `analysis/` (pickles, MIA bootstrap, detection rates, extraction gain) | `bash_scripts/leakage/analysis/` | `outputs/leakage/results/<method>/...` |

Everything the pipeline writes lands under one root, `outputs/leakage/` (`paths.OUTPUT_ROOT`):

```
outputs/leakage/
  splits/<treatment>/                          text_pretrain_{members,non_members}.json,
                                               pii_floor_injected.json, {split,masking,random}_stats.json
  models/<method>/<config>_ref_<i>[_ep<N>]/    non_lora_trainables.bin (+ epoch_<k>/ with SAVE_EPOCHS)
  informia/<method>/<config>_ref_<i>/          <dataset>.csv
  extraction/<method>/<config>_ref_<i>_ep<N>/  <dataset>_extract_t<N>_ep<k>_nobracket.json
  results/<method>/                            reference_pii_losses/<model>/<dataset>.pkl,
                                               reference_pii_losses/privasis_informia_4refs*_raw.csv (MIA bootstrap),
                                               detection_rates.yaml, extraction/<model>.parquet, extraction_gain/
```

The inputs copied in from elsewhere stay under `data/leakage/` (`paths.INPUT_ROOT`): the scrubber
outputs (`long_stories_short/scrubbed/`), the story profiles (`long_stories_short/profiles.json`) and
DCLM (`dclm.jsonl`). They are inputs the pipeline reads but does not produce, so they are kept apart
from its outputs. Slurm logs follow the repository's `outputs/logs/<topic>/` convention: `outputs/logs/leakage/`
(the submit scripts create it; `mkdir -p outputs/logs/leakage` before `sbatch`-ing a script directly).

## Running it

```bash
# 1. Inputs (scrubber outputs, profiles, DCLM) into data/leakage/, then all splits into outputs/leakage/splits/.
bash bash_scripts/leakage/data/fetch_inputs.bash            # SPLITS=1 also copies the source's built splits
bash bash_scripts/leakage/data/build_splits.bash            # COMPARE=<source nemotron dir> checks, writes nothing

# 2. Four models per treatment (reference_idx 0..3; 2k/2k+1 are the two halves of one shuffle).
bash bash_scripts/leakage/training/submit.bash bash_scripts/leakage/training/manifests/olmo1b.txt     # 1 epoch, InfoRMIA
REFS=0 EPOCHS=20 SAVE_EPOCHS=10,15 TIME=2-00:00:00 \
  bash bash_scripts/leakage/training/submit.bash bash_scripts/leakage/training/manifests/olmo1b.txt   # extraction
GPUS=4 LOCAL_BATCH_SIZE=4 TIME=06:00:00 \
  bash bash_scripts/leakage/training/submit.bash bash_scripts/leakage/training/manifests/olmo7b.txt   # Tab. 16, 7B
# one model: EPOCHS=1 bash bash_scripts/leakage/training/train.bash long_stories_short olmo_long_stories_presidio 0

# 3. Attacks (same manifests; each ref attacked as target against the refs outside its pair).
bash bash_scripts/leakage/attacks/submit_informia.bash bash_scripts/leakage/training/manifests/olmo1b.txt
bash bash_scripts/leakage/attacks/link_control.bash informia long_stories_short long_stories_short_random
CKPT_EPOCHS="10 15 20" bash bash_scripts/leakage/attacks/submit_extraction.bash bash_scripts/leakage/training/manifests/olmo1b.txt

# 4. Bootstrap and gains.
sbatch bash_scripts/leakage/analysis/informia_pickles_and_eval.bash long_stories_short
sbatch bash_scripts/leakage/analysis/extraction_gain.bash long_stories_short
```

Drivers launch through `bash_scripts/slurm_run.bash` (`PARTITION`, `MEM`, `--dry-run`).
Training defaults to DeepSpeed ZeRO-2 as in the paper (`DEEPSPEED=none` skips it for 1B). DeepSpeed
and the analysis's pandas come with the `leakage` extra: `uv sync --extra leakage` (add `--inexact` to
keep other extras' packages installed).

## Recipe

OLMo-2-0425-1B (7B: OLMo-2-1124-7B), constant LR 1e-5, no warmup, weight decay 0, effective batch 64,
bf16, gradient checkpointing, max length 4096, seed 2137 for every model: the paper's four "training
seeds" are the four `reference_idx` member draws. InfoRMIA uses the 1-epoch models; extraction uses
ref 0 trained 20 epochs (1B, checkpoints at 10/15/20) or 10 epochs (7B, 5/7/10).
MIA: per-PII mean of per-token InfoRMIA scores, TPR@5%FPR within PII type, 500 bootstrap draws.
Extraction gain: Dirichlet (Jeffreys) intervals, plus the "one hit flipped" range of Tab. 16.

## Feeding the paper figures

`src/edit_regen/visualization` reads `outputs/plot_data/` (untracked). Its links for this pipeline's runs point,
relatively, into `outputs/leakage/results/`:

| Link | Target | Files the figures read |
|---|---|---|
| `outputs/plot_data/informia/{long_stories_short,long_stories_short_random,gemma_long_stories,olmo7b_long_stories,olmo_long_stories_dclm}` | `../../leakage/results/<same name>` | `reference_pii_losses/privasis_informia_4refs_raw.csv` and the transfer CSV beside it, `privasis_informia_4refs_long_stories_scenario0_fn_raw.csv` |
| `outputs/plot_data/extraction/long_stories` | `../../leakage/results/long_stories/extraction` | the 20 `olmo_long_stories_only_*_ref_0_ep20.parquet` named in `config/visualization/panels/extraction.yaml` |

```bash
ln -sfn ../../leakage/results/long_stories_short outputs/plot_data/informia/long_stories_short   # likewise the other four
ln -sfn ../../leakage/results/long_stories/extraction outputs/plot_data/extraction/long_stories
```

Those files are copies of the paper's results, in the layout stage 4 writes, so rerunning stage 4
under the same `<method>` replaces them in place. The InfoRMIA CSVs come from
`/storage1/antoni/multimodal_memorization/out/informia/<method>/reference_pii_losses/`, and the extraction
parquets from pii_masker's `/storage4/scronion/data/eval/extraction/nemotron/`. The sources spell the
corpus `nemotron` (methods `nemotron_short`, `gemma_nemotron`, ..., parquets `olmo_nemotron_only_*`);
the copies were renamed to `long_stories` and their `model` / `dataset` (parquets: `dataset`, `corpus`,
`model_dir`, `source_file`) labels rewritten to match, so a fresh copy needs the same relabeling. The
parquets keep pii_masker's `only_` recipe tag (`olmo_long_stories_only_*`) under the method
`long_stories`. An extraction run of this
pipeline scores into `results/<its method>/extraction/<config>_ref_0_ep20.parquet` (`long_stories_short`
for the manifests above), so drawing it means relinking `outputs/plot_data/extraction/long_stories` and renaming
the runs in `extraction.yaml`. `olmo7b_long_stories` has no copy because its source
(`/storage4/antoni/informia/olmo7b_nemotron`) was missing when the others were copied. The OLMo2 7B panels need stage 4's output, or
the source's two CSVs, in `outputs/leakage/results/olmo7b_long_stories/reference_pii_losses/`.

`analysis/detection_rates.py` recomputes Fig. 2's x-axis into `results/<method>/detection_rates.yaml`;
the figures still read the recorded `config/visualization/mia_detection.yaml`.

## Known deviations kept from the source (they change numbers if fixed)

- The InfoRMIA KL term sums over the whole vocabulary, including y (Appx. D writes z != y).
- The paper's extraction runs came from an extended `extraction.py` not on disk; the port reproduces
  its survivor prompts and bans `redact` and `[` (`_nobracket`). By default it prompts from the
  reference half the 20-epoch model trained on; `--dataset long_stories_<t>_members` prompts from members.

Not ported: mockaroo / faker / `regen_lora_2x` / `regen_final` / `ip_gurom` variants. Splits for the
Tab. 14 ablations (`config/leakage/datasets/long_stories_appx_c8.yaml`) exist without model configs.
