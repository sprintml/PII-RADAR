<h1 align="center">PII-RADAR: Rapid Detection and Replacement for PII Scrubbing</h1>

<p align="center">
  Antoni Kowalczuk<sup>1*</sup> ·
  Bartłomiej Marek<sup>1*</sup> ·
  Om Thakkar<sup>2</sup> ·
  Adam Dziedzic<sup>1</sup> ·
  Franziska Boenisch<sup>3,4,5†</sup>
</p>

<p align="center">
  <sup>1</sup>CISPA Helmholtz Center for Information Security ·
  <sup>2</sup>OpenAI ·
  <sup>3</sup>TU Munich ·
  <sup>4</sup>Fraunhofer AISEC ·
  <sup>5</sup>Munich Center for Machine Learning<br>
  <sup>*</sup>Equal contribution · <sup>†</sup>Work done at CISPA
</p>

<p align="center"><b>Under review at ICLR 2027</b></p>

<p align="center">
  <a href="https://huggingface.co/SprintML/ReGen">Model card</a> ·
  <a href="website/index.html">Project page source</a> ·
  <a href="src/README.md">Developer guide</a> ·
  <a href="#citation">BibTeX</a>
</p>

<p align="center">
  <img src="assets/teaser.png" alt="Leakage of missed PII against PII detection rate for PII-RADAR and eight scrubber baselines" width="560">
</p>

<p align="center">
  <em>PII-RADAR has the highest detection rate and the lowest leakage of the PII it misses.</em><br>
  Each point is a scrubber. The horizontal axis is the share of PII it detects. The vertical axis is the
  success of a membership inference attack (TPR at 1% FPR) on the PII it missed, against an LLM trained on
  the scrubbed data. The dashed line is the same attack on an LLM trained without scrubbing.
</p>

## Abstract

Large language models have been shown to leak their training data, which becomes a privacy risk when this
data contains personal information. In practice, vulnerable data is commonly removed using scrubbers, i.e.,
tools that detect personally identifiable information (PII) in a document and remove it before training.
However, scrubbers are imperfect and miss some PII in the training data. In this work, we first show that,
while scrubbing leaves less information exposed, the PII it misses becomes significantly more vulnerable. The
leakage we observe increases with the detection rate, so scrubbers with stronger detectors increase the risk
for missed PII. We identify PII removal as the primary cause of this leakage, because it leaves only a small
amount of real PII in the dataset, which the model then memorizes. While synthetic rewriting of the detected
PII should, in theory, resolve this issue, current rewriting tools generate highly repetitive or malformed
text, increasing the risk similarly to removal. To address this issue, we propose PII-RADAR, a novel scrubber
that replaces each detected PII with a realistic one of the same type, drawn from a pool of validated
synthetic identities and formatted to match the original document. Contrary to other rewriting scrubbers,
PII-RADAR's replacements are diverse, well-formed, and non-repetitive, lowering the privacy risk of any PII it
misses by up to 3× compared to baselines. Moreover, PII-RADAR outperforms all evaluated scrubbers on five of
seven benchmarks, establishing a new state of the art in PII detection, while being up to 10× faster than
other scrubbers that replace rather than redact.

## Key results

- **Scrubbing makes missed PII leak more.** After scrubbing, some PII types become up to 14× more extractable
  from the trained LLM. The effect appears for every scrubber we test, and also when PII is masked at random
  at a matching detection rate.
- **Realistic replacements remove most of that increase.** Under PII-RADAR, the attack's TPR at 1% FPR on
  missed PII rises from 7.3% without scrubbing to 11.6%. The best baseline, Anonymizer 4B, reaches 27.1%.
- **The replacements are valid and diverse.** 92.3% of PII-RADAR's replacements are well-formed and none is a
  placeholder. Its ten most frequent values account for 0.07% of all replacements.
- **Detection is state of the art and fast.** PII-RADAR has the highest detection rate on five of seven
  public benchmarks and runs 3–10× faster than other scrubbers that replace PII.

## Method

<p align="center">
  <img src="assets/method.png" alt="Overview of PII-RADAR: a synthetic profile and the document pass through an LLM once, a copy gate marks PII tokens, and CTC decoding writes the replacements" width="860">
</p>

PII-RADAR draws a synthetic profile from a pool of 10.7M validated identities and places it, as text, before
the document. An LLM reads the profile and the document together in a single forward pass. A copy gate then
decides for every document token whether it is PII, as a binary decision with no PII type classifier. Tokens
above the copy threshold are copied unchanged. Each detected PII span is expanded ten-fold and decoded with
CTC into a value from the profile, written in the format of the PII it replaces, so a replacement can be
shorter or longer than the original.

## This repository

This is the code for the paper: the PII-RADAR model with its training and evaluation, the pipelines that
build its training data, the experiments that measure the leakage of missed PII, and the scripts that render
the paper's figures. In the code, the model is called **ReGen** (package `edit_regen`, Hub repository
`SprintML/ReGen`).

| Path | Contents |
|---|---|
| `src/edit_regen/models`, `trainer`, `data`, `runtime` | The model (Qwen3-0.6B run bidirectionally, copy gate, CTC replacement), its trainer and its data loading |
| `src/edit_regen/finetune.py`, `evaluate.py`, `evaluation/` | Training and PII detection evaluation entry points |
| `src/datagen` | Builds the synthetic profile pool, the template datasets and the Long Stories (Short) corpus |
| `src/leakage` | Leakage of missed PII: data splits, LLM training on scrubbed data, membership inference and extraction attacks, analysis |
| `src/edit_regen/hub` | Standalone inference code and export for the Hugging Face release |
| `src/edit_regen/visualization` | The paper's figures |
| `config/` | Hydra configuration: `pii-radar/` for training and evaluation, `leakage/`, `visualization/`, `tasks/` |
| `bash_scripts/` | Launchers for Slurm and local runs |
| `docs/` | Training behavior and data rebuild guides |
| `website/` | The project page |

## Getting started

```bash
uv sync --frozen
source .venv/bin/activate
```

Python 3.12, PyTorch 2.13.0 and Transformers 5.15.1 are pinned in `uv.lock`.

### Scrub documents

The Hub repository holds the inference code, configuration and tokenizer, but not the weights. Train a model
or obtain a checkpoint, write an export directory with `python -m src.edit_regen.hub.export`, and load it:

```python
from transformers import AutoModel

model = AutoModel.from_pretrained("/path/to/ReGen", trust_remote_code=True).to("cuda").eval()

docs = ["Contact Ann Lee at ann.lee@example.org or +1 415 555 0134."]
out = model.regenerate(docs, profiles=["given_name:Mark; last_name:Twain; email:mark.twain@example.com"])

out.texts      # the documents with their PII replaced
out.edits      # per document: (original span ids, replacement ids) pairs
out.copy_mask  # True where a source token was copied
```

Pass `sample_profiles=True` instead of `profiles=` to draw each profile from the training pool, which needs
the pool cache on disk. The [model card](src/edit_regen/hub/cards/ReGen.md) documents the full interface.

### Train and evaluate

```bash
# Build the profile and template caches once, then train.
bash bash_scripts/cache/precompute_10m_profiles.bash --workers 64
bash bash_scripts/cache/precompute_template_profiles.bash --workers 128 --language all
bash bash_scripts/cache/precompute_template_profiles.bash --workers 32 --language all \
  --insert-ip --sample-documents 100000
bash bash_scripts/train.bash preset=regen_new_better

# Score PII detection on the benchmarks.
sbatch bash_scripts/slurm_run.bash bash_scripts/eval/regen_detection.bash experiment_name=<run>
```

## Documentation

- [Developer guide](src/README.md): every command for training, evaluation, Hub export and figures.
- [Configuration](config/README.md): the config layout, the settings most often tuned, and adding a variant.
- [Training behavior](docs/training_behavior.md): how the model, datasets and evaluators behave at runtime.
- Data rebuild guides: [profiles](docs/datagen/profiles.md), [templates](docs/datagen/templates.md),
  [stories](docs/datagen/stories.md).
- [Leakage experiments](src/leakage/README.md) and
  [paper figures](src/edit_regen/visualization/README.md).

## Citation

```bibtex
@inproceedings{kowalczuk2027piiradar,
  title     = {{PII-RADAR}: Rapid Detection and Replacement for {PII} Scrubbing},
  author    = {Kowalczuk, Antoni and Marek, Bart{\l}omiej and Thakkar, Om and Dziedzic, Adam and Boenisch, Franziska},
  booktitle = {Under review at the International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
