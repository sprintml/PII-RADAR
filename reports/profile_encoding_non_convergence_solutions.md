# Profile-Encoding Non-Convergence: Diagnosis and Solution Plan

Date: 2026-08-28  
Source run: `profile_encoding_overfit_512`  
Source report: `reports/profile_encoding_overfit_512.md`  
Reference method: Mezentsev and Oseledets, *Exploring the Hidden Capacity of
LLMs for One-Step Text Generation* (EMNLP 2025)

## Executive summary

The failed 512-profile run should not be treated as evidence against the
paper's proto-token result. The run changes the paper's control in several
material ways at once: it makes Qwen bidirectional, replaces directly optimized
per-text proto-tokens with an encoder trained jointly over 512 profiles, uses
BF16 trainable parameters, trains for one tenth as many steps at one tenth the
learning rate, clips every update, and shares the canvas across twice as many
texts as the paper tested.

Additional diagnostics identify three distinct problems:

1. **Decoder protocol mismatch.** The paper uses the pretrained model's native
   causal mask. This repository explicitly sets `is_causal=False`. A controlled
   local optimization on the same 138-token profile reached 89.13% best token
   accuracy with causal attention but only 42.75% with bidirectional attention.
2. **The learned representation has collapsed.** Across 128 training profiles,
   trained projected vectors have mean pairwise cosine similarity `0.999996`.
   Circularly shuffling them changes the evaluated loss by only about
   `0.000003`, as documented in the source report.
3. **One Qwen-0.6B profile-specific proto-token plus the repeated canvas is not yet
   shown to have enough capacity for a complete profile.** A paper-style
   free-vector control exactly fit 32- and 64-token prefixes, but one seed did
   not reach the paper's 99% criterion for 90-, 128-, or 138-token prefixes.
   This is a decoder-capacity and optimization question that must be resolved
   before asking an encoder to predict the proto-token.

The highest-value next step is therefore not another 512-profile encoder run.
It is a faithful, causal, FP32, direct-proto-token oracle harness. Once that
establishes the attainable length for the chosen backbone and serialization,
the project can separate decoder capacity, shared-canvas capacity, and encoder
mapping into independent gates.

## 1. What the paper establishes—and what it does not

The paper establishes an existence result: for many individual texts and
tested Pythia/Llama backbones, directly optimized vectors can elicit many
parallel token predictions from a frozen causal LM. Its successful input is

```text
[e, m, m, ..., m]
```

with standard causal masking. The target at position `i` depends on `e` and the
preceding copies of `m`. The official capacity script directly creates two
unconstrained vectors and optimizes them for one text.

The paper does **not** demonstrate that a parametric text encoder can find these
vectors for unseen or even training texts. It explicitly leaves construction of
such an encoder as future work. Nor does it test Qwen, this profile
serialization, or a single canvas shared across 512 texts. Its 99% capacity
threshold is token accuracy, not a guarantee of exact sequence match, and the
authors note that even 5,000 iterations can be insufficient.

This distinction creates two separate research questions:

- **Oracle question:** does an adequate `(e, m)` solution exist for this target,
  serialization, length, and backbone?
- **Encoder question:** if it exists, can one encoder map each profile into a
  suitable `e` region while using a shared `m`?

The current run attempted both questions jointly. Its failure cannot locate
which boundary was crossed.

## 2. Material differences from the reference control

| Dimension | Paper and official code | Current run | Likely consequence |
|---|---|---|---|
| Attention | Native causal LM | Qwen forced bidirectional | Changes the mechanism and exposes every trained position to future canvas copies |
| Profile-specific vector | Free `e` optimized per text | Encoder + projector predict `e` | Solves the paper's unproven future-work problem rather than its control |
| Canvas vector | The unshared control optimizes per-text `m`; the paper also studies sharing either token in groups up to 256 and uses shared `m` as its stated default for later experiments | One `m` shared by all 512 profiles | Stronger coupling and more initialization sensitivity |
| Initialization | Raw vectors sampled from `N(0,1)` | Canvas sampled from the embedding table's mean/std; projector `alpha` initialized from embedding RMS, both about `0.029` RMS | About 34 times smaller at initialization; trained `alpha` later reached `0.0498`, still about 20 times below unit RMS |
| Optimizer | AdamW, LR `0.01`, betas `(0.9, 0.9)`, weight decay `0.01` | AdamW, LR `0.001`, betas `(0.9, 0.999)`, weight decay `0` | Very different search dynamics |
| Iterations | Up to 5,000, with early stop | 500 | One tenth of the paper's already-limited budget |
| Precision | The paper does not specify it; official unshared-capacity code defaults to an FP32 model/parameters, while sharing code uses BF16 autocast with FP32 parameters | Frozen model and all 61 trainable tensors are BF16 | Coarse trainable updates and BF16 optimizer moments |
| Gradient clipping | None in the official scripts | Norm `1.0` | Every recorded update was clipped in this run |
| Restarts | Shared-token Table 2 uses ten seeds and reports seed averages plus per-text best-of-ten; official scripts otherwise default to one run unless overridden | One seed | Does not probe known initialization sensitivity |
| Backbone | Pythia and Llama families | Qwen3-0.6B | Capacity is explicitly architecture-dependent |
| Target domain | Natural text and random word sequences in the main study | Structured profiles with IDs, phone numbers, URLs, and new key tokens | Less help from the pretrained LM distribution |
| Output head | Original head frozen | Twenty key-token rows trainable; value rows frozen | Encourages a schema/key shortcut and makes key accuracy incomparable to value accuracy |
| Dropout | No encoder in the capacity control | Encoder dropout `0.1` | Adds noise to the already weak identity signal |

The official implementation supporting these details is linked in the sources
section. In particular, `train_two_vector_capacity.py` sets 5,000 iterations,
FP32 by default, `N(0,1)` initialization, and AdamW with the paper's optimizer
settings. `utils.py` constructs the exact `[e] + [m] * (N - 1)` layout.

## 3. Confirmed findings and plausible failure mechanisms

### 3.1 The decoder is genuinely bidirectional

`ProfileEncoderDecoder.__init__` changes both the decoder config and attention
modules at `src/edit_regen/models/profile_encoder_decoder.py:114-123`.
Transformers 5.15.1 honors that setting: its `create_causal_mask` switches to
`create_bidirectional_mask` when `config.is_causal` is false
(`.venv/lib/python3.12/site-packages/transformers/masking_utils.py:915-926`).

This is not a harmless implementation detail. The paper relies on the causal
prefix structure. The repository also supplies `N` canvas copies after `e` and
ignores the final logit through causal-label shifting. That last copy would be
inert under a causal mask, but under a bidirectional mask it can affect every
trained logit.

The local direct-vector control confirms a large functional difference:

| Mask | Target length | Updates | Best overall accuracy | Final overall accuracy |
|---|---:|---:|---:|---:|
| Causal | 138 | 5,000 | 89.13% | 86.23% |
| Bidirectional | 138 | 5,000 | 42.75% | 40.58% |

Both variants used the same Qwen3-0.6B weights, profile, seed, FP32 precision,
`N(0,1)` proto-token initialization, and paper optimizer. The comparison
therefore makes restoring causal attention the highest-confidence fidelity
fix. Both arms used the paper-style `N` inputs and unshifted CE against `N`
targets, rather than the repository's `N + 1` inputs followed by shifted CE.
Both arms also optimized the added key-marker output rows, identically;
Section 4 explains why this is a favorable production-format control rather
than a fully faithful frozen-head reproduction.

These were exploratory inline controls on cached training row 0: source row
`760772`, source ID
`96715148e47ea1b1a2248569ec44c06fbe6e7cd5f2f57d6cac702b05041a7103`,
and length 138 including one terminal EOS. They used seed 34, workspace commit
`91c46f5e18fa88442ab2f33c03904c54c912b9bc`, and the cached
`Qwen/Qwen3-0.6B` snapshot
`c1899de289a04d12100db370d81485cdf75e47ca`. Marker rows were initialized by
cloning the base output rows at the assigned marker IDs, as in the production
wrapper. The exact inline command, dirty-worktree diff, and optimization
trajectories were not persisted as artifacts. The numbers are therefore
diagnostic evidence, not a reproducible benchmark or release gate; the proposed
oracle harness must rerun them and save its resolved configuration, code
revision/diff, per-step metrics, and final tensors.

### 3.2 The encoder and projector actively collapse identity

Representations were measured in evaluation mode on cached training rows
`0..127`. Pairwise cosine excludes the diagonal. Centered RMS is
`sqrt(mean((X - mean_batch(X))^2))`. The covariance participation ratio is
`(sum(lambda))^2 / sum(lambda^2)`, and PC1 shares were computed by FP32 SVD of
the centered matrix.

| Representation | Mean pairwise cosine | Centered RMS | Covariance participation ratio | Variance in PC1 |
|---|---:|---:|---:|---:|
| Untrained encoder | 0.997335 | 0.043045 | 1.26 | 88.68% |
| Trained encoder | 0.999680 | 0.017946 | 1.10 | 95.28% |
| Untrained projector | 0.997186 | 0.001542 | 1.29 | 87.83% |
| Trained projector | 0.999996 | 0.000100 | 4.36 | 44.12% |

The trained projected vectors' mean vector has norm `1.593`, or per-coordinate
RMS `1.593 / sqrt(1024) = 0.0498`, yet their sample-varying component has
per-coordinate RMS only `0.000100`—about `0.20%` of that mean scale. The
projector has therefore converted an
already weak identity signal into points tightly clustered around an almost
constant mean direction. Its covariance participation ratio increases, so the
claim is collapse in **total between-sample variation**, not covariance-rank
collapse. The absolute Pearson correlation between encoder PC1 and tokenized
profile length is `0.859`; projected PC1 has absolute correlation `0.852`.

The architecture makes this outcome easy:

- Around 135 tokens are reduced to one vector by unweighted mean pooling at
  `src/edit_regen/models/profile_encoder.py:185-188`.
- Profiles share a canonical field order and roughly 19 marker tokens, so their
  common schema dominates the mean.
- The projector applies two biased linear layers, RMSNorm, and one global
  scalar at `src/edit_regen/models/profile_projector.py:51-73,89-93`.
- Only that one projected token must compete with roughly 135 identical shared
  canvas tokens at
  `src/edit_regen/models/profile_encoder_decoder.py:269-275`.

RMSNorm is not inherently wrong, but here it removes sample-specific magnitude
as a possible information channel while the direction has already collapsed.

### 3.3 The objective contains strong identity-free shortcuts

Profiles are serialized in one fixed key order at
`src/edit_regen/data/privasis_profiles.py:112-125`. The decoder also receives
the exact target length outside the learned bottleneck at
`src/edit_regen/models/profile_encoder_decoder.py:305-310`. With bidirectional
attention, this length changes the visible attention boundary for every output
position.

A lookup predictor that ignores profile identity and emits the training-set
frequency argmax at each absolute position obtains 21.41% accuracy on the 512
training profiles and 20.95% on the first 512 validation profiles. A second
lookup fits training-set counts for each `(target length, output position)` and
emits that pair's argmax; at validation lengths absent from the training set it
falls back to the position-only argmax. It obtains 34.49% on train and 24.44%
on the first 512 validation profiles. These are lookup baselines, not model
results, but they demonstrate that the objective offers a large amount of
profile-independent predictive signal and a shortcut solution class. They do
not prove that every shortcut is equally accessible to the frozen-Qwen
parameterization.

There are additional metric and head asymmetries:

- The most common token is a space and accounts for 16.74% of targets.
- The reported "value" mask is simply every non-marker, non-EOS token at
  `src/edit_regen/trainer/reporting.py:479-510`; it therefore includes spaces
  and formatting, not only PII content.
- Key markers use trainable output rows, while all ordinary value tokens use the
  frozen Qwen output head at
  `src/edit_regen/models/profile_encoder_decoder.py:209-223`.

This can explain, and creates optimization pressure toward, improving loss and
key accuracy while profile identity remains ignored.

### 3.4 The numerical setup is unfavorable for a memorization proof

All 61 saved adapter tensors are BF16. All ten trainable normalization gain
tensors remain exactly `1.0`—nine encoder LayerNorm gains and the projector
RMSNorm gain. This is consistent with small BF16 updates around one rounding
away rather than accumulating in FP32. A local fused-AdamW probe in this locked
PyTorch environment also allocated both optimizer moment buffers in BF16 when
the parameter was BF16.

The saved trainer history contains 500 pre-clip gradient norms. Every one
exceeds the configured clip threshold of `1.0`; the median is `14.375`, the
final-100 median is `19.125`, and the maximum is `708`. Clipping was therefore
active on every update, although this alone does not prove harm because Adam is
partly scale-invariant. The run combined that clipping with constant LR
`0.001`, no warmup, BF16 trainables, dropout, and a full-dataset effective
batch.

Full-batch optimization is a plausible amplifier to test, not a demonstrated
cause. The official shared-token experiment also accumulates the full text
group in each update, so smaller batches are an encoder-specific ablation, not
a paper-fidelity correction. When all projected vectors begin nearly equal,
shared statistics may dominate the realized gradient while conflicting
sample-specific terms cancel. Smaller batches have the same expected gradient
but add sample-specific noise that may help break this symmetry. Dropout may
instead perturb the smaller identity path without removing the shared shortcut.

These issues are sufficient to invalidate "train longer with the same recipe"
as the first response.

## 4. Direct Qwen capacity probe

To distinguish decoder capacity from encoder failure, a local paper-style
control directly optimized free `e` and `m` vectors for the first cached
training profile. It used:

- Qwen3-0.6B's transformer and native-vocabulary head rows frozen in FP32;
- native causal attention;
- `[e] + [m] * (N - 1)`;
- `e, m ~ N(0,1)`;
- AdamW with LR `0.01`, betas `(0.9, 0.9)`, weight decay `0.01`;
- trainable FP32 `e`, `m`, and 20 separate marker-output rows;
- 5,000 updates, no clipping, seed 34, cached train row 0.

The marker strings are new tokenizer assignments with no pretrained semantic
association to those strings. Qwen's padded model vocabulary already contained
rows at these IDs, so no resize was required for this run. Optimizing separate
marker rows makes this an optimistic/favorable diagnostic for the current
serialization, not a fully faithful reproduction of the paper's frozen
original head and not a numerical capacity upper bound.

| Prefix length | Best token accuracy | Zero-based index of best update | Reached exact match |
|---:|---:|---:|---:|
| 32 | 100.00% | 3,721 | Yes |
| 64 | 100.00% | 4,994 | Yes |
| 90 | 90.00% | 4,981 | No |
| 128 | 86.72% | 4,755 | No |
| 138 | 89.13% | 4,909 | No |

The non-monotonic values are expected from one initialization in a sensitive
optimization problem and must not be read as a precise capacity curve. Still,
two conclusions are robust enough to guide the next experiment:

1. A frozen Qwen3-0.6B transformer plus trainable marker rows exhibits the
   one-step proto-token mechanism on this domain at shorter lengths. A strictly
   frozen-LM claim still requires the native-vocabulary/frozen-head control.
2. A complete 113–162-token profile is beyond what this single seed/control has
   demonstrated. This does not prove that no code exists or that an encoder
   could not find one; it means there is no demonstrated oracle reference yet,
   so proceeding would keep decoder search and encoder mapping confounded.

## 5. Recommended solution sequence

### Phase A — establish a faithful oracle

This phase is mandatory because it defines the attainable target.

1. Restore `is_causal=True` and remove the code that mutates Qwen attention
   modules to bidirectional mode.
2. Construct exactly `N` decoder inputs—one `e` and `N - 1` copies of `m`—and
   compute unshifted CE directly against the `N` targets. Add a unit test that
   verifies token-by-token alignment.
3. Add a standalone direct-proto-token experiment that does not instantiate the
   profile encoder or projector.
4. First run a paper-protocol Qwen control with native-vocabulary targets.
   Serialize keys as ordinary text such as `age:` so the original output head
   can remain fully frozen. A literal reproduction would additionally use a
   paper-tested Pythia/Llama backbone and the paper's data. Then run the
   production-format control with marker rows. These arms change serialization,
   tokenization, positions, length, and the head as a package, so they do not by
   themselves isolate the marker head. For that isolation, compare frozen and
   trainable marker rows using the same IDs and length-matched targets; if
   possible, add a control whose keys are existing single vocabulary tokens.
5. Use FP32 model and vectors for the reference run, the paper optimizer, no
   clipping, at least 5,000 steps, and 5–10 restarts. Save best accuracy, not
   only the final step.
6. Measure lengths `32, 64, 90, 128, full` over several profiles, stratified by
   profile length and autoregressive information content.
7. Test per-profile `(e_i, m_i)` first. Only then share `m` across groups of
   `8, 32, 128, 256, 512`, with multiple restarts at each size.

Pass gate: report each seed's best-over-step result and require at least 8 of 10
restarts to reach 99% token accuracy for **every** selected profile at the target
length. Do not gate on best-of-ten alone. If exact profile match is the product
requirement, apply the same success-rate gate to exact match.

### Phase B — separate shared-canvas capacity from encoder capacity

Replace the encoder temporarily with a trainable table containing one `e_i` per
training profile.

- If per-profile `e_i, m_i` succeeds but `e_i` plus shared `m` fails, sharing is
  the bottleneck. Use a bank/cycle of `K` distinct shared canvas embeddings,
  group-specific canvases, or no sharing.
- If the latent table plus shared `m` succeeds but the encoder fails, the
  decoder is adequate and the mapping/collapse problem is isolated.
- Use deliberately same-length profiles so target length cannot identify or
  separate them.
- Compare correct and permuted latents during training. Within equal-length
  buckets, use fixed-point-free permutations and per-token CE. Average all
  off-diagonal pairings for small batches or at least five derangements.

Pass gate for eight profiles: the same 8-of-10 seed success rate, desired exact
match, and positive paired `CE(permuted) - CE(matched)` whose 95% bootstrap
confidence interval has a lower bound above zero. Mismatched accuracy should
also fall near the corresponding position/length-only baseline.

### Phase C — train the encoder without the shared shortcut

Once the table control passes:

1. Keep every trainable parameter and Adam moment buffer in FP32. The frozen
   Qwen can use BF16 autocast after the FP32 reference is established. Add an
   explicit cast-boundary test and assert parameter/moment dtypes after the
   first optimizer step; current constructors inherit the embedding dtype, and
   mixed-dtype `F.linear` calls otherwise risk errors or silent BF16 adapter
   computation.
2. Set encoder dropout to zero for memorization canaries.
3. Sweep **effective global batch** `1, 8, 32, 128, 512`; use
   `gradient_accumulation_steps=1` and one rank for the batch-1 canary. Reducing
   only the microbatch while retaining global batch 512 would preserve the same
   accumulated gradient. Keep the smallest batch only if the sweep improves the
   predefined success and conditioning gates.
4. Freeze a successfully oracle-trained shared `m` and marker output rows
   initially, or give them a much lower LR. Do not substitute freshly
   initialized frozen shared parameters. Unfreeze only after
   correct-versus-shuffled loss separates.
5. Initialize the encoder output at the scale and distribution of successful
   oracle `e` vectors. Remove the final RMSNorm/global-alpha constraint for the
   first control, or add a residual/bias-free projection and compare both.
6. Replace mean pooling with a learned query/CLS token. Prefer multiple
   field-wise or learned-query latents if one pooled code is insufficient.
7. Distill previously optimized oracle codes before end-to-end reconstruction,
   then jointly refine. Because valid proto-token solutions are non-unique,
   create a consistent basin with a shared initialization or alternating
   oracle/encoder optimization rather than regressing to arbitrary independent
   solutions.
8. Add a matched-versus-permuted objective, for example

   ```text
   L = CE(matched) + lambda * max(0, margin + CE(matched) - CE(permuted))
   ```

   Use the same equal-length, fixed-point-free negative protocol as the
   conditioning gate and state whether gradients flow through both branches.
   All-pairs contrastive NLL is preferable for small batches. A
   variance/covariance regularizer can be added as an auxiliary anti-collapse
   term, but representational variance alone is not proof that Qwen uses it.

For the encoder, do not copy LR `0.01` blindly from direct proto-token
optimization. Sweep `3e-5, 1e-4, 3e-4, 1e-3`, use warmup/decay, and log
unclipped gradients plus actual parameter-update norms by component.

### Phase D — increase controllability if a single `e` remains insufficient

The direct controls suggest that full profiles may exceed Qwen3-0.6B's
single-vector capacity in this domain. Options, ordered by fidelity to the
frozen one-pass goal, are:

1. **Chunk by field or length.** The local one-seed control makes 64 tokens a
   proof-of-concept length, not a hard capacity boundary. Sweep chunk lengths
   and seeds, then encode fields into shorter chunks and decode all chunks in
   parallel, or use one profile-specific proto-token per chunk.
2. **Use multiple profile-specific latents.** Retain `K` learned-query encoder slots
   instead of one mean-pooled vector. Test `K = 2, 4, 8` and measure capacity per
   latent.
3. **Use a larger or paper-tested backbone.** Test a Llama-family model and a
   larger Qwen before concluding that the method fails generally.
4. **Use deep prefixes.** Inject conditional key/value prefixes at several Qwen
   layers rather than relying on one input embedding. Prefix-Tuning found full
   per-layer prefixes more expressive than embedding-only prefixes on its NLG
   tasks, with gains saturating at task-dependent lengths. P-Tuning v2 found
   deep prompts effective on smaller models and difficult NLU/sequence-labeling
   tasks. These results motivate, but do not validate, deep conditional
   prefixes for one-pass reconstruction.
5. **Add a small decoder adapter.** LoRA in attention/MLP blocks or a low-rank
   residual vocabulary head directly increases controllability, but weakens the
   strict frozen-decoder claim.
6. **If bidirectional decoding is a hard requirement, train for it.** Use a
   conditional masked/non-autoregressive decoder or fine-tune adapters under the
   bidirectional objective. Simply flipping a causally pretrained Qwen mask is
   not the paper's mechanism.

### Phase E — remove evaluation and loss shortcuts

- Retain `N` inputs in paper-fidelity controls; the reference method inherently
  supplies target length through its input count. Separately test a stricter
  fixed-maximum product control: keep output-query attention active to the cap,
  supervise real tokens plus one EOS, set every post-EOS position to `-100`, and
  truncate at the first EOS at inference. Do not supervise repeated padding;
  this repository aliases the padding ID to EOS and would create another
  dominant deterministic shortcut.
- Produce explicit masks for key markers, formatting, EOS, and actual PII value
  content. Rename the current non-marker metric or exclude spaces/formatting.
- Initially downweight deterministic keys and formatting so value reconstruction
  drives representation learning. Restore uniform CE when optimizing final
  exact match.
- Log matched loss, permuted loss, their gap, representation variance, pairwise
  cosine, covariance participation ratio, and per-component gradient/update
  norms every few steps.
- Retain held-out evaluation, but do not use held-out parity as evidence of
  generalization unless the matched-versus-permuted gap is also large.

## 6. Minimal experiment ladder and decision rule

| ID | Experiment | Required result | What failure means |
|---|---|---|---|
| A0 | Native-vocab, causal, free `e,m`, one profile, multiple lengths/seeds | 8/10 seeds reach ≥99% at desired length | Oracle attainability remains unestablished; optimization, initialization, layout, backbone, and domain remain confounded |
| A1 | Production markers, causal, free `e,m`, length-matched to A0 | Same 8/10 gate and within 2 percentage points of A0 | Serialization/tokenization/head package is unresolved; use same-ID frozen-vs-trainable rows to isolate the head |
| A2 | Eight same-length profiles, independent `e_i,m_i` | 8/10 seeds reach ≥99% for every profile | Per-text decoder capacity/optimization remains unresolved |
| A3 | Eight same-length profiles, `e_i` table + shared `m` | A2 success gate plus positive paired shuffle-loss gap with 95% CI above zero | Shared canvas is the likely bottleneck if A2 passed |
| B0 | FP32 encoder, dropout 0, distilled oracle codes, successful shared `m` and marker rows frozen | A3 success and conditioning gates | Encoder/projector mapping is the likely bottleneck if A3 passed |
| B1 | Same with 32 then 512 profiles | Predeclared success and conditioning gates at each scale | Scaling/optimization limit if the preceding scale passed |
| C0 | Multi-slot/chunked or larger-backbone variant | Meets full-profile gate | Required architecture capacity |

```text
Free e,m search remains below the gate after the declared budget
  -> oracle capacity remains unestablished; increase restarts/steps first,
     then test shorter targets, more proto-tokens, and other backbones

Free e,m works; shared m fails
  -> canvas sharing/capacity problem

Shared-m latent table works; encoder fails
  -> encoder collapse/mapping problem

Encoder works on 8 but not 512
  -> scaling, shortcut, or optimization problem
```

Do not advance past a branch until its preceding control passes. This keeps a
decoder limitation from being misdiagnosed as an encoder problem and prevents
another expensive 512-profile run from returning the same ambiguous result.

## 7. Recommended immediate implementation changes

In priority order:

1. Remove the forced bidirectional settings in
   `ProfileEncoderDecoder.__init__` and add a causal-mask regression test.
2. Add a direct-proto-token oracle command/config using the paper's defaults,
   multiple seeds, and a length sweep.
3. Make adapter construction dtype-independent from the frozen embedding table;
   keep all trainable parameters FP32.
4. Add a per-profile latent-table model for the eight-profile shared-`m`
   control.
5. Add matched/permuted loss reporting during training.
6. Add true PII-content masks and position/length-only baselines to reporting.
7. Only after those controls, replace mean pooling with learned multi-slot
   pooling and train the encoder.

## Sources

- [Mezentsev and Oseledets, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1165/)
- [Official OneStepLLMGeneration code, stable revision](https://github.com/Glebzok/OneStepLLMGeneration/tree/97996c5e7cebbd3cde017514df59baf4542ee857)
- [Prefix-Tuning](https://aclanthology.org/2021.acl-long.353/)
- [The Power of Scale for Parameter-Efficient Prompt Tuning](https://aclanthology.org/2021.emnlp-main.243/)
- [P-Tuning v2](https://arxiv.org/abs/2110.07602)
- [LoRA](https://openreview.net/forum?id=nZeVKeeFYf9)
- [Multimodal Few-Shot Learning with Frozen Language Models](https://proceedings.neurips.cc/paper_files/paper/2021/hash/01b7575c38dac42f3cfb7d500438b875-Abstract.html)
- [BLIP-2 staged representation and generative alignment](https://proceedings.mlr.press/v202/li23q.html)
- [VICReg anti-collapse regularization](https://arxiv.org/abs/2105.04906)
- [Mask-Predict non-autoregressive decoding](https://aclanthology.org/D19-1633/)
- [Hugging Face PEFT mixed-precision troubleshooting](https://huggingface.co/docs/peft/developer_guides/troubleshooting)
