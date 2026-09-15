# ReGen light head: implementation notes

One trunk pass, then a small autoregressive head over the edit tokens. What to build, in what order, and why each choice is made.

Design proposal for the ReGen team · September 2026 · Status: draft for discussion

Contents: 1 Summary · 2 Constraints · 3 Architecture · 4 Sequence layout · 5 Training · 6 Inference · 7 Cost model · 8 Guarantees · 9 Evaluation · 10 Ablations · 11 Risks and mitigations · 12 Build order · 13 Open decisions · 14 Pseudo-code · 15 A paragraph for the paper

---

## 1. Summary

The current ReGen decodes every replacement token independently in one pass, so the whole surrogate identity has to be fixed before the output layer. That is why the profile latent is 6144-dimensional, why it needs a diffusion model to be sampled, and why the pipeline has three training stages and nine trainable components. This note specifies a variant in which the Qwen3-0.6B trunk still runs exactly once, bidirectionally, over the document, and a two-layer causal head generates only the replacement tokens, left to right, conditioned on the trunk states and on every replacement token it has already produced. The head samples at temperature 1. Nothing encodes the target identity into a vector, so coherence, checksums and repeated-mention consistency come from conditioning, diversity comes from sampling, and training is one stage with two losses.

| | |
|---|---|
| **Kept** | Qwen3-0.6B-Base as a bidirectional trunk with LoRA · the copy gate · the paired-template training data · the single trunk pass · the evaluation suite |
| **Removed** | encoder E · latent z · Q_mu, Q_sigma · projector Q_R · canvas token · diffusion model G · layout vector · W_F 2x expansion · CTC · Stages 1 and 3 |
| **Added** | a 2-layer causal head (about 25M parameters, tied to Qwen's vocabulary) · two special tokens · an optional type head · a short sequential loop over the edit tokens |

## 2. Constraints

The design is built for the constraints agreed in the brainstorm. The table states each one, how the design meets it, and whether the property is structural (holds by construction once the model is trained) or has to be measured.

| Constraint | How the design meets it | Status |
|---|---|---|
| Single pass of the trunk | Qwen runs once over x, bidirectionally. The sequential part is a head with a few million parameters over 20 to 60 tokens. | structural |
| No external generators or rule libraries in the model path | Everything at inference is the trunk, the gate and the head. The FSA mask is optional and lives inside the same loop. | structural |
| No collapse to a small set of values | Replacement tokens are sampled from the head's conditional at temperature 1; argmax is never used to choose a value. | structural for the sampled distribution; the distribution itself is measured (Section 9) |
| Surrogates independent of the document's PII | The target profile is random with respect to the source, so using source values never lowers the loss. | training optimum; measured |
| Structural validity of PII | The check digit is generated after the digits it depends on; formats come from conditioning on the source span's states. | learned; structural only with the FSA mask |
| Distributional closeness, tail mass kept | No top-k, top-p or min-p in the main configuration. | structural given calibration; measured by rank-frequency curves |

## 3. Architecture

### 3.1 Trunk

Qwen3-0.6B-Base with the causal mask removed, LoRA adapters on the attention projections (rank 16 to 32; extend to the MLP if capacity is short), exactly as today. Per the model config the hidden size d_R is 1024, with 28 layers, 16 query heads and 8 key-value heads, a vocabulary of 151,936 and tied input and output embeddings; confirm against the checkpoint before fixing d_head. The trunk input is the document x alone: there is no soft prompt. The output is h in R^(L x d_R).

> **Guidance.** L_AR backpropagates into h, so the trunk learns to expose type, format and context at the edit positions. Do not freeze the LoRA in the final run; freezing it is fine for the pilot in Section 12.

### 3.2 Gate, types and spans

The gate is unchanged: a linear layer on h followed by a sigmoid, one value per token, threshold tau. Spans are maximal runs of edit tokens, kept in document order. Add a type head: a linear layer on h with a softmax over the K PII types plus "none", trained on the template's slot labels, with the span type taken by majority vote. It costs nothing at inference, restores type accuracy and per-type thresholds in the evaluation, gives the FSA its automaton, and is the auditing hook the current model lacks.

> **Guidance.** Tune tau on recall, not F1, and report the curve. The paper's thesis is that false negatives are what leak; the gate should be biased accordingly, and the head can afford a few false positives because it is trained to leave non-PII spans alone (Section 5.3).

### 3.3 Head

A causal transformer with two layers, d = 1024 (equal to d_R so that Qwen's embedding table and unembedding can be shared), 16 heads, a 4x feed-forward, RMSNorm, and rotary positions over the head's own sequence. Each position's input embedding is one of two things: W_in h_j for a source-state position (a linear map R^d_R to R^d), or Qwen's token embedding for a token position. Both get a segment embedding (source, marker or generated) and a span-index embedding e_i. The output logits are U z_t with U tied to Qwen's unembedding, extended by two rows for [GEN] and [END]. Sampling at temperature 1 with no truncation.

Parameter count at d = 1024: about 12.6M per layer, so 25M for two layers, plus 1M for W_in and two embedding rows. Optional cross-attention to h adds about 4M per layer; the prefix already carries the document context through the bidirectional trunk, so start without it and add it only if reformatting into the document's conventions turns out weak.

> **Alternative with no new parameters.** Reuse Qwen's top two layers with a causal mask and a fresh LoRA as the head. The residual stream is already in the right space, so W_in becomes the identity. It saves 25M parameters and couples the head to the trunk's layer semantics; start with the fresh head because it is easier to reason about, and keep this as an ablation.

### 3.4 Why a separate small head

Letting the trunk itself decode autoregressively would cost one full 0.6B pass per edit token, with KV cache still 10 to 20 ms each, so half a second per document, and the trunk is trained bidirectionally and cannot be reused as a causal decoder without retraining. The head is small precisely so that the sequential part costs about what the 50 DDIM steps cost now.

## 4. Sequence layout

For a document with spans S_1 ... S_n in document order, the head's sequence is a prefix followed by n generation blocks. The prefix holds the trunk states of every span's source tokens, in order, each block tagged with its span index. Each generation block starts with a [GEN] marker carrying the same span index, continues with the generated tokens, and closes with [END]. Attention is full inside the prefix and causal afterwards (a prefix-LM mask), so the prefix is one parallel pass and only the generated tokens are sequential.

Example for "Call Dana Ruiz at d.ruiz@acme.com now ... Dana later":

```
prefix (trunk states h, one parallel pass, full attention)      generated (one head step per token, causal)
[BOS] h(Dana) h(Ruiz) | h(d.ruiz) h(@acme) h(.com) | h(Dana)    [GEN] Ana Villalba [END]  [GEN] a.villalba @nexor .io [END]  [GEN] Ana [END]
        e1     e1        e2       e2       e2        e3           e1   e1    e1      e1     e2    e2        e2    e2   e2     e3   e3   e3

loss: cross-entropy on every generated token and on every [END]; nothing is predicted for the prefix or the [GEN] markers
e_i : span-index embedding, added to the source block and the generation block of span i, so the head can pair them
input embedding per position: W_in h_j for a source state, Qwen's embedding table for a token; plus segment (source / marker / generated) and e_i
```

The head sees all three source spans before it writes anything, writes span 1, then span 2 with span 1's output visible, and so on.

Two consequences of this layout matter. Because every source span is in the prefix, the head knows when choosing a name that an e-mail will follow, and it knows there are two mentions of the same person. Because the source block is the sequence of the span's trunk states rather than a mean, the head sees the span's format and length hint (a phone in parentheses, an all-caps surname, a two-token name), which is what allows it to reformat into the document's conventions.

> **Guidance.** Keep the source states as a sequence. If long spans (addresses, free-text) make the prefix long, cap each span's source block at 32 positions and mean-pool the remainder into a 33rd. Cap the number of spans per head sequence at 64 (the size of the span-index table) and chunk longer documents; Privasis-Zero records at 20k characters will need this.

## 5. Training

### 5.1 Data and targets

The same paired templates: x = T[p_s], y = T[p_t], and the mask M from T. Build the head's targets by tokenizing the full string T[p_t] and taking the token ids whose character offsets fall inside each slot, using the tokenizer's offset mapping. Do not tokenize the value in isolation: byte-level BPE attaches the leading space to the first token, and the head has to learn the boundary tokens exactly as they occur in context, or the spliced output will have doubled or missing spaces.

### 5.2 Losses

L_det = BCE(M, C(h)) with a positive weight for recall. L_type = CE over the slot types, optional. L_AR = the mean cross-entropy over all generated tokens and every [END], under teacher forcing. Total: L = lambda_det L_det + L_AR (+ lambda_type L_type).

> **Guidance.** Raise lambda_det from 0.1 to the 0.3 to 0.5 range; detection is where the benchmarks are lost (0.68 recall on pii-masking-300k against 0.98 for the best detectors), and the head does not need the gate's gradient to be suppressed.
>
> No label smoothing anywhere, and no dropout on the output logits. Sampling at temperature 1 assumes the head's conditional is calibrated; label smoothing flattens it toward uniform and would show up directly as invalid tails.

### 5.3 Which spans the head trains on

By default the gold spans from M. With probability p_sched, ramped from 0 to 0.3 over the first half of training, use the gate's thresholded prediction instead, with targets assigned by overlap: a predicted span that overlaps a gold slot gets the gold replacement; a predicted span with no gold overlap (a false positive) gets its own source tokens as the target, so the head learns to leave non-PII alone; gold slots the gate missed are dropped from the head's sequence, since they are the gate's loss to fix. This is what closes the train/test gap the current model has, where replacement is trained on gold spans only and then run on thresholded gate output.

Ragged partial overlaps (the gate marks "Dana" but not "Ruiz") are the one case without a clean target. For training, snap the predicted span to the gold boundaries before building the head's input. For inference, snap using a second, lower threshold tau_low on the immediate neighbours of a detected span. Treat this as a decision to revisit once the gate's span-boundary accuracy is measured.

### 5.4 Optimisation

- AdamW, bf16, gradient clipping at 1.0; one epoch over the 1.4M templates as today.
- Learning rates: 2e-4 for the head and its projections, the current LoRA rate for the trunk; 1k warm-up steps, cosine decay.
- The head starts from scratch. For the first 2k steps keep the LoRA frozen so that random head gradients do not push the trunk around, then unfreeze.
- Batch by generated-token count (about 4k generated tokens per batch) rather than by documents, since the head's cost scales with edit tokens and documents vary from 2 to 60 spans.
- Sample p_s and p_t freshly for every template on every epoch; never pair a template with a fixed profile.

There is no reconstruction stage, no prior term, no noise schedule and no diffusion model to train.

## 6. Inference

- Trunk pass on x gives h. Gate gives spans at threshold tau, snapped with tau_low. Type head gives one type per span.
- Build the prefix from the spans' source states and run it through the head in one parallel pass (prefix-LM mask), caching keys and values.
- Decode: for span i, feed [GEN] + e_i, then repeatedly take the logits at the last position, apply the optional FSA mask for the span's type, sample at temperature 1, append; [END] closes the span; a per-span cap of 48 tokens is a safety limit only.
- Splice: for each span, the output ids are the copy ids before, the generated ids, the copy ids after; detokenize once per document.
- Verify: a character-level diff between x and y restricted to the spans; anything outside a span must be identical.

### 6.1 Batching

Every document in a batch advances one input per step. That input is either a sampled token or, when a document reaches the next span, the [GEN] marker; the source states are all in the prefix, so nothing deterministic sits inside the loop. Documents are padded to the longest generation stream in the batch and masked; the per-step cost is independent of document length, since the trunk states enter only through the cached prefix (and the cached cross-attention keys, if enabled).

### 6.2 FSA masks (optional)

Per type, a character-level automaton for the format and, for card and national-ID numbers, the checksum automaton: Luhn is 20 states over digits, IBAN mod-97 a small state machine. Qwen's tokenizer emits digits as single-character tokens, so digit automata apply to the logits directly; for alphabetic formats, precompute for each automaton state the set of allowed next tokens, as grammar-guided decoding does. The mask is applied to the logits before sampling, in the same loop, with no extra model call.

> **Guidance.** Report the main results without masks. The mask is a deployment knob and an ablation row; the paper's claim should be that the head learns validity from conditioning, with the mask as a hard guarantee for whoever wants one.

## 7. Cost model

| Stage | Work | Estimate on one A40 | Note |
|---|---|---|---|
| Trunk pass | one bidirectional pass of 0.6B over L tokens | about 40 ms per document at batch 1 | today's 45 ms minus the DDIM steps; unchanged otherwise |
| Gate, types, spans | two linear layers, a scan | negligible | |
| Head prefix | one parallel pass over the sum of source positions | under 1 ms | cached keys and values |
| Head decoding | E steps, E = number of generated tokens | 0.2 to 0.5 ms per step, so 5 to 20 ms at batch 1 | kernel-launch bound; batches across documents |
| Amortised, batch 64 | E_max steps for the batch | well under 1 ms of head time per document | throughput is what matters at scale |

The head's per-step cost is a handful of small matrix products and is dominated by launch overhead, which is why depth matters more than width: four layers doubles the step time, doubling d barely changes it. Measure before trusting these numbers; they are order-of-magnitude estimates.

## 8. Guarantees

| Property | Mechanism | Structural or learned | How to measure |
|---|---|---|---|
| Coherence within a value | each token conditions on the tokens before it | structural once trained | chimera rate on names and e-mails; Luhn pass rate |
| Cross-field coherence | span i conditions on the outputs of spans before it and on all source spans | learned | e-mail local part agrees with the name; phone prefix agrees with the address country |
| Within-document consistency | a repeated mention conditions on the first surrogate | learned | agreement rate across repeated mentions of one entity |
| No collapse | ancestral sampling at temperature 1 | structural for the sampled distribution | Distinct, Top-10, per-type rank-frequency against the corpus |
| Format and checksum validity | conditioning; FSA mask if enabled | learned, or structural with the mask | Valid as in the paper, plus Luhn and mod-97 |
| Independence from the source | random target profiles in training | training optimum | regex ladder, a trained distinguisher, source-overlap rate |
| Throughput | one trunk pass plus a small loop | measured | documents per second at batch 64 |

## 9. Evaluation

Keep the paper's suite (recall, precision, type accuracy, Valid, Distinct, Top-10, near-copy share, the regex ladder, extraction and membership inference on the OLMo target) and add the measurements the new mechanisms call for.

- Consistency rate: fraction of documents in which every repeated mention of an entity receives the same surrogate.
- Cross-field coherence: e-mail local part derived from the generated name; phone country prefix matching the generated or copied address country.
- Strict validity: Luhn for cards, mod-97 for IBANs, national-ID checksums, in addition to the format-level Valid.
- Source-overlap rate: how often a generated value shares a token with the source value at the same position; should sit at the chance level for that type.
- Trained distinguisher: a small classifier on surrogate versus real values per type, as the stronger adversary reviewers will ask for.
- Novelty: nearest-neighbour distance of generated profiles to the training corpus, to separate generation from memorisation of the profile pool.
- Temperature sweep (0.7, 0.85, 1.0) reported once, to show the tail-mass argument rather than to pick a value.

## 10. Ablations

- Head depth 2 versus 4, and fresh head versus Qwen's top two layers.
- Source block as a sequence versus a mean.
- With and without cross-attention to h.
- Scheduled sampling on spans: off, 0.3, 0.5.
- lambda_det: 0.1, 0.3, 0.5.
- FSA mask off versus on.
- Sampling: temperature 1 versus argmax, to show the collapse the design avoids.
- Multi-person templates included versus not (Section 11).

## 11. Risks and mitigations

- **The loop.** E sequential head steps are the one place the design bends "single pass". Latency at batch 1 is launch-bound; throughput at scale batches across documents and stays close to today. Measure both and report both.
- **Head capacity.** Two layers may be too few for long structured values or for reformatting; four layers is still tens of millions of parameters. Decide from the depth ablation.
- **Exposure bias.** Teacher forcing at training, sampling at inference. On 20 to 60 tokens this is mild; the scheduled sampling on spans addresses the larger gap, the one on ragged spans.
- **Leakage through h.** The head reads trunk states that encode the source values. Independence is the training optimum, not a guarantee, exactly as today; the source-overlap rate and the trained distinguisher are the check. A logit mask forbidding the source token at the same position is possible but penalises legitimate coincidences (common names); do not add it by default.
- **Validity is learned.** Nothing forbids an invalid output without the FSA mask. Report strict validity and keep the mask as the hard option.
- **Ragged spans.** Snapping is a heuristic. If span-boundary errors dominate detection errors, the fix belongs in the gate (a BIO tagger), not in the head.
- **Tokenisation boundaries.** Targets must come from the tokenisation of T[p_t] in context (Section 5.1), and splicing must work on ids, not strings. The span-restricted diff catches the residual cases.
- **Multi-person documents.** The head can keep two identities apart because it sees all spans, but only if training templates contain several people with distinct target profiles. Privasis-Zero annotates one focal person; check what OpenPII 1M provides, and build multi-person templates if neither does.
- **Memorisation of the profile pool.** Any generator trained on the 10.7M profiles can reproduce rows. One epoch, fresh profile pairs per template, and the novelty metric keep this visible.
- **Trunk drift.** Adding the head changes what h is optimised for. The frozen-LoRA warm-up and the pilot in Section 12 make this observable before it matters.

## 12. Build order

**Pilot, a few days.** Take the current trunk and gate, drop the soft-prompt input, freeze the LoRA, and train only the head on gold spans. The trunk states will be somewhat off their training distribution without the prompt, which is acceptable for a signal. Measure Valid, Distinct, Top-10 and the consistency rate on held-out templates. Decision gate: if the head matches or beats today's validity (0.784) on gold spans, proceed.

**Joint training, about a week.** Unfreeze the LoRA, add the type head and scheduled sampling, train the single stage, and run the full evaluation including the leakage experiments on the OLMo target.

**Ablations and figures.** The list in Section 10, then replace Figures 5 to 7 in the paper with the inference and training diagrams; the method section shrinks to one architecture and one training paragraph.

**Optional.** FSA masks as a deployment configuration; multi-person templates; a BIO tagger if span boundaries are the dominant detection error.

## 13. Open decisions

| Decision | Recommendation | Why |
|---|---|---|
| Type head in v1 | yes | free at inference; gives type accuracy, per-type thresholds and the FSA selector |
| Cross-attention in v1 | no | the prefix already carries context through the bidirectional trunk; add if reformatting quality lags |
| Fresh head or Qwen's top layers | fresh head | easier to reason about; the reuse variant is an ablation |
| lambda_det | 0.3 to 0.5 | detection is the weakest measured link |
| Scheduled sampling on spans | ramp to 0.3 | closes the gold-versus-predicted gap; revisit once boundary accuracy is known |
| Per-span caps | 48 generated tokens, 32 source positions | safety limits, not design parameters |
| FSA in the main table | no | the claim is that conditioning learns validity; the mask is the hard option |
| Multi-person templates | after the pilot | a data question, not an architecture one |

## 14. Pseudo-code

PyTorch-shaped sketches, with shapes in comments. They are meant to fix the interfaces, not to run.

```python
class LightHead(nn.Module):
    def __init__(self, trunk, d=1024, n_layers=2, n_heads=16, max_spans=64):
        self.in_proj  = nn.Linear(trunk.d_model, d)          # source states -> head space
        self.tok_emb  = trunk.embed_tokens                    # shared with Qwen
        self.seg_emb  = nn.Embedding(3, d)                    # 0 source, 1 marker, 2 generated
        self.span_emb = nn.Embedding(max_spans, d)            # e_i
        self.layers   = nn.ModuleList([CausalBlock(d, n_heads) for _ in range(n_layers)])
        self.norm     = RMSNorm(d)
        self.unembed  = trunk.lm_head                          # tied U, plus 2 rows: GEN, END

    def embed(self, item):
        # item: (kind, payload, span_idx); kind in {source, marker, token}
        if item.kind == 'source':  e = self.in_proj(item.h)             # h: [d_R]
        else:                      e = self.tok_emb(item.token_id)      # GEN, END or a vocab id
        return e + self.seg_emb(item.seg) + self.span_emb(item.span_idx)

    def forward(self, seq, prefix_len):
        # seq: list of items; prefix-LM mask: full inside [:prefix_len], causal after
        x = torch.stack([self.embed(it) for it in seq])                 # [T, d]
        mask = prefix_lm_mask(len(seq), prefix_len)
        for blk in self.layers: x = blk(x, mask)
        return self.unembed(self.norm(x))                                # [T, V + 2]


def build_sequence(h, spans, targets=None):
    # h: [L, d_R]; spans: [(start, end)] in document order; targets: [[token ids]] when training
    seq, labels = [], []
    seq.append(Item('marker', BOS, seg=1, span_idx=0))
    for i, (a, b) in enumerate(spans):
        for j in range(a, min(b, a + 32)):
            seq.append(Item('source', h[j], seg=0, span_idx=i))
    prefix_len = len(seq)
    for i, span in enumerate(spans):
        seq.append(Item('marker', GEN, seg=1, span_idx=i))
        if targets is not None:
            for t in targets[i] + [END]:
                labels.append((len(seq) - 1, t))     # position that predicts t
                seq.append(Item('token', t, seg=2, span_idx=i))
    return seq, prefix_len, labels


def train_step(batch):
    h = trunk(batch.x)                                       # [B, L, d_R], bidirectional, LoRA
    L_det = bce(gate(h), batch.M, pos_weight=w_pos)
    L_type = ce(type_head(h), batch.types)                   # optional
    spans = choose_spans(batch, gate(h), p_sched)            # gold, or predicted with overlap targets
    seq, prefix_len, labels = build_sequence(h, spans, batch.targets)
    logits = head(seq, prefix_len)
    L_AR = ce(logits[[p for p, _ in labels]], [t for _, t in labels])   # generated tokens + END
    return lam_det * L_det + L_AR + lam_type * L_type
```

```python
@torch.no_grad()
def scrub(x, T=1.0, fsa=None, max_len=48):
    h = trunk(x)                                              # one pass
    spans = snap(runs(gate(h) > tau), gate(h) > tau_low)
    types = majority(type_head(h), spans)
    seq, prefix_len, _ = build_sequence(h, spans)
    cache = head.prefill(seq[:prefix_len])                    # parallel prefix, KV cached
    out = []
    for i, span in enumerate(spans):
        head.feed(cache, Item('marker', GEN, seg=1, span_idx=i))
        toks = []
        while len(toks) < max_len:
            logits = head.last_logits(cache)
            if fsa is not None: logits = fsa[types[i]].mask(logits, toks)
            t = torch.multinomial(softmax(logits / T), 1)     # ancestral sampling, no truncation
            if t == END: break
            toks.append(t)
            head.feed(cache, Item('token', t, seg=2, span_idx=i))
        out.append(toks)
    y = splice(x.ids, spans, out)                             # ids in, ids out
    assert diff_outside_spans(x.ids, y, spans) == 0
    return detokenize(y)
```

The batched version runs the same loop with a per-document pointer: at each step every document feeds either its sampled token or, when it has just closed a span, the next [GEN] marker; finished documents are masked out.

## 15. A paragraph for the paper

ReGen runs a bidirectional Qwen3-0.6B once over the document and computes a per-token state for every position. A copy gate on these states marks the tokens to replace, and contiguous marked tokens form spans. A two-layer causal head then generates the replacement tokens for all spans in document order: its prefix is the sequence of trunk states of every source span, and each replacement token is sampled at temperature 1 from the head's distribution given that prefix and every replacement token already generated. Because each token conditions on the tokens before it, values are internally coherent, check digits follow the digits they depend on, and a repeated mention reproduces its earlier surrogate; because tokens are sampled rather than chosen by argmax, surrogates follow the head's learned distribution instead of collapsing to its mode. The trunk is the only large model and runs once; the head adds one small step per replacement token. Training is a single stage with a detection loss on the gate and a teacher-forced cross-entropy on the replacement tokens of a randomly drawn target profile, so the head never benefits from the source values it replaces.

---

Companion pages: the four-way comparison of the current pipeline and the earlier simplification directions ("ReGen, three ways"), and the annotated inference and training diagrams for this design ("ReGen, light head").
