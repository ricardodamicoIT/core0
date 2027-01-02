# Bottom line first

My prior is that **none of these methods will deliver a verified 3–15× improvement in overall Phase-2 trunk quality**. A strong, honest outcome would be:

- **1.1–1.3× all-in wall-clock improvement** on overall `dev_locked`.
- **1.3–2×** on selected weak pillars or difficult-token slices.
- Potentially **5–20× on narrow, externally verified system skills**—for example, a specific class of executable STEM repairs—without any corresponding 5–20× improvement in general LM perplexity.

The largest risks are not missing a clever optimizer. They are:

1. Mistaking high loss for learnable signal.
2. Measuring token efficiency while losing at equal wall-clock.
3. Letting auxiliary objectives damage the loop, bus, memory, or sidecar interfaces.
4. Running a 2-hour tournament whose effect sizes are smaller than evaluation and seed noise.

There is also an arithmetic inconsistency in the brief:

- At **27.7K tok/s**, 250M tokens take **2.51 hours**, not 2 hours.
- A strict 2-hour run sees only **199M tokens**.
- At 14–27K tok/s, 2 hours provides **101–199M tokens**.
- The 15B-token Phase 2 takes:
  - **6.27 days at 27.7K tok/s**,
  - **8.68 days at 20K tok/s**,
  - **12.4 days at 14K tok/s**.
- Sustaining Phase 2 in 5–6 days requires **34.7K–28.9K tok/s**, respectively.

The tournament must therefore be **iso-time first**, with iso-token results reported separately.

For every candidate, define:

\[
W=\frac{\text{baseline time to reach candidate quality}}
        {\text{candidate time including preparation}}
=\frac{S_{\rm tok}N_c/r_0}{N_c/r_c+T_{\rm prep}},
\]

where \(S_{\rm tok}\) is the candidate’s baseline-token-equivalent multiplier, \(N_c\) its raw tokens processed, and \(r_c/r_0\) its throughput ratio. With no preparation cost:

\[
W=S_{\rm tok}\frac{r_c}{r_0}.
\]

Thus an MTP candidate running at 0.8× baseline throughput needs **1.25× token efficiency merely to break even**, and **3.75× token efficiency for a claimed 3× wall-clock win**.

---

# Section 1: High-ROI force-multipliers

## Realistic ranking

These are hypotheses to falsify, not promised gains.

| Rank | Idea | Track | Realistic all-in expectation |
|---|---|---:|---|
| 1 | Pillar-preserving data-quality annealing and verified repair data | Trunk | 1.05–1.3× broad quality; potentially much larger on narrow verified skills |
| 2 | Difficulty-aware loop-depth/compute routing | Trunk | 1.0–1.4×, highly dependent on reducing mean \(R\) without damaging deep-loop health |
| 3 | Noise-guarded residual-focus sidecar training | Sidecar | 1.2–3× on residual skill is plausible; 3–10× only under unusually favorable sparsity |
| 4 | Zero-init grafting plus constrained Neg-Anchor reduction | Sidecar | Up to ~1.27× from replay reduction, plus substantial stability gains |
| 5 | Tier-2 Engram pre-seeding and counterfactual memory training | Both | Large possible system gain; potentially zero raw neural-PPL gain |
| 6 | Continuation-safe EMA/cooldown and disciplined optimizer use | Trunk | Usually a few percent, but cheap and comparatively safe |
| 7 | Sparse, capped learnability-weighted CE | Both | Anywhere from 0.8–1.2×; highly vulnerable to noise and teacher overhead |
| 8 | Same-tokenizer residual distillation on verified spans | Sidecar | Useful targeted gains; external-teacher logit KD is mostly not worth it |
| 9 | MTP-2, final-loop only | Trunk | Often loses at equal wall-clock |
| 10 | Loop self-distillation | Trunk | Possible low-\(R\) token gain, but likely poor wall-clock and high collapse risk |

---

## Track 1 — `Core0-500M` trunk

### 1. Token-level selective/focus-masked loss: useful only with a real noise model

#### The frozen 5B checkpoint does not identify irreducible noise

A high frozen-reference NLL can mean:

- A learnable domain fact.
- A difficult but valid reasoning step.
- A rare entity.
- Random IDs, hashes, base64, minified code.
- Tokenizer fragmentation.
- Incorrect or internally inconsistent text.
- Genuinely stochastic next-token uncertainty.

“Current loss minus reference loss” is not automatically excess loss. With the same 5B initialization, the two models are strongly correlated, and their errors are correlated too.

A more defensible same-tokenizer construction is:

\[
\ell_b=-\log p_{5B}(y),\qquad
\ell_q=-\log p_q(y),
\]

where \(q\) is a **lagged EMA or pilot checkpoint that is measurably better than the 5B base**. Define

\[
a_t=\operatorname{stopgrad}(\ell_b-\ell_q),
\]

\[
g_t=\operatorname{clip}(a_t/1.0,0,1),
\]

\[
b_t=\mathbf{1}[\text{clean span}]\,
       \mathbf{1}[Q_{0.05}(\ell_b)\leq \ell_b\leq Q_{0.95}(\ell_b)]
\]

using per-pillar quantiles, and

\[
w_t=0.2+0.8\,g_t b_t.
\]

Then normalize within pillar and cap the normalized weight, for example at 5.

Interpretation:

- If both base and EMA have high loss, \(a_t\) is small: likely noise.
- If the EMA has learned something the base had not, \(a_t\) is positive: plausible learnable signal.
- The floor prevents easy-token probability collapse.
- Clean, verified rare-entity and bus tokens need an override, e.g. \(w_t\geq0.5\), so the high-loss tail is not simply discarded.
- Keep a 5–10% uniform full-weight audit slice to detect systematic selection errors.

The EMA must actually be better. Early in training, when EMA and base are nearly identical, this should collapse back to approximately uniform training rather than manufacture a weighting signal.

Refreshing the EMA scores every 25–50M tokens is a reasonable starting point. Its scoring cost belongs in the wall-clock ledger.

#### Masking after the LM head saves almost nothing

The trunk still performs:

- Full forward attention/MLP computation.
- Full backward computation through all layers, because attention mixes selected and unselected positions.
- Full KV/cache/activation work.

If logits are already materialized, even the LM-head computation has already happened.

Here the head is unusually important:

\[
HV=2304\times65536=150{,}994{,}944.
\]

One vocabulary projection is approximately:

\[
2HV=0.302\ \text{GFLOP/token forward},
\]

and roughly **0.906 GFLOP/token for forward plus backward**. For a 2048-token chunk:

- BF16 logits: **256 MiB**.
- FP32 logits: **512 MiB**.
- A naïve saved FP32 softmax can add another **512 MiB**, before gradients and temporaries.

To obtain real head savings:

1. Gather selected hidden states **before** `lm_head`.
2. Apply chunked CE only to those states.
3. Never form logits for unselected positions.
4. Use a stratified sampled-softmax/inclusion scheme with Horvitz–Thompson weights if an unbiased estimate of the weighted full loss is required.

If a token is included with probability \(p_t\), weighting its loss by \(w_t/p_t\) gives an unbiased unnormalized estimate of the desired weighted loss. Stratification is essential to control variance.

Even then, Amdahl’s law is unforgiving. If the head is 30% of step time and only 25% of tokens reach the head, ideal throughput is:

\[
\frac{r_c}{r_0}\leq \frac{1}{1-0.30(1-0.25)}=1.29.
\]

A teacher/scoring pass can erase that gain. Skipping entire sequences saves more compute, but then this is **data filtering**, not free token masking.

**Verdict:** worth one tournament arm. Expected broad gain is modest; a large gain would make me suspect noise selection or evaluation leakage before believing a 3× breakthrough.

---

### 2. MTP-2/MTP-4: shared head saves parameters, not softmax FLOPs

With one extra horizon, MTP-2 adds approximately:

- **0.906 GFLOP/token** for the extra vocabulary-head forward/backward.
- A small \(H\times H\) transform: about 5.3M parameters and 0.032 GFLOP/token forward/backward.
- One additional chunked-logit working set if implemented correctly.
- Potentially another 0.75–1.25 GiB of transient memory if implemented naïvely.

Sharing `lm_head` avoids another ~151M-parameter head and its optimizer state. It does **not** avoid computing another 65,536-way distribution.

A reasonable first estimate is:

\[
C_{\rm MTP2}\approx C_{\rm base}+0.94\ \text{GFLOP/token}.
\]

If total baseline training compute is around 3 GFLOP/token at low loop depth, MTP-2 is roughly a 30% compute increase. At deeper loop settings the relative penalty is smaller, but still substantial. MTP-4 is much worse.

Required implementation:

- Predict only from the **final committed loop**.
- Do not add lifecycle taps, KV commits, Engram writes, or bus events for auxiliary horizons.
- Compute horizon losses sequentially through the same 2048-token CE workspace.
- Never retain all horizon logits.
- Normalize auxiliary loss per loop depth so frequent \(R=1/2\) batches do not dominate.
- Start with auxiliary weight \(\lambda=0.1\), not 1.0.

Interaction with the weight-shared loop is dangerous: MTP gradients flow into the same core used at every \(R\). The objective may favor locally predictable representations and reduce the benefit of additional loops.

The speculative-drafting upside is not free:

- The \(t+2\) head is trained conditioned on the true prefix, not on a drafted \(t+1\) token.
- Acceptance length may be poor.
- Drafted control tokens must still pass the Bus ABI state machine.
- Only verified tokens may commit KV and lifecycle taps exactly once.

**Verdict:** test MTP-2 only. MTP-4 should not go near the 30.2 GiB configuration without an unusually strong MTP-2 result.

---

### 3. Loop self-distillation: real compute multiplier before any quality multiplier

Consider a no-grad \(R=8\) teacher and an \(R=2\) student. In block-application units:

- Non-core cost: \(2+2=4\).
- Core cost per loop: 4.
- Student \(R=2\) forward plus backward:

\[
3(4+4\times2)=36.
\]

- Teacher \(R=8\) forward alone:

\[
4+4\times8=36.
\]

So the teacher approximately **doubles** that step before KL and teacher-head costs. An \(R=4\to R=1\) construction is about \(44/24=1.83\times\) before KL. Existing two-pass KV overhead changes the exact ratio but does not remove the problem.

Additional costs:

- Teacher vocabulary-head forward: 0.302 GFLOP/token.
- Teacher logits and KL workspace: hundreds of MiB per chunk.
- A persistent EMA teacher: roughly another **1.86 GiB** if stored as 500M FP32 parameters.
- Teacher KV must be isolated. It must not commit into the student’s cache.

The KV cache itself is not the main memory problem: at eight layers and 4×128 KV heads, it is about 16 KiB/token/cache. Activations, teacher weights, and logits are larger concerns.

There are two possible outcomes:

1. **Useful compression:** \(R=1/2\) improves on tokens whose deep-loop computation is imitable.
2. **Loop collapse:** the shared weights make all depths implement the same shallow function, and \(R=8\) stops beating \(R=1\).

The second is especially likely if KL is applied indiscriminately to noisy prose and random IDs.

A safe experiment would:

- Distill only final-loop distributions.
- Use a lagged EMA teacher, not the rapidly changing online weights.
- Start with KL weight 0.1 on 25% of eligible \(R=1/2\) sequences.
- Keep ordinary CE on all depths.
- Never backpropagate through the teacher.
- Mask or ABI-validate control-token distributions.
- Track:

\[
G_{\rm deep}=\operatorname{NLL}_{R=1}-\operatorname{NLL}_{R=8}.
\]

Kill it if low-\(R\) gains are small or if \(G_{\rm deep}\) falls below roughly half its baseline value without a compensating system-level win.

**Verdict:** potentially useful for making cheap inference depths better; unlikely to be a Phase-2 wall-clock force-multiplier.

---

### 4. Optimizer, weight trajectory, and curriculum: continuation discipline beats novelty

#### AdEMAMix

AdEMAMix adds another slow gradient/state trajectory. On 500M parameters, one additional FP32 buffer is approximately:

\[
500\text{M}\times4=1.86\ \text{GiB}.
\]

On only the 2D matrices it may be less, but still material near the cap.

More importantly:

- It is not a drop-in modification to `SubspaceSplitMuon`.
- Applying a slow EMA to Muon’s transformed update creates a different algorithm whose published Adam-family justification does not automatically transfer.
- A 250M-token tournament may be shorter than the useful slow-EMA adaptation horizon.
- Resetting existing optimizer state at 5B tokens can itself cause a large regression.

Do not combine AdEMAMix, Cautious Muon, a new LR schedule, and a new batch ramp in one arm. That would produce an uninterpretable result.

#### Cautious Muon

Cautious update masking can suppress harmful updates, but it also:

- Changes the effective LR.
- Can reject precisely the updates needed to escape a continuation plateau.
- Adds elementwise kernel overhead.
- Interacts poorly with selective-loss gradient variance.

It needs LR retuning and is not an obvious stack with AdEMAMix or another cautious/masking method.

#### EMA/SWA

This is the cheapest credible weight-trajectory win:

- BF16 EMA: about 0.93 GiB for 500M parameters.
- FP32 EMA: about 1.86 GiB.
- Update overhead should be small.
- It often improves final evaluation and generation stability, especially near cooldown.

It does not reduce the tokens required during training. It is an evaluation-time weight improvement, not a 3× training multiplier. Evaluate raw and EMA weights separately; never silently report whichever happens to be better without including the selection rule.

#### LR, batch ramp, and continuation

From a 5B checkpoint:

- Do not restart with a large from-scratch LR.
- Do not change global batch size, LR schedule, and data curriculum simultaneously.
- New Bus/Gate modules should receive their common adaptation in `PilotBase`, before the tournament.
- Use per-loop-depth gradient diagnostics. Rare \(R=16\) phases otherwise receive very few updates, while zero-init loop-phase AdaRMSNorm can remain effectively dead.

#### Logit softcap and z-loss

- z-loss is comparatively cheap because chunked CE already needs log-sum-exp. A small value such as \(10^{-4}\) is a stability tool, not a major force-multiplier.
- Excessive z-loss causes underconfidence and worse NLL.
- Softcap changes the model’s probability parameterization and can suppress rare-token logits. It also complicates teacher/student KL and cross-checkpoint comparisons.

Neither belongs in the first tournament unless instability is already observed.

#### Curriculum

Easy-to-hard reference-NLL ordering is not automatically beneficial. It often means “fluent text first, noise and rare entities last.”

Higher-value choices:

- Preserve pillar ratios initially.
- Improve quality **within** each pillar.
- Use high-quality annealing late, not a wholly different final distribution.
- Keep a rare-entity and uniform-token audit.
- Do not increase `<c>` density merely because bus traces are easy to verify; that can damage prose and rare-entity performance.

---

### 5. Cross-tokenizer teachers and synthetic textbooks

The correct default is **offline sequence-level distillation**, not online logit KL.

For a byte span covered by several teacher tokens, the teacher probability of a Core token is not obtained by:

- Averaging logits.
- Multiplying greedy token probabilities.
- Mapping vocabulary rows by decoded string.

It requires chaining teacher conditionals and, in general, summing over multiple teacher tokenizations consistent with the same byte sequence. Contexts and byte boundaries frequently disagree. Doing this online would add 27–35B-parameter inference, tokenizer alignment, buffering, and severe throughput bottlenecks to an already memory-constrained trainer.

What is worth doing:

1. Generate complete solutions, explanations, or textbooks offline.
2. Retokenize the resulting **byte-valid text** with Core’s tokenizer.
3. Validate UTF-8 round trips and escape/validate reserved `<c>` strings.
4. Execute code and check STEM answers where possible.
5. Deduplicate and decontaminate against development and sealed evaluations.
6. Train with ordinary Core-tokenizer CE.

Execution verifies a final answer, not necessarily the reasoning trace. A correct answer followed by a fabricated proof is still poisonous.

High-density synthetic textbooks can improve structured skills, but broad pretraining gains are limited by:

- Teacher style homogenization.
- Repeated question templates.
- Hallucinated facts.
- Synthetic-data feedback loops.
- The 500M trunk’s finite capacity.

**Verdict:** worthwhile as a carefully measured 5–10% data replacement arm, especially for verified code/STEM. Not a broad 3–15× trunk multiplier.

---

### 6. Demiurge-style diagnostic repair: potentially large system leverage, mostly not trunk leverage

First, failure mining must use a separate diagnostic corpus. **Do not mine the same `dev_locked` tokens that define the tournament metric.**

Routing by failure type:

- **Factual gap → Engram:** potentially excellent system ROI at zero gradient steps. But if evaluation is neural-only PPL without retrieval, improvement can be exactly zero. Engram construction and retrieval latency also count.
- **Deterministic computation gap → verified `<c>` traces:** excellent when the task interface actually permits tool use. Again, this is system accuracy, not necessarily raw LM quality.
- **Structural reasoning gap → targeted fresh problems or RLVR:** highest variance. Repeated micro-batches on a few hundred failures will overfit rapidly, and a 500M model may simply lack the required capability.

A defensible structural-repair arm would use fresh, verified problems, cap their contribution to roughly 1–5% of tokens, and evaluate on a disjoint failure-cluster holdout.

The claimed 5–20× leverage is plausible only as:

\[
\frac{\text{baseline tokens/GPU-hours needed to fix a narrow task family}}
     {\text{repair tokens/GPU-hours}}.
\]

It should not be reported as overall Phase-2 acceleration.

---

### 7. Three under-explored ideas specific to this architecture

#### A. Depth-bucketed sequence routing with per-depth gradient control

Use offline sequence difficulty to allocate the same expected loop compute differently:

- Easy sequences mostly \(R=1/2\).
- Hard sequences receive more \(R=4/8/16\).
- Keep \(R\) constant within a microbatch to avoid ragged kernels.
- Stratify buckets by pillar so Prose does not monopolize deep loops.

This is better than per-token dynamic halting initially: per-token halting complicates committed KV and often produces poor kernel utilization.

Also log gradient RMS by depth. A running per-depth loss scale, clipped to approximately \([0.5,2]\), can prevent frequent shallow loops from dominating the shared weights without letting rare \(R=16\) batches explode the update.

#### B. Counterfactual Engram training

For each memory-eligible span, run three conditions:

1. Correct retrieval.
2. Null retrieval.
3. Shuffled retrieval.

Define:

\[
\Delta_{\rm correct}=\ell_{\rm null}-\ell_{\rm correct},\qquad
\Delta_{\rm shuffle}=\ell_{\rm null}-\ell_{\rm shuffle}.
\]

Correct retrieval helping while shuffled retrieval does not is evidence of factual memory use. Both helping suggests a retrieval-induced prior or style effect rather than fact use.

Train the bus/gate on these triplets, retain a no-Engram loss floor, and preserve the hard-zero `<lat_slot>` rule. This can divide labor between memory and reasoning instead of letting the trunk memorize facts.

It may improve system quality without improving standalone Core PPL. Also, **0 B VRAM does not mean 0 latency**: host retrieval and PCIe/cache misses must be measured.

#### C. Sparse-head selective CE with full-softmax audits

Use the sampling scheme above to gather only selected hidden states before `lm_head`, while periodically running full CE on a uniform audit slice.

This attacks the actual 65,536-way head cost instead of pretending that a post-logit mask saves compute. It is particularly relevant at low loop depth, where the head is a larger fraction of total cost.

---

## Track 2 — Modular sidecars on frozen Core 0

### 1. Trunk-error-filtered/residual-focus training: exact safe formulation

Let:

- \(z_0\): frozen Core logits.
- \(p_0=\operatorname{softmax}(z_0)\).
- \(s_\theta\): sidecar-induced logit delta through the actual Bus Mixer and clamp.
- \(p_\theta=\operatorname{softmax}(z_0+s_\theta)\).
- \(\ell_0=-\log p_0(y)\), \(\ell_\theta=-\log p_\theta(y)\).

A strong same-tokenizer domain pilot or EMA \(q\) provides \(\ell_q=-\log q(y)\). Use:

\[
g_t=\operatorname{stopgrad}}
{\operatorname{clip}\left(\frac{\ell_0-\ell_q}{2.0},0,1\right)},
\]

\[
b_t=\mathbf{1}[\text{clean}]\,
     \mathbf{1}[\ell_0<Q_{0.99}(\ell_0)]
\]

with appropriate per-domain bands, and

\[
w_t=0.1+0.9\,g_t b_t.
\]

Normalize per domain and cap at 5. Then optimize:

\[
\mathcal L =
\frac{\sum_t \widehat w_t\ell_{\theta,t}}{\sum_t\widehat w_t}
+\beta\,\mathbb E_{\rm anchor}
  [D_{\rm KL}(p_0\|p_\theta)]
+\gamma\,\mathbb E_{\rm anchor}
  \left[\frac{\|\Delta h\|^2}{\operatorname{RMS}(h)^2+\epsilon}\right].
\]

Train through the **exact deployment BusRMSClamp**. Do not train unclamped and clamp only at inference.

Why this is safer than weighting by \(\ell_0\):

- High \(\ell_0\), high \(\ell_q\): likely noise, small weight.
- High \(\ell_0\), much lower \(\ell_q\): plausible residual skill, large weight.
- Low \(\ell_0\): small but nonzero weight.
- The KL/delta anchors preserve off-domain behavior.

The gradient with respect to the logit delta is:

\[
\frac{\partial \widehat w_t\ell_t}{\partial s_j}
=\widehat w_t\left(p_{\theta,j}-\mathbf 1[j=y]\right).
\]

Softmax normalization means hard-token gradients also remove mass from other tokens. Without a floor and anchors, easy-token mass and calibration drift are expected, not surprising.

#### When 3–10× is possible

If a fraction \(f\) of tokens contains most learnable residual signal, perfect filtering could provide up to \(1/f\) more residual-token exposure per raw token. Thus \(f=0.1\)–0.3 makes 3–10× sound superficially plausible.

But:

- Frozen Core still executes on retained batches.
- The floor and anchors consume compute.
- The sidecar may not dominate total step time.
- Hard tokens may be hard because they are noisy, not because they are learnable.
- The sidecar may lack capacity to absorb the residual.

If frozen Core is fraction \(c\) of total step time and cannot be skipped, even making sidecar computation free yields at most \(1/c\) total speedup. If Core is 70% of step time, that ceiling is only 1.43×.

**Verdict:** potentially an excellent sidecar sample-efficiency method; not automatically a wall-clock multiplier.

---

### 2. Initialization and grafting

Recommended baseline:

- Zero-initialize only the final residual projection.
- Keep earlier sidecar layers nonzero so gradients can reach them after the first output-layer update.
- Do not zero every layer or combine multiple zero-gain stages in a way that kills all gradients.
- At initialization, require \(p_\theta=p_0\) to numerical tolerance.

This gives exact Bus compatibility and avoids an initial off-domain transient.

Warm starts:

- A related domain sidecar is usually more useful than raw Core SVD grafting.
- SVD initialization can preserve useful activation geometry, but it does not itself create a residual correction.
- MoE upcycling is justified only when routing across multiple experts is genuinely needed. For one domain, it often adds router collapse and memory overhead without improving quality.

Any copied/warm-started sidecar should still enter through a zero or very small calibrated output gain.

---

### 3. Residual/logit-delta distillation

Best use:

- Same-tokenizer domain EMA/pilot: full \(D_{\rm KL}(q\|p_\theta)\) on clean, high-residual spans is valid.
- External Qwen/Gemma teachers: generate verified sequence-level solutions on those spans, retokenize, and use ordinary CE.
- `<c>`: execute the generated computation and validate the complete Bus lifecycle, not just the final numeric answer.

Do not use external-teacher cross-tokenizer logit deltas. The apparent precision is mostly alignment error.

Residual distillation should remain a minority component. If all training tokens come from teacher-selected residuals, calibration and easy-token mass will drift.

---

### 4. Tier-2 Domain Engram pre-seeding

Good candidates for pre-seeding:

- Domain entities and aliases.
- API/library symbol associations.
- Retrieval keys and count/PMI statistics.
- Verified fact/value pairs with provenance.

Then run a fast decoupled pass through the actual retrieval and Bus path.

A “LM-residual initialization” is only meaningful if the residual target is expressed in the Engram’s actual value space and validated through the Bus. Accumulating raw token co-occurrence vectors and calling them residual targets is not mathematically justified.

If fitting residual values, use a shrunk/ridge estimator, for example conceptually:

\[
V_r=\arg\min_V\sum_{t\in r}\|d_t-\phi_r(x_t)V\|^2+\lambda\|V\|^2,
\]

where \(d_t\) is a real residual target through the frozen Bus. Start diagonal or low-rank; a full 2304-dimensional solve per row is absurd.

Critical requirements:

- Recompute residual-focus scores **after** Engram pre-seeding.
- Version the Engram with the sidecar.
- Evaluate neural-only and retrieval-on separately.
- Include null/shuffled retrieval training so the sidecar does not blindly copy memory.
- Measure host lookup throughput.

---

### 5. Cutting Neg-Anchor replay from 25% to 3–8%

First, the maximum straightforward compute win is small. If domain and anchor tokens cost the same:

- Baseline domain fraction: 75%.
- Candidate domain fraction: 95% at 5% replay.

Thus domain-token throughput rises by only:

\[
0.95/0.75=1.267.
\]

At 3% replay it is 1.293×. **Replay reduction cannot produce a 3× sidecar speedup.**

It can still be worthwhile. Use:

1. Exact or near-exact zero residual on anchors.
2. Full-distribution \(D_{\rm KL}(p_0\|p_\theta)\) on a uniform anchor sample.
3. Hard-anchor mining for training, while retaining an unbiased uniform sample for measurement.
4. A dual-updated penalty targeting 0.005 nats during training, leaving margin below 0.01.
5. Post-hoc scalar residual gain \(\alpha\):

\[
p_\alpha=\operatorname{softmax}(z_0+\alpha s_\theta),
\]

choosing the largest \(\alpha\) satisfying off-domain drift with margin.

Router-level null routing can help, but hard routing is non-differentiable and can false-null valid domain tokens. Cached frozen trunk states can avoid Core recomputation, but four 2304-wide taps are about 18 KB/token in BF16 before metadata—roughly 18 GB per million tokens. Top-\(k\) logit caches reduce memory but can miss tail drift.

Measure drift per off-domain suite and on the worst suite, not only a pooled average. Also test pairs of sidecars: two individually safe deltas can jointly saturate the Bus Mixer.

---

# Section 2: Brutal trap and anti-pattern audit

1. **Post-logit token masking as a “speedup.”**  
   It saves no trunk compute and usually no head compute. Attention backward still covers the sequence.

2. **Top-loss token selection.**  
   This preferentially selects random IDs, corrupted text, tokenizer artifacts, and intrinsically uncertain prose. It is often a noise detector, not a ZPD detector.

3. **Hard-token-only training.**  
   Easy-token likelihood and calibration degrade through softmax normalization. Overall PPL can worsen while the reported “hard-token loss” improves.

4. **Naïve self-EMA excess loss.**  
   The teacher and student share errors. The EMA can certify its own noise as learnable signal, producing confirmation bias.

5. **Online external-teacher cross-tokenizer KL.**  
   Alignment is many-to-many, teacher inference is slow, and retokenization changes conditionals. Enormous engineering surface for a biased objective.

6. **Synthetic textbook scaling without verification/diversity controls.**  
   The result is fluent teacher-style text, repeated templates, factual poisoning, and possible evaluation contamination—not automatic reasoning improvement.

7. **Execution-verifying only the final answer.**  
   A correct answer does not validate the preceding trace. The model can learn plausible but invalid reasoning.

8. **Mining `dev_locked` and evaluating on it.**  
   That converts the tournament into adaptive overfitting. Diagnostic repair data must be disjoint from the metric slice.

9. **Calling Engram or `<c>` system gains “PPL speedups.”**  
   They may be excellent product wins while providing zero standalone neural improvement.

10. **MTP with a shared head treated as cheap.**  
    Parameter sharing does not share softmax FLOPs. Materializing all horizon logits can add gigabytes and trigger allocation retries.

11. **Expecting free speculative decoding from MTP.**  
    Teacher-forced future prediction does not guarantee high acceptance on self-generated drafts.

12. **Loop distillation with shared teacher/student KV.**  
    This can double-commit tokens, violate the once-per-token lifecycle, and leak teacher state into student inference.

13. **Backpropagating through the deep teacher.**  
    It wastes activation memory and conflicts with truncated BPTT. A no-grad teacher still costs a full deep forward.

14. **Self-distillation without a deep-loop-gain metric.**  
    Low-\(R\) improvement can be purchased by destroying the usefulness of \(R=8/16\).

15. **AdEMAMix/EMA/teacher buffers stacked casually.**  
    Each additional 500M FP32 trajectory is about 1.86 GiB. Three such additions can consume over 5.5 GiB before logits and activations.

16. **Cautious optimizer plus selective loss plus a new LR schedule.**  
    Gradient variance, update masking, and effective LR all change together. Attribution becomes impossible.

17. **Softcap or excessive z-loss to make curves look stable.**  
    These can suppress tail logits and underconfidence. Evaluation must use the unmodified, full-softmax metric.

18. **High-quality annealing that changes pillar proportions accidentally.**  
    Overall PPL can improve simply by moving toward the evaluation distribution while a pillar or generation quality regresses.

19. **`<c>`-dense annealing without ABI validation.**  
    The model may emit plausible but invalid lifecycle sequences or learn reserved tokens as ordinary text.

20. **Sidecar residual weighting followed by inference-time clamping.**  
    If training did not include the clamp, the deployed function differs from the trained function. Clamp saturation can destroy both domain gains and anchors.

21. **Reducing replay based only on average off-domain KL.**  
    A small average can hide one badly damaged domain or rare catastrophic generations.

22. **Top-\(k\) anchor KL presented as full KL.**  
    It can miss precisely the tail-mass movement that causes interference.

23. **Zero-initializing every sidecar component.**  
    The output may remain exactly zero forever because no gradient reaches earlier layers.

24. **Individual sidecar certification without composition tests.**  
    Bus energy and clamp behavior are nonlinear in the sum of sidecar deltas.

25. **Ignoring sidecar optimizer memory.**  
    A 1.5B AdamW-style sidecar can require roughly 24–27 GB for parameters, gradients, master weights, and moments before activations, plus frozen Core and logits. It needs appropriate sharding; a 228M configuration does not validate a 1.5B configuration.

26. **Reporting training-loop time only.**  
    Teacher scoring, synthetic generation, Engram construction, filtering, EMA evaluation, and data loading must be included.

---

# Section 3: Stacking and interference matrix

Labels:

- **P:** potentially super-additive, still must be measured.
- **+:** compatible, mostly additive.
- **~:** partially redundant or conditional.
- **X:** antagonistic; do not stack initially.

## Track 1 matrix

`D` = depth/compute routing  
`S` = selective/ZPD loss  
`M` = MTP-2  
`L` = loop self-distillation  
`C` = EMA/cooldown/weight averaging  
`V` = verified/high-quality data and repair  
`G` = Engram/Bus-aware memory training  
`O` = AdEMAMix/Cautious/other optimizer modification

|   | D | S | M | L | C | V | G | O |
|---|---|---|---|---|---|---|---|---|
| **D** | – | ~ | + | ~ | + | P | + | ~ |
| **S** |   | – | ~ | X | + | + | ~ | X |
| **M** |   |   | – | X | + | + | + | X |
| **L** |   |   |   | – | + | + | ~ | X |
| **C** |   |   |   |   | – | + | + | ~ |
| **V** |   |   |   |   |   | – | P | + |
| **G** |   |   |   |   |   |   | – | + |
| **O** |   |   |   |   |   |   |   | – |

Key interactions:

- **D+S, partially redundant:** both use a difficulty estimate. If that estimate is wrong, they concentrate compute and gradients on the same noise.
- **V+G, potentially super-additive:** verified facts can go to Engram while verified computation goes to neural/`<c>` pathways.
- **M+L, antagonistic:** two expensive auxiliary forwards/objectives, shared-head gradient interference, multiple cache lifetimes, and high loop-collapse risk.
- **S+L, antagonistic by default:** selective CE removes easy-token anchors precisely where KL is needed to preserve the full distribution. If ever combined, keep KL uniform and selection only on CE.
- **Any optimizer modification with M/L/S:** auxiliary losses change gradient scale and variance, making cautious masking and slow EMAs harder to tune.
- **C is usually safe but not independent evidence:** EMA can make a weak candidate look better. The raw-weight result must remain visible.

## Track 2 matrix

`R` = residual-focus weighting  
`Z` = zero-init/warm-start grafting  
`X` = residual/verified-span distillation  
`E` = Tier-2 Engram pre-seeding  
`N` = reduced replay plus explicit drift constraints

|   | R | Z | X | E | N |
|---|---|---|---|---|---|
| **R** | – | + | ~ | ~ | ~ |
| **Z** |   | – | + | + | P |
| **X** |   |   | – | + | + |
| **E** |   |   |   | – | + |
| **N** |   |   |   |   | – |

- **R+X:** both focus on high-residual spans. Without caps, this is double-focusing and can overfit the teacher/pilot’s errors.
- **R+E:** residual scores must be recomputed after Engram pre-seeding. Otherwise the sidecar trains on a residual that no longer exists at inference.
- **R+N:** reduced anchors amplify calibration drift. This is a required A+B test, not an assumed win.
- **Z+N:** highly compatible. Exact zero residual on anchors is the cleanest way to reduce replay safely.

## Cross-track interference

- Trunk selective loss and sidecar residual focus are **not automatically multiplicative**. Both can inherit the same frozen-Core noise estimate.
- Verified repair data and sidecar residual focus are a strong pair: one improves signal quality, the other allocates sidecar capacity.
- Engram-aware trunk training and Tier-2 pre-seeding can compose only with consistent retrieval namespaces and null-retrieval behavior.
- Freeze the final Core hash before serious sidecar comparisons. Changing Core EMA, loop-depth behavior, or Bus taps invalidates previously measured sidecar residuals.

---

# Section 4: Concrete tournament plan

## 1. Common setup and six single-arm experiments

### Baseline `0`

Use a common `PilotBase-Phase2` for every arm:

- Same cooled weights and optimizer state.
- Same Bus ABI/Gate R-Loop implementation and common module adaptation.
- Uniform token CE.
- Fixed data order and pillar mix.
- No MTP, loop distillation, selective weights, or Engram-counterfactual objective.
- Same LR/batch schedule across arms.
- Same \(R\)-sampler. For concreteness, one defensible starting distribution is:

\[
P(R=1,2,4,8,16)=(0.45,0.30,0.15,0.08,0.02),
\]

giving \(E[R]=2.61\). If the intended Phase-2 sampler differs, use that instead and freeze it before the tournament.

Run baseline twice if possible. Save checkpoints every 15 minutes to construct an iso-token learning curve.

All arms run for **exactly 2.0 hours**, not “250M tokens and approximately 2 hours.” Log raw tokens, optimizer steps, preparation time, and evaluation time.

### Arm A — Difficulty-aware loop-depth routing

- Sequence difficulty: offline frozen-5B NLL, computed within pillar.
- Easy/medium/hard proportions: 50%/35%/15%.
- Example conditional \(R\)-distributions:
  - Easy: 80% \(R=1\), 20% \(R=2\).
  - Medium: 20% \(R=1\), 40% \(R=2\), 40% \(R=4\).
  - Hard: 10% \(R=2\), 30% \(R=4\), 40% \(R=8\), 20% \(R=16\).
- This gives \(E[R]\approx2.68\), close to the baseline’s 2.61, isolating allocation quality before claiming compute savings.
- Constant \(R\) per microbatch.
- No per-token halting and no MTP.

**Code surface:** data sampler and R-sampler only.  
**Expected memory:** unchanged; maximum-depth activation peak remains.  
**Expected throughput:** roughly 0.95–1.05× at matched mean depth.  
**Primary target:** fixed Top-5% hardest-token NLL and hard-pillar quality without deep-loop-gain loss.

### Arm B — Pillar-preserving quality annealing

- Replace the bottom 20% of an existing, independent quality score within each pillar with higher-quality same-pillar data.
- Preserve the exact 36/22/18/18/6 pillar ratios.
- No reference-NLL token weighting.
- No synthetic `<c>` densification.
- Deduplicate and decontaminate before the run.

**Code surface:** data loader only.  
**Expected memory/throughput:** essentially unchanged.  
**Primary target:** overall `dev_locked`, with all pillar guardrails.  
**Kill condition:** if quality scores are not already validated, do not improvise a score using the evaluation loss and call this a clean arm.

### Arm C — Capped learnability-weighted CE

- Offline same-tokenizer EMA/pilot NLL scores; no online external teacher.
- \(w=0.2+0.8\,g\,b\), as defined above.
- Per-pillar normalization, cap 5.
- Clean rare/verified-bus floor of 0.5.
- 10% uniform full-weight audit slice.
- Initially compute CE for all tokens to isolate the weighting effect. Sparse-head gathering is a separate wall-clock optimization.
- Score-generation cost included in the all-in ledger.

**Code surface:** score cache plus elementwise weights in chunked CE.  
**Expected memory:** small if scores are offline.  
**Expected throughput:** approximately 0.9–1.05× before preparation; substantially worse with an online teacher.  
**Primary target:** overall NLL and fixed Top-1%/Top-5% NLL.  
**Likely failure:** high-loss noise selection or rare-tail regression.

### Arm D — Time-based EMA of the continuation

- EMA half-life: 25M tokens.
- Update according to tokens per optimizer update, not an arbitrary step beta.
- Start EMA after the first 25M tokens to avoid overweighting the initial transient.
- Evaluate both raw and EMA weights with a pre-registered rule.

**Code surface:** EMA callback and evaluation switch.  
**Expected memory:** +0.93 GiB BF16 or +1.86 GiB FP32.  
**Expected throughput:** 0.98–1.0×.  
**Primary target:** overall NLL and generation stability.  
**Realistic expectation:** a small win, not a force-multiplier headline.

### Arm E — MTP-2, final-loop only

- One extra horizon: \(t+2\).
- Shared `lm_head`.
- One \(2304\times2304\) transform.
- Auxiliary loss weight 0.1.
- Final committed-loop state only.
- Sequential 2048-token chunked CE; never retain both horizons’ full logits.
- No speculative decoding in the keep metric; measure acceptance separately afterward.

**Code surface:** one transform, one auxiliary loss, no KV/Bus changes.  
**Expected memory:** +0.5–1.5 GiB if correctly fused; much more if naïve.  
**Expected throughput:** approximately 0.7–0.9×.  
**Keep only if:** token-equivalent gain exceeds the measured throughput penalty at 2 hours.

### Arm F — \(R=4\to R=1/2\) loop self-distillation

- Lagged EMA teacher, refreshed every 250 optimizer steps.
- Teacher \(R=4\), no gradient.
- Apply KL with weight 0.1 to 25% of eligible \(R=1/2\) sequences.
- Temperature 1.
- Ordinary CE remains unchanged.
- Isolated teacher KV; no teacher lifecycle commits.
- Student truncated BPTT remains \(k=4\).

**Code surface:** largest of the six: teacher lifetime, isolated cache, chunked KL, and per-depth evaluation.  
**Expected memory:** +1–3 GiB.  
**Expected throughput:** approximately 0.5–0.8×.  
**Primary target:** forced-\(R=1/2\) NLL.  
**Hard kill:** \(G_{\rm deep}\) below 0.5× baseline, any KV/tap violation, or no substantial low-\(R\) gain.

---

## 2. Falsifiable metrics and hard thresholds

Convert PPL ratios to NLL:

\[
\Delta=\operatorname{NLL}_0-\operatorname{NLL}_c
      =\log\frac{\operatorname{PPL}_c}{\operatorname{PPL}_0},
\]

where positive \(\Delta\) favors the candidate. A 0.005-nat gain is approximately a 0.5% relative PPL reduction.

Use paired, document-clustered bootstrap confidence intervals. Tokens within a document are not independent. Freeze the Top-1%/Top-5% hardest-token sets from Baseline `0`; also report candidate-defined hard sets as a secondary diagnostic.

### Universal hard kills

Kill immediately for any of:

- Peak VRAM above **30.2 GiB**.
- `num_alloc_retries != 0`.
- Any NaN/Inf or unrecoverable loss spike.
- Any Bus ABI/KV/tap unit-test failure.
- Any cross-`<eod>` attention leakage.
- Any nonzero S3 write on `<lat_slot>`.
- Teacher/MTP/draft tokens committing extra KV or lifecycle events.
- Control-token IDs, ordering, or tokenizer changed.
- FP32 Bus Mixer energy-invariant error above the implementation tolerance, e.g. \(10^{-5}\).
- Preparation or evaluation time omitted from the claimed wall-clock result.

### Overall keep gate at 2 hours

Require all of:

- Overall \(\Delta\geq0.005\) nats.
- Paired 95% confidence bound above zero, and effect larger than three times the measured baseline seed/evaluation noise.
- No non-target pillar regression greater than **0.003 nats**.
- Rare-entity regression no greater than **0.005 nats**.
- `<c>`-masked regression no greater than **0.002 nats**.
- Fixed Top-1% and Top-5% NLL regressions no greater than **0.003 nats**.
- All forced-\(R\) evaluations finite; deep-loop gain not collapsed.
- No material blind generation regression.

For a targeted keep, permit overall \(\Delta\geq-0.001\) only if a **pre-registered** target improves by:

- At least **0.015 nats** for a pillar, or
- **0.02 nats** for rare-entity, or
- **0.01 nats** for `<c>`-masked/Bus computation,

with all other guardrails intact. Do not cherry-pick the best pillar afterward.

### Loop and generation health

Evaluate forced \(R=1,2,4,8,16\) on identical tokens:

- Track \(G_{\rm deep}=\operatorname{NLL}_{R=1}-\operatorname{NLL}_{R=8}\).
- General candidates should retain at least 80% of baseline deep gain.
- Loop-distillation may reduce it, but below 50% is a kill unless low-\(R\) system value is overwhelming.
- Check that loop-phase AdaRMSNorm parameters are not exactly dead and that rare-depth gradient norms are finite.

Use 128 fixed blind generation prompts: Prog, STEM, Prose, UCore, and Bus/`<c>`, at deployment decoding settings. Require:

- Zero deterministic ABI state-machine violations in scripted tests.
- No more than baseline invalid-bus behavior in free generation.
- No repeatable increase in repetition, truncation, language switching, or severe factual degeneration.
- Human tasting used as a guardrail, not as a replacement for NLL.

### The 2-hour tournament cannot certify 3×

It can kill weak ideas and estimate local effects. It cannot establish a 15B-token scaling multiplier.

To claim \(S_{\rm tok}\geq3\), directly show that the candidate at \(N\) tokens matches Baseline `0` at approximately \(3N\) tokens on the same metric and guardrails. A local log-linear extrapolation from 200M tokens to 15B is not evidence.

---

## 3. Composition order and Phase-2 go/no-go

### Composition order

1. **Winner of B, clean data**, if it wins. Clean signal should precede focusing mechanisms.
2. **A, depth routing**, if it wins independently. This changes where compute goes rather than what counts as signal.
3. **D, EMA/cooldown**, as a final weight-trajectory layer. Keep raw and EMA results visible.
4. **C, selective loss**, only if its selected tokens remain sane after A/B and it wins at all-in wall-clock.
5. **G/verified Engram routing**, if system-level Engram gains are part of the objective.
6. **MTP or loop distillation only if either unexpectedly wins at 2-hour iso-compute.** Do not combine M+L initially.

For each A+B test:

- Freeze all single-arm hyperparameters; no retuning in the stack.
- Re-run or interleave A, B, and A+B under the same software/data conditions.
- Preserve each arm’s loss normalization exactly; accidental double normalization is a common stacking bug.
- Require:

\[
Q(A+B)>\max(Q(A),Q(B))+\delta
\]

at equal 2-hour wall-clock, with \(\delta=0.005\) nats overall or 0.01 nats for the pre-registered target.
- If A+B merely beats the average or ties the best single, keep the simpler/cheaper arm. That is not multiplicative evidence.

### Confirmation before the 5–6 day commitment

1. Replicate the best single and best pair with a second seed.
2. Run a 0.5–1B-token iso-compute confirmation, including the extended baseline learning curve.
3. Directly compare against 2–3× baseline tokens before using any “3× fewer tokens” language.
4. Re-run VRAM, throughput, Bus, Engram, and sidecar smoke tests on the exact final configuration.
5. Project Phase-2 wall-clock from measured candidate throughput. At 27.7K tok/s the baseline itself is already a 6.27-day Phase 2.

**Go** only if the long confirmation preserves the win, all guardrails pass, and projected wall-clock fits the actual budget. If the tournament’s stated objective is specifically a verified 3× force-multiplier, absence of a direct 3×-equivalent result is a **No-Go on that claim**, even if an incremental 5–10% winner exists.

---

## Mini Sidecar tournament for `train_sidecar_pack.py`

Use one frozen Core hash, one 228M dense domain sidecar, and the same 2-hour iso-compute protocol. Then confirm on one 1B-class sidecar and on each hardware class separately.

### `S0`: strong baseline

- Zero-init final residual projection.
- Uniform domain CE.
- 25% Neg-Anchor replay.
- Exact deployment Bus Mixer/clamp in the training path.

### `SA`: residual focus only

- Same 25% replay as S0.
- Same-tokenizer domain pilot/EMA to estimate \(\ell_q\).
- \(w=0.1+0.9g b\), cap 5, clean high-loss exclusions.
- Include the pilot/scoring cost.

Kill if full-domain quality does not improve by at least 0.01 nats, easy-domain NLL regresses by more than 0.005 nats, clamp activation rises materially, or off-domain drift exceeds the anchor baseline.

### `SB`: replay/constraint efficiency only

- Uniform domain loss, isolating replay.
- 5% replay.
- Zero-delta/null-gate anchor objective plus uniform full-vocabulary KL evaluation.
- Training drift target 0.005 nats.
- Post-hoc residual-gain calibration if needed.

Keep only if every off-domain suite and worst-suite drift stays below **0.01 nats**, domain NLL is within **0.003 nats** of S0, and realized speedup approaches the theoretical ~1.27× ceiling.

### `SA+SB`

- Residual focus plus 5% replay and explicit drift constraints.
- Must beat both SA and SB on the pre-registered domain metric at equal time while retaining drift margin.
- If SA’s domain gain disappears when replay falls, the gain was partly anchor/calibration regularization, not pure residual focus.

### `SC`: Tier-2 Engram pre-seed

- Run separately before stacking with SA/SB.
- Compare retrieval-on and retrieval-off.
- Require retrieval-on system improvement, no neural-only regression beyond 0.003 nats, and no stale/shuffled-retrieval copying.
- Recompute SA residual scores after SC if they are later combined.

Finally, compose the new sidecar with existing sidecars in pairs and small groups. Individual off-domain KL below 0.01 nats is insufficient if a pair exceeds it or drives `BusRMSClamp` into saturation.

---

## My actual bet

The most plausible winning trunk stack is **common cooled PilotBase + genuinely better within-pillar data + carefully measured loop-compute allocation + EMA**. The most plausible sidecar stack is **zero-init residual output + clean/verified residual data + explicit anchor drift constraints + Engram pre-seeding where retrieval is real**.

I would be surprised if selective hard-token mining, MTP-4, or naïve loop self-distillation survived the equal-wall-clock gate. And I would not describe any result as a 3× force-multiplier until a longer run directly matches the baseline at three times the tokens.
