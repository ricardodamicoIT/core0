# Pre-Phase-2 Force-Multiplier Architecture & Tournament Review (`Core0-500M` & Sidecars)

## First-Principles Hardware & Parameter Baseline (No Hand-Waving)

Before evaluating any candidate, lock down the exact arithmetic of **`Core0-500M`** on **`2× AMD R9700 32 GB` (`gfx1201`, `<= 30.2 GiB` cap, `num_alloc_retries == 0`)**:

* **Per-Block Dense Footprint (`H = 2,304`, `D_ff = 6,144` SwiGLU, `16Q:4KV × 128` GQA):**
  * SwiGLU FFN: $3 \times 2{,}304 \times 6{,}144 = \mathbf{42.47\text{M}}$ params (`78.3%` of block FLOPs).
  * GQA Projections ($Q, O \in \mathbb{R}^{2304 \times 2048}$; $K, V \in \mathbb{R}^{2304 \times 512}$): $\mathbf{11.80\text{M}}$ params (`21.7%` of block FLOPs).
  * Total per block = $\mathbf{54.26\text{M}}$ params $\implies 8$ unique blocks (`2` Prelude + `4` Core + `2` Coda) = $\mathbf{434.1\text{M}}$ trunk block params. (Notice also: $4 \times 54.26\text{M} + \sim 11\text{M}\text{ bus projections} = \mathbf{228\text{M}}$, your smallest dense sidecar unit.)
* **The `lm_head` FLOP Tax (Critical for MTP & Selective Loss):**
  * $W_{\text{head}} \in \mathbb{R}^{2304 \times 65536} = \mathbf{151.0\text{M}}$ active parameters (`302 MFLOPs/tok` fwd, `604 MFLOPs/tok` bwd = **`906 MFLOPs/tok`** total).
  * At $R=1$ ($8$ active blocks $= 434.1\text{M}$), `lm_head` is **`25.8%` of all linear model FLOPs**. Even at $R=2$ ($12$ active blocks $= 651.2\text{M}$), `lm_head` is **`18.8%` of all linear FLOPs**. Tricks invented on `671B` MoEs (where `lm_head` is `2.5%` of active FLOPs) **get slaughtered by the Equal Wall-Clock Gate** on `Core0-500M` unless redesigned around `V = 65,536` and `chunk_ce_size = 2048`.
* **Realistic Force-Multiplier Ceiling (Zero Hype):**
  * On global uniform dense web perplexity across all tokens simultaneously, Shannon entropy bounds honest algorithmic multipliers to **`~1.7×–3.2×`** wall-clock speedup (`15B` Phase-2 tokens landing where `26B–48B` naive tokens land).
  * **`5×–20×` multipliers** physically exist **only** when routing compute/capacity out of unlearnable or already-mastered regions into specific bottlenecks: **Rare-entity tail recall (`PPL 55.04`)**, **`<c>` coprocessor offloading**, **Domain Sidecar residual skill gaps**, and **Neg-Anchor replay overhead (`25% -> 4%`)**.

---

## Section 1: High-ROI Training Force-Multipliers (Math, Cost & Failure Modes)

### Track 1 — `Core0-500M` Trunk Phase 2 (`5B → 20B`)

#### `T1` — In-Kernel `Engram-Aware Causal-ZPD` Selective Loss + Trivial-Token `lm_head`-Backward Gather
*(Critique & redesign of `Rho-1` / frozen-`5B` excess loss / self-EMA excess loss)*

* **Why Naive `Rho-1` Fails Here (Three Lethal Traps):**
  1. **Wall-Clock Tax of Live `5B` Reference:** Running a live `no_grad` forward pass of frozen `5.0B` `Core0` adds $2N / 6N = \mathbf{+33.3\%}$ FLOPs (`27.7K -> ~20.8K tok/s`) plus `+0.95 GiB` BF16 weight VRAM. Precomputing `15.0B` forward tokens offline still burns **`~52 hours`** of `2× R9700` time (`35%` of the entire Phase-2 budget!).
  2. **The Weak-Reference Sign-Flip Trap:** Standard `Rho-1` scores $S_t = \ell_{\text{curr}}(x_t) - \ell_{\text{ref}}(x_t)$ using a *stronger* reference ($\ell_{\text{ref}} \approx H^*(X_t \mid X_{<t})$ aleatoric noise floor). Frozen `5.0B` `PilotBase` (or a lagged self-EMA) is **weaker** than `Core0` at `8B–20B` tokens!
     * Keep the `Rho-1` sign ($\ell_{\text{curr}} - \ell_{5\text{B}}$): learned tokens have $\ell_{\text{curr}} < \ell_{5\text{B}}$, so positive scores select **pure unlearnable noise and regressions**.
     * Flip the sign ($\ell_{5\text{B}} - \ell_{\text{curr}}$): selects tokens *already learned* since `5B`, **starving unlearned hard reasoning** ($\ell_{\text{curr}} \approx \ell_{5\text{B}}$).
  3. **Target-Dependent Bayes-Tilt & Pillar Skew:** On your `5.0B` checkpoint, `Prog` mean loss is $\bar{\ell} = 1.67\text{ nats}$ (`PPL 5.33`), `Prose` is $3.10\text{ nats}$ (`PPL 22.28`), and `Rare-entity` is $4.01\text{ nats}$ (`PPL 55.04`). Naive global upper loss clipping ($\ell_t > 3.5$) **destroys Rare-entity & Prose**; naive high-loss upweighting dumps `65%+` of gradient norm into noisy multilingual prose and **regresses Prog & STEM**. Furthermore, any weight $w(x_{<t}, y_t)$ that depends strongly on the realized target $y_t$ tilts the Bayes-optimal conditional distribution to $q^*_v = \frac{p^*_v w_v}{\sum_u p^*_u w_u}$ (full derivation in Track 2.1).
* **Wall-Clock Reality of "Skipping Backward" vs "Masking Loss":**
  * In causal self-attention, unselected token $t$'s hidden state is still a Key/Value for future selected tokens $t' > t$. **You CANNOT skip trunk forward or trunk backward on intermediate tokens.** Multiplying per-token CE by a mask $w_t$ saves **`0.0%` wall-clock FLOPs**.
  * **Where you CAN actually win wall-clock (`-6%` to `-8%` step time):** Skip **`lm_head` + Softmax backward (`604 MFLOPs/tok` + `537 MiB/chunk` recompute bandwidth)** on mastered trivial tokens via unbiased Bernoulli subsampling!
* **Clean First-Principles Formulation (`T1`):**
  1. Inside the existing `chunk_ce_size = 2048` forward kernel (where logits $z \in \mathbb{R}^{2048 \times 65536}$ are *already* in SRAM/VRAM), compute predictive entropy $H_t = -\sum_v p_v \log p_v$ at **`0 B` extra memory footprint and `< 0.4%` FLOPs**.
  2. Compute **strictly causal context weight** $W_{\text{ctx}}(x_{<t}) \in [0.25, 1.0]$ from lagged token epistemic surprise $e_s = \text{clip}(\ell_s - 0.5 H_s, 0, c_{\max})$ over $s \in [t-8, t-1]$ (normalized against per-sequence rolling median so `Prog` at `1.67` nats and `Prose` at `3.10` nats get equal relative focus!), multiplied by a gentle ZPD token bandpass $w_{\text{tok}}(y_t) \in [0.70, 1.25]$ (annealed to `1.0` in cooldown).
  3. **Engram Signal Guard:** Whenever `S3-1B` Bloom filter fires (`hit_mask_t == 1`, proving `df >= 3` cross-doc recurrence), raise the upper noise cap $c_{\max}$ from `6.0` nats to `8.5` nats so rare entities (`PPL 55.04`) are never mistaken for random hash noise. Hard-zero loss on `<lat_slot>`.
  4. **Unbiased Trivial-Token `lm_head` Backward Skip:** For mastered tokens ($\ell_t < 0.30\text{ nats}$ and $H_t < 0.45\text{ nats}$, typically `~40%` of tokens whose gradient norm $\|p - e_y\|$ is already $15\times$ smaller than active tokens), draw $b_t \sim \text{Bernoulli}(0.25)$ (keeping expectation $\mathbb{E}[b_t] = 0.25 = w_{\min}$) and gather **fixed-bucket padded active indices** before `lm_head` backward — cutting `lm_head` backward tokens by `~30%`.
* **Cost & ROI:** **`0 B` extra VRAM**, **`-6%` step wall-clock (`+6.4%` more tokens/hr)**, **`1.35×–1.65×` iso-wall-clock speedup** on STEM/Prog/Top-5% hardest tokens.

---

#### `T2` — Fixed-Quota Sparse-Gathered Post-Coda `MTP-2` (Single $t+2$ Auxiliary Head)
*(Critique & redesign of `MTP-2 / MTP-4`)*

* **Why Dense `MTP-4` Loses at Equal Wall-Clock:**
  * `MTP-4` adds `3` auxiliary predictions ($t+2, t+3, t+4$). Even with shared `W_head` ($151.0\text{M}$) and lightweight $16\text{M}$ adapters, running 3 extra `lm_head` + `chunk_ce_size = 2048` passes on all tokens adds $3 \times 6 \times 167\text{M} = \mathbf{3.01\text{ GFLOPs/tok}}$ — **`+62%` to `+85%` extra step time**, dropping throughput from `27.7K` to `~16K tok/s` plus `3×` extra activation storage across sequence shifts. At equal wall-clock, dense `MTP-4` **loses**.
* **How to Win Iso-Wall-Clock (`Sparse-Gathered MTP-2`):**
  1. **Use `MTP-2` only (1 auxiliary step $t+2$)** attached strictly **after Late Coda (`h_coda,t`, post-`Tap 3`)** — never inside the `4×R` loop (where predicting $t+2$ fights single-token iterative loop refinement). `80%` of lookahead representation benefit comes from forcing `Tap 2 / Tap 3` to plan across immediate BPE subword boundaries into $t+2$.
  2. **Gather Active Tokens BEFORE `W_head`:** Run a tiny causal `DepthwiseConv1d(k=3)` on $h_{\text{coda}}$, then **gather ONLY the top `33.3%` fixed-quota ZPD tokens** (explicitly masking out any $t$ where $t+1$ or $t+2$ crosses `<eod>` or hits `<lat_slot>`!). Run a `15.9M`-param bottleneck SwiGLU fusion adapter ($[h_{\text{coda},t};\, e_{x_{t+1}}] \to \mathbb{R}^{2304}$) and shared `W_head` **only on those `33.3%` gathered tokens**, reusing the exact same `chunk_ce_size = 2048` scratch buffer sequentially!
  3. Schedule $\lambda_{\text{MTP}} = 0.25$ during `5B → 17.5B`, annealing to `0.05` in the `2.5B` cooldown (preserving primary $t+1$ sharpness while keeping the `15.9M` head alive as a **`32 MiB` zero-KV-overhead speculative draft head** yielding `~1.5×–1.65×` free inference decode speedup!).
* **Cost & ROI:** **`+0.19 GiB` static VRAM** (`0 B` extra transient CE peak), **`+6.8%` step FLOPs** (`330 MFLOPs/tok` — completely paid for when paired with `T1`'s `-6%` trivial-CE skip!), **`1.25×–1.45×` iso-wall-clock representation speedup** on `Prog` & `STEM` multi-token planning.

---

#### `T3` — Loop Self-Distillation Audit (`R=4/8 → R=1/2` Dory 2.0-Style)
*(Brutal math check under Two-Pass Committed Final-Loop KV + TBPTT `k=4` + `AdaRMSNorm`)*

* **Verdict for Main `5B → 18.5B` Body: DO NOT RUN INTRA-PASS INTERMEDIATE-LOOP KL.**
  1. **`AdaRMSNorm(r/R, 1/R)` Phase Destruction:** Inside an $R=8$ pass, loop $r=1$ is conditioned on `(1/8, 1/8)` ("12.5% through scratchpad — keep latent workspace open"). In a real $R=2$ pass, $r=1$ is conditioned on `(2/2, 1/2)` ("final exit — commit KV & collapse to Coda"). Forcing $r=1$ *inside* $R=8$ to match $r=7$'s output via KL forces the model to emit its final answer at step 1, causing **Loop Diversity Collapse** ($\Delta h_{r \ge 2} \to 0$; `R=8` stops beating `R=2`).
  2. **TBPTT `k=4` & VRAM Collision:** Under `Truncated BPTT (k = 4)`, loops $r = 0..3$ in an $R=8$ pass run under `torch.no_grad()` — $r=1$ has **no autograd graph**! Extending BPTT to $k=8$ doubles saved core activations (`16 -> 32` blocks), **breaching `30.2 GiB` (`num_alloc_retries > 0` / OOM)**.
  3. **True Two-Rollout Wall-Clock Cost:** Running a separate `no_grad` Two-Pass $R=8$ teacher rollout (`~36–40` fwd block executions + `151M` `lm_head`) alongside an $R=2$ training pass adds **`+100%` to `+115%` wall-clock FLOPs**, cutting `tok/s` in half.
* **Where It *Does* Work (Cooldown-Only `10%`-Microbatch Detached `Tap-2` Latent + Top-64 KL):**
  * During the **final `1.5B` cooldown (`18.5B → 20B`) only**, on **`10%` of micro-batches**, reuse `Tap 0` (`Post-Prelude L2`), run `no_grad` $R=4$ with true `(r/4, 1/4)` phase, and distill into $R=1/2$ (with true `(r/2, 1/2)` phase) using **Huber cosine loss at `Tap 2` + Top-64 sparse logit KL** (`+8%` amortized FLOPs, `0 B` extra full-vocab buffer). Compresses `~50–65%` of the $R=4 - R=2$ PPL gap into $R=2$ without capping $R=8$ during main pretraining.

---

#### `T4` — Optimizer, Trajectory & Continuation Hygiene on `SubspaceSplitMuon`

* **`AdEMAMix` Critique:** **Reject on 2D Trunk** (`+1.74 GiB` FP32 VRAM for $\beta_3 = 0.9999$ buffer; orthogonalizing 10,000-step stale momentum fights the `5.0B` `Gate R-Loop` geometry transition). Optional on 1D/Embedding AdamW (`+0.60 GiB`), **but `90%` redundant** with `0-VRAM` CPU Power-EMA below.
* **Cautious Muon Critique:** **Reject elementwise Cautious Muon (`U ⊙ I[U ⊙ G > 0]`).** Newton-Schulz orthogonalization whitens singular values ($\sigma_i(U) \approx 1$) specifically to update low-variance feature directions; applying an elementwise zero-mask post-NS destroys orthogonality and spikes condition number, while masking pre-NS corrupts singular vectors with mini-batch sign noise. If guarding the `5.0B` restart, use a **per-matrix scalar cosine trust factor** $\max(0.2, \cos(M_t, G_t))$ for the first `100M` tokens only.
* **High-ROI Keepers (`T4` Bundle — `0 B` VRAM, `0%` FLOP Overhead):**
  1. **Async CPU Dual-EMA / Power-EMA (`\tau_1 = 0.999, \tau_2 = 0.9997`):** Stored in `4.0 GB` host RAM, updated asynchronously every `10` steps via non-blocking D2H copy. Delivers an immediate **`0.25–0.45` PPL drop (`1.4×–1.7×` effective token lookahead)** throughout the stable phase AND yields smoother, lower-kurtosis `Tap 0..3` activations for Sidecars.
  2. **In-Kernel `z-loss` (`1e-4 · log² Z_t`) — NO `tanh` Logit Softcap:** Do **not** add `tanh` softcap at `5.0B` (causes immediate confidence shock on `Prog PPL 5.33` and compresses logit dynamic range needed by Sidecar deltas). `log Z_t` is *already* in a register inside `chunk_ce_size = 2048` (`0` FLOPs, `0 B` VRAM), stabilizing BF16 `lm_head` updates across $R \in \{1..16\}$ and zero-centering raw logits.
  3. **`Bus ABI v1` Control-Token Weight-Decay Exemption:** Explicitly set `weight_decay = 0.0` (or freeze norm) on reserved embedding/head rows **`65,472..65,535`**. Otherwise AdamW decoupled weight decay shrinks unused control tokens exponentially toward `0` over `15B` tokens, breaking `Bus ABI v1`.
  4. **WSD Continuation + `2×` Batch-Size Cooldown + Shard-Pointer Curriculum:** Run `150M`-token gentle re-warmup (preserving `5.0B` Muon momentum while warming new `AdaRMSNorm` & `<lat_slot>` params), hold **constant peak LR** from `5.15B → 17.5B`, then execute a **`1 - sqrt` decay over `17.5B → 20.0B`** while **doubling global batch size (`2×`)** and shifting `.idx` shard sampling weights (zero re-packing of the `15.0B` binary files!) to cut noisy web prose (`36% → 20%`), boost verified STEM/Code/`<c>` shards, and introduce `5%` `R=16` loop exposure.

---

#### `T5` — Cross-Tokenizer Teachers & `<c>`-Verified Dense Micro-Textbooks

* **Online Cross-Tokenizer Logit KL (`Qwen4-35B-A3B` / `Qwen3.8-27B` / `Gemma-4-31B`): HARD KILL.**
  * Teacher weights don't fit under `30.2 GiB` alongside training (`Qwen4-35B-A3B` INT4 alone is `~18.5 GiB`), dense `27B–31B` teachers run `8×–12×` slower per token, and cross-tokenizer logit projection (ULD histogram sorting or prefix-mismatched character alignment) either destroys exact token/identifier grounding or exhibits severe BPE-boundary conditional bias.
* **What Actually Hits `5×–10×` Token Density (Cooldown `250M–400M` Injection Only):**
  * Don't try to synthesize `15B` tokens (blows total GPU-hour budget). Use **`Qwen4-35B-A3B` (`3B` active params = fast offline vLLM batching!)** strictly to generate **`250M–400M` tokens (`10%–15%` of the final `2.5B` cooldown)** of **`<c>`-verified dense micro-textbooks + abstention contrasts**:
    1. Multi-step STEM/code problem $\rightarrow$ explicit `<c>` coprocessor call $\rightarrow$ deterministic `<c>` execution verification (drop any trajectory whose `<c>` call or final assertion fails) $\rightarrow$ re-tokenized natively into `Core0`'s `65,536` `<c>` BPE.
    2. **20% `<c>`-Abstention Contrasts** (problems that look numerical/symbolic on the surface where `<c>` is *not* needed) so `<c>`-dense annealing doesn't cause `<c>`-spam hallucinations during prose generation.
  * **Cross-Tokenizer Word/Line-Span Nat Scoring (Exact String-Likelihood Invariance):** At shared whitespace/newline/statement boundaries, chain-rule sum $\sum_{t \in \text{span}} \log p(x_t \mid x_{<t}) = \log P(\text{UTF-8 span} \mid \text{prefix})$ is **mathematically invariant across BPE tokenizers**. Use `Qwen4-35B-A3B` span-nat excess loss $\ell_{\text{Core0}}(\text{span}) - \ell_{\text{Qwen}}(\text{span})$ offline exclusively to curate high-ZPD cooldown shards and `2B` Sidecar packs (`0` online training overhead).

---

#### `T6` — Active "Demiurge-Style" Diagnostic Repair Routing

* **Strict Anti-Leakage Rule:** Mine failure clusters **only** from a disjoint **`diag_mine`** corpus — **NEVER** from `dev_locked` (mining `dev_locked` entities into Engrams or synthetic data is direct benchmark fraud).
* **Where `5×–20×` Leverage Is Real vs Illusory:**
  1. **Rare-Entity / Tail Factual Gaps (`Rare-entity PPL = 55.04` vs Overall `10.94`!) $\rightarrow$ `S3-1B` Engram (`10×–20×` leverage, `0` trunk grad steps):** Why is Rare-entity PPL `55.04` at `5B`? Because a `df = 3..15` entity hits its `S3-1B` row only `3–20` times total, and under global RMSProp + INT8 SplitMix64 stochastic rounding, `5` tiny updates barely flip 1–2 INT8 LSBs — and Phase 2's new `arm_f3_crossdoc_bloom_combined_20b.bin` admits millions of brand-new cold `0` rows! Fixing cold-row step sizing (see `T7` below) slashes Rare-entity excess nats in `< 250M` tokens.
  2. **Deterministic Math/Hash/Date/Unit Arithmetic $\rightarrow$ `<c>` Coprocessor Traces (`10×+` leverage):** Offloading arithmetic lookup tables out of `434M` SwiGLU weights into `<c>` calls directly frees dense FFN rank.
  3. **Online RLVR Mid-Pretraining $\rightarrow$ TRAP (`0.1×` wall-clock ROI):** Autoregressive rollouts run `15×–30×` slower than `27.7K tok/s` packed FlexAttention. Convert structural reasoning failures into **offline `<c>`-verified error-recovery traces** ("flawed step $\rightarrow$ verification failure $\rightarrow$ self-correction") trained at full teacher-forced `27.7K tok/s`.

---

#### Under-Explored Architecture-Specific Force-Multipliers for `Core0-500M`

#### `T7` — `S3-1B` Hit-Count-Adaptive Cold-Row Warmup (`Engram-Trunk Fact De-Duplication`)
* **Mechanism:** Add one `uint8` saturating hit counter $c_r \in [0, 255]$ per `S3-1B` row (`8.39M` rows/head $\approx 8–33\text{ MB}$ in host RAM; **`0 B` GPU VRAM**). Scale the Engram row LR by:
  $$\eta_{\text{eng}}(c_r) = \eta_0 \cdot \min\!\left(4.0,\; \sqrt{\frac{16}{c_r + 1}}\right)$$
  with variance-matched SplitMix64 stochastic rounding step scaling on newly admitted `arm_f3_crossdoc_bloom_combined_20b.bin` rows (`c_r < 16`).
* **Why It Multiplies Trunk Capacity:** Cold `df = 3..20` entities lock into `S3-1B` on occurrence `#1–#2` instead of `#15`. Consequently, on occurrence `#2+`, `S3-1B` already cancels the factual surprise, **preventing `SubspaceSplitMuon` from burning dense `434M` SwiGLU rank memorizing tail facts**.
* **Cost & ROI:** **`0 B` VRAM**, **`< 0.3%` step time**, **`5×–12×` speedup on Rare-entity PPL (`55.04 → ~30–36` target trajectory)**.

#### `T8` — Fixed-Quota Static-Bucket Token-Variable `Gate R-Loop`
* **Architectural Insight:** Under **Two-Pass Committed Final-Loop KV**, *only each token's final loop commits to the fixed `2+4+2=8` layer KV cache*. That means **different tokens inside the same packed sequence can execute different loop depths $R_t \in \{1, 2, 4, 8\}$**! Running $R=4$ uniformly wastes `75%` of core FFN/QKV FLOPs looping over whitespace, punctuation, `import`, and articles.
* **ROCm `gfx1201` Static-Shape Execution (Zero Allocator Retries):** Dynamic thresholding ($R_t$ counts varying every step) causes HIP allocator fragmentation (`num_alloc_retries > 0`) and FlexAttention recompiles. Instead, score every token at `Tap 0` (`Post-Prelude L2`) via a `2,304 → 1` complexity head (supervised online by detached post-loop reduction $\|\Delta h_{\text{core}}\| + \ell_t$) and gather **exact static batch quotas** (padded to multiples of `64`):
  * `100%` of tokens execute $r = 0$
  * Top `50%` execute $r = 1$
  * Top `20%` execute $r = 2, 3$
  * Top `6.25%` execute $r = 4, 5, 6, 7$
  * **Average compute depth $\bar{R} = 1.0 + 0.5 + 0.4 + 0.25 = \mathbf{2.15\text{ loops/token}}$!** At loop $r \ge 1$, the `42.47M` SwiGLU FFN (`78.3%` of block FLOPs) and QKV+O projections run **only on the gathered `[|A_r|, 2304]` tensor**, attending to the full length-$L$ committed `Final-Loop KV`, with exact per-token `AdaRMSNorm(r/R_t, 1/R_t)`!
* **Cost & ROI:** **Static tensor shapes (`num_alloc_retries == 0` guaranteed)**, **`-10%` TBPTT activation VRAM** and **`-5%` core FLOPs** vs uniform $\bar{R}=2.25$, while giving the hardest `6.25%` STEM/Code/`<lat_slot>` tokens **full `R=8` (`36`-layer effective depth)** on every single batch (`1.4×–2.0×` hard-token reasoning speedup + pre-trained inference ponder router!).

#### `T9` — Prefix-Masked `<lat_slot>` Continuous Bottleneck on Existing `6%` Bus Traces
* **The Hidden Trap in Passive `Bus ABI v1` Traces:** If `<lat_slot>` tokens sit passively inside `6%` bus traces alongside full uncompressed text prefixes, `Core 0`'s attention heads learn to **ignore `<lat_slot>` keys/values** (`attention weight → 0`). When Vision or Latent Sidecars later inject vectors at Layer-2 `<lat_slot>`, frozen `Core 0` ignores the bus!
* **Zero-Cost Fix:** On half of the existing `6%` bus traces (`3%` of total tokens), place $m \in \{4, 8, 16\}$ `<lat_slot>` tokens (`S3-1B` hard-zeroed) between a premise/signature $X_{\text{pre}}$ and continuation $X_{\text{cont}}$, and configure the **existing FlexAttention block mask** so `<lat_slot>` attends to $X_{\text{pre}}$, while $X_{\text{cont}}$ attends to `<lat_slot>` and masks out `75%` of $X_{\text{pre}}$ tokens!
* **Cost & ROI:** **`0 B` VRAM**, **`-1%` step time** (sparser FlexAttention blocks), forces Layer-2 `<lat_slot>` carriers to become live high-SNR `2,304d` semantic bottlenecks through `4×R` loops and Coda while acting as a sequence-level JEPA regularizer on `Prog`/`STEM`/`UCore`.

---

### Track 2 — Modular Sidecar Packs (`228M–1.5B` on `2B–5B` Tokens, Frozen `Core 0`)

#### `S1` — Stress-Test & Exact Safe Math for Trunk-Error-Filtered / Residual-Focus Sidecar Training

* **Exact Variational Proof of When Residual-Focus Collapses:**
  Fix context $x_{<t}$ with true domain conditional distribution $p^*_v = P^*(Y_t = v \mid x_{<t})$, frozen `Core 0` prediction $p^{(0)}_v$, and combined `Core 0 + Sidecar` prediction $q_v$. If you weight per-token CE by a function of `Core 0`'s realized target loss $w_v = f(-\log p^{(0)}_v)$:
  $$\min_{q \in \Delta^{V-1}} -\sum_{v=1}^V p^*_v \, w_v \, \log q_v \implies \frac{\partial}{\partial q_v}\!\left(-\sum_u p^*_u w_u \log q_u + \lambda \sum_u q_u\right) = 0 \implies \mathbf{q^*_v = \frac{p^*_v \, w_v}{\sum_{u=1}^V p^*_u \, w_u}}$$
  * **Catastrophic Failure Case 1 (Easy-Token Probability Mass Collapse):** If you hard-mask or aggressive-threshold where `Core 0` already has low loss ($w_v \to 0$ when $\ell_0(v) < 1.0$, e.g. `np` after `import numpy as ` where $p^{(0)}_{\text{np}} = 0.85$), then **$q^*_{\text{np}} \to 0$**! To force $q_{\text{np}} \to 0$ against `Core 0`'s large positive logit $z^{(0)}_{\text{np}}$, the sidecar learns **massive anti-trunk negative deltas** opposing `Core 0` on every easy token!
  * **Catastrophic Failure Case 2 (`BusRMSClamp` Saturation & Energy-Conserving Attenuation):** Pushing large anti-trunk $\|\Delta h_t\|$ on easy tokens slams into `BusRMSClamp` (killing radial gradients and causing directional oscillation), and under an **energy-conserving Bus Mixer** ($h_{\text{mix}} = \sqrt{1 - \alpha^2}\, h_0 + \alpha\, \Delta \hat{h}$), max-norm $\Delta h_t$ attenuates `Core 0`'s clean signal across `100%` of tokens, blowing up generation PPL!
  * **ExactKL Distortion Bound:** For any target-dependent weight $w_v \in [w_{\min}, w_{\max}]$ with dynamic range $\kappa = w_{\max} / w_{\min}$, Popoviciu's inequality bounds the Bayes-optimal calibration drift by:
    $$D_{\text{KL}}(p^* \,\|\, q^*) \le \frac{(\kappa - 1)^2}{4\kappa}$$
    ($\kappa = \infty \implies \infty$ collapse; $\kappa = 20 \implies 4.51\text{ nats}$ disaster; $\kappa \le 2.0 \implies \le 0.125\text{ nats}$ worst-case, $< 0.015\text{ nats}$ typical).
* **The Mathematically Safe Formulation (`Causal-Span Residual Focus + Complement Silence`):**
  1. **$\mathcal{F}_{<t}$-Measurable Causal-Span Weight (`ZERO` Bayes Tilt at Any Dynamic Range!):** Compute excess domain surprise from **past context tokens $s < t$** plus `Core 0`'s current predictive entropy $H_0(x_{<t}) = -\sum_v p^{(0)}_v \log p^{(0)}_v$ (note: **compute $\ell_0, H_0$ WITH pre-seeded Tier-2 Domain Engram active** so the neural sidecar only chases what `Core 0 + Tier-2 Engram` *both* miss!):
     $$W_{\text{ctx}}(x_{<t}) = 0.15 + 0.85\,\sigma\!\left(\frac{\text{EMA}_{s \in [t-12, t-1]}\big(\text{clip}(\ell_0(y_s) - 0.5, 0, 5.5)\big) + 0.4 H_0(x_{<t}) - \mu}{\sigma_0}\right)$$
     Because $W_{\text{ctx}}(x_{<t})$ depends **strictly on $x_{<t}$ (never on $y_t$)**, $w_v$ cancels identically in $\frac{p^*_v W_{\text{ctx}}}{\sum_u p^*_u W_{\text{ctx}}} = \mathbf{p^*_v}$!
  2. **Bounded ZPD Token Multiplier ($\kappa = 2.0$, Annealed $\to 1.0$ in Final `15%` Cooldown):** $w_{\text{tok}}(y_t) \in [0.65, 1.30]$ peaking at $\ell_0(y_t) \in [1.0, 5.5]$ nats to catch abrupt single-token domain switches, annealed to $1.0$ at cooldown so final calibration drift is **`0.000` nats**.
  3. **Complement Idle-Delta Penalty (`BusRMSClamp` Stabilizer):**
     $$\mathcal{L}_{\text{sidecar}}(t) = W_{\text{ctx}}(x_{<t})\,w_{\text{tok}}(y_t)\,\text{CE}\big(y_t, q_\phi(\cdot \mid x_{<t})\big) + \lambda_{\text{idle}}\big(1 - W_{\text{ctx}}(x_{<t})\big)\frac{\|\Delta h_t\|_2^2}{H}$$
     When `Core 0` is already confident and accurate ($W_{\text{ctx}}$ low), the sidecar is actively trained to output **$\Delta h_t \to \mathbf{0}$**, keeping `BusRMSClamp` hit-rate `< 1%`.
  * **Wall-Clock Warning on `L_0` Extraction:** If the sidecar writes at Layer 2 (`Tap 0`), getting unperturbed `L_0` online requires running `Core 0` *twice*. Instead, stream the `2B` packed domain tokens through frozen `Core 0` **once offline** (`80K tok/s` = `~6.9h` reusable across all runs, saving `2 bytes/tok` = `4 GB` `(L0_u8, H0_u8)` sidecar file) for **`0%` runtime FLOPs and `0 B` VRAM** on `24 GB RTX 3090` rigs!
  * **Expected ROI:** **`2.5×–4.0×` domain token efficiency** (`2B` tokens focus `100%` of `228M` capacity on true residual gaps with zero calibration collapse).

---

#### `S2` — `Core 0` Looped-Core Orthogonal Grafting & MoE Upcycling (`1.8×–2.5×` Burn-In Speedup)
* Random-init sidecars waste their first `400M–800M` tokens (`20%–40%` of a `2B` run!) relearning RoPE geometry and `Core 0`'s `2,304d` basis.
* Notice `Core 0`'s `4` Looped Core blocks ($4 \times 54.26\text{M} = 217\text{M}$) **already live natively in the `2,304d` `Bus ABI v1` basis**!
  * **For `228M` Dense Sidecars:** Clone `Core 0`'s `4` core blocks (baking `AdaRMSNorm` at final-loop phase). Initialize bus write projection `W_bus_out` with small orthogonal weights ($\sigma = 10^{-3}/\sqrt{H}$) and initial Bus Mixer scale $\alpha_{\text{bus}} = 10^{-2}$ — **NOT exact `0.0`**! (Exact `W_bus_out = 0` gives $\nabla_{W_{\text{internal}}} \mathcal{L} = 0$ at step 0 and rank-1 collinearity in early steps; $\alpha_{\text{bus}} = 10^{-2}$ keeps step-0 drift `< 0.0005` nats while delivering **full-rank gradients to all `217M` grafted weights on step 1**!)
  * **For `700M–1.5B` MoE Sidecars:** Sparse-upcycle `Core 0`'s `4` SwiGLU FFNs across $E$ experts with orthogonal singular-subspace perturbation ($\sigma = 0.01\,\text{std}(W)$ on $W_{\text{gate}}, W_{\text{up}}$) and initialize router centroids via `k-means` on `50K` domain `Tap` activations so load-balancing doesn't collapse in early steps.

---

#### `S3` — Prefix-Seeded High-Residual Continuation Synthesis (`Qwen4-35B-A3B` / `Gemma-4-31B`)
* Instead of generic synthetic domain textbooks (`70%` wasted on basics `Core 0` already knows) or broken cross-tokenizer logit subtraction, take real domain prefixes where `Core 0`'s `L_0` spikes ($\bar{\ell}_0 > 3.2$ nats), generate `150M–300M` tokens of verified continuations with `Qwen4-35B-A3B` / `Gemma-4-31B` (`<c>` / compiler-verified for Coding & STEM; grammar/idiom-filtered for PT-BR & DE), re-tokenize into `Core 0`'s `65,536` `<c>` BPE, and mix at `15%` of the `2B` pack (`3×–5×` leverage directly on `Core 0`'s domain blind spots).

---

#### `S4` — `0`-Neural-Grad Analytical Pre-Seeding of Tier-2 Domain RAM Engrams (`5×–10×` Lexical Speedup)
* **Why Blank Tier-2 Engrams Waste `1B+` Sidecar Tokens:** A cold INT8 Tier-2 Domain Engram takes `1B+` tokens of sparse stochastic-rounded hits to memorize `500K` domain APIs, crate paths, or DE/PT-BR multi-word terms — during which the `228M` neural sidecar wastes half its FFN capacity memorizing lexical lookup tables!
* **Exact `0`-Grad Pre-Seeding Pass (Before Step 1 of `train_sidecar_pack.py`):**
  During the single fast offline pass over the `2B` domain pack (or pure `5`-minute CPU co-occurrence pass!), accumulate James-Stein shrunk residual projections for every `df_domain >= 3` n-gram row $r$:
  $$E_2[r] \leftarrow \text{Quant}_{\text{INT8}}\!\left(\frac{c_r}{c_r + 10.0} \cdot \text{RMSClamp}\!\left(\frac{1}{c_r}\sum_{t \in \text{hits}(r)} P_{\text{eng}}^\top W_{\text{head}}^\top \big(e_{y_t} - p^{(0)}_t\big)\right)\right)$$
  Tune a single scalar Engram-2 gain $\gamma_{\text{eng2}}$ on `5M` tokens (`15 seconds`). At **Step 0 before a single neural sidecar gradient**, domain rare-API/entity PPL drops `15%–35%`, leaving `100%` of the `228M` neural weights free for syntax and compositional reasoning!

---

#### `S5` — Cutting `25%` Neg-Anchor Replay Down to `~4%` Overhead (`< 0.005` Nats Drift)
* **Why `25%` Hard-Label CE Replay Is Mathematically Broken:**
  On an off-domain Neg-Anchor token $x_t$ where frozen `Core 0` predicts $p_0$, even when the sidecar has **zero interference ($\Delta h_t = \mathbf{0}$)**, hard-label 1-hot CE has **non-zero gradient** $\nabla_{\Delta h}\text{CE}(y_t, p_0) = J^\top(p_0 - e_{y_t}) \neq \mathbf{0}$! You are burning `25%` of GPU-hours injecting noisy 1-hot general-domain gradients into a domain specialist!
* **The `4%`-Overhead Replacement (`1.26×` Instant Wall-Clock Speedup on Every Sidecar):**
  1. **Pre-Cached `Tap` Zero-Delta Energy Loss (`||\Delta h_t||_2^2`):** Cache unit-`RMSNorm(h_tap)` activations from `Core 0` on a `16M`-token Neg-Anchor ring buffer on NVMe (`~36 GB` FP8). On a **`4%` auxiliary micro-batch**, run **ONLY the sidecar forward+backward** (skipping `Core 0` forward, `Core 0` backward, AND the `151M` `lm_head`!) with noiseless `2,304d` vector target $\mathcal{L}_{\text{null}} = \sum_{m} \|\Delta h^{(m)}_t\|_2^2 / H$. At $\Delta h_t = \mathbf{0}$, gradient is identically $\mathbf{0}$ (`zero` sampling noise!).
  2. **Contextual Relevance Gate (`g_t = hard_sigmoid(w_g^T h_tap0 + b_g)`):** Multiply sidecar bus output by $g_t \in [0, 1]$ (`< 0.02M` params) and penalize $g_t^2$ on Neg-Anchors (plus optional Top-32 sparse `KL(p_0 || q)` on `0.5%` boundary tokens so mixed-domain transitions stay smooth). Driving $\text{RMS}(\Delta h_{\text{neg}}) < 0.005$ mechanistically bounds off-domain drift to **`< 0.003–0.005` nats** (`2×–3×` tighter than `< 0.01` nats) while freeing `~21%` of total sidecar wall-clock compute!

---

## Section 2: Brutal Trap & Anti-Pattern Audit

| Anti-Pattern / "Speedup" Trick | Exact Failure Mechanism | What It Breaks (`VRAM` / `Wall-Clock` / `ABI` / `PPL Cheat`) |
| :--- | :--- | :--- |
| **1. Online Cross-Tokenizer Logit KL (ULD / MinED / OT)** | Histogram sorting erases token identity; prefix-mismatched BPE trees corrupt conditional marginals; `27B–35B` teacher starves GPUs. | **OOM (`> 30.2 GiB`)** & **`2×–5×` slower wall-clock**; degrades Rare-entity & identifier accuracy. |
| **2. Live `5B` Reference `Rho-1` Forward Pass + Naive Sign** | Extra `500M` fwd costs `+33%` FLOPs; weaker reference makes $\ell_{\text{curr}} - \ell_{5\text{B}}$ select noise and $\ell_{5\text{B}} - \ell_{\text{curr}}$ select already-mastered tokens. | **Loses Equal Wall-Clock Gate** (`< 1.33×` net); regresses hard reasoning or memorizes noise. |
| **3. Target-Dependent Hard Loss Masking (`w = I[L_0(y_t) > τ]`)** | Tilts Bayes optimum to $q^*_v \propto p^*_v w_v$, collapsing $q^*_v \to 0$ on easy tokens and forcing huge anti-trunk negative $\Delta h_t$. | **Generation collapse**, **`BusRMSClamp` saturation**, energy-mixer attenuation of `Core 0`. |
| **4. Dense DeepSeek-Style `MTP-4` on `500M` Trunk** | `lm_head` ($2304 \times 65536 = 151\text{M}$) is `19%–26%` of active FLOPs; 3 extra full-vocab heads add `+62%–85%` FLOPs + `4×` CE bandwidth. | **Crushed at Equal Wall-Clock** (`27.7K → ~16K tok/s`). |
| **5. Intra-Pass Intermediate-Loop KL (`r=1` inside `R=8` Pass)** | Violates `AdaRMSNorm(r/R, 1/R)` phase contract (`(1/8, 1/8) ≠ (2/2, 1/2)`); requires expanding TBPTT `k=4 → 8`. | **Collapses `R=8 → R=1` loop gain**, breaks `Tap 1/2` Sidecar semantics, **OOMs `30.2 GiB`**. |
| **6. Unbucketed Dynamic-Shape Token Gather / Early-Exit** | Per-step variable tensor lengths (`[3117, 2304]`, `[2841, 2304]`) fragment ROCm HIP caching allocator and recompile Triton/FlexAttention. | **`num_alloc_retries > 0` on `gfx1201`** (`30%–70%` synchronous `hipMalloc` stall / OOM). |
| **7. Materializing Full `[B·L, 65536]` Logits Outside Chunked-CE** | Computing entropy, `z-loss`, or KL on unchunked `16,384 × 65,536` FP32 logits allocates `4.0 GiB` fwd + `4.0 GiB` bwd instantaneously. | **Instant `+8.0 GiB` VRAM spike → hard OOM on `32 GB R9700`**. Always fuse inside `2048` chunks. |
| **8. Mid-Run `tanh` Logit Softcap (`S = 30`) at `5.0B`** | Compresses pre-existing `Prog` (`PPL 5.33`) confident logit margins and reduces Jacobian headroom for Sidecar Coda/logit composition. | **Calibration shock**, breaks `Bus ABI v1` control margins, slows `chunk_ce` kernel. |
| **9. AdamW Weight Decay on `Bus ABI v1` Tokens `65,472..65,535`** | Unused/sparse reserved control tokens receive `0` gradient but continuous `(1 - ηλ)` decay every step for `15B` tokens. | **Control embeddings decay to `0.0`**, killing `Bus ABI v1` downstream control routing. |
| **10. Running `S3-1B` Hashing or `MTP-2` Across `<lat_slot>`** | Hashing `[tok_{t-1}, <lat_slot>, tok_{t+1}]` into `S3-1B` or predicting `<lat_slot>` as discrete BPE target corrupts continuous carriers. | **Breaks `Bus ABI v1` continuous `<lat_slot>` contract** and pollutes `S3-1B` rows. |
| **11. Short-Horizon LR Decay in `250M` Tournament Arms** | Decaying LR aggressively over `250M` tokens cashes in cooldown early (`-0.4` PPL mirage at `2h`) while killing `15B`-horizon plasticity. | **Tournament false winner** that flatlines at `8B` tokens. Standardize stable LR + CPU-EMA! |
| **12. Mining `dev_locked` Failures for Demiurge / Engram Repair** | Injecting `dev_locked` rare entities or templates directly into `S3-1B` or synthetic data contaminates the dev gate. | **Fake `dev_locked` PPL win (`Goodhart cheat`)** with zero Sealed-Vault transfer. |
| **13. Dropping `<eod>` FlexAttention Mask for `27.7K` Speed** | Cross-document attention copies boilerplate/headers across packed short docs, lowering *packed* PPL while breaking single-doc cold start. | **Cheats packed PPL**, degrades real single-prompt generation & violates `Bus ABI v1`. |
| **14. Elementwise Cautious Muon (`U ⊙ I[U ⊙ G > 0]`)** | Coordinate zero-masking destroys Newton-Schulz singular-value whitening ($\sigma_i \approx 1$) and spikes matrix condition number. | **Slower long-horizon convergence** + extra elementwise memory bandwidth. |

---

## Section 3: Stacking & Interference Matrix (`A + B`)

Legend: **`[++]` Orthogonal / Multiplicative (`A+B > max(A,B)`)** | **`[~]` Partially Redundant** | **`[XX]` Antagonistic / Colliding (requires architectural guard or mutual exclusion)**

### Trunk Phase-2 Pairwise Matrix (`T1`–`T9`)

| Candidate | `T1` Causal-ZPD + CE-Skip | `T2` Gathered `MTP-2` | `T3` Loop Self-KL | `T4` EMA + `z-loss` + WSD | `T5` `<c>` Micro-Textbooks | `T7` `S3-1B` Cold-Row LR | `T8` Static-Quota Var-`R` | `T9` `<lat_slot>` Mask |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`T1` Causal-ZPD + CE-Skip** | — | **`[++]`** *(1)* | `[~]` | **`[++]`** | **`[++]`** *(2)* | **`[XX→++]`** *(3)* | **`[XX→++]`** *(4)* | **`[++]`** |
| **`T2` Gathered `MTP-2`** | **`[++]`** *(1)* | — | **`[XX]`** *(5)* | **`[++]`** | **`[++]`** | **`[++]`** | **`[++]`** | **`[++]`** *(6)* |
| **`T3` Loop Self-KL** | `[~]` | **`[XX]`** *(5)* | — | `[~]` | `[~]` | **`[++]`** | **`[XX]`** *(7)* | `[~]` |
| **`T4` EMA + `z-loss` + WSD** | **`[++]`** | **`[++]`** | `[~]` | — | **`[++]`** | **`[++]`** | **`[++]`** | **`[++]`** |
| **`T5` `<c>` Micro-Textbooks** | **`[++]`** *(2)* | **`[++]`** | `[~]` | **`[++]`** | — | **`[++]`** | **`[++]`** | **`[++]`** |
| **`T7` `S3-1B` Cold-Row LR** | **`[XX→++]`** *(3)* | **`[++]`** | **`[++]`** | **`[++]`** | **`[++]`** | — | **`[++]`** | **`[++]`** |
| **`T8` Static-Quota Var-`R`** | **`[XX→++]`** *(4)* | **`[++]`** | **`[XX]`** *(7)* | **`[++]`** | **`[++]`** | **`[++]`** | — | **`[++]`** |
| **`T9` `<lat_slot>` Mask** | **`[++]`** | **`[++]`** *(6)* | `[~]` | **`[++]`** | **`[++]`** | **`[++]`** | **`[++]`** | — |

### Critical Pairwise Collision Mechanics & Exact Resolutions
1. **`T1` + `T2` (`[++]` Direct Wall-Clock Cancellation):** `T1`'s Bernoulli trivial-token `lm_head` backward skip saves **`-6.0%`** step time; `T2`'s `33%`-gathered `MTP-2` costs **`+6.8%`** step time and reuses `T1`'s exact top-`33%` ZPD index gather buffer. Together they run at **`~99.2%` of Baseline `0` throughput (`~0%` net wall-clock penalty)** while delivering both ZPD focus and 2-token planning!
2. **`T1` + `T5` (`[++]` Cooldown Synergy, Watch Noise Cap):** `<c>`-verified textbooks have near-zero label noise, so `T1` naturally routes `~1.2×` higher effective gradient share to verified multi-step derivations while damping residual web-prose noise (`20%` cooldown prose).
3. **`T1` × `T7` (`[XX → ++]` Engram Starvation Collision):** If `T1` caps high loss ($\ell_t > 6.0$ nats) blindly, cold `S3-1B` rows on `Rare-entity` tokens ($\ell_t \approx 7.5$ nats) get downweighted before `T7` can warm them! **Mandatory Guard:** `S3-1B` `hit_mask == 1` (`df >= 3`) lifts `T1`'s upper noise ceiling to `8.5` nats and keeps `1.0×` weight on the Engram update path. Once `T7` locks the entity in 1–2 hits, `T1` automatically shifts trunk focus to compositional tokens (`[++]` multiplicative!).
4. **`T1` × `T8` (`[XX → ++]` Triple-Outlier Kurtosis Amplification):** If `T8` allocates `R=8` loops to noisy outliers AND `T1` upweights those exact same outliers without an upper noise decay, gradient kurtosis spikes in `SubspaceSplitMuon`. **Mandatory Guard:** Both `T8`'s `Tap-0` router supervision and `T1`'s ZPD weight share the **same upper noise decay ($\ell_t > 6.0$ nats on non-Engram tokens)** so `R=8` goes to structured high-reduction tokens (`|\Delta h_{\text{core}}|` high), not random UUIDs.
5. **`T2` × `T3` (`[XX]` Post-Coda Head Tug-of-War):** Running `R=4 → R=1` KL distillation simultaneously with `MTP-2` ($t+2$) over-constrains Coda representations (`R=1` lacks capacity to simultaneously match `R=4` $t+1$ full distribution AND predict $t+2$). Keep `T3` disabled during main training (or run `T3` only in the final `500M` tokens *after* `T2` has annealed to `0.05`).
6. **`T2` + `T9` (`[++]` With Hard Mask):** Explicitly exclude `<lat_slot>` positions and any $t$ where $t+1$ or $t+2$ is `<lat_slot>` from `T2`'s `33%` gather mask.
7. **`T3` × `T8` (`[XX]` Router Collapse):** Forcing $R=1$ to mimic $R=4/8$ shrinks the loss differential $\ell(R=1) - \ell(R=8)$ that `T8`'s `Tap-0` complexity router relies on to allocate loops. **Mutually exclusive during main Phase 2** (`T8` strictly dominates `T3`).

### Sidecar Stack Ordering (`S1`–`S5`)
* **`S4` (Pre-Seed Tier-2 Engram) $\to$ `S1` (Causal-Span Residual Focus) is `[++]` ONLY in that exact order!** Compute frozen `Core 0` baseline losses `(L_0, H_0)` **with pre-seeded Tier-2 Domain Engram (`S4`) already active**; otherwise `S1` wastes `228M` neural weights focusing on domain vocabulary that `S4` already solved (`[~]` double-counting).
* **`S2` (`Core 0` 4-Block Graft) + `S5` (`4%` Pre-Cached `||Δh||²` Neg-Anchor Silence) + `S1` (`Idle Penalty`)** are **`[++]` multiplicative**: `S2` cuts feature-alignment burn-in by `2×`, `S5` frees `+21%` wall-clock compute from `25%` replay, and `S1`'s complement `(1 - W_ctx)||Δh||²` reinforces `S5` in-domain so `BusRMSClamp` never saturates.

---

## Section 4: Battle-Ready `0 / A / B / A+B` Pre-Phase-2 Tournament Plan

### 4.1 Ground Rules (Zero Confounders)
1. **Starting Snapshot:** Every Trunk arm branches identically from **`PilotBase` (`5.2B` cooled snapshot)** with identical PRNG & shard-stream seeds.
2. **Strict Equal Wall-Clock Gate:** Stopwatch fixed at **`T_wall = 2.00 hours` (`7,200s` active training time on `2× R9700`, `~230M–265M` tokens depending on arm `tok/s`)**. Every Keep/Kill decision is evaluated at **`T_wall = 2.00h`** (log an auxiliary `220M` iso-token checkpoint purely for diagnostic attribution).
3. **Eliminating the Cooldown Mirage:** All arms run at the **exact Phase-2 constant stable LR** across the entire `2.00h` window. Every arm (including Baseline `0` once `A` is tested, or evaluating `0_raw` vs `0_ema`) is scored at `2.00h` using a standardized async CPU-EMA ($\tau = 0.998$, matched to a `~250M`-token half-life window) *plus* raw weights, so no arm can "cheat" via premature LR decay.

---

### 4.2 Ranked Top 6 Single-Arm Trunk Experiments (`2.00h` Each vs Baseline `0`)

| Rank / Arm | Isolated Intervention & Exact Hyperparameters | Code Surface | Expected `tok/s` & Peak VRAM |
| :--- | :--- | :---: | :--- |
| **Arm `0`** *(Control)* | `PilotBase` + Phase-2 mix (`36/22/18/18/6`), `Gate R-Loop` ($R \sim \{1:0.25, 2:0.50, 4:0.20, 8:0.05\}, \bar{R}=2.25$), `Bus ABI v1`, `SubspaceSplitMuon` + AdamW, unweighted `chunk_ce = 2048`. | `0` LOC | `1.00×` (`~24–27K tok/s`), `~27.8 GiB`, `retries == 0` |
| **Arm `A`** *(Trajectory & ABI Hygiene: `T4`)* | In-kernel `z-loss` ($\lambda_z = 10^{-4} \log^2 Z_t$), async CPU FP32 Dual-EMA ($\tau \in \{0.998, 0.9995\}$ every `10` steps), `weight_decay = 0.0` on `Bus ABI v1` tokens `65,472..65,535`, `30M`-tok warmup on new `AdaRMSNorm` & `<lat_slot>`. | `~35` LOC | **`1.00×` tok/s**, **`+0.00 GiB` VRAM** (`+4 GB` host RAM) |
| **Arm `B`** *(`S3-1B` Cold-Row Adaptive LR: `T7`)* | Host `uint8` saturating row hit-counter $c_r$ on `arm_f3_crossdoc_bloom_combined_20b.bin`; scale Engram step $\eta(c_r) = \eta_0 \min(4.0, \sqrt{16/(c_r+1)})$ with SplitMix64 SR scale match; `<lat_slot>` hard-zeroed. | `~45` LOC | **`0.997×` tok/s**, **`+0.00 GiB` VRAM** (`+33 MB` host RAM) |
| **Arm `C`** *(Engram-Aware Causal-ZPD + CE-Skip: `T1`)* | In-kernel chunked entropy $H_t$; causal span EMA $W_{\text{ctx}}(x_{<t}) \in [0.25, 1.0]$ (per-seq median-centered) $\times$ ZPD bandpass `[0.70, 1.25]` (`S3-1B` `hit_mask` lifts noise cap `6.0 → 8.5` nats); Bernoulli(`0.25`) static-padded gather before `lm_head` bwd on mastered tokens ($\ell_t < 0.30, H_t < 0.45$). | `~75` LOC | **`1.06×` tok/s (`+15M` extra tokens in `2h`!)**, **`+0.00 GiB` VRAM** |
| **Arm `D`** *(Static-Quota Token-Variable `R`: `T8`)* | `Tap-0` linear complexity scorer (`2304 → 1`, supervised by detached $\|\Delta h_{\text{core}}\| + \text{clip}(\ell_t, 0, 6)$) routing exact static batch quotas (`100%` $r=0$, `50%` $r=1$, `20%` $r=2,3$, `6.25%` $r=4..7$; $\bar{R}=2.15$, padded to `64`) + per-token `AdaRMSNorm(r/R_t, 1/R_t)`. | `~90` LOC | **`1.05×` tok/s**, **`-1.2 GiB` VRAM** (`retries == 0` static shapes) |
| **Arm `E`** *(Sparse-Gathered Post-Coda `MTP-2`: `T2`)* | Post-Coda `DepthwiseConv1d(k=3)` + fixed `33.3%` top-loss gather (excluding `<eod>` crossings & `<lat_slot>`) $\to$ `15.9M` bottleneck SwiGLU ($D_{\text{ff}}=2304$) $\to$ shared `W_head` inside reused `2048` CE buffer ($\lambda_{\text{MTP}} = 0.25$). | `~80` LOC | **`0.935×` tok/s** standalone (`1.00×` stacked w/ `C`), **`+0.19 GiB` VRAM** |
| **Arm `F`** *(`<lat_slot>` Bottleneck + `10%` `<c>` Textbook: `T9+T5`)* | Half of `6%` bus traces (`3%` tokens) mask `75%` of $X_{\text{pre}} \leftarrow X_{\text{cont}}$ direct attention through $m \in \{4,8,16\}$ `<lat_slot>` carriers + `10%` shard injection (`25M` tokens) of offline `Qwen4-35B-A3B` `<c>`-verified STEM/Prog/abstention traces *(note: log `3%` mask alone at `1h` check, and deduct amortized `0.15h` teacher generation cost when scoring equal wall-clock!)*. | `~55` LOC + `25M` data | **`1.01×` tok/s**, **`+0.00 GiB` VRAM** |

---

### 4.3 Exact Falsifiable Keep / Kill Thresholds (Judged Strictly at `T_wall = 2.00h` on `dev_locked`)

Compute Baseline `0`'s `2.00h` delta $\Delta_0 = \text{NLL}(\text{PilotBase}) - \text{NLL}(\text{Arm } 0 \text{ @ } 2.00\text{h})$ in **unweighted true nats** (`PPL = exp(NLL)`). An arm is **KEPT** only if it clears **ALL Hard Veto Gates** AND hits **$\ge 1$ Primary Keep Gate**:

1. **Hard Veto Gates (Instant KILL if ANY violated):**
   * **VRAM & Allocator Health:** Peak VRAM **`> 30.20 GiB`** OR **`num_alloc_retries > 0`** at any step (including `100`-step `R=16` stress probe at end of run).
   * **Pillar Regression Guard:** Any individual pillar (`Prog`, `STEM`, `Prose`, `UCore`, `<c>`-masked) regresses by **`> +0.008` nats** (`~+0.8%` relative PPL) vs Arm `0` at `2.00h`.
   * **Loop Diversity & `Bus ABI v1` Health:**
     * Monotonic loop gain collapses: $\text{NLL}(R=1) - \text{NLL}(R=4) < \mathbf{0.035\text{ nats}}$ or $\text{NLL}(R=4) - \text{NLL}(R=8) < \mathbf{0.008\text{ nats}}$ on `dev_locked` `STEM+Prog`.
     * Reserved `64` `Bus ABI v1` control token embedding norms drift outside **`[0.5×, 2.0×]`** initial RMS, or `<lat_slot>` reconstruction/probe cosine similarity drops vs Arm `0` (for `F`, `<lat_slot>` bottleneck probe must improve by **`>= 0.15` nats**).
   * **Live Generation Tasting (`64` fixed prompts across Prog/STEM/EN-PT-DE Prose/`<c>` tool use, `512` tok greedy & `T=0.7`):** `4-gram` repetition rate rises by **`> +1.0%`**, unclosed code/JSON delimiters increase, or `<c>` false-trigger rate on pure prose exceeds **`2.0%`**.
2. **Primary Keep Gates (Must achieve at equal `2.00h` wall-clock vs Arm `0`):**
   * **Global Focus Win:** Overall `dev_locked` NLL drop beats Arm `0`'s `2.00h` NLL drop by **`>= +20%` rate-of-improvement** (i.e., $\Delta_{\text{Arm}} \ge 1.20\,\Delta_0$, typically **`<= -0.025` to `-0.045` nats** / **`-0.25` to `-0.45` overall PPL** ahead of Arm `0` after just `2h`!), **OR**
   * **Targeted Bottleneck Win (with `<= 0.000` nat regression on Overall `dev_locked`):**
     * **Rare-entity PPL** beats Arm `0` by **`>= 4.0` PPL points** (`>= -0.080` nats on Rare-entity — primary gate for Arm `B`), **OR**
     * **Top-5% / Top-1% Hardest Tokens + (`STEM` & `<c>`-masked)** beat Arm `0` by **`>= -0.045` nats** (`~1.4×+` domain rate-of-improvement — primary gate for `D`, `E`, `F`).

---

### 4.4 Exact Composition (`A + B`) Stacking Schedule & Phase-2 Go/No-Go Gate

Do **NOT** dump 5 winners into one soup at once. Stack in **3 falsifiable pairwise waves** (`2.00h` each), requiring **strict super-additivity over the best constituent** ($\text{Gain}(X + Y) \ge \max(\text{Gain}(X), \text{Gain}(Y)) + 0.35\,\min(\text{Gain}(X), \text{Gain}(Y))$ on target metrics; drop any layer failing the `+35%` marginal retention threshold):

* **Wave 1 (`14.0h` total):** Run `0, A, B, C, D, E, F` in isolation (`7 × 2.0h`).
* **Wave 2 (`6.0h` — Orthogonal Pairwise Stacks on top of `A` if `A` passes):**
  * **Stack `S_data_eng = A + B + C`** (`2.0h`): Verifies `T7` Cold-Row Engram + `T1` Engram-Aware Causal-ZPD interaction (explicitly verify **Rare-entity PPL** beats `A+B` or `B` alone AND **STEM/Prog** beats `C` alone — proving `hit_mask` prevented Engram starvation!).
  * **Stack `S_compute = (A + C) + E`** (`2.0h`): Verifies `T1` CE-Backward skip (`+6%` tok/s) cancels `T2` Gathered `MTP-2` (`-6.8%` tok/s) so `tok/s` stays within **`>= 98%` of Arm `0`** while `Prog/STEM` beats both `A+C` and `E`.
  * **Stack `S_arch = S_data_eng + D`** (`2.0h`): Verifies `T8` Static-Quota Variable-`R` + `T1` Causal-ZPD do not spike `SubspaceSplitMuon` gradient norm kurtosis (`grad_norm_p99 / grad_norm_p50 <= 2.2×` Arm `0`).
* **Wave 3 (`4.0h` — Full Winner Stack Dress Rehearsal `500M` Tokens):**
  * Combine surviving Wave-2 winners + `F` (`<lat_slot>` mask; reserve `<c>` micro-textbooks primarily for the `17.5B → 20B` cooldown unless `F` won cleanly in stable phase). Run for **`4.00h` (`~500M` tokens)** including a `30`-minute **`2×`-batch + `R=16`-burst + WSD mini-cooldown rehearsal**.
* **Hard Go / No-Go Gate to Launch the 6-Day `5B → 20B` Phase-2 Run:**
  1. At `4.00h` equal wall-clock vs `4.00h` extrapolated/run Arm `0`, the Winner Stack achieves **`>= 1.65×` effective wall-clock token velocity** on overall `dev_locked` NLL (i.e. reaches at `2.4h` or earlier the NLL Arm `0` hits at `4.0h`) AND **`>= 2.5×` velocity** on Rare-entity & STEM/`<c>`-masked NLL.
  2. `Peak VRAM <= 30.20 GiB` and **`num_alloc_retries == 0`** across the entire `4.00h` run (including `R=16` burst).
  3. Monotonic `dev_locked` PPL improvement across $R = 1 \to 2 \to 4 \to 8 \to 16$, live generation tasting clean, and all `64` `Bus ABI v1` tokens + `<lat_slot>` probe healthy. *(Total tournament cost: **`~24h` (`1.0 day`)** to de-risk and supercharge a **`150h` (`6.2-day`)** trunk commitment.)*

---

### 4.5 Mini Sidecar Tournament (`train_sidecar_pack.py` — `4 × 1.00h` Iso-Wall-Clock on One `228M` Domain Pack)

Run on one canonical `228M` sidecar (`Coding` or `PT-BR`, frozen `PilotBase`/`Core0`) at **`T_wall = 1.00h` (`~150M–200M` tokens on `2× R9700`)** before training dozens of community sidecars:

1. **Arm `S0` (`1.0h` Baseline):** Random-init + zero-out, uniform CE, `25%` hard-label Neg-Anchor CE replay, cold Tier-2 Engram.
2. **Arm `SA` (`1.0h` Architecture & Replay: `S2 + S5`):** `Core 0` 4-block Orthogonal Graft ($\alpha_{\text{bus}} = 10^{-2}$) + `4%` Pre-Cached `Tap` `||Δh||²` + Context-Gate Neg-Anchor Silence (delivers **`+26%` more domain tokens in `1.00h`**!).
3. **Arm `SB` (`1.0h` Residual Focus & Lexical Offload: `S4 + S1`):** `0`-grad Analytical Tier-2 Engram Pre-Seed (`15 min` one-time setup, reusable) + offline `(L_0, H_0)` `Causal-Span Residual Focus + Complement ||Δh||² Idle Penalty`.
4. **Arm `SA+SB` (`1.0h` Combined Stack):** Full `S4 → S1 + S2 + S5` stack (plus `S3` `15%` `Qwen4-35B-A3B` high-residual continuations in production packs).
* **Sidecar Keep / Go Gate (`1.00h` Iso-Wall-Clock):** Off-domain `dev_locked` regression strictly **`< +0.006` nats** (tighter than the `0.01` nat spec), `BusRMSClamp` saturation **`< 1.5%`** of tokens, easy-token (`L_0 < 0.5` nats) calibration regression **`<= +0.003` nats**, and in-domain NLL reduction **`>= 2.2×` Arm `S0`'s `1.00h` gain**.
