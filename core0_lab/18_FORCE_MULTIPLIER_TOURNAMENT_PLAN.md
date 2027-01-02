# Pre-Phase-2 Training Force-Multiplier Tournament Plan (`Core0-500M` & Modular Sidecars)

*Synthesis of two independent, clean-context adversarial brainstorms (CPU-only, zero GPU touch, identical ground-truth brief):*
- **Reviewer 1 — Gemini Carbon High:** [18_CARBON_FORCE_MULTIPLIER_BRAINSTORM.md](18_CARBON_FORCE_MULTIPLIER_BRAINSTORM.md) (`6,986` words, exit `0`)
- **Reviewer 2 — Amazon Ergo 1.0:** [18_ERGO_FORCE_MULTIPLIER_BRAINSTORM.md](18_ERGO_FORCE_MULTIPLIER_BRAINSTORM.md) (`6,952` words, exit `0`)

---

## 1. Executive Reality Check & Hardware Arithmetic

Both reviewers independently converged on the single most important discipline rule before touching a GPU: **separate honest global LM ceilings from routed bottleneck multipliers, and enforce strict equal wall-clock accounting.**

### 1.1 Honest Multiplier Ceilings (Zero Hype)
| Scope | Amazon Ergo 1.0 Prior | Gemini Carbon High Prior | Practical Planning Envelope |
| :--- | :--- | :--- | :--- |
| **Global `dev_locked` overall PPL (all-in wall-clock)** | **`1.1×–1.3×`** | **`1.7×–3.2×`** *(if orthogonal wins stack)* | Expect **`1.3×–2.2×`** real wall-clock leverage; never extrapolate `3×` from a `2h` slope without direct `2–3×` token verification. |
| **Hardest tokens / Weak pillars (`STEM`, `Prog`, Top-5%)** | **`1.3×–2.0×`** | **`1.4×–2.5×`** | Genuine **`1.5×–2.5×`** wall-clock win via routing compute + gradient density away from mastered boilerplate. |
| **Routed bottlenecks (`Rare-entity 55.04`, `<c>` offload, Sidecar residuals)** | **`5×–20×`** *(narrow verified skills / system)* | **`5×–20×`** *(Engram cold-row, Tier-2 pre-seed, `<c>` offload)* | **`5×–20×`** is physically real **only** when routing capacity out of dense weights into RAM Engrams, `<c>`, or sparse residual gaps. |

### 1.2 Exact Hardware & `lm_head` Arithmetic Caught by Both Reviewers
1. **Strict Iso-Time (`2.00h`), Not "250M ≈ 2h":**
   - At `27.7K tok/s`, `250M` tokens take **`2.51 hours`** (strict `2.00h` = `199M` tokens; at `14K–27K` masked `<eod>`, `2.00h` = `101M–199M` tokens).
   - Phase 2 (`15.0B` tokens) takes **`6.27 days`** at `27.7K tok/s`, **`8.68 days`** at `20K`, and **`12.4 days`** at `14K`.
   - Every candidate MUST be judged by **all-in wall-clock efficiency** (including offline scoring, synthetic generation, and Engram pre-seeding):
     $$W = \frac{S_{\text{tok}} \cdot N_c / r_0}{N_c / r_c + T_{\text{prep}}}$$
2. **The `151M`-Param `lm_head` Wall (`H = 2,304, V = 65,536`):**
   - $W_{\text{head}}$ is `151.0M` active params = **`0.302 GFLOP/tok` fwd**, **`0.906 GFLOP/tok` fwd+bwd**, and `256–512 MiB` logits per `2048` chunk.
   - At $R = 1$ (`434.1M` active trunk blocks), `lm_head` is **`25.8%`** of all linear FLOPs (`18.8%` at $R = 2$).
   - **Consequences:** (a) Post-logit loss masking saves **`0%`** compute; only **gathering hidden states BEFORE `lm_head`** saves FLOPs. (b) Sharing `W_head` in `MTP` saves *parameters*, NOT *softmax FLOPs*. (c) Materializing full `[B·L, 65536]` logits outside `chunk_ce = 2048` spikes `+4–8 GiB` VRAM and violates `<= 30.2 GiB` / `num_alloc_retries == 0` on `gfx1201`.

---

## 2. Consensus vs. Productive Disagreements (Carbon High vs. Amazon Ergo 1.0)

### 2.1 High-Confidence Consensus (Both Reviewers Agree Independently)
1. **Free/Near-Free Continuation & Trajectory Hygiene:** Async EMA (Carbon: `0 B` VRAM CPU FP32 Dual-EMA; Ergo: time-based `25M`-tok half-life EMA), in-kernel `z-loss` (`1e-4 · log² Z_t`), `weight_decay = 0.0` on the `64` reserved `Bus ABI v1` tokens (`65,472..65,535`), and pillar-preserving WSD cooldown / quality annealing. **Zero premature LR decay inside `2.00h` tournament arms.**
2. **Difficulty-Aware Loop Compute Allocation:** Uniform $R$ wastes `75%` of core FFN FLOPs looping over whitespace and boilerplate. Routing deep loops ($R=4/8/16$) to genuinely hard tokens/sequences with **static tensor shapes** (`num_alloc_retries == 0`) is a top Track-1 lever.
3. **Pre-Head Sparse Gather Is the Only Real Token-Skipping Speedup:** Post-logit masking cannot skip attention/trunk backward; only pre-`lm_head` gathering attacks the `151M` vocabulary projection.
4. **Offline `<c>`-Verified Sequence Distillation Beats Online Cross-Tokenizer KL:** Never do online cross-tokenizer KL with `Qwen4-35B-A3B` / `Gemma-4-31B`. Generate verified `<c>` traces + abstention contrasts offline (`Qwen4-35B-A3B` = `3B` active = fast vLLM batching), validate full trace + execution + UTF-8/ABI round-trip, retokenize natively into `Core0`'s `65,536` `<c>` BPE, and inject `5%–15%` in cooldown / high-residual sidecar packs.
5. **Safe Sidecar Residual-Focus Requires Noise Guards, Floor/Causal Weighting & Exact Deployment `BusRMSClamp`:** Naive high-loss weighting collapses easy-token probability mass and saturates `BusRMSClamp`. Always recompute residual focus **after** Tier-2 Engram pre-seeding, include easy-token protection + anchor regularization, and train through the exact deployment Bus Mixer/clamp.
6. **Slash `25%` Neg-Anchor Replay to `~4%–5%` via Zero-Delta (`||Δh||²`) + Full-Vocab KL Anchors:** Cutting replay from `25% → 4%–5%` frees a verified **`~1.26×` wall-clock speedup** across *every* future sidecar while tightening off-domain drift to **`<= 0.005` nats worst-suite** (tested both solo and in sidecar pairs!).
7. **Defer/Kill Low-ROI Hype:** Hard-kill online cross-tokenizer KL, live `5B` `Rho-1` forward pass, dense `MTP-4`, intra-pass loop self-distillation, `AdEMAMix` / elementwise `Cautious Muon` on `SubspaceSplitMuon`, mid-run `tanh` softcap, and mining `dev_locked`.

### 2.2 Productive Disagreements & Unique Surprise Gems
| Topic | Gemini Carbon High | Amazon Ergo 1.0 | Reconciled Tournament Resolution |
| :--- | :--- | :--- | :--- |
| **Safe Selective / Residual Focus** | Proves target-dependent $w(y_t)$ causes Bayes tilt $D_{\text{KL}} \le (\kappa-1)^2/(4\kappa)$. Uses **strictly causal** $W_{\text{ctx}}(x_{<t})$ (lagged epistemic surprise + `0`-VRAM in-kernel $H_t$) $\times$ bounded $w_{\text{tok}} \in [0.70, 1.25]$ + **`S3-1B` `hit_mask`** cap lift (`6.0 → 8.5` nats) + **Bernoulli(`0.25`) pre-head trivial backward skip (`-6%` wall-clock)**. | Warns frozen `5B` alone cannot separate noise from learnability. Uses excess loss against a **stronger lagged EMA/pilot** $a_t = \text{clip}(\ell_b - \ell_q, 0, 1)$ + per-pillar `[Q_0.05, Q_0.95]` quantiles + `0.2` floor + `0.5` rare/bus override + **`10%` uniform full-weight audit slice**. | Run **Carbon's zero-overhead Causal-ZPD + `S3-1B` `hit_mask` + pre-head trivial skip** as `Arm C` (wins `-6%` step time with zero Bayes tilt or teacher lag), **augmented with Ergo's per-pillar normalization + `10%` uniform full-weight audit slice**. For Sidecars, test Carbon's offline `(L_0, H_0)` Causal-Span Focus first; add Ergo's lagged-EMA excess gate if noise overfitting appears. |
| **Loop Compute Routing** | **Static-Quota Token-Variable `R` (`T8`):** Exploits Committed Final-Loop KV to route `100%` tokens to `r=0`, `50%` to `r=1`, `20%` to `r=2,3`, `6.25%` to `r=4..7` ($\bar{R}=2.15$, padded to `64`) via a `Tap-0` scorer (`-1.2 GiB` VRAM, `+5%` tok/s). | **Pillar-Stratified Sequence-Bucketed `R` (`Arm A`):** Offline sequence difficulty assigns constant `R` per microbatch (`50/35/15%` easy/med/hard, matched $\bar{R}\approx 2.68$) + **per-depth gradient RMS scaling `[0.5, 2.0]`** (`~20` LOC, zero kernel risk). | Test **Sequence-Bucketed `R` (`D1`, ~20 LOC)** first or alongside **Static-Quota Token-Variable `R` (`D2`, ~90 LOC)** — `D2` has the higher architectural ceiling (and trains the inference ponder router!), while `D1` is the ultra-safe fallback + contributes per-depth grad norm logging to both. |
| **Post-Coda `MTP-2`** | Cracks the `lm_head` wall by **gathering only top `33.3%` ZPD tokens BEFORE `W_head`** (`+6.8%` step FLOPs, `+0.19 GiB` static VRAM) — wall-clock tax cancels to **`~0%`** when stacked with `T1`'s `-6%` CE skip! | Deeply skeptical (`Rank 9/10`): warns dense `MTP-2` adds `+0.94 GFLOP/tok` (~`+30%` compute at low $R$) and teacher-forced $t+2$ drafts may have weak speculative acceptance. | Test **Carbon's `33.3%` Pre-Head Gathered Post-Coda `MTP-2` (`Arm E`)** in strict isolation, with Ergo's hard wall-clock kill gate (`λ=0.15–0.25`, no speculative credit until measured separately). |
| **Sidecar Initialization** | **`Core 0` 4-Block Orthogonal Graft (`S2`):** Clones `Core 0`'s `4` core blocks (`217M` already in `2,304d` `Bus ABI v1` basis!) with small orthogonal `W_bus_out` & `α_bus = 1e-2` (`<0.0005` nat step-0 drift, full-rank step-1 gradients to all `217M` weights). | **Pure Zero-Init Final Projection (`Z`):** Exact `p_θ == p_0` at step 0 (never zero inner layers); prefers warm-starting from a related sidecar over SVD grafting; warns MoE upcycling adds router collapse on single domains. | Run a direct `1.00h` iso-time sidecar A/B: `S0` (pure zero-init) vs `SA` (`4-Block Graft α=1e-2`), measuring both step-0 drift and `1.00h` domain NLL! |
| **Unique Surprise Gems** | 1. **`T7` `S3-1B` Cold-Row Adaptive LR** (`uint8` host counter `c_r`, $\eta(c_r)=\eta_0\min(4, \sqrt{16/(c_r+1)})$ + SplitMix64 SR scaling: `0 B` VRAM, `<0.3%` time, `5×–12×` on `Rare-entity 55.04`!).<br>2. **`T9` Prefix-Masked `<lat_slot>` Bottleneck** (`3%` bus traces mask `75%` direct prefix attention so `Core 0` never learns to ignore `<lat_slot>`!).<br>3. **`S4` `0`-Grad Analytical Tier-2 Engram Pre-Seed** (James-Stein shrunk residual projection before Step 1). | 1. **Counterfactual Engram Training (`Correct / Null / Shuffled` triplets):** Directly measures `Δ_correct` vs `Δ_shuffle` to prove true factual lookup vs style prior.<br>2. **`1.5B` Sidecar Optimizer VRAM Trap:** `1.5B` AdamW needs `~24–27 GB` for params+grads+master+moments BEFORE activations/Core — `228M` does NOT validate `1.5B` memory fit!<br>3. **Statistical Rigor:** Paired **document-clustered bootstrap 95% CIs**, `2×` baseline seed runs (`>= 3×` noise floor), **frozen Baseline-`0` Top-1%/Top-5% sets**, and direct `2–3×` baseline confirmation before claiming any `3×` win. | **Adopt ALL 6 unique gems!** `T7`, `T9`, and `S4` go straight into Wave-1/Sidecar arms; Counterfactual Engram eval, `1.5B` memory sharding check, and Ergo's bootstrap/seed-noise statistical rigor govern the entire tournament! |

---

## 3. Consolidated Trap & Anti-Pattern Kill List (DO NOT BUILD)

1. **Online Cross-Tokenizer Logit KL (`Qwen4` / `Gemma-4`):** BPE boundary mismatch corrupts conditional marginals; teacher weights OOM `30.2 GiB` and slash throughput `2×–5×`.
2. **Post-Logit Token Loss Masking Claimed as "Speedup":** Saves `0%` trunk forward/backward and `0%` `lm_head` FLOPs. Must gather hidden states *before* `lm_head` to save compute.
3. **Live Frozen-`5B` `Rho-1` Reference Pass:** `+33%` wall-clock FLOPs + weak-reference sign-flip trap (selects noise or already-mastered tokens).
4. **Target-Dependent Hard Loss Masking (`w = I[L_0(y_t) > τ]`):** Tilts Bayes optimum $q^*_v \propto p^*_v w_v$, collapses easy-token probability mass, and slams `BusRMSClamp` into saturation.
5. **Dense `MTP-4` (or Un-Gathered `MTP-2`):** `lm_head` softmax FLOPs (`+0.94` to `+3.01 GFLOP/tok`) crush iso-wall-clock throughput.
6. **Intra-Pass / Naive Loop Self-Distillation (`R=8 → R=1/2`):** `+80%–115%` FLOP tax, violates `AdaRMSNorm(r/R, 1/R)` phase contract, breaks TBPTT `k=4` VRAM budget, and risks **Loop Collapse** (`G_deep → 0`).
7. **Unbucketed Dynamic Tensor Shapes on ROCm `gfx1201`:** Variable per-step lengths fragment HIP caching allocator → `num_alloc_retries > 0` / synchronous stalls. Pad all gathered tensors to static multiples of `64`.
8. **Materializing Full `[B·L, 65536]` Logits Outside `chunk_ce = 2048`:** Instant `+4–8 GiB` VRAM spike → OOM. Fuse entropy, `z-loss`, and weights inside the `2048` chunk kernel.
9. **`AdEMAMix` / Elementwise `Cautious Muon` / Mid-Run `tanh` Softcap at `5.0B`:** `+1.74–1.86 GiB` FP32 state, breaks Newton-Schulz whitening, and causes `Prog` (`PPL 5.33`) calibration shock.
10. **AdamW Weight Decay on `Bus ABI v1` Tokens `65,472..65,535`:** Decays unused/sparse control embeddings exponentially toward `0` over `15B` tokens. Exempt them (`wd = 0.0`) immediately.
11. **Hashing `<lat_slot>` into `S3-1B` or Predicting `<lat_slot>` in `MTP-2`:** Corrupts continuous carriers and pollutes Engram rows.
12. **Premature LR Decay Inside `2.00h` Tournament Arms:** Creates a fake `-0.4` PPL cooldown mirage while killing `15B` plasticity. Keep all arms at constant Phase-2 LR + standardized async EMA evaluation.
13. **Mining `dev_locked` for Demiurge / Engram Repair (or Dropping `<eod>` Mask):** Benchmark fraud / packed-PPL cheating. Mine strictly from disjoint `diag_mine` and keep `<eod>` FlexAttention mandatory.
14. **Unclamped Sidecar Training / Average-Only Drift / Solo-Only Certification:** Always train through deployment `BusRMSClamp`, enforce `< 0.01` nats on the **worst** off-domain suite (not just average), test **pairs of sidecars** together, and validate `1.5B` optimizer sharding separately from `228M`.

---

## 4. Unified Stacking & Interference Matrix (`A + B`)

Legend: **`[++]`** Orthogonal / Super-Additive | **`[~]`** Partially Redundant / Conditional | **`[XX]`** Antagonistic (requires explicit guard or mutual exclusion)

### 4.1 Track 1 — `Core0-500M` Trunk Phase 2
| Arm / Lever | `A` Hygiene (EMA+`z`+`wd=0`) | `B` `S3-1B` Cold-Row LR | `C` Causal-ZPD + Pre-Head Skip | `D` Loop Compute Routing | `E` Gathered `MTP-2` | `F` Quality + `<lat_slot>` + `<c>` | `G` Counterfactual Engram | `L` Loop Self-KL *(deferred)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A` Hygiene** | — | **`[++]`** | **`[++]`** | **`[++]`** | **`[++]`** | **`[++]`** | **`[++]`** | `[~]` |
| **`B` `S3-1B` Cold-Row** | **`[++]`** | — | **`[XX→++]`** *(1)* | **`[++]`** | **`[++]`** | **`[++]`** | **`[++]`** | **`[++]`** |
| **`C` Causal-ZPD + Skip** | **`[++]`** | **`[XX→++]`** *(1)* | — | **`[XX→++]`** *(2)* | **`[++]`** *(3)* | **`[++]`** | `[~]` | **`[XX]`** *(4)* |
| **`D` Loop Routing** | **`[++]`** | **`[++]`** | **`[XX→++]`** *(2)* | — | **`[++]`** | **`[++]`** | **`[++]`** | **`[XX]`** *(5)* |
| **`E` Gathered `MTP-2`** | **`[++]`** | **`[++]`** | **`[++]`** *(3)* | **`[++]`** | — | **`[++]`** *(6)* | **`[++]`** | **`[XX]`** *(4)* |
| **`F` Quality/`<lat>`/`<c>`** | **`[++]`** | **`[++]`** | **`[++]`** | **`[++]`** | **`[++]`** *(6)* | — | **`[++]`** | `[~]` |
| **`G` Counterfactual Engram**| **`[++]`** | **`[++]`** | `[~]` | **`[++]`** | **`[++]`** | **`[++]`** | — | `[~]` |
| **`L` Loop Self-KL** | `[~]` | **`[++]`** | **`[XX]`** *(4)* | **`[XX]`** *(5)* | **`[XX]`** *(4)* | `[~]` | `[~]` | — |

**Mandatory Guardrails for Conditional Pairs:**
1. **`B × C` (`[XX → ++]`):** `S3-1B` `hit_mask == 1` (`df >= 3`) MUST lift `C`'s upper noise ceiling (`6.0 → 8.5` nats) and keep `1.0×` weight on the Engram update path so `C` never starves cold `Rare-entity` rows before `B` warms them.
2. **`C × D` (`[XX → ++]`):** Both `D`'s difficulty router and `C`'s ZPD weight MUST share the same upper noise decay so neither double-amplifies random UUIDs/outliers (`grad_norm_p99 / grad_norm_p50 <= 2.2×` Arm `0`).
3. **`C + E` (`[++]` Wall-Clock Cancellation):** `C`'s Bernoulli(`0.25`) trivial-token `lm_head` backward skip (`-6.0%` step time) directly pays for `E`'s `33.3%`-gathered `MTP-2` (`+6.8%` step time) and reuses the exact same gathered index buffer!
4. **`L × (C, E)` (`[XX]`):** Do not mix Loop Self-KL with Selective Loss or `MTP-2`; keep `L` out of main Phase 2 (cooldown-only candidate if `R=1/2` inference latency specifically demands it).
5. **`D × L` (`[XX]`):** Loop Self-KL collapses the `NLL(R=1) - NLL(R=8)` signal that `D`'s loop router depends on. **`D` strictly dominates `L`.**
6. **`E + F` (`[++]`):** Exclude `<lat_slot>` and any $t$ where $t+1$ or $t+2$ crosses `<eod>` or `<lat_slot>` from `MTP-2`.

### 4.2 Track 2 — Modular Sidecar Packs
- **`SC` (Tier-2 Engram Pre-Seed) $\to$ `SD` (Causal-Span Residual Focus) MUST run strictly in that order:** Compute frozen `(L_0, H_0)` *with* pre-seeded Tier-2 Engram active so `228M` neural weights never waste steps re-learning lexical APIs `SC` already solved.
- **`SA` (`Core 0` 4-Block Graft) + `SB` (`4%–5%` `||Δh||²` + Full-Vocab KL Anchor Silence) + `SD` (Complement Idle Penalty `(1 - W_ctx)||Δh||²`) = `[++]` Multiplicative:** Must still run an explicit `SD + SB` A+B test because reducing replay from `25% → 4%–5%` can expose residual-focus calibration drift if anchor penalties are under-tuned.

---

## 5. Battle-Ready `0 / A / B / A+B` Pre-Phase-2 Tournament Plan

### 5.1 Common Protocol (Zero Confounders)
- **Common Start:** All Trunk arms branch identically from **`PilotBase` (`5.2B` cooled snapshot)** with identical PRNG, shard stream, `<eod>` FlexAttention, and Phase-2 constant plateau LR (zero premature LR decay!).
- **Strict Iso-Time Stopwatch:** **`T_wall = 2.00 hours` (`7,200s` active training on `2× R9700`)** for every Trunk arm. Save checkpoints every `15m` (plus a fixed iso-token checkpoint) to plot both iso-time and iso-token curves. Log all offline prep time $T_{\text{prep}}$ in the all-in ledger.
- **Noise Floor Calibration:** Run **`Arm 0` twice** (2 seeds, or 1 full `2.0h` run + paired document-clustered bootstrap 95% CIs on `dev_locked`) and **freeze Baseline `0`'s Top-1% / Top-5% hardest-token masks** for all arms.

### 5.2 Wave 1 — Ranked Top 6 Single-Arm Trunk Experiments (`2.00h` Each in Strict Isolation)

| Arm | Isolated Change & Exact Hyperparameters | LOC | Expected `tok/s` & Peak VRAM | Primary Target |
| :--- | :--- | :---: | :--- | :--- |
| **`0` Control** | `PilotBase` + Phase-2 mix (`36/22/18/18/6`), uniform CE (`chunk_ce=2048`), `Gate R-Loop` baseline sampler ($\bar{R}\approx 2.25–2.61$), `Bus ABI v1`, `SubspaceSplitMuon` + AdamW. | `0` | `1.00×`, `~27.8 GiB` | Baseline curve + frozen Top-1%/5% masks |
| **`A` Hygiene** | Async **CPU FP32 Dual-EMA** ($\tau \in \{0.998, 0.9995\}$, time-based `25M`-tok half-life, start after `25M` tok, evaluate raw AND EMA separately!), in-kernel **`z-loss` (`1e-4`)**, **`wd = 0.0` on Bus ABI tokens `65,472..65,535`**, `30M`-tok warmup on new `AdaRMSNorm`/`<lat_slot>`. | `~35` | **`1.00×`**, **`+0.00 GiB`** (`+4 GB` host RAM) | Overall NLL, stability, `Bus ABI v1` norm health |
| **`B` Cold-Row Engram** | Host `uint8` saturating hit counter $c_r$ per `S3-1B` row (`arm_f3_crossdoc_bloom_combined_20b.bin`); scale Engram LR $\eta(c_r)=\eta_0\min(4.0,\sqrt{16/(c_r+1)})$ + SplitMix64 SR scale match; `<lat_slot>` hard-zeroed. Evaluate **both Engram-on and Engram-off + shuffled-retrieval counterfactual probe**. | `~45` | **`0.997×`**, **`+0.00 GiB`** (`+33 MB` RAM) | **Rare-entity PPL (`55.04`)** & tail factual recall |
| **`C` Causal-ZPD + Pre-Head Skip** | In-kernel chunked entropy $H_t$; strictly causal $W_{\text{ctx}}(x_{<t}) \in [0.25, 1.0]$ (per-pillar/sequence median-centered) $\times$ ZPD bandpass `[0.70, 1.25]` (`S3-1B` `hit_mask` lifts noise cap `6.0 → 8.5` nats; `10%` uniform full-weight audit slice); **Bernoulli(`0.25`) static-padded gather BEFORE `lm_head` backward** on mastered tokens ($\ell_t < 0.30, H_t < 0.45$). | `~80` | **`1.05–1.06×`**, **`+0.00 GiB`** | Overall NLL + **Top-5% / STEM / Prog** at higher `tok/s` |
| **`D` Loop Routing** | **Sub-arm `D1` (safe, `~20` LOC):** Pillar-stratified offline sequence difficulty (`50/35/15%` easy/med/hard) with constant `R` per microbatch at matched $\bar{R}$ + per-depth grad RMS scaling `[0.5, 2.0]`.<br>**Sub-arm `D2` (high-ceiling, `~90` LOC):** `Tap-0` linear scorer routing **static padded quotas** (`100%` $r=0$, `50%` $r=1$, `20%` $r=2,3$, `6.25%` $r=4..7$; $\bar{R}=2.15$) with per-token `AdaRMSNorm(r/R_t, 1/R_t)`. | `20` / `90` | `D1`: `1.00×`, `+0 GiB`<br>`D2`: **`1.05×`**, **`-1.2 GiB`** | **Top-1%/5% hardest tokens**, `STEM`/`Prog`, deep-loop gain $G_{\text{deep}}$ |
| **`E` Gathered `MTP-2`** | Post-Coda `DepthwiseConv1d(k=3)` + fixed **`33.3%` top-loss gather BEFORE `W_head`** (excluding `<eod>` crossings & `<lat_slot>`) $\to$ `15.9M` bottleneck SwiGLU $\to$ shared `W_head` inside sequentially reused `2048` CE buffer ($\lambda_{\text{MTP}} = 0.20$). | `~80` | **`0.93–0.94×`** solo (`~1.00×` w/ `C`), **`+0.19 GiB`** | `Prog` / `STEM` multi-token planning (must beat throughput tax!) |
| **`F` Clean Data + `<lat_slot>` Mask** | **Split cleanly if running both:**<br>• `F1` (`0` prep time, `~25` LOC): Prefix-masked `<lat_slot>` bottleneck on half of `6%` bus traces (`75%` prefix masked through $m \in \{4,8,16\}$ `<lat_slot>`).<br>• `F2` (prep time in ledger): Pillar-preserving bottom-`20%` quality replacement + `10%` offline `Qwen4-35B-A3B` `<c>`-verified STEM/Prog + `20%` abstention traces. | `25`–`55` | **`1.00–1.01×`**, **`+0.00 GiB`** | `F1`: `<lat_slot>` probe (`>= 0.15` nats); `F2`: Overall + `STEM`/`<c>`-masked |

### 5.3 Exact Falsifiable Kill / Keep Gates (Strict `T_wall = 2.00h` on `dev_locked`)
Let $\Delta = \text{NLL}(\text{Arm } 0 \text{ @ } 2.00\text{h}) - \text{NLL}(\text{Candidate @ } 2.00\text{h})$ in unweighted true nats (positive = candidate wins), evaluated with **paired document-clustered bootstrap 95% CIs**.

1. **Universal Hard Veto Gates (Instant KILL if ANY fails):**
   - Peak VRAM **`> 30.20 GiB`** OR **`num_alloc_retries != 0`** (including a `100`-step `R=16` stress burst).
   - Any NaN/Inf, `<eod>` cross-doc leak, nonzero `S3-1B` write on `<lat_slot>`, extra KV/lifecycle commit, or FP32 Bus Mixer energy error `> 1e-5`.
   - Reserved `64` `Bus ABI v1` token norms drift outside `[0.5×, 2.0×]` initial RMS.
   - Deep-loop gain $G_{\text{deep}} = \text{NLL}_{R=1} - \text{NLL}_{R=8}$ drops below **`80%`** of Arm `0`'s $G_{\text{deep}}$ (or `< 0.035` nats for $R=1 \to 4$).
   - **Non-target pillar regression `> 0.005` nats** (`Prog`, `STEM`, `Prose`, `UCore`), **Rare-entity regression `> 0.005` nats**, **`<c>`-masked regression `> 0.003` nats**, or **frozen Top-1%/5% regression `> 0.005` nats**.
   - **Blind Live Generation Tasting (`64–128` fixed prompts across Prog/STEM/EN-PT-DE-PT-BR Prose/`<c>`):** Zero deterministic ABI state-machine violations, `<c>` false-trigger rate on pure prose `<= 2.0%`, `4-gram` repetition rise `<= +1.0%`, no qualitative degeneration.
2. **Primary Keep Gates (Must clear ALL vetoes + $\ge 1$ pre-registered target):**
   - **Global Win (`A`, `C`, `F2`):** Overall $\Delta \ge \mathbf{0.008\text{ nats}}$ (`>= 0.8%` PPL, paired 95% CI `> 0`, and **`>= 3×` measured baseline seed noise**; high-bar stretch target: $\ge +20\%$ faster 2h NLL drop rate than Arm `0`).
   - **Pre-Registered Bottleneck Win (with overall $\Delta \ge -0.001$ nats):**
     - `B` (`S3-1B` Cold-Row): **Rare-entity NLL** improves by **`>= 0.040–0.080` nats** (`>= 2.2–4.0` PPL points) AND counterfactual $\Delta_{\text{correct}} \gg \Delta_{\text{shuffle}}$.
     - `D` / `E` / `F2`: Pre-registered **frozen Top-5% / `STEM` / `Prog` / `<c>`-masked** improves by **`>= 0.015` nats** (stretch: `>= 0.045` nats) at equal all-in `2.00h` wall-clock.
     - `F1` (`<lat_slot>` mask): `<lat_slot>` bottleneck probe improves **`>= 0.15` nats** with `<= 0.002` nat overall cost.

### 5.4 Wave 2 (`A + B`) Composition & Wave 3 (`0.5B–1.0B`) Go/No-Go Gate
Freeze all single-arm hyperparameters (zero retuning in stacks!) and require strict super-additivity at equal `2.00h` wall-clock:
$$Q(X + Y) > \max\big(Q(X), Q(Y)\big) + \delta \quad (\delta = 0.005\text{ nats overall or } 0.010\text{ nats on pre-registered target})$$
1. **Wave 2 Pairwise Verification (`3 × 2.00h`):**
   - **Stack 1 (`A + B + C`):** Proves `S3-1B` `hit_mask` eliminates Engram starvation (Rare-entity beats `B`, STEM/Prog beats `C`).
   - **Stack 2 (`(A + C) + E`):** Only if `E` passes/near-passes — verifies `C`'s `-6%` pre-head skip cancels `E`'s `+6.8%` `MTP-2` tax (`tok/s >= 98%` Arm `0`) and `Prog/STEM` beats both.
   - **Stack 3 (`Winner_Data_Eng + D`):** Verifies loop routing + Causal-ZPD preserve `SubspaceSplitMuon` stability (`grad_norm_p99/p50 <= 2.2×` Arm `0`) and boost Top-5% / `STEM`.
2. **Wave 3 Confirmation & Phase-2 Go/No-Go (`0.5B–1.0B` tokens, ~`4–8h`):**
   - Replicate the final Winner Stack + `F1` (`<lat_slot>` mask) against the extended Baseline `0` learning curve (plus a `30m` `2×`-batch + `R=16`-burst + WSD mini-cooldown rehearsal; reserve `<c>` micro-textbooks `F2` primarily for the `17.5B → 20B` cooldown unless it dominates in plateau).
   - **Direct `S_tok` Verification:** Measure exact wall-clock velocity directly from the extended Baseline `0` curve (`>= 1.35×–1.65×` overall velocity and `>= 2.0×–2.5×` Rare/STEM/`<c>` velocity, `Peak VRAM <= 30.20 GiB`, `num_alloc_retries == 0`, monotonic `R = 1 → 2 → 4 → 8 → 16`, clean generation tasting). **Do NOT claim `3×` unless directly matched against `3×` baseline tokens.**

---

### 5.5 Mini Sidecar Tournament (`train_sidecar_pack.py` — `1.00h` Iso-Wall-Clock)
Run on **one frozen `Core 0` hash** and **one canonical `228M` dense sidecar** (`Coding` or `PT-BR`) for strict `T_wall = 1.00h` (`~150M–200M` tokens on `2× R9700`), then verify memory/sharding on a **`1.5B` sidecar** (`24–27 GB` optimizer state check!) and **pairs of sidecars** before community rollout:

1. **`S0` (Strong Control):** Zero-init final residual projection (`p_θ == p_0` at step 0), uniform domain CE, `25%` hard-label Neg-Anchor replay, exact deployment `BusRMSClamp` in training path, cold Tier-2 Engram.
2. **`SA` (Graft Init Only — `S2`):** `Core 0` 4-Block Orthogonal Graft (`α_bus = 1e-2`, step-0 drift `< 0.0005` nats) vs `S0` zero-init, keeping `25%` replay fixed.
3. **`SB` (Replay & Drift Efficiency Only — `S5`):** Cut `25% → 4%–5%` replay using pre-cached `Tap` zero-delta `||Δh||²` + Contextual Relevance Gate + full-vocab `KL(p_0 || p_θ)` on uniform anchor sample (dual penalty targeting `0.005` nats + optional post-hoc scalar gain `α`). Target: **`~1.25×` real domain throughput** with **worst-suite off-domain drift `< 0.006` nats**.
4. **`SC` (Tier-2 Engram Pre-Seed — `S4`):** `0`-grad Analytical James-Stein residual pre-seeding (prep time logged), evaluated retrieval-on vs retrieval-off + shuffled counterfactual check.
5. **`SD` (Residual Focus Only — `S1`):** Offline `(L_0, H_0)` Causal-Span Residual Focus + Complement Idle-Delta Penalty `(1 - W_ctx)||Δh||²` (computed *after* `SC` if stacked!).
6. **`SA + SB + SC + SD` Composition + Multi-Sidecar Gate:** Must beat `max(SA, SB, SC, SD)` at equal `1.00h` wall-clock with:
   - **Worst-suite off-domain drift `< 0.006` nats** (strictly below `0.01` nat spec) — **both solo AND composed as a 2-sidecar pair**!
   - **`BusRMSClamp` saturation `< 1.5%`** of tokens; easy-token (`L_0 < 0.5` nats) calibration regression **`<= 0.003` nats**.
   - In-domain NLL drop **`>= 1.5×–2.2×`** `S0`'s `1.00h` gain.
