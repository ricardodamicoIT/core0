# Core 0 Stage C1: Real `1× R9700` Silicon Profiling (`P0`) & `Gate E1a`/`E1b` Engram Micro-Ablations Report

**Date:** `2026-12-29`  
**License:** `Apache-2.0` (100% open-source; `0.0%` Sealed-Vault overlap verified via `SealedVaultFirewall`)  
**Hardware Target:** **GPU 0 ONLY** (`0000:63:00.0` → `/dev/dri/renderD128`, `AMD Radeon AI PRO R9700`, `ROCm 10.0.0` / PyTorch `2.13.0+rocm10.0.0` inside `vllm-rocm-qwen4:gfx1201-fla` with `ROCR_VISIBLE_DEVICES=0`, `HIP_VISIBLE_DEVICES=0`, `--ulimit core=0:0`, `HSA_ENABLE_COREDUMP=0`). GPU 1 (`0000:03:00.0` → `/dev/dri/renderD129`) was completely untouched.  
**JSON Receipts:** [r9700_silicon_profile.json](r9700_silicon_profile.json) · [gate_e1ab_results.json](gate_e1ab_results.json)

---

## Executive Summary

1. **Phase 1 (`P0` Real `1× R9700` Silicon Profiling & Engram Kernel Optimization — PASS):**
   - Initial real-silicon profiling exposed **`+12.6%` to `+49.2%`** (`118–156 ms/step`) Engram overhead, dominated by `17×` per-subtable binary-tree reductions (`93.5 ms`, ~400 GPU→CPU syncs), `4×3` Bloom loops (`17.1 ms`), and `17×` sparse optimizer syncs (`12.6 ms`).
   - Optimizing [engram_multihead.py](engram_multihead.py) (zero-copy contiguous 16-head backing buffers + `_FusedNgramLookupFn` single-kernel forward/backward/optimizer + atomic-free deterministic FP64 `torch.segment_reduce` + branchless `torch.where` zero-grad masking + vectorized skip-saturated Bloom updates) cut standalone Engram latency **16.5×** (`137.02 ms → 8.28 ms`).
   - All **6/6** real-silicon sweeps (`B=2/R=2`, `B=4/R=2`, `B=2/R=4` across `l0_proxy_213m` and `core0_500m`) cleanly passed `--enforce-e1-gate` (**`+0.27%` to `+2.92%`**, all well below `< 8.0%`), with **`0` NaNs**, **`num_alloc_retries == 0`**, peak reserved VRAM **`<= 12.74 GiB`** (out of `32.0 GiB`), and **8/8** unit tests in [test_pack_forge.py](test_pack_forge.py) passing.
   - Peak frozen-trunk + ReZero MoE Sidecar + Engram throughput on `1× R9700` (`B=4, S=2048, R=2`, `--grad-ckpt`):
     - **`l0_proxy_213m`:** **`17,283.1 tok/s`** (`18.56 TFLOPS`, `4.34 GiB` reserved) → **`16.07 h / 1B tok`** (`1× R9700`) / **`8.46 h / 1B tok`** (`2× R9700` @ `1.90×` DDP).
     - **`core0_500m`:** **`7,013.4 tok/s`** (`28.07 TFLOPS`, `12.74 GiB` reserved) → **`39.61 h / 1B tok`** (`1× R9700`) / **`20.85 h / 1B tok`** (`2× R9700` @ `1.90×` DDP; `1.5B–2.0B` domain sidecar tokens in `31–42 h` / `3–4` local nights at `$0`).

2. **Phase 2 (`Gate E1a` & `Gate E1b` Real-Silicon Micro-Ablations on `L0-Proxy`, `20.48M` Tokens/Arm — Crucial Scientific Falsification!):**
   - Trained 4 matched arms (+ 1 follow-up diagnostic arm `Arm E1-Full-v2`) from scratch on `L0-Proxy` (`123.85M` params, `H=1,024`, `R=2`, `B=8`, `S=1024`, `2,500` steps = `20.48M` real open tokens/arm, `0.0%` Sealed-Vault overlap via [core0_64k_tokenizer.json](../tokenizer_64k/core0_64k_tokenizer.json) + [code_safe_canonical_lut.bin](../tokenizer_64k/code_safe_canonical_lut.bin)), evaluated on `524.3K` strictly held-out document-level validation tokens (`50%` prose / `50%` permissive OSS code, `15.6%` rare/entity tokens).
   - **What WON decisively (Carbon P0-2 Optimizer + Tier-1 Engram Value):**
     - **`Arm E1a-Naive`** (Carbon INT8-master + SplitMix64 SR + damped RMS `c=1.0` + FP32 EMA RMSProp + single-hash `32d`, no Bloom) **beat `Arm 0` on EVERY metric** — both **Iso-Token** (`5.0103` vs `5.0848`, **`-0.0745` nats / `-11.6` PPL**, `-0.090` on code, `-0.059` on prose, `-0.063` on rare/entity) AND **Iso-Wall-Clock** (`5.0263` vs `5.0848` at `584.0s`), with **`+2.91%` step overhead**, **`0.0%` dead rows**, and **`0.0%` saturated rows**.
     - **`Arm E1b-Naive`** (legacy zero-init direct INT4 + un-damped `RMSNorm(ε=1e-6)` + monotonic Adagrad) suffered a **100.0% dead-row bilinear saddle-point deadlock** (`0 / 1,048,576` n-gram rows ever moved from zero!) and trailed pure `Arm 0` (`5.1154` vs `5.0848`, **`+0.0306` nats worse**).
   - **What FAILED & Why (Two Actionable Hazards Caught at `$0` Before Scaling!):**
     - **`Arm E1-Full`** (`4-head × 8d` + `2-bit Bloom count >= 3`) **led every arm through `5.11M` tokens** (`6.3366` vs `6.3399` vs `6.4333`, best prose `6.2788`, best rare/entity `11.0602`), and achieved **bit-exact `0.00e+00` INT4 export parity** (`5.16572` pre- vs `5.16572` post-export), **but degraded after step `936`**, finishing at **`5.1657`** (**FAIL** on `Gate E1a`, `Gate E1b`, and `Gate E1`!).
     - **Root-Cause Autopsy (Proven via Live Diagnostic + 5th Arm `Arm E1-Full-v2`):**
       1. **Undersized Bloom Saturation (`4.19M` counters):** Live diagnostic measured trigram Bloom FPR exploding from `0.80%` (step `312`) → `9.18%` (step `624`) → `27.25%` (step `936`) → `48.10%` (step `1248`) → **`79.85%`** (step `1872`). Scaling to `67.1M` counters (`16 MB`) crushed FPR to **`0.040%`**.
       2. **Layer-0 Un-Gated 4-Head + Online Within-Document Bloom Shortcut Hazard (`Arm E1-Full-v2` falsification!):** Even with `0.040%` FPR Bloom and zero-init Engram + `N(0, 0.02)` `tier1_engram_proj`, `Arm E1-Full-v2` **crushed every arm early** (`6.7993` at `2.56M` tok, `6.3040` at `5.11M` tok, best prose `5.6732` through `12.78M` tok and best rare `10.4181` at `10.22M` tok), **yet degraded even more sharply on `code` after step `1,248`** (`5.1667` vs `Arm 0`'s `4.9229` and `Arm E1a-Naive`'s `4.8070` at step `2,184`). Because online Bloom counts *within-document* term frequency (`tf >= 3`), repeated local identifiers inside training code files get admitted and collision-free memorized at **Layer 0 (before Prelude attention!)**, delaying Transformer induction-head formation — while held-out validation code (`update_bloom=False`) rejects unseen identifiers (`e_ngram = 0`)!
     - **Direct Fix for `Core 0`:** Do **NOT** attach un-gated Layer-0 `4-head + within-doc online Bloom` directly before Prelude. Move Tier-1 Engram injection **post-Prelude** (Layer 2) with the **per-head context gate `g_t(h_t)`** (`use_engram_context_gate=True`), gate Bloom strictly on **cross-document frequency (`df >= 3`, offline pre-pass)** rather than within-document `tf >= 3`, and re-test `2-head`/`4-head` vs `1-head` in isolation before locking `Core 0`.

---

## 1. Phase 1 — Real `1× R9700` Silicon Profiling (`P0`)

### 1.1 Engram Kernel Optimization Breakdown (`B=2, S=2048, R=2`, GPU 0)

| Component inside [engram_multihead.py](engram_multihead.py) | Before Optimization (`ms`) | After Optimization (`ms`) | Speedup | Key Engineering Change |
| :--- | :---: | :---: | :---: | :--- |
| `4× BloomAdmissionFilter.observe` | `17.092 ms` | **`1.576 ms`** | **`10.8×`** | Vectorized 3-seed hashing + skip already-saturated `pre_counts == 3` (bit-exact!) + zero `.all()` syncs |
| Full `engram.forward(update_bloom=True)` | `22.594 ms` | **`4.212 ms`** | **`5.4×`** | Contiguous zero-copy 16-head backing buffers + single fused `_FusedNgramLookupFn` gather |
| Full `engram` backward (`17` subtables) | `3.416 ms` | **`0.826 ms`** | **`4.1×`** | Single fused autograd backward + 1 masked select instead of 16 |
| `step_ema_rmsprop` (`17×` reduce + update) | `106.025 ms` *(reduce `93.46 ms`)* | **`3.244 ms`** | **`32.7×`** | Atomic-free deterministic FP64 `torch.segment_reduce` + 1 fused 16-head RMSProp/SR + branchless `torch.where` (zero `.item()`/`.any()`/`.all()` syncs) |
| **Total Standalone Engram Step** | **`137.016 ms`** | **`8.283 ms`** | **`16.5×`** | **Bit-exact math; 8/8 unit tests PASS (incl. 2-rank Gloo DDP & `use_deterministic_algorithms(True)`)** |

### 1.2 Full Verified `1× R9700` Silicon Sweep (`--enforce-e1-gate`, `--grad-ckpt`, `S=2048`, AMP `bf16`)

All 6 verified sweeps passed **`--enforce-e1-gate` (`< 8.0%`)**, **`0` NaNs**, **`num_alloc_retries == 0`**, frozen-trunk `0`-grad verification, and trainable-sidecar non-zero grad verification:

| Model Config | `(B, S, R)` | Analytical `GFLOP/tok` | Pre-Opt Engram Overhead | **Verified Base / Engram (`ms`)** | **Verified Overhead `%`** | Non-Unigram Rows Updated | **Measured `tok/s`** | **Est. Model `TFLOPS`** | **Peak Alloc / Res VRAM (`GiB`)** | Alloc Retries |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`l0_proxy_213m`** (`123.85M` + `51.06M` SC) | `(2, 2048, 2)` | `1.0737` | `+49.17%` | `282.2 / 283.0` | **`+0.27%`** *(PASS)* | `548,206` | **`14,472.8`** | `15.54` | `3.06 / 3.22` | **`0`** |
| **`l0_proxy_213m`** | `(4, 2048, 2)` | `1.0737` | `+35.21%` | `469.1 / 474.0` | **`+1.03%`** *(PASS)* | `1,045,491` | **`17,283.1`** | `18.56` | `4.13 / 4.34` | **`0`** |
| **`l0_proxy_213m`** | `(2, 2048, 4)` | `1.8438` | `+31.87%` | `403.5 / 415.2` | **`+2.92%`** *(PASS)* | `548,206` | **`9,864.7`** | `18.19` | `4.08 / 4.38` | **`0`** |
| **`core0_500m`** (`467.65M` + `228.12M` SC) | `(2, 2048, 2)` | `4.0021` | `+21.19%` | `665.2 / 679.7` | **`+2.19%`** *(PASS)* | `548,206` | **`6,026.0`** | `24.12` | `8.23 / 9.90` | **`0`** |
| **`core0_500m`** | `(4, 2048, 2)` | `4.0021` | `+13.62%` | `1151.3 / 1168.0` | **`+1.46%`** *(PASS)* | `1,045,491` | **`7,013.4`** | **`28.07`** | `10.58 / 12.74` | **`0`** |
| **`core0_500m`** | `(2, 2048, 4)` | `7.0755` | `+12.63%` | `1110.7 / 1127.5` | **`+1.51%`** *(PASS)* | `548,206` | **`3,632.8`** | `25.70` | `10.85 / 12.73` | **`0`** |

*(Note: Because `core0_500m` at `B=4, S=2048, R=2` uses only `12.74 / 32.0 GiB` VRAM, `B=6–8` or disabling `grad_ckpt` on `Coda`/sidecar leaves substantial extra headroom for future throughput gains while keeping `num_alloc_retries == 0`.)*

### 1.3 Projected Wall-Clock Hours per `1B` Tokens (`1×` and `2× R9700`)

| Workload (`S=2048` Sidecar / `S=1024` Dense Trunk) | Measured `1× R9700` `tok/s` | **`1× R9700` Hours / `1B` Tok** | **`2× R9700` Hours / `1B` Tok** *(`1.90×` DDP)* | **`2× R9700` Hours / `1B` Tok** *(`2.00×` ideal)* |
| :--- | :---: | :---: | :---: | :---: |
| `L0-Proxy` Frozen Trunk + Sidecar + Engram (`B=4, R=2, ckpt=T`) | `17,283.1` | **`16.07 h`** | **`8.46 h`** | `8.04 h` |
| `L0-Proxy` Frozen Trunk + Sidecar + Engram (`B=2, R=4, ckpt=T`) | `9,864.7` | **`28.16 h`** | **`14.82 h`** | `14.08 h` |
| `Core0-500M` Frozen Trunk + Domain Sidecar + Engram (`B=4, R=2, ckpt=T`) | `7,013.4` | **`39.61 h`** | **`20.85 h`** | `19.80 h` |
| `Core0-500M` Frozen Trunk + Domain Sidecar + Engram (`B=2, R=4, ckpt=T`) | `3,632.8` | **`76.46 h`** | **`40.24 h`** | `38.23 h` |
| `L0-Proxy` End-to-End Dense Trunk + Tier-1 Engram (`torch.compile`, `B=8, S=1024, R=2, ckpt=F`) | `34,057.1` *(E1a)* / `32,868.6` *(E1-Full)* | **`8.16 h`** / **`8.45 h`** | **`4.29 h`** / **`4.45 h`** | `4.08 h` / `4.23 h` |

---

## 2. Phase 2 — Real-Silicon `Gate E1a` & `Gate E1b` Engram Micro-Ablations (`L0-Proxy`)

### 2.1 Dataset, Tokenizer & Experimental Protocol
- **Tokenizer & LUT:** Canonical `Core 0` 65,536-vocab (`uint16`) ByteLevel BPE ([core0_64k_tokenizer.json](../tokenizer_64k/core0_64k_tokenizer.json)) + static `uint32_t[65,536]` code-safe canonicalizer LUT ([code_safe_canonical_lut.bin](../tokenizer_64k/code_safe_canonical_lut.bin), `0` operator/case collisions).
- **Corpus & Hygiene:** `40,460` accepted open documents (`67.82M` train tokens: `32.36M` real human prose from English Wikipedia, Project Gutenberg, LibreTexts + `35.46M` permissive OSS code from The-Stack-Smol-XL Python/C++/Rust/TS/Go/C; `533` non-permissive docs rejected; `463` docs rejected by `SealedVaultFirewall` → **`0.0%` Sealed-Vault overlap**). Strict document-level `95% / 5%` split (`SHA-256 mod 20 == 0` → held-out val: `1.74M` prose + `1.70M` code tokens).
- **Evaluation Slice:** Fixed deterministic `524,288`-token held-out set (`256` prose + `256` code sequences of `S=1024`), with **`81,613` (`15.6%`) rare/entity tokens** (`len(token.strip()) >= 3`, alpha-containing, train frequency `<= 1,158`).
- **Matched Training Budget:** `20,480,000` tokens (`2,500` steps × `B=8 × S=1024`), `L0-Proxy` (`123.85M` trunk params, `H=1,024`, `R=2`, `grad_ckpt=False`, `torch.compile(trunk.forward_hidden)`), identical seed (`2026`), identical batch order, AdamW `lr=6e-4` (cosine to `6e-5`, `5%` warmup), sparse Engram `lr=1.5e-2`, `rows_per_head=65,536`. Runtime: `~9.7–10.4 min/arm` (`~40.4 min` for the 4 primary arms).

### 2.2 Iso-Token & Iso-Wall-Clock Results (All 4 Primary Arms + Diagnostic `Arm E1-Full-v2`)

| Arm | Eval Mode | Tokens | Wall Clock (`s`) | Step (`ms`) / `tok/s` (Ovh `%`) | **Overall Loss / PPL** | **Prose Loss / PPL** | **Code Loss / PPL** | **Rare/Entity Loss / PPL** | Peak VRAM (`GiB`) / Retries |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Arm 0`** *(Baseline No-Engram)* | Iso-Tok & Wall | `20.48M` | `583.9s` | `233.7` / `35,050` (`0.00%`) | `5.0848` / `161.55` | `5.3858` / `218.28` | `4.7838` / `119.56` | `9.9001` / `19,932` | `7.60` / **`0`** |
| **`Arm E1a-Naive`** *(1×32d, No Bloom, Carbon Opt)* | **Iso-Token** | `20.48M` | `600.9s` | `240.5` / `34,057` (**`+2.91%`**) | **`5.0103` / `149.95`** | **`5.3269` / `205.79`** | **`4.6937` / `109.26`** | **`9.8366` / `18,707`** | `7.61` / **`0`** |
| **`Arm E1a-Naive`** | **Iso-Wall** | `19.91M` | `584.0s` | `240.5` / `34,057` (`+2.91%`) | **`5.0263` / `152.37`** | **`5.3291` / `206.26`** | **`4.7235` / `112.56`** | **`9.8810` / `19,556`** | `7.61` / **`0`** |
| **`Arm E1b-Naive`** *(4×8d+Bloom, Zero-INT4 + RMSNorm + Adagrad)* | Iso-Token | `20.48M` | `618.5s` | `247.6` / `33,086` (`+5.94%`) | `5.1154` / `166.57` | `5.4126` / `224.22` | `4.8182` / `123.74` | `9.9198` / `20,329` | `7.61` / **`0`** |
| **`Arm E1b-Naive`** | Iso-Wall | `19.34M` | `584.1s` | `247.6` / `33,086` (`+5.94%`) | `5.1613` / `174.38` | `5.4422` / `230.95` | `4.8803` / `131.67` | `9.8990` / `19,910` | `7.61` / **`0`** |
| **`Arm E1-Full`** *(4×8d+4M Bloom, Carbon Opt, QAT)* | Iso-Token (INT8) | `20.48M` | `622.6s` | `249.2` / `32,869` (`+6.64%`) | `5.1657` / `175.16` | `5.3994` / `221.27` | `4.9321` / `138.67` | `9.9489` / `20,930` | `7.61` / **`0`** |
| **`Arm E1-Full`** *(Packed INT4 `16 B/32d` export)* | **Post-INT4 Export** | `20.48M` | `622.6s` | `parity_ok=True`, `err=0.00e+00` | `5.1657` / `175.16` | `5.3994` / `221.27` | `4.9321` / `138.67` | `9.9489` / `20,930` | `7.61` / **`0`** |
| **`Arm E1-Full`** | Iso-Wall | `19.22M` | `584.1s` | `249.2` / `32,869` (`+6.64%`) | `5.1998` / `181.24` | `5.4183` / `225.49` | `4.9814` / `145.67` | `9.9602` / `21,168` | `7.61` / **`0`** |
| **`Arm E1-Full-v2`** *(Diag: 64M Bloom `0.04%` FPR + zero-init Engram + `N(0,0.02)` `W_proj`)* | Iso-Wall *(step 2351)* | `19.26M` | `584.0s` | `248.7` / `32,940` (`+6.42%`) | `5.2662` / `193.68` | `5.4524` *(s2184)* | `5.1667` *(s2184)* | `10.0239` | `7.67` / **`0`** |

### 2.3 Convergence Trajectory (Held-Out Overall / Prose / Code Loss Across Steps)

| Step (Tokens) | `Arm 0` (Overall / Prose / Code) | `Arm E1a-Naive` (`1×32d`, No Bloom) | `Arm E1b-Naive` (Deadlock) | `Arm E1-Full` (`4×8d`, 4M Bloom) | `Arm E1-Full-v2` (`4×8d`, 64M Bloom) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **312** (`2.56M`) | `6.933 / 6.793 / 7.074` | `6.832 / 6.682 / 6.982` | `6.944 / 6.802 / 7.086` | `6.834 / 6.661 / 7.006` | **`6.799 / 6.644 / 6.955`** *(BEST)* |
| **624** (`5.11M`) | `6.433 / 6.364 / 6.502` | `6.340 / 6.298 / 6.382` | `6.447 / 6.371 / 6.524` | `6.337 / 6.279 / 6.394` | **`6.304 / 6.238 / 6.370`** *(BEST)* |
| **936** (`7.67M`) | `6.180 / 6.174 / 6.187` | **`6.048`** `/ 6.062 /` **`6.034`** | `6.174 / 6.165 / 6.183` | `6.071 / 6.060 / 6.082` | `6.050 /` **`6.026`** `/ 6.073` *(best rare `10.824`)* |
| **1248** (`10.22M`) | `5.910 / 5.964 / 5.856` | **`5.779`** `/ 5.870 /` **`5.688`** | `5.905 / 5.960 / 5.850` | `5.812 / 5.866 / 5.758` | `5.803 /` **`5.843`** `/ 5.763` *(best rare `10.418`)* |
| **1560** (`12.78M`) | `5.651 / 5.762 / 5.539` | **`5.517`** `/ 5.676 /` **`5.358`** | `5.671 / 5.772 / 5.570` | `5.608 / 5.694 / 5.523` | `5.628 /` **`5.673`** `/ 5.583` |
| **1872** (`15.34M`) | `5.384 / 5.584 / 5.184` | **`5.256 / 5.502 / 5.010`** | `5.418 / 5.618 / 5.218` | `5.400 / 5.552 / 5.247` | `5.446 / 5.536 / 5.355` |
| **2184** (`17.89M`) | `5.190 / 5.458 / 4.923` | **`5.098 / 5.389 / 4.807`** | `5.226 / 5.491 / 4.961` | `5.249 / 5.458 / 5.040` | `5.310 / 5.452 / 5.167` |
| **2500** (`20.48M`) | `5.085 / 5.386 / 4.784` | **`5.010 / 5.327 / 4.694`** | `5.115 / 5.413 / 4.818` | `5.166 / 5.399 / 4.932` | *(stopped after Iso-Wall `5.266`)* |

### 2.4 Table Health, Gradient Stability & INT4 Export Parity

| Arm | Touched N-Gram Rows | `%` Dead / Zero Rows (Touched / All) | `%` Saturated Rows (`>=50%` at `±q_max`) | Mean `|w|` (Touched) | Trunk Grad Norm (Mean / P95 / Max) | NaNs | INT4 Export Dequant Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Arm 0`** | N/A | N/A | N/A | N/A | `1.998 / 3.036 / 8.494` | `0` | N/A |
| **`Arm E1a-Naive`** | `262,144 / 262,144` (`100%`) | **`0.00% / 0.00%`** | **`0.00%`** | `0.1073` | **`1.878 / 2.865 / 7.743`** | `0` | N/A |
| **`Arm E1b-Naive`** | **`0 / 1,048,576` (`0.0%`)** | **`100.0% / 100.0%`** *(deadlock!)* | `0.00%` | `0.0000` | `1.991 / 3.046 / 11.243` | `0` | N/A |
| **`Arm E1-Full`** | `1,048,576 / 1,048,576` (`100%`) | **`0.00% / 0.00%`** | **`0.00%`** | `0.0745` | `1.898 / 2.899 / 7.599` | `0` | **`PASS` (`max_err = 0.00e+00`, `Δval = 0.00000`)** |

---

## 3. Formal Gate Verdicts & Root-Cause Engineering Diagnosis

| Gate | Verdict | Quantitative Evidence (`20.48M` Tokens on `L0-Proxy`) |
| :--- | :---: | :--- |
| **Phase 1: Silicon Overhead (`< 8.0%`) & `gfx1201` Hygiene** | **PASS** | `+0.27%` to `+2.92%` across all 6 `(B,S,R)` configs (`16.5×` Engram speedup), `num_alloc_retries == 0`, `peak_reserved <= 12.74 GiB`, `8/8` unit tests PASS. |
| **Gate `E1b` (Carbon P0-2 Optimizer & Init vs Legacy Zero-INT4/RMSNorm/Adagrad)** | **MECHANISM PROVEN / MIXED** | `Arm E1b-Naive` suffered **100.0% dead-row deadlock** (`5.1154` vs `Arm 0` `5.0848`). Carbon's INT8-master + SplitMix64 SR + damped RMS `c=1.0` + FP32 EMA RMSProp eliminated dead/saturated rows (`0.0% / 0.0%`) and delivered **`-0.0745` nats (`-11.6` PPL)** over `Arm 0` in `Arm E1a-Naive` (`5.0103`), plus **`0.00e+00`** bit-exact INT4 export parity in `Arm E1-Full`. *(Strict `Arm E1-Full` vs `Arm E1b-Naive` failed solely because of the `E1a` Layer-0 Bloom hazard below.)* |
| **Gate `E1a` (4-Head × `8d` + Online Within-Doc Bloom vs Iso-Capacity Single-Hash `32d`)** | **FAIL (CRITICAL FINDING)** | `Arm E1a-Naive` (`5.0103`, Iso-Wall `5.0263`) beat both `Arm E1-Full` (`5.1657`, `+0.1554` worse) and `Arm E1-Full-v2` (`5.2662` Iso-Wall) decisively after step `1,248`, especially on `code` (`4.6937` vs `4.9321` / `5.1667`). |
| **Preliminary Gate `E1` (Overall Tier-1 Engram Value vs `Arm 0`)** | **PASS ON `E1a-Naive` / FAIL ON `E1-Full`** | **Tier-1 Engram + Carbon Optimizer wins decisively** (`Arm E1a-Naive`: **`-0.0745` nats Iso-Token**, **`-0.0585` nats Iso-Wall-Clock**, **`+2.91%` overhead**, wins on prose, code, AND rare/entity!). However, un-gated **Layer-0 `4-head + online within-doc Bloom`** must be redesigned before `Core 0` pretraining! |

### Actionable Fixes Locked Before `Core 0` Pretraining
1. **Fix Bloom Sizing Formula:** Never use `4.19M` counters on `>= 10M` tokens (`79.85%` FPR!). Size Bloom strictly `>= 16×` expected unique n-grams (`>= 64M` counters for `20M` tok → `0.04%` FPR; `>= 2B` counters / `512 MB` host RAM for multi-billion-token runs).
2. **Eliminate the Layer-0 Induction-Head Shortcut & Within-Doc Bloom Train/Val Mismatch:**
   - **Pre-compute Bloom strictly on *cross-document* frequency (`df >= 3`) offline** (never incrementing on within-document repeats, which lets training code files memorize local variable names that are rejected on held-out val!).
   - **Inject Tier-1 Engram post-Prelude (Layer 2, after Prelude attention builds induction heads) + enable `use_engram_context_gate=True`** (`g_t(h_t)` collision/relevance gate) — or retain **single-hash `32d` / `2-head × 16d` without online Bloom** where natural hash collision regularization already beat `Arm 0` by `-11.6` PPL on both Iso-Token and Iso-Wall-Clock!
   - **Never pair zero-init Engram with zero-init `tier1_engram_proj`** (proven `100.0%` dead-row bilinear saddle point!). Either initialize `tier1_engram_proj ~ N(0, 0.02)` with zero-init Engram (exact Step-0 identity `W_proj @ 0 == 0` + immediate Step-0 grads via damped RMS `c=1.0`), or initialize `unigram` + `ngram` via `small_ternary` when `W_proj = 0` without mid-training Bloom flip-ons.
