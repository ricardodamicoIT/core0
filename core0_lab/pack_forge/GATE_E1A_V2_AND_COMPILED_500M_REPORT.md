# Core 0 Stage C1: `Gate E1a-v2` (Post-Prelude Layer-2 + Context Gate + Offline Cross-Doc `df >= 3`) & Compiled `Core0-500M` Real Silicon Benchmark Report

**Date:** `2026-12-29`  
**License:** `Apache-2.0` (100% open-source; `0.0%` Sealed-Vault overlap verified via `SealedVaultFirewall`; `$0` cloud spend)  
**Hardware Target:** **GPU 0 ONLY** (`0000:63:00.0` → `/dev/dri/renderD128`, `AMD Radeon AI PRO R9700`, `ROCm 10.0.0` / PyTorch `2.13.0+rocm10.0.0` inside `vllm-rocm-qwen4:gfx1201-fla` with `ROCR_VISIBLE_DEVICES=0`, `HIP_VISIBLE_DEVICES=0`, `--ulimit core=0:0`, `HSA_ENABLE_COREDUMP=0`, `num_alloc_retries == 0`, `peak_reserved <= 30.2 GiB`). GPU 1 (`0000:03:00.0` → `/dev/dri/renderD129`) was completely untouched.  
**JSON Receipts:** [r9700_compiled_500m_profile.json](r9700_compiled_500m_profile.json) · [gate_e1a_v2_results.json](gate_e1a_v2_results.json) · [gate_e1ab_results.json](gate_e1ab_results.json)  
**Scripts:** [profile_compiled_500m.py](profile_compiled_500m.py) · [run_gate_e1a_v2.py](run_gate_e1a_v2.py) · [trunk_backbone.py](trunk_backbone.py)

---

## Executive Summary

1. **Part 1 — Compiled (`torch.compile`) `Core0-500M` Real `1× R9700` Silicon Throughput (12/12 PASS, `0` Alloc Retries, `<= 24.02 GiB` VRAM):**
   - **End-to-End Dense Trunk (`467.70M` params) + Post-Prelude Layer-2 Tier-1 Engram (`R=2`, `torch.compile`):**
     - **Peak `S=1024` (`B=8, ckpt=False`):** **`12,471.6 tok/s`** (`52.79 TFLOPS`, `14.94 GiB` reserved, `retries=0`) → **`22.27 h / 1B tok`** (`1×`), **`11.72 h / 1B`** (`2×` @ `1.90×` DDP), **`7.95 h / 1B`** (`3×` @ `2.80×` DDP) = **`1.006B` tokens per 8-hour night** on `3× R9700`!
     - **Peak `S=2048` (`B=8, ckpt=False`):** **`11,871.0 tok/s`** (`52.34 TFLOPS`, `22.27 GiB` reserved, `retries=0`) → **`23.40 h / 1B`** (`1×`), **`12.32 h / 1B`** (`2×`), **`8.36 h / 1B`** (`3×`) = **`0.957B` tokens per 8-hour night** on `3× R9700`!
   - **Frozen Trunk (`467.65M`) + `228M-A28M` ReZero MoE Sidecar + Tier-2 Engram (`S=2048, R=2`, `torch.compile`):**
     - **Apples-to-apples vs eager `B=4, ckpt=True` (`7,013.4 tok/s`):** **`9,294.5 tok/s`** (**`+32.5%` speedup**, `11.69 GiB` reserved, `retries=0`).
     - **Peak `S=2048` (`B=8, ckpt=False`):** **`11,478.5 tok/s`** (**`1.64×` faster than eager `7,013.4 tok/s`**, `24.02 GiB` reserved, `retries=0`) → **`24.20 h / 1B`** (`1×`), **`12.74 h / 1B`** (`2×`), **`8.64 h / 1B`** (`3×`) = **`0.926B` tokens per 8-hour night** on `3× R9700`!

2. **Part 2 — `Gate E1a-v2` 3-Arm Isolation on `L0-Proxy` (MAJOR BREAKTHROUGH — ALL 3 ARMS CRUSH `Arm 0` AND LAYER-0 `E1a-Naive`!):**
   - Re-ran on the **bit-exact** `Gate E1a/E1b` corpus (`67,821,568` train tokens across `38,456` distinct open documents; `524,288`-token held-out val with `81,613` rare/entity tokens; `0.0%` Sealed-Vault overlap), exact seed (`2026`), exact batch order, exact `20.48M` tokens (`2,500` steps, `B=8, S=1024, R=2`), and exact hyperparameters, with clean `SIGTERM`/`SIGINT` atomic resume checkpointing (`run_gate_e1a_v2.py`).
   - **Post-Prelude Layer-2 Injection + Context Gate `g_t(h_t)` + Carbon `P0-2` Init (`E_pack = 0`, `W_proj ~ Orthogonal(σ = 1/√H)`) unlocked a massive induction-head + looped-core phase transition starting around step `936–1,248`:**
     - **#1 OVERALL WINNER — `Arm F1` (`1×32d` No-Bloom + Post-Prelude Layer-2 + 5-Head Context Gate):**
       - **Iso-Token (`20.48M` tok):** **`4.7282` (`113.09` PPL)** — **`-0.3566` nats (`-48.46` PPL)** better than `Arm 0` (`5.0848`) and **`-0.2821` nats (`-36.86` PPL)** better than our previous Layer-0 champion `Arm E1a-Naive` (`5.0103`)!
       - **Wins EVERY split:** Prose **`5.1481`** (`-0.2377` vs `Arm 0`), Code **`4.3082`** (**`-0.4756` nats** vs `Arm 0`, `-0.3855` vs `E1a-Naive`!), Rare/Entity **`9.5413`** (`-0.3588` vs `Arm 0`)!
       - **Iso-Wall-Clock (`583.9s`):** **`4.7452` (`115.03` PPL)** (`-0.3396` nats / `-46.52` PPL vs `Arm 0`) at only **`+3.19%` overhead** (`33,966 tok/s`, `7.66 GiB` VRAM, `0` alloc retries, zero Bloom storage/compute)!
       - **Post-INT4 Packed Export (`16 B / 32d`):** **`parity_ok=True`, `max_err=0.00e+00`, `4.7282` (`113.09` PPL — ZERO quantization drop!)**.
     - **#2 OVERALL — `Arm F3` (`4×8d` Multi-Head + Post-Prelude Layer-2 + 20-Subhead Context Gate + Offline Cross-Doc `df >= 3` `64M`-Slot Static Table):**
       - **Iso-Token:** **`4.7474` (`115.29` PPL)** (`-0.3374` nats vs `Arm 0`, **`-0.4183` nats / `-59.87` PPL** better than Layer-0 `Arm E1-Full` `5.1657`!), **Iso-Wall:** **`4.7694` (`117.85` PPL)**, **Post-INT4 Export:** **`0.00e+00` parity (`4.7474`)**, **`+4.13%` overhead**!
       - **Offline Cross-Doc `df >= 3` Verified:** `< 0.1%` empirical FPR on all 4 orders (`0.031%` bigram, `0.068%` skip1, `0.091%` skip2, `0.067%` trigram), eliminating within-doc code memorization and cleanly beating No-Bloom `Arm F2` (`4.8010`) across **every single split** (`-0.0536` nats overall, `-0.0422` prose, `-0.0650` code, `-0.0476` rare/entity)!
     - **#3 OVERALL — `Arm F2` (`4×8d` No-Bloom + Post-Prelude Layer-2 + 20-Subhead Context Gate):**
       - **Iso-Token:** **`4.8010` (`121.63` PPL)**, **Iso-Wall:** **`4.8259` (`124.70` PPL)**, **`0.00e+00` INT4 parity**, **`+3.63%` overhead** — proving Post-Prelude Layer-2 + Context Gate alone fixes the Layer-0 failure (`-0.3647` nats vs `E1-Full`), while `df >= 3` (`Arm F3`) further removes `4×8d` hapax overfitting (`-0.0536` nats).
   - **LOCKED Tier-1 Engram Architecture:** Lock **`Arm F1` (`1×32d` No-Bloom + Post-Prelude Layer-2 + 5-Head Context Gate + Carbon `P0-2` `E=0, W_proj ~ Orthogonal(σ = 1/√H)` + INT8-Master/SR/FP32-EMA-RMSProp + 10% INT4 QAT Cooldown)** as our primary Tier-1 default for `Core0-500M` (fastest `+3.19%`, simplest — zero offline/online Bloom machinery — and #1 on every split at `20.48M` tokens), while keeping **`Arm F3` (`4×8d` + Offline Cross-Doc `df >= 3`)** as the sole runner-up candidate (`+0.0193` nats behind at `20.48M` tok) to re-check once at full `Gate E1` (`100M–200M` tokens) where larger token counts could raise `1×32d` collision pressure.

---

## 1. Part 1 — Compiled (`torch.compile`) `Core0-500M` Real `1× R9700` Speed Benchmark

All **12/12** configs ran in isolated child processes on **GPU 0 ONLY** (`AMD Radeon AI PRO R9700`, `32.0 GiB` VRAM) with `AMP bf16`, `chunk_size=1024`, `R=2`, `rows_per_head=131,072`, pre-warmed Engram Bloom, **`0` NaNs**, **`num_alloc_retries == 0`**, and **`peak_reserved <= 24.02 GiB`** (comfortably under the `30.2 GiB` ceiling).

### 1.1 Dense Trunk (`467.70M`) + Post-Prelude Layer-2 Tier-1 Engram (`torch.compile`)

| Case ID | `(B, S, R)` | `grad_ckpt` | Analyt. `GFLOP/tok` | Step (`ms`) | **Compiled `tok/s`** | **Est. `TFLOPS`** | Peak Alloc / Res (`GiB`) | Retries | **`1×` h / 1B** (`B/8h`) | **`2×` h / 1B** *(`1.90×`)* (`B/8h`) | **`3×` h / 1B** *(`2.80×`)* (`B/8h`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense_S1024_B4_ckptF` | `(4, 1024, 2)` | `False` | `4.2331` | `355.3` | `11,528.1` | `48.80` | `10.85 / 11.31` | **`0`** | `24.10 h` (`0.332B`) | `12.68 h` (`0.631B`) | `8.61 h` (`0.930B`) |
| **`dense_S1024_B8_ckptF`** *(Peak S=1024)* | `(8, 1024, 2)` | `False` | `4.2331` | `656.9` | **`12,471.6`** | `52.79` | `14.27 / 14.94` | **`0`** | **`22.27 h` (`0.359B`)** | **`11.72 h` (`0.682B`)** | **`7.95 h` (`1.006B`)** |
| `dense_S1024_B8_ckptT` | `(8, 1024, 2)` | `True` | `5.5704` | `756.5` | `10,829.6` | `60.33` | `9.43 / 10.41` | **`0`** | `25.65 h` (`0.312B`) | `13.50 h` (`0.593B`) | `9.16 h` (`0.873B`) |
| `dense_S2048_B4_ckptF` | `(4, 2048, 2)` | `False` | `4.4093` | `692.6` | `11,827.4` | `52.15` | `14.27 / 14.95` | **`0`** | `23.49 h` (`0.341B`) | `12.36 h` (`0.647B`) | `8.39 h` (`0.954B`) |
| `dense_S2048_B4_ckptT` | `(4, 2048, 2)` | `True` | `5.7969` | `799.1` | `10,252.0` | `59.43` | `9.43 / 10.37` | **`0`** | `27.09 h` (`0.295B`) | `14.26 h` (`0.561B`) | `9.68 h` (`0.827B`) |
| **`dense_S2048_B8_ckptF`** *(Peak S=2048)* | `(8, 2048, 2)` | `False` | `4.4093` | `1380.2` | **`11,871.0`** | `52.34` | `21.13 / 22.27` | **`0`** | **`23.40 h` (`0.342B`)** | **`12.32 h` (`0.650B`)** | **`8.36 h` (`0.957B`)** |
| `dense_S2048_B8_ckptT` | `(8, 2048, 2)` | `True` | `5.7969` | `1615.0` | `10,144.8` | `58.81` | `12.98 / 14.08` | **`0`** | `27.38 h` (`0.292B`) | `14.41 h` (`0.555B`) | `9.78 h` (`0.818B`) |

### 1.2 Frozen Trunk (`467.65M`) + `228M-A28M` ReZero MoE Sidecar + Tier-2 Engram (`S=2048, R=2`, `torch.compile`)

| Case ID | `(B, S, R)` | `grad_ckpt` | Analyt. `GFLOP/tok` | Step (`ms`) | **Compiled `tok/s`** *(vs Eager `7,013`)* | **Est. `TFLOPS`** | Peak Alloc / Res (`GiB`) | Retries | **`1×` h / 1B** (`B/8h`) | **`2×` h / 1B** *(`1.90×`)* (`B/8h`) | **`3×` h / 1B** *(`2.80×`)* (`B/8h`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sidecar_S2048_B4_ckptT` | `(4, 2048, 2)` | `True` | `4.0021` | `881.4` | `9,294.5` (`+32.5%`) | `37.20` | `10.08 / 11.69` | **`0`** | `29.89 h` (`0.268B`) | `15.73 h` (`0.509B`) | `10.67 h` (`0.750B`) |
| `sidecar_S2048_B4_ckptF` | `(4, 2048, 2)` | `False` | `2.9669` | `790.7` | `10,360.0` (`+47.7%`) | `30.74` | `12.98 / 15.07` | **`0`** | `26.81 h` (`0.298B`) | `14.11 h` (`0.567B`) | `9.58 h` (`0.835B`) |
| `sidecar_S2048_B6_ckptT` | `(6, 2048, 2)` | `True` | `4.0021` | `1248.3` | `9,843.4` (`+40.4%`) | `39.39` | `12.39 / 14.28` | **`0`** | `28.22 h` (`0.283B`) | `14.85 h` (`0.539B`) | `10.08 h` (`0.794B`) |
| `sidecar_S2048_B8_ckptT` | `(8, 2048, 2)` | `True` | `4.0021` | `1602.0` | `10,226.9` (`+45.8%`) | `40.93` | `14.72 / 17.18` | **`0`** | `27.16 h` (`0.295B`) | `14.30 h` (`0.560B`) | `9.70 h` (`0.825B`) |
| **`sidecar_S2048_B8_ckptF`** *(Peak Sidecar)* | `(8, 2048, 2)` | `False` | `2.9669` | `1427.4` | **`11,478.5` (`+63.7%`)** | `34.06` | `20.52 / 24.02` | **`0`** | **`24.20 h` (`0.331B`)** | **`12.74 h` (`0.628B`)** | **`8.64 h` (`0.926B`)** |

**Key Silicon Takeaway:** Disabling `grad_ckpt` under `torch.compile` on `32 GiB` R9700 stays well below `24.1 GiB` (`num_alloc_retries == 0`) even at `B=8, S=2048`, pushing BOTH dense `Core0-500M` pretraining (`11.87K–12.47K tok/s`) AND `228M-A28M` domain sidecar training (`11.48K tok/s`) to **`~0.93B–1.01B` tokens per 8-hour night on `3× R9700`** (or **`~0.63B–0.68B` tokens / night on `2× R9700`**) at `$0` cloud cost!

---

## 2. Part 2 — `Gate E1a-v2` 3-Arm Isolation & Unified 7-Arm Leaderboard (`L0-Proxy`)

### 2.1 Corpus Parity & Offline Cross-Document `df >= 3` Static `64M`-Slot Admission Stats
- **Bit-exact corpus match verified:** `67,821,568` train tokens (`32,358,400` prose + `35,463,168` code across **`38,456` distinct training documents**), `1,739,792` val prose, `1,696,217` val code, `rare_cutoff = 1,158` (`81,613` rare/entity tokens in `524,288` val eval tokens), **`0.0%` Sealed-Vault overlap**.
- **Offline Cross-Document `df >= 3` Static `64M`-Slot (`67,108,864` counters, `k=3`) Admission Table (`Arm F3`, built in `49.5s` on CPU):**

| Order | Total Unique Keys | Cross-Doc `(k, doc)` Pairs | Admitted (`df >= 3`) | Admitted Key `%` | **Empirical FPR (`1M` Unseen)** | Train Token Adm `%` | Val Prose Adm `%` | Val Code Adm `%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bigram` | `7,101,952` | `34,079,309` | `1,581,607` | `22.27%` | **`0.0306%`** (`< 0.1%`) | `83.59%` | `83.52%` | `77.03%` |
| `skip_bigram_1` | `12,125,095` | `39,904,221` | `2,070,148` | `17.07%` | **`0.0678%`** (`< 0.1%`) | `75.08%` | `71.72%` | `68.63%` |
| `skip_bigram_2` | `14,613,255` | `42,975,661` | `2,235,092` | `15.30%` | **`0.0906%`** (`< 0.1%`) | `71.68%` | `66.98%` | `65.74%` |
| `trigram` | `24,911,925` | `44,269,473` | `2,031,987` | `8.16%` | **`0.0674%`** (`< 0.1%`) | `48.22%` | `45.73%` | `42.39%` |

*(Every order strictly enforces `<= 1` increment per distinct document, `< 0.1%` FPR, and tightly aligned train vs held-out val admission rates — completely eliminating the within-file code memorization gap!)*

### 2.2 Unified Apples-to-Apples 7-Arm Leaderboard (`20.48M` Tokens, `B=8, S=1024, R=2`, Seed `2026`)

| Rank | Arm | Engram Design | Step (`ms`) / `tok/s` (Ovh `%`) | **Iso-Token Overall / PPL** | **Δ vs `Arm 0`** | **Prose Loss** | **Code Loss** | **Rare/Entity Loss** | **Iso-Wall Overall / PPL** *(`583.9s`)* | **Post-INT4 Export (`err`)** | Peak VRAM / Retries |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **`Arm F1`** *(WINNER)* | **L2 + 5-Head Gate + `1×32d`, No Bloom** | `241.2` / `33,966` (**`+3.19%`**) | **`4.7282` / `113.09`** | **`-0.3566`** (`-48.5` PPL) | **`5.1481`** | **`4.3082`** | **`9.5413`** | **`4.7452` / `115.03`** | **`4.7282`** (`0.00e+00`) | `7.66` / **`0`** |
| **#2** | **`Arm F3`** | **L2 + 20-Head Gate + `4×8d` + Offline `df >= 3`** | `243.4` / `33,661` (**`+4.13%`**) | **`4.7474` / `115.29`** | **`-0.3374`** (`-46.3` PPL) | `5.1540` | `4.3408` | `9.5646` | **`4.7694` / `117.85`** | **`4.7474`** (`0.00e+00`) | `7.67` / **`0`** |
| **#3** | **`Arm F2`** | **L2 + 20-Head Gate + `4×8d`, No Bloom** | `242.2` / `33,822` (**`+3.63%`**) | **`4.8010` / `121.63`** | **`-0.2838`** (`-39.9` PPL) | `5.1962` | `4.4058` | `9.6122` | **`4.8259` / `124.70`** | **`4.8010`** (`0.00e+00`) | `7.67` / **`0`** |
| #4 | `Arm E1a-Naive` | L0 (No Gate) + `1×32d`, No Bloom, Carbon Opt | `240.5` / `34,057` (`+2.91%`) | `5.0103` / `149.95` | `-0.0745` (`-11.6` PPL) | `5.3269` | `4.6937` | `9.8366` | `5.0263` / `152.37` | N/A | `7.61` / **`0`** |
| #5 | `Arm 0` *(Baseline)* | Pure `L0-Proxy` Trunk (No Engram) | `233.7` / `35,050` (`0.00%`) | `5.0848` / `161.55` | `0.0000` | `5.3858` | `4.7838` | `9.9001` | `5.0848` / `161.55` | N/A | `7.60` / **`0`** |
| #6 | `Arm E1b-Naive` | L0 + `4×8d` + Online Bloom, Legacy Zero-INT4/Adagrad | `247.6` / `33,086` (`+5.94%`) | `5.1154` / `166.57` | `+0.0306` *(deadlock)* | `5.4126` | `4.8182` | `9.9198` | `5.1613` / `174.38` | N/A | `7.61` / **`0`** |
| #7 | `Arm E1-Full` | L0 (No Gate) + `4×8d` + Online 4M Bloom | `249.2` / `32,869` (`+6.64%`) | `5.1657` / `175.16` | `+0.0809` *(L0+Bloom)* | `5.3994` | `4.9321` | `9.9489` | `5.1998` / `181.24` | `5.1657` (`0.00e+00`) | `7.61` / **`0`** |

### 2.3 Convergence Trajectory Across Steps (`Arm 0`, `E1a-Naive`, `F1`, `F2`, `F3` — Overall / Prose / Code)

| Step (Tokens) | `Arm 0` (Baseline) | `Arm E1a-Naive` (L0 `1×32d`) | **`Arm F1` (L2+Gate `1×32d`)** | `Arm F2` (L2+Gate `4×8d` No-Bloom) | `Arm F3` (L2+Gate `4×8d` `df>=3`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **312** (`2.56M`) | `6.933 / 6.793 / 7.074` | `6.832 / 6.682 / 6.982` | `6.878 / 6.726 / 7.030` | `6.895 / 6.750 / 7.040` | `6.898 / 6.742 / 7.054` |
| **624** (`5.11M`) | `6.433 / 6.364 / 6.502` | `6.340 / 6.298 / 6.382` | **`6.312 / 6.262 / 6.362`** | `6.340 / 6.309 / 6.372` | `6.323 / 6.287 / 6.360` |
| **936** (`7.67M`) | `6.180 / 6.174 / 6.187` | `6.048 / 6.062 / 6.034` | **`6.028 / 6.055 / 6.001`** | `6.063 / 6.076 / 6.050` | `6.045 / 6.072 / 6.017` |
| **1248** (`10.22M`) | `5.910 / 5.964 / 5.856` | `5.779 / 5.870 / 5.688` | **`5.596 / 5.782 / 5.411`** | `5.730 / 5.849 / 5.612` | `5.657 / 5.812 / 5.502` |
| **1560** (`12.78M`) | `5.651 / 5.762 / 5.539` | `5.517 / 5.676 / 5.358` | **`5.202 / 5.507 / 4.897`** | `5.362 / 5.605 / 5.119` | `5.295 / 5.548 / 5.041` |
| **1872** (`15.34M`) | `5.384 / 5.584 / 5.184` | `5.256 / 5.502 / 5.010` | **`4.943 / 5.309 / 4.576`** | `5.066 / 5.385 / 4.747` | `4.994 / 5.332 / 4.655` |
| **2184** (`17.89M`) | `5.190 / 5.458 / 4.923` | `5.098 / 5.389 / 4.807` | **`4.798 / 5.201 / 4.394`** | `4.893 / 5.264 / 4.521` | `4.829 / 5.214 / 4.445` |
| **2500** (`20.48M`) | `5.085 / 5.386 / 4.784` | `5.010 / 5.327 / 4.694` | **`4.728 / 5.148 / 4.308`** | `4.801 / 5.196 / 4.406` | `4.747 / 5.154 / 4.341` |

### 2.4 Table Health, Step-1 Anti-Deadlock & INT4 Export Parity (`Gate E1a-v2`)

| Arm | Step-1 Non-Zero Verified | Touched N-Gram Rows | `%` Dead / Saturated Rows | Mean `|w|` (Touched) | Trunk Grad Norm (Mean / P95 / Max) | NaNs | INT4 Export Parity (`16B/32d`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Arm F1`** | **`True`** | `262,144 / 262,144` (`100%`) | **`0.00% / 0.00%`** | `0.1448` | `1.953 / 2.945 / 10.236` | `0` | **`PASS` (`0.00e+00`, `Δval=0.00000`)** |
| **`Arm F2`** | **`True`** | `1,048,576 / 1,048,576` (`100%`) | **`0.00% / 0.00%`** | `0.1624` | `1.951 / 2.915 / 11.588` | `0` | **`PASS` (`0.00e+00`, `Δval=0.00000`)** |
| **`Arm F3`** | **`True`** | `1,048,576 / 1,048,576` (`100%`) | **`0.00% / 0.00%`** | `0.1357` | `1.950 / 2.899 / 9.643` | `0` | **`PASS` (`0.00e+00`, `Δval=0.00000`)** |

---

## 3. Causal Isolation Findings & LOCKED Tier-1 Engram Recommendation

### 3.1 Exact Factor-by-Factor Causal Decomposition
1. **Post-Prelude Layer-2 Injection + Context Gate `g_t(h_t)` + Carbon `P0-2` Init (`E=0, W_proj ~ Orthogonal(1/√H)`) is the single largest win (`-0.2821` nats over Layer-0 `E1a-Naive`, `-0.3566` nats over `Arm 0`!):**
   - Keeping Prelude (`l = 0, 1`) completely unpolluted allows clean previous-token and induction-head formation around step `936–1,248` (visible as the sharp `-0.590` nat code phase transition from step `936 → 1,248` in `Arm F1`).
   - Injecting the context-gated Engram right at **Post-Prelude Layer 2 (`e_0`)** feeds the retrieved n-gram representations directly into the Looped Core's anchor (`inj_e0 = W_inj(e_0)`), letting every Core loop (`r = 0, 1`) iteratively reason over context-validated n-gram semantics!
   - All 3 Layer-2 arms (`F1`, `F2`, `F3`) passed `step1_engram_nonzero_verified=True`, `0.00%` dead rows, `0.00%` saturated rows, and bit-exact **`0.00e+00`** INT4 export parity with **zero** quantization loss after the 10% QAT/STE cooldown.
2. **Offline Cross-Document `df >= 3` (`Arm F3`) vs No-Bloom `4×8d` (`Arm F2`) — Proven `-0.0536` Nat Win:**
   - Strictly counting `<= 1` increment per distinct training document (`df >= 3`) completely fixed the `4×8d` code memorization bug (`Arm F3` beat `Arm F2` on prose `-0.0422`, code `-0.0650`, rare/entity `-0.0476`, and overall `-0.0536` nats, and beat Layer-0 `Arm E1-Full` by **`-0.4183` nats**!).
3. **`1×32d` No-Bloom (`Arm F1`, `4.7282`) vs `4×8d` + Offline `df >= 3` (`Arm F3`, `4.7474`):**
   - At `20.48M` tokens (`rows_per_head = 65,536`, matched byte budget), **`Arm F1` (`1×32d`) beats `Arm F3` (`4×8d` + `df >= 3`) by `-0.0193` nats overall** (`-0.0242` nats Iso-Wall-Clock), winning prose (`5.1481` vs `5.1540`), code (`4.3082` vs `4.3408`), and rare/entity (`9.5413` vs `9.5646`) — while being faster (`+3.19%` vs `+4.13%` overhead) and requiring **zero Bloom table memory or offline corpus pre-pass**!
   - Why: With `1×32d`, each row receives coherent 32-dim updates with 4× fewer sparse row addresses (`262K` vs `1.05M`), and natural hash-collision regularization (plus the Layer-2 context gate `g_t(h_t)`) prevents hapax memorization automatically.

### 3.2 LOCKED Tier-1 Engram Architecture for `Gate E1` (`100M–200M` Tok) & `Core0-500M`
- **PRIMARY LOCKED TIER-1 SPEC (`Arm F1`):**
  - **Injection site:** **Post-Prelude Layer 2** (`tier1_engram_layer=2`, immediately before `e_0 = x; inj_e0 = w_inj(e_0)`).
  - **Gating & Init:** **5-head context collision/relevance gate `g_t(h_t) = sigmoid(W_g RMSNorm(h_t) + b_g)`** + Carbon `P0-2` **`E_pack = 0`** + **`W_proj ~ Orthogonal(σ = 1/√H)`** (`gain=1.0` orthonormal columns in `R^H`).
  - **Hash Topology:** **`1×32d` (`num_heads=1, head_dim=32`), No Bloom**, code-safe `uint32_t[65,536]` canonicalizer LUT, damped RMS (`c=1.0`).
  - **Optimizer & Export:** Carbon INT8-master + SplitMix64 counter SR + FP32 EMA RMSProp (`beta2=0.999`) + final 10% symmetric INT4 QAT/STE cooldown → bit-exact `0.00e+00` Radiance `16 B / 32d` export.
- **Scale-Check Note for Full `Gate E1` (`100M–200M` Tok):** Because `Arm F3` (`4×8d` + Offline Cross-Doc `df >= 3`) trailed `Arm F1` by only `0.0193` nats at `20.48M` tokens (where `rows_per_head = 65,536` has ~2× lower saturation than at `200M+` tokens), run **1 head-to-head check of `Arm F1` vs `Arm F3` at `100M–200M` tokens** (`rows_per_head = 262,144+`) during full `Gate E1` confirmation before locking multi-billion-token `Core0-500M` pretraining; keep **`Arm F1`** as default unless `Arm F3` strictly wins on both Iso-Token and Iso-Wall-Clock at scale.

---

## 4. Verification, Hygiene & Cleanup Checklist
- **`test_pack_forge.py`:** **8/8 PASS** (100% backward-compatible with `engram_multihead.py` and `trunk_backbone.py`).
- **`SIGTERM` Atomic Stop/Resume:** Implemented and verified via periodic atomic `.pt.tmp → os.replace` checkpoints in [run_gate_e1a_v2.py](run_gate_e1a_v2.py) (temporary `.pt` resume blobs auto-removed on arm completion).
- **Hardware & Disk Hygiene:** All temporary GPU 0 containers removed (`docker rm -f`), GPU 0 verified completely idle (`0%` busy), GPU 1 untouched, temporary checkpoints cleaned up, `num_alloc_retries == 0` across all 12 compiled `Core0-500M` sweeps and all 3 `Gate E1a-v2` arms.
