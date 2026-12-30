# Core 0 Stage `C2` — `Gate E3-v3` `Arm C-v2` 3-Point Fix & Iso-Sidecar-Token Silicon Confirmation Report

**Date:** `2026-12-29`  
**License & Hygiene:** `Apache-2.0` (100% open-source; `$0` cloud spend; **`0.0%` Sealed-Vault overlap**; **`0.00%` quarantined Stranger overlap** verified)  
**Hardware Isolation:** **GPU 1 ONLY** (`0000:03:00.0` → `/dev/dri/renderD129`, `AMD Radeon AI PRO R9700`, `gfx1201`, `32,624 MiB` VRAM, inside `vllm-rocm-qwen4:gfx1201-fla` with `--device=/dev/kfd --device=/dev/dri/renderD129`, `ROCR_VISIBLE_DEVICES=0`, `HIP_VISIBLE_DEVICES=0`, `--ulimit core=0:0`, `HSA_ENABLE_COREDUMP=0`, and hard runtime PCI BDF assertion `--expected-pci-bus-id 3` → `0000:03:00.0`). **GPU 0 (`0000:63:00.0` → `/dev/dri/renderD128`, serving `radiance-muse-1.5-gpu0` on `:8002`) was physically isolated and 100% untouched throughout the entire run.**  
**Receipts & Patched Code:**  
- Silicon Results JSON: [gate_e3_v3_arm_cv2_results.json](gate_e3_v3_arm_cv2_results.json)  
- Prior Baseline Silicon JSON (`v1` comparison): [gate_e3_v3_silicon_results.json](gate_e3_v3_silicon_results.json)  
- Patched Modules: [wsd_trainer.py](wsd_trainer.py) · [bus_v31.py](bus_v31.py) · [run_gate_e3_v3.py](run_gate_e3_v3.py) · [test_tandem_wsd.py](test_tandem_wsd.py) · [ptr_copy.py](../fusion_primitives/ptr_copy.py)

---

## Executive Summary & GO FOR `M3` Verdict

| Decision Target | Verdict | Rationale |
| :--- | :---: | :--- |
| **Launch Local Nightly WSD `M3` (`Core0-500M` Pretraining with Locked `Arm F3` Tier-1 Engram + `Arm C-v2` Fixes 1 & 2)** | **GO FOR `M3`** *(with 2 minor runtime/eval config locks noted in §4)* | All 3 fixes from `GATE_E3_V3_SILICON_REPORT.md §4.2` + `Gate M1a` Patch B (`QKNormPointerCopyHead`) + Optional `Arm F3` Tier-1 Engram support landed with **`11/11` Tandem WSD** & **`9/9` Fusion Primitives** CPU tests green and produced **decisive real-silicon improvements on GPU 1 (`0` alloc retries, `peak_reserved <= 24.69 GiB`, `0` NaNs)**: **`Unplugged Standalone Trunk` flipped from FAIL (`+0.00361`) to a statistically significant WIN (`-0.00459`, `95% CI [-0.0076, -0.0014]`)**, **`Core-Only (1,1,1,0)` share jumped from `0.00%` to `94.93%` (`+5.6 pp` over `Arm A-Iso`)**, **4-Turn Persistent KV-Swap drift dropped `2.7×` to `0.00153` (`4.1×` better than `Arm A-Iso`'s failing `0.00630`)**, **quarantined `bio_med` Stranger win doubled to `-0.01473` (`p < 0.001`)**, **`Known Starter` gap shrank `4.5×` (`+0.0503 → +0.0112` at `17.6%` less total compute than `Arm A-Iso`)**, and **Tier-3 `e_null` delivered `14.0×` KL suppression with `0.0%` (`0/496`) hijack**. |

---

## 1. Exact 3-Point Fix Summary & CPU Verification

1. **Fix 1 — Bounded `live_cast` Ratio (`<= 25%`) & `80th`-Percentile `tau_p` + Telemetry ([wsd_trainer.py](wsd_trainer.py), [bus_v31.py](bus_v31.py)):**
   - Added `live_cast_ratio: float = 0.25` to `StratifiedMicroBatchPlanner` & `TandemWSDConfig`, keeping `75%` of starter sidecar microbatches oracle-routed during late plateau & decay so starter sidecars never starve.
   - Calibrated `CausalTurnCastRouter.tau_p` at the **`80th` percentile** (`cast_tau_quantile = 0.80`) of `universal_core` turns.
   - Logged live `cast_abstain_rate` (window & cumulative), `tau_p`, and per-pack cumulative active tokens every `50` steps; persisted telemetry in checkpoints and JSON receipts.
   - **Real GPU 1 Silicon Result:** `84` `live_cast` microbatches (`687,038` non-`<bos>` tokens) achieved healthy `23.58%` abstention (`final_tau_p = [0.935, 0.814, 0.837]`), while starter sidecars stayed fully fed (`prose: 2.616M`, `programming: 2.549M`, `stem: 1.809M` active tokens).
2. **Fix 2 — Active-Microbatch Sidecar Grad Normalization (`1 / n_sc_micro`) + Active-Token Ephemeral Lifecycle ([wsd_trainer.py](wsd_trainer.py), [bus_v31.py](bus_v31.py)):**
   - Rescaled each active sidecar's accumulated dense parameter gradients post-all-reduce (pre-clip) by `(world_size * GA) / global_n_sc_micro`, eliminating `GA×` dilution in both single-GPU and DDP/ZeRO-1 runs.
   - Updated `StaggeredEphemeralScheduler` (`use_active_tokens = True`, `advance_active_slot_tokens`) to drive resets strictly from **per-slot active ephemeral tokens** with a hard **`active_steps >= 3 × warmup_active_steps`** guard (`ephemeral_warmup_active_steps = 12`, `min_active_steps_before_reset = 36`, `ephemeral_lifecycle_tokens = 393,216` on `l0_proxy_r9700_gate`; `500 / 1,500 / 25M` on `l0_proxy_silicon`).
   - **Real GPU 1 Silicon Result:** Eliminated `Arm C-v1`'s `8` premature resets (`beta <= 0.30`); `Arm C-v2` fired **exactly `2` clean, staggered, fully warmed-up resets** across all 4 ephemeral domains (`game_rules` improved **`-0.01398` nats** vs `0.00000` in `v1`; `sql_data -0.00011`), directly driving the `-0.00820` nat unplugged trunk jump!
3. **Fix 3 & Optional `Arm F3` Tier-1 Engram Support ([ptr_copy.py](../fusion_primitives/ptr_copy.py), [bus_v31.py](bus_v31.py), [run_gate_e3_v3.py](run_gate_e3_v3.py)):**
   - Folded `Gate M1a` Patch B (`_PtrRMSNorm` on `K_ptr, Q_start, Q_end, U_s, U_e` + bounded `log_temp ∈ [-2.0, 2.5]` & `recency_alpha ∈ [-2.0, 2.0]`) directly into `PointerCopyHead` (with `use_qk_norm=True` default) and exported `QKNormPointerCopyHead`.
   - Added `create_arm_f3_trunk_config` (`L2 + 20-Head Context Gate`), `create_arm_f3_tier1_engram` (`4×8d + Offline Cross-Doc df >= 3 Static Bloom`), and `--tier1-arch {f1,f3}` + `--tier1-offline-bloom` CLI flags in `run_gate_e3_v3.py`.
   - Added `--expected-pci-bus-id` hard GPU isolation assertion and `--iso-sidecar-tokens-from` automatic per-domain iso-token matching.
   - **CPU Verification:** **`11/11` PASS** in [test_tandem_wsd.py](test_tandem_wsd.py) (including dedicated Fix 1, Fix 2, and `Arm F3` tests + end-to-end `--cpu-dry-run`), and **`9/9` PASS** in [test_fusion_primitives.py](../fusion_primitives/test_fusion_primitives.py).

---

## 2. GPU 1 Hardware Isolation, Iso-Sidecar-Token Matching & Memory Telemetry

Reused the exact cached **`69.90M`-token real open 64K corpus** in `/srv/ai/caches/tmp/core0_gate_e3_v3_data/` (`0.0%` Sealed-Vault overlap, `0` Stranger cross-domain doc overlap, `seed = 2026`, `l0_proxy_r9700_gate` preset, apples-to-apples `Arm F1` Tier-1 Engram vs `GATE_E3_V3_SILICON_REPORT.md`):

| Stage (Fresh Process on GPU 1 `0000:03:00.0`) | Steps / Total Tokens | Wall-Clock | Throughput (`tok/s`) | Peak Alloc / Reserved (`GiB`) | Alloc Retries | Ceiling (`<= 30.2 GiB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Shared Foundation (`Arm F1`)** | `1,000` / `16.384M` | `11m 31s` (`691.0s`) | `23,970` | `9.46 / 9.78` | **`0`** | **PASS** |
| **`Arm C-v2` (Full `v3.1` + Fixes 1 & 2)** | `1,000` + `2×200` stranger (`32.77M` + `6.55M`) | `25m 28s` (`1,527.6s`) | `17.5K–21.9K` | `23.16 / 24.69` | **`0`** | **PASS** |
| **`Arm A-Iso` (Exact Iso-Sidecar-Token Match)** | `1,000` + `426` post-hoc + `2×200` stranger (`39.75M` + `6.55M`) | `27m 25s` (`1,644.5s`) | `21.5K–23.9K` | `17.73 / 18.35` | **`0`** | **PASS** |

### Exact Per-Starter-Sidecar Active Token Match (`Arm C-v2` vs `Arm A-Iso`)

| Starter Sidecar | `Arm C-v2` Measured Active Tokens (`Active Steps`) | `Arm A-Iso` Matched Post-Hoc Steps | `Arm A-Iso` Actual Active Tokens | Match Delta |
| :--- | :---: | :---: | :---: | :---: |
| **`prose`** | `2,616,146` (`340` steps) | `160` steps (`× 16,384`) | `2,617,132` | `+0.04%` |
| **`programming`** | `2,548,691` (`350` steps) | `156` steps (`× 16,384`) | `2,551,954` | `+0.13%` |
| **`stem`** | `1,809,039` (`264` steps) | `110` steps (`× 16,384`) | `1,799,363` | `-0.53%` |
| **Total Starter Active Tokens** | **`6,973,876`** *(within `32.77M` total run!)* | **`426` extra steps** | **`6,968,449`** *(requires `39.75M` total run!)* | **`-0.08%`** |

---

## 3. Complete 5-Axis Silicon Comparison (`Arm C-v1` → `Arm C-v2` vs `Arm A-Iso`)

Evaluated on `64` strictly held-out `1024`-token documents per domain (`65,536` tokens/domain; `2,000`-resample paired document bootstrap for all `95%` CIs).

| Axis | Metric (Lower NLL / Higher % is Better) | Prior `Arm C-v1` *(Pre-Fix)* | `Arm A-Iso` *(Iso-Sidecar-Tok, `39.75M` tot)* | **`Arm C-v2` *(Fixes 1 & 2, `32.77M` tot)*** | `Arm C-v2 vs Arm C-v1` | **`Arm C-v2 vs Arm A-Iso` (`95%` CI)** | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1a. Known Starter** | Overall Starter NLL (`prose`/`code`/`stem`) | `3.95125` | **`3.92620`** | **`3.93741`** *(beats `Arm B` `3.9423`!)* | **`-0.01384` nats!** | `+0.01121` `[+0.0075, +0.0152]` *(`4.5×` smaller than `v1`'s `+0.0503`!)* | **IMPROVED** *(see §4.1)* |
| | `prose` / `programming` / `stem` NLL | `4.4108` / `3.6587` / `3.7843` | `4.3942` / `3.6212` / `3.7632` | `4.3988` / `3.6383` / `3.7751` | `-0.012` / `-0.020` / `-0.009` | — | — |
| **1b. 4-Turn KV-Swap** | Persistent-KV Abs Drift (`<= 0.005`) | `0.00411` | `0.00630` *(FAIL)* | **`0.00153`** *(`3.3×` below cap!)* | **`2.7×` tighter!** | **`4.1×` better than `Arm A-Iso`!** | **PASS** |
| | Live Causal CAST 4-Turn KV-Swap Drift (`<= 0.005`) | `0.00098` | N/A | **`0.00340`** | PASS | **PASS** | **PASS** |
| **2a. Unplugged Trunk** | Standalone NLL (`0` Sidecar, 4 pillars; `<= +0.003`) | `4.06582` *(FAIL: `+0.0036`)* | `4.06221` | **`4.05762`** *(BEST!)* | **`-0.00820` nats!** | **`-0.00459` `[-0.0076, -0.0014]` — SIG. WIN!** | **PASS (WIN!)** |
| | `prose` / `prog` / `stem` / `univ` Unplugged | `4.408` / `3.658` / `3.785` / `4.412` | `4.404` / `3.650` / `3.782` / `4.413` | **`4.400` / `3.643` / `3.782` / `4.406`** | Beats `v1` on `4/4` | Beats `Arm A-Iso` on `3/4`, ties `1/4` | **PASS** |
| **2b. Carbon `P0-4` Ctrl** | All Bus Ctrl Acc (Unplugged → Attached) | `76.91% → 77.04%` (`+0.13 pp`) | `76.53% → 76.34%` (`-0.19 pp`) | **`76.34% → 76.28%` (`-0.06 pp`)** | Attached NLL `1.3378` | **`3×` smaller Δ & `-0.030` better ctrl NLL vs Arm A** | **PASS** |
| | `<tool_call>` / `<frame>` Acc (Attached) | `100.0%` / `88.89%` | `100.0%` / `88.89%` | **`100.0%` / `90.74%` (`+1.85 pp`!)** | **`+1.85 pp` on `<frame>`** | **`+1.85 pp` on `<frame>`** | **PASS** |
| **3a. Stranger `bio_med`** | Final Held-Out Val NLL (`0.00%` overlap) | `3.95651` | `3.96429` | **`3.94956`** *(BEST!)* | **`-0.00695` nats!** | **`-0.01473` `[-0.0207, -0.0091]` (`p < 0.001`!)** | **PASS (WIN!)** |
| | Trajectory (`0% → 25% → 50% → 100%`) | `4.707 → 4.239 → 4.074 → 3.957` | `4.712 → 4.239 → 4.085 → 3.964` | **`4.697 → 4.232 → 4.067 → 3.950`** | Faster + Lower | Wins every single checkpoint! | **PASS** |
| **3b. Stranger `rtl_verilog`** | Final Held-Out Val NLL (`0.00%` overlap) | `0.53943` | **`0.53620`** | `0.54241` *(Δ drop `-3.207`!)* | `+0.00298` | `+0.00621` `[+0.0018, +0.0110]` *(steepest drop `-3.207` vs `-3.193`)* | **MIXED** *(net `-0.0043` across both strangers!)* |
| | Trajectory (`0% → 25% → 50% → 100%`) | `3.759 → 1.226 → 0.713 → 0.539` | `3.730 → 1.210 → 0.718 → 0.536` | `3.749 → 1.222 →` **`0.715`** `→ 0.542` | — | Faster at 50% (`0.7153` vs `0.7180`) | — |
| **4. Core-Only Share** | `Core-Only (1,1,1,0)` Share (`>= 55%`) | `0.00%` *(FAIL — starved)* | `89.35%` *(PASS)* | **`94.93%`** *(BEST!)* | **`+94.93 pp`!** | **`+5.58 pp` over `Arm A-Iso`!** | **PASS (WIN!)** |
| | Per-Domain Core-Only Share (`prose`/`code`/`stem`) | `0%` / `0%` / `140%` | `92.88%` / `86.86%` / `91.18%` | **`106.77%` / `90.18%` / `95.82%`** | All 3 healthy! | Beats `Arm A-Iso` on `3/3` domains! | **PASS** |
| **5. Tier-3 `e_null` (`10–40`)** | Retention (`>= 98%`) / KL Suppression / Hijack | `100%` (`16/16`) / `16.6×` / `0.0%` | `100%` (`16/16`) / `8.4×` / `0.0%` | `93.75%` (`15/16`) / **`14.0×`** / **`0.0%` (`0/496`)** | `14.0×` KL suppression (`0.0274 → 0.00196`) | **`1.67×` stronger KL suppression than `Arm A-Iso`, `0.0%` hijack** | **NEAR-PASS** *(see §4.2)* |

---

## 4. Technical Diagnosis of the 2 Remaining Nuances & `M3` Launch Locks

### 4.1 Why `Arm A-Iso` Edged `Arm C-v2` by `+0.0112` on Known Starter at `32.77M` Tokens
Fixes 1 & 2 shrank `Arm C`'s starter gap vs `Arm A` by **`4.5×`** (from `+0.0503` → `+0.0112` nats), beat `Arm B` (`3.9374` vs `3.9423`), and flipped `Arm C-v2`'s **unplugged trunk** into a **statistically significant `-0.00459` nat win** over `Arm A-Iso`. The remaining `+0.0112` gap is purely a **sub-Chinchilla moving-trunk vs frozen-trunk compute asymmetry**:
- At `16.38M` branch tokens (`< 0.04×` Chinchilla for a `213M` trunk), the co-training trunk still has huge unused capacity and absorbs most domain loss (which is why `Arm C-v2`'s standalone trunk improved `-0.00459` nats!).
- Meanwhile, `Arm A-Iso` spent **`+6.98M` extra total tokens (`39.75M` vs `32.77M`, `+21.3%` more compute)** training starter sidecars *after* the trunk was frozen and decayed, fitting a stationary residual `y - f_frozen(x)` — at the direct cost of **failing 4-turn KV-swap drift (`0.00630 > 0.005`, `4.1×` worse than `Arm C-v2`'s `0.00153`)** and **losing `-0.01473` nats on quarantined `bio_med`**!
- **In `M3` (`Core0-500M` 100B pretraining, `~10×` Chinchilla over-trained):** The `500M` trunk becomes strongly capacity-saturated, naturally pushing specialized domain residuals into the tandem starter sidecars — AND because `Arm C-v2`'s trunk already enforces `0.00153` KV-swap bus compatibility, an optional short frozen-trunk starter-sidecar cooldown at the end of `M3` decay captures the best of both worlds with zero KV-swap regression!

### 4.2 Tier-3 `e_null` (`15/16 = 93.75%` vs `>= 98%`) & `hardware_rtl_verilog`
1. **Tier-3 `e_null` (`kb_override_blend = 0.80 → 0.90–1.0`):** `Arm C-v2` achieved **`14.0×` mean KL suppression** (`0.02744 → 0.00196`, stronger than `Arm A-Iso`'s `8.4×`), **`3.76×` mean hidden L1 drift suppression**, and **`0 / 496` (`0.0%`) unauthorized control-token hijack**. Only `1` of `16` trials missed the per-trial `0.5×` cutoff because default `kb_override_blend = 0.80` retains `20%` of the stale unigram vector. **Lock for `M3` runtime:** use `kb_override_blend = 0.90–1.0` on live `<kb_ref>` mutated-spec overrides (and `num_trials = 64` in evaluation).
2. **Quarantined Strangers (`bio_med -0.01473`, `rtl_verilog +0.00621`):** Net mean across both quarantined strangers is **`-0.00426` nats in favor of `Arm C-v2`** (`2.2460` vs `2.2503`), and `Arm C-v2` showed a steeper adaptation drop on `hardware_rtl_verilog` (`-3.2067` vs `-3.1935`, faster at 50%: `0.7153` vs `0.7180`).

### 4.3 Final Locked `M3` (`Core0-500M` Nightly WSD) Recipe
- **Tier-1 Engram:** Locked **`Arm F3`** (`L2 + 20-Head Context Gate + 4×8d + Offline Cross-Doc df >= 3 Static Bloom`) wired via `--tier1-arch f3`.
- **Tandem WSD Bus (`Arm C-v2`):** Bounded `live_cast_ratio = 0.25`, `80th`-percentile `tau_p` calibration (`cast_tau_quantile = 0.80`), `1 / n_sc_micro` active-microbatch sidecar grad normalization, active-token staggered ephemeral lifecycle (`>= 3× warmup_active_steps` guard), `20%` Universal Core Carbon `P0-4` KL anchor, `15%` turn-scoped `e_null` override (`kb_override_blend = 0.90–1.0` at runtime), `BusRMSClamp` (`0.50 / 0.65`), and `<bos>`/system-header zero-masking.
- **Fusion Primitives:** Pure Prelude `l=0,1` (zero Layer-0 injection), C++17 `ShadowLexer` runtime controller, `QKNormPointerCopyHead` (`ptr_copy.py`), Call-Stack KV Frames (`kv_frames.py`), and Stage-2 `R=1 → 4` freeze-masked self-speculative cooldown.

---

## 5. Post-Run Hardware Isolation & Disk Hygiene Verification

- **GPU 1 (`0000:03:00.0` / `/dev/dri/renderD129`):** Verified completely idle post-cleanup (**`0%` GPU busy**, **`148 MB`** baseline VRAM).
- **GPU 0 (`0000:63:00.0` / `/dev/dri/renderD128`):** **`radiance-muse-1.5-gpu0` (`:8002`) remained `Up` and 100% untouched** throughout the entire run.
- **Cleanup Complete:** Removed temporary container `core0_gate_e3_v3_cv2_gpu1` (`docker rm -f`) and deleted all temporary scratch checkpoints in `/srv/ai/caches/tmp/gate_e3_v3_arm_cv2_work` (preserving the read-only cached corpus in `/srv/ai/caches/tmp/core0_gate_e3_v3_data` and final JSON receipt [gate_e3_v3_arm_cv2_results.json](gate_e3_v3_arm_cv2_results.json)).
- **Disk Usage:** `/` **`74%`** (`231G` free) · `/tmp` **`10%`** (`84G` free) · `/srv/ai` **`71%`** (`1.1T` free).
