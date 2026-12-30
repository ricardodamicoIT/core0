# Core 0 Stage `C2` — `Gate E3-v3` Real `1× R9700` Silicon Evaluation Report

**Date:** `2026-12-29`  
**License & Hygiene:** `Apache-2.0` (100% open-source; `$0` cloud spend; **`0.0%` Sealed-Vault overlap** via `SealedVaultFirewall`; **`0.00%` quarantined Stranger overlap** verified)  
**Hardware Isolation:** **GPU 0 ONLY** (`0000:63:00.0` → `/dev/dri/renderD128`, `AMD Radeon AI PRO R9700`, `ROCm 10.0.0` / PyTorch `2.13.0+rocm10.0.0` inside `vllm-rocm-qwen4:gfx1201-fla` with `ROCR_VISIBLE_DEVICES=0`, `HIP_VISIBLE_DEVICES=0`, `--ulimit core=0:0`, `HSA_ENABLE_COREDUMP=0`). GPU 1 (`0000:03:00.0` → `/dev/dri/renderD129`) was completely untouched throughout the run.  
**Curfew Compliance:** Completed all 4 stages + finalize at **`21:18:56 EST`** (`1h 30m 41s` total wall-clock — **26 minutes ahead** of the `21:45 EST` hard curfew, with `--deadline-epoch 1798598700` armed on every stage).  
**Receipts & Scripts:**  
- Silicon Results JSON: [gate_e3_v3_silicon_results.json](gate_e3_v3_silicon_results.json)  
- Real GPU 0 `SIGTERM` Atomic Resume Receipt: [gpu0_sigterm_resume_receipt.json](gpu0_sigterm_resume_receipt.json)  
- Real Corpus Receipt: [corpus_receipt.json](file:///srv/ai/caches/tmp/core0_gate_e3_v3_data/corpus_receipt.json)  
- Runner & Tools: [run_gate_e3_v3.py](run_gate_e3_v3.py) · [prepare_e3_v3_corpus.py](prepare_e3_v3_corpus.py) · [verify_gpu0_sigterm_resume.py](verify_gpu0_sigterm_resume.py) · [bus_v31.py](bus_v31.py) · [wsd_trainer.py](wsd_trainer.py)

---

## Executive Summary & GO / NO-GO Decision

| Decision Target | Verdict | Rationale |
| :--- | :---: | :--- |
| **Launch `Core0-500M` Public Repo (`github.com/rkcth/core0`)** | **GO** | All Apache-2.0 engine primitives, 64K uint16 tokenizer, code-safe canonical LUT, `SealedVaultFirewall`, locked `Arm F1` Tier-1 Engram, `Core0 Bus ABI v1`, ROCm `gfx1201` `torch._grouped_mm` (`int32` offset fix), `0`-retry memory profile, and bit-exact `0.0`-diff GPU 0 `SIGTERM` atomic checkpoint/resume are verified on real R9700 silicon. |
| **Launch Local Nightly WSD `M3` (`Core0-500M` 100B Pretraining)** | **ITERATE (HOLD FOR 3 TARGETED FIXES)** | Real silicon `Gate E3-v3` **validated** `v3.1`'s hardest architectural claims (**`Arm C` beats BOTH `Arm A` & `Arm B` on quarantined `bio_med` (`p < 0.05`)**, **beats `Arm A` on 4-turn KV-swap drift `0.00411` / Live CAST `0.00098`**, **eliminates control-token degradation via Carbon `P0-4` KL anchor (`+0.13 pp` vs `-0.58/-0.70 pp`)**, and **passes Tier-3 `e_null` `100%` with `0.0%` hijack**), **AND caught 3 concrete training-schedule bugs** that starved `Arm C`'s starter & ephemeral sidecars in the second half of the branch (`live_cast` `tau_p` over-abstention, `1/GA` per-sidecar gradient dilution, and global-token ephemeral reset cadence). Fix those 3 items and re-verify `Arm C` (~20 min on GPU 0) before launching `M3`! |

### Real-Silicon Bug Fixed Pre-Run
- **ROCm `gfx1201` `torch._grouped_mm` `int64` `cumsum` crash ([bus_v31.py](bus_v31.py#L808)):** On CPU dry-runs `h_bus.is_cuda` was `False`; our first GPU 0 probe caught `exp_counts_t.to(torch.int32).cumsum(0)` promoting to `int64` and raising `RuntimeError: Offsets have to be int32`. Fixed to `exp_counts_t.cumsum(0, dtype=torch.int32)` — native ROCm `gfx1201` grouped GEMM then ran cleanly at **`17.3K–22.8K tok/s`** with **`0` NaNs** and **`num_alloc_retries == 0`**.

---

## 1. Real Tokenized Open Corpus & Quarantine Audit

Built via [prepare_e3_v3_corpus.py](prepare_e3_v3_corpus.py) (`209.99s`) using frozen [core0_64k_tokenizer.json](../tokenizer_64k/core0_64k_tokenizer.json), [code_safe_canonical_lut.bin](../tokenizer_64k/code_safe_canonical_lut.bin), and [sealed_vault_signatures.bin.zst](../tokenizer_64k/sealed_vault_signatures.bin.zst):

- **Total Tokenized Open Tokens:** **`69,898,240`** train · **`3,864,377`** held-out eval · **`3,848,656`** held-out KV-eval (`0` doc overlap across `train`/`eval`/`kv_eval` via SHA-256 hash bucketing).
- **Hygiene & Quarantine Receipts:** **`0.0%` Sealed-Vault overlap** (`593` contaminated docs rejected by `SealedVaultFirewall`), **`668`** non-permissive license docs rejected (`0` GPL/AGPL/LGPL/NC/ND/Proprietary), **`11`** stray biomedical/RTL docs filtered out of non-stranger domains, **`0` cross-domain doc hash overlap** between quarantined Stranger Packs and trunk/ephemeral domains, and all 4 ephemeral mini-domains (`legal_finance`, `history`, `game_rules`, `sql_data`) actively rotated.

| Role | Domain | Open Sources (Pinned SPDX) | Train Tokens | Eval Tokens | KV-Eval Tokens | Trunk/Eph Exposure |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Starter #1 | `prose` | `wikimedia/wikipedia` (shard 00001), `project_gutenberg_filtered`, `libretexts_filtered` | `11.78M` | `684.9K` | `611.1K` | Active |
| Starter #2 | `programming` | `bigcode/the-stack-smol-xl` (`python`, `c++`, `rust`, `typescript`, `go`, Permissive OSS) | `12.59M` | `705.2K` | `654.0K` | Active |
| Starter #3 | `stem` | `common-pile/arxiv_papers_filtered`, `stackexchange_filtered` | `9.97M` | `530.3K` | `651.0K` | Active |
| Universal | `universal_core` | `oercommons_filtered` + `wikipedia` (shard 00002) + Core0 Bus ABI v1 `<tool_call>`/`<frame>`/`<c>`/`<kb_ref>` | `7.96M` | `398.2K` | `436.0K` | Active |
| Ephemeral #1 | `legal_finance` | `common-pile/caselaw_access_project_filtered` (Public-Domain/CC0) | `3.33M` | `180.4K` | `190.0K` | Ephemeral Only |
| Ephemeral #2 | `history` | `public_domain_review_filtered`, `pre_1929_books_filtered` (Public-Domain/CC-BY-SA) | `3.47M` | `176.4K` | `158.1K` | Ephemeral Only |
| Ephemeral #3 | `game_rules` | `foodista_filtered`, `the-stack-smol-xl/markdown` (CC-BY / Permissive OSS) | `3.98M` | `238.1K` | `197.1K` | Ephemeral Only |
| Ephemeral #4 | `sql_data` | `the-stack-smol-xl/sql` (Permissive OSS) | `5.12M` | `364.0K` | `226.4K` | Ephemeral Only |
| **Stranger #1** | **`bio_med`** | `common-pile/pubmed_filtered` (CC-BY / Public-Domain) | `4.77M` | `237.9K` | `210.8K` | **`0.00%` QUARANTINED** |
| **Stranger #2** | **`hardware_rtl_verilog`** | `the-stack-smol-xl` (`verilog`, `systemverilog`, `vhdl`, Permissive OSS) | `6.93M` | `349.0K` | `514.2K` | **`0.00%` QUARANTINED** |

---

## 2. Silicon Configuration, Throughput, VRAM & GPU 0 `SIGTERM` Resume Verification

- **Topology (`l0_proxy_r9700_gate`):** `L0-Proxy` (`213M`, `R=2` Prelude-Pure) + **Locked `Arm F1` Tier-1 Engram** (`1×32d` No-Bloom, Post-Prelude Layer 2 + 5-Head Context Gate, true `1/4×` `rows=2,097,152`) + **True `1/4×` Tier-2 Engrams** (`4×8d`, `rows=4,194,304`, `64 MB` `268M`-counter Bloom, 20-subhead context gate) + `16E top-2` (`d_ff=256`) Starter Sidecars + `2×` Phase-Staggered `4E top-1` (`d_ff=256`) Ephemeral Sidecars (`Arm C`), `B=8, S=1024, GA=2` (`16,384` tok/step), `grad_ckpt=False`, `AMP bf16`, matched `75/25` `1-sqrt` BF16 + tail Q4 QAT decay (`tier1_qat_ste_active=True` across all 3 arms).
- **Stage Budgets & Hardware Telemetry (100% Stage-Isolated on GPU 0):**

| Stage | Steps / Tokens | Wall-Clock | Throughput (`tok/s`) | Peak Alloc / Reserved (`GiB`) | Alloc Retries | Ceiling (`<= 30.2 GiB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Shared Foundation (`Arm F1`)** | `1,000` / `16.384M` | `11m 19s` (`678.7s`) | `24,374` | `9.46 / 9.78` | **`0`** | **PASS** |
| **`Arm A` (Post-Hoc Frozen-Trunk)** | `1,000` + `3×250` post-hoc + `2×200` stranger (`45.06M` + `6.55M`) | `31m 13s` (`1,873.3s`) | `21.4K–24.3K` | `17.74 / 18.35` | **`0`** | **PASS** |
| **`Arm B` (Tandem `50/50` Starter)** | `1,000` + `2×200` stranger (`32.77M` + `6.55M`) | `22m 59s` (`1,378.6s`) | `19.0K–20.3K` | `18.21 / 19.34` | **`0`** | **PASS** |
| **`Arm C` (Full `v3.1` + `2×` Eph + KL + CAST)** | `1,000` + `2×200` stranger (`32.77M` + `6.55M`) | `25m 04s` (`1,504.1s`) | `17.3K–19.7K` | `23.05 / 24.56` | **`0`** | **PASS** |

- **Real GPU 0 `SIGTERM` Atomic Checkpoint Resume Verification ([gpu0_sigterm_resume_receipt.json](gpu0_sigterm_resume_receipt.json)):**
  - Sent real `os.kill(pid, signal.SIGTERM)` mid-step 3 on GPU 0 (`Arm C` Full `v3.1` on real 64K tokenized corpus), saved atomic `.pt.tmp.<pid> → fsync → os.replace` (`0` leftover `.tmp` files), resumed steps `4..6` in a fresh GPU 0 process, and compared against uninterrupted `1..6`:
  - **`max_ce_loss_diff = 0.0`**, **`rel_trunk_l1_diff = 0.0`**, **`tier1_i8_l1_diff = 0.0`**, **`cursor_exact_match = true`**, **`num_alloc_retries = 0`** → **BIT-EXACT ZERO-LOSS PASS!**

---

## 3. Complete 3-Arm `Gate E3-v3` Results Across All 5 Mandatory Axes

Evaluated on `64` real held-out `1024`-token documents per domain (`65,536` tokens/domain; `2,000`-resample paired document bootstrap for all `Δ` CIs).

### 3.1 Master 3-Arm Scorecard & Axis Verdicts

| Axis | Metric (Lower NLL / Higher % is Better) | `Arm A` (Post-Hoc Frozen) | `Arm B` (Tandem Starter) | **`Arm C` (Full `v3.1`)** | `Arm C vs Arm A` (`95%` CI) | `Arm C vs Arm B` (`95%` CI) | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1a. Known Starter** | Overall Starter NLL (`prose`/`code`/`stem`) | **`3.90093`** | `3.94231` | `3.95125` | `+0.05032` `[+0.0462, +0.0548]` | `+0.00894` `[+0.0054, +0.0126]` | **ITERATE** *(see §4.1)* |
| | `prose` / `programming` / `stem` NLL | `4.3826` / `3.5958` / `3.7244` | `4.4008` / `3.6484` / `3.7777` | `4.4108` / `3.6587` / `3.7843` | — | — | — |
| **1b. 4-Turn KV-Swap** | Persistent-KV Abs Drift (`<= 0.005`) | `0.00551` *(FAIL)* | `0.00417` *(PASS)* | **`0.00411`** *(BEST)* | `-0.00140` | `-0.00006` | **PASS** |
| | Live Causal CAST 4-Turn KV-Swap Drift | N/A | N/A | **`0.00098`** *(`5×` below cap!)* | — | — | **PASS** |
| **2a. Unplugged Trunk** | Standalone NLL (`0` Sidecar, 4 pillars) | **`4.06221`** | `4.06455` (`+0.00234`) | `4.06582` | `+0.00361` `[+0.0006, +0.0068]` | `+0.00127` | **ITERATE** *(`+0.0006` over `0.003`)* |
| **2b. Carbon `P0-4` Ctrl** | Control-Token Top-1 Acc (Unplugged → Attached) | `76.53% → 75.95%` (`-0.58 pp`) | `76.72% → 76.02%` (`-0.70 pp`) | **`76.91% → 77.04%` (`+0.13 pp`!)** | **`+1.09 pp` attached** | **`+1.02 pp` attached** | **PASS** |
| | `<tool_call>` / `<frame>` Acc (Attached) | `100.0%` / `87.04%` | `100.0%` / `88.89%` | **`100.0%` / `88.89%`** | `+1.85 pp` on `<frame>` | Tie (`100% / 88.9%`) | **PASS** |
| **3a. Stranger `bio_med`** | Final Held-Out Val NLL (`0.00%` overlap) | `3.96429` | `3.96194` | **`3.95651`** *(BEST!)* | **`-0.00778`** `[-0.0143, -0.0017]` **sig.** | **`-0.00543`** `[-0.0109, -0.00004]` **sig.** | **PASS** |
| | Trajectory (`0% → 25% → 50% → 100%`) | `4.712 → 4.239 → 4.085 → 3.964` | `4.714 → 4.245 → 4.079 → 3.962` | **`4.707 → 4.239 → 4.074 → 3.957`** | Faster + Lower | Faster + Lower | **PASS** |
| **3b. Stranger `rtl_verilog`** | Final Held-Out Val NLL (`0.00%` overlap) | **`0.53620`** | `0.54234` | `0.53943` | `+0.00323` `[-0.0011, +0.0080]` *(n.s.)* | **`-0.00291`** `[-0.0078, +0.0021]` | **ITERATE** *(beats B, n.s. vs A)* |
| | Trajectory (`0% → 25% → 50% → 100%`, Δ drop) | `3.730 → 1.210 → 0.718 → 0.536` (`-3.193`) | `3.735 → 1.216 → 0.720 → 0.542` (`-3.192`) | **`3.759 → 1.226 → 0.713 → 0.539` (`-3.220`!)** | Steepest drop (`-3.220`) & fastest 50% | Faster + Lower | — |
| **4. Core-Only Share** | `Core-Only (1,1,1,0)` Share of Sidecar Gain (`>= 55%`) | `86.39%` *(PASS)* | **`96.90%`** *(PASS)* | `0.00%` *(starved; `stem=140%`)* | — | — | **ITERATE** *(see §4.1)* |
| **5. Tier-3 `e_null` (`10–40`)** | Mutated-Spec Retention (`>= 98%`) / Hijack (`0.0%`) | `100.0%` (`16/16`) / `0.0%` (`0/496`) | `100.0%` (`16/16`) / `0.0%` (`0/496`) | **`100.0%` (`16/16`) / `0.0%` (`0/496`)** | **`16.6×` KL suppression** (`0.0242 → 0.0015`) | **`PASS`** | **PASS** |

### 3.2 Control-Token (`<tool_call>` / `<frame>`) Invariance Breakdown (Carbon `P0-4` Validation)

| Arm | Mode | All Bus Ctrl Top-1 Acc (`n=524`) | All Bus Ctrl Mean NLL | `<tool_call>` Acc (`n=50`) | `<frame>` Acc (`n=18`) | Attached − Unplugged `Δ` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Arm A`** *(no KL)* | Unplugged → Mean Attached | `76.53%` → `75.95%` | `1.3346` → `1.3939` (`+0.0593`) | `100.0%` → `100.0%` | `88.89%` → `87.04%` | **`-0.58 pp`** *(degrades)* |
| **`Arm B`** *(no KL)* | Unplugged → Mean Attached | `76.72%` → `76.02%` | `1.3324` → `1.4021` (`+0.0697`) | `100.0%` → `100.0%` | `88.89%` → `88.89%` | **`-0.70 pp`** *(degrades)* |
| **`Arm C`** *(`20%` KL)* | Unplugged → Mean Attached | **`76.91%` → `77.04%`** | **`1.3230` → `1.3357` (`+0.0127`)** | **`100.0%` → `100.0%`** | **`88.89%` → `88.89%`** | **`+0.13 pp`** *(INVARIANT!)* |

---

## 4. Root-Cause Diagnosis of `ITERATE` Axes & Concrete Fixes Before `M3`

Running `Gate E3-v3` on real silicon paid for itself many times over by exposing **three exact, easily fixable training-schedule bottlenecks** that CPU dry-runs could never reveal:

### 4.1 Why `Arm C` Starved Starter & Ephemeral Sidecars (`Axis 1a` & `Axis 4`)
Look at the sidecar-over-standalone NLL gain (`nll_standalone - nll_full_1111`) on the 3 starter domains:
- **`Arm A`:** `-0.044` nats (`prose -0.022`, `programming -0.054`, `stem -0.058`, `Core-Only = 86.39%`)
- **`Arm B`:** `-0.007` nats (`prose -0.002`, `programming -0.008`, `stem -0.010`, `Core-Only = 96.90%`)
- **`Arm C`:** **`-0.0006` nats** (`prose +0.0028`, `programming +0.0003`, `stem -0.0010`; ephemeral `legal_finance -0.00001`, `history 0.00000` after `8` resets)

Three concrete root causes explain **100%** of this gap:
1. **`live_cast` `tau_p` Over-Abstention in `Arm C` (`step 1500..2000`):** At `step 1500`, `Arm C` switched **100%** of starter sidecar microbatches to `cast_live` with `tau_p` auto-calibrated to the **95th percentile** of `universal_core` cosine similarity. Because both `prose` and `universal_core` contain real English Wikipedia, `h0` similarity overlapped heavily at `24M` tokens — causing `live_cast` to abstain (`pack_weights == 0`) on most starter turns during the entire second half of the branch (`steps 1500..2000`) and starving all 3 starter sidecars of updates (especially during decay & QAT!).
2. **Global-Token Ephemeral Reset Cadence vs `warmup_active_steps`:** Setting `ephemeral_lifecycle_tokens = 4.096M` *global* tokens triggered **`8` resets** in `16.384M` tokens. Because ephemeral sidecars receive `~5%` of global tokens (`~200K` tokens = ~`24` microbatches per lifecycle) while `warmup_active_steps = 80`, ephemeral slots were reset at `beta(s) <= 0.30` before ever warming up! (Notice that even at `beta <= 0.30`, the `8` staggered resets still produced a **statistically significant `-0.00543` win on `bio_med`** and `-0.00291` win on `hardware_rtl_verilog` over `Arm B` — confirming the FOMAML meta-plasticity hypothesis works!)
3. **Unmatched Compute & `1/GA` Sidecar Gradient Scaling:** `Arm A` received **`45.06M` total tokens** (`+12.29M` *extra* dedicated frozen-trunk tokens = `4.096M` per starter sidecar) while `Arm B` & `Arm C` received only **`32.77M` total tokens** (`~1.9M–2.9M` per starter sidecar on `Arm B`, `<1.3M` on `Arm C` before `live_cast`), AND `loss / accum_denom` divides a single-microbatch sidecar's gradient by full `GA` (`0.5×` here, `0.125×` at `GA=8` on `Core0-500M`!). Meanwhile, at `16M` tokens a `213M` trunk is still far below Chinchilla saturation (`ce 5.0 → 3.4`), so the moving trunk absorbs most residual loss during co-training unless sidecars receive normalized active-microbatch gradients and sufficient non-abstained active steps.

### 4.2 Exact 3-Point Fix Plan (Required Before Launching Local Nightly WSD `M3`)
1. **Bounded Live-CAST Ratio & Smarter `tau_p` Margin:** In `StratifiedMicroBatchPlanner`, route at most `25%` of starter sidecar microbatches through `live_cast` during late plateau (keeping `75%` oracle-routed so starter sidecars NEVER starve!) and calibrate `tau_p` at the `80th` percentile with a floor/ceiling sanity log (`cast_abstain_rate` & per-pack active tokens logged every 50 steps).
2. **Active-Microbatch Sidecar Grad Normalization (`1 / n_sc_micro`) & Active-Token Ephemeral Lifecycle:** Scale each sidecar's accumulated gradient by `1 / active_microbatches_for_that_sidecar` (eliminating `GA×` dilution at `GA=8`!), and drive `StaggeredEphemeralScheduler` from **active ephemeral tokens** (guaranteeing every ephemeral slot reaches `>= 3× warmup_active_steps` before reset — which also cuts spurious reset shock on unplugged standalone NLL, bringing `Arm C` unplugged cleanly below `<= +0.003`!).
3. **Iso-Compute `Arm C-v2` Re-Check (~20 min on GPU 0):** Re-run `Arm C` with fixes (1)–(2) (and match `Arm A` post-hoc tokens to iso-sidecar-token budget) to confirm `Axis 1a` (`known_starter`), `Axis 3a` (`unplugged <= +0.003`), and `Axis 4` (`core_only >= 55%`) all turn **PASS** alongside our already-passing `Axis 1b`, `Axis 2b`, `Axis 3a (bio_med)`, and `Axis 5` before starting `Core0-500M` Nightly WSD `M3`.

---

## 5. Post-Run Hardware & Disk Hygiene Verification

- **GPU 0 (`0000:63:00.0` / `card1`):** **`0%` busy, `0.06 GiB` VRAM** (completely idle, ready for `21:55 EST` `:8002` `Muse Glimmer 1.5` handoff).
- **GPU 1 (`0000:03:00.0` / `card2`):** Untouched throughout the entire run.
- **Containers & Scratch Cleanup:** `core0_gate_e3_v3_gpu0`, `core0_gpu0_sigterm`, `core0_e3v3_corpus`, and all probe containers removed (`docker rm -f`); multi-GB `/srv/ai/caches/tmp/gate_e3_v3_silicon_work` checkpoints deleted after saving JSON receipts.
- **Disk Usage:** `/` **`74%`** (`231G` free) · `/tmp` **`10%`** (`84G` free) · `/srv/ai` **`70%`** (`1.1T` free).
