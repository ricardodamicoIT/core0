# Stage C1 / P0 Pack-Forge Verification & Dual-Audit Report

**Date:** `2026-12-29`  
**License:** `Apache-2.0` (100% open-source; zero Sealed-Vault touch)  
**Hardware Execution Mode:** **Strict CPU-Only** (PyTorch `2.13.0` inside `vllm-rocm-qwen4:gfx1201-fla` with NO `--device` flags, `HIP_VISIBLE_DEVICES=""`, `CUDA_VISIBLE_DEVICES=""`, `--ulimit core=0:0`, `HSA_ENABLE_COREDUMP=0` — `0 B` VRAM touched on GPU 0 and GPU 1)  
**Reviewers:** Clean-context **Gemini Carbon High** (`agy --model gemini-4-carbon-high`) + **Amazon Ergo 1.0** (`pi --provider amazon-ergo --model global.amazon.ergo-1.0`) — ****

---

## 1. Deliverables Built Under `core0_lab/pack_forge/`

| File | Role & Enforced Carbon/Audit Invariants |
| :--- | :--- |
| [\_\_init\_\_.py](__init__.py) | Public Apache-2.0 exports for all Engram, Sidecar, Trunk, and hashing primitives. |
| [engram_multihead.py](engram_multihead.py) | **Tier-1 / Tier-2 Multi-Head Engram Table:** Code-safe static `uint32_t[65,536]` canonicalizer LUT (`decoded_utf8` / `sentencepiece` / `gpt2_byte_bpe`), `4`-head × `8d` hashing (`160d` total across 5 orders) + 2-bit saturating Bloom admission (`count >= 3`) with DDP counter sync, INT8 master weights + stateless SplitMix64 counter-based Stochastic Rounding + FP32 per-row EMA RMSProp (`β₂ = 0.999`, `ε = 1e-8`), damped RMS (`c = 1.0`), chunked symmetric INT4 (`[-7, +7]`, `16 B/32d` row) export + parity verifier, atomic-free deterministic FP64 segmented binary-tree DDP gradient sync, turn-scoped Tier-2 `e_pack → e_null` override (leaving Tier-1 bit-identical), and FP32 Layer-0 CAST Top-1/2 convex mixing (`prompt_mask` + RMS clamp). |
| [rezero_moe_sidecar.py](rezero_moe_sidecar.py) | **`Core0 Bus ABI v1` ReZero Dual-Hook MoE Sidecar:** `3` Looped Core sockets (`core_l2`, `core_l3`, `core_l4`) + `1` Late `Coda` readout (`coda_final`) totaling **`228.12M` total / `28.31M` active expert params (`29.94M` active total)** on `Core0-500M` (`H = 2,304`, `64K` `uint16` vocab) and configurable `L0-Proxy` (`H = 1,024`). Strictly fixed `α = 1.0` + zero-init `w_down` & `w_up_engram` only, strictly `0%` wing-dropout, DeepSeek-V3 sigmoid routing affinity (non-zero router gradients for both `top_k = 1` and `top_k >= 2`), loop-pinned routing across `r = 2..R`, FP32-pinned DDP-synced zero-centered aux-loss-free router biases, single-sort FP32-accumulated MoE dispatch, optional 20-head Engram context collision-rejection gate, and Radiance-native symmetric 4-bit group QAT STE cooldown toggle. |
| [trunk_backbone.py](trunk_backbone.py) | **Minimal `2+4+2` Looped Trunk Skeleton:** AMP-safe `RMSNorm`, FP32-pinned `RotaryEmbedding.inv_freq`, native `enable_gqa` `GroupedQueryAttention` with Loop-1 Shared-KV, `SwiGLUMLP`, gated loop-entry injection, `grad_ckpt` (`use_reentrant=False`) with frozen-trunk `dgrad` flow into all 4 sidecar sockets, and true `O(chunk_size * V)` analytic custom-autograd `chunked_factorized_ce_loss` (zero saved logit tensors, zero GPU-CPU sync stalls). |
| [profile_r9700.py](profile_r9700.py) | **Exact R9700 (`gfx1201`) Silicon Forward + Frozen-Trunk `dgrad` + `--grad-ckpt` Profiler:** Zipfian token generator + Bloom pre-warming for steady-state n-gram admission, proper mixed-precision FP32 master sidecar + `torch.amp.autocast(bfloat16)`, exact Pass-A/Pass-B `state_dict` snapshot isolation (`del opt_a` before Pass B, untimed verification step), honest Shared-KV analytical FLOPs model, hard `RuntimeError` enforcement of `num_alloc_retries == 0` and VRAM ceiling (`<= 32.0 GiB`), and checks across `PYTORCH_ALLOC_CONF` / `PYTORCH_HIP_ALLOC_CONF` / `PYTORCH_CUDA_ALLOC_CONF` (never combining `expandable_segments:True` with `empty_cache()`). |
| [test_pack_forge.py](test_pack_forge.py) | **8-Test CPU Unit & Adversarial Regression Suite** covering all Stage C1/P0 invariants plus every dual-audit regression (including real 2-rank CPU Gloo DDP `mp.spawn`, `torch.use_deterministic_algorithms(True)`, saved-tensor memory hook proof, AMP BF16 autocast, and full-dimension `--cpu-dry-run`). |

---

## 2. Dual Clean-Context Audit Findings & Verified Fixes

Both clean-context reviewers (**Gemini Carbon High** and **Amazon Ergo 1.0**) audited the initial implementation independently and uncovered critical P0/P1 defects that were all resolved and locked down with dedicated regression tests:

| Severity & Source | Defect Identified | Structural Fix Applied | Regression Test |
| :--- | :--- | :--- | :--- |
| **P0 (Carbon P0-1 / Ergo P1-5)** | `bfloat16` `ema_sq` with `β₂ = 0.999` mathematically cannot decay (`round_bf16(0.999·x) == x` for all normal BF16 `x > 0`), reproducing head-row freezing. | Stored `ema_sq` (and `row_scale`) in `torch.float32`, preserved across `.to(bfloat16)` via `_apply`, and lowered default `eps` to `1e-8`. | `test_02` (300-step 100× grad-drop decay proof) |
| **P0 (Carbon P0-2 / Ergo P1-5)** | Deterministic `torch.round` INT8 re-quantization deadlocks (`0` updates) once `max_abs >= 254·lr`; Step-0 zero grads falsely incremented `row_steps`. | Implemented stateless SplitMix64 counter-based Stochastic Rounding keyed on `(global_step, subtable_id, row_id, col_idx)`, skipped zero-grad rows before updating `row_steps`, and initialized `small_ternary` at `{-64, 0, +64}` (`init_scale / 64`). | `test_02` (400-step `max_abs=2.5, lr=1e-3` progress + zero-grad `row_steps==0`) |
| **P0 (Ergo P0-1)** | `ddp_sync_sparse_grads` sliced `pad_grads[: u_grads.numel()]` (`U * D`) instead of `pad_grads[: u_ids.numel()]` (`U`), crashing multi-rank DDP whenever `U < max_n` and `D > 1`. | Fixed slice bound to `n_rows = u_ids_c.numel()` and added optional `comm_device` for host-RAM tables under RCCL/NCCL. | `test_07` (real 2-rank Gloo DDP with `U_0 = 3 != U_1 = 1, D = 8`) |
| **P0 (Carbon P0-3 / Ergo P0-2)** | Early return in `get_coalesced_sparse_grad(sync_ddp=True)` when a rank had `0` admitted rows caused DDP collective deadlock / cross-subtable corruption. | Removed early return before `sync_ddp` so every rank always participates in the exact same collective sequence (with empty `[0]`/`[0, D]` tensors when needed). | `test_07` (Rank 0 has admitted trigrams while Rank 1 has `0` admitted trigrams) |
| **P0 (Carbon P0-4 / Ergo P1-9)** | `BloomAdmissionFilter` had no DDP synchronization, causing cross-rank forward divergence and `2W+1` global threshold inflation. | Added `BloomAdmissionFilter.sync_ddp()` and `MultiHeadEngramTable.sync_bloom_ddp()` all-gathering peer observations so all ranks hold bit-identical `packed_counters`. | `test_07` (Rank 0 count `2` + Rank 1 count `2` → global `4 >= 3` admitted & bit-identical on both ranks) |
| **P0 (Ergo P0-3 / Carbon P1-1)** | BF16 `Layer0CastPackRouter` weights (`[0.9, 0.1]` → sum `0.998535`) failed `mix_pack_deltas`'s `1e-4` convexity check; unmasked `h0.mean(dim=1)` leaked future assistant tokens. | `Layer0CastPackRouter.forward` always returns FP32 weights and supports `prompt_mask`; `mix_pack_deltas` renormalizes in FP32 with dtype-aware validation & optional `validate=False` fast path. | `test_06` (BF16 `[0.9, 0.1]` mixing + future-token perturbation invariance under `prompt_mask`) |
| **P0 (Ergo P0-4)** | `deterministic_segment_reduce` used `index_add_`, which is non-deterministic `atomicAdd` on CUDA/ROCm. | Replaced with atomic-free deterministic FP64 segmented binary-tree reduction (`O(log max_seg_len)` disjoint elementwise additions). | `test_06` (`torch.use_deterministic_algorithms(True)` + non-associative `[1e7, -1e7, 1.0]` permutation invariance) |
| **P0 (Carbon P0-5 / Ergo P1-7)** | Eager loop in `chunked_factorized_ce_loss` retained full `O(T · V)` FP32 `LogSoftmaxBackward0` tensors in autograd VRAM and forced a `.item()` sync. | Implemented exact analytic `_ChunkedFactorizedCELossFn(torch.autograd.Function)` saving only `(u_flat, embed_weight, t_flat, denom)` once (`0` saved logit tensors, device-side denominator). | `test_06` (`saved_tensors_hooks` proof `< 700 KB` vs `4.19 MB` logits + `< 1e-5` FP64 dense grad parity) |
| **P0 (Carbon P0-6 / Ergo P2-10)** | `RMSNorm` upcast `q, k` to FP32 while leaving `v` in BF16 under `torch.amp.autocast(bfloat16)`, crashing `scaled_dot_product_attention`. | Computed `(x_f32 * inv_rms * self.weight.float()).to(x.dtype)` in both `RMSNorm` and `_RMSNorm`. | `test_06` (`torch.amp.autocast("cpu", dtype=torch.bfloat16)` forward+backward + `grad_ckpt` parity) |
| **P0 (Carbon P0-7 / Ergo P1-1, P1-2)** | `.to(dtype=bfloat16)` downcast `expert_bias` (freezing at `±0.5`), `last_expert_load`, and `RotaryEmbedding.inv_freq` (long-context RoPE phase drift). | Stored `last_expert_load` as `torch.int64` and overrode `_apply` on `ReZeroMoELayer` & `RotaryEmbedding` to pin `expert_bias`, `alpha`, and `inv_freq` strictly to `torch.float32`. | `test_06` (600-step BF16 `expert_bias < -0.5` + exact 2048-pos BF16 RoPE parity) |
| **P0 (Carbon P0-8 / Ergo P1-18)** | `top_k == 1` evaluated `softmax([z_1]) == 1.0` with identically zero router gradient. | Switched to DeepSeek-V3 sigmoid affinity (`sigmoid(selected_logits)`, unnormalized for `top_k == 1`, normalized over `top_k` for `top_k >= 2`). | `test_06` (`SidecarConfig(top_k=1)` non-zero `router.weight.grad`) |
| **P0 (Carbon P0-9)** | Uniform random tokens in `profile_r9700.py` yielded `0.0%` Bloom admission (`16/17` subtables skipped backward & optimizer updates). | Replaced with Zipfian token sampler + Bloom pre-warming and hard runtime assertion `non_unigram_rows_updated > 0`. | `test_08` (`non_uni_rows = 96` on both `l0_proxy_213m` & `core0_500m`) |
| **P1s (Carbon & Ergo)** | GPT-2 byte-BPE `Ċ`/`ĉ` `.isalpha()` bug; `16× torch.where` MoE dispatch stalls & BF16 accum; un-synced `last_expert_load`; FP16 quantizer scale overflow & invalid nibble `15`; `e_null` DDP unused-param hazard; profiler `opt_a` VRAM leak, timed sync checks, `PYTORCH_ALLOC_CONF`, and `python -O` strippable `assert`. | Fixed every single P1 item across all 4 modules (`token_encoding`, single-sort FP32-accum MoE dispatch, DDP-synced zero-centered router biases, `_validate_fp16_scales`, nibble `<= 14` validation, bounded `e_null` + DDP anchor, `enable_gqa=True`, clean `opt_a` release & untimed verification, `RuntimeError` gfx1201 gates). | `test_01`–`test_08` (8/8 PASS) |

---

## 3. CPU Unit Test & Dry-Run Profiler Results (`8 / 8 PASS`)

Executed via:
```bash
docker run --rm --entrypoint python3 --ulimit core=0:0 \
  -e HSA_ENABLE_COREDUMP=0 -e HIP_VISIBLE_DEVICES="" -e CUDA_VISIBLE_DEVICES="" \
  -e GLOO_SOCKET_IFNAME=lo -e OMP_NUM_THREADS=16 \
  --user $(id -u):$(id -g) \
  -v /srv/ai/radiance-tests/inkling-official-586-development:/workspace -w /workspace \
  vllm-rocm-qwen4:gfx1201-fla -m unittest -v core0_lab.pack_forge.test_pack_forge
```

- **Result:** **`Ran 8 tests in 132.966s — OK (0 failures, 0 errors)`**
- **Open-Source Hygiene Scan:** `CLEAN` (0 issues across `core0_lab/pack_forge/`).

### Dry-Run Silicon Profiler & Analytical FLOPs (`R = 2`, `--grad-ckpt`, `64K` Vocab)

| Config | Trunk Params (`64K` Vocab) | Sidecar Total / Active Expert (Active Total) | Analytical FLOP/tok (`S=8` Dry-Run) | Analytical FLOP/tok (`S=2048` Silicon) | CPU Dry-Run (`B=1, S=8, R=2`, AMP `bf16`) | Non-Unigram Rows Updated | NaNs / Retries |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`l0_proxy_213m`** (`H=1,024`) | `123.85M` *(note: `212.88M` was legacy `202K` vocab)* | `51.06M` / `6.29M` (`7.02M`) | `0.89 GFLOP/tok` | **`1.07 GFLOP/tok`** | `base=2622.8 ms`, `engram=2320.0 ms`, `loss=9.7514` | `96` | `0 / 0` |
| **`core0_500m`** (`H=2,304`) | `467.65M` *(note: `525.35M` was legacy `202K` vocab)* | `228.12M` / `28.31M` (`29.94M`) | `3.64 GFLOP/tok` | **`4.00 GFLOP/tok`** *(+`~0.35` 10% KL replay → `~4.35`)* | `base=17648.6 ms`, `engram=18115.7 ms` (`+2.65%`), `loss=6.2342` | `96` | `0 / 0` |

---

## 4. Ready-to-Run GPU 0 Silicon Profiling Command (After `<c> v2` Finishes)

Once GPU 0 (`0000:63:00.0`) is free, run the live `R9700` silicon benchmark (enforcing `num_alloc_retries == 0`, `peak_reserved <= 32.0 GiB`, and Gate `E1` `< 8%` Engram overhead):

```bash
docker run --rm --entrypoint python3 --ulimit core=0:0 \
  -e HSA_ENABLE_COREDUMP=0 -e HIP_VISIBLE_DEVICES=0 \
  --device=/dev/kfd --device=/dev/dri/renderD128 \
  --group-add video --group-add render --user $(id -u):$(id -g) \
  -v /srv/ai/radiance-tests/inkling-official-586-development:/workspace -w /workspace \
  vllm-rocm-qwen4:gfx1201-fla \
  -m core0_lab.pack_forge.profile_r9700 \
  --device cuda --config both --batch-size 2 --seq-len 2048 --num-loops 2 \
  --enforce-e1-gate --json-out /workspace/core0_lab/pack_forge/r9700_silicon_profile.json
```
