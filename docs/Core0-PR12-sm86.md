# Core0 PR 12 — NVIDIA Ampere cross-check

1 January 2027 · [Upstream f5307af1](https://github.com/rkcth/core0/commit/f5307af18d54a7b8d1b003d90900e57ed594cfcd) · [PR 12](https://github.com/rkcth/core0/pull/12) · [Sidecar regression and candidate correction](https://github.com/ricardodamicoIT/core0/compare/f5307af18d54a7b8d1b003d90900e57ed594cfcd...2b05d1966145632449d4a7b60dc9c76eba322244)

**Scope.** Four RTX 3090 devices on one host, sm_86, PyTorch 2.5.1+cu124, CUDA 12.4, Triton 3.1.0, NCCL 2.21.5. Single-GPU numerical checks and a separate two-to-four-rank transport check. Disposable inputs and initialized weights. No official PilotBase weights, production corpus or benchmark score are represented in these measurements.

## Findings

- **Document isolation.** Swapping document A changed 1,047,524 of 1,048,576 logits in the 500M frozen path under CUDA BF16 autocast. With the candidate fix and masking enabled, zero logits changed. The smaller case also exercised an attached sidecar with Tier-2 enabled.
- **Gate R implementation check.** Changing future tokens left all prefix logits unchanged at R = 1, 2, 4, 8 and 16. The two implementations still differed at R = 1 in BF16. The tests below use initialized weights. The [full Gate R-Loop A/B run](https://github.com/rkcth/core0/blob/f5307af18d54a7b8d1b003d90900e57ed594cfcd/core0_lab/m3_train/gate_r_loop_ab.py) requires the trained 5B checkpoint and remains outside this report.
- **NCCL restore.** The four ranks reproduced the exported Tier-1 state exactly with local compatibility wrappers. A separate optimizer step on the original path reached a maximum sampled device usage of 17.36 GiB across the four GPUs. The corrected path still needs a memory measurement with the actual PilotBase.

[Four-commit sidecar comparison](https://github.com/ricardodamicoIT/core0/compare/f5307af18d54a7b8d1b003d90900e57ed594cfcd...870cf53b5ff07827afe8d7089a2d775763a2705e) · [Isolation test instructions and attention dispatch](https://github.com/ricardodamicoIT/core0/blob/870cf53b5ff07827afe8d7089a2d775763a2705e/core0_lab/sidecar_forge/EOD_ISOLATION.md)

## 1. Causal behavior and numerical agreement

R denotes the loop count, KV denotes keys and values, and NLL is the negative log-likelihood per token.

We ported [test_03b](https://github.com/rkcth/core0/blob/f5307af18d54a7b8d1b003d90900e57ed594cfcd/core0_lab/m3_train/test_phase2_upgrades_cpu.py#L435-L535) to compare the two-pass parallel teacher commit with exact sequential committed KV under identical inputs and weights per configuration. Seed 209, two sequences of 16 tokens, split at 8, eight KV layers. The suffix perturbation changes token IDs and Engram inputs. The prefix comparisons cover every logit in positions 0 through 7. In every reported row the changed suffix affected its own outputs, the prefixes stayed identical, and both paths remained finite.

### Original tiny geometry — CUDA BF16 native, automatic backend

| R | Parallel NLL | Sequential NLL | Absolute NLL difference | Max logit difference | Prefix change, both paths |
|---:|---:|---:|---:|---:|---:|
| 1 | 5.5462703705 | 5.5462799072 | 9.5367432e-6 | 3.662109e-4 | 0 |
| 2 | 5.5463762283 | 5.5463814735 | 5.2452087e-6 | 4.882812e-4 | 0 |
| 4 | 5.5464334488 | 5.5464076996 | 2.5749207e-5 | 1.464844e-3 | 0 |
| 8 | 5.5459337234 | 5.5460553169 | 1.2159348e-4 | 8.911133e-3 | 0 |
| 16 | 5.5454397202 | 5.5451827049 | 2.5701523e-4 | 2.252197e-2 | 0 |

### Same tiny geometry — CPU FP32 reference

| R | Parallel NLL | Sequential NLL | Absolute NLL difference | Max logit difference | Prefix change, both paths |
|---:|---:|---:|---:|---:|---:|
| 1 | 5.5463166237 | 5.5463166237 | 0.0000000e+0 | 2.980232e-8 | 0 |
| 2 | 5.5463876724 | 5.5463891029 | 1.4305115e-6 | 8.967891e-5 | 0 |
| 4 | 5.5463762283 | 5.5464062691 | 3.0040741e-5 | 1.154643e-3 | 0 |
| 8 | 5.5458950996 | 5.5461244583 | 2.2935867e-4 | 9.520030e-3 | 0 |
| 16 | 5.5453763008 | 5.5453162193 | 6.0081482e-5 | 2.269156e-2 | 0 |

**R=1 deserves its own numerical check.** The upstream CPU test requires both maximum absolute logit difference and absolute NLL difference below 1e-5. On native CUDA BF16, the NLL comparison passes and the logit comparison fails. Forced math also gives a maximum logit difference of 3.662109e-4, with absolute NLL difference 1.2397766e-5. Under CUDA autocast BF16 the two differences are 4.882812e-4 and 1.7166138e-5 respectively. Switching away from Flash alone did not restore the CPU tolerance. Keep exact prefix invariance separate from cross-implementation tolerance.

### Larger control — core0_500m geometry, CUDA BF16 native, automatic backend

| R | Parallel NLL | Sequential NLL | Absolute NLL difference | Max logit difference | Prefix change, both paths |
|---:|---:|---:|---:|---:|---:|
| 1 | 11.1897735596 | 11.1925754547 | 2.8018951e-3 | 4.785156e-2 | 0 |
| 2 | 11.1213169098 | 11.1322116852 | 1.0894775e-2 | 9.316406e-1 | 0 |
| 4 | 11.0952043533 | 11.1376476288 | 4.2443275e-2 | 1.456055e+0 | 0 |
| 8 | 11.1206417084 | 11.1581754684 | 3.7533760e-2 | 1.957031e+0 | 0 |
| 16 | 11.1939601898 | 11.1494159698 | 4.4544220e-2 | 1.968750e+0 | 0 |

At R=16, forcing math also yielded a sizeable absolute NLL difference of 0.04567623 with the prefix unchanged. The larger control uses untrained weights with 16 query heads, 4 KV heads, head dimension 128, vocabulary 65,536 and hidden width 2,304. These differences characterize this initialization and sequence only. Repeat the comparison on trained weights before making a model-quality decision. The exact sequential path is the reference when choosing a decoding contract.

### Observed attention operators

- With native grouped query attention on this stack, automatic dispatch used FlashAttention without the explicit document mask, including sequential decode with one query. With the boolean document mask, automatic dispatch selected the math backend. Forcing Flash or efficient attention for that masked probe returned “No available kernel”.
- The [second parallel pass](https://github.com/rkcth/core0/blob/f5307af18d54a7b8d1b003d90900e57ed594cfcd/core0_lab/pack_forge/trunk_backbone.py#L77-L146) executes its own chunked attention using einsum and softmax with explicit FP32 conversions. Calling the entire comparison a FlashAttention test would be misleading.
- The profiling sample for sequential decode was shortened to avoid profiler overhead after timeouts on wider exploratory runs. The reported numerical comparisons retained the full 16 tokens. The separate truncated-backpropagation check at k=4 yielded finite outputs, losses and gradients for all five R values.

## 2. End-of-document isolation

At R=2, replace document A and hold B constant, including its BOS. The tiny case uses 16 tokens with B starting at index 8. The larger case uses 32 tokens with EOS at index 15 and B starting at index 16. A nonzero Tier-1 table and an all-admitting Bloom filter let cross-boundary lookbacks affect the measurements.

With the EOS reset and document mask enabled, Engram outputs, hidden states and B logits all had max difference zero for the direct trunk in unfolded, parallel committed and sequential committed modes. Changing B itself and disabling the guard both produced nonzero differences. The four-rank sharded Engram also isolated B exactly.

**The frozen training path diverged.** [train_sidecar_pack.py](https://github.com/rkcth/core0/blob/f5307af18d54a7b8d1b003d90900e57ed594cfcd/core0_lab/sidecar_forge/train_sidecar_pack.py#L1976-L1992) calls [forward_frozen_trunk_with_sidecar](https://github.com/rkcth/core0/blob/f5307af18d54a7b8d1b003d90900e57ed594cfcd/core0_lab/sidecar_forge/sidecar_arch.py#L2198-L2269), which manually invokes the Engram and attention blocks. The upstream path omits the reset and the block mask even when the configuration enables document isolation. Masking the EOS-to-BOS loss target does not stop attention or n-gram lookbacks.

In the 500M geometry with Tier-1, CUDA BF16 autocast produced a maximum B logit difference of 2.703125, with 1,047,524 of 1,048,576 logits changed. Native BF16 produced a maximum difference of 2.6953125. Disabling Tier-1 still left a nonzero difference, consistent with a separate attention path.

### Fork verification

The [regression](https://github.com/ricardodamicoIT/core0/commit/1baaf5422444b4cf280c47283b22fb3f8eb92122) tests a frozen trunk, replay reference and sidecar with Tier-2 both disabled and enabled. The [candidate change](https://github.com/ricardodamicoIT/core0/commit/2b05d1966145632449d4a7b60dc9c76eba322244) honors the existing configuration, including calibration. Verify that `trunk.config.eod_doc_masking` is actually true in the exported configuration and restored model where isolation is intended.

On CPU the original tiny training path changed 2,048 of 2,048 B logits. Maximum differences were 0.0584466532 without Tier-2 and 0.0729497224 with Tier-2. The fork reduced both to zero. Mask-off controls were unchanged. The original Phase 2 test 02 passed. All 11 single-rank sidecar checks passed with a local uint32 serialization adapter for PyTorch 2.5.1. Stock serialization failed at checkpoint save in test 6. The focused isolation test requires no adapter.

### CUDA regression at the fork commit

We repeated the R=2 isolation checks with seed 101 on sm_86, changing only `sidecar_arch.py` in a fresh copy of the upstream tree. Both implementation and test hashes match the linked commits. The 500M geometry exercises the frozen forward function with `sidecar=None` and `tier2_engram=None`. The tiny regression separately exercises the full sidecar, the replay reference and a nonzero Tier-2 cartridge.

| CUDA BF16, with Tier-1 | Upstream max on B, mask on | Fork max on B, mask on | Fork changed logits on B, mask on | Fork max on B, mask off | Change B itself, mask on |
|---|---:|---:|---:|---:|---:|
| 500M, native | 2.6953125 | 0 | 0 / 1,048,576 | 2.6953125 | 1.7890625 |
| 500M, autocast | 2.703125 | 0 | 0 / 1,048,576 | 2.703125 | 1.79296875 |
| Tiny sidecar, autocast, Tier-2 off | — | 0 | 0 / 2,048 | 0.05847168 | 0.01947021 |
| Tiny sidecar, autocast, Tier-2 on | — | 0 | 0 / 2,048 | 0.07324219 | 0.05297852 |

The 500M autocast mask-off control reproduced exactly 1,047,524 changed B logits. With masking enabled, hidden states and prelude outputs also matched exactly, including when Tier-1 was omitted. In the tiny sidecar test, the replay reference matched for both Tier-2 settings. Dashes mark configurations without a paired upstream CUDA run.

These are short forward passes with 128 Tier-1 rows per head, `grad_ckpt=False` and `use_loop_phase_adarms=True`. The export fixture used `use_loop_phase_adarms=False`. The corrected path still needs a long-sequence backward and memory check with the release configuration.

Run the focused tiny regression from the fork checkout. The CUDA command uses BF16 autocast explicitly.

```sh
PYTHONPATH=. python core0_lab/sidecar_forge/test_sidecar_eod.py
PYTHONPATH=. python - <<'PY'
import torch
from core0_lab.sidecar_forge.test_sidecar_eod import run
with torch.amp.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
    run("cuda")
PY
```

### Tier-2 sparse gradients

The [sparse backward regression](https://github.com/ricardodamicoIT/core0/blob/870cf53b5ff07827afe8d7089a2d775763a2705e/core0_lab/sidecar_forge/test_tier2_eod_backward.py) compares packed input with the same documents processed independently. Both produced the same 64 sparse n-gram hits, including row IDs and position tags. Omitting document IDs produced 112 hits. Run this check from the fork at [870cf53b](https://github.com/ricardodamicoIT/core0/tree/870cf53b5ff07827afe8d7089a2d775763a2705e) or a descendant.

```sh
python -m core0_lab.sidecar_forge.test_tier2_eod_backward
```

## 3. Two-rank export and four-rank NCCL restore

The unmodified two-rank M3 run failed at Triton JIT compilation of `_kahan_seg_reduce_kernel` in `phase0_lossless.py` with `NameError: tl is not defined`. The successful run used local compatibility wrappers for Triton symbol resolution, uint32 serialization, autocast caching, ZeRO-1 and CPU gradient accumulation between microbatches. The wrappers are local to the test environment and are omitted from this publication. All 155 staged source files matched their original hashes. Two harness mistakes in the four-rank verifier were fixed before collecting the final results.

- Two ranks ran two fixture steps, then [the exporter](https://github.com/rkcth/core0/blob/f5307af18d54a7b8d1b003d90900e57ed594cfcd/core0_lab/m3_train/export_5b_pilot_base.py) ran a two-step cooldown and produced a disposable test bundle. Source checkpoint hashes matched before and after. All eight frozen-manifest hashes matched. The exporter’s test bundle contained 262,144 synthetic anchor tokens. The disposable shards and test weights were removed after measurement. No production inputs were used or created.
- Four ranks restored `head_parallel_w4` with 524,288 Tier-1 rows per head. The rank widths were 40 each. Rank zero held the 32-wide unigram and head 0. Ranks one through three owned heads 1–5, 6–10 and 11–15. Weights, scales, canonical lookup table and Bloom data matched the merged state exactly. The GPU output maximum difference was zero with and without EOS reset. The restored Tier-1 affected the forward pass. Removing Tier-1 under `--require-tier1-engram` failed on all four ranks as intended.
- The separate 1.5B sidecar test used the `1_5b_a100m` preset with Tier-2 active, AdamW, ZeRO-1, R=2, 4 ranks × 2 sequences × 8 microbatches × 2,048 tokens, horizon 15,259 and a stop at step 1. It processed 131,072 positions including 49,152 replay positions. The measured domain loss was 11.163704, with zero NaNs and zero allocator retries.

| Phase | Peak allocated GiB | Peak reserved GiB | Sampled device peak MiB, GPUs 0–3 |
|---|---:|---:|---|
| Load and initialize | 8.8405 | 13.2891 | 7,976 / 8,026 / 8,026 / 8,026 |
| One optimizer step | 15.7661 | 16.8926 | 17,694 / 17,774 / 17,770 / 17,768 |

The exported trunk configuration had `eod_doc_masking=true` and `eod_token_id=65473`. On upstream, the loss target mask was active while the frozen path still bypassed document isolation. The preset and invocation resolve to 2,097,152 Tier-2 rows per head and gradient checkpointing enabled for the CUDA sidecar step. Log these settings explicitly in future receipts.

The largest sampled device peak was 17.36 GiB. Device polling was at 1 Hz and may miss short peaks. The framework columns are high-water marks across the four ranks. **The sub-20 GiB observation covers the original test fixture.** Recheck the corrected masked path at sequence length 2,048 with the actual Tier-1 and final weights before treating this as a production budget. No end-to-end throughput projection follows from a single step.

## 4. Deterministic replay accounting

With 8 microbatches per step and target ratio 0.25, the [schedule](https://github.com/rkcth/core0/blob/f5307af18d54a7b8d1b003d90900e57ed594cfcd/core0_lab/sidecar_forge/train_sidecar_pack.py#L1654-L1664) repeats every 25 steps. The observed first update used 3 replay microbatches, at one-based positions 1, 4 and 7. The rows below are calculated from the function and are separate from the one measured update.

| Updates | 1/8 | 2/8 | 3/8 | Total positions | Replay positions |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 80 | 840 | 80 | 131,072,000 | 32,768,000 |
| 15,259 | 1,221 | 12,817 | 1,221 | 2,000,027,648 | 500,006,912 |

Both horizons land at exactly 25%. Preserving the full cosine horizon and pausing at step 1,000 leaves the learning-rate multiplier at 0.99136357 under the tested settings.
