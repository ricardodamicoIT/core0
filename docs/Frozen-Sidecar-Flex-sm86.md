# Frozen sidecar attention on four RTX 3090s

**A request for Flex reached dense attention in the frozen path.** With explicit backend dispatch, the profiled attention kernels ran 12.57× faster than the dense control. The full update improved by 2.85% in throughput. With stock GPU gradient accumulation, all four variants ran out of memory on update two.

## What was measured

This is a systems probe using disposable initialization and deterministic packed sequences (four documents per window). It measures position throughput, memory and isolation. It does not measure model quality or establish that a production checkpoint fits.

- Code: [PR 13 base](https://github.com/rkcth/core0/commit/3d01f244e8c2575c084b4fbb5048df9f2e11a901) plus the [EOD changes](https://github.com/ricardodamicoIT/core0/commit/0885c816d1db103fae246beafd7b0b6823f9adfc) and [ZeRO resume changes](https://github.com/ricardodamicoIT/core0/commit/82a7ba6d7c382d917f0dd488fb28593e1b183f1c).
- Four sm_86 GPUs, NCCL, PyTorch 2.14.0+cu132. Core0-500M frozen trunk in BF16, `1_5b_a100m` sidecar in FP32, R=2, Tier 1 with 524,288 rows and head parallelism across four ranks, Tier 2 with 2,097,152 rows per head. ZeRO-1 AdamW, activation checkpointing, 25% replay.
- 4 ranks × 2 sequences × 8 microsteps × 2,048 positions = 131,072 global positions/update. Exclude one cold update per arm. Time four synchronized updates per arm (524,288 positions). Divide total positions by elapsed time. Replay is included in the denominator.
- For the successful comparison, disable the autocast cache and accumulate FP32 gradients on CPU using post-accumulate hooks and pinned transfer buffers in **every** arm. This experimental wrapper changes the memory and timing profile.

## Dispatch and steady-state results

| Requested path | Observed kernel family | Cold s | Mean s/update | Positions/s | Attention ms¹ | Peak reserved / device GiB² |
|---|---|---:|---:|---:|---:|---:|
| Native Flex request | CUTLASS dense | 70.88 | 71.80 | 1,826.0 | 340.60 | 18.516 / 19.004 |
| Explicit dense | CUTLASS dense | 73.22 | 72.36 | 1,811.5 | 371.78 | 18.516 / 19.004 |
| Explicit Flex | Triton Flex | 85.36 | 70.35 | 1,863.1 | 29.57 | 18.535 / 19.035 |
| Causal Flash without document mask | Flash | 71.06 | 71.08 | 1,843.9 | 52.90 | 18.537 / 19.037 |

¹ CUDA profiler attention time for one microbatch. Mask creation is separate. The Flex mask took 106.00 ms/update and 10 KiB versus 4.60 ms and 8 MiB for explicit dense. The expert loop and host gradient accumulation dominate wall time. Four measured updates are insufficient to generalize the small throughput difference across systems.

² Peak allocator reservation and sampled device usage are different measurements. The successful runs recorded zero allocator retries. No attention fallback occurred in the explicit Flex arm.

## Reproduction checks

1. Inspect [the frozen context builder](../core0_lab/sidecar_forge/sidecar_arch.py). The native path calls `build_eod_causal_attn_mask(doc_ids)` directly. In a private comparison copy, route the same IDs through `build_eod_attention_mask(doc_ids, backend=trunk.config.eod_attn_backend, head_dim=trunk.config.head_dim)`. Preserve EOS handling, Tier 2 IDs and replay. Set the backend independently for each arm.
2. Profile the frozen path including checkpoint recomputation. Require 36 no-grad, 80 forward and 80 recompute calls per rank per update. Native requested Flex produced 196 dense calls and zero Flex calls despite direct trunk Flex working. The explicit Flex arm produced 196 Flex calls, with Triton forward and backward kernels.
3. Swap only document A and compare document B. At default ReZero initialization, all three masked variants changed **0 of 67,108,864** B logits. Unmasked Flash changed 67,045,662. Changing B itself changed at least 65,995,874 logits with masking enabled. Treat unmasked Flash only as a negative control.
4. With nonzero expert output weights, also hold expert batch sizes fixed when testing for leakage. An isolated expert probe with identical routing showed differences of 3.28e-7 in FP32 and 0.00391 in BF16 when the GEMM row count changed. The exact-zero result above is specific to the initialization tested.

## Why a single update is a poor memory test

With GPU FP32 gradients, the first update already reached 20.15–20.19 GiB allocated before AdamW materialized roughly 2.96 GiB of state per rank. The next update failed on a 504 MiB expert gradient allocation at 22.52–22.60 GiB allocated. Disabling the autocast cache and enabling expandable segments alone also failed. Switching attention kernels did not fix it.

For a memory preflight, include an update **after** optimizer state allocation, instrument both allocator and device usage, and stop before crossing the local memory budget. The host accumulation result still needs optimizer parity and save/resume checks against the intended training recipe before adoption.
