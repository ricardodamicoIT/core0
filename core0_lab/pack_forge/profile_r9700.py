# SPDX-License-Identifier: Apache-2.0
"""Exact R9700 (gfx1201) Silicon Forward + Frozen-Trunk dgrad + --grad-ckpt Profiler.

Hardened against all dual-audit findings:
  1. Zipfian token generator + Bloom pre-warming so steady-state n-gram
     admission (~30-60%) exercises ALL 17 subtables' backward + EMA RMSProp
     paths (fixing uniform-token 0.0% Bloom admission!).
  2. Proper mixed-precision training: FP32 master weights on trainable Sidecar
     under ``torch.amp.autocast(dtype=torch.bfloat16)`` + frozen BF16 trunk.
  3. Clean Pass A / Pass B isolation: snapshots & restores exact initial
     sidecar state_dict, frees ``opt_a`` before Pass B, constructs ``engram``
     only for Pass B, and resets peak VRAM stats before each measured pass.
  4. Moves all verification checks (NaN/Inf, frozen-trunk grad is None,
     non-zero sidecar grad) to a dedicated untimed check step outside timing.
  5. Enforces AGENTS.md gfx1201 safety gates via RuntimeError (not python -O
     strippable assert!): checks PYTORCH_ALLOC_CONF / PYTORCH_HIP_ALLOC_CONF /
     PYTORCH_CUDA_ALLOC_CONF, asserts num_alloc_retries == 0, enforces VRAM
     ceiling (<= 32.0 GiB), and never calls torch.cuda.empty_cache().
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import resource
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import torch

if __package__ in (None, ""):
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    _PARENT_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
    if _PARENT_DIR not in sys.path:
        sys.path.insert(0, _PARENT_DIR)
    from core0_lab.pack_forge.engram_multihead import EngramConfig, MultiHeadEngramTable
    from core0_lab.pack_forge.rezero_moe_sidecar import DualHookMoESidecar, SidecarConfig
    from core0_lab.pack_forge.trunk_backbone import (
        Core0LoopedTrunk,
        TrunkConfig,
        chunked_factorized_ce_loss,
    )
else:
    from .engram_multihead import EngramConfig, MultiHeadEngramTable
    from .rezero_moe_sidecar import DualHookMoESidecar, SidecarConfig
    from .trunk_backbone import (
        Core0LoopedTrunk,
        TrunkConfig,
        chunked_factorized_ce_loss,
    )


def _disable_core_dumps() -> None:
    """Enforce ulimit -c 0 inside Python process (AGENTS.md disk hygiene)."""
    os.environ.setdefault("HSA_ENABLE_COREDUMP", "0")
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (ValueError, OSError):
        pass


def _check_gfx1201_allocator_hygiene(device: torch.device) -> None:
    """Guard against ROCm gfx1201 expandable_segments + empty_cache KFD fault."""
    if device.type != "cuda":
        return
    for env_key in ("PYTORCH_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
        val = os.environ.get(env_key, "").lower().replace(" ", "")
        if "expandable_segments:true" in val or "expandable_segments:1" in val:
            raise RuntimeError(
                f"{env_key} enables expandable_segments, which is forbidden on "
                f"ROCm gfx1201 per AGENTS.md (KFD hipFree page-unmap hazard)."
            )


def _sample_zipf_tokens(
    vocab_size: int,
    shape: Tuple[int, int],
    *,
    generator: torch.Generator,
    alpha: float = 1.15,
    head_vocab: int = 2048,
) -> torch.Tensor:
    """Sample realistic Zipfian token IDs so n-gram Bloom admission hits ~30-60%."""
    # Draw from a compact Zipfian core (85%) mixed with wider tail tokens (15%)
    # so short profiling runs hit realistic steady-state bigram/trigram reuse.
    n = shape[0] * shape[1]
    u = torch.rand(n, generator=generator)
    # Inverse-CDF Zipf approximation over [1, head_vocab]:
    ranks = torch.floor(((head_vocab + 10.0) ** u) - 10.0).clamp(min=0, max=head_vocab - 1).to(torch.int64)
    tail_mask = torch.rand(n, generator=generator) < 0.15
    tail_ids = torch.randint(0, vocab_size, (n,), generator=generator, dtype=torch.int64)
    ids = torch.where(tail_mask, tail_ids, ranks)
    return ids.view(shape)


def estimate_frozen_trunk_sidecar_flops_per_tok(
    trunk_cfg: TrunkConfig,
    sidecar_cfg: SidecarConfig,
    *,
    num_loops: int,
    seq_len: int,
    grad_ckpt: bool,
) -> Dict[str, float]:
    """Analytical model-FLOP/tok breakdown (Carbon P0-1 honest dgrad + grad_ckpt budget).

    Accounts accurately for:
      - Prelude (l=0..1) + core[0] at r=0: forward only (precedes first sidecar socket).
      - Loop-1 Shared-KV: loops r > 0 skip w_k and w_v projections when use_shared_kv=True.
      - Loop-entry gated injection (w_inj + loop_gate_down/up) and w_in projection.
      - Factorized lm_head (W_out + tied E_vocab^T) forward + dgrad.
      - Trainable Sidecar (3 Core x R + 1 Coda, top-k active experts + reader + router): 6x.
    """
    h = trunk_cfg.hidden_size
    n_q = trunk_cfg.num_heads * trunk_cfg.head_dim
    n_kv = trunk_cfg.num_kv_heads * trunk_cfg.head_dim
    d_ff = trunk_cfg.d_ff

    full_block_linear = (h * n_q) + 2 * (h * n_kv) + (n_q * h) + 3 * (h * d_ff)
    shared_kv_block_linear = (h * n_q) + (n_q * h) + 3 * (h * d_ff)
    attn_fwd_per_block = 2.0 * seq_len * n_q

    # Forward-only prefix: w_in + Prelude (2L) + w_inj + loop-0 gate + core[0] (precedes core_l2).
    w_in_params = trunk_cfg.d_emb * h
    loop_gate_params = (2 * h * trunk_cfg.loop_gate_rank) + (trunk_cfg.loop_gate_rank * h)
    prefix_fwd = (
        2.0 * (w_in_params + h * h + loop_gate_params)
        + (trunk_cfg.n_prelude + 1) * (2.0 * full_block_linear + attn_fwd_per_block)
    )

    # Grad-active frozen trunk blocks: remaining (n_core - 1) blocks of loop 0,
    # all n_core blocks of loops 1..R-1, plus n_coda Coda blocks.
    active_full_blocks = (trunk_cfg.n_core - 1) + trunk_cfg.n_coda
    active_loop_blocks = max(num_loops - 1, 0) * trunk_cfg.n_core
    loop_block_linear = shared_kv_block_linear if trunk_cfg.use_shared_kv else full_block_linear

    active_fwd = (
        active_full_blocks * (2.0 * full_block_linear + attn_fwd_per_block)
        + active_loop_blocks * (2.0 * loop_block_linear + attn_fwd_per_block)
        + max(num_loops - 1, 0) * (2.0 * loop_gate_params)
    )
    active_ckpt = active_fwd if grad_ckpt else 0.0
    active_dgrad = (
        active_full_blocks * (2.0 * full_block_linear + 2.5 * attn_fwd_per_block)
        + active_loop_blocks * (2.0 * loop_block_linear + 2.5 * attn_fwd_per_block)
        + max(num_loops - 1, 0) * (2.0 * loop_gate_params)
    )

    lm_head_params = h * trunk_cfg.d_emb + trunk_cfg.vocab_size * trunk_cfg.d_emb
    lm_head_fwd_dgrad = 4.0 * lm_head_params

    sc_h = sidecar_cfg.abi.hidden_size
    sc_active_per_layer = (
        sidecar_cfg.top_k * (3 * sc_h * sidecar_cfg.d_ff)
        + sc_h * sidecar_cfg.abi.engram_dim
        + sc_h * sidecar_cfg.num_experts
    )
    sc_invocations = len(sidecar_cfg.abi.core_hook_sockets) * num_loops + len(
        sidecar_cfg.abi.coda_hook_sockets
    )
    sidecar_fwd_bwd = 6.0 * sc_invocations * sc_active_per_layer

    total = prefix_fwd + active_fwd + active_ckpt + active_dgrad + lm_head_fwd_dgrad + sidecar_fwd_bwd
    return {
        "prefix_fwd_gflops": prefix_fwd / 1e9,
        "core_coda_fwd_gflops": active_fwd / 1e9,
        "grad_ckpt_recompute_gflops": active_ckpt / 1e9,
        "frozen_trunk_dgrad_gflops": active_dgrad / 1e9,
        "lm_head_fwd_dgrad_gflops": lm_head_fwd_dgrad / 1e9,
        "sidecar_fwd_bwd_gflops": sidecar_fwd_bwd / 1e9,
        "total_gflops_per_tok": total / 1e9,
    }


@dataclass
class ProfileResult:
    config_name: str
    device: str
    device_name: str
    compute_dtype: str
    batch_size: int
    seq_len: int
    num_loops: int
    grad_ckpt: bool
    trunk_params: int
    sidecar_total_params: int
    sidecar_active_expert_params: int
    sidecar_active_total_params: int
    analytical_gflops_per_tok: float
    baseline_step_ms: float
    engram_step_ms: float
    engram_overhead_pct: float
    engram_overhead_pass_lt_8pct: bool
    non_unigram_rows_updated: int
    tokens_per_sec: float
    est_model_tflops: float
    peak_allocated_gib: float
    peak_reserved_gib: float
    num_alloc_retries: int
    final_loss: float
    nan_count: int
    frozen_trunk_zero_grad_verified: bool
    sidecar_nonzero_grad_verified: bool


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _autocast_ctx(device: torch.device, dtype: torch.dtype):
    if dtype == torch.bfloat16:
        return torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
    return nullcontext()


def _prewarm_engram_bloom(
    engram: MultiHeadEngramTable,
    batches: List[Tuple[torch.Tensor, torch.Tensor]],
    repeats: int = 3,
) -> None:
    """Pre-warm Bloom filters to realistic steady-state admission (~30-60%) before timing."""
    with torch.no_grad():
        for _ in range(repeats):
            for token_ids, _ in batches:
                _ = engram(token_ids, update_bloom=True, out_dtype=torch.bfloat16)
        engram.zero_sparse_grad()


def _run_timed_steps(
    trunk: Core0LoopedTrunk,
    sidecar: DualHookMoESidecar,
    engram: Optional[MultiHeadEngramTable],
    optimizer: torch.optim.Optimizer,
    batches: List[Tuple[torch.Tensor, torch.Tensor]],
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    num_loops: int,
    warmup_steps: int,
    measure_steps: int,
    chunk_size: int,
    grad_ckpt: bool,
) -> Tuple[float, float, int, int, bool, bool]:
    """Run clean warmup + timed steps, followed by ONE untimed verification step."""
    total_timed = warmup_steps + measure_steps
    measured_times: List[float] = []
    non_unigram_updated = 0

    for step in range(total_timed):
        token_ids, targets = batches[step % len(batches)]
        optimizer.zero_grad(set_to_none=True)
        if engram is not None:
            engram.zero_sparse_grad()

        _sync_device(device)
        t0 = time.perf_counter()

        with _autocast_ctx(device, compute_dtype):
            e_pack = (
                engram(token_ids, update_bloom=True, out_dtype=compute_dtype, validate_bounds=False)
                if engram is not None
                else None
            )
            u_out, _ = trunk.forward_hidden(
                token_ids,
                num_loops=num_loops,
                sidecar=sidecar,
                e_pack=e_pack,
                grad_ckpt=grad_ckpt,
            )
            loss = chunked_factorized_ce_loss(
                u_out,
                trunk.embed_tokens.weight,
                targets,
                chunk_size=chunk_size,
            )

        loss.backward()
        optimizer.step()
        sidecar.update_load_balance_biases(gamma=1e-3, sync_ddp=False)
        if engram is not None:
            upd = engram.step_ema_rmsprop(lr=1e-2, beta2=0.999)
            if step >= warmup_steps:
                non_unigram_updated += sum(v for k, v in upd.items() if k != "unigram")

        _sync_device(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if step >= warmup_steps:
            measured_times.append(elapsed_ms)

    # Dedicated UNTIMED verification step (zero host-sync pollution inside timed loop!).
    token_ids, targets = batches[0]
    optimizer.zero_grad(set_to_none=True)
    if engram is not None:
        engram.zero_sparse_grad()

    with _autocast_ctx(device, compute_dtype):
        e_pack = (
            engram(token_ids, update_bloom=True, out_dtype=compute_dtype, validate_bounds=True)
            if engram is not None
            else None
        )
        u_out, _ = trunk.forward_hidden(
            token_ids,
            num_loops=num_loops,
            sidecar=sidecar,
            e_pack=e_pack,
            grad_ckpt=grad_ckpt,
        )
        loss = chunked_factorized_ce_loss(
            u_out,
            trunk.embed_tokens.weight,
            targets,
            chunk_size=chunk_size,
        )
    loss.backward()

    nan_count = 0
    last_loss = float(loss.detach().float().item())
    if not torch.isfinite(loss.detach()):
        nan_count += 1

    frozen_ok = all(p.grad is None for p in trunk.parameters())
    sc_grad_norm_sq = 0.0
    for p in sidecar.parameters():
        if p.grad is not None:
            if not bool(torch.isfinite(p.grad).all()):
                nan_count += 1
            sc_grad_norm_sq += float(p.grad.detach().float().pow(2).sum().item())
    sidecar_nonzero = sc_grad_norm_sq > 0.0

    optimizer.zero_grad(set_to_none=True)
    if engram is not None:
        engram.zero_sparse_grad()

    avg_ms = sum(measured_times) / max(len(measured_times), 1)
    return avg_ms, last_loss, nan_count, non_unigram_updated, frozen_ok, sidecar_nonzero


def profile_config(
    config_name: str,
    *,
    device_str: str,
    cpu_dry_run: bool,
    batch_size: int,
    seq_len: int,
    num_loops: int,
    warmup_steps: int,
    measure_steps: int,
    grad_ckpt: bool,
    engram_rows_per_head: int,
    bloom_counters: int,
    chunk_size: int,
    max_reserved_gib: float = 32.0,
) -> ProfileResult:
    """Profile one architecture config (baseline sidecar vs sidecar + Engram)."""
    if cpu_dry_run:
        device = torch.device("cpu")
        compute_dtype = torch.bfloat16
        device_name = "cpu-dry-run"
    else:
        device = torch.device(device_str)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA/ROCm is not available.")
        compute_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        device_name = (
            torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
        )

    _check_gfx1201_allocator_hygiene(device)

    if config_name == "l0_proxy_213m":
        trunk_cfg = TrunkConfig.l0_proxy_213m(grad_ckpt=grad_ckpt)
        sidecar_cfg = SidecarConfig.l0_proxy_213m()
    elif config_name == "core0_500m":
        trunk_cfg = TrunkConfig.core0_500m(grad_ckpt=grad_ckpt)
        sidecar_cfg = SidecarConfig.core0_500m()
    else:
        raise ValueError(f"Unknown config_name '{config_name}'; expected l0_proxy_213m or core0_500m")

    engram_cfg = EngramConfig(
        tier=2,
        vocab_size=trunk_cfg.vocab_size,
        num_heads=4,
        head_dim=8,
        rows_per_head=engram_rows_per_head,
        bloom_counters=bloom_counters,
        damped_rms_c=1.0,
        init_mode="small_ternary",
    )

    flops_info = estimate_frozen_trunk_sidecar_flops_per_tok(
        trunk_cfg,
        sidecar_cfg,
        num_loops=num_loops,
        seq_len=seq_len,
        grad_ckpt=grad_ckpt,
    )

    # Pre-generate deterministic Zipfian batches so Pass A and Pass B see identical inputs.
    gen = torch.Generator(device="cpu").manual_seed(42)
    n_batches = max(warmup_steps + measure_steps, 4)
    batches = [
        (
            _sample_zipf_tokens(trunk_cfg.vocab_size, (batch_size, seq_len), generator=gen).to(device),
            _sample_zipf_tokens(trunk_cfg.vocab_size, (batch_size, seq_len), generator=gen).to(device),
        )
        for _ in range(n_batches)
    ]

    torch.manual_seed(1234)
    # Frozen trunk stored in compute_dtype (BF16 on GPU/dry-run);
    # trainable Sidecar keeps FP32 master weights under AMP autocast!
    trunk = Core0LoopedTrunk(trunk_cfg).to(device=device, dtype=compute_dtype)
    trunk.freeze_for_sidecar()
    sidecar = DualHookMoESidecar(sidecar_cfg).to(device=device, dtype=torch.float32)

    # Snapshot exact initial sidecar state_dict so Pass A and Pass B start identically!
    init_sidecar_state = copy.deepcopy(sidecar.state_dict())

    sc_summary = sidecar.parameter_summary()
    trunk_params = trunk.parameter_count()

    # --- Pass A: Baseline (Frozen Trunk + ReZero MoE Sidecar, NO Engram allocated) ---
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    opt_a = torch.optim.AdamW(sidecar.parameters(), lr=1e-3)
    base_ms, _, nan_a, _, frozen_a, sc_nz_a = _run_timed_steps(
        trunk,
        sidecar,
        engram=None,
        optimizer=opt_a,
        batches=batches,
        device=device,
        compute_dtype=compute_dtype,
        num_loops=num_loops,
        warmup_steps=warmup_steps,
        measure_steps=measure_steps,
        chunk_size=chunk_size,
        grad_ckpt=grad_ckpt,
    )
    # Release Pass A optimizer state completely before Pass B (never calls empty_cache()!).
    del opt_a

    # --- Pass B: Frozen Trunk + ReZero MoE Sidecar + MultiHeadEngramTable ---
    sidecar.load_state_dict(init_sidecar_state)
    engram = MultiHeadEngramTable(engram_cfg).to(device=device)
    _prewarm_engram_bloom(engram, batches, repeats=3)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    opt_b = torch.optim.AdamW(
        list(sidecar.parameters()) + [p for p in engram.parameters() if p.requires_grad],
        lr=1e-3,
    )
    engram_ms, last_loss, nan_b, non_uni_upd, frozen_b, sc_nz_b = _run_timed_steps(
        trunk,
        sidecar,
        engram=engram,
        optimizer=opt_b,
        batches=batches,
        device=device,
        compute_dtype=compute_dtype,
        num_loops=num_loops,
        warmup_steps=warmup_steps,
        measure_steps=measure_steps,
        chunk_size=chunk_size,
        grad_ckpt=grad_ckpt,
    )
    del opt_b

    peak_alloc_gib = 0.0
    peak_res_gib = 0.0
    num_alloc_retries = 0
    if device.type == "cuda":
        peak_alloc_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        peak_res_gib = torch.cuda.max_memory_reserved(device) / (1024**3)
        mem_stats = torch.cuda.memory_stats(device)
        num_alloc_retries = int(mem_stats.get("num_alloc_retries", 0))
        # AGENTS.md gfx1201 HARD INVARIANTS (RuntimeError, never stripped by python -O!):
        if num_alloc_retries != 0:
            raise RuntimeError(
                f"ROCm gfx1201 safety violation: num_alloc_retries={num_alloc_retries} != 0 "
                f"(peak_reserved={peak_res_gib:.2f} GiB)"
            )
        if peak_res_gib > max_reserved_gib:
            raise RuntimeError(
                f"ROCm gfx1201 VRAM ceiling exceeded: peak_reserved={peak_res_gib:.2f} GiB > "
                f"{max_reserved_gib:.2f} GiB"
            )

    if non_uni_upd <= 0:
        raise RuntimeError(
            "Invalid Engram benchmark: 0 non-unigram rows updated (Bloom admission failed!)"
        )

    toks_per_step = float(batch_size * seq_len)
    tok_per_sec = toks_per_step / (engram_ms / 1000.0)
    est_model_tflops = (flops_info["total_gflops_per_tok"] * tok_per_sec) / 1000.0
    overhead_pct = ((engram_ms - base_ms) / max(base_ms, 1e-9)) * 100.0

    return ProfileResult(
        config_name=config_name,
        device=str(device),
        device_name=device_name,
        compute_dtype=str(compute_dtype).replace("torch.", ""),
        batch_size=batch_size,
        seq_len=seq_len,
        num_loops=num_loops,
        grad_ckpt=grad_ckpt,
        trunk_params=trunk_params,
        sidecar_total_params=sc_summary["total_params"],
        sidecar_active_expert_params=sc_summary["active_expert_params"],
        sidecar_active_total_params=sc_summary["active_total_params"],
        analytical_gflops_per_tok=round(flops_info["total_gflops_per_tok"], 4),
        baseline_step_ms=round(base_ms, 3),
        engram_step_ms=round(engram_ms, 3),
        engram_overhead_pct=round(overhead_pct, 3),
        engram_overhead_pass_lt_8pct=(overhead_pct < 8.0),
        non_unigram_rows_updated=non_uni_upd,
        tokens_per_sec=round(tok_per_sec, 2),
        est_model_tflops=round(est_model_tflops, 4),
        peak_allocated_gib=round(peak_alloc_gib, 4),
        peak_reserved_gib=round(peak_res_gib, 4),
        num_alloc_retries=num_alloc_retries,
        final_loss=round(last_loss, 6),
        nan_count=nan_a + nan_b,
        frozen_trunk_zero_grad_verified=(frozen_a and frozen_b),
        sidecar_nonzero_grad_verified=(sc_nz_a and sc_nz_b),
    )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Core0 Pack-Forge R9700 Silicon Forward + Frozen-Trunk dgrad + grad_ckpt Profiler"
    )
    parser.add_argument(
        "--config",
        choices=("l0_proxy_213m", "core0_500m", "both"),
        default="both",
        help="Architecture config(s) to profile.",
    )
    parser.add_argument(
        "--cpu-dry-run",
        action="store_true",
        help="Run tiny 2-step smoke pass strictly on CPU (0 GPU allocations).",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Target torch device when not using --cpu-dry-run (e.g. cuda, cuda:0, cpu).",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--num-loops", type=int, default=2)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--measure-steps", type=int, default=None)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--engram-rows-per-head", type=int, default=None)
    parser.add_argument("--bloom-counters", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--max-reserved-gib", type=float, default=32.0)
    parser.add_argument(
        "--enforce-e1-gate",
        action="store_true",
        help="Exit non-zero if engram_overhead_pct >= 8.0%% (for GPU silicon Gate E1).",
    )
    parser.add_argument("--json-out", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    _disable_core_dumps()
    args = parse_args(argv)

    if args.cpu_dry_run:
        batch_size = args.batch_size or 1
        seq_len = args.seq_len or 8
        warmup_steps = 0 if args.warmup_steps is None else args.warmup_steps
        measure_steps = 2 if args.measure_steps is None else args.measure_steps
        engram_rows = args.engram_rows_per_head or 1_024
        bloom_counters = args.bloom_counters or 16_384
    else:
        batch_size = args.batch_size or 2
        seq_len = args.seq_len or 2_048
        warmup_steps = 3 if args.warmup_steps is None else args.warmup_steps
        measure_steps = 10 if args.measure_steps is None else args.measure_steps
        engram_rows = args.engram_rows_per_head or 262_144
        bloom_counters = args.bloom_counters or (1 << 22)

    configs = ["l0_proxy_213m", "core0_500m"] if args.config == "both" else [args.config]
    results: List[ProfileResult] = []

    for cfg_name in configs:
        res = profile_config(
            cfg_name,
            device_str=args.device,
            cpu_dry_run=args.cpu_dry_run,
            batch_size=batch_size,
            seq_len=seq_len,
            num_loops=args.num_loops,
            warmup_steps=warmup_steps,
            measure_steps=measure_steps,
            grad_ckpt=(not args.no_grad_ckpt),
            engram_rows_per_head=engram_rows,
            bloom_counters=bloom_counters,
            chunk_size=args.chunk_size,
            max_reserved_gib=args.max_reserved_gib,
        )
        results.append(res)
        print(
            f"[{res.config_name}] dev={res.device}({res.device_name}) amp={res.compute_dtype} "
            f"B={res.batch_size} S={res.seq_len} R={res.num_loops} ckpt={res.grad_ckpt} | "
            f"trunk={res.trunk_params/1e6:.2f}M sidecar={res.sidecar_total_params/1e6:.2f}M "
            f"(active_exp={res.sidecar_active_expert_params/1e6:.2f}M, active_tot={res.sidecar_active_total_params/1e6:.2f}M) | "
            f"est={res.analytical_gflops_per_tok:.2f} GFLOP/tok | "
            f"base={res.baseline_step_ms:.1f}ms engram={res.engram_step_ms:.1f}ms "
            f"(overhead={res.engram_overhead_pct:+.2f}%, non_uni_rows={res.non_unigram_rows_updated}) | "
            f"tok/s={res.tokens_per_sec:.1f} est_model_TF={res.est_model_tflops:.4f} | "
            f"vram={res.peak_allocated_gib:.2f}/{res.peak_reserved_gib:.2f} GiB "
            f"retries={res.num_alloc_retries} | loss={res.final_loss:.4f} nans={res.nan_count}"
        )

        if res.nan_count != 0:
            raise RuntimeError(f"{cfg_name}: detected {res.nan_count} NaN/Inf values!")
        if not res.frozen_trunk_zero_grad_verified:
            raise RuntimeError(f"{cfg_name}: frozen trunk unexpectedly received gradients!")
        if not res.sidecar_nonzero_grad_verified:
            raise RuntimeError(f"{cfg_name}: trainable sidecar received zero gradients!")
        if args.enforce_e1_gate and not res.engram_overhead_pass_lt_8pct:
            raise RuntimeError(
                f"{cfg_name}: Gate E1 failed (engram_overhead_pct={res.engram_overhead_pct:.2f}% >= 8.0%)"
            )

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump([asdict(r) for r in results], f, indent=2)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
