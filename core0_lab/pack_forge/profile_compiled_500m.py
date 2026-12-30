# SPDX-License-Identifier: Apache-2.0
"""Compiled (torch.compile) Core0-500M Real 1x R9700 (GPU 0) Speed Benchmark.

Measures true torch.compile throughput on 1x AMD Radeon AI PRO R9700 (gfx1201)
with strict AGENTS.md hardware invariants:
  - GPU 0 ONLY (ROCR_VISIBLE_DEVICES=0, HIP_VISIBLE_DEVICES=0, /dev/dri/renderD128)
  - num_alloc_retries == 0 (RuntimeError if violated)
  - peak_reserved_gib <= 30.2 GiB (hard safety ceiling)
  - zero torch.cuda.empty_cache() calls; zero expandable_segments:True
  - isolated fresh child subprocess per benchmark case for clean allocator stats

Workloads benchmarked on Core0-500M (467.65M trunk + Tier-1 Engram / 228M-A28M Sidecar):
  A. Dense Trunk + Post-Prelude Layer-2 Tier-1 Engram (torch.compile):
       - S=1024, R=2: B=4 (ckpt=F), B=8 (ckpt=F), B=8 (ckpt=T)
       - S=2048, R=2: B=4 (ckpt=F), B=4 (ckpt=T), B=8 (ckpt=T)
  B. Frozen Trunk + 228M-A28M ReZero MoE Sidecar + Tier-2 Engram (torch.compile):
       - S=2048, R=2: B=4 (ckpt=T), B=4 (ckpt=F), B=6 (ckpt=T), B=8 (ckpt=T)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch

if __package__ in (None, ""):
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    _PARENT_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
    if _PARENT_DIR not in sys.path:
        sys.path.insert(0, _PARENT_DIR)
    from core0_lab.pack_forge.engram_multihead import EngramConfig, MultiHeadEngramTable
    from core0_lab.pack_forge.profile_r9700 import (
        _check_gfx1201_allocator_hygiene,
        _disable_core_dumps,
        _prewarm_engram_bloom,
        _sample_zipf_tokens,
        estimate_frozen_trunk_sidecar_flops_per_tok,
    )
    from core0_lab.pack_forge.rezero_moe_sidecar import DualHookMoESidecar, SidecarConfig
    from core0_lab.pack_forge.trunk_backbone import (
        Core0LoopedTrunk,
        TrunkConfig,
        chunked_factorized_ce_loss,
    )
else:
    from .engram_multihead import EngramConfig, MultiHeadEngramTable
    from .profile_r9700 import (
        _check_gfx1201_allocator_hygiene,
        _disable_core_dumps,
        _prewarm_engram_bloom,
        _sample_zipf_tokens,
        estimate_frozen_trunk_sidecar_flops_per_tok,
    )
    from .rezero_moe_sidecar import DualHookMoESidecar, SidecarConfig
    from .trunk_backbone import (
        Core0LoopedTrunk,
        TrunkConfig,
        chunked_factorized_ce_loss,
    )


def estimate_dense_trunk_engram_flops_per_tok(
    trunk_cfg: TrunkConfig,
    *,
    num_loops: int,
    seq_len: int,
    grad_ckpt: bool,
) -> Dict[str, float]:
    """Analytical model-FLOP/tok for full end-to-end Core0-500M dense trunk + Tier-1 Engram."""
    h = trunk_cfg.hidden_size
    n_q = trunk_cfg.num_heads * trunk_cfg.head_dim
    n_kv = trunk_cfg.num_kv_heads * trunk_cfg.head_dim
    d_ff = trunk_cfg.d_ff

    full_block_linear = (h * n_q) + 2 * (h * n_kv) + (n_q * h) + 3 * (h * d_ff)
    shared_kv_block_linear = (h * n_q) + (n_q * h) + 3 * (h * d_ff)
    attn_fwd_per_block = 2.0 * seq_len * n_q

    w_in_params = trunk_cfg.d_emb * h
    t1_proj_params = trunk_cfg.engram_dim * h + (
        h * trunk_cfg.tier1_engram_num_subheads if trunk_cfg.use_tier1_context_gate else 0
    )
    w_inj_params = h * h
    loop_gate_params = (2 * h * trunk_cfg.loop_gate_rank) + (trunk_cfg.loop_gate_rank * h)
    lm_head_params = h * trunk_cfg.d_emb + trunk_cfg.vocab_size * trunk_cfg.d_emb

    n_full_blocks = trunk_cfg.n_prelude + trunk_cfg.n_core + trunk_cfg.n_coda
    n_loop_blocks = max(num_loops - 1, 0) * trunk_cfg.n_core
    loop_linear = shared_kv_block_linear if trunk_cfg.use_shared_kv else full_block_linear

    non_block_linear = w_in_params + t1_proj_params + w_inj_params + num_loops * loop_gate_params + lm_head_params
    block_linear_total = n_full_blocks * full_block_linear + n_loop_blocks * loop_linear
    attn_fwd_total = (n_full_blocks + n_loop_blocks) * attn_fwd_per_block

    fwd_flops = 2.0 * (non_block_linear + block_linear_total) + attn_fwd_total
    bwd_flops = 4.0 * (non_block_linear + block_linear_total) + 2.5 * attn_fwd_total
    # grad_ckpt recomputes prelude + core*R + coda + loop_gate*R forward passes
    ckpt_recompute = (
        (2.0 * (block_linear_total + num_loops * loop_gate_params) + attn_fwd_total)
        if grad_ckpt
        else 0.0
    )
    total = fwd_flops + bwd_flops + ckpt_recompute
    return {
        "fwd_gflops": fwd_flops / 1e9,
        "bwd_gflops": bwd_flops / 1e9,
        "ckpt_recompute_gflops": ckpt_recompute / 1e9,
        "total_gflops_per_tok": total / 1e9,
    }


@dataclass
class CompiledCaseResult:
    case_id: str
    workload: str  # "dense_trunk_engram" | "frozen_trunk_sidecar_engram"
    status: str  # "PASS" | "EXCEEDED_VRAM_CAP" | "OOM"
    device_name: str
    compiled: bool
    batch_size: int
    seq_len: int
    num_loops: int
    grad_ckpt: bool
    chunk_size: int
    trunk_params: int
    sidecar_params: int
    analytical_gflops_per_tok: float
    step_ms: float
    tokens_per_sec: float
    est_model_tflops: float
    peak_allocated_gib: float
    peak_reserved_gib: float
    num_alloc_retries: int
    nan_count: int
    non_unigram_rows_updated: int
    hours_per_1b_1x: float
    hours_per_1b_2x_ddp190: float
    hours_per_1b_3x_ddp280: float
    b_tokens_per_8h_1x: float
    b_tokens_per_8h_2x_ddp190: float
    b_tokens_per_8h_3x_ddp280: float
    note: str = ""


def _compute_fleet_projections(tok_per_sec: float) -> Dict[str, float]:
    if tok_per_sec <= 0.0:
        return {
            "hours_per_1b_1x": 0.0,
            "hours_per_1b_2x_ddp190": 0.0,
            "hours_per_1b_3x_ddp280": 0.0,
            "b_tokens_per_8h_1x": 0.0,
            "b_tokens_per_8h_2x_ddp190": 0.0,
            "b_tokens_per_8h_3x_ddp280": 0.0,
        }
    h1 = 1e9 / (tok_per_sec * 3600.0)
    h2 = h1 / 1.90
    h3 = h1 / 2.80
    return {
        "hours_per_1b_1x": round(h1, 2),
        "hours_per_1b_2x_ddp190": round(h2, 2),
        "hours_per_1b_3x_ddp280": round(h3, 2),
        "b_tokens_per_8h_1x": round(8.0 / h1, 3),
        "b_tokens_per_8h_2x_ddp190": round(8.0 / h2, 3),
        "b_tokens_per_8h_3x_ddp280": round(8.0 / h3, 3),
    }


def run_single_case(
    *,
    case_id: str,
    workload: str,
    batch_size: int,
    seq_len: int,
    num_loops: int,
    grad_ckpt: bool,
    chunk_size: int,
    warmup_steps: int,
    measure_steps: int,
    max_reserved_gib: float = 30.2,
) -> CompiledCaseResult:
    _disable_core_dumps()
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm GPU 0 is required")
    _check_gfx1201_allocator_hygiene(device)
    device_name = torch.cuda.get_device_name(device)

    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)

    trunk_cfg = TrunkConfig.core0_500m(grad_ckpt=grad_ckpt)
    if workload == "dense_trunk_engram":
        trunk_cfg.tier1_engram_layer = 2
        trunk_cfg.use_tier1_context_gate = True
        trunk_cfg.tier1_engram_num_subheads = 20

    gen = torch.Generator(device="cpu").manual_seed(42)
    n_batches = max(warmup_steps + measure_steps, 4)
    batches = [
        (
            _sample_zipf_tokens(trunk_cfg.vocab_size, (batch_size, seq_len), generator=gen).to(device),
            _sample_zipf_tokens(trunk_cfg.vocab_size, (batch_size, seq_len), generator=gen).to(device),
        )
        for _ in range(n_batches)
    ]

    engram_cfg = EngramConfig(
        tier=1 if workload == "dense_trunk_engram" else 2,
        vocab_size=trunk_cfg.vocab_size,
        num_heads=4,
        head_dim=8,
        rows_per_head=131_072,
        bloom_counters=(1 << 22),
        damped_rms_c=1.0,
        init_mode="zero" if workload == "dense_trunk_engram" else "small_ternary",
    )

    sidecar: Optional[DualHookMoESidecar] = None
    sidecar_params = 0

    try:
        if workload == "dense_trunk_engram":
            flops_info = estimate_dense_trunk_engram_flops_per_tok(
                trunk_cfg, num_loops=num_loops, seq_len=seq_len, grad_ckpt=grad_ckpt
            )
            trunk = Core0LoopedTrunk(trunk_cfg).to(device=device, dtype=torch.float32)
            engram = MultiHeadEngramTable(engram_cfg).to(device=device)
            _prewarm_engram_bloom(engram, batches, repeats=3)

            fwd_fn = torch.compile(trunk.forward_hidden)
            optimizer = torch.optim.AdamW(
                trunk.parameters(), lr=3e-4, betas=(0.9, 0.95), eps=1e-8, fused=True
            )
        elif workload == "frozen_trunk_sidecar_engram":
            sidecar_cfg = SidecarConfig.core0_500m()
            flops_info = estimate_frozen_trunk_sidecar_flops_per_tok(
                trunk_cfg, sidecar_cfg, num_loops=num_loops, seq_len=seq_len, grad_ckpt=grad_ckpt
            )
            trunk = Core0LoopedTrunk(trunk_cfg).to(device=device, dtype=torch.bfloat16)
            trunk.freeze_for_sidecar()
            sidecar = DualHookMoESidecar(sidecar_cfg).to(device=device, dtype=torch.float32)
            sidecar_params = sidecar.parameter_summary()["total_params"]
            engram = MultiHeadEngramTable(engram_cfg).to(device=device)
            _prewarm_engram_bloom(engram, batches, repeats=3)

            # Compile every TransformerBlock + loop_gate + norm/projections inside trunk
            # without triggering Dynamo recompiles on ReZeroMoELayer's dynamic expert bincount!
            for blk in trunk.prelude:
                blk.compile()
            for blk in trunk.core:
                blk.compile()
            for blk in trunk.coda:
                blk.compile()
            trunk.final_norm.compile()
            fwd_fn = trunk.forward_hidden

            optimizer = torch.optim.AdamW(
                list(sidecar.parameters()) + [p for p in engram.parameters() if p.requires_grad],
                lr=1e-3,
                fused=True,
            )
        else:
            raise ValueError(f"Unknown workload: {workload}")

        trunk_params = trunk.parameter_count()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

        measured_ms: List[float] = []
        non_uni_updated = 0
        nan_count = 0

        total_steps = warmup_steps + measure_steps
        for step in range(total_steps):
            tok_ids, targets = batches[step % len(batches)]
            optimizer.zero_grad(set_to_none=True)
            engram.zero_sparse_grad()

            torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                e_vec = engram(
                    tok_ids, update_bloom=True, out_dtype=torch.bfloat16, validate_bounds=False
                )
                if workload == "dense_trunk_engram":
                    u_out, _ = fwd_fn(
                        tok_ids,
                        num_loops=num_loops,
                        sidecar=None,
                        e_tier1=e_vec,
                        grad_ckpt=grad_ckpt,
                    )
                else:
                    u_out, _ = fwd_fn(
                        tok_ids,
                        num_loops=num_loops,
                        sidecar=sidecar,
                        e_pack=e_vec,
                        grad_ckpt=grad_ckpt,
                    )
                loss = chunked_factorized_ce_loss(
                    u_out, trunk.embed_tokens.weight, targets, chunk_size=chunk_size
                )

            loss.backward()
            if workload == "dense_trunk_engram":
                torch.nn.utils.clip_grad_norm_(trunk.parameters(), 1.0)
            optimizer.step()
            if sidecar is not None:
                sidecar.update_load_balance_biases(gamma=1e-3, sync_ddp=False)
            upd = engram.step_ema_rmsprop(lr=1e-2, beta2=0.999)

            torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if step >= warmup_steps:
                measured_ms.append(dt_ms)
                non_uni_updated += sum(v for k, v in upd.items() if k != "unigram")

            if step == total_steps - 1:
                if not bool(torch.isfinite(loss.detach())):
                    nan_count += 1

        peak_alloc_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        peak_res_gib = torch.cuda.max_memory_reserved(device) / (1024**3)
        retries = int(torch.cuda.memory_stats(device).get("num_alloc_retries", 0))

        avg_ms = sum(measured_ms) / max(len(measured_ms), 1)
        toks_per_sec = (batch_size * seq_len) / (avg_ms / 1000.0)
        est_tflops = (flops_info["total_gflops_per_tok"] * toks_per_sec) / 1000.0
        fleet = _compute_fleet_projections(toks_per_sec)

        status = "PASS"
        note = ""
        if retries != 0:
            status = "ALLOC_RETRIES_NONZERO"
            note = f"num_alloc_retries={retries}"
        elif peak_res_gib > max_reserved_gib:
            status = "EXCEEDED_VRAM_CAP"
            note = f"peak_reserved={peak_res_gib:.2f} > {max_reserved_gib:.2f} GiB"
        elif nan_count != 0:
            status = "NAN_DETECTED"
            note = f"nan_count={nan_count}"

        return CompiledCaseResult(
            case_id=case_id,
            workload=workload,
            status=status,
            device_name=device_name,
            compiled=True,
            batch_size=batch_size,
            seq_len=seq_len,
            num_loops=num_loops,
            grad_ckpt=grad_ckpt,
            chunk_size=chunk_size,
            trunk_params=trunk_params,
            sidecar_params=sidecar_params,
            analytical_gflops_per_tok=round(flops_info["total_gflops_per_tok"], 4),
            step_ms=round(avg_ms, 2),
            tokens_per_sec=round(toks_per_sec, 1),
            est_model_tflops=round(est_tflops, 2),
            peak_allocated_gib=round(peak_alloc_gib, 3),
            peak_reserved_gib=round(peak_res_gib, 3),
            num_alloc_retries=retries,
            nan_count=nan_count,
            non_unigram_rows_updated=non_uni_updated,
            note=note,
            **fleet,
        )
    except torch.cuda.OutOfMemoryError as exc:
        return CompiledCaseResult(
            case_id=case_id,
            workload=workload,
            status="OOM",
            device_name=device_name,
            compiled=True,
            batch_size=batch_size,
            seq_len=seq_len,
            num_loops=num_loops,
            grad_ckpt=grad_ckpt,
            chunk_size=chunk_size,
            trunk_params=467_651_072,
            sidecar_params=sidecar_params,
            analytical_gflops_per_tok=0.0,
            step_ms=0.0,
            tokens_per_sec=0.0,
            est_model_tflops=0.0,
            peak_allocated_gib=round(torch.cuda.max_memory_allocated(device) / (1024**3), 3),
            peak_reserved_gib=round(torch.cuda.max_memory_reserved(device) / (1024**3), 3),
            num_alloc_retries=int(torch.cuda.memory_stats(device).get("num_alloc_retries", 0)),
            nan_count=0,
            non_unigram_rows_updated=0,
            hours_per_1b_1x=0.0,
            hours_per_1b_2x_ddp190=0.0,
            hours_per_1b_3x_ddp280=0.0,
            b_tokens_per_8h_1x=0.0,
            b_tokens_per_8h_2x_ddp190=0.0,
            b_tokens_per_8h_3x_ddp280=0.0,
            note=str(exc)[:200],
        )


DEFAULT_CASES: List[Dict[str, object]] = [
    # Part 1A: Dense Trunk + Tier-1 Engram (Core0-500M, R=2, torch.compile)
    {"case_id": "dense_S1024_B4_ckptF", "workload": "dense_trunk_engram", "batch_size": 4, "seq_len": 1024, "num_loops": 2, "grad_ckpt": False, "chunk_size": 1024},
    {"case_id": "dense_S1024_B8_ckptF", "workload": "dense_trunk_engram", "batch_size": 8, "seq_len": 1024, "num_loops": 2, "grad_ckpt": False, "chunk_size": 1024},
    {"case_id": "dense_S1024_B8_ckptT", "workload": "dense_trunk_engram", "batch_size": 8, "seq_len": 1024, "num_loops": 2, "grad_ckpt": True, "chunk_size": 1024},
    {"case_id": "dense_S2048_B4_ckptF", "workload": "dense_trunk_engram", "batch_size": 4, "seq_len": 2048, "num_loops": 2, "grad_ckpt": False, "chunk_size": 1024},
    {"case_id": "dense_S2048_B4_ckptT", "workload": "dense_trunk_engram", "batch_size": 4, "seq_len": 2048, "num_loops": 2, "grad_ckpt": True, "chunk_size": 1024},
    {"case_id": "dense_S2048_B8_ckptT", "workload": "dense_trunk_engram", "batch_size": 8, "seq_len": 2048, "num_loops": 2, "grad_ckpt": True, "chunk_size": 1024},
    # Part 1B: Frozen Trunk + 228M-A28M Sidecar + Engram (Core0-500M, S=2048, R=2, torch.compile)
    {"case_id": "sidecar_S2048_B4_ckptT", "workload": "frozen_trunk_sidecar_engram", "batch_size": 4, "seq_len": 2048, "num_loops": 2, "grad_ckpt": True, "chunk_size": 1024},
    {"case_id": "sidecar_S2048_B4_ckptF", "workload": "frozen_trunk_sidecar_engram", "batch_size": 4, "seq_len": 2048, "num_loops": 2, "grad_ckpt": False, "chunk_size": 1024},
    {"case_id": "sidecar_S2048_B6_ckptT", "workload": "frozen_trunk_sidecar_engram", "batch_size": 6, "seq_len": 2048, "num_loops": 2, "grad_ckpt": True, "chunk_size": 1024},
    {"case_id": "sidecar_S2048_B8_ckptT", "workload": "frozen_trunk_sidecar_engram", "batch_size": 8, "seq_len": 2048, "num_loops": 2, "grad_ckpt": True, "chunk_size": 1024},
]


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compiled Core0-500M Real 1x R9700 Speed Benchmark")
    p.add_argument("--out-json", type=Path, default=Path("/workspace/core0_lab/pack_forge/r9700_compiled_500m_profile.json"))
    p.add_argument("--single-case-json", type=str, default=None, help="Internal child worker arg")
    p.add_argument("--single-out", type=Path, default=None, help="Internal child worker output path")
    p.add_argument("--warmup-steps", type=int, default=3)
    p.add_argument("--measure-steps", type=int, default=8)
    p.add_argument("--max-reserved-gib", type=float, default=30.2)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    _disable_core_dumps()
    args = parse_args(argv)

    if args.single_case_json is not None:
        spec = json.loads(args.single_case_json)
        res = run_single_case(
            case_id=str(spec["case_id"]),
            workload=str(spec["workload"]),
            batch_size=int(spec["batch_size"]),
            seq_len=int(spec["seq_len"]),
            num_loops=int(spec["num_loops"]),
            grad_ckpt=bool(spec["grad_ckpt"]),
            chunk_size=int(spec["chunk_size"]),
            warmup_steps=args.warmup_steps,
            measure_steps=args.measure_steps,
            max_reserved_gib=args.max_reserved_gib,
        )
        data = asdict(res)
        if args.single_out is not None:
            args.single_out.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(
            f"[{res.case_id:24s}] {res.status:6s} | B={res.batch_size} S={res.seq_len} R={res.num_loops} "
            f"ckpt={str(res.grad_ckpt)[0]} | {res.step_ms:7.1f} ms | {res.tokens_per_sec:8.1f} tok/s | "
            f"{res.est_model_tflops:5.2f} TF | vram={res.peak_allocated_gib:.2f}/{res.peak_reserved_gib:.2f} GiB "
            f"retries={res.num_alloc_retries} | 1x={res.hours_per_1b_1x:5.2f}h 2x={res.hours_per_1b_2x_ddp190:5.2f}h "
            f"3x={res.hours_per_1b_3x_ddp280:5.2f}h /1B",
            flush=True,
        )
        return 0

    # Parent orchestrator: run each case in a clean child process for isolated ROCm allocator!
    t0 = time.monotonic()
    results: List[Dict[str, object]] = []
    tmp_dir = Path("/tmp/compiled_500m_cases")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for spec in DEFAULT_CASES:
        cid = str(spec["case_id"])
        out_p = tmp_dir / f"{cid}.json"
        if out_p.exists():
            out_p.unlink()
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--single-case-json",
            json.dumps(spec),
            "--single-out",
            str(out_p),
            "--warmup-steps",
            str(args.warmup_steps),
            "--measure-steps",
            str(args.measure_steps),
            "--max-reserved-gib",
            str(args.max_reserved_gib),
        ]
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0 or not out_p.is_file():
            results.append(
                {
                    "case_id": cid,
                    "workload": spec["workload"],
                    "status": f"CHILD_EXIT_{proc.returncode}",
                    "batch_size": spec["batch_size"],
                    "seq_len": spec["seq_len"],
                    "grad_ckpt": spec["grad_ckpt"],
                }
            )
            print(f"[{cid}] FAILED child rc={proc.returncode}", flush=True)
        else:
            results.append(json.loads(out_p.read_text(encoding="utf-8")))

    passed_dense = [r for r in results if r.get("workload") == "dense_trunk_engram" and r.get("status") == "PASS"]
    passed_sc = [r for r in results if r.get("workload") == "frozen_trunk_sidecar_engram" and r.get("status") == "PASS"]
    best_dense = max(passed_dense, key=lambda r: float(r["tokens_per_sec"])) if passed_dense else None
    best_sc = max(passed_sc, key=lambda r: float(r["tokens_per_sec"])) if passed_sc else None

    bundle = {
        "schema_version": 1,
        "license": "Apache-2.0",
        "device": "GPU 0 ONLY (0000:63:00.0, /dev/dri/renderD128, AMD Radeon AI PRO R9700)",
        "max_reserved_gib_cap": args.max_reserved_gib,
        "total_elapsed_sec": round(time.monotonic() - t0, 1),
        "best_dense_trunk_engram": best_dense,
        "best_frozen_trunk_sidecar_engram": best_sc,
        "cases": results,
    }
    tmp_out = args.out_json.with_suffix(".json.tmp")
    tmp_out.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    os.replace(tmp_out, args.out_json)
    print(f"[done] Saved compiled Core0-500M benchmark to {args.out_json} in {bundle['total_elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
