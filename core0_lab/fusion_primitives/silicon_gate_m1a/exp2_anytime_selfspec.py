# SPDX-License-Identifier: Apache-2.0
"""Experiment 2 (Gate M1a): Anytime Loop Halting (R=1..4) + Freeze-Masked R=1->4 Self-Speculative Decoding.

1. Trains `Arm M1-Anytime` (L0-Proxy + Arm F1 Tier-1 Engram, 20.48M tokens, 2,500 steps,
   B=8, S=1024, seed 2026) with multi-depth supervision (R in {1, 2, 3, 4}) AND differentiable
   Monotone Token-Freeze supervision (mixed per-token halt depths + prefix-4/suffix-1 blocks)
   so the model learns genuine anytime refinement AND high R=1->4 self-spec alignment!
2. Gate 2A — C++-Controlled Anytime Halting vs Random R at EXACT Matched FLOPs (`anytime_loop.py`):
   Evaluates Fixed R=1,2,3,4, C++ Anytime Controller (convergence + Top-2 margin/entropy +
   parser-state R=1 on boilerplate/punctuation), and Random R matched to the exact multiset of
   halt depths (`exact_flop_match == True`) across 131K held-out prose+code val tokens!
3. Gate 2B — Live Freeze-Masked R=1->4 Self-Speculative Decoding on Real Trained Weights on GPU 0:
   Runs 8 real held-out code+prose prompts (128 new tokens each = 1,024 generated tokens) comparing:
     (a) Exact `SelfSpeculativeDecoder` (fixed gamma=4 & adaptive margin governor) vs standard R=4
     (b) Production static-KV-cached `R=1->4` Self-Spec vs KV-cached standard R=4
   Verifies 100% bit-exact greedy parity (`torch.equal == True`), real acceptance rate `alpha`,
   mean accepted tokens/step, theoretical BW speedup, and real GPU 0 wall-clock `tok/s` speedup!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core0_lab.fusion_primitives.anytime_loop import (
    AnytimeHaltController,
    AnytimeLoopConfig,
    DEFAULT_PARSER_BOUNDS,
    ParserState,
    _coda_to_logits,
    _run_freeze_masked_core_step,
    sample_flop_matched_random_depths,
)
from core0_lab.fusion_primitives.self_spec import SelfSpecConfig, SelfSpecStats
from core0_lab.fusion_primitives.silicon_gate_m1a import common as C
from core0_lab.pack_forge.profile_r9700 import (
    _check_gfx1201_allocator_hygiene,
    _disable_core_dumps,
)
from core0_lab.pack_forge.run_gate_e1ab import AblationEngramTable, _load_canonical_lut
from core0_lab.pack_forge.trunk_backbone import (
    Core0LoopedTrunk,
    _apply_rope,
    chunked_factorized_ce_loss,
)


# ---------------------------------------------------------------------------
# 1. Differentiable Multi-Depth + Monotone Token-Freeze Forward Modules
# ---------------------------------------------------------------------------


class AnytimeTrainHelper(nn.Module):
    """Static-shape torch.compile-friendly multi-depth & freeze-masked trainer."""

    def __init__(self, trunk: Core0LoopedTrunk, max_loops: int = 4) -> None:
        super().__init__()
        self.trunk = trunk
        self.max_loops = max_loops

    def forward_coda(self, state: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = state
        for block in self.trunk.coda:
            x, _ = block(x, cos, sin, shared_kv=None)
        return self.trunk.w_out(self.trunk.final_norm(x))

    def forward_uniform_all_states(
        self, token_ids: torch.Tensor, e_tier1: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        e_0, inj_e0, cos, sin, _ = C.trunk_compute_e0(self.trunk, token_ids, e_tier1=e_tier1, use_ckpt=False)
        shared_kv: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [
            None for _ in range(self.trunk.config.n_core)
        ]
        state = e_0
        states: List[torch.Tensor] = []
        for r in range(self.max_loops):
            state = self.trunk._loop_inject(state, e_0, inj_e0, use_ckpt=False)
            for c_idx, block in enumerate(self.trunk.core):
                kv_in = shared_kv[c_idx] if (self.trunk.config.use_shared_kv and r > 0) else None
                state, kv_out = block(state, cos, sin, shared_kv=kv_in)
                if r == 0 and self.trunk.config.use_shared_kv:
                    shared_kv[c_idx] = kv_out
            states.append(state)
        return states[0], states[1], states[2], states[3], cos, sin

    def forward_freeze_masked(
        self,
        token_ids: torch.Tensor,
        e_tier1: torch.Tensor,
        active_masks_4: torch.Tensor,  # [4, B, S, 1] bool
    ) -> torch.Tensor:
        e_0, inj_e0, cos, sin, _ = C.trunk_compute_e0(self.trunk, token_ids, e_tier1=e_tier1, use_ckpt=False)
        shared_kv: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [
            None for _ in range(self.trunk.config.n_core)
        ]
        state = e_0
        for r in range(self.max_loops):
            active_h = active_masks_4[r]
            injected = self.trunk._loop_inject(state, e_0, inj_e0, use_ckpt=False)
            cur = torch.where(active_h, injected, state)
            for c_idx, block in enumerate(self.trunk.core):
                kv_in = shared_kv[c_idx] if (self.trunk.config.use_shared_kv and r > 0) else None
                nxt, kv_out = block(cur, cos, sin, shared_kv=kv_in)
                if r == 0 and self.trunk.config.use_shared_kv:
                    shared_kv[c_idx] = kv_out
                cur = torch.where(active_h, nxt, cur)
            state = torch.where(active_h, cur, state)
        return self.forward_coda(state, cos, sin)


def train_arm_m1_anytime(
    *,
    train_u16: np.ndarray,
    val_prose_seqs: torch.Tensor,
    val_code_seqs: torch.Tensor,
    rare_mask_gpu: torch.Tensor,
    class_masks: Dict[str, torch.Tensor],
    canon_lut: torch.Tensor,
    device: torch.device,
    ckpt_dir: Path,
    final_ckpt_path: Path,
    target_tokens: int,
    batch_size: int,
    seq_len: int,
    rows_per_head: int,
    trunk_lr: float,
    engram_lr: float,
    eval_points: int,
    use_compile: bool = True,
    max_reserved_gib: float = 30.2,
) -> Optional[Tuple[Core0LoopedTrunk, AblationEngramTable, Dict[str, object]]]:
    _check_gfx1201_allocator_hygiene(device)
    arm_name = "arm_m1_anytime"

    trunk, engram = C.build_arm_f1_trunk_and_engram(
        canon_lut, device, grad_ckpt=False, rows_per_head=rows_per_head, seed=2026
    )

    if final_ckpt_path.is_file() and (ckpt_dir / f"{arm_name}_train.json").is_file():
        print(f"[{arm_name}] Loading cached trained checkpoint from {final_ckpt_path} ...", flush=True)
        ck = torch.load(final_ckpt_path, map_location="cpu", weights_only=False)
        trunk.load_state_dict(ck["trunk_state_dict"])
        C.restore_engram_buffers(engram, ck, device)
        train_res = json.loads((ckpt_dir / f"{arm_name}_train.json").read_text(encoding="utf-8"))
        return trunk, engram, train_res

    helper = AnytimeTrainHelper(trunk, max_loops=4)
    fwd_unif = torch.compile(helper.forward_uniform_all_states) if use_compile else helper.forward_uniform_all_states
    fwd_coda = torch.compile(helper.forward_coda) if use_compile else helper.forward_coda
    fwd_frz = torch.compile(helper.forward_freeze_masked) if use_compile else helper.forward_freeze_masked

    decay_params = []
    nodecay_params = []
    for n, p in trunk.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in n or "bias" in n:
            nodecay_params.append(p)
        else:
            decay_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.1},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=trunk_lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )

    tokens_per_step = batch_size * seq_len
    total_steps = max(1, target_tokens // tokens_per_step)
    warmup_steps = max(10, int(0.05 * total_steps))
    eval_every = max(1, total_steps // eval_points)
    qat_start_step = int(0.90 * total_steps)

    stride = seq_len + 1
    num_train_seqs = len(train_u16) // stride
    train_seqs = train_u16[: num_train_seqs * stride].reshape(num_train_seqs, stride)

    resume_path = ckpt_dir / f"{arm_name}_resume.pt"
    start_step = 1
    seq_cursor = 0
    trajectory: List[Dict[str, object]] = []
    step_times_ms: List[float] = []
    grad_norms: List[float] = []
    nan_count = 0
    train_elapsed_sec = 0.0

    # Use 64 seqs/domain during periodic mid-training eval to keep eval fast, full 256 at final!
    vp_fast = val_prose_seqs[:64]
    vc_fast = val_code_seqs[:64]

    def _eval_depths(vp, vc, depths=(1, 2, 4)) -> Dict[str, object]:
        out: Dict[str, object] = {}
        for r in depths:
            out[f"r{r}"] = C.evaluate_heldout_extended(
                trunk, engram, vp, vc, rare_mask_gpu, class_masks,
                device=device, num_loops=r, eval_batch_size=max(batch_size, 8),
            )
        return out

    if resume_path.is_file():
        print(f"[{arm_name}] Resuming cleanly from {resume_path} ...", flush=True)
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        trunk.load_state_dict(ck["trunk_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        C.restore_engram_buffers(engram, ck, device)
        torch.set_rng_state(ck["torch_rng_state"])
        torch.cuda.set_rng_state(ck["cuda_rng_state"], device=device)
        start_step = int(ck["step"]) + 1
        seq_cursor = int(ck["seq_cursor"])
        train_elapsed_sec = float(ck["train_elapsed_sec"])
        step_times_ms = list(ck["step_times_ms"])
        grad_norms = list(ck["grad_norms"])
        nan_count = int(ck["nan_count"])
        trajectory = list(ck["trajectory"])
    else:
        ev0 = _eval_depths(vp_fast, vc_fast, depths=(1, 4))
        trajectory.append({"step": 0, "tokens": 0, "train_sec": 0.0, **ev0})
        print(
            f"[{arm_name}] step=0/{total_steps} | R1={ev0['r1']['overall_loss']:.4f} R4={ev0['r4']['overall_loss']:.4f}",
            flush=True,
        )

    def _build_payload(cur_step: int) -> Dict[str, object]:
        pl: Dict[str, object] = {
            "arm_name": arm_name,
            "step": cur_step,
            "seq_cursor": seq_cursor,
            "train_elapsed_sec": train_elapsed_sec,
            "step_times_ms": step_times_ms,
            "grad_norms": grad_norms,
            "nan_count": nan_count,
            "trajectory": trajectory,
            "trunk_state_dict": {k: v.cpu() for k, v in trunk.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(device=device),
        }
        pl.update(C.save_engram_buffers(engram))
        return pl

    depth_gen = torch.Generator(device="cpu")
    depth_gen.manual_seed(202602)

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)

    for step in range(start_step, total_steps + 1):
        if step <= warmup_steps:
            lr_mult = step / float(warmup_steps)
        else:
            prog = (step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        cur_trunk_lr = trunk_lr * lr_mult
        cur_eng_lr = engram_lr * lr_mult
        for pg in optimizer.param_groups:
            pg["lr"] = cur_trunk_lr

        if step == qat_start_step:
            engram.enable_int4_ste()
            print(f"[{arm_name}] Enabled INT4 QAT/STE cooldown at step {step}/{total_steps}", flush=True)

        idx_start = seq_cursor % num_train_seqs
        if idx_start + batch_size <= num_train_seqs:
            batch_np = train_seqs[idx_start : idx_start + batch_size]
        else:
            p1 = train_seqs[idx_start:]
            p2 = train_seqs[: batch_size - p1.shape[0]]
            batch_np = np.concatenate([p1, p2], axis=0)
        seq_cursor += batch_size

        batch_t = torch.from_numpy(batch_np.astype(np.int64)).to(device, non_blocking=True)
        inp = batch_t[:, :-1]
        tgt = batch_t[:, 1:]

        optimizer.zero_grad(set_to_none=True)
        engram.zero_sparse_grad()

        # Prepare freeze-masked depths deterministically on CPU for step % 5 == 4
        mode = step % 5
        active_masks_4 = None
        if mode == 4:
            depths_cpu = torch.randint(1, 5, (batch_size, seq_len), generator=depth_gen, dtype=torch.int64)
            # Half the batch trains exact self-spec prefix-4 + suffix-1 freeze topology!
            half_b = batch_size // 2
            for b_i in range(half_b, batch_size):
                split_p = int(torch.randint(64, max(65, seq_len - 64), (1,), generator=depth_gen).item())
                depths_cpu[b_i, :split_p] = 4
                depths_cpu[b_i, split_p:] = 1
            depths_gpu = depths_cpu.to(device, non_blocking=True)
            r_grid = torch.arange(1, 5, device=device, dtype=torch.int64).view(4, 1, 1)
            active_masks_4 = (depths_gpu.unsqueeze(0) >= r_grid).unsqueeze(-1)  # [4, B, S, 1]

        torch.cuda.synchronize(device)
        t_step0 = time.perf_counter()

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            e_t1 = engram(inp, update_bloom=False, out_dtype=torch.bfloat16, validate_bounds=False)
            if mode == 4:
                assert active_masks_4 is not None
                u_frz = fwd_frz(inp, e_t1, active_masks_4)
                loss = chunked_factorized_ce_loss(u_frz, trunk.embed_tokens.weight, tgt, chunk_size=2048)
            else:
                h1, h2, h3, h4, cos, sin = fwd_unif(inp, e_t1)
                # 40% (r=1 + r=4), 20% (r=2 + r=4), 20% (r=3 + r=4) -> aligned anytime refinement!
                if mode in (0, 2):
                    h_low = h1
                elif mode == 1:
                    h_low = h2
                else:
                    h_low = h3
                u_low = fwd_coda(h_low, cos, sin)
                u_hi = fwd_coda(h4, cos, sin)
                loss_low = chunked_factorized_ce_loss(u_low, trunk.embed_tokens.weight, tgt, chunk_size=2048)
                loss_hi = chunked_factorized_ce_loss(u_hi, trunk.embed_tokens.weight, tgt, chunk_size=2048)
                loss = 0.35 * loss_low + 0.65 * loss_hi

        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(trunk.parameters(), 1.0).item())
        if not math.isfinite(gnorm) or not bool(torch.isfinite(loss.detach())):
            nan_count += 1
        grad_norms.append(gnorm)

        optimizer.step()
        engram.step_ablation(lr=cur_eng_lr, beta2=0.999, eps=1e-8, grad_clip_norm=1.0)

        torch.cuda.synchronize(device)
        step_ms = (time.perf_counter() - t_step0) * 1000.0
        if step > 2:
            train_elapsed_sec += step_ms / 1000.0
            step_times_ms.append(step_ms)

        if step % eval_every == 0 or step == total_steps:
            is_final = (step == total_steps)
            ev = _eval_depths(
                val_prose_seqs if is_final else vp_fast,
                val_code_seqs if is_final else vc_fast,
                depths=(1, 2, 3, 4) if is_final else (1, 2, 4),
            )
            rec = {
                "step": step,
                "tokens": step * tokens_per_step,
                "train_sec": round(train_elapsed_sec, 2),
                "train_loss": round(float(loss.detach().float().item()), 5),
                "grad_norm": round(gnorm, 4),
                **ev,
            }
            trajectory.append(rec)
            avg_ms = sum(step_times_ms[-50:]) / max(len(step_times_ms[-50:]), 1)
            toks_s = tokens_per_step / (avg_ms / 1000.0) if avg_ms > 0 else 0.0
            print(
                f"[{arm_name}] step={step:4d}/{total_steps} ({step*tokens_per_step/1e6:5.2f}M tok, "
                f"{train_elapsed_sec:6.1f}s, {avg_ms:5.1f}ms, {toks_s:7.0f} tok/s) | "
                f"R1={ev['r1']['overall_loss']:.4f} R2={ev['r2']['overall_loss']:.4f} "
                f"R4={ev['r4']['overall_loss']:.4f} (ΔR1->R4={ev['r4']['overall_loss']-ev['r1']['overall_loss']:+.4f})",
                flush=True,
            )
            if not is_final:
                C.atomic_save_torch(resume_path, _build_payload(step))

        if C.STOP_REQUESTED:
            C.atomic_save_torch(resume_path, _build_payload(step))
            print(f"[{arm_name}] SIGTERM clean atomic checkpoint saved at step {step}/{total_steps}", flush=True)
            return None

    peak_alloc, peak_res, retries = C.check_vram_and_retries(device, arm_name, max_reserved_gib=max_reserved_gib)

    C.atomic_save_torch(
        final_ckpt_path,
        {
            "arm_name": arm_name,
            "trunk_state_dict": {k: v.cpu() for k, v in trunk.state_dict().items()},
            **C.save_engram_buffers(engram),
        },
    )
    if resume_path.is_file():
        resume_path.unlink()

    mean_step_ms = sum(step_times_ms) / max(len(step_times_ms), 1)
    tok_s = tokens_per_step / (mean_step_ms / 1000.0) if mean_step_ms > 0 else 0.0
    train_res = {
        "arm_name": arm_name,
        "target_tokens": total_steps * tokens_per_step,
        "total_steps": total_steps,
        "train_elapsed_sec": round(train_elapsed_sec, 2),
        "mean_step_ms": round(mean_step_ms, 3),
        "tokens_per_sec": round(tok_s, 1),
        "peak_allocated_gib": round(peak_alloc, 4),
        "peak_reserved_gib": round(peak_res, 4),
        "num_alloc_retries": retries,
        "nan_count": nan_count,
        "final_full_524k_val": trajectory[-1],
        "trajectory": trajectory,
    }
    C.atomic_save_json(ckpt_dir / f"{arm_name}_train.json", train_res)
    return trunk, engram, train_res


# ---------------------------------------------------------------------------
# 2. Gate 2A — C++-Controlled Anytime Halting vs Random R at Exact Matched FLOPs
# ---------------------------------------------------------------------------


@torch.no_grad()
def _run_anytime_with_engram(
    trunk: Core0LoopedTrunk,
    engram: AblationEngramTable,
    token_ids: torch.Tensor,
    controller: AnytimeHaltController,
    parser_states: torch.Tensor,
    *,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Run AnytimeHaltController (anytime_loop.py) with Arm F1 Layer-2 Engram."""
    bsz, seq_len = token_ids.shape
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
        e_t1 = engram(token_ids, update_bloom=False, out_dtype=torch.bfloat16, validate_bounds=False)
        e_0, inj_e0, cos, sin, _ = C.trunk_compute_e0(trunk, token_ids, e_tier1=e_t1, use_ckpt=False)

    _, _, _, max_r = controller.config.effective_thresholds()
    core_kv_cache: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [
        None for _ in range(trunk.config.n_core)
    ]
    state = e_0
    halted = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
    halt_depths = torch.zeros((bsz, seq_len), dtype=torch.int64, device=device)

    for r in range(1, max_r + 1):
        prev_state = state
        active_mask = ~halted
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            state = _run_freeze_masked_core_step(
                trunk, state, e_0, inj_e0, cos, sin, active_mask, r, core_kv_cache
            )
            probe_logits = _coda_to_logits(trunk, state, cos, sin)
        decision = controller.decide_step(
            loop_idx_1based=r,
            h_curr=state,
            h_prev=prev_state,
            logits=probe_logits,
            parser_states=parser_states,
        )
        newly_halted = (~halted) & decision.should_halt
        if r == max_r:
            newly_halted = ~halted
        halt_depths = torch.where(newly_halted, torch.full_like(halt_depths, r), halt_depths)
        halted = halted | newly_halted
        if bool(halted.all()):
            break

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
        final_logits = _coda_to_logits(trunk, state, cos, sin)
    return final_logits, halt_depths, int(halt_depths.sum().item())


@torch.no_grad()
def _run_explicit_depths_with_engram(
    trunk: Core0LoopedTrunk,
    engram: AblationEngramTable,
    token_ids: torch.Tensor,
    target_depths: torch.Tensor,
    *,
    device: torch.device,
) -> Tuple[torch.Tensor, int]:
    max_r = int(target_depths.max().item())
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
        e_t1 = engram(token_ids, update_bloom=False, out_dtype=torch.bfloat16, validate_bounds=False)
        e_0, inj_e0, cos, sin, _ = C.trunk_compute_e0(trunk, token_ids, e_tier1=e_t1, use_ckpt=False)
        core_kv_cache: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [
            None for _ in range(trunk.config.n_core)
        ]
        state = e_0
        for r in range(1, max_r + 1):
            active_mask = target_depths >= r
            state = _run_freeze_masked_core_step(
                trunk, state, e_0, inj_e0, cos, sin, active_mask, r, core_kv_cache
            )
        logits = _coda_to_logits(trunk, state, cos, sin)
    return logits, int(target_depths.sum().item())


@torch.no_grad()
def run_gate_2a_anytime_eval(
    trunk: Core0LoopedTrunk,
    engram: AblationEngramTable,
    val_prose_seqs: torch.Tensor,
    val_code_seqs: torch.Tensor,
    lexer_bridge: C.BatchLexerBridge,
    *,
    device: torch.device,
    n_seqs_per_domain: int = 64,
    batch_size: int = 4,
) -> Dict[str, object]:
    trunk.eval()
    engram.eval()
    vp = val_prose_seqs[:n_seqs_per_domain]
    vc = val_code_seqs[:n_seqs_per_domain]

    _, _, ps_prose_np, _ = lexer_bridge.scan_batch(
        vp[:, :-1].numpy().astype(np.uint16), need_struct_num=False, need_parser_state=True, default_code_mode=False
    )
    _, _, ps_code_np, _ = lexer_bridge.scan_batch(
        vc[:, :-1].numpy().astype(np.uint16), need_struct_num=False, need_parser_state=True, default_code_mode=True
    )
    assert ps_prose_np is not None and ps_code_np is not None

    # 1. Fixed R=1, 2, 3, 4 ceilings/baselines on exact same 131K val slice!
    fixed_results: Dict[str, Dict[str, float]] = {}
    for r in (1, 2, 3, 4):
        p_sum, p_cnt, c_sum, c_cnt = 0.0, 0, 0.0, 0
        for dom_seqs, is_code in ((vp, False), (vc, True)):
            for s0 in range(0, dom_seqs.shape[0], batch_size):
                b = dom_seqs[s0 : s0 + batch_size].to(device)
                inp, tgt = b[:, :-1], b[:, 1:]
                d = torch.full_like(inp, r)
                logits, _ = _run_explicit_depths_with_engram(trunk, engram, inp, d, device=device)
                ls = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tgt.reshape(-1), reduction="sum").item())
                nc = int(tgt.numel())
                if is_code:
                    c_sum += ls
                    c_cnt += nc
                else:
                    p_sum += ls
                    p_cnt += nc
        ov = (p_sum + c_sum) / (p_cnt + c_cnt)
        fixed_results[f"fixed_R{r}"] = {
            "mean_r": float(r),
            "overall_loss": round(ov, 5),
            "overall_ppl": round(math.exp(min(ov, 20.0)), 4),
            "prose_loss": round(p_sum / p_cnt, 5),
            "code_loss": round(c_sum / c_cnt, 5),
        }
        print(
            f"[gate2a] Fixed R={r} | overall={ov:.5f} (ppl={math.exp(min(ov,20.0)):.2f}) | "
            f"prose={p_sum/p_cnt:.5f} code={c_sum/c_cnt:.5f}",
            flush=True,
        )

    # 2. Evaluate C++ Anytime Controllers vs Exact FLOP-Matched Random R!
    # Policy A: Full anytime range [1..4] on prose & code, parser-forced R=1 on boilerplate/punct,
    #           confident_or_converged across 3 operating points (low / medium / high effort)
    # Policy B: Strict anytime_loop.py DEFAULT_PARSER_BOUNDS (PROSE=(1,2), HARD_CODE=(2,4), BOILERPLATE=(1,1))
    open_bounds = dict(DEFAULT_PARSER_BOUNDS)
    open_bounds[ParserState.PROSE] = (1, 4)
    open_bounds[ParserState.HARD_CODE] = (1, 4)
    open_bounds[ParserState.BOILERPLATE] = (1, 1)

    configs = [
        (
            "anytime_default_bounds_medium",
            AnytimeLoopConfig(
                min_loops=1, max_loops=4, conv_tol=0.05, margin_threshold=2.2, entropy_threshold=1.5,
                halt_policy="converged_or_confident", reasoning_effort="medium",
                parser_bounds=dict(DEFAULT_PARSER_BOUNDS),
            ),
        ),
        (
            "anytime_full_range_low",
            AnytimeLoopConfig(
                min_loops=1, max_loops=4, conv_tol=0.06, margin_threshold=2.0, entropy_threshold=2.0,
                halt_policy="converged_or_confident", reasoning_effort="low",
                parser_bounds=open_bounds,
            ),
        ),
        (
            "anytime_full_range_medium",
            AnytimeLoopConfig(
                min_loops=1, max_loops=4, conv_tol=0.04, margin_threshold=2.2, entropy_threshold=1.6,
                halt_policy="converged_or_confident", reasoning_effort="medium",
                parser_bounds=open_bounds,
            ),
        ),
        (
            "anytime_full_range_high",
            AnytimeLoopConfig(
                min_loops=1, max_loops=4, conv_tol=0.04, margin_threshold=2.2, entropy_threshold=1.6,
                halt_policy="converged_or_confident", reasoning_effort="high",
                parser_bounds=open_bounds,
            ),
        ),
    ]

    controller_evals: Dict[str, object] = {}
    for cfg_name, cfg in configs:
        ctrl = AnytimeHaltController(cfg)
        any_p_sum, any_c_sum = 0.0, 0.0
        rnd_p_sum, rnd_c_sum = 0.0, 0.0
        p_cnt, c_cnt = 0, 0
        any_iters_total, rnd_iters_total = 0, 0
        state_r_sum: Dict[str, float] = {}
        state_r_cnt: Dict[str, int] = {}

        # Also check exact Arm A vs Arm B Coda parity on first batch!
        coda_parity_max_diff = 0.0

        for dom_seqs, ps_np, is_code in ((vp, ps_prose_np, False), (vc, ps_code_np, True)):
            for b_idx, s0 in enumerate(range(0, dom_seqs.shape[0], batch_size)):
                b = dom_seqs[s0 : s0 + batch_size].to(device)
                inp, tgt = b[:, :-1], b[:, 1:]
                ps_t = torch.from_numpy(ps_np[s0 : s0 + batch_size]).to(device, dtype=torch.int64)

                any_logits, halt_depths, any_it = _run_anytime_with_engram(
                    trunk, engram, inp, ctrl, ps_t, device=device
                )
                if b_idx == 0 and not is_code:
                    chk_logits, _ = _run_explicit_depths_with_engram(trunk, engram, inp, halt_depths, device=device)
                    coda_parity_max_diff = float((any_logits.float() - chk_logits.float()).abs().max().item())

                # Exact FLOP-matched Random R (identical multiset of halt_depths!)
                rand_depths = sample_flop_matched_random_depths(halt_depths, seed=1337 + b_idx + (1000 if is_code else 0))
                rnd_logits, rnd_it = _run_explicit_depths_with_engram(
                    trunk, engram, inp, rand_depths, device=device
                )
                any_iters_total += any_it
                rnd_iters_total += rnd_it

                ls_any = float(F.cross_entropy(any_logits.reshape(-1, any_logits.shape[-1]).float(), tgt.reshape(-1), reduction="sum").item())
                ls_rnd = float(F.cross_entropy(rnd_logits.reshape(-1, rnd_logits.shape[-1]).float(), tgt.reshape(-1), reduction="sum").item())
                nc = int(tgt.numel())
                if is_code:
                    any_c_sum += ls_any
                    rnd_c_sum += ls_rnd
                    c_cnt += nc
                else:
                    any_p_sum += ls_any
                    rnd_p_sum += ls_rnd
                    p_cnt += nc

                for st in ParserState:
                    m = ps_t == int(st)
                    mc = int(m.sum().item())
                    if mc > 0:
                        state_r_sum[st.name] = state_r_sum.get(st.name, 0.0) + float(halt_depths[m].float().sum().item())
                        state_r_cnt[st.name] = state_r_cnt.get(st.name, 0) + mc

        tot_tok = p_cnt + c_cnt
        any_ov = (any_p_sum + any_c_sum) / tot_tok
        rnd_ov = (rnd_p_sum + rnd_c_sum) / tot_tok
        mean_r = any_iters_total / float(tot_tok)
        delta_ov = any_ov - rnd_ov
        per_state_r = {k: round(state_r_sum[k] / state_r_cnt[k], 3) for k in sorted(state_r_sum)}

        controller_evals[cfg_name] = {
            "exact_flop_match": (any_iters_total == rnd_iters_total),
            "total_core_iters": any_iters_total,
            "mean_r": round(mean_r, 4),
            "coda_parity_max_diff": round(coda_parity_max_diff, 6),
            "anytime_overall_loss": round(any_ov, 5),
            "anytime_overall_ppl": round(math.exp(min(any_ov, 20.0)), 4),
            "anytime_prose_loss": round(any_p_sum / p_cnt, 5),
            "anytime_code_loss": round(any_c_sum / c_cnt, 5),
            "random_overall_loss": round(rnd_ov, 5),
            "random_overall_ppl": round(math.exp(min(rnd_ov, 20.0)), 4),
            "random_prose_loss": round(rnd_p_sum / p_cnt, 5),
            "random_code_loss": round(rnd_c_sum / c_cnt, 5),
            "delta_anytime_minus_random_overall": round(delta_ov, 5),
            "delta_anytime_minus_random_prose": round((any_p_sum - rnd_p_sum) / p_cnt, 5),
            "delta_anytime_minus_random_code": round((any_c_sum - rnd_c_sum) / c_cnt, 5),
            "beats_random_at_matched_flops": (any_iters_total == rnd_iters_total) and (delta_ov < 0.0),
            "per_state_mean_r": per_state_r,
        }
        print(
            f"[gate2a] {cfg_name:30s} | R_bar={mean_r:.3f} | Anytime={any_ov:.5f} vs Rand={rnd_ov:.5f} "
            f"(Δ={delta_ov:+.5f}, flop_match={any_iters_total==rnd_iters_total}) | states={per_state_r}",
            flush=True,
        )

    best_cfg = min(
        controller_evals.items(),
        key=lambda kv: float(kv[1]["delta_anytime_minus_random_overall"]),  # type: ignore[index]
    )
    monotone_r1_to_r4 = (
        fixed_results["fixed_R4"]["overall_loss"] < fixed_results["fixed_R2"]["overall_loss"] < fixed_results["fixed_R1"]["overall_loss"]
    )
    gate2a_pass = bool(best_cfg[1]["beats_random_at_matched_flops"]) and monotone_r1_to_r4  # type: ignore[index]

    return {
        "eval_tokens_total": int((vp.shape[0] + vc.shape[0]) * (vp.shape[1] - 1)),
        "fixed_depths": fixed_results,
        "monotone_r1_to_r4": monotone_r1_to_r4,
        "controllers": controller_evals,
        "best_controller": best_cfg[0],
        "gate2a_verdict": "PASS" if gate2a_pass else "FAIL",
    }


# ---------------------------------------------------------------------------
# 3. Gate 2B — Live Freeze-Masked R=1->4 Self-Speculative Decoding on GPU 0
# ---------------------------------------------------------------------------


class KVCachedCore0Decoder:
    """Zero-allocation static-KV-cache R=K standard & R=1->K self-speculative decoder on GPU 0."""

    def __init__(
        self,
        trunk: Core0LoopedTrunk,
        engram: AblationEngramTable,
        *,
        max_seq_len: int = 512,
        target_loops: int = 4,
        draft_loops: int = 1,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.trunk = trunk
        self.engram = engram
        self.max_seq_len = max_seq_len
        self.target_loops = target_loops
        self.draft_loops = draft_loops
        self.dtype = dtype
        self.device = next(trunk.parameters()).device

        cfg = trunk.config
        self.n_pre = cfg.n_prelude
        self.n_core = cfg.n_core
        self.n_coda = cfg.n_coda
        self.n_kv = cfg.num_kv_heads
        self.head_dim = cfg.head_dim

        # Pre-allocate static KV caches (zero dynamic reallocs -> num_alloc_retries == 0!)
        self.pre_k = [torch.empty((1, self.n_kv, max_seq_len, self.head_dim), dtype=dtype, device=self.device) for _ in range(self.n_pre)]
        self.pre_v = [torch.empty((1, self.n_kv, max_seq_len, self.head_dim), dtype=dtype, device=self.device) for _ in range(self.n_pre)]
        self.core_k = [torch.empty((1, self.n_kv, max_seq_len, self.head_dim), dtype=dtype, device=self.device) for _ in range(self.n_core)]
        self.core_v = [torch.empty((1, self.n_kv, max_seq_len, self.head_dim), dtype=dtype, device=self.device) for _ in range(self.n_core)]
        self.coda_k = [torch.empty((1, self.n_kv, max_seq_len, self.head_dim), dtype=dtype, device=self.device) for _ in range(self.n_coda)]
        self.coda_v = [torch.empty((1, self.n_kv, max_seq_len, self.head_dim), dtype=dtype, device=self.device) for _ in range(self.n_coda)]

        # Pre-compute full RoPE table once in FP32, cast to dtype
        cos_full, sin_full = trunk.rope(max_seq_len, device=self.device, dtype=dtype)
        self.cos_full = cos_full
        self.sin_full = sin_full

    @torch.no_grad()
    def _block_step(
        self,
        block,
        x: torch.Tensor,
        start_pos: int,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        write_kv: bool,
    ) -> torch.Tensor:
        bsz, m, _ = x.shape
        end_pos = start_pos + m
        cos = self.cos_full[:, :, start_pos:end_pos, :]
        sin = self.sin_full[:, :, start_pos:end_pos, :]

        attn = block.attn
        normed = block.attn_norm(x)
        q = attn.w_q(normed).view(bsz, m, attn.num_heads, attn.head_dim).transpose(1, 2)
        q = _apply_rope(attn.q_norm(q), cos.to(q.dtype), sin.to(q.dtype))

        if write_kv:
            k_new = attn.w_k(normed).view(bsz, m, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
            v_new = attn.w_v(normed).view(bsz, m, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
            k_new = _apply_rope(attn.k_norm(k_new), cos.to(k_new.dtype), sin.to(k_new.dtype))
            k_buf[:, :, start_pos:end_pos, :] = k_new.to(self.dtype)
            v_buf[:, :, start_pos:end_pos, :] = v_new.to(self.dtype)

        k_all = k_buf[:, :, :end_pos, :].to(q.dtype)
        v_all = v_buf[:, :, :end_pos, :].to(q.dtype)

        if m == 1:
            out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False, enable_gqa=(attn.num_groups > 1))
        else:
            q_idx = torch.arange(m, device=x.device).unsqueeze(1) + start_pos
            k_idx = torch.arange(end_pos, device=x.device).unsqueeze(0)
            mask = (k_idx <= q_idx).view(1, 1, m, end_pos)
            out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask, is_causal=False, enable_gqa=(attn.num_groups > 1))

        out = out.transpose(1, 2).contiguous().view(bsz, m, attn.num_heads * attn.head_dim)
        x = x + attn.w_o(out)
        x = x + block.mlp(block.mlp_norm(x))
        return x

    @torch.no_grad()
    def _forward_slice(
        self,
        full_tokens: torch.Tensor,  # [1, end_pos]
        start_pos: int,
        num_loops: int,
    ) -> torch.Tensor:
        """Process tokens[start_pos : end_pos] writing KVs into slots [start_pos : end_pos]."""
        # Compute Tier-1 Engram using up to 3 preceding tokens for exact causal n-gram keys!
        end_pos = int(full_tokens.shape[1])
        eng_ctx_start = max(0, start_pos - 3)
        eng_slice = full_tokens[:, eng_ctx_start:end_pos]
        m = end_pos - start_pos

        with torch.amp.autocast(device_type=self.device.type, dtype=self.dtype, enabled=(self.dtype == torch.bfloat16)):
            e_all = self.engram(eng_slice, update_bloom=False, out_dtype=self.dtype, validate_bounds=False)
            e_t1 = e_all[:, -m:, :]

            tok_m = full_tokens[:, start_pos:end_pos]
            x = self.trunk.w_in(self.trunk.embed_tokens(tok_m)).to(self.dtype)

            for i, blk in enumerate(self.trunk.prelude):
                x = self._block_step(blk, x, start_pos, self.pre_k[i], self.pre_v[i], write_kv=True)

            # Layer-2 Context-Gated Engram injection
            e_in = e_t1
            if self.trunk.tier1_engram_ctx_gate is not None and self.trunk.tier1_engram_norm is not None:
                n_sub = self.trunk.config.tier1_engram_num_subheads
                sub_dim = self.trunk.config.engram_dim // n_sub
                g = torch.sigmoid(self.trunk.tier1_engram_ctx_gate(self.trunk.tier1_engram_norm(x)))
                e_in = (e_in.view(1, m, n_sub, sub_dim) * g.to(e_in.dtype).unsqueeze(-1)).view(
                    1, m, self.trunk.config.engram_dim
                )
            x = x + self.trunk.tier1_engram_proj(e_in).to(x.dtype)

            e_0 = x
            inj_e0 = self.trunk.w_inj(e_0)
            state = e_0
            for r in range(num_loops):
                state = self.trunk._loop_inject(state, e_0, inj_e0, use_ckpt=False)
                for i, blk in enumerate(self.trunk.core):
                    state = self._block_step(
                        blk, state, start_pos, self.core_k[i], self.core_v[i], write_kv=(r == 0)
                    )

            for i, blk in enumerate(self.trunk.coda):
                state = self._block_step(blk, state, start_pos, self.coda_k[i], self.coda_v[i], write_kv=True)

            u_out = self.trunk.w_out(self.trunk.final_norm(state))
            logits = F.linear(u_out, self.trunk.embed_tokens.weight)
        return logits

    @torch.no_grad()
    def generate_standard_kv(self, prompt_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        seq = prompt_ids.clone()
        # Prefill prompt at R=target_loops
        logits = self._forward_slice(seq, start_pos=0, num_loops=self.target_loops)
        nxt = int(torch.argmax(logits[0, -1]).item())
        seq = torch.cat([seq, torch.tensor([[nxt]], dtype=seq.dtype, device=seq.device)], dim=1)
        for _ in range(max_new_tokens - 1):
            start_pos = int(seq.shape[1]) - 1
            logits = self._forward_slice(seq, start_pos=start_pos, num_loops=self.target_loops)
            nxt = int(torch.argmax(logits[0, -1]).item())
            seq = torch.cat([seq, torch.tensor([[nxt]], dtype=seq.dtype, device=seq.device)], dim=1)
        return seq

    @torch.no_grad()
    def generate_self_spec_kv(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        max_gamma: int = 4,
        use_adaptive_gamma: bool = False,
        adaptive_margin_low: float = 0.5,
        adaptive_margin_high: float = 2.5,
    ) -> Tuple[torch.Tensor, SelfSpecStats]:
        seq = prompt_ids.clone()
        prompt_len = int(seq.shape[1])
        # Prefill prompt [0..prompt_len-2] at R=target_loops, leaving token prompt_len-1 for loop!
        # Or prefill full prompt [0..prompt_len-1] at R=target_loops to get first exact token!
        logits0 = self._forward_slice(seq, start_pos=0, num_loops=self.target_loops)
        first_tok = int(torch.argmax(logits0[0, -1]).item())
        seq = torch.cat([seq, torch.tensor([[first_tok]], dtype=seq.dtype, device=seq.device)], dim=1)
        generated = 1
        verify_calls = 1
        r1_calls = 0
        total_drafted = 0
        total_accepted = 0

        # Invariant: KV slots [0 .. len(seq) - 2] hold EXACT verified R=target_loops KVs!
        # Token at index `len(seq) - 1` has NOT been fed into R=target_loops KV yet.
        while generated < max_new_tokens:
            remaining = max_new_tokens - generated
            unprocessed_pos = int(seq.shape[1]) - 1

            if remaining <= 1 or max_gamma <= 0:
                t_logits = self._forward_slice(seq, start_pos=unprocessed_pos, num_loops=self.target_loops)
                verify_calls += 1
                nxt = int(torch.argmax(t_logits[0, -1]).item())
                seq = torch.cat([seq, torch.tensor([[nxt]], dtype=seq.dtype, device=seq.device)], dim=1)
                generated += 1
                continue

            # Step 1: R=1 draft probe at `unprocessed_pos` (prefix [0..unprocessed_pos-1] frozen at R=4!)
            cur_seq = seq
            first_draft_logits = self._forward_slice(cur_seq, start_pos=unprocessed_pos, num_loops=self.draft_loops)[0, -1]
            r1_calls += 1

            max_g = min(max_gamma, remaining - 1)
            if not use_adaptive_gamma:
                gamma = max_g
            else:
                top2 = torch.topk(first_draft_logits.float(), k=2).values
                margin = float((top2[0] - top2[1]).item())
                if margin < adaptive_margin_low:
                    gamma = 0
                elif margin >= adaptive_margin_high:
                    gamma = max_g
                else:
                    frac = (margin - adaptive_margin_low) / max(1e-6, adaptive_margin_high - adaptive_margin_low)
                    gamma = max(1, int(round(frac * max_g)))

            if gamma == 0:
                # Overwrite draft slot `unprocessed_pos` with exact R=4 pass!
                t_logits = self._forward_slice(seq, start_pos=unprocessed_pos, num_loops=self.target_loops)
                verify_calls += 1
                nxt = int(torch.argmax(t_logits[0, -1]).item())
                seq = torch.cat([seq, torch.tensor([[nxt]], dtype=seq.dtype, device=seq.device)], dim=1)
                generated += 1
                continue

            # Step 2: Draft `gamma` tokens at R=1 (writing temporary draft KVs into slots unprocessed_pos..unprocessed_pos+gamma-1)
            draft_tokens: List[int] = []
            cur_logits = first_draft_logits
            for d_i in range(gamma):
                dtok = int(torch.argmax(cur_logits).item())
                draft_tokens.append(dtok)
                cur_seq = torch.cat([cur_seq, torch.tensor([[dtok]], dtype=seq.dtype, device=seq.device)], dim=1)
                if d_i + 1 < gamma:
                    cur_logits = self._forward_slice(
                        cur_seq, start_pos=unprocessed_pos + d_i + 1, num_loops=self.draft_loops
                    )[0, -1]
                    r1_calls += 1

            total_drafted += gamma

            # Step 3: Parallel R=target_loops verify over ALL `gamma + 1` tokens [unprocessed_pos .. unprocessed_pos + gamma]!
            # Overwrites slots [unprocessed_pos .. unprocessed_pos + gamma] with exact R=4 KVs!
            verify_logits = self._forward_slice(cur_seq, start_pos=unprocessed_pos, num_loops=self.target_loops)
            verify_calls += 1

            accepted_tokens: List[int] = []
            rejected = False
            for i in range(gamma):
                ttok = int(torch.argmax(verify_logits[0, i]).item())
                if ttok == draft_tokens[i]:
                    accepted_tokens.append(dtok := draft_tokens[i])
                    total_accepted += 1
                else:
                    accepted_tokens.append(ttok)
                    rejected = True
                    break

            if not rejected and (generated + len(accepted_tokens) < max_new_tokens):
                btok = int(torch.argmax(verify_logits[0, gamma]).item())
                accepted_tokens.append(btok)

            take = accepted_tokens[: max_new_tokens - generated]
            seq = torch.cat([seq, torch.tensor([take], dtype=seq.dtype, device=seq.device)], dim=1)
            generated += len(take)

        assert int(seq.shape[1]) == prompt_len + max_new_tokens
        acc_rate = float(total_accepted) / float(max(1, total_drafted))
        mean_tok_v = float(generated) / float(max(1, verify_calls))
        cost_r1 = float(self.n_pre + self.n_core * self.draft_loops + self.n_coda)
        cost_rk = float(self.n_pre + self.n_core * self.target_loops + self.n_coda)
        theo_sp = (float(generated) * cost_rk) / max(1e-6, float(r1_calls) * cost_r1 + float(verify_calls) * 1.10 * cost_rk)

        return seq, SelfSpecStats(
            tokens_generated=generated,
            verify_calls=verify_calls,
            r1_calls=r1_calls,
            total_drafted=total_drafted,
            total_accepted=total_accepted,
            acceptance_rate=acc_rate,
            mean_tokens_per_verify=mean_tok_v,
            theoretical_speedup_bw_model=theo_sp,
        )


@torch.no_grad()
def _run_uncached_self_spec_parity(
    trunk: Core0LoopedTrunk,
    engram: AblationEngramTable,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    *,
    max_gamma: int = 4,
    use_adaptive_gamma: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, SelfSpecStats, float, float]:
    """Uncached exact SelfSpeculativeDecoder parity check (matching self_spec.py + Arm F1 Engram)."""
    device = prompt_ids.device

    def fwd_logits(seq: torch.Tensor, num_loops: int) -> torch.Tensor:
        e_t1 = engram(seq, update_bloom=False, out_dtype=torch.float32, validate_bounds=False)
        u_out, _ = trunk.forward_hidden(seq, num_loops=num_loops, e_tier1=e_t1, grad_ckpt=False)
        return F.linear(u_out, trunk.embed_tokens.weight)

    def fwd_freeze(seq: torch.Tensor, depths: torch.Tensor) -> torch.Tensor:
        e_t1 = engram(seq, update_bloom=False, out_dtype=torch.float32, validate_bounds=False)
        e_0, inj_e0, cos, sin, _ = C.trunk_compute_e0(trunk, seq, e_tier1=e_t1, use_ckpt=False)
        core_kv: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None for _ in range(trunk.config.n_core)]
        state = e_0
        for r in range(1, int(depths.max().item()) + 1):
            state = _run_freeze_masked_core_step(trunk, state, e_0, inj_e0, cos, sin, depths >= r, r, core_kv)
        return _coda_to_logits(trunk, state, cos, sin)

    # Standard R=4
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    seq_std = prompt_ids.clone()
    for _ in range(max_new_tokens):
        nxt = int(torch.argmax(fwd_logits(seq_std, 4)[0, -1]).item())
        seq_std = torch.cat([seq_std, torch.tensor([[nxt]], dtype=seq_std.dtype, device=device)], dim=1)
    torch.cuda.synchronize(device)
    dt_std = time.perf_counter() - t0

    # Self-spec R=1 -> 4
    torch.cuda.synchronize(device)
    t1 = time.perf_counter()
    seq_sp = prompt_ids.clone()
    generated = 0
    verify_calls = 0
    r1_calls = 0
    total_drafted = 0
    total_accepted = 0
    while generated < max_new_tokens:
        rem = max_new_tokens - generated
        vlen = int(seq_sp.shape[1])
        if rem <= 1 or max_gamma <= 0:
            nxt = int(torch.argmax(fwd_logits(seq_sp, 4)[0, -1]).item())
            verify_calls += 1
            seq_sp = torch.cat([seq_sp, torch.tensor([[nxt]], dtype=seq_sp.dtype, device=device)], dim=1)
            generated += 1
            continue
        depths = torch.full((1, vlen), 1, dtype=torch.int64, device=device)
        if vlen > 1:
            depths[:, : vlen - 1] = 4
        d_logits = fwd_freeze(seq_sp, depths)[0, -1]
        r1_calls += 1
        max_g = min(max_gamma, rem - 1)
        if not use_adaptive_gamma:
            gamma = max_g
        else:
            top2 = torch.topk(d_logits.float(), k=2).values
            margin = float((top2[0] - top2[1]).item())
            gamma = 0 if margin < 0.5 else (max_g if margin >= 2.5 else max(1, int(round(((margin - 0.5) / 2.0) * max_g))))
        if gamma == 0:
            nxt = int(torch.argmax(fwd_logits(seq_sp, 4)[0, -1]).item())
            verify_calls += 1
            seq_sp = torch.cat([seq_sp, torch.tensor([[nxt]], dtype=seq_sp.dtype, device=device)], dim=1)
            generated += 1
            continue
        drafts: List[int] = []
        cur = seq_sp
        cl = d_logits
        for di in range(gamma):
            dtok = int(torch.argmax(cl).item())
            drafts.append(dtok)
            cur = torch.cat([cur, torch.tensor([[dtok]], dtype=seq_sp.dtype, device=device)], dim=1)
            if di + 1 < gamma:
                dp = torch.full((1, int(cur.shape[1])), 1, dtype=torch.int64, device=device)
                if vlen > 1:
                    dp[:, : vlen - 1] = 4
                cl = fwd_freeze(cur, dp)[0, -1]
                r1_calls += 1
        total_drafted += gamma
        v_logits = fwd_logits(cur, 4)
        verify_calls += 1
        base = vlen - 1
        acc: List[int] = []
        rej = False
        for i in range(gamma):
            ttok = int(torch.argmax(v_logits[0, base + i]).item())
            if ttok == drafts[i]:
                acc.append(drafts[i])
                total_accepted += 1
            else:
                acc.append(ttok)
                rej = True
                break
        if not rej and (generated + len(acc) < max_new_tokens):
            acc.append(int(torch.argmax(v_logits[0, base + gamma]).item()))
        take = acc[: max_new_tokens - generated]
        seq_sp = torch.cat([seq_sp, torch.tensor([take], dtype=seq_sp.dtype, device=device)], dim=1)
        generated += len(take)
    torch.cuda.synchronize(device)
    dt_sp = time.perf_counter() - t1

    cost_r1 = float(trunk.config.n_prelude + trunk.config.n_core * 1 + trunk.config.n_coda)
    cost_r4 = float(trunk.config.n_prelude + trunk.config.n_core * 4 + trunk.config.n_coda)
    theo = (generated * cost_r4) / max(1e-6, r1_calls * cost_r1 + verify_calls * 1.10 * cost_r4)
    st = SelfSpecStats(
        tokens_generated=generated,
        verify_calls=verify_calls,
        r1_calls=r1_calls,
        total_drafted=total_drafted,
        total_accepted=total_accepted,
        acceptance_rate=float(total_accepted) / float(max(1, total_drafted)),
        mean_tokens_per_verify=float(generated) / float(max(1, verify_calls)),
        theoretical_speedup_bw_model=theo,
    )
    return seq_std, seq_sp, st, dt_std, dt_sp


@torch.no_grad()
def run_gate_2b_self_spec(
    trunk: Core0LoopedTrunk,
    engram: AblationEngramTable,
    val_prose_seqs: torch.Tensor,
    val_code_seqs: torch.Tensor,
    *,
    device: torch.device,
    prompt_len: int = 128,
    gen_tokens: int = 128,
) -> Dict[str, object]:
    trunk.eval()
    engram.eval()

    # 8 real held-out prompts: 4 prose + 4 code!
    prompts: List[Tuple[str, torch.Tensor]] = []
    for i in range(4):
        prompts.append((f"prose_{i}", val_prose_seqs[i : i + 1, :prompt_len].to(device)))
    for i in range(4):
        prompts.append((f"code_{i}", val_code_seqs[i : i + 1, :prompt_len].to(device)))

    # 1. Uncached self_spec.py exact parity check on 2 prompts (1 prose + 1 code, 64 tok) in FP32
    uncached_checks = []
    for pname, pids in (prompts[0], prompts[4]):
        s_std, s_sp, st_u, dt_std, dt_sp = _run_uncached_self_spec_parity(
            trunk, engram, pids, max_new_tokens=64, max_gamma=4, use_adaptive_gamma=False
        )
        exact_eq = bool(torch.equal(s_std, s_sp))
        uncached_checks.append(
            {
                "prompt": pname,
                "gen_tokens": 64,
                "greedy_bit_exact_parity": exact_eq,
                "acceptance_rate": round(st_u.acceptance_rate, 4),
                "mean_tokens_per_verify": round(st_u.mean_tokens_per_verify, 3),
                "std_tok_s": round(64.0 / max(1e-6, dt_std), 2),
                "spec_tok_s": round(64.0 / max(1e-6, dt_sp), 2),
                "wall_speedup_x": round(dt_std / max(1e-6, dt_sp), 3),
                "theoretical_bw_speedup_x": round(st_u.theoretical_speedup_bw_model, 3),
            }
        )
        print(
            f"[gate2b-uncached] {pname:8s} | parity={exact_eq} | alpha={st_u.acceptance_rate:.3f} | "
            f"tok/verify={st_u.mean_tokens_per_verify:.2f} | wall_speedup={dt_std/max(1e-6,dt_sp):.2f}x",
            flush=True,
        )

    # 2. Production Static-KV-Cached R=1->4 Self-Spec on ALL 8 prompts (128 tok each = 1,024 tok)
    # Use FP32 for guaranteed bit-exact batch-1 vs batch-5 greedy parity, AND also measure BF16 speed+parity!
    kv_results: Dict[str, object] = {}
    for dtype_label, dtype in (("fp32_exact", torch.float32), ("bf16_fast", torch.bfloat16)):
        dec = KVCachedCore0Decoder(
            trunk, engram, max_seq_len=prompt_len + gen_tokens + 16, target_loops=4, draft_loops=1, dtype=dtype
        )
        # Warmup GPU 0 kernels once
        _ = dec.generate_standard_kv(prompts[0][1], 8)
        _ = dec.generate_self_spec_kv(prompts[0][1], 8, max_gamma=4, use_adaptive_gamma=False)
        torch.cuda.synchronize(device)

        # Standard R=4 baseline across all 8 prompts
        std_seqs: Dict[str, torch.Tensor] = {}
        torch.cuda.synchronize(device)
        t_std0 = time.perf_counter()
        for pname, pids in prompts:
            std_seqs[pname] = dec.generate_standard_kv(pids, gen_tokens)
        torch.cuda.synchronize(device)
        std_elapsed = time.perf_counter() - t_std0
        total_gen = len(prompts) * gen_tokens
        std_tok_s = total_gen / max(1e-6, std_elapsed)

        modes_out: Dict[str, object] = {}
        for mode_name, adapt in (("fixed_gamma4", False), ("adaptive_margin_governor", True)):
            all_exact = True
            exact_count = 0
            tot_drafted = 0
            tot_accepted = 0
            tot_verify = 0
            tot_r1 = 0
            per_prompt = []

            torch.cuda.synchronize(device)
            t_sp0 = time.perf_counter()
            for pname, pids in prompts:
                sp_seq, st = dec.generate_self_spec_kv(
                    pids, gen_tokens, max_gamma=4, use_adaptive_gamma=adapt
                )
                eq = bool(torch.equal(std_seqs[pname], sp_seq))
                all_exact = all_exact and eq
                exact_count += int(eq)
                tot_drafted += st.total_drafted
                tot_accepted += st.total_accepted
                tot_verify += st.verify_calls
                tot_r1 += st.r1_calls
                per_prompt.append(
                    {
                        "prompt": pname,
                        "exact_parity": eq,
                        "alpha": round(st.acceptance_rate, 4),
                        "tok_per_verify": round(st.mean_tokens_per_verify, 3),
                    }
                )
            torch.cuda.synchronize(device)
            sp_elapsed = time.perf_counter() - t_sp0
            sp_tok_s = total_gen / max(1e-6, sp_elapsed)
            agg_alpha = tot_accepted / float(max(1, tot_drafted))
            agg_tpv = total_gen / float(max(1, tot_verify))
            cost_r1 = float(trunk.config.n_prelude + trunk.config.n_core * 1 + trunk.config.n_coda)
            cost_r4 = float(trunk.config.n_prelude + trunk.config.n_core * 4 + trunk.config.n_coda)
            theo_sp = (total_gen * cost_r4) / max(1e-6, tot_r1 * cost_r1 + tot_verify * 1.10 * cost_r4)

            modes_out[mode_name] = {
                "all_prompts_bit_exact_parity": all_exact,
                "exact_parity_prompts": f"{exact_count}/{len(prompts)}",
                "total_generated_tokens": total_gen,
                "acceptance_rate_alpha": round(agg_alpha, 4),
                "mean_tokens_per_verify": round(agg_tpv, 3),
                "total_drafted": tot_drafted,
                "total_accepted": tot_accepted,
                "total_verify_calls": tot_verify,
                "total_r1_calls": tot_r1,
                "std_r4_tok_s": round(std_tok_s, 2),
                "self_spec_tok_s": round(sp_tok_s, 2),
                "measured_gpu_wall_speedup_x": round(sp_tok_s / max(1e-6, std_tok_s), 3),
                "theoretical_bw_speedup_x": round(theo_sp, 3),
                "per_prompt": per_prompt,
            }
            print(
                f"[gate2b-kv-{dtype_label}] {mode_name:24s} | parity={exact_count}/{len(prompts)} | "
                f"alpha={agg_alpha:.4f} | tok/verify={agg_tpv:.2f} | "
                f"std={std_tok_s:.1f} tok/s -> spec={sp_tok_s:.1f} tok/s ({sp_tok_s/max(1e-6,std_tok_s):.3f}x, theo={theo_sp:.3f}x)",
                flush=True,
            )

        kv_results[dtype_label] = {
            "std_r4_elapsed_sec": round(std_elapsed, 3),
            "std_r4_tok_s": round(std_tok_s, 2),
            "modes": modes_out,
        }

    fp32_fixed = kv_results["fp32_exact"]["modes"]["fixed_gamma4"]  # type: ignore[index]
    fp32_adapt = kv_results["fp32_exact"]["modes"]["adaptive_margin_governor"]  # type: ignore[index]
    bf16_fixed = kv_results["bf16_fast"]["modes"]["fixed_gamma4"]  # type: ignore[index]
    bf16_adapt = kv_results["bf16_fast"]["modes"]["adaptive_margin_governor"]  # type: ignore[index]
    best_wall_sp = max(
        float(fp32_fixed["measured_gpu_wall_speedup_x"]),
        float(fp32_adapt["measured_gpu_wall_speedup_x"]),
        float(bf16_fixed["measured_gpu_wall_speedup_x"]),
        float(bf16_adapt["measured_gpu_wall_speedup_x"]),
    )
    all_uncached_eq = all(x["greedy_bit_exact_parity"] for x in uncached_checks)
    fp32_eq = bool(fp32_fixed["all_prompts_bit_exact_parity"]) and bool(fp32_adapt["all_prompts_bit_exact_parity"])
    verdict = "PASS" if (all_uncached_eq and fp32_eq and best_wall_sp > 1.05) else ("ITERATE" if (all_uncached_eq and fp32_eq) else "FAIL")

    return {
        "prompt_len": prompt_len,
        "gen_tokens_per_prompt": gen_tokens,
        "num_prompts": len(prompts),
        "uncached_self_spec_parity": uncached_checks,
        "kv_cached_gpu_bench": kv_results,
        "best_measured_gpu_speedup_x": round(best_wall_sp, 3),
        "gate2b_verdict": verdict,
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate M1a Exp 2: Anytime Loop Halting + Self-Speculative Decoding")
    p.add_argument("--data-dir", type=Path, default=C.DEFAULT_DATA_DIR)
    p.add_argument("--ckpt-dir", type=Path, default=C.DEFAULT_CKPT_DIR)
    p.add_argument("--out-json", type=Path, default=_THIS_DIR / "exp2_anytime_selfspec_results.json")
    p.add_argument("--target-tokens", type=int, default=20_480_000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--eval-points", type=int, default=8)
    p.add_argument("--eval-seqs-per-domain", type=int, default=256)
    p.add_argument("--no-compile", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    _disable_core_dumps()
    C.install_signal_handlers()
    args = parse_args(argv)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    assert torch.cuda.is_available(), "ROCm GPU 0 required!"
    _check_gfx1201_allocator_hygiene(device)

    train_u16, val_prose_seqs, val_code_seqs, rare_mask_np = C.load_cached_e1ab_arrays(
        args.data_dir, seq_len=args.seq_len, eval_seqs_per_domain=args.eval_seqs_per_domain
    )
    rare_mask_gpu = torch.from_numpy(rare_mask_np).to(device=device, dtype=torch.bool)
    class_masks = C.build_token_class_masks(C.DEFAULT_TOKENIZER_PATH, device=device)
    canon_lut = _load_canonical_lut(C.DEFAULT_CANON_LUT_PATH)
    lexer_bridge = C.BatchLexerBridge(C.DEFAULT_TOKENIZER_PATH)

    final_ckpt_path = args.ckpt_dir / "arm_m1_anytime_final.pt"
    out_train = train_arm_m1_anytime(
        train_u16=train_u16,
        val_prose_seqs=val_prose_seqs,
        val_code_seqs=val_code_seqs,
        rare_mask_gpu=rare_mask_gpu,
        class_masks=class_masks,
        canon_lut=canon_lut,
        device=device,
        ckpt_dir=args.ckpt_dir,
        final_ckpt_path=final_ckpt_path,
        target_tokens=args.target_tokens,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        rows_per_head=65_536,
        trunk_lr=6e-4,
        engram_lr=1.5e-2,
        eval_points=args.eval_points,
        use_compile=(not args.no_compile),
    )
    if out_train is None:
        return 0
    trunk, engram, train_res = out_train

    # Gate 2A
    print("[exp2] Running Gate 2A: C++-Controlled Anytime Halting vs Exact FLOP-Matched Random R ...", flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    gate2a = run_gate_2a_anytime_eval(
        trunk, engram, val_prose_seqs, val_code_seqs, lexer_bridge,
        device=device, n_seqs_per_domain=64, batch_size=4,
    )
    _, g2a_res, g2a_ret = C.check_vram_and_retries(device, "gate2a")
    gate2a["peak_reserved_gib"] = round(g2a_res, 4)
    gate2a["num_alloc_retries"] = g2a_ret

    # Gate 2B
    print("[exp2] Running Gate 2B: Live Freeze-Masked R=1->4 Self-Speculative Decoding on GPU 0 ...", flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    gate2b = run_gate_2b_self_spec(
        trunk, engram, val_prose_seqs, val_code_seqs,
        device=device, prompt_len=128, gen_tokens=128,
    )
    _, g2b_res, g2b_ret = C.check_vram_and_retries(device, "gate2b")
    gate2b["peak_reserved_gib"] = round(g2b_res, 4)
    gate2b["num_alloc_retries"] = g2b_ret

    bundle = {
        "schema_version": 1,
        "experiment": "exp2_anytime_halting_and_self_spec",
        "device_name": torch.cuda.get_device_name(0),
        "training": train_res,
        "gate2a_anytime_halting": gate2a,
        "gate2b_self_spec": gate2b,
    }
    C.atomic_save_json(args.out_json, bundle)
    print(
        f"[exp2] DONE! Gate 2A={gate2a['gate2a_verdict']} | Gate 2B={gate2b['gate2b_verdict']} "
        f"(best GPU speedup={gate2b['best_measured_gpu_speedup_x']}x)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
