# SPDX-License-Identifier: Apache-2.0
"""Experiment 1 (Gate M1a): Layer-0 Shadow Lexer S_t + Causal Fourier-Log-Mantissa Numeric Channel.

Compares on 1x R9700 GPU 0 (exact Gate E1a-v2 corpus, seed 2026, B=8, S=1024, R=2, 20.48M tok):
  - Arm F1 Ref : Exact locked Tier-1 Engram champion (L2 + 5-Head Context Gate + 1x32d No-Bloom)
  - Arm M1-Lex : Exact Arm F1 + Layer0StructuralNumericInjector (C++17 Shadow Lexer + 64d
                 Causal Fourier-Log-Mantissa injected into Prelude Layer 0 via zero-init residual)

Reports Iso-Token, Iso-Wall-Clock (vs Arm 0 583.85s AND vs Arm F1), Numeric/Digit Token Loss,
Pure-Numeric Loss, Lexer-Numeric Token Loss, Code Bracket/Delimiter Loss, Code Syntax Loss,
step overhead %, VRAM, num_alloc_retries == 0, and PASS / FAIL / TRADE-OFF verdict.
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
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core0_lab.fusion_primitives.shadow_lexer_num import Layer0StructuralNumericInjector
from core0_lab.fusion_primitives.silicon_gate_m1a import common as C
from core0_lab.pack_forge.profile_r9700 import (
    _check_gfx1201_allocator_hygiene,
    _disable_core_dumps,
)
from core0_lab.pack_forge.run_gate_e1ab import _load_canonical_lut
from core0_lab.pack_forge.trunk_backbone import chunked_factorized_ce_loss


@torch.no_grad()
def _eval_lexer_num_loss(
    trunk,
    engram,
    val_prose_seqs: torch.Tensor,
    val_code_seqs: torch.Tensor,
    val_prose_isnum: np.ndarray,
    val_code_isnum: np.ndarray,
    *,
    device: torch.device,
    num_loops: int = 2,
    eval_batch_size: int = 8,
    lex_wrapper: Optional[C.TrunkWithLayer0LexNum] = None,
    val_prose_lex: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    val_code_lex: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Dict[str, float]:
    """Evaluate exact loss on tokens flagged `is_num_token == 1` by the causal C++ Shadow Lexer."""
    trunk.eval()
    engram.eval()
    if lex_wrapper is not None:
        lex_wrapper.eval()
    embed_w = trunk.embed_tokens.weight.float()

    def run_dom(seqs: torch.Tensor, isnum_tgt: np.ndarray, lex_pair):
        lsum = 0.0
        cnt = 0
        for start in range(0, seqs.shape[0], eval_batch_size):
            end = min(start + eval_batch_size, seqs.shape[0])
            batch = seqs[start:end].to(device, non_blocking=True)
            inp = batch[:, :-1]
            tgt = batch[:, 1:]
            # Target position t corresponds to token index t+1 in sequence!
            mask = torch.from_numpy(isnum_tgt[start:end, 1:] != 0).to(device, non_blocking=True)
            if not bool(mask.any()):
                continue
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                e_t1 = engram(inp, update_bloom=False, out_dtype=torch.bfloat16, validate_bounds=False)
                if lex_wrapper is not None and lex_pair is not None:
                    s_t = torch.from_numpy(lex_pair[0][start:end]).to(device, non_blocking=True)
                    n_t = torch.from_numpy(lex_pair[1][start:end]).to(device, non_blocking=True)
                    u_out, _ = lex_wrapper.forward_hidden(
                        inp, s_t, n_t, num_loops=num_loops, e_tier1=e_t1, grad_ckpt=False
                    )
                else:
                    u_out, _ = trunk.forward_hidden(
                        inp, num_loops=num_loops, sidecar=None, e_tier1=e_t1, grad_ckpt=False
                    )
            u_sel = u_out[mask].float()
            t_sel = tgt[mask]
            logits = F.linear(u_sel, embed_w)
            lsum += float(F.cross_entropy(logits, t_sel, reduction="sum").item())
            cnt += int(t_sel.numel())
        return lsum, cnt

    ps, pc = run_dom(val_prose_seqs, val_prose_isnum, val_prose_lex)
    cs, cc = run_dom(val_code_seqs, val_code_isnum, val_code_lex)
    trunk.train()
    engram.train()
    if lex_wrapper is not None:
        lex_wrapper.train()
    return {
        "lexer_num_overall_loss": round((ps + cs) / max(1, pc + cc), 5),
        "lexer_num_prose_loss": round(ps / max(1, pc), 5),
        "lexer_num_code_loss": round(cs / max(1, cc), 5),
        "lexer_num_tokens": int(pc + cc),
    }


def train_exp1_arm(
    arm_name: str,
    *,
    use_lex_num: bool,
    train_u16: np.ndarray,
    val_prose_seqs: torch.Tensor,
    val_code_seqs: torch.Tensor,
    rare_mask_gpu: torch.Tensor,
    class_masks: Dict[str, torch.Tensor],
    canon_lut: torch.Tensor,
    lexer_bridge: C.BatchLexerBridge,
    val_prose_lex: Tuple[np.ndarray, np.ndarray],
    val_code_lex: Tuple[np.ndarray, np.ndarray],
    val_prose_isnum: np.ndarray,
    val_code_isnum: np.ndarray,
    device: torch.device,
    ckpt_dir: Path,
    save_final_ckpt_path: Optional[Path],
    target_tokens: int,
    batch_size: int,
    seq_len: int,
    num_loops: int,
    rows_per_head: int,
    trunk_lr: float,
    engram_lr: float,
    eval_points: int,
    arm0_wall_sec: float,
    arm_f1_wall_sec: Optional[float],
    use_compile: bool = True,
    max_reserved_gib: float = 30.2,
) -> Optional[Dict[str, object]]:
    _check_gfx1201_allocator_hygiene(device)

    trunk, engram = C.build_arm_f1_trunk_and_engram(
        canon_lut, device, grad_ckpt=False, rows_per_head=rows_per_head, seed=2026
    )

    lex_injector: Optional[Layer0StructuralNumericInjector] = None
    lex_wrapper: Optional[C.TrunkWithLayer0LexNum] = None
    if use_lex_num:
        # Constructed strictly AFTER trunk so base trunk init is bit-identical to Arm F1!
        torch.manual_seed(202601)
        lex_injector = Layer0StructuralNumericInjector(
            hidden_size=trunk.config.hidden_size,
            field_embed_dim=8,
            num_hidden_dim=64,
            struct_field_dropout=0.0,
        ).to(device=device, dtype=torch.float32)
        lex_wrapper = C.TrunkWithLayer0LexNum(trunk, lex_injector)
        train_fwd = torch.compile(lex_wrapper.forward_hidden) if use_compile else lex_wrapper.forward_hidden
    else:
        train_fwd = torch.compile(trunk.forward_hidden) if use_compile else trunk.forward_hidden

    decay_params = []
    nodecay_params = []
    named_iter = list(trunk.named_parameters())
    if lex_injector is not None:
        named_iter += [(f"lex.{n}", p) for n, p in lex_injector.named_parameters()]
    for n, p in named_iter:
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
    lexer_cpu_times_ms: List[float] = []
    grad_norms: List[float] = []
    nan_count = 0
    iso_wall_arm0_eval: Optional[Dict[str, object]] = None
    iso_wall_f1_eval: Optional[Dict[str, object]] = None
    train_elapsed_sec = 0.0
    step1_engram_nz = False
    step1_lex_nz = False

    def _run_eval() -> Dict[str, float]:
        return C.evaluate_heldout_extended(
            trunk,
            engram,
            val_prose_seqs,
            val_code_seqs,
            rare_mask_gpu,
            class_masks,
            device=device,
            num_loops=num_loops,
            eval_batch_size=max(batch_size, 8),
            lex_wrapper=lex_wrapper,
            val_prose_lex=val_prose_lex if use_lex_num else None,
            val_code_lex=val_code_lex if use_lex_num else None,
        )

    if resume_path.is_file():
        print(f"[{arm_name}] Resuming from {resume_path} ...", flush=True)
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        trunk.load_state_dict(ck["trunk_state_dict"])
        if lex_injector is not None and "lex_state_dict" in ck:
            lex_injector.load_state_dict(ck["lex_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        C.restore_engram_buffers(engram, ck, device)
        torch.set_rng_state(ck["torch_rng_state"])
        torch.cuda.set_rng_state(ck["cuda_rng_state"], device=device)
        start_step = int(ck["step"]) + 1
        seq_cursor = int(ck["seq_cursor"])
        train_elapsed_sec = float(ck["train_elapsed_sec"])
        step_times_ms = list(ck["step_times_ms"])
        lexer_cpu_times_ms = list(ck.get("lexer_cpu_times_ms", []))
        grad_norms = list(ck["grad_norms"])
        nan_count = int(ck["nan_count"])
        trajectory = list(ck["trajectory"])
        iso_wall_arm0_eval = ck["iso_wall_arm0_eval"]
        iso_wall_f1_eval = ck["iso_wall_f1_eval"]
        step1_engram_nz = bool(ck.get("step1_engram_nz", True))
        step1_lex_nz = bool(ck.get("step1_lex_nz", True))
    else:
        ev0 = _run_eval()
        trajectory.append({"step": 0, "tokens": 0, "train_sec": 0.0, **ev0})
        print(
            f"[{arm_name}] step=0/{total_steps} | val={ev0['overall_loss']:.5f} "
            f"(prose={ev0['prose_loss']:.5f} code={ev0['code_loss']:.5f} "
            f"dig={ev0['numeric_digit_loss']:.5f} brack={ev0['code_bracket_delim_loss']:.5f})",
            flush=True,
        )

    def _build_payload(cur_step: int) -> Dict[str, object]:
        pl: Dict[str, object] = {
            "arm_name": arm_name,
            "step": cur_step,
            "seq_cursor": seq_cursor,
            "train_elapsed_sec": train_elapsed_sec,
            "step_times_ms": step_times_ms,
            "lexer_cpu_times_ms": lexer_cpu_times_ms,
            "grad_norms": grad_norms,
            "nan_count": nan_count,
            "trajectory": trajectory,
            "iso_wall_arm0_eval": iso_wall_arm0_eval,
            "iso_wall_f1_eval": iso_wall_f1_eval,
            "step1_engram_nz": step1_engram_nz,
            "step1_lex_nz": step1_lex_nz,
            "trunk_state_dict": {k: v.cpu() for k, v in trunk.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(device=device),
        }
        pl.update(C.save_engram_buffers(engram))
        if lex_injector is not None:
            pl["lex_state_dict"] = {k: v.cpu() for k, v in lex_injector.state_dict().items()}
        return pl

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

        optimizer.zero_grad(set_to_none=True)
        engram.zero_sparse_grad()

        torch.cuda.synchronize(device)
        t_step0 = time.perf_counter()

        # Include REAL C++17 Shadow Lexer + Fourier-Log-Mantissa CPU scan inside step wall clock!
        s_t = None
        n_t = None
        if use_lex_num:
            t_lex0 = time.perf_counter()
            s_np, n_np, _, _ = lexer_bridge.scan_batch(batch_np[:, :-1], need_struct_num=True)
            lex_ms = (time.perf_counter() - t_lex0) * 1000.0
            if step > 2:
                lexer_cpu_times_ms.append(lex_ms)
            assert s_np is not None and n_np is not None
            s_t = torch.from_numpy(s_np).to(device, non_blocking=True)
            n_t = torch.from_numpy(n_np).to(device, non_blocking=True)

        batch_t = torch.from_numpy(batch_np.astype(np.int64)).to(device, non_blocking=True)
        inp = batch_t[:, :-1]
        tgt = batch_t[:, 1:]

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            e_t1 = engram(inp, update_bloom=False, out_dtype=torch.bfloat16, validate_bounds=False)
            if use_lex_num:
                u_out, _ = train_fwd(
                    inp, s_t, n_t, num_loops=num_loops, e_tier1=e_t1, grad_ckpt=False
                )
            else:
                u_out, _ = train_fwd(
                    inp, num_loops=num_loops, sidecar=None, e_tier1=e_t1, grad_ckpt=False
                )
            loss = chunked_factorized_ce_loss(u_out, trunk.embed_tokens.weight, tgt, chunk_size=2048)

        loss.backward()
        all_params = list(trunk.parameters()) + (list(lex_injector.parameters()) if lex_injector is not None else [])
        gnorm = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0).item())
        if not math.isfinite(gnorm) or not bool(torch.isfinite(loss.detach())):
            nan_count += 1
        grad_norms.append(gnorm)

        optimizer.step()
        engram.step_ablation(lr=cur_eng_lr, beta2=0.999, eps=1e-8, grad_clip_norm=1.0)

        if step == 1:
            nz_rows = int((engram._ng_weight_i8 != 0).any(dim=-1).sum().item())
            step1_engram_nz = nz_rows > 0
            if not step1_engram_nz:
                raise RuntimeError(f"{arm_name}: 0 Engram rows updated on Step 1!")
            if lex_injector is not None:
                sn = float(lex_injector.w_struct_out.weight.detach().abs().max().item())
                nn_v = float(lex_injector.w_num_out.weight.detach().abs().max().item())
                step1_lex_nz = (sn > 0.0) and (nn_v > 0.0)
                if not step1_lex_nz:
                    raise RuntimeError(f"{arm_name}: Layer0StructuralNumericInjector zero update on Step 1!")

        torch.cuda.synchronize(device)
        step_ms = (time.perf_counter() - t_step0) * 1000.0
        if step > 2:
            train_elapsed_sec += step_ms / 1000.0
            step_times_ms.append(step_ms)

        if iso_wall_arm0_eval is None and train_elapsed_sec >= arm0_wall_sec and step < total_steps:
            ev_w = _run_eval()
            iso_wall_arm0_eval = {
                "step": step,
                "tokens": step * tokens_per_step,
                "train_sec": round(train_elapsed_sec, 2),
                **ev_w,
            }
            print(
                f"[{arm_name}] ISO-WALL(Arm0={arm0_wall_sec:.1f}s, step={step}) | "
                f"val={ev_w['overall_loss']:.4f} prose={ev_w['prose_loss']:.4f} code={ev_w['code_loss']:.4f}",
                flush=True,
            )

        if (
            arm_f1_wall_sec is not None
            and iso_wall_f1_eval is None
            and train_elapsed_sec >= arm_f1_wall_sec
            and step < total_steps
        ):
            ev_f = _run_eval()
            iso_wall_f1_eval = {
                "step": step,
                "tokens": step * tokens_per_step,
                "train_sec": round(train_elapsed_sec, 2),
                **ev_f,
            }
            print(
                f"[{arm_name}] ISO-WALL(ArmF1={arm_f1_wall_sec:.1f}s, step={step}) | "
                f"val={ev_f['overall_loss']:.4f} prose={ev_f['prose_loss']:.4f} code={ev_f['code_loss']:.4f}",
                flush=True,
            )

        if step % eval_every == 0 or step == total_steps:
            ev = _run_eval()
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
                f"val={ev['overall_loss']:.4f} (ppl={ev['overall_ppl']:.2f}) | "
                f"prose={ev['prose_loss']:.4f} code={ev['code_loss']:.4f} rare={ev['rare_entity_loss']:.4f} | "
                f"dig={ev['numeric_digit_loss']:.4f} pnum={ev['pure_numeric_loss']:.4f} brack={ev['code_bracket_delim_loss']:.4f}",
                flush=True,
            )
            if step < total_steps:
                C.atomic_save_torch(resume_path, _build_payload(step))

        if C.STOP_REQUESTED:
            C.atomic_save_torch(resume_path, _build_payload(step))
            print(f"[{arm_name}] SIGTERM clean atomic checkpoint saved at step {step}/{total_steps}", flush=True)
            return None

    peak_alloc, peak_res, retries = C.check_vram_and_retries(device, arm_name, max_reserved_gib=max_reserved_gib)

    # Extra dedicated lexer-flagged numeric token loss evaluation
    lex_num_eval = _eval_lexer_num_loss(
        trunk,
        engram,
        val_prose_seqs,
        val_code_seqs,
        val_prose_isnum,
        val_code_isnum,
        device=device,
        num_loops=num_loops,
        eval_batch_size=max(batch_size, 8),
        lex_wrapper=lex_wrapper,
        val_prose_lex=val_prose_lex if use_lex_num else None,
        val_code_lex=val_code_lex if use_lex_num else None,
    )

    lex_norm_stats = {}
    if lex_injector is not None:
        with torch.no_grad():
            lex_norm_stats = {
                "w_struct_out_fro": round(float(lex_injector.w_struct_out.weight.float().norm().item()), 5),
                "w_num_out_fro": round(float(lex_injector.w_num_out.weight.float().norm().item()), 5),
                "lex_params": sum(p.numel() for p in lex_injector.parameters()),
            }

    if save_final_ckpt_path is not None:
        final_ck = {
            "arm_name": arm_name,
            "trunk_state_dict": {k: v.cpu() for k, v in trunk.state_dict().items()},
            **C.save_engram_buffers(engram),
        }
        if lex_injector is not None:
            final_ck["lex_state_dict"] = {k: v.cpu() for k, v in lex_injector.state_dict().items()}
        C.atomic_save_torch(save_final_ckpt_path, final_ck)
        print(f"[{arm_name}] Saved final checkpoint to {save_final_ckpt_path}", flush=True)

    if resume_path.is_file():
        resume_path.unlink()

    final_ev = trajectory[-1]
    if iso_wall_arm0_eval is None:
        iso_wall_arm0_eval = dict(final_ev)
    if iso_wall_f1_eval is None:
        iso_wall_f1_eval = dict(final_ev)

    mean_step_ms = sum(step_times_ms) / max(len(step_times_ms), 1)
    tok_s = tokens_per_step / (mean_step_ms / 1000.0) if mean_step_ms > 0 else 0.0
    mean_lex_ms = sum(lexer_cpu_times_ms) / max(len(lexer_cpu_times_ms), 1) if lexer_cpu_times_ms else 0.0

    res = {
        "arm_name": arm_name,
        "use_lex_num": use_lex_num,
        "target_tokens": total_steps * tokens_per_step,
        "total_steps": total_steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "num_loops": num_loops,
        "trunk_params": trunk.parameter_count(),
        "step1_engram_nz": step1_engram_nz,
        "step1_lex_nz": step1_lex_nz if use_lex_num else None,
        "train_elapsed_sec": round(train_elapsed_sec, 2),
        "mean_step_ms": round(mean_step_ms, 3),
        "mean_lexer_cpu_ms": round(mean_lex_ms, 3),
        "tokens_per_sec": round(tok_s, 1),
        "peak_allocated_gib": round(peak_alloc, 4),
        "peak_reserved_gib": round(peak_res, 4),
        "num_alloc_retries": retries,
        "nan_count": nan_count,
        "lex_norm_stats": lex_norm_stats,
        "iso_token_final": final_ev,
        "lexer_num_eval": lex_num_eval,
        "iso_wall_arm0": iso_wall_arm0_eval,
        "iso_wall_arm_f1": iso_wall_f1_eval,
        "trajectory": trajectory,
    }
    del optimizer, trunk, engram, lex_injector, lex_wrapper
    return res


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate M1a Exp 1: Layer-0 Shadow Lexer + Numeric Channel")
    p.add_argument("--data-dir", type=Path, default=C.DEFAULT_DATA_DIR)
    p.add_argument("--ckpt-dir", type=Path, default=C.DEFAULT_CKPT_DIR)
    p.add_argument("--out-json", type=Path, default=_THIS_DIR / "exp1_lex_num_results.json")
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

    e1a_v2_ref = json.loads(C.DEFAULT_E1A_V2_JSON.read_text(encoding="utf-8"))
    arm0_wall_sec = float(e1a_v2_ref["config"]["arm0_ref_wall_sec"])
    f1_v2_ref = e1a_v2_ref["arms"]["arm_f1_l2_1x32d_nobloom"]

    train_u16, val_prose_seqs, val_code_seqs, rare_mask_np = C.load_cached_e1ab_arrays(
        args.data_dir, seq_len=args.seq_len, eval_seqs_per_domain=args.eval_seqs_per_domain
    )
    rare_mask_gpu = torch.from_numpy(rare_mask_np).to(device=device, dtype=torch.bool)
    class_masks = C.build_token_class_masks(C.DEFAULT_TOKENIZER_PATH, device=device)
    canon_lut = _load_canonical_lut(C.DEFAULT_CANON_LUT_PATH)

    lexer_bridge = C.BatchLexerBridge(C.DEFAULT_TOKENIZER_PATH)
    parity_diff = lexer_bridge.verify_parity_against_python(val_code_seqs[0, :512].tolist())
    print(f"[exp1] BatchLexerBridge parity vs NativeShadowLexer: max_diff={parity_diff:.2e}", flush=True)

    # Pre-scan held-out val once with C++ Shadow Lexer!
    t_val0 = time.perf_counter()
    vp_s, vp_n, _, vp_isnum = lexer_bridge.scan_batch(
        val_prose_seqs[:, :-1].numpy().astype(np.uint16), need_struct_num=True, need_is_num_tok=False
    )
    _, _, _, vp_isnum_full = lexer_bridge.scan_batch(
        val_prose_seqs.numpy().astype(np.uint16), need_struct_num=False, need_is_num_tok=True
    )
    vc_s, vc_n, _, _ = lexer_bridge.scan_batch(
        val_code_seqs[:, :-1].numpy().astype(np.uint16), need_struct_num=True, need_is_num_tok=False
    )
    _, _, _, vc_isnum_full = lexer_bridge.scan_batch(
        val_code_seqs.numpy().astype(np.uint16), need_struct_num=False, need_is_num_tok=True
    )
    assert vp_s is not None and vp_n is not None and vc_s is not None and vc_n is not None
    assert vp_isnum_full is not None and vc_isnum_full is not None
    print(f"[exp1] Pre-scanned 524K held-out val tokens via C++17 Shadow Lexer in {time.perf_counter()-t_val0:.2f}s", flush=True)

    # 1. Exact Arm F1 Reference (also saves arm_f1_final.pt for Exp 3!)
    f1_cache = args.ckpt_dir / "exp1_arm_f1_ref.json"
    f1_final_pt = args.ckpt_dir / "arm_f1_final.pt"
    if f1_cache.is_file() and f1_final_pt.is_file():
        res_f1 = json.loads(f1_cache.read_text(encoding="utf-8"))
        print(f"[exp1] Loaded cached Arm F1 reference from {f1_cache}", flush=True)
    else:
        res_f1 = train_exp1_arm(
            "arm_f1_ref",
            use_lex_num=False,
            train_u16=train_u16,
            val_prose_seqs=val_prose_seqs,
            val_code_seqs=val_code_seqs,
            rare_mask_gpu=rare_mask_gpu,
            class_masks=class_masks,
            canon_lut=canon_lut,
            lexer_bridge=lexer_bridge,
            val_prose_lex=(vp_s, vp_n),
            val_code_lex=(vc_s, vc_n),
            val_prose_isnum=vp_isnum_full,
            val_code_isnum=vc_isnum_full,
            device=device,
            ckpt_dir=args.ckpt_dir,
            save_final_ckpt_path=f1_final_pt,
            target_tokens=args.target_tokens,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            num_loops=2,
            rows_per_head=65_536,
            trunk_lr=6e-4,
            engram_lr=1.5e-2,
            eval_points=args.eval_points,
            arm0_wall_sec=arm0_wall_sec,
            arm_f1_wall_sec=None,
            use_compile=(not args.no_compile),
        )
        if res_f1 is None:
            return 0
        C.atomic_save_json(f1_cache, res_f1)

    # 2. Arm M1-Lex (Arm F1 + Layer-0 Shadow Lexer S_t + 64d Causal Fourier-Log-Mantissa)
    lex_cache = args.ckpt_dir / "exp1_arm_m1_lex.json"
    if lex_cache.is_file():
        res_lex = json.loads(lex_cache.read_text(encoding="utf-8"))
        print(f"[exp1] Loaded cached Arm M1-Lex from {lex_cache}", flush=True)
    else:
        res_lex = train_exp1_arm(
            "arm_m1_lex",
            use_lex_num=True,
            train_u16=train_u16,
            val_prose_seqs=val_prose_seqs,
            val_code_seqs=val_code_seqs,
            rare_mask_gpu=rare_mask_gpu,
            class_masks=class_masks,
            canon_lut=canon_lut,
            lexer_bridge=lexer_bridge,
            val_prose_lex=(vp_s, vp_n),
            val_code_lex=(vc_s, vc_n),
            val_prose_isnum=vp_isnum_full,
            val_code_isnum=vc_isnum_full,
            device=device,
            ckpt_dir=args.ckpt_dir,
            save_final_ckpt_path=None,
            target_tokens=args.target_tokens,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            num_loops=2,
            rows_per_head=65_536,
            trunk_lr=6e-4,
            engram_lr=1.5e-2,
            eval_points=args.eval_points,
            arm0_wall_sec=arm0_wall_sec,
            arm_f1_wall_sec=float(res_f1["train_elapsed_sec"]),
            use_compile=(not args.no_compile),
        )
        if res_lex is None:
            return 0
        C.atomic_save_json(lex_cache, res_lex)

    # Compute exact deltas and verdict!
    f1_fin = res_f1["iso_token_final"]
    lx_fin = res_lex["iso_token_final"]
    f1_w0 = res_f1["iso_wall_arm0"]
    lx_w0 = res_lex["iso_wall_arm0"]
    lx_wf1 = res_lex["iso_wall_arm_f1"]

    delta_ov = round(float(lx_fin["overall_loss"]) - float(f1_fin["overall_loss"]), 5)
    delta_prose = round(float(lx_fin["prose_loss"]) - float(f1_fin["prose_loss"]), 5)
    delta_code = round(float(lx_fin["code_loss"]) - float(f1_fin["code_loss"]), 5)
    delta_rare = round(float(lx_fin["rare_entity_loss"]) - float(f1_fin["rare_entity_loss"]), 5)
    delta_dig = round(float(lx_fin["numeric_digit_loss"]) - float(f1_fin["numeric_digit_loss"]), 5)
    delta_pnum = round(float(lx_fin["pure_numeric_loss"]) - float(f1_fin["pure_numeric_loss"]), 5)
    delta_lexnum = round(
        float(res_lex["lexer_num_eval"]["lexer_num_overall_loss"])
        - float(res_f1["lexer_num_eval"]["lexer_num_overall_loss"]),
        5,
    )
    delta_brack = round(float(lx_fin["code_bracket_delim_loss"]) - float(f1_fin["code_bracket_delim_loss"]), 5)
    delta_synt = round(float(lx_fin["code_syntax_all_loss"]) - float(f1_fin["code_syntax_all_loss"]), 5)
    delta_wall_f1 = round(float(lx_wf1["overall_loss"]) - float(f1_fin["overall_loss"]), 5)
    delta_wall_arm0 = round(float(lx_w0["overall_loss"]) - float(f1_w0["overall_loss"]), 5)
    overhead_vs_f1_pct = round(
        ((float(res_lex["mean_step_ms"]) - float(res_f1["mean_step_ms"])) / float(res_f1["mean_step_ms"])) * 100.0,
        3,
    )

    # Strict verdict logic
    if delta_ov <= -0.005 and delta_wall_f1 <= 0.0 and delta_prose <= 0.005 and delta_code <= 0.0:
        verdict = "PASS"
    elif delta_ov <= -0.003 or (delta_dig <= -0.010 and delta_ov <= 0.005) or (delta_brack <= -0.010 and delta_ov <= 0.005):
        verdict = "TRADE-OFF" if (delta_wall_f1 > 0.0 or delta_prose > 0.005 or delta_ov > 0.0) else "PASS"
    else:
        verdict = "FAIL"

    bundle = {
        "schema_version": 1,
        "experiment": "exp1_layer0_shadow_lexer_and_numeric_channel",
        "device_name": torch.cuda.get_device_name(0),
        "lexer_parity_max_diff": parity_diff,
        "gate_e1a_v2_arm_f1_reference": {
            "overall_loss": f1_v2_ref["iso_token_final"]["overall_loss"],
            "prose_loss": f1_v2_ref["iso_token_final"]["prose_loss"],
            "code_loss": f1_v2_ref["iso_token_final"]["code_loss"],
            "rare_entity_loss": f1_v2_ref["iso_token_final"]["rare_entity_loss"],
            "mean_step_ms": f1_v2_ref["mean_step_ms"],
        },
        "arm_f1_ref": res_f1,
        "arm_m1_lex": res_lex,
        "deltas_m1_lex_minus_f1": {
            "iso_token_overall": delta_ov,
            "iso_token_prose": delta_prose,
            "iso_token_code": delta_code,
            "iso_token_rare": delta_rare,
            "numeric_digit_loss": delta_dig,
            "pure_numeric_loss": delta_pnum,
            "lexer_num_overall_loss": delta_lexnum,
            "code_bracket_delim_loss": delta_brack,
            "code_syntax_all_loss": delta_synt,
            "iso_wall_vs_arm_f1": delta_wall_f1,
            "iso_wall_vs_arm0": delta_wall_arm0,
            "step_overhead_vs_f1_pct": overhead_vs_f1_pct,
        },
        "verdict": verdict,
    }
    C.atomic_save_json(args.out_json, bundle)
    print(
        f"[exp1] DONE! Verdict={verdict} | Δoverall={delta_ov:+.5f} (wall_f1={delta_wall_f1:+.5f}) | "
        f"Δprose={delta_prose:+.5f} Δcode={delta_code:+.5f} Δdig={delta_dig:+.5f} Δpnum={delta_pnum:+.5f} "
        f"Δlexnum={delta_lexnum:+.5f} Δbrack={delta_brack:+.5f} | ovh={overhead_vs_f1_pct:+.2f}%",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
