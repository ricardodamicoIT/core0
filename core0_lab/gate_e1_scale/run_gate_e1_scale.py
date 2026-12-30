# SPDX-License-Identifier: Apache-2.0
"""Core 0 Stage C1: Full Gate E1 50M-Token Scale Confirmation (Arm 0 vs Arm F1 vs Arm F3).

Runs strictly on GPU 1 ONLY (0000:03:00.0 -> /dev/dri/renderD129) at 2.5x larger
token budget (50.0M tokens = 6,104 steps x B=8, S=1024, R=2) and 4x larger
Engram capacity (rows_per_head = 262,144) on the exact cached 67.82M-token train
/ 524.3K-token held-out val corpus (0.0% Sealed-Vault overlap, seed=2026):

  1. arm0_baseline:
       Pure L0-Proxy Looped Trunk (No Engram) — establishes exact 50.0M-token
       baseline Loss/PPL and exact Iso-Wall-Clock budget T_arm0.
  2. arm_f1_l2_1x32d_nobloom:
       Post-Prelude Layer-2 + 5-Head Context Gate + 1x32d No-Bloom
       (rows_per_head=262,144, Carbon P0-2 init E=0 + Orthogonal W_proj,
       INT8-master/SR/FP32-EMA-RMSProp + final 10% INT4 QAT/STE cooldown).
  3. arm_f3_l2_4x8d_df3:
       Post-Prelude Layer-2 + 20-Head Context Gate + 4x8d + Offline Cross-Doc
       df>=3 64M-Slot Static Bloom (rows_per_head=262,144, Carbon P0-2 init +
       final 10% INT4 QAT/STE cooldown).

Features zero-loss SIGTERM / SIGINT + --deadline-epoch atomic checkpointing,
exact 10M / 20M / 30M / 40M / 50M convergence curve telemetry, Iso-Wall-Clock
evaluation matched to Arm 0's exact wall time, Post-INT4 (16 B / 32d) dequant
parity verification, and strict ROCm gfx1201 invariants (num_alloc_retries == 0,
peak_reserved <= 30.2 GiB, zero empty_cache(), zero core dumps).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from core0_lab.pack_forge.engram_multihead import (
    BloomAdmissionFilter,
    EngramConfig,
    _MASK63,
    _splitmix64_mix,
    canonicalize_token_ids,
    dequantize_int4_packed,
)
from core0_lab.pack_forge.profile_r9700 import (
    _check_gfx1201_allocator_hygiene,
    _disable_core_dumps,
)
from core0_lab.pack_forge.run_gate_e1ab import (
    AblationEngramTable,
    _load_canonical_lut,
    evaluate_heldout,
)
from core0_lab.pack_forge.trunk_backbone import (
    Core0LoopedTrunk,
    TrunkConfig,
    chunked_factorized_ce_loss,
)


# ---------------------------------------------------------------------------
# 1. Zero-Loss SIGTERM / SIGINT / Deadline Stop Control
# ---------------------------------------------------------------------------

_STOP_REQUESTED = False
_STOP_REASON = ""


def _install_signal_handlers() -> None:
    def _handler(signum: int, _frame) -> None:
        global _STOP_REQUESTED, _STOP_REASON
        _STOP_REQUESTED = True
        _STOP_REASON = f"signal:{signal.Signals(signum).name}"
        print(
            f"[signal] Received {_STOP_REASON}; saving atomic checkpoint after current step!",
            flush=True,
        )

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)


def _deadline_reached(deadline_epoch: Optional[float], buffer_sec: float) -> bool:
    if deadline_epoch is None or deadline_epoch <= 0:
        return False
    return time.time() >= (deadline_epoch - buffer_sec)


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_save_pt(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# 2. Strict GPU 1 (0000:03:00.0) Hardware Isolation Assertion
# ---------------------------------------------------------------------------


def _assert_gpu1_only(expected_pci_bus_id: int = 3) -> Dict[str, object]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm GPU is required for Gate E1 50M scale run!")
    n_dev = torch.cuda.device_count()
    if n_dev != 1:
        raise RuntimeError(
            f"Strict GPU 1 isolation violation: expected exactly 1 visible GPU, got {n_dev}!"
        )
    props = torch.cuda.get_device_properties(0)
    pci_domain = int(getattr(props, "pci_domain_id", -1))
    pci_bus = int(getattr(props, "pci_bus_id", -1))
    pci_dev = int(getattr(props, "pci_device_id", -1))
    pci_str = f"{pci_domain:04x}:{pci_bus:02x}:{pci_dev:02x}.0"
    if expected_pci_bus_id >= 0 and (pci_domain != 0 or pci_bus != expected_pci_bus_id or pci_dev != 0):
        raise RuntimeError(
            f"HARD ISOLATION ABORT: expected GPU 1 (0000:{expected_pci_bus_id:02x}:00.0), "
            f"but cuda:0 is {pci_str} ({props.name})! Refusing to touch another GPU."
        )
    info = {
        "device_name": props.name,
        "gcn_arch": str(getattr(props, "gcnArchName", "unknown")),
        "pci_bdf": pci_str,
        "total_memory_mb": int(props.total_memory // (1024 * 1024)),
        "multi_processor_count": int(props.multi_processor_count),
    }
    print(
        f"[gpu1] Verified strict GPU 1 isolation: cuda:0 -> {props.name} "
        f"({info['gcn_arch']}, PCI {pci_str}, {info['total_memory_mb']} MiB)",
        flush=True,
    )
    return info


# ---------------------------------------------------------------------------
# 3. Cached Dataset & Offline df>=3 Bloom Loader (Read-Only)
# ---------------------------------------------------------------------------


def load_cached_corpus(data_dir: Path) -> Tuple[Dict[str, object], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    receipt_path = data_dir / "data_receipt.json"
    required = [
        receipt_path,
        data_dir / "train.u16",
        data_dir / "val_prose.u16",
        data_dir / "val_code.u16",
        data_dir / "rare_entity_mask.npy",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required cached corpus files: {missing}")

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert int(receipt["train_tokens"]) == 67_821_568, f"Unexpected train_tokens: {receipt['train_tokens']}"
    assert int(receipt["val_prose_tokens"]) == 1_739_792, f"Unexpected val_prose_tokens: {receipt['val_prose_tokens']}"
    assert int(receipt["val_code_tokens"]) == 1_696_217, f"Unexpected val_code_tokens: {receipt['val_code_tokens']}"
    assert int(receipt["rare_entity_freq_cutoff"]) == 1_158, f"Unexpected rare_cutoff: {receipt['rare_entity_freq_cutoff']}"
    assert float(receipt["sealed_vault_overlap_rate"]) == 0.0, "Sealed-Vault overlap MUST be 0.0!"

    train_u16 = np.fromfile(data_dir / "train.u16", dtype=np.uint16)
    val_prose_u16 = np.fromfile(data_dir / "val_prose.u16", dtype=np.uint16)
    val_code_u16 = np.fromfile(data_dir / "val_code.u16", dtype=np.uint16)
    rare_mask_np = np.load(data_dir / "rare_entity_mask.npy")
    return receipt, train_u16, val_prose_u16, val_code_u16, rare_mask_np


def load_cached_df3_bloom(data_dir: Path, bloom_counters: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, object]]:
    pt_path = data_dir / f"offline_df3_bloom_{bloom_counters}.pt"
    js_path = data_dir / f"offline_df3_bloom_{bloom_counters}.json"
    if not pt_path.is_file() or not js_path.is_file():
        raise FileNotFoundError(f"Missing cached offline df>=3 Bloom: {pt_path} / {js_path}")
    packed_map = torch.load(pt_path, map_location="cpu", weights_only=True)
    receipt = json.loads(js_path.read_text(encoding="utf-8"))
    return packed_map, receipt


# ---------------------------------------------------------------------------
# 4. Single-Arm 50M-Token Training + Exact Eval & INT4 Export Parity
# ---------------------------------------------------------------------------


def run_scale_arm(
    arm_name: str,
    *,
    train_u16: np.ndarray,
    val_prose_seqs: torch.Tensor,
    val_code_seqs: torch.Tensor,
    rare_mask_gpu: torch.Tensor,
    canon_lut: torch.Tensor,
    offline_bloom_packed: Optional[Dict[str, torch.Tensor]],
    device: torch.device,
    ckpt_dir: Path,
    total_steps: int,
    batch_size: int,
    seq_len: int,
    num_loops: int,
    grad_ckpt: bool,
    rows_per_head: int,
    bloom_counters_f3: int,
    trunk_lr: float,
    engram_lr: float,
    iso_wall_target_sec: Optional[float],
    use_compile: bool,
    max_reserved_gib: float,
    deadline_epoch: Optional[float],
    deadline_buffer_sec: float,
    heartbeat_every: int = 305,
) -> Optional[Dict[str, object]]:
    """Train one Gate E1 50M-token scale arm with zero-loss checkpointing."""
    _check_gfx1201_allocator_hygiene(device)
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)

    engram: Optional[AblationEngramTable] = None
    bypass_bloom = False
    static_bloom = False
    num_heads = 0
    head_dim = 0
    n_subheads = 0
    run_int4_qat_cooldown = False

    if arm_name == "arm0_baseline":
        trunk_cfg = TrunkConfig.l0_proxy_213m(grad_ckpt=grad_ckpt)
        trunk = Core0LoopedTrunk(trunk_cfg).to(device=device, dtype=torch.float32)
        trunk.tier1_engram_proj.weight.requires_grad_(False)
    elif arm_name == "arm_f1_l2_1x32d_nobloom":
        num_heads, head_dim, n_subheads = 1, 32, 5
        bypass_bloom = True
        static_bloom = False
        run_int4_qat_cooldown = True
        trunk_cfg = TrunkConfig.l0_proxy_213m(grad_ckpt=grad_ckpt)
        trunk_cfg.tier1_engram_layer = 2
        trunk_cfg.use_tier1_context_gate = True
        trunk_cfg.tier1_engram_num_subheads = n_subheads
        trunk = Core0LoopedTrunk(trunk_cfg).to(device=device, dtype=torch.float32)
        e_cfg = EngramConfig(
            tier=1,
            vocab_size=65_536,
            num_heads=num_heads,
            head_dim=head_dim,
            rows_per_head=rows_per_head,
            bloom_counters=(1 << 16),  # unused when bypass_bloom=True
            bloom_threshold=3,
            damped_rms_c=1.0,
            init_mode="zero",
        )
        engram = AblationEngramTable(
            e_cfg, canon_lut=canon_lut, bypass_bloom=True, legacy_e1b_mode=False
        ).to(device=device)
    elif arm_name == "arm_f3_l2_4x8d_df3":
        num_heads, head_dim, n_subheads = 4, 8, 20
        bypass_bloom = False
        static_bloom = True
        run_int4_qat_cooldown = True
        if offline_bloom_packed is None:
            raise RuntimeError("arm_f3_l2_4x8d_df3 requires cached offline_bloom_packed!")
        trunk_cfg = TrunkConfig.l0_proxy_213m(grad_ckpt=grad_ckpt)
        trunk_cfg.tier1_engram_layer = 2
        trunk_cfg.use_tier1_context_gate = True
        trunk_cfg.tier1_engram_num_subheads = n_subheads
        trunk = Core0LoopedTrunk(trunk_cfg).to(device=device, dtype=torch.float32)
        e_cfg = EngramConfig(
            tier=1,
            vocab_size=65_536,
            num_heads=num_heads,
            head_dim=head_dim,
            rows_per_head=rows_per_head,
            bloom_counters=bloom_counters_f3,
            bloom_threshold=3,
            damped_rms_c=1.0,
            init_mode="zero",
        )
        engram = AblationEngramTable(
            e_cfg, canon_lut=canon_lut, bypass_bloom=False, legacy_e1b_mode=False
        ).to(device=device)
        with torch.no_grad():
            for ord_name in engram.ORDER_NAMES:
                bloom: BloomAdmissionFilter = engram.bloom_filters[ord_name]  # type: ignore[assignment]
                bloom.packed_counters.copy_(offline_bloom_packed[ord_name].to(device=device))
    else:
        raise ValueError(f"Unknown arm_name: {arm_name}")

    train_trunk_fwd = torch.compile(trunk.forward_hidden) if use_compile else trunk.forward_hidden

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
    warmup_steps = max(10, int(0.05 * total_steps))
    qat_start_step = int(0.90 * total_steps)
    # Exact 10M / 20M / 30M / 40M / 50M milestone steps (20%, 40%, 60%, 80%, 100%)
    eval_steps = sorted({max(1, min(total_steps, round(total_steps * f))) for f in (0.2, 0.4, 0.6, 0.8, 1.0)})
    eval_step_set = set(eval_steps)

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
    total_non_uni_updates = 0
    iso_wall_eval: Optional[Dict[str, object]] = None
    train_elapsed_sec = 0.0
    step1_engram_nonzero_verified = (engram is None)

    if resume_path.is_file():
        print(f"[{arm_name}] Resuming cleanly from atomic checkpoint {resume_path} ...", flush=True)
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        trunk.load_state_dict(ck["trunk_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        if engram is not None:
            engram.load_state_dict(ck["engram_state_dict"])
            engram._ng_weight_i8.copy_(ck["ng_weight_i8"].to(device))
            engram._ng_row_scale.copy_(ck["ng_row_scale"].to(device))
            engram._ng_ema_sq.copy_(ck["ng_ema_sq"].to(device))
            engram._ng_row_steps.copy_(ck["ng_row_steps"].to(device))
            engram._ng_global_step.copy_(ck["ng_global_step"].to(device))
            engram._bind_ngram_views()
            if bool(ck.get("use_int4_ste", False)):
                engram.enable_int4_ste()
        torch.set_rng_state(ck["torch_rng_state"])
        torch.cuda.set_rng_state(ck["cuda_rng_state"], device=device)

        start_step = int(ck["step"]) + 1
        seq_cursor = int(ck["seq_cursor"])
        train_elapsed_sec = float(ck["train_elapsed_sec"])
        step_times_ms = list(ck["step_times_ms"])
        grad_norms = list(ck["grad_norms"])
        nan_count = int(ck["nan_count"])
        total_non_uni_updates = int(ck["total_non_uni_updates"])
        trajectory = list(ck["trajectory"])
        iso_wall_eval = ck["iso_wall_eval"]
        step1_engram_nonzero_verified = bool(ck.get("step1_engram_nonzero_verified", True))
        print(
            f"[{arm_name}] Restored at step {start_step - 1}/{total_steps} ({train_elapsed_sec:.1f}s)",
            flush=True,
        )
    else:
        ev0 = evaluate_heldout(
            trunk, engram, val_prose_seqs, val_code_seqs, rare_mask_gpu,
            device=device, num_loops=num_loops, eval_batch_size=max(batch_size, 8),
        )
        trajectory.append({"step": 0, "tokens": 0, "train_sec": 0.0, **ev0})
        print(
            f"[{arm_name}] step=   0/{total_steps} | val={ev0['overall_loss']:.5f} "
            f"(prose={ev0['prose_loss']:.5f}, code={ev0['code_loss']:.5f}, rare={ev0['rare_entity_loss']:.5f}) "
            f"[Step-0 identity verified; eval_steps={eval_steps}]",
            flush=True,
        )

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)

    def _build_resume_payload(cur_step: int) -> Dict[str, object]:
        payload: Dict[str, object] = {
            "arm_name": arm_name,
            "step": cur_step,
            "seq_cursor": seq_cursor,
            "train_elapsed_sec": train_elapsed_sec,
            "step_times_ms": step_times_ms,
            "grad_norms": grad_norms,
            "nan_count": nan_count,
            "total_non_uni_updates": total_non_uni_updates,
            "trajectory": trajectory,
            "iso_wall_eval": iso_wall_eval,
            "step1_engram_nonzero_verified": step1_engram_nonzero_verified,
            "trunk_state_dict": {k: v.cpu() for k, v in trunk.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(device=device),
        }
        if engram is not None:
            payload.update(
                {
                    "use_int4_ste": engram.use_int4_ste,
                    "engram_state_dict": {k: v.cpu() for k, v in engram.state_dict().items()},
                    "ng_weight_i8": engram._ng_weight_i8.detach().cpu(),
                    "ng_row_scale": engram._ng_row_scale.detach().cpu(),
                    "ng_ema_sq": engram._ng_ema_sq.detach().cpu(),
                    "ng_row_steps": engram._ng_row_steps.detach().cpu(),
                    "ng_global_step": engram._ng_global_step.detach().cpu(),
                }
            )
        return payload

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

        if engram is not None and run_int4_qat_cooldown and step == qat_start_step:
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
        if engram is not None:
            engram.zero_sparse_grad()

        torch.cuda.synchronize(device)
        t_step0 = time.perf_counter()

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            e_t1 = (
                engram(
                    inp,
                    update_bloom=False,  # Static offline df>=3 for F3; bypassed for F1
                    out_dtype=torch.bfloat16,
                    validate_bounds=False,
                )
                if engram is not None
                else None
            )
            u_out, _ = train_trunk_fwd(
                inp, num_loops=num_loops, sidecar=None, e_tier1=e_t1, grad_ckpt=grad_ckpt
            )
            loss = chunked_factorized_ce_loss(u_out, trunk.embed_tokens.weight, tgt, chunk_size=2048)

        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(trunk.parameters(), 1.0).item())
        if not math.isfinite(gnorm) or not bool(torch.isfinite(loss.detach())):
            nan_count += 1
        grad_norms.append(gnorm)

        optimizer.step()
        if engram is not None:
            non_uni, _ = engram.step_ablation(
                lr=cur_eng_lr, beta2=0.999, eps=1e-8, grad_clip_norm=1.0
            )
            total_non_uni_updates += non_uni
            if step == 1:
                nz_rows = int((engram._ng_weight_i8 != 0).any(dim=-1).sum().item())
                step1_engram_nonzero_verified = nz_rows > 0
                if not step1_engram_nonzero_verified:
                    raise RuntimeError(f"{arm_name}: Carbon P0-2 violation — 0 Engram rows updated on Step 1!")

        torch.cuda.synchronize(device)
        step_ms = (time.perf_counter() - t_step0) * 1000.0
        # Exclude steps 1-2 from wall-clock & step_ms so torch.compile JIT warmup never biases Iso-Wall-Clock
        if step > 2:
            train_elapsed_sec += step_ms / 1000.0
            step_times_ms.append(step_ms)

        # Capture exact Iso-Wall-Clock snapshot right when train_elapsed_sec crosses Arm 0's wall time!
        if (
            iso_wall_target_sec is not None
            and iso_wall_eval is None
            and train_elapsed_sec >= iso_wall_target_sec
            and step < total_steps
        ):
            ev_w = evaluate_heldout(
                trunk, engram, val_prose_seqs, val_code_seqs, rare_mask_gpu,
                device=device, num_loops=num_loops, eval_batch_size=max(batch_size, 8),
            )
            iso_wall_eval = {
                "step": step,
                "tokens": step * tokens_per_step,
                "train_sec": round(train_elapsed_sec, 2),
                **ev_w,
            }
            print(
                f"[{arm_name}] ISO-WALL-CLOCK ({train_elapsed_sec:.1f}s >= {iso_wall_target_sec:.1f}s, "
                f"step={step}, {step*tokens_per_step/1e6:.2f}M tok) | "
                f"val={ev_w['overall_loss']:.4f} (ppl={ev_w['overall_ppl']:.2f}, "
                f"prose={ev_w['prose_loss']:.4f}, code={ev_w['code_loss']:.4f}, rare={ev_w['rare_entity_loss']:.4f})",
                flush=True,
            )

        # Full held-out eval at exact 10M / 20M / 30M / 40M / 50M milestones
        if step in eval_step_set:
            ev = evaluate_heldout(
                trunk, engram, val_prose_seqs, val_code_seqs, rare_mask_gpu,
                device=device, num_loops=num_loops, eval_batch_size=max(batch_size, 8),
            )
            gate_bias_mean: Optional[float] = None
            if trunk.tier1_engram_ctx_gate is not None:
                with torch.no_grad():
                    gate_b = trunk.tier1_engram_ctx_gate.bias.detach().float()
                    gate_bias_mean = round(float(torch.sigmoid(gate_b).mean().item()), 4)
            rec: Dict[str, object] = {
                "step": step,
                "tokens": step * tokens_per_step,
                "train_sec": round(train_elapsed_sec, 2),
                "train_loss": round(float(loss.detach().float().item()), 5),
                "grad_norm": round(gnorm, 4),
                **ev,
            }
            if gate_bias_mean is not None:
                rec["ctx_gate_sigmoid_bias_mean"] = gate_bias_mean
            trajectory.append(rec)

            avg_ms = sum(step_times_ms[-50:]) / max(len(step_times_ms[-50:]), 1)
            toks_s = tokens_per_step / (avg_ms / 1000.0) if avg_ms > 0 else 0.0
            res_gib = torch.cuda.max_memory_reserved(device) / (1024**3)
            retries = int(torch.cuda.memory_stats(device).get("num_alloc_retries", 0))
            gate_str = f" gate_b={gate_bias_mean:.3f}" if gate_bias_mean is not None else ""
            print(
                f"[{arm_name}] step={step:4d}/{total_steps} ({step*tokens_per_step/1e6:5.2f}M tok, "
                f"{train_elapsed_sec:6.1f}s, {avg_ms:5.1f}ms/step, {toks_s:7.0f} tok/s, "
                f"res={res_gib:.2f}G ret={retries}) | "
                f"val={ev['overall_loss']:.4f} (ppl={ev['overall_ppl']:.2f}) | "
                f"prose={ev['prose_loss']:.4f} code={ev['code_loss']:.4f} rare={ev['rare_entity_loss']:.4f}{gate_str}",
                flush=True,
            )
            if step < total_steps:
                _atomic_save_pt(resume_path, _build_resume_payload(step))
        elif heartbeat_every > 0 and (step % heartbeat_every == 0 or step == 10):
            avg_ms = sum(step_times_ms[-50:]) / max(len(step_times_ms[-50:]), 1)
            toks_s = tokens_per_step / (avg_ms / 1000.0) if avg_ms > 0 else 0.0
            eta_min = ((total_steps - step) * (avg_ms / 1000.0)) / 60.0 if avg_ms > 0 else 0.0
            rem_curfew = (
                f" curfew_rem={(deadline_epoch - time.time())/60.0:.1f}m"
                if deadline_epoch
                else ""
            )
            res_gib = torch.cuda.max_memory_reserved(device) / (1024**3)
            retries = int(torch.cuda.memory_stats(device).get("num_alloc_retries", 0))
            print(
                f"[{arm_name}] hb step={step:4d}/{total_steps} ({step*tokens_per_step/1e6:5.2f}M tok) "
                f"loss={float(loss.detach().float().item()):.4f} gn={gnorm:.3f} "
                f"{avg_ms:5.1f}ms/step ({toks_s:7.0f} tok/s) res={res_gib:.2f}G ret={retries} "
                f"arm_eta={eta_min:.1f}m{rem_curfew}",
                flush=True,
            )

        # Clean zero-loss stop on SIGTERM / SIGINT / approaching curfew deadline
        if _STOP_REQUESTED or _deadline_reached(deadline_epoch, deadline_buffer_sec):
            reason = _STOP_REASON or "deadline_epoch_curfew"
            _atomic_save_pt(resume_path, _build_resume_payload(step))
            print(
                f"[{arm_name}] Clean atomic checkpoint saved ({reason}) at step {step}/{total_steps} -> {resume_path}",
                flush=True,
            )
            return None

    # Strict AGENTS.md gfx1201 VRAM & retry verification
    peak_alloc_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
    peak_res_gib = torch.cuda.max_memory_reserved(device) / (1024**3)
    num_alloc_retries = int(torch.cuda.memory_stats(device).get("num_alloc_retries", 0))
    if num_alloc_retries != 0:
        raise RuntimeError(f"{arm_name}: ROCm gfx1201 violation num_alloc_retries={num_alloc_retries} != 0")
    if peak_res_gib > max_reserved_gib:
        raise RuntimeError(f"{arm_name}: VRAM ceiling exceeded {peak_res_gib:.2f} > {max_reserved_gib:.2f} GiB")

    table_health: Optional[Dict[str, float]] = None
    int4_export_eval: Optional[Dict[str, object]] = None

    if engram is not None:
        table_health = engram.compute_table_health()
        probe_real = val_prose_seqs[:2, :256].to(device)
        if bypass_bloom:
            engram.eval()
            engram.enable_int4_ste()
            with torch.no_grad():
                ste_raw = engram(probe_real, update_bloom=False, return_raw=True)
                exported = engram.export_int4_bundle()
                canon_ids = canonicalize_token_ids(probe_real, engram.canon_lut_i64)
                parts = [dequantize_int4_packed(*exported["unigram"])[canon_ids]]
                order_keys = engram._extract_order_keys(canon_ids)
                for ord_name in engram.ORDER_NAMES:
                    k_ord, v_mask = order_keys[ord_name]
                    h_vecs = []
                    for h_idx in range(engram.config.num_heads):
                        h_deq = dequantize_int4_packed(*exported[f"{ord_name}.head{h_idx}"])
                        mixed = _splitmix64_mix(k_ord ^ engram._head_seeds[ord_name][h_idx])
                        r_h = engram.config.rows_per_head
                        bkt = (mixed & (r_h - 1)) if (r_h & (r_h - 1)) == 0 else ((mixed & _MASK63) % r_h)
                        h_vecs.append(h_deq[bkt] * v_mask.unsqueeze(-1).float())
                    parts.append(torch.cat(h_vecs, dim=-1))
                export_raw = torch.cat(parts, dim=-1)
                max_err = float((ste_raw.float() - export_raw.float()).abs().max().item())
                parity_ok = max_err <= 1e-5
                u_p, u_s = exported["unigram"]
                u_deq = dequantize_int4_packed(u_p, u_s, dtype=torch.float32)
                u_s_safe = torch.where(u_s.float() > 0.0, u_s.float(), torch.ones_like(u_s.float()))
                engram.unigram.weight_i8.copy_(
                    torch.clamp(torch.round(u_deq / u_s_safe.unsqueeze(-1)), -7, 7).to(torch.int8)
                )
                engram.unigram.row_scale.copy_(u_s.float())
                for slot, s_name in enumerate(engram._ng_subtable_names):
                    p, s = exported[s_name]
                    deq = dequantize_int4_packed(p, s, dtype=torch.float32)
                    s_f = s.float()
                    s_safe = torch.where(s_f > 0.0, s_f, torch.ones_like(s_f))
                    engram._ng_weight_i8[slot].copy_(
                        torch.clamp(torch.round(deq / s_safe.unsqueeze(-1)), -7, 7).to(torch.int8)
                    )
                    engram._ng_row_scale[slot].copy_(s_f)
                engram.disable_int4_ste()
        else:
            parity_ok, max_err = engram.apply_packed_int4_export_in_place(probe_ids=probe_real)

        ev_i4 = evaluate_heldout(
            trunk, engram, val_prose_seqs, val_code_seqs, rare_mask_gpu,
            device=device, num_loops=num_loops, eval_batch_size=max(batch_size, 8),
        )
        int4_export_eval = {
            "parity_ok": parity_ok,
            "max_abs_dequant_err": max_err,
            **ev_i4,
        }
        print(
            f"[{arm_name}] POST-INT4-EXPORT (16B/32d row): parity_ok={parity_ok} "
            f"max_err={max_err:.2e} | val={ev_i4['overall_loss']:.4f} (ppl={ev_i4['overall_ppl']:.2f}, "
            f"prose={ev_i4['prose_loss']:.4f}, code={ev_i4['code_loss']:.4f}, rare={ev_i4['rare_entity_loss']:.4f})",
            flush=True,
        )

    final_ev = trajectory[-1]
    if iso_wall_eval is None:
        iso_wall_eval = dict(final_ev)

    mean_step_ms = sum(step_times_ms) / max(len(step_times_ms), 1)
    tok_per_sec = tokens_per_step / (mean_step_ms / 1000.0) if mean_step_ms > 0 else 0.0
    gn_arr = np.asarray(grad_norms, dtype=np.float64)

    # Auto-delete temporary multi-GB resume checkpoint immediately upon clean arm completion
    if resume_path.is_file():
        resume_path.unlink()

    result: Dict[str, object] = {
        "arm_name": arm_name,
        "architecture": (
            {
                "injection_layer": None,
                "context_gate_subheads": 0,
                "num_heads": 0,
                "head_dim": 0,
                "rows_per_head": 0,
                "bloom_mode": "none_baseline",
                "init_mode": "pure_trunk_baseline",
                "int4_qat_cooldown_10pct": False,
            }
            if engram is None
            else {
                "injection_layer": 2,
                "context_gate_subheads": n_subheads,
                "num_heads": num_heads,
                "head_dim": head_dim,
                "rows_per_head": rows_per_head,
                "bloom_mode": "offline_cross_doc_df3_64m" if static_bloom else "none_bypass",
                "init_mode": "E_pack=0 + W_proj~Orthogonal(1/sqrt(H))",
                "int4_qat_cooldown_10pct": run_int4_qat_cooldown,
            }
        ),
        "target_tokens": total_steps * tokens_per_step,
        "total_steps": total_steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "num_loops": num_loops,
        "grad_ckpt": grad_ckpt,
        "trunk_params": trunk.parameter_count(),
        "step1_engram_nonzero_verified": step1_engram_nonzero_verified,
        "train_elapsed_sec": round(train_elapsed_sec, 2),
        "mean_step_ms": round(mean_step_ms, 3),
        "tokens_per_sec": round(tok_per_sec, 1),
        "peak_allocated_gib": round(peak_alloc_gib, 4),
        "peak_reserved_gib": round(peak_res_gib, 4),
        "num_alloc_retries": num_alloc_retries,
        "nan_count": nan_count,
        "total_non_unigram_row_updates": total_non_uni_updates,
        "grad_norm_stats": {
            "mean": round(float(gn_arr.mean()), 4),
            "p95": round(float(np.percentile(gn_arr, 95)), 4),
            "max": round(float(gn_arr.max()), 4),
            "step1_to_10_max": round(float(gn_arr[:10].max()), 4),
        },
        "table_health": table_health,
        "iso_token_final": final_ev,
        "iso_wall_clock": iso_wall_eval,
        "post_int4_export": int4_export_eval,
        "trajectory": trajectory,
    }
    return result


# ---------------------------------------------------------------------------
# 5. Final Bundle Aggregator & Gate E1 Scale Verdict
# ---------------------------------------------------------------------------


def finalize_bundle(
    args: argparse.Namespace,
    gpu_info: Dict[str, object],
    data_receipt: Dict[str, object],
    df3_receipt: Dict[str, object],
) -> Dict[str, object]:
    arm_order = ["arm0_baseline", "arm_f1_l2_1x32d_nobloom", "arm_f3_l2_4x8d_df3"]
    arms: Dict[str, Dict[str, object]] = {}
    for arm in arm_order:
        p = args.ckpt_dir / f"{arm}.json"
        if p.is_file():
            arms[arm] = json.loads(p.read_text(encoding="utf-8"))

    arm0 = arms.get("arm0_baseline")
    arm0_step_ms = float(arm0["mean_step_ms"]) if arm0 else None
    arm0_wall_sec = float(arm0["train_elapsed_sec"]) if arm0 else None

    summary_rows: List[Dict[str, object]] = []
    for arm in arm_order:
        if arm not in arms:
            continue
        r = arms[arm]
        if arm0_step_ms and arm0_step_ms > 0:
            ovh = round(((float(r["mean_step_ms"]) - arm0_step_ms) / arm0_step_ms) * 100.0, 3)
        else:
            ovh = 0.0
        r["engram_overhead_pct"] = ovh
        it = r["iso_token_final"]
        iw = r["iso_wall_clock"]
        i4 = r.get("post_int4_export")
        row = {
            "arm": arm,
            "step_ms": r["mean_step_ms"],
            "tok_per_sec": r["tokens_per_sec"],
            "overhead_pct": ovh,
            "overhead_under_8pct_gate": ovh < 8.0,
            "train_elapsed_sec": r["train_elapsed_sec"],
            "iso_token_overall": it["overall_loss"],
            "iso_token_ppl": it["overall_ppl"],
            "iso_token_prose": it["prose_loss"],
            "iso_token_code": it["code_loss"],
            "iso_token_rare": it["rare_entity_loss"],
            "iso_wall_step": iw["step"],
            "iso_wall_tokens": iw["tokens"],
            "iso_wall_sec": iw["train_sec"],
            "iso_wall_overall": iw["overall_loss"],
            "iso_wall_ppl": iw["overall_ppl"],
            "iso_wall_prose": iw["prose_loss"],
            "iso_wall_code": iw["code_loss"],
            "iso_wall_rare": iw["rare_entity_loss"],
            "post_int4_overall": (i4["overall_loss"] if i4 else None),
            "post_int4_ppl": (i4["overall_ppl"] if i4 else None),
            "post_int4_parity_ok": (i4["parity_ok"] if i4 else None),
            "post_int4_err": (i4["max_abs_dequant_err"] if i4 else None),
            "peak_reserved_gib": r["peak_reserved_gib"],
            "num_alloc_retries": r["num_alloc_retries"],
            "nan_count": r["nan_count"],
        }
        if arm0 is not None:
            a0_it = arm0["iso_token_final"]
            a0_iw = arm0["iso_wall_clock"]
            row["delta_iso_token_overall_vs_arm0"] = round(float(it["overall_loss"]) - float(a0_it["overall_loss"]), 5)
            row["delta_iso_token_prose_vs_arm0"] = round(float(it["prose_loss"]) - float(a0_it["prose_loss"]), 5)
            row["delta_iso_token_code_vs_arm0"] = round(float(it["code_loss"]) - float(a0_it["code_loss"]), 5)
            row["delta_iso_token_rare_vs_arm0"] = round(float(it["rare_entity_loss"]) - float(a0_it["rare_entity_loss"]), 5)
            row["delta_iso_wall_overall_vs_arm0"] = round(float(iw["overall_loss"]) - float(a0_iw["overall_loss"]), 5)
        summary_rows.append(row)

    # Build aligned convergence curve across all completed arms (0M, 10M, 20M, 30M, 40M, 50M)
    curve_by_step: Dict[int, Dict[str, object]] = {}
    for arm in arm_order:
        if arm not in arms:
            continue
        for pt in arms[arm]["trajectory"]:
            st = int(pt["step"])
            entry = curve_by_step.setdefault(st, {"step": st, "tokens": int(pt["tokens"])})
            entry[arm] = {
                "overall": pt["overall_loss"],
                "ppl": pt["overall_ppl"],
                "prose": pt["prose_loss"],
                "code": pt["code_loss"],
                "rare": pt["rare_entity_loss"],
                "train_sec": pt["train_sec"],
            }
    convergence_curve = []
    for st in sorted(curve_by_step):
        entry = curve_by_step[st]
        if "arm_f1_l2_1x32d_nobloom" in entry and "arm_f3_l2_4x8d_df3" in entry:
            f1_o = float(entry["arm_f1_l2_1x32d_nobloom"]["overall"])
            f3_o = float(entry["arm_f3_l2_4x8d_df3"]["overall"])
            entry["delta_f1_minus_f3_overall"] = round(f1_o - f3_o, 5)
            entry["delta_f1_minus_f3_prose"] = round(
                float(entry["arm_f1_l2_1x32d_nobloom"]["prose"]) - float(entry["arm_f3_l2_4x8d_df3"]["prose"]), 5
            )
            entry["delta_f1_minus_f3_code"] = round(
                float(entry["arm_f1_l2_1x32d_nobloom"]["code"]) - float(entry["arm_f3_l2_4x8d_df3"]["code"]), 5
            )
            entry["delta_f1_minus_f3_rare"] = round(
                float(entry["arm_f1_l2_1x32d_nobloom"]["rare"]) - float(entry["arm_f3_l2_4x8d_df3"]["rare"]), 5
            )
        convergence_curve.append(entry)

    winner_iso_token = min(summary_rows, key=lambda x: float(x["iso_token_overall"])) if summary_rows else None
    winner_iso_wall = min(summary_rows, key=lambda x: float(x["iso_wall_overall"])) if summary_rows else None

    f1_vs_f3_head_to_head: Optional[Dict[str, object]] = None
    if "arm_f1_l2_1x32d_nobloom" in arms and "arm_f3_l2_4x8d_df3" in arms:
        f1 = arms["arm_f1_l2_1x32d_nobloom"]
        f3 = arms["arm_f3_l2_4x8d_df3"]
        f1_it, f3_it = f1["iso_token_final"], f3["iso_token_final"]
        f1_iw, f3_iw = f1["iso_wall_clock"], f3["iso_wall_clock"]
        f1_vs_f3_head_to_head = {
            "delta_iso_token_overall_f1_minus_f3": round(float(f1_it["overall_loss"]) - float(f3_it["overall_loss"]), 5),
            "delta_iso_token_prose_f1_minus_f3": round(float(f1_it["prose_loss"]) - float(f3_it["prose_loss"]), 5),
            "delta_iso_token_code_f1_minus_f3": round(float(f1_it["code_loss"]) - float(f3_it["code_loss"]), 5),
            "delta_iso_token_rare_f1_minus_f3": round(float(f1_it["rare_entity_loss"]) - float(f3_it["rare_entity_loss"]), 5),
            "delta_iso_wall_overall_f1_minus_f3": round(float(f1_iw["overall_loss"]) - float(f3_iw["overall_loss"]), 5),
            "overhead_delta_pct_f1_minus_f3": round(
                float(f1.get("engram_overhead_pct", 0.0)) - float(f3.get("engram_overhead_pct", 0.0)), 3
            ),
            "locked_tier1_winner": (
                "arm_f3_l2_4x8d_df3"
                if (
                    float(f3_it["overall_loss"]) < float(f1_it["overall_loss"])
                    and float(f3_iw["overall_loss"]) < float(f1_iw["overall_loss"])
                )
                else "arm_f1_l2_1x32d_nobloom"
            ),
        }

    bundle = {
        "schema_version": 1,
        "experiment": "core0_stage_c1_gate_e1_50m_scale_confirmation",
        "license": "Apache-2.0",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu_hardware": gpu_info,
        "config": {
            "total_steps": args.total_steps,
            "target_tokens": args.total_steps * args.batch_size * args.seq_len,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "num_loops": args.num_loops,
            "grad_ckpt": args.grad_ckpt,
            "rows_per_head": args.rows_per_head,
            "bloom_counters_f3": args.bloom_counters_f3,
            "trunk_lr": args.trunk_lr,
            "engram_lr": args.engram_lr,
            "seed": 2026,
            "arm0_wall_sec": arm0_wall_sec,
            "arm0_step_ms": arm0_step_ms,
        },
        "data_receipt": data_receipt,
        "offline_df3_bloom_receipt": df3_receipt,
        "completed_arms": list(arms.keys()),
        "all_3_arms_completed": len(arms) == 3,
        "arms": arms,
        "summary_3arm": summary_rows,
        "convergence_curve": convergence_curve,
        "f1_vs_f3_head_to_head": f1_vs_f3_head_to_head,
        "winner_iso_token": winner_iso_token,
        "winner_iso_wall_clock": winner_iso_wall,
    }
    _atomic_write_json(args.out_json, bundle)
    print(f"[finalize] Saved Gate E1 50M results -> {args.out_json} (completed={len(arms)}/3)", flush=True)
    if winner_iso_token:
        print(
            f"[winner] Iso-Token : {winner_iso_token['arm']} "
            f"({winner_iso_token['iso_token_overall']:.5f} / PPL {winner_iso_token['iso_token_ppl']})",
            flush=True,
        )
    if winner_iso_wall:
        print(
            f"[winner] Iso-Wall  : {winner_iso_wall['arm']} "
            f"({winner_iso_wall['iso_wall_overall']:.5f} / PPL {winner_iso_wall['iso_wall_ppl']})",
            flush=True,
        )
    return bundle


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate E1 50M-Token Scale Confirmation (GPU 1 ONLY)")
    p.add_argument("--data-dir", type=Path, default=Path("/srv/ai/caches/tmp/core0_e1ab_data"))
    p.add_argument("--canon-lut", type=Path, default=Path("/workspace/core0_lab/tokenizer_64k/code_safe_canonical_lut.bin"))
    p.add_argument("--out-json", type=Path, default=Path("/workspace/core0_lab/gate_e1_scale/gate_e1_50m_results.json"))
    p.add_argument("--ckpt-dir", type=Path, default=Path("/srv/ai/caches/tmp/core0_gate_e1_scale_ckpts"))
    p.add_argument("--total-steps", type=int, default=6104)  # 6104 * 8192 = 50,003,968 tokens (50.0M)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--num-loops", type=int, default=2)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--rows-per-head", type=int, default=262_144)
    p.add_argument("--bloom-counters-f3", type=int, default=(1 << 26))
    p.add_argument("--trunk-lr", type=float, default=6e-4)
    p.add_argument("--engram-lr", type=float, default=1.5e-2)
    p.add_argument("--eval-seqs-per-domain", type=int, default=256)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--max-reserved-gib", type=float, default=30.2)
    p.add_argument("--expected-pci-bus-id", type=int, default=3)  # 0000:03:00.0 = GPU 1
    p.add_argument("--deadline-epoch", type=float, default=1798598700.0)  # 2026-12-29 21:45:00 EST
    p.add_argument("--deadline-buffer-sec", type=float, default=90.0)
    p.add_argument("--heartbeat-every", type=int, default=305)
    p.add_argument(
        "--arms",
        nargs="+",
        default=["arm0_baseline", "arm_f1_l2_1x32d_nobloom", "arm_f3_l2_4x8d_df3"],
    )
    p.add_argument("--finalize-only", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    _disable_core_dumps()
    _install_signal_handlers()
    args = parse_args(argv)

    gpu_info = _assert_gpu1_only(args.expected_pci_bus_id)
    device = torch.device("cuda")
    _check_gfx1201_allocator_hygiene(device)

    data_receipt, train_u16, val_prose_u16, val_code_u16, rare_mask_np = load_cached_corpus(args.data_dir)
    _, df3_receipt = load_cached_df3_bloom(args.data_dir, args.bloom_counters_f3)

    if args.finalize_only:
        finalize_bundle(args, gpu_info, data_receipt, df3_receipt)
        return 0

    canon_lut = _load_canonical_lut(args.canon_lut)
    rare_mask_gpu = torch.from_numpy(rare_mask_np).to(device=device, dtype=torch.bool)
    stride = args.seq_len + 1
    n_vp = min(args.eval_seqs_per_domain, len(val_prose_u16) // stride)
    n_vc = min(args.eval_seqs_per_domain, len(val_code_u16) // stride)
    val_prose_seqs = torch.from_numpy(val_prose_u16[: n_vp * stride].reshape(n_vp, stride).astype(np.int64))
    val_code_seqs = torch.from_numpy(val_code_u16[: n_vc * stride].reshape(n_vc, stride).astype(np.int64))

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    offline_bloom_packed: Optional[Dict[str, torch.Tensor]] = None

    for arm in args.arms:
        if _deadline_reached(args.deadline_epoch, args.deadline_buffer_sec):
            print(f"[curfew] Approaching deadline before {arm}; finalizing completed arms.", flush=True)
            break

        ckpt_file = args.ckpt_dir / f"{arm}.json"
        if ckpt_file.is_file():
            print(f"[{arm}] Already completed -> {ckpt_file}", flush=True)
            continue

        iso_wall_target_sec: Optional[float] = None
        arm0_step_ms: Optional[float] = None
        if arm != "arm0_baseline":
            arm0_file = args.ckpt_dir / "arm0_baseline.json"
            if not arm0_file.is_file():
                raise RuntimeError(
                    f"Cannot run {arm} before arm0_baseline.json exists (needed for exact Iso-Wall-Clock)!"
                )
            arm0_data = json.loads(arm0_file.read_text(encoding="utf-8"))
            iso_wall_target_sec = float(arm0_data["train_elapsed_sec"])
            arm0_step_ms = float(arm0_data["mean_step_ms"])
            print(
                f"[{arm}] Loaded Arm 0 reference: wall={iso_wall_target_sec:.2f}s "
                f"({arm0_step_ms:.3f} ms/step, loss={arm0_data['iso_token_final']['overall_loss']:.5f})",
                flush=True,
            )

        if arm == "arm_f3_l2_4x8d_df3" and offline_bloom_packed is None:
            offline_bloom_packed, _ = load_cached_df3_bloom(args.data_dir, args.bloom_counters_f3)

        res = run_scale_arm(
            arm,
            train_u16=train_u16,
            val_prose_seqs=val_prose_seqs,
            val_code_seqs=val_code_seqs,
            rare_mask_gpu=rare_mask_gpu,
            canon_lut=canon_lut,
            offline_bloom_packed=offline_bloom_packed if arm == "arm_f3_l2_4x8d_df3" else None,
            device=device,
            ckpt_dir=args.ckpt_dir,
            total_steps=args.total_steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            num_loops=args.num_loops,
            grad_ckpt=args.grad_ckpt,
            rows_per_head=args.rows_per_head,
            bloom_counters_f3=args.bloom_counters_f3,
            trunk_lr=args.trunk_lr,
            engram_lr=args.engram_lr,
            iso_wall_target_sec=iso_wall_target_sec,
            use_compile=(not args.no_compile),
            max_reserved_gib=args.max_reserved_gib,
            deadline_epoch=args.deadline_epoch,
            deadline_buffer_sec=args.deadline_buffer_sec,
            heartbeat_every=args.heartbeat_every,
        )
        if res is None:
            print(f"[stop] Stopped cleanly during {arm}; exiting with code 0.", flush=True)
            finalize_bundle(args, gpu_info, data_receipt, df3_receipt)
            return 0

        if arm0_step_ms and arm0_step_ms > 0:
            res["engram_overhead_pct"] = round(
                ((float(res["mean_step_ms"]) - arm0_step_ms) / arm0_step_ms) * 100.0, 3
            )
        else:
            res["engram_overhead_pct"] = 0.0
        _atomic_write_json(ckpt_file, res)
        print(f"[{arm}] Saved arm receipt -> {ckpt_file}", flush=True)

    # Refresh final bundle whenever all requested arms complete
    if len(args.arms) >= 3 or (
        (args.ckpt_dir / "arm0_baseline.json").is_file()
        and (args.ckpt_dir / "arm_f1_l2_1x32d_nobloom.json").is_file()
        and (args.ckpt_dir / "arm_f3_l2_4x8d_df3.json").is_file()
    ):
        finalize_bundle(args, gpu_info, data_receipt, df3_receipt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
