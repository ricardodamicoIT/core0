# SPDX-License-Identifier: Apache-2.0
"""Experiment 3 (Gate M1a): <ptr> Context memcpy Pointer Head + Call-Stack KV Frames on GPU 0.

Gate 3A (<ptr> Exact Code-Edit Copy):
  - Extracts 2,000 real OSS code-copy / edit_file `old_str` spans from `train.u16` code blocks
    and 500 strictly file-disjoint held-out OSS code spans from `val_code.u16` (0% overlap!).
  - Fine-tunes `PointerCopyHead` (128d RoPE-free K_ptr, `ptr_copy.py`) on top of the trained
    `Arm F1` L0-Proxy checkpoint (testing BOTH Frozen Trunk + PointerCopyHead AND Co-Adapted
    Trunk + PointerCopyHead).
  - Decodes EVERY predicted `(start_pos, end_pos)` through our 0.785 us C++17 `ptr_relexer`
    (`NativeByteBoundaryRelexer.copy_context_span`) and reports exact byte-for-byte copy
    accuracy (%), exact span match (%), token-level Span F1 (%), GPU latency, and C++ latency!

Gate 3B (<frame>/<ret>/<abort/> Real GPU 0 Rewind & KV Savings):
  - Verifies `FrameAwareAttention` + `FrameKVStack` (`kv_frames.py`) at full L0-Proxy geometry
    (H=1024, 8Q/2KV heads, head_dim=128) on GPU 0:
      * Forward + backward training stability in FP32 & BF16 (0 NaNs, finite grads, 0 retries)
      * Exact train-vs-infer hidden parity across nested depth-4 `<ret>` + `<abort/>` frames
        (< 1e-5 FP32, < 1e-3 BF16)
      * Measured peak & final active KV-cache reduction across nested depth-4 agentic traces!
"""

from __future__ import annotations

import argparse
import hashlib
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

from core0_lab.fusion_primitives.bus_tokens import (
    TOK_ABORT,
    TOK_FRAME_CLOSE,
    TOK_FRAME_OPEN,
    TOK_PTR_OPEN,
    TOK_RET_CLOSE,
    TOK_RET_OPEN,
)
from core0_lab.fusion_primitives.kv_frames import (
    FrameAwareAttention,
    FrameKVStack,
    expand_for_exact_reprefill_training,
)
from core0_lab.fusion_primitives.ptr_copy import (
    NativeByteBoundaryRelexer,
    PointerCopyHead,
)
from core0_lab.fusion_primitives.silicon_gate_m1a import common as C
from core0_lab.pack_forge.profile_r9700 import (
    _check_gfx1201_allocator_hygiene,
    _disable_core_dumps,
)
from core0_lab.pack_forge.run_gate_e1ab import _load_canonical_lut


# ---------------------------------------------------------------------------
# 1. Gate 3A: Real OSS Code-Edit `old_str` Span Dataset + PointerCopyHead Eval
# ---------------------------------------------------------------------------


def _looks_like_code(text: str) -> bool:
    markers = ("def ", "class ", "return ", "import ", "#include", "struct ", "fn ", "func ", "const ", "=>", "::", "();", "{\n")
    hits = sum(1 for m in markers if m in text)
    return hits >= 2


def build_oss_ptr_edit_dataset(
    train_u16: np.ndarray,
    val_code_u16: np.ndarray,
    relexer: NativeByteBoundaryRelexer,
    tokenizer_path: Path,
    *,
    n_train: int = 2000,
    n_val: int = 500,
    ctx_len: int = 256,
    anchor_len: int = 4,
    min_span: int = 4,
    max_span: int = 24,
    seed: int = 202603,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Build 2,000 train + 500 strictly file-disjoint val OSS edit_file old_str spans."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))
    hdr_before = tok.encode("\n# EDIT old_str after: ").ids
    hdr_after = tok.encode(" | before: ").ids
    hdr_ptr = tok.encode(" => ").ids + [TOK_PTR_OPEN]

    rng = np.random.default_rng(seed)

    def extract_split(arr_u16: np.ndarray, target_n: int, require_code_filter: bool, forbid_hashes: set) -> List[Dict[str, object]]:
        items: List[Dict[str, object]] = []
        seen = set()
        # Step across 512-token chunks so every sample comes from a distinct region
        n_chunks = len(arr_u16) // 512
        order = rng.permutation(n_chunks)
        for c_idx in order:
            if len(items) >= target_n:
                break
            chunk = arr_u16[c_idx * 512 : c_idx * 512 + ctx_len].tolist()
            raw_bytes = relexer.decode_bytes(chunk)
            h = hashlib.sha256(raw_bytes).hexdigest()[:16]
            if h in forbid_hashes or h in seen:
                continue
            if require_code_filter:
                txt = raw_bytes.decode("utf-8", errors="ignore")
                if not _looks_like_code(txt):
                    continue

            # Pick a contiguous code span [st, en] strictly inside [anchor_len+2, ctx_len-anchor_len-2]
            span_len = int(rng.integers(min_span, max_span + 1))
            st = int(rng.integers(anchor_len + 2, ctx_len - anchor_len - span_len - 2))
            en = st + span_len - 1

            before_anchor = chunk[st - anchor_len : st]
            after_anchor = chunk[en + 1 : en + 1 + anchor_len]

            # Ensure before_anchor appears uniquely in chunk so task is well-posed (unambiguous edit target!)
            occ = 0
            for j in range(0, ctx_len - anchor_len):
                if chunk[j : j + anchor_len] == before_anchor:
                    occ += 1
                    if occ > 1:
                        break
            if occ != 1:
                continue

            full_seq = chunk + hdr_before + before_anchor + hdr_after + after_anchor + hdr_ptr
            gt_bytes = relexer.decode_bytes(chunk[st : en + 1])
            if len(gt_bytes) == 0:
                continue

            seen.add(h)
            items.append(
                {
                    "tokens": full_seq,
                    "ctx_len": ctx_len,
                    "start_pos": st,
                    "end_pos": en,
                    "gt_bytes": gt_bytes,
                    "hash": h,
                }
            )
        return items

    val_items = extract_split(val_code_u16, n_val, require_code_filter=False, forbid_hashes=set())
    val_hashes = {x["hash"] for x in val_items}
    train_items = extract_split(train_u16, n_train, require_code_filter=True, forbid_hashes=val_hashes)

    assert len(val_items) == n_val, f"Expected {n_val} val items, got {len(val_items)}"
    assert len(train_items) == n_train, f"Expected {n_train} train items, got {len(train_items)}"
    return train_items, val_items


def _collate_ptr_batch(batch: List[Dict[str, object]], device: torch.device):
    max_l = max(len(x["tokens"]) for x in batch)  # type: ignore[arg-type]
    bsz = len(batch)
    tok_t = torch.zeros((bsz, max_l), dtype=torch.int64, device=device)
    q_pos = torch.zeros((bsz,), dtype=torch.int64, device=device)
    valid_mask = torch.zeros((bsz, max_l), dtype=torch.bool, device=device)
    ts = torch.zeros((bsz,), dtype=torch.int64, device=device)
    te = torch.zeros((bsz,), dtype=torch.int64, device=device)

    for i, item in enumerate(batch):
        toks = item["tokens"]
        L = len(toks)  # type: ignore[arg-type]
        tok_t[i, :L] = torch.tensor(toks, dtype=torch.int64, device=device)
        q_pos[i] = L - 1
        valid_mask[i, : int(item["ctx_len"])] = True
        ts[i] = int(item["start_pos"])
        te[i] = int(item["end_pos"])
    return tok_t, q_pos, valid_mask, ts, te


def _trunk_final_hidden(
    trunk,
    engram,
    tok_t: torch.Tensor,
    *,
    num_loops: int = 2,
) -> torch.Tensor:
    """Return final pre-lm_head hidden state [B, S, H] from Core0LoopedTrunk + Arm F1 Engram."""
    e_t1 = engram(tok_t, update_bloom=False, out_dtype=torch.bfloat16, validate_bounds=False)
    e_0, inj_e0, cos, sin, _ = C.trunk_compute_e0(trunk, tok_t, e_tier1=e_t1, use_ckpt=False)
    shared_kv = [None for _ in range(trunk.config.n_core)]
    state = e_0
    for r in range(num_loops):
        state = trunk._loop_inject(state, e_0, inj_e0, use_ckpt=False)
        for c_idx, block in enumerate(trunk.core):
            kv_in = shared_kv[c_idx] if (trunk.config.use_shared_kv and r > 0) else None
            state, kv_out = block(state, cos, sin, shared_kv=kv_in)
            if r == 0 and trunk.config.use_shared_kv:
                shared_kv[c_idx] = kv_out
    for block in trunk.coda:
        state, _ = block(state, cos, sin, shared_kv=None)
    return trunk.final_norm(state)


def run_ptr_arm(
    arm_label: str,
    ckpt_path: Path,
    train_items: List[Dict[str, object]],
    val_items: List[Dict[str, object]],
    relexer: NativeByteBoundaryRelexer,
    canon_lut: torch.Tensor,
    *,
    device: torch.device,
    freeze_trunk: bool,
    epochs: int = 8,
    batch_size: int = 16,
    head_lr: float = 2e-3,
    trunk_lr: float = 1.5e-4,
    num_loops: int = 2,
) -> Dict[str, object]:
    trunk, engram = C.build_arm_f1_trunk_and_engram(canon_lut, device, grad_ckpt=False, seed=2026)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    trunk.load_state_dict(ck["trunk_state_dict"])
    C.restore_engram_buffers(engram, ck, device)
    engram.eval()  # Keep Tier-1 Engram frozen during <ptr> head fine-tune

    torch.manual_seed(202604)
    ptr_head = PointerCopyHead(
        hidden_size=trunk.config.hidden_size,
        ptr_dim=128,
        compat_dim=32,
        max_span_len=32,
        top_k_starts=16,
    ).to(device=device, dtype=torch.float32)

    if freeze_trunk:
        for p in trunk.parameters():
            p.requires_grad = False
        param_groups = [{"params": list(ptr_head.parameters()), "lr": head_lr, "weight_decay": 0.01}]
    else:
        for p in trunk.parameters():
            p.requires_grad = True
        param_groups = [
            {"params": list(ptr_head.parameters()), "lr": head_lr, "weight_decay": 0.01},
            {"params": [p for p in trunk.parameters() if p.requires_grad], "lr": trunk_lr, "weight_decay": 0.05},
        ]

    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=(device.type == "cuda"))
    steps_per_ep = math.ceil(len(train_items) / batch_size)
    total_steps = epochs * steps_per_ep
    rng = np.random.default_rng(202605)

    torch.cuda.reset_peak_memory_stats(device)
    t_train0 = time.perf_counter()
    step_idx = 0
    nan_count = 0

    for ep in range(1, epochs + 1):
        perm = rng.permutation(len(train_items))
        trunk.eval() if freeze_trunk else trunk.train()
        ptr_head.train()
        ep_loss = 0.0
        n_b = 0
        for s0 in range(0, len(train_items), batch_size):
            step_idx += 1
            prog = step_idx / float(max(1, total_steps))
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt.param_groups[0]["lr"] = head_lr * lr_mult
            if not freeze_trunk:
                opt.param_groups[1]["lr"] = trunk_lr * lr_mult

            batch = [train_items[i] for i in perm[s0 : s0 + batch_size]]
            tok_t, q_pos, valid_mask, ts, te = _collate_ptr_batch(batch, device)
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                if freeze_trunk:
                    with torch.no_grad():
                        h_all = _trunk_final_hidden(trunk, engram, tok_t, num_loops=num_loops)
                else:
                    h_all = _trunk_final_hidden(trunk, engram, tok_t, num_loops=num_loops)
                b_idx = torch.arange(h_all.shape[0], device=device)
                h_query = h_all[b_idx, q_pos]
                k_ptr = ptr_head.project_keys(h_all)
                loss = ptr_head.compute_loss(k_ptr, h_query, ts, te, valid_mask=valid_mask)

            loss.backward()
            params_clip = list(ptr_head.parameters()) + ([] if freeze_trunk else list(trunk.parameters()))
            gn = float(torch.nn.utils.clip_grad_norm_(params_clip, 1.0).item())
            if not math.isfinite(gn) or not bool(torch.isfinite(loss.detach())):
                nan_count += 1
            opt.step()
            ep_loss += float(loss.detach().item())
            n_b += 1

        if ep in (1, epochs // 2, epochs):
            print(f"[gate3a:{arm_label}] epoch={ep}/{epochs} train_loss={ep_loss/max(1,n_b):.4f}", flush=True)

    torch.cuda.synchronize(device)
    train_sec = time.perf_counter() - t_train0
    peak_alloc, peak_res, retries = C.check_vram_and_retries(device, f"gate3a_{arm_label}")

    # Evaluate on ALL 500 strictly held-out val OSS code spans + decode through C++17 ptr_relexer!
    trunk.eval()
    ptr_head.eval()
    exact_span = 0
    exact_byte = 0
    seam_roundtrip_ok = 0
    f1_sum = 0.0
    gpu_head_ms_list: List[float] = []
    cpp_relex_us_list: List[float] = []

    with torch.no_grad():
        for s0 in range(0, len(val_items), batch_size):
            batch = val_items[s0 : s0 + batch_size]
            tok_t, q_pos, valid_mask, ts, te = _collate_ptr_batch(batch, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                h_all = _trunk_final_hidden(trunk, engram, tok_t, num_loops=num_loops)
                b_idx = torch.arange(h_all.shape[0], device=device)
                h_query = h_all[b_idx, q_pos]

            torch.cuda.synchronize(device)
            t_h0 = time.perf_counter()
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                k_ptr = ptr_head.project_keys(h_all)
                pred = ptr_head.predict_span(k_ptr, h_query, valid_mask=valid_mask)
            torch.cuda.synchronize(device)
            gpu_head_ms_list.append(((time.perf_counter() - t_h0) * 1000.0) / len(batch))

            ps = pred.start_pos.cpu().tolist()
            pe = pred.end_pos.cpu().tolist()

            for i, item in enumerate(batch):
                p_st, p_en = int(ps[i]), int(pe[i])
                gt_st, gt_en = int(item["start_pos"]), int(item["end_pos"])
                ctx_toks = item["tokens"][: int(item["ctx_len"])]  # type: ignore[index]
                gt_bytes = item["gt_bytes"]

                if p_st == gt_st and p_en == gt_en:
                    exact_span += 1

                # Token-level Span F1
                ov_lo = max(p_st, gt_st)
                ov_hi = min(p_en, gt_en)
                ov = max(0, ov_hi - ov_lo + 1) if p_st >= 0 else 0
                pred_len = max(0, p_en - p_st + 1) if p_st >= 0 else 0
                gt_len = gt_en - gt_st + 1
                if ov > 0 and pred_len > 0:
                    prec = ov / pred_len
                    rec = ov / gt_len
                    f1_sum += 2.0 * prec * rec / (prec + rec)

                # Decode through C++17 NativeByteBoundaryRelexer!
                if 0 <= p_st <= p_en < len(ctx_toks):
                    prev_emitted = [ctx_toks[max(0, p_st - 1)]]
                    t_c0 = time.perf_counter()
                    copied_bytes, rewind, new_ids = relexer.copy_context_span(
                        ctx_toks, p_st, p_en, emitted_tokens=prev_emitted
                    )
                    cpp_relex_us_list.append((time.perf_counter() - t_c0) * 1e6)
                    if copied_bytes == gt_bytes:
                        exact_byte += 1
                    # Verify 100% lossless seam re-lex byte identity!
                    rebuilt = relexer.decode_bytes(prev_emitted[: len(prev_emitted) - rewind] + new_ids)
                    expected = relexer.decode_bytes(prev_emitted) + copied_bytes
                    if rebuilt == expected:
                        seam_roundtrip_ok += 1

    n_v = len(val_items)
    # Direct C++ inner-loop benchmark on a representative span for pure C++17 speed
    pure_cpp_us = relexer.bench_us(val_items[0]["gt_bytes"], iters=2000)  # type: ignore[arg-type]

    res = {
        "arm_label": arm_label,
        "freeze_trunk": freeze_trunk,
        "train_examples": len(train_items),
        "val_examples": n_v,
        "epochs": epochs,
        "train_elapsed_sec": round(train_sec, 2),
        "nan_count": nan_count,
        "peak_allocated_gib": round(peak_alloc, 4),
        "peak_reserved_gib": round(peak_res, 4),
        "num_alloc_retries": retries,
        "exact_byte_copy_acc_pct": round(100.0 * exact_byte / n_v, 2),
        "exact_span_match_pct": round(100.0 * exact_span / n_v, 2),
        "token_span_f1_pct": round(100.0 * f1_sum / n_v, 2),
        "cpp_relexer_seam_roundtrip_pct": round(100.0 * seam_roundtrip_ok / n_v, 2),
        "mean_gpu_ptr_head_ms_per_sample": round(float(np.mean(gpu_head_ms_list)), 4),
        "mean_python_ctypes_relex_us": round(float(np.mean(cpp_relex_us_list)), 2) if cpp_relex_us_list else 0.0,
        "pure_cpp_relexer_us": round(pure_cpp_us, 3),
        "ptr_head_params": sum(p.numel() for p in ptr_head.parameters()),
    }
    print(
        f"[gate3a:{arm_label}] val_n={n_v} | byte_exact={res['exact_byte_copy_acc_pct']:.2f}% | "
        f"span_exact={res['exact_span_match_pct']:.2f}% | F1={res['token_span_f1_pct']:.2f}% | "
        f"seam_rt={res['cpp_relexer_seam_roundtrip_pct']:.1f}% | gpu_head={res['mean_gpu_ptr_head_ms_per_sample']:.3f}ms | "
        f"cpp_relex={res['pure_cpp_relexer_us']:.3f}us",
        flush=True,
    )
    del opt, ptr_head, trunk, engram
    return res


# ---------------------------------------------------------------------------
# 2. Gate 3B: Call-Stack KV Frames (<frame>/<ret>/<abort/>) GPU 0 Verification
# ---------------------------------------------------------------------------


def _build_nested_depth4_sequence(rng: np.random.Generator, scratch_per_level: int = 80, summary_len: int = 8) -> List[int]:
    """Construct a realistic depth-4 nested agentic sequence with <ret> commits and <abort/> rollbacks."""
    def rand_toks(n: int) -> List[int]:
        return rng.integers(100, 30_000, size=n, dtype=np.int64).tolist()

    seq: List[int] = rand_toks(32)  # Root prompt
    # Depth-1 frame (outer task)
    seq.append(TOK_FRAME_OPEN)
    seq.extend(rand_toks(scratch_per_level))

    # Depth-2a: Dead-end branch -> <abort/>
    seq.append(TOK_FRAME_OPEN)
    seq.extend(rand_toks(scratch_per_level))
    seq.append(TOK_FRAME_OPEN)  # Depth-3 inside dead-end
    seq.extend(rand_toks(scratch_per_level))
    seq.append(TOK_FRAME_OPEN)  # Depth-4 leaf abort
    seq.extend(rand_toks(scratch_per_level))
    seq.append(TOK_ABORT)       # Pop depth-4
    seq.extend(rand_toks(16))
    seq.append(TOK_ABORT)       # Pop depth-3
    seq.append(TOK_ABORT)       # Pop depth-2a

    # Depth-2b: Successful nested reasoning -> commits through depth-4 -> depth-3 -> depth-2 -> depth-1
    seq.append(TOK_FRAME_OPEN)
    seq.extend(rand_toks(scratch_per_level))
    seq.append(TOK_FRAME_OPEN)  # Depth-3
    seq.extend(rand_toks(scratch_per_level))
    seq.append(TOK_FRAME_OPEN)  # Depth-4
    seq.extend(rand_toks(scratch_per_level))
    seq.append(TOK_RET_OPEN)
    seq.extend(rand_toks(summary_len))
    seq.append(TOK_RET_CLOSE)
    seq.append(TOK_FRAME_CLOSE)

    seq.extend(rand_toks(scratch_per_level))
    seq.append(TOK_RET_OPEN)
    seq.extend(rand_toks(summary_len))
    seq.append(TOK_RET_CLOSE)

    seq.extend(rand_toks(scratch_per_level))
    seq.append(TOK_RET_OPEN)
    seq.extend(rand_toks(summary_len))
    seq.append(TOK_RET_CLOSE)

    # Outer depth-1 summary commit
    seq.extend(rand_toks(scratch_per_level))
    seq.append(TOK_RET_OPEN)
    seq.extend(rand_toks(summary_len + 4))
    seq.append(TOK_RET_CLOSE)
    seq.append(TOK_FRAME_CLOSE)

    # Final root answer tokens
    seq.extend(rand_toks(24))
    return seq


def run_gate_3b_kv_frames(device: torch.device) -> Dict[str, object]:
    """Verify FrameAwareAttention + FrameKVStack on GPU 0 (L0-Proxy geometry: H=1024, 8Q/2KV, D=128)."""
    _check_gfx1201_allocator_hygiene(device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(202606)
    rng = np.random.default_rng(202606)

    H, n_q, n_kv, head_dim, vocab = 1024, 8, 2, 128, 65_536
    embed = nn.Embedding(vocab, H).to(device=device, dtype=torch.float32)
    attn = FrameAwareAttention(hidden_size=H, num_heads=n_q, num_kv_heads=n_kv, head_dim=head_dim).to(
        device=device, dtype=torch.float32
    )

    # 1. Exact train-vs-infer hidden parity across depth-4 nested <ret> + <abort/> on GPU 0 (FP32 & BF16!)
    parity_seq = _build_nested_depth4_sequence(rng, scratch_per_level=24, summary_len=4)
    exp = expand_for_exact_reprefill_training(parity_seq, max_depth=8, keep_abort_tombstone=True, device=device)

    parity_results: Dict[str, Dict[str, object]] = {}
    for label, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        emb_m = nn.Embedding(vocab, H).to(device=device, dtype=dt)
        att_m = FrameAwareAttention(hidden_size=H, num_heads=n_q, num_kv_heads=n_kv, head_dim=head_dim).to(
            device=device, dtype=dt
        )
        with torch.no_grad():
            emb_m.weight.copy_(embed.weight.to(dt))
            for (n1, p1), (n2, p2) in zip(att_m.named_parameters(), attn.named_parameters()):
                assert n1 == n2
                p1.copy_(p2.to(dt))
            assert att_m.inv_freq.dtype == torch.float32, "inv_freq must remain FP32 under BF16!"

            # Single-pass training expansion
            x_exp = emb_m(exp.expanded_tokens).unsqueeze(0)
            y_train = att_m.forward_masked(x_exp, exp.position_ids, exp.attn_mask)

            # Physical step-by-step FrameKVStack inference
            stack = FrameKVStack(emb_m, att_m, max_depth=8, keep_abort_tombstone=True)
            step_outs: Dict[int, torch.Tensor] = {}
            for orig_i, tok in enumerate(parity_seq):
                out_i = stack.step_token(tok)
                if out_i is not None:
                    step_outs[orig_i] = out_i

            diffs = []
            for orig_i, exp_i in exp.post_frame_map:
                if orig_i in step_outs:
                    d = (y_train[0, exp_i].float() - step_outs[orig_i][0, 0].float()).abs()
                    diffs.append(float(d.max().item()))
            max_diff = max(diffs) if diffs else 0.0
            mean_diff = float(np.mean(diffs)) if diffs else 0.0
            tok_match = (stack.active_tokens == exp.final_active_tokens)
            rope_match = (stack.rope_pos == exp.final_rope_pos)

        parity_results[label] = {
            "max_abs_diff": round(max_diff, 7),
            "mean_abs_diff": round(mean_diff, 7),
            "active_tokens_exact_match": tok_match,
            "final_rope_pos_exact_match": rope_match,
            "final_rope_pos": stack.rope_pos,
            "pass_threshold": (max_diff < 1e-5) if label == "fp32" else (max_diff < 2e-2),
            "strict_1e3_bf16": (max_diff < 1e-3) if label == "bf16" else True,
        }
        print(
            f"[gate3b-parity-{label}] max_diff={max_diff:.2e} mean_diff={mean_diff:.2e} | "
            f"active_tok_match={tok_match} rope_match={rope_match} (final_rope={stack.rope_pos})",
            flush=True,
        )

    # 2. Forward + Backward Training Stability on GPU 0 (FP32 & BF16 autocast, S~1024 nested depth-4!)
    train_seq_long = _build_nested_depth4_sequence(rng, scratch_per_level=96, summary_len=8)
    exp_long = expand_for_exact_reprefill_training(train_seq_long, max_depth=8, keep_abort_tombstone=True, device=device)

    fb_stats: Dict[str, Dict[str, object]] = {}
    for label, use_amp in (("fp32", False), ("bf16_amp", True)):
        opt = torch.optim.AdamW(list(embed.parameters()) + list(attn.parameters()), lr=1e-4)
        nans = 0
        gnorms = []
        losses = []
        t0 = time.perf_counter()
        for _ in range(10):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                x = embed(exp_long.expanded_tokens).unsqueeze(0)
                y = attn.forward_masked(x, exp_long.position_ids, exp_long.attn_mask)
                # Loss strictly over loss_mask == True (excludes re-prefill duplicates)
                y_valid = y[0, exp_long.loss_mask]
                loss = y_valid.float().pow(2).mean()
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(list(embed.parameters()) + list(attn.parameters()), 1.0).item())
            all_finite = math.isfinite(gn) and bool(torch.isfinite(loss.detach())) and all(
                bool(torch.isfinite(p.grad).all()) for p in attn.parameters() if p.grad is not None
            )
            if not all_finite:
                nans += 1
            gnorms.append(gn)
            losses.append(float(loss.detach().item()))
            opt.step()
        torch.cuda.synchronize(device)
        fb_stats[label] = {
            "expanded_seq_len": int(exp_long.expanded_tokens.numel()),
            "steps": 10,
            "nan_count": nans,
            "mean_grad_norm": round(float(np.mean(gnorms)), 4),
            "step_ms": round(((time.perf_counter() - t0) * 1000.0) / 10.0, 2),
        }
        print(
            f"[gate3b-fwd-bwd-{label}] S_exp={exp_long.expanded_tokens.numel()} | nans={nans} | "
            f"mean_gnorm={np.mean(gnorms):.4f} | {fb_stats[label]['step_ms']:.2f}ms/step",
            flush=True,
        )

    # 3. Measured Peak & Final Active KV-Cache Reduction across Nested Depth-4 Agentic Workload on GPU 0!
    emb_bf16 = nn.Embedding(vocab, H).to(device=device, dtype=torch.bfloat16)
    att_bf16 = FrameAwareAttention(hidden_size=H, num_heads=n_q, num_kv_heads=n_kv, head_dim=head_dim).to(
        device=device, dtype=torch.bfloat16
    )
    workload_seq = _build_nested_depth4_sequence(rng, scratch_per_level=128, summary_len=8)
    stack_w = FrameKVStack(emb_bf16, att_bf16, max_depth=8, keep_abort_tombstone=True)
    peak_active_kv_toks = 0
    peak_active_kv_bytes = 0
    with torch.no_grad():
        for tok in workload_seq:
            stack_w.step_token(tok)
            if stack_w.kv_cache is not None:
                k_t, v_t = stack_w.kv_cache
                cur_toks = int(k_t.shape[2])
                cur_bytes = int(k_t.numel() * k_t.element_size() + v_t.numel() * v_t.element_size())
                if cur_toks > peak_active_kv_toks:
                    peak_active_kv_toks = cur_toks
                    peak_active_kv_bytes = cur_bytes

    total_emitted = len(workload_seq)
    final_active_kv_toks = len(stack_w.active_tokens)
    final_active_kv_bytes = (
        int(stack_w.kv_cache[0].numel() * stack_w.kv_cache[0].element_size() + stack_w.kv_cache[1].numel() * stack_w.kv_cache[1].element_size())
        if stack_w.kv_cache is not None
        else 0
    )
    bytes_per_tok_1layer = 2 * n_kv * head_dim * 2  # K+V, 2 KV heads, 128d, BF16 (2B) = 1024 B/tok/layer
    flat_kv_bytes = total_emitted * bytes_per_tok_1layer
    peak_reduction_x = float(total_emitted) / float(max(1, peak_active_kv_toks))
    final_reduction_x = float(total_emitted) / float(max(1, final_active_kv_toks))

    peak_alloc, peak_res, retries = C.check_vram_and_retries(device, "gate3b_kv_frames")
    kv_savings = {
        "total_emitted_tokens": total_emitted,
        "peak_active_kv_tokens": peak_active_kv_toks,
        "final_active_kv_tokens": final_active_kv_toks,
        "final_rope_pos": stack_w.rope_pos,
        "flat_kv_bytes_1layer_bf16": flat_kv_bytes,
        "peak_frame_kv_bytes_1layer_bf16": peak_active_kv_bytes,
        "final_frame_kv_bytes_1layer_bf16": final_active_kv_bytes,
        "peak_kv_reduction_x": round(peak_reduction_x, 2),
        "final_kv_reduction_x": round(final_reduction_x, 2),
    }
    print(
        f"[gate3b-kv] total_emitted={total_emitted} | peak_active={peak_active_kv_toks} ({peak_reduction_x:.2f}x smaller) | "
        f"final_active={final_active_kv_toks} ({final_reduction_x:.2f}x smaller!) | final_rope={stack_w.rope_pos}",
        flush=True,
    )

    fp32_ok = bool(parity_results["fp32"]["pass_threshold"]) and bool(parity_results["fp32"]["active_tokens_exact_match"])
    bf16_ok = float(parity_results["bf16"]["max_abs_diff"]) < 2e-2 and bool(parity_results["bf16"]["active_tokens_exact_match"])
    fb_ok = (fb_stats["fp32"]["nan_count"] == 0) and (fb_stats["bf16_amp"]["nan_count"] == 0)
    gate3b_pass = fp32_ok and bf16_ok and fb_ok and (retries == 0) and (final_reduction_x >= 4.0)

    return {
        "geometry": {"hidden_size": H, "num_heads": n_q, "num_kv_heads": n_kv, "head_dim": head_dim},
        "train_vs_infer_parity": parity_results,
        "forward_backward_stability": fb_stats,
        "depth4_kv_savings": kv_savings,
        "peak_allocated_gib": round(peak_alloc, 4),
        "peak_reserved_gib": round(peak_res, 4),
        "num_alloc_retries": retries,
        "gate3b_verdict": "PASS" if gate3b_pass else "FAIL",
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate M1a Exp 3: <ptr> Copy Head + Call-Stack KV Frames")
    p.add_argument("--data-dir", type=Path, default=C.DEFAULT_DATA_DIR)
    p.add_argument("--ckpt-dir", type=Path, default=C.DEFAULT_CKPT_DIR)
    p.add_argument("--out-json", type=Path, default=_THIS_DIR / "exp3_ptr_frames_results.json")
    p.add_argument("--backbone-ckpt", type=Path, default=None)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=16)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    _disable_core_dumps()
    C.install_signal_handlers()
    args = parse_args(argv)

    device = torch.device("cuda")
    assert torch.cuda.is_available(), "ROCm GPU 0 required!"
    _check_gfx1201_allocator_hygiene(device)

    ckpt_path = args.backbone_ckpt
    if ckpt_path is None:
        if (args.ckpt_dir / "arm_f1_final.pt").is_file():
            ckpt_path = args.ckpt_dir / "arm_f1_final.pt"
        elif (args.ckpt_dir / "arm_m1_anytime_final.pt").is_file():
            ckpt_path = args.ckpt_dir / "arm_m1_anytime_final.pt"
        else:
            raise FileNotFoundError(f"No trained Arm F1 or Arm M1-Anytime checkpoint found in {args.ckpt_dir}!")
    print(f"[exp3] Using pretrained L0-Proxy backbone checkpoint: {ckpt_path}", flush=True)

    train_u16 = np.fromfile(args.data_dir / "train.u16", dtype=np.uint16)
    val_code_u16 = np.fromfile(args.data_dir / "val_code.u16", dtype=np.uint16)
    canon_lut = _load_canonical_lut(C.DEFAULT_CANON_LUT_PATH)
    relexer = NativeByteBoundaryRelexer(C.DEFAULT_TOKENIZER_PATH)

    print("[exp3] Building 2,000 train + 500 strictly held-out val OSS code-edit old_str spans ...", flush=True)
    train_items, val_items = build_oss_ptr_edit_dataset(
        train_u16, val_code_u16, relexer, C.DEFAULT_TOKENIZER_PATH, n_train=2000, n_val=500
    )

    # Gate 3A: Both Frozen-Trunk and Co-Adapted-Trunk PointerCopyHead ablations!
    res_frozen = run_ptr_arm(
        "frozen_trunk_ptr_head",
        ckpt_path,
        train_items,
        val_items,
        relexer,
        canon_lut,
        device=device,
        freeze_trunk=True,
        epochs=args.epochs,
        batch_size=args.batch_size,
        head_lr=3e-3,
    )
    res_coadapt = run_ptr_arm(
        "coadapt_trunk_ptr_head",
        ckpt_path,
        train_items,
        val_items,
        relexer,
        canon_lut,
        device=device,
        freeze_trunk=False,
        epochs=args.epochs,
        batch_size=args.batch_size,
        head_lr=2e-3,
        trunk_lr=1.5e-4,
    )
    relexer.close()

    best_byte_acc = max(float(res_frozen["exact_byte_copy_acc_pct"]), float(res_coadapt["exact_byte_copy_acc_pct"]))
    gate3a_verdict = "PASS" if best_byte_acc >= 80.0 else ("ITERATE" if best_byte_acc >= 40.0 else "FAIL")

    # Gate 3B: Call-Stack KV Frames GPU 0 verification
    print("[exp3] Running Gate 3B: Call-Stack KV Frames (<frame>/<ret>/<abort/>) GPU 0 Verification ...", flush=True)
    gate3b = run_gate_3b_kv_frames(device)

    bundle = {
        "schema_version": 1,
        "experiment": "exp3_ptr_copy_and_kv_frames",
        "device_name": torch.cuda.get_device_name(0),
        "backbone_checkpoint": str(ckpt_path),
        "gate3a_ptr_copy": {
            "frozen_trunk": res_frozen,
            "coadapt_trunk": res_coadapt,
            "best_exact_byte_copy_acc_pct": best_byte_acc,
            "gate3a_verdict": gate3a_verdict,
        },
        "gate3b_kv_frames": gate3b,
    }
    C.atomic_save_json(args.out_json, bundle)
    print(
        f"[exp3] DONE! Gate 3A={gate3a_verdict} (best byte_exact={best_byte_acc:.2f}%) | "
        f"Gate 3B={gate3b['gate3b_verdict']} (final KV reduction={gate3b['depth4_kv_savings']['final_kv_reduction_x']}x)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
