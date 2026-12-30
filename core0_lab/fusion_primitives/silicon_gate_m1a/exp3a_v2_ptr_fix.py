# SPDX-License-Identifier: Apache-2.0
"""Gate 3A-v2 Targeted Fix: QK-Normalized PointerCopyHead + Warmup Co-Adaptation on GPU 0.

Diagnoses and fixes the two real-silicon failure modes uncovered by Gate 3A-v1:
  1. Quartic blowup (`train_loss -> 156,430`) when unfreezing trunk: `PointerCopyHead`
     had no RMSNorm on `K_ptr`, `Q_start`, `Q_end`, `U_s`, `U_e`, allowing `compat ~ ||K||^2`
     to diverge when `trunk.final_norm` adapted.
  2. Cold random head shock: starting full-LR trunk co-adaptation without warmup on an
     unseen `<ptr>` token smashed pretrained induction heads before pointer alignment formed.

Tests on the EXACT same 2,000 train / 500 strictly held-out val OSS code-edit `old_str` spans
decoded through our C++17 `ptr_relexer`!
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core0_lab.fusion_primitives.ptr_copy import (
    NativeByteBoundaryRelexer,
    PointerCopyHead,
    PointerSpanPrediction,
)
from core0_lab.fusion_primitives.silicon_gate_m1a import common as C
from core0_lab.fusion_primitives.silicon_gate_m1a.exp3_ptr_frames import (
    _collate_ptr_batch,
    _trunk_final_hidden,
    build_oss_ptr_edit_dataset,
)
from core0_lab.pack_forge.profile_r9700 import (
    _check_gfx1201_allocator_hygiene,
    _disable_core_dumps,
)
from core0_lab.pack_forge.run_gate_e1ab import _load_canonical_lut
from core0_lab.pack_forge.trunk_backbone import RMSNorm


class QKNormPointerCopyHead(PointerCopyHead):
    """PointerCopyHead hardened with FP32-safe RMSNorm on K_ptr, Q_start, Q_end, U_s, U_e.

    Eliminates quartic `compat ~ ||K_ptr||^2` divergence during end-to-end trunk co-adaptation
    while keeping the exact 128d RoPE-free K_ptr + 32d bilinear compat architecture!
    """

    def __init__(
        self,
        hidden_size: int,
        ptr_dim: int = 128,
        compat_dim: int = 32,
        max_span_len: int = 32,
        top_k_starts: int = 16,
    ) -> None:
        super().__init__(
            hidden_size=hidden_size,
            ptr_dim=ptr_dim,
            compat_dim=compat_dim,
            max_span_len=max_span_len,
            top_k_starts=top_k_starts,
        )
        self.k_norm = RMSNorm(ptr_dim)
        self.qs_norm = RMSNorm(ptr_dim)
        self.qe_norm = RMSNorm(ptr_dim)
        self.us_norm = RMSNorm(compat_dim)
        self.ue_norm = RMSNorm(compat_dim)
        # Learnable logit temperature (initialized to 1.0 -> standard 1/sqrt(d) scaling, bounded)
        self.log_temp = nn.Parameter(torch.zeros(1))

    def project_keys(self, h_context: torch.Tensor) -> torch.Tensor:
        return self.k_norm(self.w_k_ptr(h_context))

    def project_queries(self, h_query: torch.Tensor):
        return self.qs_norm(self.w_q_start(h_query)), self.qe_norm(self.w_q_end(h_query))

    def _eff_scale(self) -> float:
        return self.scale * float(torch.exp(self.log_temp.detach().float().clamp(-2.0, 2.5)).item())

    def score_start_and_end(self, k_ptr, h_query, valid_mask=None):
        bsz, seq_len, _ = k_ptr.shape
        q_s, q_e = self.project_queries(h_query)
        k_f = k_ptr.float()
        temp = torch.exp(self.log_temp.float().clamp(-2.0, 2.5))
        s_logits = torch.einsum("bd,btd->bt", q_s.float(), k_f) * (self.scale * temp)
        e_logits = torch.einsum("bd,btd->bt", q_e.float(), k_f) * (self.scale * temp)

        pos = torch.arange(seq_len, device=k_ptr.device, dtype=torch.float32).unsqueeze(0)
        if valid_mask is not None:
            valid_idx = torch.where(valid_mask, pos, torch.zeros_like(pos))
            last_valid = valid_idx.max(dim=1, keepdim=True).values
            dist = (last_valid - pos).clamp(min=0.0)
        else:
            dist = (float(seq_len - 1) - pos).clamp(min=0.0)
        s_logits = s_logits - self.recency_alpha.float().clamp(-2.0, 2.0) * torch.log1p(dist)

        if valid_mask is not None:
            neg_inf = torch.tensor(-1e9, dtype=torch.float32, device=k_ptr.device)
            s_logits = torch.where(valid_mask, s_logits, neg_inf)
            e_logits = torch.where(valid_mask, e_logits, neg_inf)
        return s_logits, e_logits

    def compute_loss(self, k_ptr, h_query, target_start, target_end, valid_mask=None):
        bsz, seq_len, _ = k_ptr.shape
        ts = target_start.to(torch.int64)
        te = target_end.to(torch.int64)
        s_logits, e_logits = self.score_start_and_end(k_ptr, h_query, valid_mask=valid_mask)
        loss_s = F.cross_entropy(s_logits, ts)

        u_s = self.us_norm(self.w_compat_s(k_ptr)).float()
        u_e = self.ue_norm(self.w_compat_e(k_ptr)).float()
        batch_idx = torch.arange(bsz, device=k_ptr.device)
        u_s_gt = u_s[batch_idx, ts.clamp(0, seq_len - 1)]
        compat = torch.einsum("bc,btc->bt", u_s_gt, u_e) * self.compat_scale

        pos = torch.arange(seq_len, device=k_ptr.device).unsqueeze(0)
        span_valid = (pos >= ts.unsqueeze(1)) & (pos < (ts.unsqueeze(1) + self.max_span_len))
        if valid_mask is not None:
            span_valid = span_valid & valid_mask

        in_window = (te >= ts) & (te < ts + self.max_span_len) & (te < seq_len)
        safe_te = torch.where(in_window, te, torch.full_like(te, -100))
        end_logits_cond = torch.where(
            span_valid,
            e_logits + compat,
            torch.tensor(-1e9, dtype=torch.float32, device=k_ptr.device),
        )
        loss_e = F.cross_entropy(end_logits_cond, safe_te, ignore_index=-100) if bool((safe_te != -100).any()) else s_logits.sum() * 0.0
        return 0.5 * (loss_s + loss_e)

    @torch.no_grad()
    def predict_span(self, k_ptr, h_query, valid_mask=None) -> PointerSpanPrediction:
        bsz, seq_len, _ = k_ptr.shape
        s_logits, e_logits = self.score_start_and_end(k_ptr, h_query, valid_mask=valid_mask)
        k_cand = min(self.top_k_starts, seq_len)
        u_s = self.us_norm(self.w_compat_s(k_ptr)).float()
        u_e = self.ue_norm(self.w_compat_e(k_ptr)).float()

        best_start = torch.full((bsz,), -1, dtype=torch.int64, device=k_ptr.device)
        best_end = torch.full((bsz,), -1, dtype=torch.int64, device=k_ptr.device)
        best_score = torch.full((bsz,), float("-inf"), dtype=torch.float32, device=k_ptr.device)

        for b in range(bsz):
            if valid_mask is not None and not bool(valid_mask[b].any().item()):
                continue
            row_s_logp = F.log_softmax(s_logits[b], dim=-1)
            top_logp, top_starts = torch.topk(row_s_logp, k=k_cand, dim=-1)
            for ki in range(k_cand):
                st = int(top_starts[ki].item())
                if valid_mask is not None and not bool(valid_mask[b, st].item()):
                    continue
                hi = min(seq_len, st + self.max_span_len)
                if valid_mask is not None:
                    invalid_rel = (~valid_mask[b, st:hi]).nonzero(as_tuple=False)
                    if invalid_rel.numel() > 0:
                        hi = st + int(invalid_rel[0, 0].item())
                if hi <= st:
                    continue
                compat = torch.mv(u_e[b, st:hi], u_s[b, st]) * self.compat_scale
                end_logp = F.log_softmax(e_logits[b, st:hi] + compat, dim=0)
                joint_logp = top_logp[ki] + end_logp
                loc_val, loc_off = torch.max(joint_logp, dim=0)
                if float(loc_val.item()) > float(best_score[b].item()):
                    best_score[b] = loc_val
                    best_start[b] = st
                    best_end[b] = st + int(loc_off.item())

        return PointerSpanPrediction(start_pos=best_start, end_pos=best_end, score=best_score, start_logits=s_logits)


def eval_ptr(trunk, engram, ptr_head, val_items, relexer, device, batch_size=16, num_loops=2) -> Dict[str, float]:
    trunk.eval()
    ptr_head.eval()
    exact_span = 0
    exact_byte = 0
    seam_ok = 0
    f1_sum = 0.0
    gpu_ms: List[float] = []
    with torch.no_grad():
        for s0 in range(0, len(val_items), batch_size):
            batch = val_items[s0 : s0 + batch_size]
            tok_t, q_pos, valid_mask, ts, te = _collate_ptr_batch(batch, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                h_all = _trunk_final_hidden(trunk, engram, tok_t, num_loops=num_loops)
                b_idx = torch.arange(h_all.shape[0], device=device)
                h_query = h_all[b_idx, q_pos]
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                k_ptr = ptr_head.project_keys(h_all)
                pred = ptr_head.predict_span(k_ptr, h_query, valid_mask=valid_mask)
            torch.cuda.synchronize(device)
            gpu_ms.append(((time.perf_counter() - t0) * 1000.0) / len(batch))
            ps = pred.start_pos.cpu().tolist()
            pe = pred.end_pos.cpu().tolist()
            for i, item in enumerate(batch):
                p_st, p_en = int(ps[i]), int(pe[i])
                gt_st, gt_en = int(item["start_pos"]), int(item["end_pos"])
                ctx_toks = item["tokens"][: int(item["ctx_len"])]  # type: ignore[index]
                gt_bytes = item["gt_bytes"]
                if p_st == gt_st and p_en == gt_en:
                    exact_span += 1
                ov = max(0, min(p_en, gt_en) - max(p_st, gt_st) + 1) if p_st >= 0 else 0
                plen = max(0, p_en - p_st + 1) if p_st >= 0 else 0
                glen = gt_en - gt_st + 1
                if ov > 0 and plen > 0:
                    f1_sum += 2.0 * (ov / plen) * (ov / glen) / ((ov / plen) + (ov / glen))
                if 0 <= p_st <= p_en < len(ctx_toks):
                    prev_e = [ctx_toks[max(0, p_st - 1)]]
                    copied, rew, nids = relexer.copy_context_span(ctx_toks, p_st, p_en, emitted_tokens=prev_e)
                    if copied == gt_bytes:
                        exact_byte += 1
                    if relexer.decode_bytes(prev_e[: len(prev_e) - rew] + nids) == relexer.decode_bytes(prev_e) + copied:
                        seam_ok += 1
    n_v = len(val_items)
    return {
        "exact_byte_copy_acc_pct": round(100.0 * exact_byte / n_v, 2),
        "exact_span_match_pct": round(100.0 * exact_span / n_v, 2),
        "token_span_f1_pct": round(100.0 * f1_sum / n_v, 2),
        "cpp_relexer_seam_roundtrip_pct": round(100.0 * seam_ok / n_v, 2),
        "mean_gpu_ptr_head_ms_per_sample": round(float(np.mean(gpu_ms)), 4),
    }


def main() -> int:
    _disable_core_dumps()
    C.install_signal_handlers()
    device = torch.device("cuda")
    _check_gfx1201_allocator_hygiene(device)

    ckpt_path = C.DEFAULT_CKPT_DIR / "arm_f1_final.pt"
    train_u16 = np.fromfile(C.DEFAULT_DATA_DIR / "train.u16", dtype=np.uint16)
    val_code_u16 = np.fromfile(C.DEFAULT_DATA_DIR / "val_code.u16", dtype=np.uint16)
    canon_lut = _load_canonical_lut(C.DEFAULT_CANON_LUT_PATH)
    relexer = NativeByteBoundaryRelexer(C.DEFAULT_TOKENIZER_PATH)

    train_items, val_items = build_oss_ptr_edit_dataset(
        train_u16, val_code_u16, relexer, C.DEFAULT_TOKENIZER_PATH, n_train=2000, n_val=500
    )

    trunk, engram = C.build_arm_f1_trunk_and_engram(canon_lut, device, grad_ckpt=False, seed=2026)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    trunk.load_state_dict(ck["trunk_state_dict"])
    C.restore_engram_buffers(engram, ck, device)
    engram.eval()

    torch.manual_seed(202607)
    ptr_head = QKNormPointerCopyHead(
        hidden_size=trunk.config.hidden_size, ptr_dim=128, compat_dim=32, max_span_len=32, top_k_starts=16
    ).to(device=device, dtype=torch.float32)

    head_lr = 1.5e-3
    trunk_lr = 1.0e-4
    batch_size = 16
    epochs = 12
    warmup_epochs = 1

    opt = torch.optim.AdamW(
        [
            {"params": list(ptr_head.parameters()), "lr": head_lr, "weight_decay": 0.01},
            {"params": [p for p in trunk.parameters() if p.requires_grad], "lr": trunk_lr, "weight_decay": 0.05},
        ],
        betas=(0.9, 0.95),
        fused=True,
    )

    steps_per_ep = math.ceil(len(train_items) / batch_size)
    total_steps = epochs * steps_per_ep
    warmup_steps = warmup_epochs * steps_per_ep
    rng = np.random.default_rng(202607)

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    step_idx = 0
    nan_count = 0
    epoch_logs = []

    for ep in range(1, epochs + 1):
        perm = rng.permutation(len(train_items))
        trunk.train()
        ptr_head.train()
        ep_loss = 0.0
        n_b = 0
        for s0 in range(0, len(train_items), batch_size):
            step_idx += 1
            if step_idx <= warmup_steps:
                # Stage 1 warmup: ramp head LR linearly, keep trunk LR tiny (0 -> 0.1*trunk_lr)
                frac = step_idx / float(max(1, warmup_steps))
                opt.param_groups[0]["lr"] = head_lr * frac
                opt.param_groups[1]["lr"] = trunk_lr * 0.1 * frac
            else:
                prog = (step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
                mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
                opt.param_groups[0]["lr"] = head_lr * mult
                opt.param_groups[1]["lr"] = trunk_lr * mult

            batch = [train_items[i] for i in perm[s0 : s0 + batch_size]]
            tok_t, q_pos, valid_mask, ts, te = _collate_ptr_batch(batch, device)
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                h_all = _trunk_final_hidden(trunk, engram, tok_t, num_loops=2)
                b_idx = torch.arange(h_all.shape[0], device=device)
                h_query = h_all[b_idx, q_pos]
                k_ptr = ptr_head.project_keys(h_all)
                loss = ptr_head.compute_loss(k_ptr, h_query, ts, te, valid_mask=valid_mask)

            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(list(ptr_head.parameters()) + list(trunk.parameters()), 1.0).item())
            if not math.isfinite(gn) or not bool(torch.isfinite(loss.detach())):
                nan_count += 1
            opt.step()
            ep_loss += float(loss.detach().item())
            n_b += 1

        if ep in (1, 3, 6, 9, epochs):
            ev = eval_ptr(trunk, engram, ptr_head, val_items, relexer, device, batch_size=batch_size)
            rec = {"epoch": ep, "train_loss": round(ep_loss / max(1, n_b), 4), **ev}
            epoch_logs.append(rec)
            print(
                f"[gate3a-v2] ep={ep:2d}/{epochs} train_loss={rec['train_loss']:.4f} | "
                f"val byte_exact={ev['exact_byte_copy_acc_pct']:.2f}% span_exact={ev['exact_span_match_pct']:.2f}% "
                f"F1={ev['token_span_f1_pct']:.2f}% seam_rt={ev['cpp_relexer_seam_roundtrip_pct']:.1f}%",
                flush=True,
            )

    torch.cuda.synchronize(device)
    train_sec = time.perf_counter() - t0
    peak_alloc, peak_res, retries = C.check_vram_and_retries(device, "gate3a_v2")
    pure_cpp_us = relexer.bench_us(val_items[0]["gt_bytes"], iters=2000)  # type: ignore[arg-type]
    relexer.close()

    final_ev = epoch_logs[-1]
    verdict = "PASS" if final_ev["exact_byte_copy_acc_pct"] >= 80.0 else ("ITERATE" if final_ev["exact_byte_copy_acc_pct"] >= 40.0 else "FAIL")
    res = {
        "schema_version": 1,
        "experiment": "gate3a_v2_qknorm_warmup_ptr_copy",
        "device_name": torch.cuda.get_device_name(0),
        "train_examples": len(train_items),
        "val_examples": len(val_items),
        "epochs": epochs,
        "train_elapsed_sec": round(train_sec, 2),
        "nan_count": nan_count,
        "peak_allocated_gib": round(peak_alloc, 4),
        "peak_reserved_gib": round(peak_res, 4),
        "num_alloc_retries": retries,
        "pure_cpp_relexer_us": round(pure_cpp_us, 3),
        "final_val": final_ev,
        "epoch_trajectory": epoch_logs,
        "verdict": verdict,
    }
    C.atomic_save_json(_THIS_DIR / "exp3a_v2_ptr_results.json", res)
    print(f"[gate3a-v2] DONE! Verdict={verdict} | byte_exact={final_ev['exact_byte_copy_acc_pct']:.2f}% | F1={final_ev['token_span_f1_pct']:.2f}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
