# SPDX-License-Identifier: Apache-2.0
"""Experiment 1-v2 Falsification Test: Move Shadow Lexer S_t + Causal Numeric Channel to
Post-Prelude Layer 2 with a 2-Channel Context Gate g_lex(h_t) (`Arm M1-Lex-L2Gated`).

Directly tests the Prelude Purity hypothesis discovered in Gate E1a-v2 + Exp 1:
  - Exp 1 proved that injecting S_t + f_num before Prelude Layer 0 caused +0.4079 nats
    regression by disrupting Prelude (l=0,1) induction-head formation.
  - Here we keep Prelude (l=0,1) 100% pure token embeddings and inject S_t + f_num at
    Post-Prelude Layer 2 (right alongside Arm F1 Tier-1 Engram!) gated by a learned
    2-channel Context Gate g_lex(h_t) = sigmoid(W_g RMSNorm(h_t) + b_g) with zero-init
    output projections (`Step-0 identity == 11.11852` exact!).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core0_lab.fusion_primitives.shadow_lexer_num import Layer0StructuralNumericInjector
from core0_lab.fusion_primitives.silicon_gate_m1a import common as C
from core0_lab.fusion_primitives.silicon_gate_m1a.exp1_lex_num import _eval_lexer_num_loss
from core0_lab.pack_forge.profile_r9700 import (
    _check_gfx1201_allocator_hygiene,
    _disable_core_dumps,
)
from core0_lab.pack_forge.run_gate_e1ab import _load_canonical_lut
from core0_lab.pack_forge.trunk_backbone import Core0LoopedTrunk, RMSNorm, chunked_factorized_ce_loss


class Layer2ContextGatedLexNumInjector(nn.Module):
    """Post-Prelude Layer-2 Context-Gated Shadow Lexer + Numeric Channel Injector.

    Zero-init output projections guarantee exact Step-0 identity while Prelude (l=0,1)
    remains 100% pure token embeddings for clean induction-head formation!
    """

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.base = Layer0StructuralNumericInjector(
            hidden_size=hidden_size,
            field_embed_dim=8,
            num_hidden_dim=64,
            struct_field_dropout=0.0,
        )
        self.gate_norm = RMSNorm(hidden_size)
        self.ctx_gate = nn.Linear(hidden_size, 2, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.ctx_gate.weight, mean=0.0, std=0.02)
            # Start gate gently open (sigmoid(0) = 0.5) while output proj is zero-init -> clean Step-1 grad!
            nn.init.zeros_(self.ctx_gate.bias)

    def forward(self, h_post_prelude: torch.Tensor, struct_ids: torch.Tensor, num_features: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = h_post_prelude.shape
        clamped = struct_ids.to(device=h_post_prelude.device, dtype=torch.int64).clamp(min=0)
        clamped = torch.minimum(clamped, self.base.field_max_vals.view(1, 1, -1))
        shifted = clamped + self.base.field_offsets.view(1, 1, -1)
        e_struct = self.base.struct_embed(shifted).reshape(bsz, seq_len, -1)
        delta_struct = self.base.w_struct_out(e_struct).to(h_post_prelude.dtype)

        h_num = torch.nn.functional.silu(
            self.base.w_num_in(num_features.to(device=h_post_prelude.device, dtype=self.base.w_num_in.weight.dtype))
        )
        delta_num = self.base.w_num_out(h_num).to(h_post_prelude.dtype)

        g = torch.sigmoid(self.ctx_gate(self.gate_norm(h_post_prelude))).to(h_post_prelude.dtype)  # [B, S, 2]
        return h_post_prelude + g[..., 0:1] * delta_struct + g[..., 1:2] * delta_num


class TrunkWithLayer2GatedLexNum(nn.Module):
    """Keeps Prelude (l=0,1) 100% pure; injects Arm F1 Engram + Context-Gated Lex/Num at Layer 2."""

    def __init__(self, trunk: Core0LoopedTrunk, l2_lex: Layer2ContextGatedLexNumInjector) -> None:
        super().__init__()
        self.trunk = trunk
        self.l2_lex = l2_lex

    def forward_hidden(
        self,
        token_ids: torch.Tensor,
        struct_ids: torch.Tensor,
        num_feats: torch.Tensor,
        *,
        num_loops: int = 2,
        e_tier1: Optional[torch.Tensor] = None,
        grad_ckpt: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _, seq_len = token_ids.shape
        x = self.trunk.w_in(self.trunk.embed_tokens(token_ids))
        cos, sin = self.trunk.rope(seq_len, device=x.device, dtype=x.dtype)
        h0 = x
        for p_idx, block in enumerate(self.trunk.prelude):
            x, _ = self.trunk._run_block(block, x, cos, sin, shared_kv=None, use_ckpt=False)
            if p_idx == 0:
                h0 = x

        # Post-Prelude Layer 2: Arm F1 Context-Gated Engram + Context-Gated Lex/Num!
        h_pre_l2 = x
        if e_tier1 is not None and self.trunk.config.tier1_engram_layer == 2:
            e_in = e_tier1 if torch.is_autocast_enabled() else e_tier1.to(self.trunk.tier1_engram_proj.weight.dtype)
            if self.trunk.tier1_engram_ctx_gate is not None and self.trunk.tier1_engram_norm is not None:
                bsz_t, seq_t, _ = h_pre_l2.shape
                n_sub = self.trunk.config.tier1_engram_num_subheads
                sub_dim = self.trunk.config.engram_dim // n_sub
                g = torch.sigmoid(self.trunk.tier1_engram_ctx_gate(self.trunk.tier1_engram_norm(h_pre_l2)))
                e_in = (e_in.view(bsz_t, seq_t, n_sub, sub_dim) * g.to(e_in.dtype).unsqueeze(-1)).view(
                    bsz_t, seq_t, self.trunk.config.engram_dim
                )
            x = x + self.trunk.tier1_engram_proj(e_in).to(x.dtype)

        x = self.l2_lex(x, struct_ids, num_feats)

        e_0 = x
        inj_e0 = self.trunk.w_inj(e_0)
        shared_core_kv: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [
            None for _ in range(self.trunk.config.n_core)
        ]
        state = e_0
        for r in range(num_loops):
            state = self.trunk._loop_inject(state, e_0, inj_e0, use_ckpt=False)
            for c_idx, block in enumerate(self.trunk.core):
                kv_in = shared_core_kv[c_idx] if (self.trunk.config.use_shared_kv and r > 0) else None
                state, kv_out = self.trunk._run_block(block, state, cos, sin, shared_kv=kv_in, use_ckpt=False)
                if r == 0 and self.trunk.config.use_shared_kv:
                    shared_core_kv[c_idx] = kv_out

        for block in self.trunk.coda:
            state, _ = self.trunk._run_block(block, state, cos, sin, shared_kv=None, use_ckpt=False)

        u_out = self.trunk.w_out(self.trunk.final_norm(state))
        return u_out, h0


def main() -> int:
    _disable_core_dumps()
    C.install_signal_handlers()
    device = torch.device("cuda")
    _check_gfx1201_allocator_hygiene(device)

    exp1_prev = json.loads((_THIS_DIR / "exp1_lex_num_results.json").read_text(encoding="utf-8"))
    res_f1 = exp1_prev["arm_f1_ref"]
    arm_f1_wall_sec = float(res_f1["train_elapsed_sec"])

    train_u16, val_prose_seqs, val_code_seqs, rare_mask_np = C.load_cached_e1ab_arrays(
        C.DEFAULT_DATA_DIR, seq_len=1024, eval_seqs_per_domain=256
    )
    rare_mask_gpu = torch.from_numpy(rare_mask_np).to(device=device, dtype=torch.bool)
    class_masks = C.build_token_class_masks(C.DEFAULT_TOKENIZER_PATH, device=device)
    canon_lut = _load_canonical_lut(C.DEFAULT_CANON_LUT_PATH)
    lexer_bridge = C.BatchLexerBridge(C.DEFAULT_TOKENIZER_PATH)

    vp_s, vp_n, _, _ = lexer_bridge.scan_batch(val_prose_seqs[:, :-1].numpy().astype(np.uint16), need_struct_num=True)
    _, _, _, vp_isnum_full = lexer_bridge.scan_batch(val_prose_seqs.numpy().astype(np.uint16), need_struct_num=False, need_is_num_tok=True)
    vc_s, vc_n, _, _ = lexer_bridge.scan_batch(val_code_seqs[:, :-1].numpy().astype(np.uint16), need_struct_num=True)
    _, _, _, vc_isnum_full = lexer_bridge.scan_batch(val_code_seqs.numpy().astype(np.uint16), need_struct_num=False, need_is_num_tok=True)
    assert vp_s is not None and vp_n is not None and vc_s is not None and vc_n is not None
    assert vp_isnum_full is not None and vc_isnum_full is not None

    trunk, engram = C.build_arm_f1_trunk_and_engram(canon_lut, device, grad_ckpt=False, rows_per_head=65_536, seed=2026)
    torch.manual_seed(202608)
    l2_lex = Layer2ContextGatedLexNumInjector(trunk.config.hidden_size).to(device=device, dtype=torch.float32)
    wrapper = TrunkWithLayer2GatedLexNum(trunk, l2_lex)
    train_fwd = torch.compile(wrapper.forward_hidden)

    decay_params, nodecay_params = [], []
    for n, p in list(trunk.named_parameters()) + [(f"l2_lex.{n}", p) for n, p in l2_lex.named_parameters()]:
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in n or "bias" in n:
            nodecay_params.append(p)
        else:
            decay_params.append(p)

    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 0.1}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=6e-4, betas=(0.9, 0.95), eps=1e-8, fused=True,
    )

    batch_size, seq_len, target_tokens = 8, 1024, 20_480_000
    tokens_per_step = batch_size * seq_len
    total_steps = target_tokens // tokens_per_step
    warmup_steps = int(0.05 * total_steps)
    eval_every = total_steps // 8
    qat_start_step = int(0.90 * total_steps)
    stride = seq_len + 1
    num_train_seqs = len(train_u16) // stride
    train_seqs = train_u16[: num_train_seqs * stride].reshape(num_train_seqs, stride)

    resume_path = C.DEFAULT_CKPT_DIR / "arm_m1_lex_l2gated_resume.pt"
    trajectory = []
    step_times_ms: List[float] = []
    lex_cpu_ms: List[float] = []
    nan_count = 0
    train_elapsed_sec = 0.0
    iso_wall_f1_eval = None
    seq_cursor = 0

    ev0 = C.evaluate_heldout_extended(
        trunk, engram, val_prose_seqs, val_code_seqs, rare_mask_gpu, class_masks,
        device=device, num_loops=2, eval_batch_size=8,
        lex_wrapper=wrapper, val_prose_lex=(vp_s, vp_n), val_code_lex=(vc_s, vc_n),
    )
    trajectory.append({"step": 0, "tokens": 0, "train_sec": 0.0, **ev0})
    print(f"[arm_m1_lex_l2gated] step=0/2500 | val={ev0['overall_loss']:.5f}", flush=True)

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)

    for step in range(1, total_steps + 1):
        if step <= warmup_steps:
            lr_mult = step / float(warmup_steps)
        else:
            prog = (step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = 6e-4 * lr_mult
        cur_eng_lr = 1.5e-2 * lr_mult

        if step == qat_start_step:
            engram.enable_int4_ste()
            print(f"[arm_m1_lex_l2gated] Enabled INT4 QAT/STE cooldown at step {step}/{total_steps}", flush=True)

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
        t0 = time.perf_counter()

        tl0 = time.perf_counter()
        s_np, n_np, _, _ = lexer_bridge.scan_batch(batch_np[:, :-1], need_struct_num=True)
        if step > 2:
            lex_cpu_ms.append((time.perf_counter() - tl0) * 1000.0)
        assert s_np is not None and n_np is not None
        s_t = torch.from_numpy(s_np).to(device, non_blocking=True)
        n_t = torch.from_numpy(n_np).to(device, non_blocking=True)

        batch_t = torch.from_numpy(batch_np.astype(np.int64)).to(device, non_blocking=True)
        inp, tgt = batch_t[:, :-1], batch_t[:, 1:]

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            e_t1 = engram(inp, update_bloom=False, out_dtype=torch.bfloat16, validate_bounds=False)
            u_out, _ = train_fwd(inp, s_t, n_t, num_loops=2, e_tier1=e_t1, grad_ckpt=False)
            loss = chunked_factorized_ce_loss(u_out, trunk.embed_tokens.weight, tgt, chunk_size=2048)

        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(list(trunk.parameters()) + list(l2_lex.parameters()), 1.0).item())
        if not math.isfinite(gn) or not bool(torch.isfinite(loss.detach())):
            nan_count += 1
        optimizer.step()
        engram.step_ablation(lr=cur_eng_lr, beta2=0.999, eps=1e-8, grad_clip_norm=1.0)

        torch.cuda.synchronize(device)
        step_ms = (time.perf_counter() - t0) * 1000.0
        if step > 2:
            train_elapsed_sec += step_ms / 1000.0
            step_times_ms.append(step_ms)

        if iso_wall_f1_eval is None and train_elapsed_sec >= arm_f1_wall_sec and step < total_steps:
            ev_w = C.evaluate_heldout_extended(
                trunk, engram, val_prose_seqs, val_code_seqs, rare_mask_gpu, class_masks,
                device=device, num_loops=2, eval_batch_size=8,
                lex_wrapper=wrapper, val_prose_lex=(vp_s, vp_n), val_code_lex=(vc_s, vc_n),
            )
            iso_wall_f1_eval = {"step": step, "tokens": step * tokens_per_step, "train_sec": round(train_elapsed_sec, 2), **ev_w}

        if step % eval_every == 0 or step == total_steps:
            ev = C.evaluate_heldout_extended(
                trunk, engram, val_prose_seqs, val_code_seqs, rare_mask_gpu, class_masks,
                device=device, num_loops=2, eval_batch_size=8,
                lex_wrapper=wrapper, val_prose_lex=(vp_s, vp_n), val_code_lex=(vc_s, vc_n),
            )
            rec = {"step": step, "tokens": step * tokens_per_step, "train_sec": round(train_elapsed_sec, 2), **ev}
            trajectory.append(rec)
            avg_ms = sum(step_times_ms[-50:]) / max(1, len(step_times_ms[-50:]))
            print(
                f"[arm_m1_lex_l2gated] step={step:4d}/2500 ({train_elapsed_sec:6.1f}s, {avg_ms:5.1f}ms) | "
                f"val={ev['overall_loss']:.4f} (ppl={ev['overall_ppl']:.2f}) | prose={ev['prose_loss']:.4f} "
                f"code={ev['code_loss']:.4f} dig={ev['numeric_digit_loss']:.4f} brack={ev['code_bracket_delim_loss']:.4f}",
                flush=True,
            )

        if C.STOP_REQUESTED:
            C.atomic_save_torch(resume_path, {"step": step, "trajectory": trajectory})
            return 0

    peak_alloc, peak_res, retries = C.check_vram_and_retries(device, "arm_m1_lex_l2gated")
    lex_num_eval = _eval_lexer_num_loss(
        trunk, engram, val_prose_seqs, val_code_seqs, vp_isnum_full, vc_isnum_full,
        device=device, num_loops=2, eval_batch_size=8,
        lex_wrapper=wrapper, val_prose_lex=(vp_s, vp_n), val_code_lex=(vc_s, vc_n),
    )

    final_ev = trajectory[-1]
    if iso_wall_f1_eval is None:
        iso_wall_f1_eval = dict(final_ev)
    f1_fin = res_f1["iso_token_final"]
    d_ov = round(float(final_ev["overall_loss"]) - float(f1_fin["overall_loss"]), 5)
    d_pr = round(float(final_ev["prose_loss"]) - float(f1_fin["prose_loss"]), 5)
    d_co = round(float(final_ev["code_loss"]) - float(f1_fin["code_loss"]), 5)
    d_dg = round(float(final_ev["numeric_digit_loss"]) - float(f1_fin["numeric_digit_loss"]), 5)
    d_ln = round(float(lex_num_eval["lexer_num_overall_loss"]) - float(res_f1["lexer_num_eval"]["lexer_num_overall_loss"]), 5)
    d_br = round(float(final_ev["code_bracket_delim_loss"]) - float(f1_fin["code_bracket_delim_loss"]), 5)
    d_wf1 = round(float(iso_wall_f1_eval["overall_loss"]) - float(f1_fin["overall_loss"]), 5)
    mean_ms = sum(step_times_ms) / max(1, len(step_times_ms))
    ovh = round(((mean_ms - float(res_f1["mean_step_ms"])) / float(res_f1["mean_step_ms"])) * 100.0, 3)

    verdict = "PASS" if (d_ov <= -0.005 and d_wf1 <= 0.0) else ("TRADE-OFF" if (d_ov <= 0.005 and (d_dg <= -0.01 or d_br <= -0.01 or d_co <= -0.01)) else "FAIL")

    out = {
        "schema_version": 1,
        "experiment": "exp1_v2_layer2_context_gated_lex_num",
        "device_name": torch.cuda.get_device_name(0),
        "train_elapsed_sec": round(train_elapsed_sec, 2),
        "mean_step_ms": round(mean_ms, 3),
        "mean_lexer_cpu_ms": round(sum(lex_cpu_ms) / max(1, len(lex_cpu_ms)), 3),
        "tokens_per_sec": round(tokens_per_step / (mean_ms / 1000.0), 1),
        "peak_allocated_gib": round(peak_alloc, 4),
        "peak_reserved_gib": round(peak_res, 4),
        "num_alloc_retries": retries,
        "nan_count": nan_count,
        "iso_token_final": final_ev,
        "lexer_num_eval": lex_num_eval,
        "iso_wall_arm_f1": iso_wall_f1_eval,
        "deltas_l2gated_minus_f1": {
            "iso_token_overall": d_ov,
            "iso_token_prose": d_pr,
            "iso_token_code": d_co,
            "numeric_digit_loss": d_dg,
            "lexer_num_overall_loss": d_ln,
            "code_bracket_delim_loss": d_br,
            "iso_wall_vs_arm_f1": d_wf1,
            "step_overhead_vs_f1_pct": ovh,
        },
        "trajectory": trajectory,
        "verdict": verdict,
    }
    C.atomic_save_json(_THIS_DIR / "exp1_v2_lex_l2gated_results.json", out)
    print(
        f"[exp1-v2] DONE! Verdict={verdict} | Δoverall={d_ov:+.5f} (wall_f1={d_wf1:+.5f}) | "
        f"Δprose={d_pr:+.5f} Δcode={d_co:+.5f} Δdig={d_dg:+.5f} Δlexnum={d_ln:+.5f} Δbrack={d_br:+.5f} | ovh={ovh:+.2f}%",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
