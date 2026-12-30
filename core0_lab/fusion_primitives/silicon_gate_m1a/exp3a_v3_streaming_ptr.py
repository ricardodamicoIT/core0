# SPDX-License-Identifier: Apache-2.0
"""Gate 3A-v3 Falsification Test: Streaming Zero-Memorization OSS Spans (24,000 fresh spans, 1 epoch).

Directly tests whether `QKNormPointerCopyHead` (`128d` RoPE-free K_ptr) learns high-accuracy
exact byte-for-byte `<ptr>` code-edit copy on strictly held-out `val_code.u16` files when
trained on streaming non-repeating OSS spans (1,500 steps x B=16 = 24,000 unique spans,
identical compute budget to 2,000 x 12 epochs, ZERO memorization possible!).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core0_lab.fusion_primitives.ptr_copy import NativeByteBoundaryRelexer
from core0_lab.fusion_primitives.silicon_gate_m1a import common as C
from core0_lab.fusion_primitives.silicon_gate_m1a.exp3_ptr_frames import (
    _collate_ptr_batch,
    _trunk_final_hidden,
    build_oss_ptr_edit_dataset,
)
from core0_lab.fusion_primitives.silicon_gate_m1a.exp3a_v2_ptr_fix import (
    QKNormPointerCopyHead,
    eval_ptr,
)
from core0_lab.pack_forge.profile_r9700 import (
    _check_gfx1201_allocator_hygiene,
    _disable_core_dumps,
)
from core0_lab.pack_forge.run_gate_e1ab import _load_canonical_lut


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

    print("[gate3a-v3] Extracting 24,000 unique streaming train spans + 500 held-out val spans ...", flush=True)
    train_items, val_items = build_oss_ptr_edit_dataset(
        train_u16, val_code_u16, relexer, C.DEFAULT_TOKENIZER_PATH, n_train=24000, n_val=500, seed=202609
    )

    trunk, engram = C.build_arm_f1_trunk_and_engram(canon_lut, device, grad_ckpt=False, seed=2026)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    trunk.load_state_dict(ck["trunk_state_dict"])
    C.restore_engram_buffers(engram, ck, device)
    engram.eval()

    torch.manual_seed(202609)
    ptr_head = QKNormPointerCopyHead(
        hidden_size=trunk.config.hidden_size, ptr_dim=128, compat_dim=32, max_span_len=32, top_k_starts=16
    ).to(device=device, dtype=torch.float32)

    head_lr = 2.0e-3
    trunk_lr = 2.0e-4
    batch_size = 16
    total_steps = len(train_items) // batch_size  # 1,500 streaming non-repeating steps!
    warmup_steps = 100

    opt = torch.optim.AdamW(
        [
            {"params": list(ptr_head.parameters()), "lr": head_lr, "weight_decay": 0.01},
            {"params": [p for p in trunk.parameters() if p.requires_grad], "lr": trunk_lr, "weight_decay": 0.05},
        ],
        betas=(0.9, 0.95),
        fused=True,
    )

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    nan_count = 0
    step_logs = []
    running_loss = 0.0
    running_n = 0

    for step in range(1, total_steps + 1):
        trunk.train()
        ptr_head.train()
        if step <= warmup_steps:
            frac = step / float(warmup_steps)
            opt.param_groups[0]["lr"] = head_lr * frac
            opt.param_groups[1]["lr"] = trunk_lr * 0.2 * frac
        else:
            prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt.param_groups[0]["lr"] = head_lr * mult
            opt.param_groups[1]["lr"] = trunk_lr * mult

        s0 = (step - 1) * batch_size
        batch = train_items[s0 : s0 + batch_size]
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
        running_loss += float(loss.detach().item())
        running_n += 1

        if step in (300, 600, 900, 1200, total_steps):
            ev = eval_ptr(trunk, engram, ptr_head, val_items, relexer, device, batch_size=batch_size)
            rec = {
                "step": step,
                "unique_spans_seen": step * batch_size,
                "train_loss": round(running_loss / max(1, running_n), 4),
                **ev,
            }
            step_logs.append(rec)
            running_loss, running_n = 0.0, 0
            print(
                f"[gate3a-v3] step={step:4d}/{total_steps} ({step*batch_size:5d} unique spans) "
                f"train_loss={rec['train_loss']:.4f} | val byte_exact={ev['exact_byte_copy_acc_pct']:.2f}% "
                f"span_exact={ev['exact_span_match_pct']:.2f}% F1={ev['token_span_f1_pct']:.2f}% "
                f"seam_rt={ev['cpp_relexer_seam_roundtrip_pct']:.1f}%",
                flush=True,
            )

    torch.cuda.synchronize(device)
    train_sec = time.perf_counter() - t0
    peak_alloc, peak_res, retries = C.check_vram_and_retries(device, "gate3a_v3")
    pure_cpp_us = relexer.bench_us(val_items[0]["gt_bytes"], iters=2000)  # type: ignore[arg-type]
    relexer.close()

    final_ev = step_logs[-1]
    verdict = "PASS" if final_ev["exact_byte_copy_acc_pct"] >= 80.0 else ("ITERATE" if final_ev["exact_byte_copy_acc_pct"] >= 40.0 else "FAIL")
    res = {
        "schema_version": 1,
        "experiment": "gate3a_v3_streaming_qknorm_ptr_copy",
        "device_name": torch.cuda.get_device_name(0),
        "unique_train_spans": len(train_items),
        "val_examples": len(val_items),
        "total_steps": total_steps,
        "train_elapsed_sec": round(train_sec, 2),
        "nan_count": nan_count,
        "peak_allocated_gib": round(peak_alloc, 4),
        "peak_reserved_gib": round(peak_res, 4),
        "num_alloc_retries": retries,
        "pure_cpp_relexer_us": round(pure_cpp_us, 3),
        "final_val": final_ev,
        "trajectory": step_logs,
        "verdict": verdict,
    }
    C.atomic_save_json(_THIS_DIR / "exp3a_v3_streaming_ptr_results.json", res)
    print(
        f"[gate3a-v3] DONE! Verdict={verdict} | byte_exact={final_ev['exact_byte_copy_acc_pct']:.2f}% "
        f"| span_exact={final_ev['exact_span_match_pct']:.2f}% | F1={final_ev['token_span_f1_pct']:.2f}%",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
