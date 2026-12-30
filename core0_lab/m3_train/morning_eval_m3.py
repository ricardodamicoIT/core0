# SPDX-License-Identifier: Apache-2.0
"""Core 0 Stage C3 (M3) 08:00 EST Morning Scorecard & Live Chat Tasting Evaluator.

Dual-Audit Hardened Evaluator:
  1. Loads ``checkpoint_dir/latest/`` (or any validated ``--snapshot <tag>``) on GPU or CPU,
     reconstructing BOTH Standalone Trunk + Arm F3 Tier-1 Engram AND (for Phase-2
     checkpoints) full starter sidecars, Tier-2 Engrams, ``CausalTurnCastRouter``, and
     ``StaticMultiPackBusDispatcher``!
  2. Evaluates immutable ``/srv/ai/core0_m3_shards/dev_locked/`` across all 4 pillars
     (``prose``, ``programming``, ``stem``, ``universal_core``) + rare/entity tokens +
     ``<c>``-masked tokens with exact **token-weighted** ``overall_nll`` (plus explicit
     ``macro_pillar_nll``). In Phase 2, reports BOTH standalone unplugged-trunk NLL AND
     full Live-CAST Phase-2 NLL + CAST abstention rate + ``tau_p``!
  3. Runs deterministic greedy (T=0.0) + seeded low-temperature (T=0.4, fixed inclusive
     nucleus ``top_p=0.9`` with ``stable=True`` sort and NaN-logit guard) live text
     tasting across 5 fixed non-vault prompts (with supervised post-``</c>`` ``c_arith``)
     decoded with ``core0_lab/tokenizer_64k/core0_64k_tokenizer.json``.
  4. Selects strictly earlier baseline receipt (``step < current_step``) so rollback
     re-evaluations never diff against future runs, computes full metric & telemetry diffs,
     atomically writes ``<ckpt-root>/eval_receipts/<tag>.json``, and updates/appends
     ``<ckpt-root>/daily_scorecard.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    _PARENT_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
    if _PARENT_DIR not in sys.path:
        sys.path.insert(0, _PARENT_DIR)

from core0_lab.fusion_primitives.bus_tokens import TOK_BOS, TOK_EOS, TOK_IM_END, TOK_USER
from core0_lab.pack_forge.engram_multihead import MultiHeadEngramTable
from core0_lab.pack_forge.trunk_backbone import Core0LoopedTrunk, TrunkConfig
from core0_lab.tandem_wsd.bus_v31 import (
    BusV31SidecarWrapper,
    CausalTurnCastRouter,
    StaticMultiPackBusDispatcher,
    build_bos_and_system_header_mask,
    forward_trunk_with_cast_bus,
)
from core0_lab.tandem_wsd.wsd_trainer import _restore_engram_state, load_atomic_checkpoint

from core0_lab.m3_train.arm_f3_bloom import build_arm_f3_tier1_engram_from_bloom
from core0_lab.m3_train.run_core0_500m_m3 import (
    M3Preset,
    STARTER_DOMAINS,
    build_phase2_components,
    get_m3_preset,
)
from core0_lab.m3_train.shard_loader import (
    DevLockedLoader,
    PRIMARY_PILLARS,
    _label_intact_document_turns,
    _rezero_window_turn_ids,
)
from core0_lab.m3_train.snapshot_manager import validate_tag

DEFAULT_CKPT_ROOT = Path("/srv/ai/core0_m3_checkpoints")
DEFAULT_SHARD_DIR = Path("/srv/ai/core0_m3_shards")
DEFAULT_TOKENIZER = (
    Path(__file__).resolve().parent.parent / "tokenizer_64k" / "core0_64k_tokenizer.json"
)

# 5 Fixed Non-Vault Live Tasting Prompts (0% overlap with any Sealed-Vault benchmark!)
# Carbon B P1-9 fix: c_arith ends right after `</c>` (supervised post-coprocessor continuation!)
TASTING_PROMPTS: Tuple[Tuple[str, str], ...] = (
    (
        "en_prose",
        "Write a short, vivid paragraph describing a quiet autumn train station at dusk.\n",
    ),
    (
        "python_fn",
        "Write a clean Python function `merge_intervals(intervals)` that merges overlapping closed integer intervals:\n```python\ndef merge_intervals(intervals):\n",
    ),
    (
        "c_arith",
        "<|im_start|><|user|>Compute 37 * 24 + 19 using a <c> block and state the final answer.<|im_end|>"
        "<|im_start|><|assistant|><think>Let me verify with <c>37*24+19=>907</c>.",
    ),
    (
        "tech_explain",
        "Explain in three concise sentences why hash-table load factor affects lookup latency.\n",
    ),
    (
        "multi_turn_chat",
        "<|im_start|><|user|>Hi! I'm organizing a weekend camping checklist.<|im_end|>"
        "<|im_start|><|assistant|>Great! What climate or season are you camping in?<|im_end|>"
        "<|im_start|><|user|>Cool autumn nights around 40F. Give me 3 essentials.<|im_end|>"
        "<|im_start|><|assistant|>",
    ),
)


@dataclass
class Phase2EvalBundle:
    starter_sidecars: Dict[str, BusV31SidecarWrapper]
    starter_engrams: Dict[str, MultiHeadEngramTable]
    cast_router: CausalTurnCastRouter
    dispatcher: StaticMultiPackBusDispatcher


def _safe_ppl(nll: Optional[float]) -> Optional[float]:
    if nll is None or not math.isfinite(nll):
        return None
    return round(float(math.exp(min(float(nll), 20.0))), 4)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def load_model_from_m3_checkpoint(
    ckpt_dir: Path,
    device: torch.device,
) -> Tuple[Core0LoopedTrunk, Optional[MultiHeadEngramTable], Optional[Phase2EvalBundle], Dict[str, Any]]:
    """Reconstruct ``Core0LoopedTrunk`` + ``Arm F3`` Tier-1 Engram + optional Phase-2 CAST bundle."""
    state_path = Path(ckpt_dir) / "trainer_state.pt"
    if not state_path.is_file():
        raise FileNotFoundError(f"Checkpoint trainer_state.pt not found in {ckpt_dir}")

    ck = load_atomic_checkpoint(state_path, map_location="cpu")
    meta_path = Path(ckpt_dir) / "metadata.json"
    meta_json = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    m3_meta = ck.get("m3_meta", {})

    tcfg_dict = m3_meta.get("trunk_config") or meta_json.get("trunk_config")
    if not isinstance(tcfg_dict, dict):
        raise ValueError(f"Checkpoint {ckpt_dir} missing trunk_config metadata")
    tcfg = TrunkConfig(**tcfg_dict)
    tcfg.grad_ckpt = False
    trunk = Core0LoopedTrunk(tcfg).to(device)
    trunk.load_state_dict({k: v.to(device) for k, v in ck["trunk_state_dict"].items()})
    trunk.eval()

    tier1_engram: Optional[MultiHeadEngramTable] = None
    if ck.get("tier1_engram") is not None:
        e_cfg = m3_meta.get("tier1_engram_config") or meta_json.get("tier1_engram_config") or {}
        bloom_specs = (m3_meta.get("bloom_info") or meta_json.get("bloom_info") or {}).get("bloom_specs")
        tier1_engram, _ = build_arm_f3_tier1_engram_from_bloom(
            vocab_size=int(e_cfg.get("vocab_size", tcfg.vocab_size)),
            rows_per_head=int(e_cfg.get("rows_per_head", 262_144)),
            canon_lut=None,
            bloom_bin_path=None,
            bloom_specs=bloom_specs,
            damped_rms_c=float(e_cfg.get("damped_rms_c", 1.0)),
        )
        tier1_engram = tier1_engram.to(device)
        _restore_engram_state(tier1_engram, ck["tier1_engram"], device)
        tier1_engram.eval()

    # Carbon B P0-4 & Ergo P1-7: reconstruct Phase-2 starter sidecars, Tier-2 Engrams & CAST router!
    phase2_bundle: Optional[Phase2EvalBundle] = None
    saved_sidecars = ck.get("sidecars") or {}
    saved_cast = ck.get("cast_router")
    if saved_sidecars and saved_cast is not None:
        preset_dict = m3_meta.get("preset") or meta_json.get("preset") or {}
        if isinstance(preset_dict, dict) and preset_dict:
            preset_obj = M3Preset(**preset_dict)
        else:
            preset_obj = get_m3_preset("core0_500m" if tcfg.hidden_size >= 2048 else "tiny_cpu_test")
        kb_blend = float(m3_meta.get("kb_override_blend", meta_json.get("kb_override_blend", 0.95)))
        canon_lut = tier1_engram.canon_lut.detach().cpu() if tier1_engram is not None else None
        (
            starter_sidecars,
            starter_engrams,
            _eph_slots,
            _eph_engs,
            _eph_sched,
            cast_router,
            dispatcher,
        ) = build_phase2_components(
            preset_obj,
            trunk,
            device=device,
            canon_lut=canon_lut,
            kb_override_blend=kb_blend,
        )
        for s_name, sc in starter_sidecars.items():
            if s_name in saved_sidecars:
                sc.load_state_dict({k: v.to(device) for k, v in saved_sidecars[s_name].items()})
            sc.eval()
        saved_t2 = ck.get("tier2_engrams") or {}
        for s_name, eng in starter_engrams.items():
            if s_name in saved_t2:
                _restore_engram_state(eng, saved_t2[s_name], device)
            eng.eval()
        cast_router.load_state_dict({k: v.to(device) for k, v in saved_cast.items()})
        cast_router.eval()
        dispatcher.eval()
        phase2_bundle = Phase2EvalBundle(
            starter_sidecars=starter_sidecars,
            starter_engrams=starter_engrams,
            cast_router=cast_router,
            dispatcher=dispatcher,
        )

    merged_meta = {
        "step": int(ck.get("global_step", meta_json.get("step", 0))),
        "total_tokens": int(ck.get("total_tokens", meta_json.get("total_tokens", 0))),
        "phase_mode": str(m3_meta.get("phase_mode", meta_json.get("phase_mode", "phase1"))),
        "has_phase2_eval": bool(phase2_bundle is not None),
        "world_size": int(ck.get("world_size", meta_json.get("world_size", 1))),
        "run_telemetry": m3_meta.get("run_telemetry", meta_json.get("run_telemetry", {})),
        "preset": m3_meta.get("preset", meta_json.get("preset", {})),
        "saved_at_utc": meta_json.get("saved_at_utc"),
    }
    return trunk, tier1_engram, phase2_bundle, merged_meta


@torch.no_grad()
def _score_hidden_chunks(
    u_out: torch.Tensor,
    y: torch.Tensor,
    embed_weight: torch.Tensor,
    *,
    chunk_ce_size: int = 512,
    rare_mask_t: Optional[torch.Tensor] = None,
) -> Tuple[float, int, float, int]:
    u_flat = u_out.reshape(-1, u_out.shape[-1])
    y_flat = y.reshape(-1)
    nll_sum = 0.0
    tok_cnt = 0
    rare_sum = 0.0
    rare_cnt = 0
    for s0 in range(0, u_flat.shape[0], chunk_ce_size):
        s1 = min(s0 + chunk_ce_size, u_flat.shape[0])
        u_c = u_flat[s0:s1]
        y_c = y_flat[s0:s1]
        valid = y_c != -100
        if not bool(valid.any().item()):
            continue
        logits = F.linear(u_c.float(), embed_weight.float())
        tok_loss = F.cross_entropy(logits, y_c, ignore_index=-100, reduction="none")
        nll_sum += float(tok_loss[valid].sum().item())
        tok_cnt += int(valid.sum().item())
        if rare_mask_t is not None:
            safe_y = torch.where(valid, y_c, torch.zeros_like(y_c))
            is_rare = valid & rare_mask_t[safe_y]
            if bool(is_rare.any().item()):
                rare_sum += float(tok_loss[is_rare].sum().item())
                rare_cnt += int(is_rare.sum().item())
    return nll_sum, tok_cnt, rare_sum, rare_cnt


@torch.no_grad()
def evaluate_dev_locked(
    trunk: Core0LoopedTrunk,
    tier1_engram: Optional[MultiHeadEngramTable],
    dev_loader: DevLockedLoader,
    *,
    phase2_bundle: Optional[Phase2EvalBundle] = None,
    device: torch.device,
    seq_len: int = 1024,
    batch_size: int = 4,
    max_tokens_per_pillar: int = 262_144,
    num_loops: int = 2,
    use_amp_bf16: bool = True,
    chunk_ce_size: int = 512,
) -> Dict[str, Any]:
    """Evaluate all 4 pillars + rare/entity + <c>-masked (standalone AND Phase-2 Live-CAST)."""
    amp_on = bool(use_amp_bf16) and (device.type == "cuda")
    rare_mask_np, rare_source = dev_loader.load_rare_entity_mask()
    rare_mask_t = torch.from_numpy(rare_mask_np).to(device=device, dtype=torch.bool)

    pillar_metrics: Dict[str, Dict[str, Any]] = {}
    p2_pillar_metrics: Dict[str, Dict[str, Any]] = {}
    total_nll_sum = 0.0
    total_tok_count = 0
    rare_nll_sum = 0.0
    rare_tok_count = 0

    p2_total_nll_sum = 0.0
    p2_total_tok_count = 0
    p2_cast_non_bos = 0
    p2_cast_abstain = 0

    starter_engram_list = (
        [phase2_bundle.starter_engrams.get(k) for k in STARTER_DOMAINS]
        if phase2_bundle is not None
        else None
    )

    for pillar in dev_loader.available_pillars():
        p_nll_sum = 0.0
        p_tok_count = 0
        p2_nll_sum = 0.0
        p2_tok_count = 0

        for x_cpu, y_cpu, t_cpu, u_cpu in dev_loader.iter_pillar_windows(
            pillar,
            seq_len=seq_len,
            batch_size=batch_size,
            max_tokens=max_tokens_per_pillar,
        ):
            x = x_cpu.to(device)
            y = y_cpu.to(device)
            e_t1 = (
                tier1_engram(x, update_bloom=False, validate_bounds=False)
                if tier1_engram is not None
                else None
            )
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                u_out, _ = trunk.forward_hidden(
                    x, num_loops=num_loops, sidecar=None, e_tier1=e_t1, grad_ckpt=False
                )
            s_nll, s_cnt, r_nll, r_cnt = _score_hidden_chunks(
                u_out, y, trunk.embed_tokens.weight, chunk_ce_size=chunk_ce_size, rare_mask_t=rare_mask_t
            )
            p_nll_sum += s_nll
            p_tok_count += s_cnt
            total_nll_sum += s_nll
            total_tok_count += s_cnt
            rare_nll_sum += r_nll
            rare_tok_count += r_cnt

            if phase2_bundle is not None:
                turn_ids = t_cpu.to(device)
                is_user = u_cpu.to(device)
                bos_mask = build_bos_and_system_header_mask(x)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                    u_p2, _, pack_w = forward_trunk_with_cast_bus(
                        trunk,
                        x,
                        num_loops=num_loops,
                        e_tier1=e_t1,
                        cast_router=phase2_bundle.cast_router,
                        dispatcher=phase2_bundle.dispatcher,
                        engram_t2_tables=starter_engram_list,
                        kb_ref_active=False,
                        update_t2_bloom=False,
                        record_t2_bloom_for_ddp=False,
                        turn_ids=turn_ids,
                        is_user_prompt=is_user,
                        bos_or_sys_mask=bos_mask,
                        turn_jitter=None,
                        grad_ckpt=False,
                    )
                c_nll, c_cnt, _, _ = _score_hidden_chunks(
                    u_p2, y, trunk.embed_tokens.weight, chunk_ce_size=chunk_ce_size, rare_mask_t=None
                )
                p2_nll_sum += c_nll
                p2_tok_count += c_cnt
                p2_total_nll_sum += c_nll
                p2_total_tok_count += c_cnt
                if pack_w is not None:
                    non_bos = ~bos_mask
                    p2_cast_non_bos += int(non_bos.sum().item())
                    p2_cast_abstain += int(((pack_w.sum(dim=-1) <= 0.0) & non_bos).sum().item())

        p_nll = (p_nll_sum / p_tok_count) if p_tok_count > 0 else None
        pillar_metrics[pillar] = {
            "nll": round(p_nll, 6) if p_nll is not None else None,
            "ppl": _safe_ppl(p_nll),
            "scored_tokens": p_tok_count,
        }
        if phase2_bundle is not None:
            p2_nll = (p2_nll_sum / p2_tok_count) if p2_tok_count > 0 else None
            p2_pillar_metrics[pillar] = {
                "nll": round(p2_nll, 6) if p2_nll is not None else None,
                "ppl": _safe_ppl(p2_nll),
                "scored_tokens": p2_tok_count,
            }

    # Evaluate <c>-masked suite
    c_toks, c_mask, c_source = dev_loader.load_c_masked_stream(max_tokens=max_tokens_per_pillar)
    c_nll_sum = 0.0
    c_scored_toks = 0
    c_masked_toks = 0
    n_c = int(c_toks.size)
    if n_c >= seq_len + 1:
        vocab_sz = trunk.config.vocab_size
        c_i64 = c_toks.astype(np.int64)
        if vocab_sz < 65_536:
            c_i64 = np.where(c_i64 < vocab_sz, c_i64, c_i64 % vocab_sz)
        n_win = (n_c - 1) // seq_len
        for w0 in range(0, n_win, batch_size):
            w1 = min(w0 + batch_size, n_win)
            xs = np.empty((w1 - w0, seq_len), dtype=np.int64)
            ys = np.empty((w1 - w0, seq_len), dtype=np.int64)
            for i, wi in enumerate(range(w0, w1)):
                s = wi * seq_len
                xs[i] = c_i64[s : s + seq_len]
                y_raw = c_i64[s + 1 : s + seq_len + 1]
                m_row = c_mask[s + 1 : s + seq_len + 1]
                c_masked_toks += int((m_row == 0).sum())
                ys[i] = np.where(m_row > 0, y_raw, -100)
            x = torch.from_numpy(xs).to(device)
            y = torch.from_numpy(ys).to(device)
            e_t1 = (
                tier1_engram(x, update_bloom=False, validate_bounds=False)
                if tier1_engram is not None
                else None
            )
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                u_out, _ = trunk.forward_hidden(
                    x, num_loops=num_loops, sidecar=None, e_tier1=e_t1, grad_ckpt=False
                )
            cn, cc, _, _ = _score_hidden_chunks(
                u_out, y, trunk.embed_tokens.weight, chunk_ce_size=chunk_ce_size
            )
            c_nll_sum += cn
            c_scored_toks += cc

    # Exact token-weighted overall NLL + explicit macro pillar NLL (Ergo P2 & Carbon B P2-11)
    overall_nll = (total_nll_sum / total_tok_count) if total_tok_count > 0 else None
    raw_pillar_nlls = [v["nll"] for v in pillar_metrics.values() if v["nll"] is not None]
    macro_nll = (sum(raw_pillar_nlls) / len(raw_pillar_nlls)) if raw_pillar_nlls else None
    rare_nll = (rare_nll_sum / rare_tok_count) if rare_tok_count > 0 else None
    c_nll = (c_nll_sum / c_scored_toks) if c_scored_toks > 0 else None

    out: Dict[str, Any] = {
        "eval_scope": "standalone_trunk_plus_tier1" if phase2_bundle is None else "standalone_and_phase2_live_cast",
        "overall_nll": round(overall_nll, 6) if overall_nll is not None else None,
        "overall_ppl": _safe_ppl(overall_nll),
        "total_scored_tokens": total_tok_count,
        "macro_pillar_nll": round(macro_nll, 6) if macro_nll is not None else None,
        "macro_pillar_ppl": _safe_ppl(macro_nll),
        "pillars": pillar_metrics,
        "rare_entity": {
            "nll": round(rare_nll, 6) if rare_nll is not None else None,
            "ppl": _safe_ppl(rare_nll),
            "scored_tokens": rare_tok_count,
            "mask_source": rare_source,
        },
        "c_masked": {
            "nll": round(c_nll, 6) if c_nll is not None else None,
            "ppl": _safe_ppl(c_nll),
            "scored_tokens": c_scored_toks,
            "masked_tokens": c_masked_toks,
            "source": c_source,
        },
        "phase2_cast": None,
    }

    if phase2_bundle is not None:
        p2_overall = (p2_total_nll_sum / p2_total_tok_count) if p2_total_tok_count > 0 else None
        out["phase2_cast"] = {
            "overall_nll": round(p2_overall, 6) if p2_overall is not None else None,
            "overall_ppl": _safe_ppl(p2_overall),
            "total_scored_tokens": p2_total_tok_count,
            "pillars": p2_pillar_metrics,
            "cast_abstain_rate": round(
                float(p2_cast_abstain) / float(max(1, p2_cast_non_bos)), 6
            ),
            "tau_p": [round(float(v), 4) for v in phase2_bundle.cast_router.tau_p.detach().cpu().tolist()],
        }

    return out


def _sample_next_token_from_logits(
    last_logits: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    generator: torch.Generator,
) -> Tuple[Optional[int], bool]:
    """Deterministic greedy or inclusive nucleus top-p sampling with NaN/Inf protection.

    Carbon B P1-9 fixes:
      - Uses ``stable=True`` sort for deterministic tie breaking.
      - Uses inclusive nucleus boundary ``(cdf - sorted_p) < top_p`` so the boundary
        token crossing ``top_p`` is NEVER dropped (no accidental collapse to greedy!).
      - Returns ``(None, True)`` cleanly if logits contain NaN/Inf instead of crashing.
    """
    logits_f = last_logits.detach().float()
    if not bool(torch.isfinite(logits_f).all().item()):
        return None, True
    if temperature <= 0.0:
        return int(torch.argmax(logits_f).item()), False

    probs = F.softmax(logits_f / float(temperature), dim=-1).cpu()
    if not bool(torch.isfinite(probs).all().item()):
        return None, True
    sorted_p, sorted_idx = torch.sort(probs, descending=True, stable=True)
    cdf = torch.cumsum(sorted_p, dim=-1)
    keep = (cdf - sorted_p) < float(top_p)
    keep[0] = True
    filtered_p = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
    denom = filtered_p.sum()
    if float(denom.item()) <= 0.0 or not bool(torch.isfinite(denom).item()):
        return int(sorted_idx[0].item()), False
    filtered_p = filtered_p / denom
    choice = int(torch.multinomial(filtered_p, num_samples=1, generator=generator).item())
    return int(sorted_idx[choice].item()), False


@torch.no_grad()
def _generate_tokens(
    trunk: Core0LoopedTrunk,
    tier1_engram: Optional[MultiHeadEngramTable],
    prompt_ids: List[int],
    *,
    phase2_bundle: Optional[Phase2EvalBundle] = None,
    device: torch.device,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_p: float = 0.9,
    num_loops: int = 2,
    use_amp_bf16: bool = True,
    seed: int = 2026,
    stop_ids: Tuple[int, ...] = (TOK_EOS, TOK_IM_END),
) -> Tuple[List[int], bool]:
    """Deterministic greedy (T=0) or seeded inclusive top-p (T>0) generation."""
    amp_on = bool(use_amp_bf16) and (device.type == "cuda")
    vocab_sz = trunk.config.vocab_size
    seq = [tid if tid < vocab_sz else (tid % vocab_sz) for tid in prompt_ids]
    if not seq:
        seq = [TOK_BOS if TOK_BOS < vocab_sz else 0]
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    valid_stops = {s for s in stop_ids if s < vocab_sz}
    generated: List[int] = []
    non_finite_hit = False

    starter_engram_list = (
        [phase2_bundle.starter_engrams.get(k) for k in STARTER_DOMAINS]
        if phase2_bundle is not None
        else None
    )

    for _ in range(max_new_tokens):
        x = torch.tensor([seq], dtype=torch.int64, device=device)
        e_t1 = (
            tier1_engram(x, update_bloom=False, validate_bounds=False)
            if tier1_engram is not None
            else None
        )
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
            if phase2_bundle is not None:
                t_list, u_list, _ = _label_intact_document_turns(
                    seq,
                    0,
                    bos_id=TOK_BOS if TOK_BOS < vocab_sz else -1,
                    user_id=TOK_USER if TOK_USER < vocab_sz else -1,
                )
                turn_ids = torch.tensor([_rezero_window_turn_ids(t_list)], dtype=torch.int64, device=device)
                is_user = torch.tensor([u_list], dtype=torch.bool, device=device)
                bos_mask = build_bos_and_system_header_mask(x)
                u_out, _, _ = forward_trunk_with_cast_bus(
                    trunk,
                    x,
                    num_loops=num_loops,
                    e_tier1=e_t1,
                    cast_router=phase2_bundle.cast_router,
                    dispatcher=phase2_bundle.dispatcher,
                    engram_t2_tables=starter_engram_list,
                    kb_ref_active=False,
                    update_t2_bloom=False,
                    record_t2_bloom_for_ddp=False,
                    turn_ids=turn_ids,
                    is_user_prompt=is_user,
                    bos_or_sys_mask=bos_mask,
                    turn_jitter=None,
                    grad_ckpt=False,
                )
            else:
                u_out, _ = trunk.forward_hidden(
                    x, num_loops=num_loops, sidecar=None, e_tier1=e_t1, grad_ckpt=False
                )
            last_logits = F.linear(u_out[:, -1, :].float(), trunk.embed_tokens.weight.float()).squeeze(0)

        nxt, bad = _sample_next_token_from_logits(
            last_logits, temperature=temperature, top_p=top_p, generator=gen
        )
        if bad or nxt is None:
            non_finite_hit = True
            break

        seq.append(nxt)
        generated.append(nxt)
        if nxt in valid_stops:
            break
    return generated, non_finite_hit


def run_live_tasting(
    trunk: Core0LoopedTrunk,
    tier1_engram: Optional[MultiHeadEngramTable],
    tokenizer_path: Path,
    *,
    phase2_bundle: Optional[Phase2EvalBundle] = None,
    device: torch.device,
    max_new_tokens: int = 64,
    low_temp: float = 0.4,
    num_loops: int = 2,
    use_amp_bf16: bool = True,
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    """Run deterministic greedy + low-temp live tasting on 5 fixed non-vault prompts."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))
    bos_prefix = [TOK_BOS] if TOK_BOS < trunk.config.vocab_size else []
    results: List[Dict[str, Any]] = []

    for idx, (prompt_id, prompt_text) in enumerate(TASTING_PROMPTS):
        enc_ids = bos_prefix + tok.encode(prompt_text).ids
        greedy_ids, greedy_nan = _generate_tokens(
            trunk,
            tier1_engram,
            enc_ids,
            phase2_bundle=phase2_bundle,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            num_loops=num_loops,
            use_amp_bf16=use_amp_bf16,
            seed=seed + idx,
        )
        lowt_ids, lowt_nan = _generate_tokens(
            trunk,
            tier1_engram,
            enc_ids,
            phase2_bundle=phase2_bundle,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=low_temp,
            top_p=0.9,
            num_loops=num_loops,
            use_amp_bf16=use_amp_bf16,
            seed=seed + 100 + idx,
        )
        results.append(
            {
                "prompt_id": prompt_id,
                "prompt": prompt_text,
                "eval_mode": "phase2_live_cast" if phase2_bundle is not None else "standalone_trunk",
                "greedy_tokens": len(greedy_ids),
                "greedy_non_finite": greedy_nan,
                "greedy_text": tok.decode(greedy_ids, skip_special_tokens=False),
                "low_temp": low_temp,
                "low_temp_tokens": len(lowt_ids),
                "low_temp_non_finite": lowt_nan,
                "low_temp_text": tok.decode(lowt_ids, skip_special_tokens=False),
            }
        )
    return results


def _find_previous_receipt(
    receipts_dir: Path,
    current_tag: str,
    current_step: int,
) -> Optional[Dict[str, Any]]:
    """Select the most recent prior receipt with strictly ``step < current_step`` (rollback-safe!)."""
    if not receipts_dir.is_dir():
        return None
    strict_earlier: List[Tuple[int, int, str, Dict[str, Any]]] = []
    fallback_all: List[Tuple[int, int, str, Dict[str, Any]]] = []
    for p in sorted(receipts_dir.glob("*.json")):
        if p.stem == current_tag or ".tmp" in p.name:
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            ckpt = data.get("checkpoint", {})
            st = int(ckpt.get("step", 0))
            toks = int(ckpt.get("total_tokens", 0))
            ts = str(data.get("evaluated_at_utc", ""))
            rec = (st, toks, ts, data)
            fallback_all.append(rec)
            if current_step > 0 and st < current_step:
                strict_earlier.append(rec)
        except Exception:
            continue

    if strict_earlier:
        strict_earlier.sort(key=lambda item: (item[0], item[1], item[2]))
        return strict_earlier[-1][3]
    if current_step == 0 and fallback_all:
        fallback_all.sort(key=lambda item: (item[0], item[1], item[2]))
        return fallback_all[-1][3]
    return None


def _compute_delta(cur: Optional[float], prev: Optional[float]) -> Optional[float]:
    if cur is None or prev is None:
        return None
    return round(float(cur) - float(prev), 6)


def compute_day_over_day_diff(
    current_eval: Dict[str, Any],
    current_ckpt: Dict[str, Any],
    prev_receipt: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if prev_receipt is None:
        return None
    prev_eval = prev_receipt.get("dev_locked", {})
    prev_ckpt = prev_receipt.get("checkpoint", {})

    pillar_diffs: Dict[str, Dict[str, Optional[float]]] = {}
    for p, cur_pm in current_eval.get("pillars", {}).items():
        prev_pm = prev_eval.get("pillars", {}).get(p, {})
        pillar_diffs[p] = {
            "delta_nll": _compute_delta(cur_pm.get("nll"), prev_pm.get("nll")),
            "delta_ppl": _compute_delta(cur_pm.get("ppl"), prev_pm.get("ppl")),
        }

    cur_tel = current_ckpt.get("run_telemetry", {})
    prev_tel = prev_ckpt.get("run_telemetry", {})

    cur_p2 = current_eval.get("phase2_cast") or {}
    prev_p2 = prev_eval.get("phase2_cast") or {}

    return {
        "previous_tag": prev_receipt.get("tag"),
        "previous_step": prev_ckpt.get("step"),
        "previous_tokens": prev_ckpt.get("total_tokens"),
        "delta_step": int(current_ckpt.get("step", 0)) - int(prev_ckpt.get("step", 0)),
        "delta_tokens": int(current_ckpt.get("total_tokens", 0)) - int(prev_ckpt.get("total_tokens", 0)),
        "delta_overall_nll": _compute_delta(current_eval.get("overall_nll"), prev_eval.get("overall_nll")),
        "delta_overall_ppl": _compute_delta(current_eval.get("overall_ppl"), prev_eval.get("overall_ppl")),
        "delta_rare_entity_nll": _compute_delta(
            current_eval.get("rare_entity", {}).get("nll"),
            prev_eval.get("rare_entity", {}).get("nll"),
        ),
        "delta_rare_entity_ppl": _compute_delta(
            current_eval.get("rare_entity", {}).get("ppl"),
            prev_eval.get("rare_entity", {}).get("ppl"),
        ),
        "delta_c_masked_nll": _compute_delta(
            current_eval.get("c_masked", {}).get("nll"),
            prev_eval.get("c_masked", {}).get("nll"),
        ),
        "delta_c_masked_ppl": _compute_delta(
            current_eval.get("c_masked", {}).get("ppl"),
            prev_eval.get("c_masked", {}).get("ppl"),
        ),
        "delta_phase2_cast_overall_nll": _compute_delta(
            cur_p2.get("overall_nll"), prev_p2.get("overall_nll")
        ),
        "delta_avg_tok_per_s": _compute_delta(
            cur_tel.get("avg_tok_per_s"), prev_tel.get("avg_tok_per_s")
        ),
        "delta_peak_reserved_gib": _compute_delta(
            cur_tel.get("peak_reserved_gib"), prev_tel.get("peak_reserved_gib")
        ),
        "pillars": pillar_diffs,
    }


def _fmt(v: Optional[float], signed: bool = False, digits: int = 4) -> str:
    if v is None:
        return "N/A"
    return f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"


def render_scorecard_markdown(receipt: Dict[str, Any]) -> str:
    ckpt = receipt["checkpoint"]
    tel = ckpt.get("run_telemetry", {})
    ev = receipt["dev_locked"]
    diff = receipt.get("day_over_day_diff")

    lines: List[str] = [
        f"## `{receipt['tag']}` — {receipt['evaluated_at_utc']}",
        "",
        f"- **Checkpoint:** `{receipt['ckpt_dir']}` | **Phase:** `{ckpt.get('phase_mode')}` | **Scope:** `{ev.get('eval_scope')}` | **Step:** `{ckpt.get('step'):,}` | **Cumulative Tokens:** `{ckpt.get('total_tokens', 0):,}` (`{ckpt.get('total_tokens', 0)/1e9:.4f}B`)",
        f"- **Runtime Health:** `avg_tok/s={tel.get('avg_tok_per_s', 'N/A')}` | `peak_reserved={tel.get('peak_reserved_gib', 'N/A')} GiB` | `num_alloc_retries={tel.get('num_alloc_retries', 0)}` | `nan_count={tel.get('nan_count', 0)}`",
    ]
    if diff is not None:
        lines.append(
            f"- **Day-over-Day vs `{diff['previous_tag']}`:** `Δ tokens={diff['delta_tokens']:+,}` | "
            f"`Δ Overall NLL={_fmt(diff['delta_overall_nll'], signed=True)}` | "
            f"`Δ Overall PPL={_fmt(diff['delta_overall_ppl'], signed=True, digits=2)}` | "
            f"`Δ Rare NLL={_fmt(diff['delta_rare_entity_nll'], signed=True)}` | "
            f"`Δ <c>-Masked NLL={_fmt(diff['delta_c_masked_nll'], signed=True)}`"
        )
    lines.extend(
        [
            "",
            "| Split (Standalone Trunk + Tier-1 Arm F3) | NLL | PPL | Δ NLL | Δ PPL | Scored Tokens |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
            f"| **Overall (Token-Weighted)** | `{_fmt(ev.get('overall_nll'))}` | `{_fmt(ev.get('overall_ppl'), digits=2)}` | "
            f"`{_fmt(diff['delta_overall_nll'], signed=True) if diff else '—'}` | "
            f"`{_fmt(diff['delta_overall_ppl'], signed=True, digits=2) if diff else '—'}` | `{ev.get('total_scored_tokens', 0):,}` |",
            f"| **Overall (Macro 4-Pillar Mean)** | `{_fmt(ev.get('macro_pillar_nll'))}` | `{_fmt(ev.get('macro_pillar_ppl'), digits=2)}` | — | — | — |",
        ]
    )
    for pillar in PRIMARY_PILLARS:
        pm = ev.get("pillars", {}).get(pillar)
        if not pm:
            continue
        pdiff = diff["pillars"].get(pillar, {}) if diff else {}
        lines.append(
            f"| `{pillar}` | `{_fmt(pm.get('nll'))}` | `{_fmt(pm.get('ppl'), digits=2)}` | "
            f"`{_fmt(pdiff.get('delta_nll'), signed=True) if diff else '—'}` | "
            f"`{_fmt(pdiff.get('delta_ppl'), signed=True, digits=2) if diff else '—'}` | `{pm.get('scored_tokens', 0):,}` |"
        )
    rare = ev.get("rare_entity", {})
    cm = ev.get("c_masked", {})
    lines.append(
        f"| `rare_entity` | `{_fmt(rare.get('nll'))}` | `{_fmt(rare.get('ppl'), digits=2)}` | "
        f"`{_fmt(diff['delta_rare_entity_nll'], signed=True) if diff else '—'}` | "
        f"`{_fmt(diff['delta_rare_entity_ppl'], signed=True, digits=2) if diff else '—'}` | `{rare.get('scored_tokens', 0):,}` |"
    )
    lines.append(
        f"| `<c>-masked` | `{_fmt(cm.get('nll'))}` | `{_fmt(cm.get('ppl'), digits=2)}` | "
        f"`{_fmt(diff['delta_c_masked_nll'], signed=True) if diff else '—'}` | "
        f"`{_fmt(diff['delta_c_masked_ppl'], signed=True, digits=2) if diff else '—'}` | `{cm.get('scored_tokens', 0):,}` (`{cm.get('masked_tokens', 0):,}` masked) |"
    )

    p2 = ev.get("phase2_cast")
    if isinstance(p2, dict):
        lines.extend(
            [
                "",
                f"### Phase-2 Full Live-CAST Evaluation (`cast_abstain={p2.get('cast_abstain_rate')}`, `tau_p={p2.get('tau_p')}`)",
                "",
                "| Phase-2 Live-CAST Split | NLL | PPL | Scored Tokens |",
                "| :--- | :---: | :---: | :---: |",
                f"| **Phase-2 Overall (Token-Weighted)** | `{_fmt(p2.get('overall_nll'))}` | `{_fmt(p2.get('overall_ppl'), digits=2)}` | `{p2.get('total_scored_tokens', 0):,}` |",
            ]
        )
        for pillar in PRIMARY_PILLARS:
            pm = p2.get("pillars", {}).get(pillar)
            if pm:
                lines.append(
                    f"| `{pillar}` | `{_fmt(pm.get('nll'))}` | `{_fmt(pm.get('ppl'), digits=2)}` | `{pm.get('scored_tokens', 0):,}` |"
                )

    lines.extend(["", "### Live Text Tasting (5 Non-Vault Prompts)", ""])
    for item in receipt.get("live_tasting", []):
        g_clean = item["greedy_text"].replace("\n", "\\n")[:220]
        t_clean = item["low_temp_text"].replace("\n", "\\n")[:220]
        lines.append(f"- **`{item['prompt_id']}`** (`{item.get('eval_mode', 'standalone_trunk')}`):")
        lines.append(f"  - Greedy (`T=0.0`, {item['greedy_tokens']} tok): `{g_clean}`")
        lines.append(f"  - Sample (`T={item['low_temp']}`, {item['low_temp_tokens']} tok): `{t_clean}`")
    lines.extend(["", "---", ""])
    return "\n".join(lines)


def run_morning_eval(
    *,
    ckpt_root: Path,
    ckpt_dir: Optional[Path] = None,
    snapshot_tag: Optional[str] = None,
    shard_dir: Path = DEFAULT_SHARD_DIR,
    tokenizer_path: Path = DEFAULT_TOKENIZER,
    tag: Optional[str] = None,
    device_str: str = "auto",
    seq_len: int = 1024,
    batch_size: int = 4,
    max_tokens_per_pillar: int = 262_144,
    tasting_max_new_tokens: int = 96,
    low_temp: float = 0.4,
    num_loops: int = 2,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    ckpt_root = Path(ckpt_root)
    if snapshot_tag is not None:
        validate_tag(snapshot_tag)
        resolved_ckpt = ckpt_root / "daily_snapshots" / snapshot_tag
    elif ckpt_dir is not None:
        resolved_ckpt = Path(ckpt_dir)
    else:
        resolved_ckpt = ckpt_root / "latest"

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    trunk, tier1_engram, phase2_bundle, ckpt_meta = load_model_from_m3_checkpoint(
        resolved_ckpt, device=device
    )
    dev_loader = DevLockedLoader(shard_dir, vocab_size=trunk.config.vocab_size)

    eval_tag = tag or snapshot_tag or f"{time.strftime('%Y-%m-%d', time.gmtime())}_step_{ckpt_meta['step']}"
    validate_tag(eval_tag)

    eval_metrics = evaluate_dev_locked(
        trunk,
        tier1_engram,
        dev_loader,
        phase2_bundle=phase2_bundle,
        device=device,
        seq_len=seq_len,
        batch_size=batch_size,
        max_tokens_per_pillar=max_tokens_per_pillar,
        num_loops=num_loops,
        use_amp_bf16=(device.type == "cuda"),
    )
    tasting = run_live_tasting(
        trunk,
        tier1_engram,
        tokenizer_path=tokenizer_path,
        phase2_bundle=phase2_bundle,
        device=device,
        max_new_tokens=tasting_max_new_tokens,
        low_temp=low_temp,
        num_loops=num_loops,
        use_amp_bf16=(device.type == "cuda"),
    )

    receipts_dir = ckpt_root / "eval_receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    prev_receipt = _find_previous_receipt(
        receipts_dir, current_tag=eval_tag, current_step=int(ckpt_meta["step"])
    )
    diff = compute_day_over_day_diff(eval_metrics, ckpt_meta, prev_receipt)

    receipt: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "tag": eval_tag,
        "evaluated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "device": str(device),
        "ckpt_dir": str(resolved_ckpt),
        "shard_dir": str(shard_dir),
        "tokenizer_path": str(tokenizer_path),
        "checkpoint": ckpt_meta,
        "dev_locked": eval_metrics,
        "day_over_day_diff": diff,
        "live_tasting": tasting,
    }

    receipt_path = _atomic_write_json(receipts_dir / f"{eval_tag}.json", receipt)

    scorecard_path = ckpt_root / "daily_scorecard.md"
    md_block = render_scorecard_markdown(receipt)
    header_needed = not scorecard_path.is_file() or scorecard_path.stat().st_size == 0
    with open(scorecard_path, "a", encoding="utf-8") as f:
        if header_needed:
            f.write("# Core 0 Stage C3 (`M3`) `Core0-500M` Morning Evaluation Scorecard\n\n")
        f.write(md_block)
        f.flush()
        os.fsync(f.fileno())

    receipt["receipt_path"] = str(receipt_path)
    receipt["scorecard_path"] = str(scorecard_path)
    return receipt


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Core 0 Stage C3 (M3) 08:00 EST Morning Scorecard & Live Chat Tasting."
    )
    p.add_argument("--ckpt-root", type=Path, default=DEFAULT_CKPT_ROOT)
    p.add_argument("--ckpt-dir", type=Path, default=None)
    p.add_argument("--snapshot", type=str, default=None)
    p.add_argument("--shard-dir", type=Path, default=DEFAULT_SHARD_DIR)
    p.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--eval-seq-len", type=int, default=1024)
    p.add_argument("--eval-batch-size", type=int, default=4)
    p.add_argument("--max-eval-tokens-per-pillar", type=int, default=262_144)
    p.add_argument("--tasting-max-new-tokens", type=int, default=96)
    p.add_argument("--low-temp", type=float, default=0.4)
    p.add_argument("--num-loops", type=int, default=2)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    res = run_morning_eval(
        ckpt_root=args.ckpt_root,
        ckpt_dir=args.ckpt_dir,
        snapshot_tag=args.snapshot,
        shard_dir=args.shard_dir,
        tokenizer_path=args.tokenizer,
        tag=args.tag,
        device_str=args.device,
        seq_len=args.eval_seq_len,
        batch_size=args.eval_batch_size,
        max_tokens_per_pillar=args.max_eval_tokens_per_pillar,
        tasting_max_new_tokens=args.tasting_max_new_tokens,
        low_temp=args.low_temp,
        num_loops=args.num_loops,
    )
    print(
        json.dumps(
            {
                "tag": res["tag"],
                "step": res["checkpoint"]["step"],
                "total_tokens": res["checkpoint"]["total_tokens"],
                "eval_scope": res["dev_locked"]["eval_scope"],
                "overall_nll": res["dev_locked"]["overall_nll"],
                "overall_ppl": res["dev_locked"]["overall_ppl"],
                "phase2_cast_overall_nll": (res["dev_locked"].get("phase2_cast") or {}).get("overall_nll"),
                "rare_entity_nll": res["dev_locked"]["rare_entity"]["nll"],
                "c_masked_nll": res["dev_locked"]["c_masked"]["nll"],
                "day_over_day_diff": res["day_over_day_diff"],
                "receipt_path": res["receipt_path"],
                "scorecard_path": res["scorecard_path"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
