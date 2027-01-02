# SPDX-License-Identifier: Apache-2.0
"""Pre-Phase-2 Force-Multiplier Tournament Orchestrator (Track 1: Core0-500M Trunk).

Runs strictly controlled iso-wall-clock (default 2.00h = 7,200s on 2x R9700, or
--max-steps override for tiny CPU smoke tests) A/B and A+B tournament arms from a
shared PilotBase checkpoint:

  Arms:
    - ``0``    : Control baseline (constant plateau LR, uniform chunked CE).
    - ``A``    : Hygiene (Async CPU FP32 Dual-EMA, in-kernel z-loss=1e-4, Bus ABI wd=0).
    - ``B``    : S3-1B Cold-Row Adaptive LR + counterfactual Engram eval.
    - ``C``    : Engram-aware Causal-ZPD + pre-lm_head static-64-padded trivial skip.
    - ``D1``   : Pillar-stratified sequence-bucketed constant-R + per-depth grad scaling.
    - ``D2``   : Tap-0 Static-Quota Token-Variable R (E[R] ~= 2.15, padded % 64).
    - ``E``    : 33.3% pre-head gathered Post-Coda MTP-2 (lambda=0.20, padded % 64).
    - ``F1``   : Prefix-masked <lat_slot> continuous bottleneck (75% prefix mask on 50% bus traces).
    - ``ABC``  : Stack 1 (A + B + C with S3-1B hit_mask noise-cap lift).
    - ``ACE``  : Stack 2 (A + C + E with shared pre-head gather buffer).
    - ``ABCD`` : Stack 3 (A + B + C + D2/D1 with shared upper noise-cap guard).
    - ``custom``: Arbitrary boolean flag composition for A+B verification.

Supports single-rank CPU AND ``torchrun --nproc_per_node=2`` (ROCm/CUDA), saves
15m milestone checkpoints + fixed iso-token checkpoints, keeps constant plateau LR
(zero premature decay!), and emits structured ``tournament_scoreboard.json`` +
``tournament_scoreboard.md`` with automatic Universal Hard Veto & Primary Keep Gates.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist

if __package__ in (None, ""):
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    _PARENT_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
    if _PARENT_DIR not in sys.path:
        sys.path.insert(0, _PARENT_DIR)

from core0_lab.fusion_primitives.bus_tokens import CONTROL_BLOCK_START, TOK_EOS, TOK_LAT_SLOT
from core0_lab.m3_train.diag_5b_carbon_gates import load_core0_checkpoint_universal
from core0_lab.m3_train.force_multipliers import (
    AsyncCPUDualEMA,
    CausalZPDConfig,
    ColdRowEngramLRController,
    GatheredPostCodaMTP2Head,
    SequenceBucketedRController,
    StaticQuotaTokenVariableRRouter,
    _forward_hidden_with_custom_mask,
    build_prefix_masked_lat_slot_mask,
    causal_zpd_selective_ce_loss,
    check_bus_abi_norm_health,
    chunked_factorized_ce_with_zloss_and_entropy,
    compute_all_in_wall_clock_efficiency,
    compute_engram_hit_mask,
    eval_engram_counterfactual,
    eval_lat_slot_bottleneck_probe,
    evaluate_tournament_gates,
    exempt_bus_abi_weight_decay,
    forward_trunk_token_variable_r,
    freeze_baseline_hard_token_masks,
    paired_doc_cluster_bootstrap_ci,
)
from core0_lab.m3_train.gate_r_loop_ab import collect_eval_batches
from core0_lab.m3_train.morning_eval_m3 import _atomic_write_json, _safe_ppl
from core0_lab.m3_train.run_core0_500m_m3 import (
    M3Preset,
    build_core0_trunk_and_tier1,
    check_rocm_allocator_env_safety,
    get_m3_preset,
)
from core0_lab.m3_train.shard_loader import (
    DEFAULT_PHASE1_MIXTURE,
    DevLockedLoader,
    M3ShardStreamManager,
    PRIMARY_PILLARS,
)
from core0_lab.pack_forge.trunk_backbone import (
    Core0LoopedTrunk,
    chunked_factorized_ce_loss,
)
from core0_lab.tandem_wsd.wsd_trainer import (
    _snapshot_engram_state,
    build_decay_param_groups_named,
    check_rocm_gfx1201_memory_guard,
    save_atomic_checkpoint,
)

NAMED_ARMS: Tuple[str, ...] = ("0", "A", "B", "C", "D1", "D2", "E", "F1", "ABC", "ACE", "ABCD", "custom")


@dataclass
class ForceMultiplierArmSpec:
    """Complete toggle configuration for one tournament arm."""

    name: str
    enable_ema: bool = False
    ema_tau_fast: float = 0.998
    ema_tau_slow: float = 0.9995
    ema_half_life_tokens: float = 25_000_000.0
    ema_use_token_halflife: bool = False
    ema_start_after_tokens: int = 25_000_000
    ema_update_every_steps: int = 10
    z_loss_weight: float = 0.0
    exempt_bus_abi_wd: bool = False
    enable_cold_row_engram: bool = False
    enable_causal_zpd: bool = False
    enable_prehead_skip: bool = False
    enable_d1_seq_r: bool = False
    enable_d2_tok_r: bool = False
    enable_mtp2: bool = False
    mtp2_lambda: float = 0.20
    enable_f1_lat_mask: bool = False
    target_metric: str = "overall"
    prep_time_sec: float = 0.0


def resolve_arm_spec(
    arm_name: str,
    *,
    overrides: Optional[Dict[str, Any]] = None,
    d_variant: str = "D2",
) -> ForceMultiplierArmSpec:
    """Resolve canonical tournament arm preset (0, A, B, C, D1, D2, E, F1, ABC, ACE, ABCD, custom)."""
    key = arm_name.strip()
    if key == "0":
        spec = ForceMultiplierArmSpec(name="0", target_metric="overall")
    elif key == "A":
        spec = ForceMultiplierArmSpec(
            name="A",
            enable_ema=True,
            z_loss_weight=1e-4,
            exempt_bus_abi_wd=True,
            target_metric="overall",
        )
    elif key == "B":
        spec = ForceMultiplierArmSpec(
            name="B",
            enable_cold_row_engram=True,
            target_metric="rare_entity",
        )
    elif key == "C":
        spec = ForceMultiplierArmSpec(
            name="C",
            enable_causal_zpd=True,
            enable_prehead_skip=True,
            target_metric="overall",
        )
    elif key == "D1":
        spec = ForceMultiplierArmSpec(
            name="D1",
            enable_d1_seq_r=True,
            target_metric="top5_hard",
        )
    elif key == "D2":
        spec = ForceMultiplierArmSpec(
            name="D2",
            enable_d2_tok_r=True,
            target_metric="top5_hard",
        )
    elif key == "E":
        spec = ForceMultiplierArmSpec(
            name="E",
            enable_mtp2=True,
            mtp2_lambda=0.20,
            target_metric="programming",
        )
    elif key == "F1":
        spec = ForceMultiplierArmSpec(
            name="F1",
            enable_f1_lat_mask=True,
            target_metric="lat_slot",
        )
    elif key == "ABC":
        spec = ForceMultiplierArmSpec(
            name="ABC",
            enable_ema=True,
            z_loss_weight=1e-4,
            exempt_bus_abi_wd=True,
            enable_cold_row_engram=True,
            enable_causal_zpd=True,
            enable_prehead_skip=True,
            target_metric="overall",
        )
    elif key == "ACE":
        spec = ForceMultiplierArmSpec(
            name="ACE",
            enable_ema=True,
            z_loss_weight=1e-4,
            exempt_bus_abi_wd=True,
            enable_causal_zpd=True,
            enable_prehead_skip=True,
            enable_mtp2=True,
            mtp2_lambda=0.20,
            target_metric="overall",
        )
    elif key == "ABCD":
        use_d2 = d_variant.upper() != "D1"
        spec = ForceMultiplierArmSpec(
            name="ABCD",
            enable_ema=True,
            z_loss_weight=1e-4,
            exempt_bus_abi_wd=True,
            enable_cold_row_engram=True,
            enable_causal_zpd=True,
            enable_prehead_skip=True,
            enable_d1_seq_r=(not use_d2),
            enable_d2_tok_r=use_d2,
            target_metric="overall",
        )
    elif key == "custom":
        spec = ForceMultiplierArmSpec(name="custom", target_metric="overall")
    else:
        raise ValueError(f"Unknown arm {arm_name!r}; expected one of {NAMED_ARMS}")

    if overrides:
        for k, v in overrides.items():
            if v is not None and hasattr(spec, k):
                setattr(spec, k, v)
    if spec.enable_d1_seq_r and spec.enable_d2_tok_r:
        raise ValueError("Cannot enable both D1 (sequence-bucketed R) and D2 (token-variable R) simultaneously!")
    return spec


# ---------------------------------------------------------------------------
# Distributed & Milestone Helpers
# ---------------------------------------------------------------------------


def _init_dist(force_cpu: bool) -> Tuple[int, int, int, torch.device, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    use_cuda = (not force_cpu) and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    is_dist = False
    if world_size > 1:
        backend = "nccl" if use_cuda else "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend, init_method="env://")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        is_dist = True
    return rank, local_rank, world_size, device, is_dist


def _sync_bool_max(flag: bool, device: torch.device, is_dist: bool) -> bool:
    if not is_dist:
        return bool(flag)
    t = torch.tensor([1 if flag else 0], dtype=torch.int32, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(int(t.item()) > 0)


def _all_reduce_dense_grads(model_list: Sequence[nn.Module], world_size: int, is_dist: bool) -> None:
    if not is_dist or world_size <= 1:
        return
    inv_ws = 1.0 / float(world_size)
    for mod in model_list:
        for p in mod.parameters():
            if not p.requires_grad:
                continue
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.mul_(inv_ws)


def _save_milestone_snapshot(
    out_dir: Path,
    *,
    tag: str,
    step: int,
    tokens: int,
    elapsed_sec: float,
    trunk: Core0LoopedTrunk,
    engram: Optional[Any],
    ema: Optional[AsyncCPUDualEMA],
    arm_spec: ForceMultiplierArmSpec,
) -> Path:
    m_dir = out_dir / "milestones" / tag
    m_dir.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "tag": tag,
        "step": int(step),
        "total_tokens": int(tokens),
        "elapsed_sec": round(float(elapsed_sec), 3),
        "arm_spec": asdict(arm_spec),
        "trunk_config": asdict(trunk.config),
        "trunk_state_dict": {k: v.detach().cpu() for k, v in trunk.state_dict().items()},
        "tier1_engram": _snapshot_engram_state(engram) if engram is not None else None,
        "ema_initialized": bool(ema.initialized) if ema is not None else False,
    }
    state_path = m_dir / "milestone_state.pt"
    save_atomic_checkpoint(state_path, payload)
    _atomic_write_json(
        m_dir / "metadata.json",
        {
            "tag": tag,
            "arm": arm_spec.name,
            "step": int(step),
            "total_tokens": int(tokens),
            "elapsed_sec": round(float(elapsed_sec), 3),
        },
    )
    return state_path


# ---------------------------------------------------------------------------
# Detailed Dev-Locked Evaluation (Raw + EMA, Per-Doc NLL, G_deep, Counterfactual)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_arm_detailed(
    trunk: Core0LoopedTrunk,
    engram: Optional[Any],
    eval_batches: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]],
    frozen_masks: Dict[str, Dict[str, Any]],
    *,
    device: torch.device,
    eval_r_values: Sequence[int] = (1, 2, 4, 8),
    chunk_ce_size: int = 512,
    eod_doc_masking: bool = True,
    use_amp_bf16: bool = True,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Evaluate one weight snapshot on ``dev_locked`` with per-document NLLs for bootstrap CIs."""
    prev_t = trunk.training
    trunk.eval()
    amp_on = bool(use_amp_bf16) and (device.type == "cuda")
    eod_id = int(trunk.config.eod_token_id) if eod_doc_masking else None
    lat_id = int(trunk.config.lat_slot_token_id)

    doc_nlls: List[float] = []
    doc_toks: List[int] = []
    pillars_nll: Dict[str, Optional[float]] = {}
    tot_nll = 0.0
    tot_cnt = 0
    tot_t1_nll = 0.0
    tot_t1_cnt = 0
    tot_t5_nll = 0.0
    tot_t5_cnt = 0
    rare_nll = 0.0
    rare_cnt = 0

    try:
        # Primary evaluation at R = 2 (standard Phase-2 evaluation depth)
        for split_name, batches in eval_batches.items():
            s_nll = 0.0
            s_cnt = 0
            t1_list = frozen_masks[split_name]["top1_masks"]
            t5_list = frozen_masks[split_name]["top5_masks"]

            for b_idx, (x_cpu, y_cpu) in enumerate(batches):
                x = x_cpu.to(device)
                y = y_cpu.to(device)
                m1 = t1_list[b_idx].to(device)
                m5 = t5_list[b_idx].to(device)

                e_t1 = (
                    engram(
                        x,
                        update_bloom=False,
                        validate_bounds=False,
                        eod_token_id=eod_id,
                        lat_slot_token_id=lat_id,
                    )
                    if engram is not None
                    else None
                )
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                    u_out, _ = trunk.forward_hidden(
                        x,
                        num_loops=2,
                        e_tier1=e_t1,
                        grad_ckpt=False,
                        eod_doc_masking=eod_doc_masking,
                    )
                res = chunked_factorized_ce_with_zloss_and_entropy(
                    u_out,
                    trunk.embed_tokens.weight,
                    y,
                    chunk_size=chunk_ce_size,
                    z_loss_weight=0.0,
                )
                pt_loss = res["per_token_loss"]  # [B, S]
                valid = y != -100

                # Per-sequence/doc clusters for paired bootstrap CIs
                if split_name != "c_masked":
                    for row_i in range(x.shape[0]):
                        v_row = valid[row_i]
                        n_r = int(v_row.sum().item())
                        if n_r > 0:
                            doc_nlls.append(float(pt_loss[row_i, v_row].mean().item()))
                            doc_toks.append(n_r)

                if bool(valid.any().item()):
                    s_nll += float(pt_loss[valid].sum().item())
                    s_cnt += int(valid.sum().item())

                if split_name != "c_masked":
                    v1 = valid & m1
                    if bool(v1.any().item()):
                        tot_t1_nll += float(pt_loss[v1].sum().item())
                        tot_t1_cnt += int(v1.sum().item())
                    v5 = valid & m5
                    if bool(v5.any().item()):
                        tot_t5_nll += float(pt_loss[v5].sum().item())
                        tot_t5_cnt += int(v5.sum().item())
                    # Proxy rare-entity slice: positions where S3-1B Bloom hits (or Top-1% if no Bloom hits)
                    hit_m = compute_engram_hit_mask(engram, x, eod_token_id=eod_id, lat_slot_token_id=lat_id)
                    vr = valid & hit_m
                    if bool(vr.any().item()):
                        rare_nll += float(pt_loss[vr].sum().item())
                        rare_cnt += int(vr.sum().item())

            pillars_nll[split_name] = round(s_nll / s_cnt, 6) if s_cnt > 0 else None
            if split_name != "c_masked":
                tot_nll += s_nll
                tot_cnt += s_cnt

        overall_nll = (tot_nll / tot_cnt) if tot_cnt > 0 else 0.0
        top1_nll = (tot_t1_nll / tot_t1_cnt) if tot_t1_cnt > 0 else overall_nll
        top5_nll = (tot_t5_nll / tot_t5_cnt) if tot_t5_cnt > 0 else overall_nll
        rare_entity_nll = (rare_nll / rare_cnt) if rare_cnt > 0 else top1_nll

        # Forced-R deep-loop gain G_deep = NLL(R=1) - NLL(R=max_r) on first batch per pillar
        nll_by_r: Dict[str, float] = {}
        first_batches = [batches[0] for sp, batches in eval_batches.items() if sp != "c_masked" and batches]
        for r_val in sorted({int(r) for r in eval_r_values}):
            r_sum = 0.0
            r_cnt = 0
            for x_cpu, y_cpu in first_batches:
                x = x_cpu.to(device)
                y = y_cpu.to(device)
                n_v = int((y != -100).sum().item())
                if n_v == 0:
                    continue
                e_t1 = (
                    engram(x, update_bloom=False, validate_bounds=False, eod_token_id=eod_id, lat_slot_token_id=lat_id)
                    if engram is not None
                    else None
                )
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                    u_out, _ = trunk.forward_hidden(
                        x, num_loops=r_val, e_tier1=e_t1, grad_ckpt=False, eod_doc_masking=eod_doc_masking
                    )
                ce = chunked_factorized_ce_loss(u_out, trunk.embed_tokens.weight, y, chunk_size=chunk_ce_size)
                r_sum += float(ce.item()) * n_v
                r_cnt += n_v
            if r_cnt > 0:
                nll_by_r[str(r_val)] = round(r_sum / r_cnt, 6)

        max_r_key = str(max(int(k) for k in nll_by_r)) if nll_by_r else "1"
        g_deep = (
            round(float(nll_by_r["1"]) - float(nll_by_r[max_r_key]), 6)
            if ("1" in nll_by_r and max_r_key in nll_by_r)
            else 0.0
        )

        # Counterfactual Engram probe (Correct / Null / Shuffled)
        engram_cf = eval_engram_counterfactual(
            trunk,
            engram,
            first_batches[:2],
            device=device,
            num_loops=2,
            chunk_ce_size=chunk_ce_size,
            eod_doc_masking=eod_doc_masking,
            seed=seed,
        )

        # Synthetic <lat_slot> bottleneck probe on first batch with 4 inserted <lat_slot> carriers
        lat_probe: Optional[Dict[str, Any]] = None
        if first_batches:
            px, py = first_batches[0]
            if px.shape[1] >= 12 and lat_id < int(trunk.config.vocab_size):
                px_lat = px.clone()
                py_lat = py.clone()
                mid = px.shape[1] // 2
                px_lat[:, mid : mid + 4] = lat_id
                py_lat[:, mid : mid + 4] = -100
                lat_probe = eval_lat_slot_bottleneck_probe(
                    trunk,
                    engram,
                    [(px_lat, py_lat)],
                    device=device,
                    num_loops=2,
                    chunk_ce_size=chunk_ce_size,
                    seed=seed,
                )

        return {
            "overall_nll": round(overall_nll, 6),
            "overall_ppl": _safe_ppl(overall_nll),
            "top1_hard_nll": round(top1_nll, 6),
            "top1_hard_ppl": _safe_ppl(top1_nll),
            "top5_hard_nll": round(top5_nll, 6),
            "top5_hard_ppl": _safe_ppl(top5_nll),
            "rare_entity_nll": round(rare_entity_nll, 6),
            "rare_entity_ppl": _safe_ppl(rare_entity_nll),
            "pillars": pillars_nll,
            "nll_by_r": nll_by_r,
            "g_deep": g_deep,
            "engram_counterfactual": engram_cf,
            "lat_slot_probe": lat_probe,
            "doc_nlls": doc_nlls,
            "doc_tokens": doc_toks,
        }
    finally:
        trunk.train(prev_t)


# ---------------------------------------------------------------------------
# Single-Arm Strict Iso-Time Runner (Constant Plateau LR!)
# ---------------------------------------------------------------------------


def run_single_tournament_arm(
    arm_spec: ForceMultiplierArmSpec,
    *,
    source_ckpt: Optional[Path],
    shard_dir: Path,
    work_dir: Path,
    preset: M3Preset,
    eval_batches: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]],
    frozen_masks: Dict[str, Dict[str, Any]],
    wall_clock_seconds: float = 7200.0,
    max_steps: int = 0,
    milestone_interval_sec: float = 900.0,
    iso_token_checkpoint: int = 0,
    constant_lr: Optional[float] = None,
    engram_lr: Optional[float] = None,
    eval_r_values: Sequence[int] = (1, 2, 4, 8),
    eod_doc_masking: bool = True,
    use_amp_bf16: bool = True,
    seed: int = 2026,
    rank: int = 0,
    world_size: int = 1,
    device: torch.device = torch.device("cpu"),
    is_dist: bool = False,
) -> Dict[str, Any]:
    """Run one tournament arm strictly from PilotBase under constant plateau LR & iso-time gate."""
    arm_dir = work_dir / f"arm_{arm_spec.name}"
    if rank == 0:
        arm_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(int(seed))
    np.random.seed(int(seed) + rank)

    # 1. Load common starting trunk + Tier-1 Engram snapshot (never mutates source_ckpt!)
    if source_ckpt is not None and (
        source_ckpt.is_file() or (source_ckpt / "trainer_state.pt").is_file()
    ):
        trunk, engram, src_info = load_core0_checkpoint_universal(source_ckpt, device=device)
        trunk.config.use_loop_phase_adarms = bool(trunk.config.use_loop_phase_adarms or arm_spec.enable_d2_tok_r)
        if arm_spec.enable_d2_tok_r and trunk.loop_phase_adarms is None:
            from core0_lab.pack_forge.trunk_backbone import LoopPhaseAdaRMSModulator

            trunk.loop_phase_adarms = LoopPhaseAdaRMSModulator(
                hidden_size=trunk.config.hidden_size, num_blocks=trunk.config.n_core
            ).to(device)
    else:
        trunk_ov: Dict[str, Any] = {
            "eod_doc_masking": bool(eod_doc_masking),
            "use_loop_phase_adarms": bool(arm_spec.enable_d2_tok_r or arm_spec.enable_d1_seq_r),
        }
        trunk, engram, _ = build_core0_trunk_and_tier1(
            preset,
            device=device,
            canon_lut=None,
            seed=seed,
            trunk_overrides=trunk_ov,
        )
        src_info = {"source": "fresh_seed_init", "step": 0, "total_tokens": 0}

    trunk.train()
    if engram is not None:
        engram.train()

    # Record initial Bus ABI v1 RMS for universal norm-drift veto check
    abi_start = min(CONTROL_BLOCK_START, int(trunk.config.vocab_size))
    if abi_start < int(trunk.config.vocab_size):
        init_abi_rms = float(
            torch.sqrt(trunk.embed_tokens.weight[abi_start:].detach().float().pow(2).mean()).item()
        )
    else:
        init_abi_rms = 1.0

    # 2. Construct opt-in arm modules (0 params when disabled!)
    aux_modules: List[nn.Module] = []
    d1_ctrl: Optional[SequenceBucketedRController] = (
        SequenceBucketedRController(seed=seed) if arm_spec.enable_d1_seq_r else None
    )
    d2_router: Optional[StaticQuotaTokenVariableRRouter] = None
    if arm_spec.enable_d2_tok_r:
        d2_router = StaticQuotaTokenVariableRRouter(
            hidden_size=trunk.config.hidden_size,
            max_loops=min(8, max(2, int(max(eval_r_values)))),
        ).to(device)
        aux_modules.append(d2_router)

    mtp2_head: Optional[GatheredPostCodaMTP2Head] = None
    if arm_spec.enable_mtp2:
        mtp2_head = GatheredPostCodaMTP2Head(
            hidden_size=trunk.config.hidden_size,
            lambda_mtp=float(arm_spec.mtp2_lambda),
        ).to(device)
        aux_modules.append(mtp2_head)

    # 3. Constant plateau LR optimizer (ZERO premature LR decay inside 2.00h tournament arms!)
    lr_val = float(preset.trunk_lr if constant_lr is None else constant_lr)
    eng_lr_val = float(preset.engram_lr if engram_lr is None else engram_lr)
    named_params = list(trunk.named_parameters())
    for m_idx, am in enumerate(aux_modules):
        named_params.extend((f"aux_{m_idx}.{n}", p) for n, p in am.named_parameters())

    param_groups = build_decay_param_groups_named(
        named_params,
        weight_decay=0.05,
        no_decay_embed_and_norms=bool(arm_spec.exempt_bus_abi_wd),
    )
    opt_kwargs: Dict[str, Any] = {"lr": lr_val, "betas": (0.9, 0.95), "eps": 1e-8}
    if device.type == "cuda":
        opt_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(param_groups, **opt_kwargs)

    bus_abi_exemptor = (
        exempt_bus_abi_weight_decay(trunk, optimizer, exempt_entire_embed_group=False)
        if arm_spec.exempt_bus_abi_wd
        else None
    )

    ema_tracker: Optional[AsyncCPUDualEMA] = (
        AsyncCPUDualEMA(
            trunk,
            tau_fast=arm_spec.ema_tau_fast,
            tau_slow=arm_spec.ema_tau_slow,
            half_life_tokens=arm_spec.ema_half_life_tokens,
            use_token_halflife=arm_spec.ema_use_token_halflife,
            start_after_tokens=arm_spec.ema_start_after_tokens,
            update_every_steps=arm_spec.ema_update_every_steps,
        )
        if arm_spec.enable_ema
        else None
    )

    cold_row_ctrl: Optional[ColdRowEngramLRController] = (
        ColdRowEngramLRController.from_engram(
            engram, lat_slot_token_id=int(trunk.config.lat_slot_token_id)
        )
        if (arm_spec.enable_cold_row_engram and engram is not None)
        else None
    )

    zpd_cfg = CausalZPDConfig(
        enable_prehead_skip=bool(arm_spec.enable_prehead_skip),
        z_loss_weight=float(arm_spec.z_loss_weight),
    )

    shard_mgr = M3ShardStreamManager(
        shard_dir,
        rank=rank,
        world_size=world_size,
        seed=seed,
        vocab_size=trunk.config.vocab_size,
        include_ephemeral=False,
    )
    avail_pillars = list(PRIMARY_PILLARS)

    amp_on = bool(use_amp_bf16) and (device.type == "cuda")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    eod_id = int(trunk.config.eod_token_id) if eod_doc_masking else None
    lat_id = int(trunk.config.lat_slot_token_id)
    ga = int(preset.grad_accum_steps)
    inv_ga = 1.0 / float(ga)

    t_start = time.monotonic()
    last_milestone_t = t_start
    iso_tok_saved = False
    milestones_saved: List[str] = []

    step = 0
    tokens_processed = 0
    nan_count = 0
    last_loss = 0.0
    grad_norm_hist: List[float] = []
    skipped_frac_hist: List[float] = []

    # 4. Strict Iso-Wall-Clock Training Loop (synchronized across DDP ranks!)
    while True:
        if max_steps > 0 and step >= max_steps:
            break
        elapsed_now = time.monotonic() - t_start
        local_time_up = (wall_clock_seconds > 0.0) and (elapsed_now >= wall_clock_seconds)
        if _sync_bool_max(local_time_up, device, is_dist):
            break

        step += 1
        optimizer.zero_grad(set_to_none=True)
        if engram is not None:
            engram.zero_sparse_grad()

        step_loss_sum = 0.0
        step_r_used = int(preset.num_loops)

        for mb in range(ga):
            pillar = avail_pillars[(step * ga + mb) % len(avail_pillars)]
            batch = shard_mgr.next_batch(
                pillar, batch_size=int(preset.micro_batch_size), seq_len=int(preset.seq_len)
            )
            token_ids = batch["token_ids"].to(device)
            targets = batch["targets"].to(device)

            # Optional Arm F1: inject prefix-masked <lat_slot> attention mask on docs with <lat_slot>
            custom_mask = None
            if arm_spec.enable_f1_lat_mask:
                custom_mask, _ = build_prefix_masked_lat_slot_mask(
                    token_ids,
                    lat_slot_token_id=lat_id,
                    eod_token_id=int(trunk.config.eod_token_id),
                    doc_apply_prob=0.50,
                    prefix_mask_prob=0.75,
                    seed=seed,
                    step=step * ga + mb,
                )

            e_t1 = (
                engram(
                    token_ids,
                    update_bloom=False,
                    validate_bounds=False,
                    eod_token_id=eod_id,
                    lat_slot_token_id=lat_id,
                )
                if engram is not None
                else None
            )

            # Choose R for this microbatch
            depth_scale = 1.0
            if d1_ctrl is not None:
                # Deterministic lightweight difficulty proxy from token diversity / entropy proxy
                uniq_ratio = float(torch.unique(token_ids).numel()) / float(max(1, token_ids.numel()))
                step_r_used, _ = d1_ctrl.sample_r(pillar, uniq_ratio * 4.0, step=step * ga + mb)
                depth_scale = d1_ctrl.get_depth_grad_scale(step_r_used)
            else:
                step_r_used = int(preset.num_loops)

            engram_hit_mask = (
                compute_engram_hit_mask(engram, token_ids, eod_token_id=eod_id, lat_slot_token_id=lat_id)
                if (arm_spec.enable_causal_zpd or arm_spec.enable_d2_tok_r)
                else None
            )

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                h_coda: Optional[torch.Tensor] = None
                d2_out: Optional[Dict[str, Any]] = None
                if d2_router is not None:
                    d2_out = forward_trunk_token_variable_r(
                        trunk,
                        d2_router,
                        token_ids,
                        e_tier1=e_t1,
                        eod_doc_masking=eod_doc_masking,
                        truncated_bptt_k=4,
                    )
                    u_out = d2_out["u_out"]
                    h_coda = d2_out["h_coda"]
                elif custom_mask is not None and not arm_spec.enable_mtp2:
                    u_out = _forward_hidden_with_custom_mask(
                        trunk,
                        token_ids,
                        attn_mask=custom_mask,
                        num_loops=step_r_used,
                        e_tier1=e_t1,
                        grad_ckpt=bool(trunk.config.grad_ckpt),
                    )
                else:
                    need_coda = bool(arm_spec.enable_mtp2)
                    fwd_res = trunk.forward_hidden(
                        token_ids,
                        num_loops=step_r_used,
                        e_tier1=e_t1,
                        eod_doc_masking=eod_doc_masking,
                        custom_attn_mask=custom_mask,
                        return_diagnostics=need_coda,
                        return_coda_hidden=need_coda,
                    )
                    if need_coda:
                        u_out, _, f_diag = fwd_res  # type: ignore[misc]
                        h_coda = f_diag["h_coda"]
                    else:
                        u_out, _ = fwd_res  # type: ignore[misc]

                per_tok_loss: Optional[torch.Tensor] = None
                shared_gather_idx: Optional[torch.Tensor] = None

                if arm_spec.enable_causal_zpd:
                    zpd_res = causal_zpd_selective_ce_loss(
                        u_out,
                        trunk.embed_tokens.weight,
                        targets,
                        config=zpd_cfg,
                        engram_hit_mask=engram_hit_mask,
                        token_ids=token_ids,
                        chunk_size=int(preset.chunk_ce_size),
                        step=step * ga + mb,
                        seed=seed,
                    )
                    mb_loss = zpd_res["loss"]
                    per_tok_loss = zpd_res["per_token_loss"]
                    shared_gather_idx = zpd_res["gathered_indices"]
                    skipped_frac_hist.append(float(zpd_res["skipped_frac"]))
                elif arm_spec.z_loss_weight > 0.0 or d2_router is not None or mtp2_head is not None:
                    ce_res = chunked_factorized_ce_with_zloss_and_entropy(
                        u_out,
                        trunk.embed_tokens.weight,
                        targets,
                        chunk_size=int(preset.chunk_ce_size),
                        z_loss_weight=float(arm_spec.z_loss_weight),
                    )
                    mb_loss = ce_res["loss"]
                    per_tok_loss = ce_res["per_token_loss"]
                else:
                    mb_loss = chunked_factorized_ce_loss(
                        u_out,
                        trunk.embed_tokens.weight,
                        targets,
                        chunk_size=int(preset.chunk_ce_size),
                    )

                if d2_router is not None and d2_out is not None and per_tok_loss is not None:
                    router_aux = d2_router.compute_router_aux_loss(
                        d2_out["ponder_scores"],
                        d2_out["delta_h_core_norm"],
                        per_tok_loss,
                        valid_mask=(targets != -100),
                        engram_hit_mask=engram_hit_mask,
                    )
                    mb_loss = mb_loss + 0.01 * router_aux

                if mtp2_head is not None and h_coda is not None:
                    mtp_res = mtp2_head.forward_loss(
                        h_coda,
                        trunk,
                        token_ids,
                        targets,
                        per_token_loss=per_tok_loss,
                        shared_gather_indices=shared_gather_idx,
                        chunk_size=int(preset.chunk_ce_size),
                    )
                    mb_loss = mb_loss + mtp_res["loss"]

                mb_loss = mb_loss * float(depth_scale)

            (mb_loss * inv_ga).backward()
            step_loss_sum += float(mb_loss.detach().item()) * inv_ga

        _all_reduce_dense_grads([trunk, *aux_modules], world_size, is_dist)

        all_params = [p for m in (trunk, *aux_modules) for p in m.parameters() if p.requires_grad]
        g_norm = float(torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0).item())
        if not math.isfinite(step_loss_sum) or not math.isfinite(g_norm):
            nan_count += 1
            optimizer.zero_grad(set_to_none=True)
            if engram is not None:
                engram.zero_sparse_grad()
            continue

        grad_norm_hist.append(g_norm)
        if d1_ctrl is not None:
            d1_ctrl.update_depth_grad_rms(step_r_used, g_norm)

        if bus_abi_exemptor is not None:
            bus_abi_exemptor.pre_step()
        optimizer.step()
        if bus_abi_exemptor is not None:
            bus_abi_exemptor.post_step()

        if engram is not None:
            if cold_row_ctrl is not None:
                cold_row_ctrl.step_engram(
                    engram,
                    lr=eng_lr_val,
                    beta2=0.999,
                    grad_clip_norm=1.0,
                    stochastic_rounding=True,
                    sync_ddp=is_dist,
                )
            else:
                engram.step_ema_rmsprop(
                    lr=eng_lr_val,
                    beta2=0.999,
                    grad_clip_norm=1.0,
                    stochastic_rounding=True,
                    sync_ddp=is_dist,
                )

        tokens_processed += world_size * ga * int(preset.micro_batch_size) * int(preset.seq_len)
        last_loss = step_loss_sum

        if ema_tracker is not None:
            ema_tracker.update(trunk, step=step, total_tokens=tokens_processed)

        # 15m milestone checkpoints + fixed iso-token checkpoint
        now_m = time.monotonic()
        want_milestone = (
            milestone_interval_sec > 0.0 and (now_m - last_milestone_t) >= milestone_interval_sec
        )
        if _sync_bool_max(want_milestone, device, is_dist):
            mins = int(round((now_m - t_start) / 60.0))
            tag = f"t{mins:03d}m_step{step}"
            if rank == 0:
                _save_milestone_snapshot(
                    arm_dir,
                    tag=tag,
                    step=step,
                    tokens=tokens_processed,
                    elapsed_sec=(now_m - t_start),
                    trunk=trunk,
                    engram=engram,
                    ema=ema_tracker,
                    arm_spec=arm_spec,
                )
                milestones_saved.append(tag)
            last_milestone_t = now_m

        if iso_token_checkpoint > 0 and (not iso_tok_saved) and tokens_processed >= iso_token_checkpoint:
            if rank == 0:
                _save_milestone_snapshot(
                    arm_dir,
                    tag=f"iso_tokens_{iso_token_checkpoint}",
                    step=step,
                    tokens=tokens_processed,
                    elapsed_sec=(time.monotonic() - t_start),
                    trunk=trunk,
                    engram=engram,
                    ema=ema_tracker,
                    arm_spec=arm_spec,
                )
                milestones_saved.append(f"iso_tokens_{iso_token_checkpoint}")
            iso_tok_saved = True

    train_elapsed = max(1e-6, time.monotonic() - t_start)
    tok_per_sec = float(tokens_processed) / train_elapsed
    mem_stats = check_rocm_gfx1201_memory_guard(device, max_reserved_gib=preset.max_reserved_gib)
    abi_health = check_bus_abi_norm_health(trunk, init_abi_rms, abi_start=abi_start)

    # 5. Evaluate RAW weights (and EMA fast/slow independently when enabled!)
    raw_eval = evaluate_arm_detailed(
        trunk,
        engram,
        eval_batches,
        frozen_masks,
        device=device,
        eval_r_values=eval_r_values,
        chunk_ce_size=int(preset.chunk_ce_size),
        eod_doc_masking=eod_doc_masking,
        use_amp_bf16=use_amp_bf16,
        seed=seed,
    )

    ema_fast_eval: Optional[Dict[str, Any]] = None
    ema_slow_eval: Optional[Dict[str, Any]] = None
    if ema_tracker is not None and ema_tracker.initialized:
        with ema_tracker.apply_to(trunk, track="fast"):
            ema_fast_eval = evaluate_arm_detailed(
                trunk,
                engram,
                eval_batches,
                frozen_masks,
                device=device,
                eval_r_values=eval_r_values,
                chunk_ce_size=int(preset.chunk_ce_size),
                eod_doc_masking=eod_doc_masking,
                use_amp_bf16=use_amp_bf16,
                seed=seed,
            )
        with ema_tracker.apply_to(trunk, track="slow"):
            ema_slow_eval = evaluate_arm_detailed(
                trunk,
                engram,
                eval_batches,
                frozen_masks,
                device=device,
                eval_r_values=eval_r_values,
                chunk_ce_size=int(preset.chunk_ce_size),
                eod_doc_masking=eod_doc_masking,
                use_amp_bf16=use_amp_bf16,
                seed=seed,
            )

    # Primary reported eval uses EMA-fast ONLY when Arm A/EMA is active (raw always reported alongside!)
    primary_eval = ema_fast_eval if ema_fast_eval is not None else raw_eval
    g_p50 = float(np.median(grad_norm_hist)) if grad_norm_hist else 0.0
    g_p99 = float(np.quantile(grad_norm_hist, 0.99)) if grad_norm_hist else 0.0

    result: Dict[str, Any] = {
        "arm": arm_spec.name,
        "arm_spec": asdict(arm_spec),
        "source_info": src_info,
        "steps": int(step),
        "tokens_processed": int(tokens_processed),
        "train_elapsed_sec": round(train_elapsed, 3),
        "prep_time_sec": round(float(arm_spec.prep_time_sec), 3),
        "tok_per_sec": round(tok_per_sec, 2),
        "last_train_loss": round(last_loss, 6),
        "peak_reserved_gib": float(mem_stats["peak_reserved_gib"]),
        "peak_allocated_gib": float(mem_stats["peak_allocated_gib"]),
        "num_alloc_retries": int(mem_stats["num_alloc_retries"]),
        "nan_count": int(nan_count),
        "lat_slot_write_violations": int(cold_row_ctrl.lat_slot_write_violations) if cold_row_ctrl else 0,
        "bus_abi_health": abi_health,
        "grad_norm_p50": round(g_p50, 6),
        "grad_norm_p99": round(g_p99, 6),
        "grad_norm_kurtosis_ratio": round(g_p99 / max(g_p50, 1e-8), 4),
        "mean_prehead_skipped_frac": round(float(np.mean(skipped_frac_hist)), 4) if skipped_frac_hist else 0.0,
        "ema_gpu_vram_bytes": int(ema_tracker.gpu_vram_bytes()) if ema_tracker is not None else 0,
        "cold_row_gpu_vram_bytes": int(cold_row_ctrl.gpu_vram_bytes()) if cold_row_ctrl is not None else 0,
        "milestones_saved": milestones_saved,
        "raw_eval": raw_eval,
        "ema_fast_eval": ema_fast_eval,
        "ema_slow_eval": ema_slow_eval,
        # Top-level flattened primary metrics for gate evaluator
        "overall_nll": primary_eval["overall_nll"],
        "overall_ppl": primary_eval["overall_ppl"],
        "top1_hard_nll": primary_eval["top1_hard_nll"],
        "top5_hard_nll": primary_eval["top5_hard_nll"],
        "rare_entity_nll": primary_eval["rare_entity_nll"],
        "pillars": primary_eval["pillars"],
        "nll_by_r": primary_eval["nll_by_r"],
        "g_deep": primary_eval["g_deep"],
        "engram_counterfactual": primary_eval["engram_counterfactual"],
        "lat_slot_probe": primary_eval["lat_slot_probe"],
        "doc_nlls": primary_eval["doc_nlls"],
        "doc_tokens": primary_eval["doc_tokens"],
    }
    if rank == 0:
        _atomic_write_json(arm_dir / "arm_result.json", result)
    return result


# ---------------------------------------------------------------------------
# Scoreboard Builder (JSON + Markdown)
# ---------------------------------------------------------------------------


def build_tournament_scoreboard(
    arm_results: Dict[str, Dict[str, Any]],
    *,
    baseline_arm: str = "0",
    baseline_seed_noise_nats: float = 0.002,
    seed: int = 2026,
) -> Tuple[Dict[str, Any], str]:
    """Compare every arm against Arm 0 with paired bootstrap CIs, efficiency W, and Keep/Kill gates."""
    base = arm_results.get(baseline_arm)
    entries: Dict[str, Any] = {}

    for name, res in arm_results.items():
        if base is None or name == baseline_arm:
            entries[name] = {
                "arm": name,
                "overall_nll": res["overall_nll"],
                "overall_ppl": res["overall_ppl"],
                "top5_hard_nll": res["top5_hard_nll"],
                "rare_entity_nll": res["rare_entity_nll"],
                "g_deep": res["g_deep"],
                "tok_per_sec": res["tok_per_sec"],
                "peak_reserved_gib": res["peak_reserved_gib"],
                "num_alloc_retries": res["num_alloc_retries"],
                "decision": "CONTROL",
            }
            continue

        boot = paired_doc_cluster_bootstrap_ci(
            base["doc_nlls"],
            res["doc_nlls"],
            base["doc_tokens"],
            n_bootstrap=2000,
            seed=seed,
        )
        res_with_ci = dict(res)
        res_with_ci["bootstrap_ci"] = boot
        gate = evaluate_tournament_gates(
            name,
            base,
            res_with_ci,
            target_metric=str(res["arm_spec"].get("target_metric", "overall")),
            baseline_seed_noise_nats=baseline_seed_noise_nats,
        )
        eff = compute_all_in_wall_clock_efficiency(
            s_tok=max(0.1, 1.0 + boot["point_delta_nats"] * 10.0),
            n_c=max(1.0, float(res["tokens_processed"])),
            r_0=max(1e-3, float(base["tok_per_sec"])),
            r_c=max(1e-3, float(res["tok_per_sec"])),
            t_prep_sec=float(res.get("prep_time_sec", 0.0)),
        )
        entries[name] = {
            "arm": name,
            "overall_nll": res["overall_nll"],
            "overall_ppl": res["overall_ppl"],
            "overall_delta_nats": boot["point_delta_nats"],
            "bootstrap_ci_95": [boot["ci_low"], boot["ci_high"]],
            "significant_positive": boot["significant_positive"],
            "top5_hard_nll": res["top5_hard_nll"],
            "rare_entity_nll": res["rare_entity_nll"],
            "g_deep": res["g_deep"],
            "tok_per_sec": res["tok_per_sec"],
            "throughput_ratio": eff["throughput_ratio"],
            "wall_clock_efficiency_W": eff["wall_clock_efficiency_W"],
            "peak_reserved_gib": res["peak_reserved_gib"],
            "num_alloc_retries": res["num_alloc_retries"],
            "gate": gate,
            "decision": gate["decision"],
        }

    scoreboard = {
        "schema_version": "core0_force_multiplier_tournament_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "baseline_arm": baseline_arm,
        "arms": entries,
    }

    lines = [
        "# Core0-500M Pre-Phase-2 Force-Multiplier Tournament Scoreboard",
        "",
        "| Arm | Overall NLL | Delta NLL (95% CI) | Top-5% NLL | Rare NLL | G_deep | tok/s | Peak VRAM | Retries | Verdict |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for name, e in entries.items():
        if name == baseline_arm:
            ci_str = "control"
        else:
            ci = e["bootstrap_ci_95"]
            ci_str = f"{e['overall_delta_nats']:+.5f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"
        lines.append(
            f"| `{name}` | {e['overall_nll']:.5f} | {ci_str} | {e['top5_hard_nll']:.5f} | "
            f"{e['rare_entity_nll']:.5f} | {e['g_deep']:.5f} | {e['tok_per_sec']:,.1f} | "
            f"{e['peak_reserved_gib']:.2f} GiB | {e['num_alloc_retries']} | **{e['decision']}** |"
        )
    lines.append("")
    return scoreboard, "\n".join(lines)


def run_tournament(args: argparse.Namespace) -> Dict[str, Any]:
    check_rocm_allocator_env_safety(force_cpu=bool(args.force_cpu))
    rank, _, world_size, device, is_dist = _init_dist(force_cpu=bool(args.force_cpu))
    try:
        preset = get_m3_preset(args.preset)
        if args.micro_batch_size is not None:
            preset.micro_batch_size = int(args.micro_batch_size)
        if args.seq_len is not None:
            preset.seq_len = int(args.seq_len)
        if args.grad_accum_steps is not None:
            preset.grad_accum_steps = int(args.grad_accum_steps)
        if args.chunk_ce_size is not None:
            preset.chunk_ce_size = int(args.chunk_ce_size)
        if args.engram_rows_per_head is not None:
            preset.engram_rows_per_head = int(args.engram_rows_per_head)
        if args.vocab_size is not None:
            preset.vocab_size = int(args.vocab_size)

        work_dir = Path(args.work_dir)
        if rank == 0:
            work_dir.mkdir(parents=True, exist_ok=True)
        if is_dist:
            dist.barrier()

        source_ckpt = Path(args.source_ckpt) if args.source_ckpt else None
        eval_r_values = tuple(int(x.strip()) for x in str(args.eval_r_values).split(",") if x.strip())

        # Freeze Baseline-0 hard-token masks ONCE before running any arm
        if source_ckpt is not None and (source_ckpt.is_file() or (source_ckpt / "trainer_state.pt").is_file()):
            ref_trunk, ref_eng, _ = load_core0_checkpoint_universal(source_ckpt, device=device)
        else:
            ref_trunk, ref_eng, _ = build_core0_trunk_and_tier1(
                preset, device=device, canon_lut=None, seed=int(args.seed)
            )
        dev_loader = DevLockedLoader(Path(args.shard_dir), vocab_size=ref_trunk.config.vocab_size)
        eval_batches = collect_eval_batches(
            dev_loader,
            vocab_size=ref_trunk.config.vocab_size,
            seq_len=int(args.eval_seq_len),
            batch_size=int(args.eval_batch_size),
            max_tokens_per_pillar=int(args.max_eval_tokens_per_pillar),
        )
        frozen_masks = freeze_baseline_hard_token_masks(
            ref_trunk,
            ref_eng,
            eval_batches,
            device=device,
            num_loops=2,
            chunk_ce_size=int(preset.chunk_ce_size),
        )
        del ref_trunk, ref_eng

        arm_names = [a.strip() for a in str(args.arm).split(",") if a.strip()]
        custom_overrides: Dict[str, Any] = {}
        if args.enable_ema is not None:
            custom_overrides["enable_ema"] = bool(args.enable_ema)
        if args.ema_start_after_tokens is not None:
            custom_overrides["ema_start_after_tokens"] = int(args.ema_start_after_tokens)
        if args.ema_update_every_steps is not None:
            custom_overrides["ema_update_every_steps"] = int(args.ema_update_every_steps)
        if args.z_loss_weight is not None:
            custom_overrides["z_loss_weight"] = float(args.z_loss_weight)
        if args.exempt_bus_abi_wd is not None:
            custom_overrides["exempt_bus_abi_wd"] = bool(args.exempt_bus_abi_wd)
        if args.enable_cold_row_engram is not None:
            custom_overrides["enable_cold_row_engram"] = bool(args.enable_cold_row_engram)
        if args.enable_causal_zpd is not None:
            custom_overrides["enable_causal_zpd"] = bool(args.enable_causal_zpd)
        if args.enable_prehead_skip is not None:
            custom_overrides["enable_prehead_skip"] = bool(args.enable_prehead_skip)
        if args.enable_d1_seq_r is not None:
            custom_overrides["enable_d1_seq_r"] = bool(args.enable_d1_seq_r)
        if args.enable_d2_tok_r is not None:
            custom_overrides["enable_d2_tok_r"] = bool(args.enable_d2_tok_r)
        if args.enable_mtp2 is not None:
            custom_overrides["enable_mtp2"] = bool(args.enable_mtp2)
        if args.enable_f1_lat_mask is not None:
            custom_overrides["enable_f1_lat_mask"] = bool(args.enable_f1_lat_mask)

        arm_results: Dict[str, Dict[str, Any]] = {}
        for arm_name in arm_names:
            # Apply explicit CLI overrides cleanly (never override Arm 0 control toggles unless custom!)
            eff_overrides = custom_overrides if (arm_name != "0" or len(arm_names) == 1) else {}
            spec = resolve_arm_spec(arm_name, overrides=eff_overrides, d_variant=str(args.d_variant))
            if rank == 0:
                print(
                    f"[tournament] Running Arm {spec.name!r} (wall_clock={args.wall_clock_seconds}s, "
                    f"max_steps={args.max_steps}, world_size={world_size})",
                    flush=True,
                )
            res = run_single_tournament_arm(
                spec,
                source_ckpt=source_ckpt,
                shard_dir=Path(args.shard_dir),
                work_dir=work_dir,
                preset=preset,
                eval_batches=eval_batches,
                frozen_masks=frozen_masks,
                wall_clock_seconds=float(args.wall_clock_seconds),
                max_steps=int(args.max_steps),
                milestone_interval_sec=float(args.milestone_interval_sec),
                iso_token_checkpoint=int(args.iso_token_checkpoint),
                constant_lr=args.constant_lr,
                engram_lr=args.engram_lr,
                eval_r_values=eval_r_values,
                eod_doc_masking=bool(args.eod_doc_masking),
                use_amp_bf16=bool(args.amp_bf16),
                seed=int(args.seed),
                rank=rank,
                world_size=world_size,
                device=device,
                is_dist=is_dist,
            )
            arm_results[spec.name] = res

        baseline_key = "0" if "0" in arm_results else arm_names[0]
        scoreboard, md_table = build_tournament_scoreboard(
            arm_results,
            baseline_arm=baseline_key,
            baseline_seed_noise_nats=float(args.baseline_seed_noise),
            seed=int(args.seed),
        )
        if rank == 0:
            _atomic_write_json(work_dir / "tournament_scoreboard.json", scoreboard)
            (work_dir / "tournament_scoreboard.md").write_text(md_table + "\n", encoding="utf-8")
            print(md_table, flush=True)
        return {"scoreboard": scoreboard, "markdown": md_table, "arm_results": arm_results}
    finally:
        if is_dist and dist.is_initialized():
            dist.destroy_process_group()


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Core0-500M Pre-Phase-2 Force-Multiplier Iso-Wall-Clock Tournament Runner."
    )
    p.add_argument(
        "--arm",
        type=str,
        default="0",
        help="Arm or comma-separated arms: 0, A, B, C, D1, D2, E, F1, ABC, ACE, ABCD, custom",
    )
    p.add_argument("--d-variant", choices=("D1", "D2"), default="D2")
    p.add_argument("--source-ckpt", type=str, default="", help="PilotBase checkpoint dir or trainer_state.pt")
    p.add_argument("--shard-dir", type=Path, default=Path(os.environ.get("CORE0_SHARD_DIR", "shards")))
    p.add_argument(
        "--work-dir",
        type=Path,
        default=Path(os.environ.get("CORE0_WORK_DIR", "force_multiplier_tournament")),
    )
    p.add_argument("--preset", choices=("core0_500m", "tiny_cpu_test"), default="core0_500m")
    p.add_argument("--wall-clock-seconds", type=float, default=7200.0, help="Strict iso-time budget (default 2.00h=7200s)")
    p.add_argument("--max-steps", type=int, default=0, help="Optional step cap override for tiny CPU smoke tests")
    p.add_argument("--milestone-interval-sec", type=float, default=900.0, help="15m milestone checkpoints (0=off)")
    p.add_argument("--iso-token-checkpoint", type=int, default=0, help="Optional fixed iso-token checkpoint trigger")
    p.add_argument("--constant-lr", type=float, default=None, help="Constant plateau LR (zero premature decay!)")
    p.add_argument("--engram-lr", type=float, default=None)
    p.add_argument("--micro-batch-size", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--grad-accum-steps", type=int, default=None)
    p.add_argument("--chunk-ce-size", type=int, default=None)
    p.add_argument("--engram-rows-per-head", type=int, default=None)
    p.add_argument("--vocab-size", type=int, default=None)
    p.add_argument("--eval-seq-len", type=int, default=512)
    p.add_argument("--eval-batch-size", type=int, default=4)
    p.add_argument("--max-eval-tokens-per-pillar", type=int, default=32_768)
    p.add_argument("--eval-r-values", type=str, default="1,2,4,8")
    p.add_argument("--baseline-seed-noise", type=float, default=0.002)
    p.add_argument("--eod-doc-masking", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--amp-bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--force-cpu", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=2026)

    # Explicit boolean flags for arbitrary A+B stacking / custom arms
    p.add_argument("--enable-ema", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--ema-start-after-tokens", type=int, default=None)
    p.add_argument("--ema-update-every-steps", type=int, default=None)
    p.add_argument("--z-loss-weight", type=float, default=None)
    p.add_argument("--exempt-bus-abi-wd", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--enable-cold-row-engram", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--enable-causal-zpd", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--enable-prehead-skip", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--enable-d1-seq-r", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--enable-d2-tok-r", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--enable-mtp2", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--enable-f1-lat-mask", action=argparse.BooleanOptionalAction, default=None)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    run_tournament(args)


if __name__ == "__main__":
    main()
