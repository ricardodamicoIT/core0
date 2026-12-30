# SPDX-License-Identifier: Apache-2.0
"""Production Core 0 Stage C3 (M3) Core0-500M 2x R9700 Nightly WSD Training Harness.

Dual-Audit Hardened Architecture & Locked Recipe:
  - Trunk: Core0-500M (2+4+2 Looped Trunk, H=2304, D_ff=6144, 16Q:4KVx128, V=65,536,
           Prelude-Pure R=2) + LOCKED Arm F3 Tier-1 Engram (Post-Prelude Layer-2 +
           20-Head Context Gate + 4x8d + Offline Cross-Doc df>=3 Static 1-bit Bloom).
  - Phase 1 (0 -> --phase2-start-tokens, default 5B): Dense Core0-500M + Arm F3 Tier-1
           Engram foundation (WSD warmup -> plateau, beta2=0.95, decoupled clips).
  - Phase 2 (>= --phase2-start-tokens): Zero-copy, zero-NCCL-broadcast live transition
           into locked Arm C-v2 v3.1 Tandem WSD ({prose, programming, stem} starter
           sidecars + 2x 180-deg staggered 4E top-1 ephemeral sidecars,
           live_cast_ratio=0.25, cast_tau_quantile=0.80, 1/n_sc_micro grad norm,
           active-token ephemeral lifecycle with >= 3x warmup_active_steps guard and
           lifecycle_tokens/2 > min_active_steps * tok_per_step, 20% Universal Core
           control-token KL anchor, 15% turn-scoped e_null with kb_override_blend=0.95,
           BusRMSClamp, <bos>/system-header zero-mask).
  - Multi-GPU DDP + ZeRO-1: torchrun --nproc_per_node=2 (nccl on ROCm GPU / gloo on CPU)
           with explicit coalesced dense grad all_reduce, ZeroRedundancyOptimizer(AdamW),
           and single-load authoritative trainer_state.pt resume (zero torn metadata,
           zero 2x host-RAM spike).
  - ROCm gfx1201 Safety: rejects expandable_segments:True across PYTORCH_ALLOC_CONF,
           PYTORCH_HIP_ALLOC_CONF, and PYTORCH_CUDA_ALLOC_CONF before GPU init; never
           calls empty_cache(); asserts num_alloc_retries == 0 and peak_reserved <= 30.2 GiB;
           supports --require-gpu and --expected-pci-bus-id hardware isolation checks;
           dumps diagnostic JSON on NaN/Inf abort without hanging peer DDP collectives;
           synchronizes periodic saves, SIGTERM, SIGINT, and --deadline-epoch via all_reduce.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import resource
import signal
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist

if __package__ in (None, ""):
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    _PARENT_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
    if _PARENT_DIR not in sys.path:
        sys.path.insert(0, _PARENT_DIR)

from core0_lab.pack_forge.engram_multihead import MultiHeadEngramTable
from core0_lab.pack_forge.rezero_moe_sidecar import DualHookMoESidecar, SidecarConfig
from core0_lab.pack_forge.trunk_backbone import Core0LoopedTrunk
from core0_lab.tandem_wsd.bus_v31 import (
    BusV31Config,
    BusV31SidecarWrapper,
    CausalTurnCastRouter,
    StaggeredEphemeralScheduler,
    StaticMultiPackBusDispatcher,
    create_arm_f3_trunk_config,
    create_fresh_tier2_engram,
    create_staggered_ephemeral_sidecars,
)
from core0_lab.tandem_wsd.wsd_trainer import (
    TandemWSDConfig,
    TandemWSDTrainer,
    WSDScheduleConfig,
    _restore_engram_state,
    check_rocm_gfx1201_memory_guard,
    load_atomic_checkpoint,
    save_atomic_checkpoint,
)

from core0_lab.m3_train.arm_f3_bloom import (
    build_arm_f3_tier1_engram_from_bloom,
    load_canonical_lut,
)
from core0_lab.m3_train.shard_loader import (
    DEFAULT_PHASE1_MIXTURE,
    DEFAULT_PHASE2_MIXTURE,
    EPHEMERAL_DOMAINS,
    M3ShardStreamManager,
    PRIMARY_PILLARS,
    parse_mixture_override,
)

STARTER_DOMAINS: Tuple[str, ...] = ("prose", "programming", "stem")
DEFAULT_SHARD_DIR = Path("/srv/ai/core0_m3_shards")
DEFAULT_CKPT_DIR = Path("/srv/ai/core0_m3_checkpoints")
DEFAULT_CANON_LUT = (
    Path(__file__).resolve().parent.parent / "tokenizer_64k" / "code_safe_canonical_lut.bin"
)


# ---------------------------------------------------------------------------
# 1. Presets & ROCm gfx1201 Safety Checks
# ---------------------------------------------------------------------------


@dataclass
class M3Preset:
    name: str
    trunk_preset: str
    vocab_size: int
    grad_ckpt: bool
    micro_batch_size: int
    seq_len: int
    grad_accum_steps: int
    num_loops: int
    chunk_ce_size: int
    engram_rows_per_head: int
    tier2_rows_per_head: int
    tier2_bloom_counters: int
    starter_num_experts: int
    starter_top_k: int
    starter_d_ff: int
    ephemeral_d_ff: int
    trunk_lr: float
    engram_lr: float
    warmup_steps: int
    sidecar_warmup_active_steps: int
    ephemeral_warmup_active_steps: int
    ephemeral_lifecycle_tokens: int
    ephemeral_min_active_steps: int
    cast_warmup_offset_tokens: int
    live_cast_offset_tokens: int
    max_reserved_gib: float


def get_m3_preset(name: str) -> M3Preset:
    if name == "core0_500m":
        return M3Preset(
            name="core0_500m",
            trunk_preset="core0_500m",
            vocab_size=65_536,
            grad_ckpt=True,
            micro_batch_size=4,
            seq_len=2048,
            grad_accum_steps=8,
            num_loops=2,
            chunk_ce_size=512,
            engram_rows_per_head=524_288,  # 16x524K x 8d: ~50 MiB INT4 export / ~136 MiB live INT8+RMSProp
            tier2_rows_per_head=65_536,
            tier2_bloom_counters=1 << 24,  # 4 MB/order (16 MB total per pack)
            starter_num_experts=16,
            starter_top_k=2,
            starter_d_ff=512,
            ephemeral_d_ff=512,
            trunk_lr=6e-4,
            engram_lr=1.5e-2,
            warmup_steps=2000,
            sidecar_warmup_active_steps=500,
            ephemeral_warmup_active_steps=500,
            # Carbon P1-2: per-slot active tokens (2.5B global * 10% / 2 slots = 125M;
            # half-lifecycle 62.5M >> 1500 * 16,376 ~ 24.6M -> preserves true 180-deg stagger!)
            ephemeral_lifecycle_tokens=125_000_000,
            ephemeral_min_active_steps=1500,
            cast_warmup_offset_tokens=0,
            live_cast_offset_tokens=1_000_000_000,
            max_reserved_gib=30.2,
        )
    if name == "tiny_cpu_test":
        return M3Preset(
            name="tiny_cpu_test",
            trunk_preset="tiny_test",
            vocab_size=65_536,
            grad_ckpt=False,
            micro_batch_size=2,
            seq_len=64,
            grad_accum_steps=4,
            num_loops=2,
            chunk_ce_size=64,
            engram_rows_per_head=128,
            tier2_rows_per_head=64,
            tier2_bloom_counters=4096,
            starter_num_experts=4,
            starter_top_k=1,
            starter_d_ff=64,
            ephemeral_d_ff=64,
            trunk_lr=1e-3,
            engram_lr=1.5e-2,
            warmup_steps=4,
            sidecar_warmup_active_steps=2,
            ephemeral_warmup_active_steps=2,
            # Half-lifecycle 2048 > 6 * 256 = 1536 -> true 180-deg stagger even on 2 ranks!
            ephemeral_lifecycle_tokens=4096,
            ephemeral_min_active_steps=6,
            cast_warmup_offset_tokens=0,
            live_cast_offset_tokens=512,
            max_reserved_gib=30.2,
        )
    raise ValueError(f"Unknown M3 preset: {name!r} (expected 'core0_500m' or 'tiny_cpu_test')")


def check_rocm_allocator_env_safety(*, force_cpu: bool = False) -> None:
    """Reject unsafe ROCm gfx1201 allocator env vars BEFORE CUDA/HIP init (AGENTS.md)."""
    if force_cpu:
        return
    for env_key in ("PYTORCH_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
        val = os.environ.get(env_key, "")
        if "expandable_segments:true" in val.lower().replace(" ", ""):
            raise RuntimeError(
                f"ROCm gfx1201 safety violation: {env_key}={val!r} enables expandable_segments, "
                "which triggers KFD hipFree page-unmap faults on R9700! Remove expandable_segments:True."
            )


def assert_gpu_hardware_isolation(
    device: torch.device,
    *,
    require_gpu: bool = False,
    expected_pci_bus_id: int = -1,
) -> Optional[Dict[str, Any]]:
    """Verify GPU availability (when --require-gpu) and optional PCI bus ID isolation."""
    if require_gpu and (device.type != "cuda" or not torch.cuda.is_available()):
        raise RuntimeError(
            "HARD GPU GUARD FAILED: --require-gpu was set but torch.cuda.is_available() is False! "
            "Check Docker --device=/dev/kfd, --device=/dev/dri/renderD*, and numeric --group-add GIDs."
        )
    if expected_pci_bus_id < 0:
        return None
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("GPU required when --expected-pci-bus-id >= 0!")
    props = torch.cuda.get_device_properties(device)
    pci_domain = int(getattr(props, "pci_domain_id", -1))
    pci_bus = int(getattr(props, "pci_bus_id", -1))
    pci_dev = int(getattr(props, "pci_device_id", -1))
    pci_str = f"{pci_domain:04x}:{pci_bus:02x}:{pci_dev:02x}.0"
    if pci_domain != 0 or pci_bus != expected_pci_bus_id or pci_dev != 0:
        raise RuntimeError(
            f"HARD ISOLATION ABORT: expected PCI 0000:{expected_pci_bus_id:02x}:00.0, "
            f"but {device} is {pci_str} ({props.name})! Refusing to touch wrong GPU."
        )
    return {
        "device_name": props.name,
        "gcn_arch": str(getattr(props, "gcnArchName", "unknown")),
        "pci_bdf": pci_str,
        "total_memory_mb": int(props.total_memory // (1024 * 1024)),
    }


def _canonicalize_mixture_scheduler(sched: Any) -> None:
    """Sort MixtureRampScheduler internal weight dicts so key order is PYTHONHASHSEED-invariant across DDP ranks."""
    sched._start_weights = {k: sched._start_weights[k] for k in sorted(sched._start_weights.keys())}
    sched._target_weights = {k: sched._target_weights[k] for k in sorted(sched._target_weights.keys())}
    sched._start_tags = {k: sched._start_tags[k] for k in sorted(sched._start_tags.keys())}
    sched._target_tags = {k: sched._target_tags[k] for k in sorted(sched._target_tags.keys())}


# ---------------------------------------------------------------------------
# 2. Model & Phase-1 / Phase-2 Construction Helpers
# ---------------------------------------------------------------------------


def build_core0_trunk_and_tier1(
    preset: M3Preset,
    *,
    device: torch.device,
    canon_lut: Optional[torch.Tensor],
    canon_lut_path: Optional[Path] = None,
    arm_f3_bloom_path: Optional[Path] = None,
    bloom_specs: Optional[Dict[str, Dict[str, int]]] = None,
    seed: int = 2026,
) -> Tuple[Core0LoopedTrunk, MultiHeadEngramTable, Dict[str, Any]]:
    """Construct Core0 trunk + locked Arm F3 Tier-1 Engram deterministically."""
    torch.manual_seed(int(seed))
    use_ckpt = bool(preset.grad_ckpt) if device.type == "cuda" else False
    tcfg = create_arm_f3_trunk_config(preset.trunk_preset, grad_ckpt=use_ckpt)
    tcfg.vocab_size = int(preset.vocab_size)
    trunk = Core0LoopedTrunk(tcfg).to(device)

    tier1, bloom_info = build_arm_f3_tier1_engram_from_bloom(
        vocab_size=preset.vocab_size,
        rows_per_head=preset.engram_rows_per_head,
        canon_lut=canon_lut,
        canon_lut_path=canon_lut_path,
        bloom_bin_path=arm_f3_bloom_path,
        bloom_specs=bloom_specs,
        fallback_bloom_counters=min(1 << 16, max(1024, preset.engram_rows_per_head * 8)),
        fallback_bloom_hashes=3,
    )
    tier1 = tier1.to(device)
    return trunk, tier1, bloom_info


def build_phase2_components(
    preset: M3Preset,
    trunk: Core0LoopedTrunk,
    *,
    device: torch.device,
    canon_lut: Optional[torch.Tensor],
    ephemeral_domain_pool: Tuple[str, ...] = EPHEMERAL_DOMAINS,
    kb_override_blend: float = 0.95,
    seed: int = 2026,
) -> Tuple[
    Dict[str, BusV31SidecarWrapper],
    Dict[str, MultiHeadEngramTable],
    List[BusV31SidecarWrapper],
    List[MultiHeadEngramTable],
    StaggeredEphemeralScheduler,
    CausalTurnCastRouter,
    StaticMultiPackBusDispatcher,
]:
    """Construct locked Arm C-v2 v3.1 Phase-2 sidecars, Tier-2 Engrams, Ephemeral & CAST.

    Uses ``torch.random.fork_rng`` covering both CPU and active CUDA device so
    Phase-2 construction NEVER perturbs either CPU or GPU global RNG states!
    """
    fork_devices = [device.index if device.index is not None else 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices, enabled=True):
        torch.manual_seed(int(seed) + 77_001)
        abi = trunk.config.to_bus_abi()

        starter_sidecars: Dict[str, BusV31SidecarWrapper] = {}
        starter_engrams: Dict[str, MultiHeadEngramTable] = {}
        for s_name in STARTER_DOMAINS:
            sc_cfg = SidecarConfig(
                abi=abi,
                num_experts=preset.starter_num_experts,
                top_k=preset.starter_top_k,
                d_ff=preset.starter_d_ff,
                fixed_alpha=1.0,
                wing_dropout=0.0,
                loop_pinned_routing=True,
                use_engram_context_gate=True,
                engram_num_subheads=20,
            )
            bus_cfg = BusV31Config(
                prepopulated_engram=False,
                warmup_active_steps=preset.sidecar_warmup_active_steps,
                tau_core=0.50,
                tau_coda=0.65,
                enable_rms_clamp=True,
                enable_turn_jitter=True,
                is_ephemeral=False,
                enforce_bos_sys_zero_mask=True,
            )
            starter_sidecars[s_name] = BusV31SidecarWrapper(
                DualHookMoESidecar(sc_cfg), bus_cfg, name=s_name
            ).to(device)
            starter_engrams[s_name] = create_fresh_tier2_engram(
                vocab_size=preset.vocab_size,
                num_heads=4,
                head_dim=8,
                rows_per_head=preset.tier2_rows_per_head,
                bloom_counters=preset.tier2_bloom_counters,
                bloom_hashes=3,
                bloom_threshold=3,
                kb_override_blend=kb_override_blend,
                canon_lut=canon_lut,
            ).to(device)

        eph_a, eph_b = create_staggered_ephemeral_sidecars(
            abi,
            d_ff=preset.ephemeral_d_ff,
            use_engram_context_gate=True,
            engram_num_subheads=20,
            warmup_active_steps=preset.ephemeral_warmup_active_steps,
            tau_core=0.50,
            tau_coda=0.65,
            prepopulated_engram=False,
        )
        ephemeral_slots = [eph_a.to(device), eph_b.to(device)]
        ephemeral_engrams = [
            create_fresh_tier2_engram(
                vocab_size=preset.vocab_size,
                num_heads=4,
                head_dim=8,
                rows_per_head=preset.tier2_rows_per_head,
                bloom_counters=preset.tier2_bloom_counters,
                bloom_hashes=3,
                bloom_threshold=3,
                kb_override_blend=kb_override_blend,
                canon_lut=canon_lut,
            ).to(device)
            for _ in range(2)
        ]

        eph_pool = tuple(ephemeral_domain_pool) if ephemeral_domain_pool else EPHEMERAL_DOMAINS
        ephemeral_scheduler = StaggeredEphemeralScheduler(
            ephemeral_slots,
            domain_pool=eph_pool,
            lifecycle_tokens=preset.ephemeral_lifecycle_tokens,
            use_active_tokens=True,
            min_active_steps_before_reset=max(
                preset.ephemeral_min_active_steps,
                3 * preset.ephemeral_warmup_active_steps,
            ),
        )

        cast_router = CausalTurnCastRouter(
            hidden_size=trunk.config.hidden_size,
            num_packs=len(STARTER_DOMAINS),
            num_sub_prototypes=8,
            top_k=2,
            ema_decay=0.995,
            init_tau=0.25,
            tau_slack=0.10,
        ).to(device)

        dispatcher = StaticMultiPackBusDispatcher(
            [starter_sidecars[k] for k in STARTER_DOMAINS],
            tau_core=0.50,
            tau_coda=0.65,
            enable_rms_clamp=True,
            enforce_bos_sys_zero_mask=True,
        ).to(device)

        return (
            starter_sidecars,
            starter_engrams,
            ephemeral_slots,
            ephemeral_engrams,
            ephemeral_scheduler,
            cast_router,
            dispatcher,
        )


def _make_trainer_config(
    preset: M3Preset,
    *,
    phase2_start_tokens: int,
    use_zero1: bool,
    seed: int,
) -> TandemWSDConfig:
    sched = WSDScheduleConfig(
        trunk_lr=preset.trunk_lr,
        sidecar_lr_mult=1.5,
        engram_lr=preset.engram_lr,
        warmup_steps=preset.warmup_steps,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
    )
    return TandemWSDConfig(
        schedule=sched,
        grad_accum_steps=preset.grad_accum_steps,
        num_loops=preset.num_loops,
        chunk_ce_size=preset.chunk_ce_size,
        max_norm_embed=1.0,
        max_norm_trunk=1.0,
        max_norm_sidecar=1.0,
        ctrl_kl_top_k=64,
        ctrl_kl_weight=0.1,
        e_null_override_prob=0.15,
        sidecar_attach_tokens=int(phase2_start_tokens),
        cast_warmup_tokens=int(phase2_start_tokens) + int(preset.cast_warmup_offset_tokens),
        live_cast_tokens=int(phase2_start_tokens) + int(preset.live_cast_offset_tokens),
        live_cast_ratio=0.25,
        cast_tau_quantile=0.80,
        normalize_sidecar_grad_by_active_microbatches=True,
        lb_gamma=1e-3,
        engram_beta2=0.999,
        engram_grad_clip=1.0,
        use_zero1=bool(use_zero1),
        max_reserved_gib=preset.max_reserved_gib,
        universal_sidecar_attach_prob=0.20,
        seed=int(seed),
    )


def build_trainer_for_phase(
    phase_mode: str,
    preset: M3Preset,
    *,
    trunk: Core0LoopedTrunk,
    tier1_engram: MultiHeadEngramTable,
    device: torch.device,
    canon_lut: Optional[torch.Tensor],
    phase2_start_tokens: int,
    use_zero1: bool,
    use_amp_bf16: bool,
    seed: int,
    ephemeral_domain_pool: Tuple[str, ...] = EPHEMERAL_DOMAINS,
    initial_mixture: Optional[Dict[str, float]] = None,
    kb_override_blend: float = 0.95,
    process_group: Optional[object] = None,
) -> TandemWSDTrainer:
    """Build ``TandemWSDTrainer`` configured for Phase 1 (dense+Arm F3) or Phase 2 (Arm C-v2)."""
    tcfg = _make_trainer_config(
        preset,
        phase2_start_tokens=phase2_start_tokens,
        use_zero1=use_zero1,
        seed=seed,
    )
    if phase_mode == "phase1":
        mix = dict(sorted((initial_mixture or DEFAULT_PHASE1_MIXTURE).items()))
        tr = TandemWSDTrainer(
            trunk=trunk,
            tier1_engram=tier1_engram,
            starter_sidecars={},
            starter_engrams={},
            config=tcfg,
            initial_mixture=mix,
            device=device,
            use_amp_bf16=use_amp_bf16,
            process_group=process_group,
        )
        _canonicalize_mixture_scheduler(tr.mixture_scheduler)
        return tr
    if phase_mode == "phase2":
        (
            starter_sidecars,
            starter_engrams,
            ephemeral_slots,
            ephemeral_engrams,
            ephemeral_scheduler,
            cast_router,
            dispatcher,
        ) = build_phase2_components(
            preset,
            trunk,
            device=device,
            canon_lut=canon_lut,
            ephemeral_domain_pool=ephemeral_domain_pool,
            kb_override_blend=kb_override_blend,
            seed=seed,
        )
        mix = dict(sorted((initial_mixture or DEFAULT_PHASE2_MIXTURE).items()))
        tr = TandemWSDTrainer(
            trunk=trunk,
            tier1_engram=tier1_engram,
            starter_sidecars=starter_sidecars,
            starter_engrams=starter_engrams,
            config=tcfg,
            initial_mixture=mix,
            device=device,
            ephemeral_slots=ephemeral_slots,
            ephemeral_engrams=ephemeral_engrams,
            ephemeral_scheduler=ephemeral_scheduler,
            cast_router=cast_router,
            dispatcher=dispatcher,
            use_amp_bf16=use_amp_bf16,
            process_group=process_group,
        )
        _canonicalize_mixture_scheduler(tr.mixture_scheduler)
        return tr
    raise ValueError(f"Unknown phase_mode: {phase_mode!r}")


# ---------------------------------------------------------------------------
# 3. Atomic Checkpoint Directory (latest/) & Single-Load Authoritative Resume
# ---------------------------------------------------------------------------


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    dir_fd = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)
    return path


def _assert_zero_tmp_files(directory: Path) -> None:
    leftovers = [p.name for p in directory.rglob("*") if ".tmp" in p.name]
    if leftovers:
        raise RuntimeError(f"Leftover .tmp files found in {directory}: {leftovers}")


def save_m3_latest_checkpoint(
    latest_dir: Path,
    trainer: TandemWSDTrainer,
    shard_mgr: M3ShardStreamManager,
    *,
    preset: M3Preset,
    phase_mode: str,
    phase2_start_tokens: int,
    bloom_info: Dict[str, Any],
    kb_override_blend: float,
    run_telemetry: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Cooperatively build & atomically write ``checkpoint_dir/latest/{trainer_state.pt,metadata.json}``."""
    payload = trainer.build_checkpoint_payload()

    local_shard_state = shard_mgr.state_dict()
    if trainer.sync_ddp:
        per_rank_shards: List[Optional[Dict[str, Any]]] = [None for _ in range(trainer.world_size)]
        dist.all_gather_object(per_rank_shards, local_shard_state, group=trainer.process_group)
    else:
        per_rank_shards = [local_shard_state]

    payload["m3_meta"] = {
        "schema_version": "1.0.0",
        "preset": asdict(preset),
        "phase_mode": phase_mode,
        "phase2_start_tokens": int(phase2_start_tokens),
        "kb_override_blend": float(kb_override_blend),
        "bloom_info": bloom_info,
        "trunk_config": asdict(trainer.trunk.config),
        "tier1_engram_config": asdict(trainer.tier1_engram.config) if trainer.tier1_engram is not None else None,
        "ephemeral_domain_pool": (
            list(trainer.ephemeral_scheduler.domain_pool)
            if trainer.ephemeral_scheduler is not None
            else list(shard_mgr.ephemeral_domains or EPHEMERAL_DOMAINS)
        ),
        "per_rank_shard_states": per_rank_shards,
        "run_telemetry": dict(run_telemetry),
    }

    meta_out: Optional[Dict[str, Any]] = None
    if not trainer.sync_ddp or trainer.rank == 0:
        latest_dir.mkdir(parents=True, exist_ok=True)
        state_path = latest_dir / "trainer_state.pt"
        save_atomic_checkpoint(state_path, payload)
        state_sha = _sha256_file(state_path)
        state_bytes = state_path.stat().st_size

        meta_out = {
            "schema_version": "1.0.0",
            "saved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "step": int(trainer.global_step),
            "total_tokens": int(trainer.total_tokens),
            "phase_mode": phase_mode,
            "phase2_start_tokens": int(phase2_start_tokens),
            "kb_override_blend": float(kb_override_blend),
            "world_size": int(trainer.world_size),
            "preset": asdict(preset),
            "trunk_config": asdict(trainer.trunk.config),
            "tier1_engram_config": (
                asdict(trainer.tier1_engram.config) if trainer.tier1_engram is not None else None
            ),
            "bloom_info": bloom_info,
            "mixture_weights": trainer.mixture_scheduler.weights_at_step(max(1, trainer.global_step)),
            "has_sidecars": bool(len(trainer.all_sidecars) > 0),
            "sidecar_names": list(trainer.all_sidecars.keys()),
            "cumulative_sidecar_tokens": dict(trainer.cumulative_sidecar_tokens),
            "run_telemetry": dict(run_telemetry),
            "trainer_state_file": "trainer_state.pt",
            "trainer_state_bytes": int(state_bytes),
            "trainer_state_sha256": state_sha,
        }
        _atomic_write_json(latest_dir / "metadata.json", meta_out)
        _assert_zero_tmp_files(latest_dir)

    if trainer.sync_ddp:
        dist.barrier(group=trainer.process_group)
    return meta_out


def _load_checkpoint_dict_into_trainer(trainer: TandemWSDTrainer, ck: Dict[str, Any]) -> None:
    """Restore an already-loaded checkpoint dict into ``trainer`` (avoids 2x 16 GiB torch.load!)."""
    trainer.global_step = int(ck["global_step"])
    trainer.total_tokens = int(ck["total_tokens"])
    saved_sc_toks = ck.get("cumulative_sidecar_tokens")
    if isinstance(saved_sc_toks, dict):
        for name in trainer.all_sidecars:
            trainer.cumulative_sidecar_tokens[name] = int(saved_sc_toks.get(name, 0))
    trainer.cast_live_non_bos_tokens = int(ck.get("cast_live_non_bos_tokens", 0))
    trainer.cast_live_abstain_tokens = int(ck.get("cast_live_abstain_tokens", 0))
    trainer.cast_live_microbatches = int(ck.get("cast_live_microbatches", 0))
    trainer._window_cast_non_bos_tokens = 0
    trainer._window_cast_abstain_tokens = 0

    per_rank = ck.get("per_rank_states")
    if isinstance(per_rank, list) and len(per_rank) > trainer.rank and per_rank[trainer.rank] is not None:
        r_state = per_rank[trainer.rank]
    else:
        r_state = ck
    trainer.dataloader_cursor = {str(k): int(v) for k, v in r_state["dataloader_cursor"].items()}

    trainer.trunk.load_state_dict({k: v.to(trainer.device) for k, v in ck["trunk_state_dict"].items()})
    if trainer.trunk_optimizer is not None and ck.get("trunk_optimizer_state_dict"):
        trainer.trunk_optimizer.load_state_dict(ck["trunk_optimizer_state_dict"])

    if trainer.tier1_engram is not None and ck.get("tier1_engram") is not None:
        _restore_engram_state(trainer.tier1_engram, ck["tier1_engram"], trainer.device)

    for name, sc in trainer.all_sidecars.items():
        if name in ck.get("sidecars", {}):
            sc.load_state_dict({k: v.to(trainer.device) for k, v in ck["sidecars"][name].items()})
    for name, opt in trainer.sidecar_optimizers.items():
        if name in ck.get("sidecar_optimizers", {}) and ck["sidecar_optimizers"][name]:
            opt.load_state_dict(ck["sidecar_optimizers"][name])
    for name, eng in trainer.all_tier2_engrams.items():
        if name in ck.get("tier2_engrams", {}):
            _restore_engram_state(eng, ck["tier2_engrams"][name], trainer.device)

    if trainer.ephemeral_scheduler is not None and ck.get("ephemeral_scheduler") is not None:
        trainer.ephemeral_scheduler.load_state_dict(ck["ephemeral_scheduler"])
    if trainer.cast_router is not None and ck.get("cast_router") is not None:
        trainer.cast_router.load_state_dict(
            {k: v.to(trainer.device) for k, v in ck["cast_router"].items()}
        )
    trainer.wsd_scheduler.load_state_dict(ck["wsd_scheduler"])
    trainer.mixture_scheduler.load_state_dict(ck["mixture_scheduler"])
    _canonicalize_mixture_scheduler(trainer.mixture_scheduler)

    trainer.qat_active = False
    if bool(ck.get("qat_active", False)):
        if trainer.tier1_engram is not None:
            trainer.tier1_engram.enable_int4_ste()
        for eng in trainer.all_tier2_engrams.values():
            eng.enable_int4_ste()
        for sc in trainer.all_sidecars.values():
            sc.enable_qat_ste(group_size=trainer.config.schedule.qat_group_size)
        trainer.qat_active = True

    if "plan_rng_state" in ck:
        trainer.plan_rng.set_state(ck["plan_rng_state"])
    p_rng_state = r_state.get("perturb_rng_state", ck.get("rng_generator_state"))
    if p_rng_state is not None:
        trainer.perturb_rng.set_state(p_rng_state)
    torch.set_rng_state(r_state["torch_rng_state"])
    if r_state.get("cuda_rng_state") is not None and trainer.device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_rng_state(r_state["cuda_rng_state"], device=trainer.device)
    np.random.set_state(r_state["numpy_rng_state"])
    random.setstate(r_state["python_rng_state"])


def load_m3_checkpoint_into(
    ckpt_dir: Path,
    trainer: TandemWSDTrainer,
    shard_mgr: M3ShardStreamManager,
    *,
    preloaded_ck: Optional[Dict[str, Any]] = None,
    strict_phase_match: bool = True,
) -> Dict[str, Any]:
    """Load ``trainer_state.pt`` cleanly into ``trainer`` and ``shard_mgr`` (single load)."""
    if preloaded_ck is not None:
        ck = preloaded_ck
    else:
        state_path = ckpt_dir / "trainer_state.pt"
        if not state_path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {state_path}")
        ck = load_atomic_checkpoint(state_path, map_location="cpu")

    m3_meta = ck.get("m3_meta", {})
    if strict_phase_match:
        saved_phase = m3_meta.get("phase_mode", "phase1")
        cur_phase = "phase2" if len(trainer.all_sidecars) > 0 else "phase1"
        if saved_phase != cur_phase:
            raise RuntimeError(
                f"Phase mismatch loading checkpoint: saved={saved_phase!r}, trainer={cur_phase!r}"
            )
    _load_checkpoint_dict_into_trainer(trainer, ck)
    per_rank_shards = m3_meta.get("per_rank_shard_states")
    if isinstance(per_rank_shards, list):
        shard_mgr.load_from_per_rank_states(per_rank_shards)
    return m3_meta


def transition_phase1_to_phase2(
    old_trainer: TandemWSDTrainer,
    *,
    preset: M3Preset,
    device: torch.device,
    canon_lut: Optional[torch.Tensor],
    phase2_start_tokens: int,
    use_zero1: bool,
    use_amp_bf16: bool,
    seed: int,
    ephemeral_domain_pool: Tuple[str, ...],
    kb_override_blend: float,
    phase2_mixture: Optional[Dict[str, float]] = None,
    ramp_steps: int = 250,
    process_group: Optional[object] = None,
) -> TandemWSDTrainer:
    """Zero-copy, zero-NCCL-broadcast live promotion from Phase 1 to Phase 2 Arm C-v2.

    Carbon A P0-1 fix:
      - Frees stale FP32 trunk `.grad` buffers (`1.87 GiB` on Core0-500M) BEFORE
        allocating Phase-2 sidecars/Engrams.
      - Transfers `old_trainer.trunk_optimizer` directly (same `trunk` parameter objects,
        same ZeRO-1 sharding & process group!) — ZERO `3.75 GiB` NCCL pickle broadcast,
        ZERO dual trunk optimizer allocation, ZERO `cuda:0` unpickle spike on Rank 1!
      - Preserves exact CPU + CUDA RNG states via `fork_rng` inside `build_phase2_components`.
    """
    # Free 1.87 GiB stale trunk grads immediately before Phase-2 allocation!
    old_trainer.trunk.zero_grad(set_to_none=True)
    # Re-enable gradient checkpointing on Core0-500M GPU when attaching 5 Phase-2 sidecars
    if device.type == "cuda" and preset.name == "core0_500m" and not old_trainer.trunk.config.grad_ckpt:
        old_trainer.trunk.config.grad_ckpt = True
        preset.grad_ckpt = True
    saved_trunk_opt = old_trainer.trunk_optimizer
    saved_plan_rng = old_trainer.plan_rng.get_state()
    saved_perturb_rng = old_trainer.perturb_rng.get_state()
    saved_wsd_sd = old_trainer.wsd_scheduler.state_dict()
    saved_mix_sd = old_trainer.mixture_scheduler.state_dict()
    saved_step = int(old_trainer.global_step)
    saved_tokens = int(old_trainer.total_tokens)
    saved_cursor = dict(old_trainer.dataloader_cursor)

    new_trainer = build_trainer_for_phase(
        "phase2",
        preset,
        trunk=old_trainer.trunk,
        tier1_engram=old_trainer.tier1_engram,
        device=device,
        canon_lut=canon_lut,
        phase2_start_tokens=phase2_start_tokens,
        use_zero1=use_zero1,
        use_amp_bf16=use_amp_bf16,
        seed=seed,
        ephemeral_domain_pool=ephemeral_domain_pool,
        initial_mixture=old_trainer.mixture_scheduler.weights_at_step(max(1, saved_step)),
        kb_override_blend=kb_override_blend,
        process_group=process_group,
    )

    # Directly hand over the exact Phase-1 trunk optimizer (bit-identical local ZeRO-1 shard!)
    if saved_trunk_opt is not None:
        new_trainer.trunk_optimizer = saved_trunk_opt

    new_trainer.global_step = saved_step
    new_trainer.total_tokens = saved_tokens
    new_trainer.dataloader_cursor = saved_cursor
    new_trainer.wsd_scheduler.load_state_dict(saved_wsd_sd)
    new_trainer.mixture_scheduler.load_state_dict(saved_mix_sd)
    _canonicalize_mixture_scheduler(new_trainer.mixture_scheduler)

    # Schedule smooth Phase-2 mixture ramp (honoring any user --mixture-override!)
    target_mix = dict(sorted((phase2_mixture or DEFAULT_PHASE2_MIXTURE).items()))
    new_trainer.mixture_scheduler.schedule_course_correction(
        target_mix,
        current_step=new_trainer.global_step,
        ramp_steps=max(1, int(ramp_steps)),
        enforce_min_ramp_on_large_jump=False,
    )
    _canonicalize_mixture_scheduler(new_trainer.mixture_scheduler)

    new_trainer.plan_rng.set_state(saved_plan_rng)
    new_trainer.perturb_rng.set_state(saved_perturb_rng)
    return new_trainer


# ---------------------------------------------------------------------------
# 4. Distributed Setup & Main Training Loop
# ---------------------------------------------------------------------------


def _init_distributed(force_cpu: bool = False) -> Tuple[int, int, int, torch.device, bool]:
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


def _sync_flags_ddp(
    stop_flag: bool,
    save_flag: bool,
    device: torch.device,
    is_dist: bool,
) -> Tuple[bool, bool]:
    if not is_dist:
        return stop_flag, save_flag
    vec = torch.tensor(
        [1 if stop_flag else 0, 1 if save_flag else 0],
        dtype=torch.int32,
        device=device,
    )
    dist.all_reduce(vec, op=dist.ReduceOp.MAX)
    return bool(int(vec[0].item()) > 0), bool(int(vec[1].item()) > 0)


def _dump_nan_diagnostic(
    ckpt_dir: Path,
    *,
    rank: int,
    step: int,
    total_tokens: int,
    phase_mode: str,
    error: Exception,
    mixture: Dict[str, float],
    cursor: Dict[str, int],
) -> Path:
    diag_path = ckpt_dir / f"nan_diagnostic_step_{step}_rank_{rank}.json"
    _atomic_write_json(
        diag_path,
        {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "rank": rank,
            "step": step,
            "total_tokens": total_tokens,
            "phase_mode": phase_mode,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "mixture_weights": mixture,
            "dataloader_cursor": cursor,
        },
    )
    return diag_path


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Core 0 Stage C3 (M3) Core0-500M 2x R9700 Nightly WSD Training Harness."
    )
    p.add_argument("--preset", choices=("core0_500m", "tiny_cpu_test"), default="core0_500m")
    p.add_argument("--shard-dir", type=Path, default=DEFAULT_SHARD_DIR)
    p.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CKPT_DIR)
    p.add_argument("--canon-lut", type=Path, default=None)
    p.add_argument("--arm-f3-bloom", type=Path, default=None)
    p.add_argument("--engram-rows-per-head", type=int, default=None)
    p.add_argument("--vocab-size", type=int, default=None)
    p.add_argument("--micro-batch-size", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--grad-accum-steps", type=int, default=None)
    p.add_argument("--phase2-start-tokens", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=10_000_000)
    p.add_argument("--max-tokens", type=int, default=0, help="Optional global token budget cap (0=unlimited)")
    p.add_argument("--kb-override-blend", type=float, default=None)
    p.add_argument("--mixture-override", type=str, default=None, help="e.g. prose=0.35,programming=0.25,stem=0.20,universal_core=0.20")
    p.add_argument("--mixture-ramp-steps", type=int, default=250)
    p.add_argument("--zero1", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--amp-bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--compile", action="store_true", default=False)
    p.add_argument("--force-cpu", action="store_true", default=False)
    p.add_argument("--require-gpu", action="store_true", default=False)
    p.add_argument("--expected-pci-bus-id", type=int, default=-1)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-every-minutes", type=float, default=30.0)
    p.add_argument("--save-every-steps", type=int, default=0)
    p.add_argument("--deadline-epoch", type=float, default=None)
    p.add_argument("--max-reserved-gib", type=float, default=30.2)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args(argv)


def run_m3_training(args: argparse.Namespace) -> Dict[str, Any]:
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass

    # Carbon P1-4: check allocator env vars BEFORE any CUDA/HIP/NCCL initialization!
    check_rocm_allocator_env_safety(force_cpu=bool(args.force_cpu))

    rank, local_rank, world_size, device, is_dist = _init_distributed(force_cpu=args.force_cpu)
    clean_exit = False
    prev_sigterm: Any = None
    prev_sigint: Any = None

    try:
        gpu_info = assert_gpu_hardware_isolation(
            device,
            require_gpu=bool(args.require_gpu),
            expected_pci_bus_id=int(args.expected_pci_bus_id),
        )
        if gpu_info is not None and rank == 0:
            print(f"[m3_train] Verified GPU hardware isolation: {gpu_info}", flush=True)

        preset = get_m3_preset(args.preset)
        latest_dir = Path(args.checkpoint_dir) / "latest"
        latest_state_path = latest_dir / "trainer_state.pt"
        latest_meta_path = latest_dir / "metadata.json"

        resuming = bool(args.resume) and latest_state_path.is_file()
        preloaded_ck: Optional[Dict[str, Any]] = None
        saved_m3_meta: Dict[str, Any] = {}

        # Carbon P1-1 & Ergo P1-3/P1-6: single authoritative load of trainer_state.pt on resume!
        if resuming:
            if latest_meta_path.is_file():
                try:
                    meta_json = json.loads(latest_meta_path.read_text(encoding="utf-8"))
                except Exception:
                    meta_json = {}
            else:
                meta_json = {}

            preloaded_ck = load_atomic_checkpoint(latest_state_path, map_location="cpu")
            saved_m3_meta = preloaded_ck.get("m3_meta", {})

            # Cross-check metadata SHA-256 when metadata matches trainer_state generation
            if (
                meta_json
                and meta_json.get("step") == preloaded_ck.get("global_step")
                and meta_json.get("trainer_state_sha256")
            ):
                actual_sha = _sha256_file(latest_state_path)
                if actual_sha.lower() != str(meta_json["trainer_state_sha256"]).lower():
                    raise RuntimeError(
                        f"Checkpoint corruption detected on {latest_state_path}: "
                        f"SHA-256 {actual_sha[:16]}... != metadata {str(meta_json['trainer_state_sha256'])[:16]}..."
                    )
            elif meta_json and meta_json.get("step") != preloaded_ck.get("global_step") and rank == 0:
                print(
                    f"[m3_train] WARNING: Torn metadata.json (step={meta_json.get('step')}) vs "
                    f"authoritative trainer_state.pt (step={preloaded_ck.get('global_step')}); "
                    "trusting trainer_state.pt m3_meta.",
                    flush=True,
                )

            # Restore saved preset & schedule recipe from authoritative m3_meta unless explicitly overridden
            saved_preset_dict = saved_m3_meta.get("preset")
            if isinstance(saved_preset_dict, dict):
                for k, v in saved_preset_dict.items():
                    if hasattr(preset, k):
                        setattr(preset, k, v)

        # Apply explicit CLI overrides cleanly
        if args.engram_rows_per_head is not None:
            preset.engram_rows_per_head = int(args.engram_rows_per_head)
        if args.vocab_size is not None:
            preset.vocab_size = int(args.vocab_size)
        if args.micro_batch_size is not None:
            preset.micro_batch_size = int(args.micro_batch_size)
        if args.seq_len is not None:
            preset.seq_len = int(args.seq_len)
        if args.grad_accum_steps is not None:
            preset.grad_accum_steps = int(args.grad_accum_steps)
        if args.grad_ckpt is not None:
            preset.grad_ckpt = bool(args.grad_ckpt)
        preset.max_reserved_gib = float(args.max_reserved_gib)

        if args.phase2_start_tokens is not None:
            phase2_start_tokens = int(args.phase2_start_tokens)
        elif resuming and "phase2_start_tokens" in saved_m3_meta:
            phase2_start_tokens = int(saved_m3_meta["phase2_start_tokens"])
        else:
            phase2_start_tokens = 5_000_000_000

        if args.kb_override_blend is not None:
            kb_override_blend = float(args.kb_override_blend)
        elif resuming and "kb_override_blend" in saved_m3_meta:
            kb_override_blend = float(saved_m3_meta["kb_override_blend"])
        else:
            kb_override_blend = 0.95

        use_amp = bool(args.amp_bf16) and (device.type == "cuda")
        use_zero1 = bool(args.zero1) and (world_size > 1)

        # Discover Arm F3 Bloom binary automatically if present under shard_dir
        bloom_path = args.arm_f3_bloom
        if bloom_path is None:
            cand = Path(args.shard_dir) / "arm_f3_crossdoc_bloom.bin"
            if cand.is_file():
                bloom_path = cand

        # Carbon P1-3: Fail fast if --canon-lut was explicitly passed but missing!
        if args.canon_lut is not None:
            if not Path(args.canon_lut).is_file():
                raise FileNotFoundError(f"Explicitly requested --canon-lut not found: {args.canon_lut}")
            canon_lut_path: Optional[Path] = Path(args.canon_lut)
        elif DEFAULT_CANON_LUT.is_file():
            canon_lut_path = DEFAULT_CANON_LUT
        else:
            canon_lut_path = None
        canon_lut = load_canonical_lut(canon_lut_path, vocab_size=preset.vocab_size)

        shard_mgr = M3ShardStreamManager(
            args.shard_dir,
            rank=rank,
            world_size=world_size,
            seed=args.seed,
            vocab_size=preset.vocab_size,
            include_ephemeral=True,
        )
        eph_pool = tuple(shard_mgr.ephemeral_domains) if shard_mgr.ephemeral_domains else EPHEMERAL_DOMAINS

        if resuming:
            assert preloaded_ck is not None
            saved_phase = str(saved_m3_meta.get("phase_mode", "phase1"))
            saved_bloom_specs = saved_m3_meta.get("bloom_info", {}).get("bloom_specs")
            trunk, tier1_engram, bloom_info = build_core0_trunk_and_tier1(
                preset,
                device=device,
                canon_lut=canon_lut,
                canon_lut_path=canon_lut_path,
                arm_f3_bloom_path=None if saved_bloom_specs else bloom_path,
                bloom_specs=saved_bloom_specs,
                seed=args.seed,
            )
            phase_mode = saved_phase
            trainer = build_trainer_for_phase(
                phase_mode,
                preset,
                trunk=trunk,
                tier1_engram=tier1_engram,
                device=device,
                canon_lut=canon_lut,
                phase2_start_tokens=phase2_start_tokens,
                use_zero1=use_zero1,
                use_amp_bf16=use_amp,
                seed=args.seed,
                ephemeral_domain_pool=eph_pool,
                kb_override_blend=kb_override_blend,
            )
            loaded_m3_meta = load_m3_checkpoint_into(
                latest_dir,
                trainer,
                shard_mgr,
                preloaded_ck=preloaded_ck,
                strict_phase_match=True,
            )
            bloom_info = loaded_m3_meta.get("bloom_info", bloom_info)
            del preloaded_ck
            if rank == 0:
                print(
                    f"[m3_train] RESUMED from {latest_dir}: step={trainer.global_step}, "
                    f"tokens={trainer.total_tokens:,}, phase={phase_mode}, "
                    f"phase2_start={phase2_start_tokens:,}, world_size={world_size}",
                    flush=True,
                )
        else:
            phase_mode = "phase2" if phase2_start_tokens <= 0 else "phase1"
            trunk, tier1_engram, bloom_info = build_core0_trunk_and_tier1(
                preset,
                device=device,
                canon_lut=canon_lut,
                canon_lut_path=canon_lut_path,
                arm_f3_bloom_path=bloom_path,
                seed=args.seed,
            )
            trainer = build_trainer_for_phase(
                phase_mode,
                preset,
                trunk=trunk,
                tier1_engram=tier1_engram,
                device=device,
                canon_lut=canon_lut,
                phase2_start_tokens=phase2_start_tokens,
                use_zero1=use_zero1,
                use_amp_bf16=use_amp,
                seed=args.seed,
                ephemeral_domain_pool=eph_pool,
                kb_override_blend=kb_override_blend,
            )
            if rank == 0:
                print(
                    f"[m3_train] STARTED fresh preset={preset.name} phase={phase_mode} "
                    f"params={trunk.parameter_count()/1e6:.2f}M tier1_rows={preset.engram_rows_per_head} "
                    f"bloom={bloom_info.get('bloom_mode')} world_size={world_size} zero1={use_zero1} "
                    f"amp_bf16={use_amp} device={device}",
                    flush=True,
                )

        # Optional --compile (in-place Module.compile preserves exact state_dict keys for resume/eval!)
        if args.compile and hasattr(torch, "compile"):
            if rank == 0:
                print("[m3_train] Enabling in-place torch.compile on trunk blocks...", flush=True)
            for blk_list in (trainer.trunk.prelude, trainer.trunk.core, trainer.trunk.coda):
                for blk in blk_list:
                    if hasattr(blk, "compile"):
                        blk.compile()
                    else:
                        blk.forward = torch.compile(blk.forward)  # type: ignore[method-assign]

        # Optional daily course-correction --mixture-override (250-step linear ramp!)
        override_mix: Optional[Dict[str, float]] = None
        if args.mixture_override:
            allowed_now = (
                PRIMARY_PILLARS if phase_mode == "phase1" else (*PRIMARY_PILLARS, "ephemeral")
            )
            override_mix = parse_mixture_override(args.mixture_override, allowed_domains=allowed_now)
            large_jump = trainer.mixture_scheduler.schedule_course_correction(
                override_mix,
                current_step=trainer.global_step,
                ramp_steps=args.mixture_ramp_steps,
                enforce_min_ramp_on_large_jump=True,
            )
            _canonicalize_mixture_scheduler(trainer.mixture_scheduler)
            if rank == 0:
                print(
                    f"[m3_train] Scheduled mixture override -> {override_mix} "
                    f"(ramp_steps={trainer.mixture_scheduler._ramp_steps}, large_jump={large_jump})",
                    flush=True,
                )

        # Install clean SIGTERM / SIGINT signal handlers
        stop_state = {"requested": False, "reason": ""}

        def _sig_handler(signum: int, _frame: Any) -> None:
            stop_state["requested"] = True
            stop_state["reason"] = signal.Signals(signum).name

        prev_sigterm = signal.getsignal(signal.SIGTERM)
        prev_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGTERM, _sig_handler)
        signal.signal(signal.SIGINT, _sig_handler)

        batch_provider = shard_mgr.make_batch_provider(
            batch_size=preset.micro_batch_size,
            seq_len=preset.seq_len,
        )

        t_start = time.monotonic()
        last_save_t = t_start
        start_tokens = trainer.total_tokens
        last_ce = 0.0
        last_kl = 0.0
        peak_reserved_gib = 0.0
        max_alloc_retries = 0
        nan_count = 0
        steps_run = 0
        stopped_early = False
        phase_transitions = 0

        def _telemetry_snapshot() -> Dict[str, Any]:
            elapsed = max(1e-6, time.monotonic() - t_start)
            toks_delta = max(0, trainer.total_tokens - start_tokens)
            return {
                "last_ce_loss": round(last_ce, 6),
                "last_kl_loss": round(last_kl, 6),
                "avg_tok_per_s": round(toks_delta / elapsed, 2),
                "peak_reserved_gib": round(peak_reserved_gib, 4),
                "num_alloc_retries": int(max_alloc_retries),
                "nan_count": int(nan_count),
                "steps_this_session": int(steps_run),
                "phase_transitions": int(phase_transitions),
                "stop_reason": stop_state["reason"] or "completed",
            }

        while trainer.global_step < int(args.max_steps):
            if args.max_tokens > 0 and trainer.total_tokens >= int(args.max_tokens):
                break

            # Seamless Phase 1 -> Phase 2 live transition!
            if (
                phase_mode == "phase1"
                and phase2_start_tokens > 0
                and trainer.total_tokens >= phase2_start_tokens
            ):
                if rank == 0:
                    print(
                        f"[m3_train] === PHASE 1 -> PHASE 2 TRANSITION at step={trainer.global_step}, "
                        f"tokens={trainer.total_tokens:,} (threshold={phase2_start_tokens:,}) ===",
                        flush=True,
                    )
                if override_mix is not None:
                    # Preserve user --mixture-override cleanly while folding in 10% ephemeral share
                    p2_mix = {k: v * 0.90 for k, v in override_mix.items()}
                    p2_mix["ephemeral"] = p2_mix.get("ephemeral", 0.0) + 0.10
                else:
                    p2_mix = dict(DEFAULT_PHASE2_MIXTURE)
                trainer = transition_phase1_to_phase2(
                    trainer,
                    preset=preset,
                    device=device,
                    canon_lut=canon_lut,
                    phase2_start_tokens=phase2_start_tokens,
                    use_zero1=use_zero1,
                    use_amp_bf16=use_amp,
                    seed=args.seed,
                    ephemeral_domain_pool=eph_pool,
                    kb_override_blend=kb_override_blend,
                    phase2_mixture=p2_mix,
                    ramp_steps=args.mixture_ramp_steps,
                )
                phase_mode = "phase2"
                phase_transitions += 1

            try:
                metrics = trainer.train_step(batch_provider)
            except FloatingPointError as exc:
                nan_count += 1
                diag = _dump_nan_diagnostic(
                    Path(args.checkpoint_dir),
                    rank=rank,
                    step=trainer.global_step + 1,
                    total_tokens=trainer.total_tokens,
                    phase_mode=phase_mode,
                    error=exc,
                    mixture=trainer.mixture_scheduler.weights_at_step(trainer.global_step + 1),
                    cursor=dict(trainer.dataloader_cursor),
                )
                print(
                    f"[m3_train] FATAL NaN/Inf abort on rank {rank}! Diagnostic saved: {diag}",
                    file=sys.stderr,
                    flush=True,
                )
                raise

            steps_run += 1
            last_ce = float(metrics["ce_loss"])
            last_kl = float(metrics["kl_loss"])
            mem = metrics["mem_stats"]
            peak_reserved_gib = max(peak_reserved_gib, float(mem["peak_reserved_gib"]))
            max_alloc_retries = max(max_alloc_retries, int(mem["num_alloc_retries"]))

            check_rocm_gfx1201_memory_guard(device, max_reserved_gib=preset.max_reserved_gib)

            if rank == 0 and args.log_every > 0 and (
                trainer.global_step % args.log_every == 0
                or trainer.global_step == int(args.max_steps)
            ):
                tel = _telemetry_snapshot()
                print(
                    f"[m3_train] step={trainer.global_step} tok={trainer.total_tokens/1e6:.3f}M "
                    f"mode={phase_mode} wsd={metrics['phase']} lr={metrics['trunk_lr']:.2e} "
                    f"ce={last_ce:.4f} kl={last_kl:.4f} tok/s={tel['avg_tok_per_s']:,.0f} "
                    f"res={peak_reserved_gib:.2f}GiB retries={max_alloc_retries}",
                    flush=True,
                )

            now_wall = time.time()
            now_mono = time.monotonic()
            local_stop = stop_state["requested"]
            if args.deadline_epoch is not None and now_wall >= float(args.deadline_epoch):
                local_stop = True
                if not stop_state["reason"]:
                    stop_state["reason"] = "deadline_epoch"

            local_save = False
            if args.save_every_steps > 0 and (trainer.global_step % args.save_every_steps == 0):
                local_save = True
            if rank == 0 and args.save_every_minutes > 0 and (
                (now_mono - last_save_t) >= float(args.save_every_minutes) * 60.0
            ):
                local_save = True

            global_stop, global_save = _sync_flags_ddp(local_stop, local_save, device, is_dist)

            if global_stop:
                if not stop_state["reason"]:
                    stop_state["reason"] = "peer_rank_stop"
                stopped_early = True
                save_m3_latest_checkpoint(
                    latest_dir,
                    trainer,
                    shard_mgr,
                    preset=preset,
                    phase_mode=phase_mode,
                    phase2_start_tokens=phase2_start_tokens,
                    bloom_info=bloom_info,
                    kb_override_blend=kb_override_blend,
                    run_telemetry=_telemetry_snapshot(),
                )
                last_save_t = time.monotonic()
                if rank == 0:
                    print(
                        f"[m3_train] Clean graceful exit ({stop_state['reason']}) at "
                        f"step={trainer.global_step}, tokens={trainer.total_tokens:,}. "
                        f"Atomic checkpoint saved to {latest_dir}.",
                        flush=True,
                    )
                break

            if global_save:
                save_m3_latest_checkpoint(
                    latest_dir,
                    trainer,
                    shard_mgr,
                    preset=preset,
                    phase_mode=phase_mode,
                    phase2_start_tokens=phase2_start_tokens,
                    bloom_info=bloom_info,
                    kb_override_blend=kb_override_blend,
                    run_telemetry=_telemetry_snapshot(),
                )
                last_save_t = time.monotonic()
                if rank == 0:
                    print(
                        f"[m3_train] Periodic atomic checkpoint saved to {latest_dir} "
                        f"(step={trainer.global_step}, tokens={trainer.total_tokens:,}).",
                        flush=True,
                    )

        if not stopped_early:
            save_m3_latest_checkpoint(
                latest_dir,
                trainer,
                shard_mgr,
                preset=preset,
                phase_mode=phase_mode,
                phase2_start_tokens=phase2_start_tokens,
                bloom_info=bloom_info,
                kb_override_blend=kb_override_blend,
                run_telemetry=_telemetry_snapshot(),
            )
            if rank == 0:
                print(
                    f"[m3_train] Completed cleanly at step={trainer.global_step}, "
                    f"tokens={trainer.total_tokens:,}. Saved to {latest_dir}.",
                    flush=True,
                )

        clean_exit = True
        return {
            "rank": rank,
            "world_size": world_size,
            "final_step": int(trainer.global_step),
            "total_tokens": int(trainer.total_tokens),
            "phase_mode": phase_mode,
            "stopped_early": stopped_early,
            "stop_reason": stop_state["reason"] or "completed",
            "telemetry": _telemetry_snapshot(),
        }
    finally:
        if prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)
        if prev_sigint is not None:
            signal.signal(signal.SIGINT, prev_sigint)
        # Carbon P2-1: only destroy process group on clean exit so single-rank NaN aborts
        # terminate immediately and let torchrun clean up peer workers without NCCL hangs!
        if clean_exit and is_dist and dist.is_initialized():
            dist.destroy_process_group()


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    run_m3_training(args)


if __name__ == "__main__":
    main()
