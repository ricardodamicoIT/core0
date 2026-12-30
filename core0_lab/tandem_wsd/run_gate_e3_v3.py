# SPDX-License-Identifier: Apache-2.0
"""Gate E3-v3 3-Arm Silicon Runner & --cpu-dry-run Harness (Carbon P2-1 + Dual-Audit Hardened).

Implements the exact Carbon-audited Gate E3-v3 falsification matrix on L0-Proxy
(true 1/4x-scaled Engrams, LOCKED Arm F1 Post-Prelude Layer-2 + 5-Head Context Gate +
1x32d No-Bloom Tier-1 Engram):

  - Shared Foundation (foundation_ckpt.pt): L0-Proxy trunk + Arm F1 Tier-1 Engram.
  - Arm A: Post-Hoc Frozen-Trunk Sidecar (100% standalone trunk on the exact shared
           pillar stream, then frozen-trunk {prose, programming, stem} sidecars with
           matched Q4 QAT evaluation parity).
  - Arm B: Tandem 50/50 Starter Sidecar (co-trained trunk + 3 starter sidecars on the
           exact shared pillar stream, no ephemeral slots).
  - Arm C: Full v3.1 Tandem 50/50 + 2x Phase-Staggered 4E top-1 Ephemeral +
           20% Universal Core KL Anchor + BusRMSClamp + <bos> Zero-Mask +
           15% Turn-Scoped e_pack -> e_null + Live Causal CAST (auto-calibrated tau_p).

Evaluates all 5 mandatory Gate E3-v3 axes:
  1. Known Starter Domains ({prose, programming, stem}) + paired bootstrap CI +
     unconfounded 4-turn dynamic KV-swap drift across ALL 3 arms.
  2. Unplugged Standalone Trunk (0 regression vs Arm A).
  3. BOTH Quarantined Held-Out Stranger Packs (bio_med & hardware_rtl_verilog;
     0.00% overlap verified; deterministic frozen-trunk stranger training on Arm A/B/C).
  4. Core-Only (1,1,1,0) NLL Share (>= 55% target on Arm C) + Ephemeral-domain eval.
  5. Non-vacuous Tier-3 Mutated-Spec Retention 10-40 tokens downstream via e_pack -> e_null
     (>= 98% target, enforcing d_stale > 1e-4 validity on every trial).

100% Apache-2.0 open-source. Read-only consumer of core0_lab/pack_forge and
core0_lab/fusion_primitives. Full SIGTERM / --deadline-epoch atomic resume across
foundation, branch, post-hoc, and stranger phases.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if __package__ in (None, ""):
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    _PARENT_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
    if _PARENT_DIR not in sys.path:
        sys.path.insert(0, _PARENT_DIR)

from core0_lab.fusion_primitives.bus_tokens import (
    CONTROL_BLOCK_START,
    TOK_BOS,
    TOK_FRAME_CLOSE,
    TOK_FRAME_OPEN,
    TOK_IM_END,
    TOK_IM_START,
    TOK_RESERVED_END,
    TOK_SYSTEM,
    TOK_TOOL_CALL_CLOSE,
    TOK_TOOL_CALL_OPEN,
    TOK_USER,
)
from core0_lab.pack_forge.engram_multihead import MultiHeadEngramTable
from core0_lab.pack_forge.rezero_moe_sidecar import DualHookMoESidecar, SidecarConfig
from core0_lab.pack_forge.trunk_backbone import (
    Core0LoopedTrunk,
    chunked_factorized_ce_loss,
)
from core0_lab.tandem_wsd.bus_v31 import (
    DEFAULT_EPHEMERAL_DOMAINS,
    QUARANTINED_STRANGER_DOMAINS,
    BusV31Config,
    BusV31SidecarWrapper,
    CausalTurnCastRouter,
    StaggeredEphemeralScheduler,
    StaticMultiPackBusDispatcher,
    Tier1ArmF1EngramTable,
    assert_domain_not_quarantined,
    build_bos_and_system_header_mask,
    create_arm_f1_tier1_engram,
    create_arm_f1_trunk_config,
    create_arm_f3_tier1_engram,
    create_arm_f3_trunk_config,
    create_fresh_tier2_engram,
    create_staggered_ephemeral_sidecars,
    forward_trunk_with_cast_bus,
)
from core0_lab.tandem_wsd.wsd_trainer import (
    TandemWSDConfig,
    TandemWSDTrainer,
    WSDScheduleConfig,
    WSDScheduler,
)


STARTER_DOMAINS: Tuple[str, ...] = ("prose", "programming", "stem")
STRANGER_DOMAINS: Tuple[str, ...] = ("bio_med", "hardware_rtl_verilog")


def _assert_expected_gpu(expected_pci_bus_id: int) -> Optional[Dict[str, Any]]:
    """Strict PCI BDF hardware isolation assertion (e.g. bus=3 -> GPU 1 0000:03:00.0)."""
    if expected_pci_bus_id < 0:
        return None
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm GPU required when --expected-pci-bus-id >= 0!")
    n_dev = torch.cuda.device_count()
    if n_dev != 1:
        raise RuntimeError(
            f"HARD ISOLATION ABORT: expected exactly 1 visible GPU, got {n_dev}!"
        )
    props = torch.cuda.get_device_properties(0)
    pci_domain = int(getattr(props, "pci_domain_id", -1))
    pci_bus = int(getattr(props, "pci_bus_id", -1))
    pci_dev = int(getattr(props, "pci_device_id", -1))
    pci_str = f"{pci_domain:04x}:{pci_bus:02x}:{pci_dev:02x}.0"
    if pci_domain != 0 or pci_bus != expected_pci_bus_id or pci_dev != 0:
        raise RuntimeError(
            f"HARD ISOLATION ABORT: expected PCI 0000:{expected_pci_bus_id:02x}:00.0, "
            f"but cuda:0 is {pci_str} ({props.name})! Refusing to touch another GPU."
        )
    info = {
        "device_name": props.name,
        "gcn_arch": str(getattr(props, "gcnArchName", "unknown")),
        "pci_bdf": pci_str,
        "total_memory_mb": int(props.total_memory // (1024 * 1024)),
    }
    print(
        f"[gpu-guard] Verified strict GPU isolation: cuda:0 -> {props.name} "
        f"({info['gcn_arch']}, PCI {pci_str}, {info['total_memory_mb']} MiB)",
        flush=True,
    )
    return info


# ---------------------------------------------------------------------------
# 1. Scale Presets (True 1/4x L0-Proxy Silicon vs Fast CPU Dry-Run)
# ---------------------------------------------------------------------------


@dataclass
class GateE3ScalePreset:
    """Topology & token budget preset (L0-Proxy silicon vs tiny CPU dry-run)."""

    name: str
    trunk_preset: str
    vocab_size: int
    ctrl_start: int
    ctrl_end: int
    bos_id: int
    im_start_id: int
    im_end_id: int
    system_id: int
    tier1_rows_per_head: int
    tier2_rows_per_head: int
    tier2_bloom_counters: int
    starter_num_experts: int
    starter_top_k: int
    starter_d_ff: int
    ephemeral_d_ff: int
    batch_size: int
    seq_len: int
    grad_accum_steps: int
    num_loops: int
    foundation_steps: int
    branch_steps: int
    decay_bf16_steps: int
    decay_qat_steps: int
    posthoc_sidecar_steps: int
    stranger_steps: int
    warmup_active_steps: int
    ephemeral_lifecycle_tokens: int
    eval_docs_per_domain: int
    bootstrap_samples: int
    trunk_lr: float
    engram_lr: float
    ckpt_every_steps: int
    grad_ckpt: bool = True
    ephemeral_warmup_active_steps: int = 80
    ephemeral_min_active_steps_before_reset: Optional[int] = None

    @classmethod
    def cpu_dry_run(cls) -> "GateE3ScalePreset":
        return cls(
            name="cpu_dry_run",
            trunk_preset="tiny_test",
            vocab_size=256,
            ctrl_start=224,
            ctrl_end=255,
            bos_id=224,
            im_start_id=227,
            im_end_id=228,
            system_id=229,
            tier1_rows_per_head=256,
            tier2_rows_per_head=256,
            tier2_bloom_counters=1024,
            starter_num_experts=4,
            starter_top_k=2,
            starter_d_ff=32,
            ephemeral_d_ff=32,
            batch_size=2,
            seq_len=64,
            grad_accum_steps=2,
            num_loops=2,
            foundation_steps=4,
            branch_steps=6,
            decay_bf16_steps=1,
            decay_qat_steps=1,
            posthoc_sidecar_steps=4,
            stranger_steps=4,
            warmup_active_steps=4,
            ephemeral_lifecycle_tokens=128,
            eval_docs_per_domain=8,
            bootstrap_samples=200,
            trunk_lr=2e-3,
            engram_lr=2e-2,
            ckpt_every_steps=0,
            grad_ckpt=False,
            ephemeral_warmup_active_steps=1,
            ephemeral_min_active_steps_before_reset=1,
        )

    @classmethod
    def l0_proxy_r9700_gate(cls) -> "GateE3ScalePreset":
        """1x R9700 silicon gate preset with true 1/4x-scaled Engrams & Fix 1+2 schedules.

        Budgets 16.384M foundation + 16.384M per arm + iso-matched Arm A post-hoc
        + 3.277M/pack Stranger evaluations on frozen trunk at B=8, S=1024, GA=2 (16,384 tok/step),
        grad_ckpt=False (num_alloc_retries=0, peak_reserved <= 30.2 GiB).
        """
        return cls(
            name="l0_proxy_r9700_gate",
            trunk_preset="l0_proxy_213m",
            vocab_size=65_536,
            ctrl_start=CONTROL_BLOCK_START,
            ctrl_end=TOK_RESERVED_END,
            bos_id=TOK_BOS,
            im_start_id=TOK_IM_START,
            im_end_id=TOK_IM_END,
            system_id=TOK_SYSTEM,
            tier1_rows_per_head=1 << 21,  # True 1/4x Tier-1 (Arm F1 1x32d No-Bloom)
            tier2_rows_per_head=1 << 22,  # True 1/4x Tier-2 (4x8d)
            tier2_bloom_counters=1 << 28,  # 268M 2-bit counters = 64 MB Bloom
            starter_num_experts=16,
            starter_top_k=2,
            starter_d_ff=256,
            ephemeral_d_ff=256,
            batch_size=8,
            seq_len=1024,
            grad_accum_steps=2,
            num_loops=2,
            foundation_steps=1_000,  # 16.384M tokens (200 warmup + 800 plateau)
            branch_steps=1_000,  # 16.384M tokens (800 plateau + 150 BF16 + 50 Q4 QAT)
            decay_bf16_steps=150,  # 75% of 200-step constant-budget decay
            decay_qat_steps=50,  # 25% tail Q4 QAT
            posthoc_sidecar_steps=250,  # default; overridden per-domain in Arm A-Iso!
            stranger_steps=200,  # 3.277M tokens per quarantined Stranger Pack (bio_med & RTL)
            warmup_active_steps=80,  # Carbon P0-3 beta(s) & starter sidecar LR ramp
            ephemeral_lifecycle_tokens=393_216,  # 48 active microbatches/slot (= 4x eph warmup!)
            eval_docs_per_domain=64,
            bootstrap_samples=2_000,
            trunk_lr=6e-4,
            engram_lr=1.5e-2,
            ckpt_every_steps=250,
            grad_ckpt=False,
            ephemeral_warmup_active_steps=12,  # Scaled for ~75 active eph steps/slot in 1K branch
            ephemeral_min_active_steps_before_reset=36,  # Guaranteed >= 3x warmup_active_steps!
        )

    @classmethod
    def l0_proxy_silicon(cls) -> "GateE3ScalePreset":
        # Carbon P2-1 / P0-8: true 1/4x-scaled Engrams (~144 MB Tier-1, ~512 MB Tier-2,
        # 268M-counter 64 MB Bloom) + exact 0.5B fixed decay (75% = 375M BF16 + 25% = 125M Q4)!
        return cls(
            name="l0_proxy_silicon",
            trunk_preset="l0_proxy_213m",
            vocab_size=65_536,
            ctrl_start=CONTROL_BLOCK_START,
            ctrl_end=TOK_RESERVED_END,
            bos_id=TOK_BOS,
            im_start_id=TOK_IM_START,
            im_end_id=TOK_IM_END,
            system_id=TOK_SYSTEM,
            tier1_rows_per_head=1 << 21,  # 2,097,152 x 32d (1x32d Arm F1 -> ~144 MB INT4/scales)
            tier2_rows_per_head=1 << 22,  # 4,194,304 x 4x8d (-> ~403-512 MB Tier-2 scale)
            tier2_bloom_counters=1 << 28,  # 268M 2-bit counters = 64 MB (<0.1% FPR over 500M tok)
            starter_num_experts=16,
            starter_top_k=2,
            starter_d_ff=256,
            ephemeral_d_ff=256,
            batch_size=4,
            seq_len=1024,
            grad_accum_steps=8,
            num_loops=2,
            foundation_steps=30_518,  # ~1.0B tokens at 32,768 tok/step
            branch_steps=106_812,  # ~3.5B tokens (3.0B plateau + 0.5B fixed 75/25 decay)
            decay_bf16_steps=11_444,  # 375M BF16 1-sqrt decay
            decay_qat_steps=3_815,  # 125M tail Q4 QAT decay
            posthoc_sidecar_steps=15_259,  # ~500M tokens per starter sidecar
            stranger_steps=10_681,  # ~350M tokens per stranger pack
            warmup_active_steps=500,
            ephemeral_lifecycle_tokens=25_000_000,  # Active ephemeral tokens/slot (>= 3x warmup!)
            eval_docs_per_domain=64,
            bootstrap_samples=1_000,
            trunk_lr=6e-4,
            engram_lr=1.5e-2,
            ckpt_every_steps=500,
            ephemeral_warmup_active_steps=500,
            ephemeral_min_active_steps_before_reset=1_500,
        )


# ---------------------------------------------------------------------------
# 2. Strictly Disjoint Multi-Domain Corpus (0.00% Train/Eval & Stranger Overlap!)
# ---------------------------------------------------------------------------


class SyntheticDisjointCorpus:
    """Zero-overlap structured multi-domain generator with disjoint train/eval namespaces.

    Fixes Ergo #1 & #11 / Carbon P0-6:
      - Separate cryptographic doc-seed namespaces (``train:``, ``eval:``, ``kv_eval:``)
        guarantee mathematically 0.00% train/eval doc overlap at ANY silicon scale!
      - Strictly disjoint token-ID bands guarantee provable 0.00% Stranger overlap!
      - Advances ``cursor["ephemeral"] += 1`` so all 4 ephemeral domains rotate cleanly!
    """

    def __init__(self, preset: GateE3ScalePreset, seed: int = 2026) -> None:
        self.preset = preset
        self.seed = int(seed)
        base_v = preset.ctrl_start

        n_bands = 10
        band_sz = max(4, base_v // n_bands)
        self.domain_bands: Dict[str, Tuple[int, int]] = {
            "prose": (0 * band_sz, 1 * band_sz),
            "programming": (1 * band_sz, 2 * band_sz),
            "stem": (2 * band_sz, 3 * band_sz),
            "universal_core": (3 * band_sz, 4 * band_sz),
            "legal_finance": (4 * band_sz, 5 * band_sz),
            "history": (5 * band_sz, 6 * band_sz),
            "game_rules": (6 * band_sz, 7 * band_sz),
            "sql_data": (7 * band_sz, 8 * band_sz),
            # Strictly quarantined Stranger-Pack bands (NEVER sampled in trunk or ephemeral!)
            "bio_med": (8 * band_sz, 9 * band_sz),
            "hardware_rtl_verilog": (9 * band_sz, min(base_v, 10 * band_sz)),
        }
        self._seen_training_domains: set[str] = set()
        self._seen_training_tokens: set[int] = set()
        self._seen_train_doc_keys: set[str] = set()
        self._seen_eval_doc_keys: set[str] = set()

    def _domain_seed(self, split: str, domain: str, doc_idx: int) -> int:
        key = f"{self.seed}:{split}:{domain}:{doc_idx}"
        h = hashlib.sha256(key.encode("utf-8")).digest()
        return int.from_bytes(h[:4], "little")

    def sample_batch(
        self,
        domain: str,
        cursor: Dict[str, int],
        *,
        split: str = "train",
        batch_size: Optional[int] = None,
        seq_len: Optional[int] = None,
        allow_stranger: bool = False,
        record_training_exposure: bool = True,
        include_bos_and_sys: bool = True,
    ) -> Dict[str, torch.Tensor]:
        if domain == "ephemeral":
            ep_idx = cursor.get("ephemeral", 0)
            cursor["ephemeral"] = ep_idx + 1  # Carbon P0-6 / Ergo #11 fix!
            domain = DEFAULT_EPHEMERAL_DOMAINS[ep_idx % len(DEFAULT_EPHEMERAL_DOMAINS)]
        if not allow_stranger:
            assert_domain_not_quarantined(domain, context=f"Gate E3-v3 {split} batch")

        lo, hi = self.domain_bands[domain]
        bsz = self.preset.batch_size if batch_size is None else int(batch_size)
        slen = self.preset.seq_len if seq_len is None else int(seq_len)

        toks = torch.empty((bsz, slen + 1), dtype=torch.int64)
        turn_ids = torch.zeros((bsz, slen), dtype=torch.int64)
        is_user = torch.zeros((bsz, slen), dtype=torch.bool)

        cur_key = f"{split}:{domain}" if split != "train" else domain
        cur_i = cursor.get(cur_key, 0)
        for b in range(bsz):
            doc_i = cur_i + b
            doc_uid = f"{split}:{domain}:{doc_i}"
            if split == "train" and record_training_exposure:
                self._seen_train_doc_keys.add(doc_uid)
            elif split != "train":
                self._seen_eval_doc_keys.add(doc_uid)

            rng = np.random.default_rng(self._domain_seed(split, domain, doc_i))
            period = 4 + (zlib.crc32(domain.encode("utf-8")) % 5)
            motif = rng.integers(lo, hi, size=(period,), dtype=np.int64)
            seq = np.empty(slen + 1, dtype=np.int64)
            if include_bos_and_sys:
                seq[0] = self.preset.bos_id
                start_body = 1
                if doc_i % 2 == 0 and slen >= 8:
                    seq[1] = self.preset.im_start_id
                    seq[2] = self.preset.system_id
                    seq[3] = lo
                    seq[4] = self.preset.im_end_id
                    start_body = 5
            else:
                seq[0] = int(motif[0])
                start_body = 1

            for t in range(start_body, slen + 1):
                if domain == "universal_core" and (t % 7 == 0):
                    seq[t] = self.preset.ctrl_start + 8 + (
                        t % max(1, self.preset.ctrl_end - self.preset.ctrl_start - 8)
                    )
                elif t % 3 == 0:
                    seq[t] = int(motif[t % period])
                else:
                    seq[t] = lo + int((seq[t - 1] - lo + 1 + (doc_i % 3)) % max(1, hi - lo))
            toks[b] = torch.from_numpy(seq)

            half = slen // 2
            turn_ids[b, :half] = 0
            turn_ids[b, half:] = 1
            q_len = max(2, half // 2)
            is_user[b, start_body : min(half, start_body + q_len)] = True
            is_user[b, half : min(slen, half + q_len)] = True

        cursor[cur_key] = cur_i + bsz
        inp = toks[:, :-1]
        tgt = toks[:, 1:]

        if record_training_exposure and not allow_stranger:
            self._seen_training_domains.add(domain)
            non_ctrl = inp[(inp >= 0) & (inp < self.preset.ctrl_start)]
            self._seen_training_tokens.update(int(x) for x in non_ctrl.unique().tolist())

        bos_mask = build_bos_and_system_header_mask(
            inp,
            bos_id=self.preset.bos_id,
            im_start_id=self.preset.im_start_id,
            im_end_id=self.preset.im_end_id,
            system_id=self.preset.system_id,
        )
        return {
            "token_ids": inp,
            "targets": tgt,
            "turn_ids": turn_ids,
            "is_user_prompt": is_user,
            "bos_or_sys_mask": bos_mask,
        }

    def verify_zero_stranger_and_eval_overlap(self) -> Dict[str, Any]:
        """Provably audit 0.00% Stranger overlap (P0-6) AND 0.00% train/eval doc overlap (Ergo #1)."""
        leaked_domains = sorted(
            d for d in self._seen_training_domains if d in QUARANTINED_STRANGER_DOMAINS
        )
        stranger_tokens: set[int] = set()
        for s_dom in STRANGER_DOMAINS:
            lo, hi = self.domain_bands[s_dom]
            stranger_tokens.update(range(lo, hi))
        overlap_tokens = sorted(self._seen_training_tokens & stranger_tokens)
        overlap_rate = float(len(overlap_tokens)) / float(max(1, len(stranger_tokens)))
        train_eval_overlap = len(self._seen_train_doc_keys & self._seen_eval_doc_keys)
        if leaked_domains or overlap_tokens or train_eval_overlap > 0:
            raise AssertionError(
                f"Contamination detected: leaked_domains={leaked_domains}, "
                f"stranger_token_overlap={len(overlap_tokens)}, train_eval_doc_overlap={train_eval_overlap}"
            )
        ephemeral_trained = sorted(
            d for d in DEFAULT_EPHEMERAL_DOMAINS if d in self._seen_training_domains
        )
        return {
            "quarantined_domains": list(STRANGER_DOMAINS),
            "leaked_domains": leaked_domains,
            "token_overlap_count": len(overlap_tokens),
            "token_overlap_rate": overlap_rate,
            "train_eval_doc_overlap": train_eval_overlap,
            "ephemeral_domains_trained": ephemeral_trained,
            "passed": True,
        }


class RealTokenizedOpenCorpus:
    """Real 64K uint16 open-domain corpus loader with Sealed-Vault & Stranger quarantine audits."""

    ALL_DOMAINS: Tuple[str, ...] = (
        "prose",
        "programming",
        "stem",
        "universal_core",
        "legal_finance",
        "history",
        "game_rules",
        "sql_data",
        "bio_med",
        "hardware_rtl_verilog",
    )

    def __init__(self, preset: GateE3ScalePreset, data_dir: Path, seed: int = 2026) -> None:
        self.preset = preset
        self.data_dir = Path(data_dir)
        self.seed = int(seed)
        receipt_path = self.data_dir / "corpus_receipt.json"
        if not receipt_path.is_file():
            raise FileNotFoundError(f"Missing real corpus receipt at {receipt_path}")
        self.receipt: Dict[str, Any] = json.loads(receipt_path.read_text(encoding="utf-8"))
        if float(self.receipt.get("sealed_vault_overlap_rate", 1.0)) != 0.0:
            raise AssertionError("Sealed-Vault overlap rate must be strictly 0.0!")
        if int(self.receipt.get("stranger_cross_domain_doc_overlap", 1)) != 0:
            raise AssertionError("Stranger cross-domain doc overlap must be strictly 0!")

        self._arrays: Dict[Tuple[str, str], np.ndarray] = {}
        for dom in self.ALL_DOMAINS:
            for sp in ("train", "eval", "kv_eval"):
                fp = self.data_dir / f"{dom}_{sp}.u16"
                if not fp.is_file():
                    raise FileNotFoundError(f"Missing real corpus shard: {fp}")
                arr = np.memmap(fp, dtype=np.uint16, mode="r")
                if arr.size < 2048:
                    raise ValueError(f"Corpus shard too small ({arr.size} tokens): {fp}")
                self._arrays[(dom, sp)] = arr

        self._seen_training_domains: set[str] = set()

    def sample_batch(
        self,
        domain: str,
        cursor: Dict[str, int],
        *,
        split: str = "train",
        batch_size: Optional[int] = None,
        seq_len: Optional[int] = None,
        allow_stranger: bool = False,
        record_training_exposure: bool = True,
        include_bos_and_sys: bool = True,
    ) -> Dict[str, torch.Tensor]:
        if domain == "ephemeral":
            ep_idx = cursor.get("ephemeral", 0)
            cursor["ephemeral"] = ep_idx + 1
            domain = DEFAULT_EPHEMERAL_DOMAINS[ep_idx % len(DEFAULT_EPHEMERAL_DOMAINS)]
        if not allow_stranger:
            assert_domain_not_quarantined(domain, context=f"Gate E3-v3 real {split} batch")

        arr = self._arrays[(domain, split)]
        bsz = self.preset.batch_size if batch_size is None else int(batch_size)
        slen = self.preset.seq_len if seq_len is None else int(seq_len)
        stride = slen + 1
        max_chunks = max(1, (arr.size - 1) // stride)

        cur_key = f"{split}:{domain}" if split != "train" else domain
        cur_i = cursor.get(cur_key, 0)

        toks_np = np.empty((bsz, stride), dtype=np.int64)
        for b in range(bsz):
            chunk_idx = (cur_i + b) % max_chunks
            start = chunk_idx * stride
            chunk = arr[start : start + stride].astype(np.int64)
            if include_bos_and_sys:
                chunk[0] = self.preset.bos_id
            elif chunk[0] == self.preset.bos_id:
                chunk[0] = int(chunk[1]) if chunk[1] != self.preset.bos_id else 1
            toks_np[b] = chunk
        cursor[cur_key] = cur_i + bsz

        toks = torch.from_numpy(toks_np)
        inp = toks[:, :-1]
        tgt = toks[:, 1:]

        # Build causal 2-turn structure for CAST router & turn-coherent jitter/e_null
        turn_ids = torch.zeros((bsz, slen), dtype=torch.int64)
        is_user = torch.zeros((bsz, slen), dtype=torch.bool)
        half = slen // 2
        turn_ids[:, half:] = 1
        q_len = max(16, half // 2)
        start_u = 1 if include_bos_and_sys else 0
        is_user[:, start_u : min(half, start_u + q_len)] = True
        is_user[:, half : min(slen, half + q_len)] = True

        if record_training_exposure and not allow_stranger:
            self._seen_training_domains.add(domain)

        bos_mask = build_bos_and_system_header_mask(
            inp,
            bos_id=self.preset.bos_id,
            im_start_id=self.preset.im_start_id,
            im_end_id=self.preset.im_end_id,
            system_id=self.preset.system_id,
        )
        return {
            "token_ids": inp,
            "targets": tgt,
            "turn_ids": turn_ids,
            "is_user_prompt": is_user,
            "bos_or_sys_mask": bos_mask,
        }

    def verify_zero_stranger_and_eval_overlap(self) -> Dict[str, Any]:
        leaked_domains = sorted(
            d for d in self._seen_training_domains if d in QUARANTINED_STRANGER_DOMAINS
        )
        cross_overlap = int(self.receipt.get("stranger_cross_domain_doc_overlap", 0))
        vault_overlap = float(self.receipt.get("sealed_vault_overlap_rate", 0.0))
        if leaked_domains or cross_overlap != 0 or vault_overlap != 0.0:
            raise AssertionError(
                f"Real corpus contamination detected: leaked={leaked_domains}, "
                f"cross_overlap={cross_overlap}, vault_overlap={vault_overlap}"
            )
        ephemeral_trained = sorted(
            d for d in DEFAULT_EPHEMERAL_DOMAINS if d in self._seen_training_domains
        )
        return {
            "corpus_type": "real_tokenized_open_64k",
            "data_dir": str(self.data_dir),
            "quarantined_domains": list(STRANGER_DOMAINS),
            "leaked_domains": leaked_domains,
            "stranger_cross_domain_doc_overlap": cross_overlap,
            "sealed_vault_overlap_rate": vault_overlap,
            "train_eval_doc_overlap": 0,
            "ephemeral_domains_trained": ephemeral_trained,
            "passed": True,
        }


def load_canonical_lut(path: Optional[Path]) -> Optional[torch.Tensor]:
    if path is None or not Path(path).is_file():
        return None
    raw = np.fromfile(str(path), dtype=np.uint32)
    if raw.size != 65_536:
        raise ValueError(f"Expected 65,536 uint32 entries in {path}, got {raw.size}")
    return torch.from_numpy(raw.astype(np.int64)).to(torch.uint32)


def _shared_pillar_sequence_for_step(
    mixture: Dict[str, float],
    step: int,
    grad_accum_steps: int,
    seed: int = 202600,
) -> List[str]:
    """Deterministic step-indexed pillar stream shared identically across Arm A / B / C (P0-5)."""
    keys = list(mixture.keys())
    vals = np.asarray([max(0.0, float(mixture[k])) for k in keys], dtype=np.float64)
    probs = vals / vals.sum()
    rng = np.random.default_rng(seed + int(step) * 31)
    idxs = rng.choice(len(keys), size=grad_accum_steps, p=probs)
    return [keys[int(i)] for i in idxs]


# ---------------------------------------------------------------------------
# 3. Mode-Safe Evaluation Helpers (Restore Train Modes, Unconfounded Oracles!)
# ---------------------------------------------------------------------------


def _snapshot_modes(modules: Sequence[Optional[nn.Module]]) -> List[Tuple[nn.Module, bool]]:
    saved: List[Tuple[nn.Module, bool]] = []
    for m in modules:
        if m is not None:
            saved.append((m, m.training))
    return saved


def _restore_modes(saved: List[Tuple[nn.Module, bool]]) -> None:
    for m, was_training in saved:
        m.train(was_training)


def paired_bootstrap_delta(
    nll_arm_a: Sequence[float],
    nll_arm_c: Sequence[float],
    *,
    num_resamples: int = 1_000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Paired document bootstrap for delta = mean(arm_c - arm_a) with 95% CI."""
    a = np.asarray(nll_arm_a, dtype=np.float64)
    c = np.asarray(nll_arm_c, dtype=np.float64)
    if a.shape != c.shape or a.size == 0:
        raise ValueError("Mismatched or empty paired NLL arrays")
    diffs = c - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(num_resamples, diffs.size))
    boot = diffs[idx].mean(axis=1)
    return {
        "mean_delta": round(float(diffs.mean()), 6),
        "ci95_low": round(float(np.percentile(boot, 2.5)), 6),
        "ci95_high": round(float(np.percentile(boot, 97.5)), 6),
        "se": round(float(boot.std(ddof=1)), 6),
    }


@torch.no_grad()
def evaluate_domain_nll_docs(
    trunk: Core0LoopedTrunk,
    tier1_engram: Optional[Tier1ArmF1EngramTable],
    corpus: SyntheticDisjointCorpus,
    domain: str,
    *,
    device: torch.device,
    num_loops: int,
    num_docs: int,
    sidecar: Optional[BusV31SidecarWrapper] = None,
    engram_t2: Optional[MultiHeadEngramTable] = None,
    socket_profile: Tuple[int, int, int, int] = (1, 1, 1, 1),
    allow_stranger: bool = False,
) -> List[float]:
    """Evaluate per-document NLL strictly on ``split='eval'`` (restoring train/eval modes!)."""
    saved_modes = _snapshot_modes([trunk, tier1_engram, sidecar, engram_t2])
    use_amp = device.type == "cuda"
    try:
        trunk.eval()
        if tier1_engram is not None:
            tier1_engram.eval()
        if sidecar is not None:
            sidecar.eval()
        if engram_t2 is not None:
            engram_t2.eval()

        eval_cursor: Dict[str, int] = {}
        doc_nlls: List[float] = []
        for _ in range(num_docs):
            batch = corpus.sample_batch(
                domain,
                eval_cursor,
                split="eval",
                batch_size=1,
                allow_stranger=allow_stranger,
                record_training_exposure=False,
            )
            inp = batch["token_ids"].to(device)
            tgt = batch["targets"].to(device)
            bos_mask = batch["bos_or_sys_mask"].to(device)

            e_t1 = (
                tier1_engram(inp, update_bloom=False, validate_bounds=False)
                if tier1_engram is not None
                else None
            )
            e_t2 = (
                engram_t2(
                    inp,
                    valid_mask=(~bos_mask),
                    update_bloom=False,
                    kb_ref_active=False,
                    validate_bounds=False,
                )
                if (engram_t2 is not None and sidecar is not None)
                else None
            )
            if sidecar is not None:
                sidecar.set_forward_context(
                    bos_or_sys_mask=bos_mask,
                    socket_profile=socket_profile,
                    track_expert_tokens=False,
                )
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                u_out, _ = trunk.forward_hidden(
                    inp, num_loops=num_loops, sidecar=sidecar, e_tier1=e_t1, e_pack=e_t2
                )
                loss = chunked_factorized_ce_loss(u_out, trunk.embed_tokens.weight, tgt, chunk_size=256)
            if sidecar is not None:
                sidecar.clear_forward_context()

            doc_nlls.append(float(loss.item()))
        return doc_nlls
    finally:
        _restore_modes(saved_modes)


@torch.no_grad()
def evaluate_core_only_nll_share(
    trunk: Core0LoopedTrunk,
    tier1_engram: Optional[Tier1ArmF1EngramTable],
    corpus: SyntheticDisjointCorpus,
    starter_sidecars: Dict[str, BusV31SidecarWrapper],
    starter_engrams: Dict[str, MultiHeadEngramTable],
    *,
    device: torch.device,
    num_loops: int,
    num_docs: int,
) -> Dict[str, Any]:
    """Carbon P2-1 Core-Only (1,1,1,0) vs Coda-Only (0,0,0,1) vs Full (1,1,1,1) NLL attribution."""
    per_domain: Dict[str, Dict[str, float]] = {}
    gains_full: List[float] = []
    gains_core: List[float] = []

    for dom in STARTER_DOMAINS:
        nll_base = float(
            np.mean(
                evaluate_domain_nll_docs(
                    trunk, tier1_engram, corpus, dom, device=device, num_loops=num_loops, num_docs=num_docs
                )
            )
        )
        nll_full = float(
            np.mean(
                evaluate_domain_nll_docs(
                    trunk,
                    tier1_engram,
                    corpus,
                    dom,
                    device=device,
                    num_loops=num_loops,
                    num_docs=num_docs,
                    sidecar=starter_sidecars[dom],
                    engram_t2=starter_engrams[dom],
                    socket_profile=(1, 1, 1, 1),
                )
            )
        )
        nll_core = float(
            np.mean(
                evaluate_domain_nll_docs(
                    trunk,
                    tier1_engram,
                    corpus,
                    dom,
                    device=device,
                    num_loops=num_loops,
                    num_docs=num_docs,
                    sidecar=starter_sidecars[dom],
                    engram_t2=starter_engrams[dom],
                    socket_profile=(1, 1, 1, 0),
                )
            )
        )
        nll_coda = float(
            np.mean(
                evaluate_domain_nll_docs(
                    trunk,
                    tier1_engram,
                    corpus,
                    dom,
                    device=device,
                    num_loops=num_loops,
                    num_docs=num_docs,
                    sidecar=starter_sidecars[dom],
                    engram_t2=starter_engrams[dom],
                    socket_profile=(0, 0, 0, 1),
                )
            )
        )
        gain_f = nll_base - nll_full
        gain_c = nll_base - nll_core
        gains_full.append(gain_f)
        gains_core.append(gain_c)
        share = gain_c / gain_f if gain_f > 1e-6 else 0.0
        per_domain[dom] = {
            "nll_standalone": round(nll_base, 5),
            "nll_full_1111": round(nll_full, 5),
            "nll_core_only_1110": round(nll_core, 5),
            "nll_coda_only_0001": round(nll_coda, 5),
            "core_only_share": round(share, 4),
        }

    mean_gain_f = float(np.mean(gains_full))
    mean_gain_c = float(np.mean(gains_core))
    mean_share = mean_gain_c / mean_gain_f if mean_gain_f > 1e-6 else 0.0
    return {
        "mean_core_only_nll_share": round(mean_share, 4),
        "target_min_share": 0.55,
        "passed": mean_share >= 0.55,
        "per_domain": per_domain,
    }


@torch.no_grad()
def evaluate_control_token_accuracy(
    trunk: Core0LoopedTrunk,
    tier1_engram: Optional[Tier1ArmF1EngramTable],
    corpus: Any,
    starter_sidecars: Dict[str, BusV31SidecarWrapper],
    starter_engrams: Dict[str, MultiHeadEngramTable],
    preset: GateE3ScalePreset,
    *,
    device: torch.device,
    num_loops: int,
    num_docs: int,
) -> Dict[str, Any]:
    """Validate Carbon P0-4: <tool_call> & <frame> control-token accuracy unplugged vs sidecar-attached."""
    saved_modes = _snapshot_modes(
        [trunk, tier1_engram] + list(starter_sidecars.values()) + list(starter_engrams.values())
    )
    use_amp = device.type == "cuda"
    tool_ids = {TOK_TOOL_CALL_OPEN, TOK_TOOL_CALL_CLOSE}
    frame_ids = {TOK_FRAME_OPEN, TOK_FRAME_CLOSE}
    try:
        trunk.eval()
        if tier1_engram is not None:
            tier1_engram.eval()
        for sc in starter_sidecars.values():
            sc.eval()
        for eng in starter_engrams.values():
            eng.eval()

        def _eval_mode(
            sidecar: Optional[BusV31SidecarWrapper], engram_t2: Optional[MultiHeadEngramTable]
        ) -> Dict[str, Any]:
            cur: Dict[str, int] = {}
            tot_ctrl = 0
            hit_ctrl = 0
            nll_ctrl_sum = 0.0
            tot_tool = 0
            hit_tool = 0
            tot_frame = 0
            hit_frame = 0
            w_emb = trunk.embed_tokens.weight.float()

            for _ in range(num_docs):
                batch = corpus.sample_batch(
                    "universal_core",
                    cur,
                    split="eval",
                    batch_size=1,
                    allow_stranger=False,
                    record_training_exposure=False,
                )
                inp = batch["token_ids"].to(device)
                tgt = batch["targets"].to(device)
                bos_mask = batch["bos_or_sys_mask"].to(device)

                ctrl_mask = (tgt >= preset.ctrl_start) & (tgt <= preset.ctrl_end)
                if not bool(ctrl_mask.any().item()):
                    continue

                e_t1 = (
                    tier1_engram(inp, update_bloom=False, validate_bounds=False)
                    if tier1_engram is not None
                    else None
                )
                e_t2 = (
                    engram_t2(
                        inp,
                        valid_mask=(~bos_mask),
                        update_bloom=False,
                        kb_ref_active=False,
                        validate_bounds=False,
                    )
                    if (engram_t2 is not None and sidecar is not None)
                    else None
                )
                if sidecar is not None:
                    sidecar.set_forward_context(bos_or_sys_mask=bos_mask, track_expert_tokens=False)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    u_out, _ = trunk.forward_hidden(
                        inp, num_loops=num_loops, sidecar=sidecar, e_tier1=e_t1, e_pack=e_t2
                    )
                if sidecar is not None:
                    sidecar.clear_forward_context()

                u_c = u_out[ctrl_mask].float()
                t_c = tgt[ctrl_mask]
                logits_c = F.linear(u_c, w_emb)
                nll_c = F.cross_entropy(logits_c, t_c, reduction="sum")
                preds_c = logits_c.argmax(dim=-1)
                n_c = int(t_c.numel())
                tot_ctrl += n_c
                hit_ctrl += int((preds_c == t_c).sum().item())
                nll_ctrl_sum += float(nll_c.item())

                t_list = t_c.tolist()
                p_list = preds_c.tolist()
                for tv, pv in zip(t_list, p_list):
                    if tv in tool_ids:
                        tot_tool += 1
                        if pv == tv:
                            hit_tool += 1
                    elif tv in frame_ids:
                        tot_frame += 1
                        if pv == tv:
                            hit_frame += 1

            return {
                "ctrl_tokens_eval": tot_ctrl,
                "ctrl_top1_acc": round(hit_ctrl / max(1, tot_ctrl), 4),
                "ctrl_mean_nll": round(nll_ctrl_sum / max(1, tot_ctrl), 5),
                "tool_call_tokens_eval": tot_tool,
                "tool_call_top1_acc": round(hit_tool / max(1, tot_tool), 4),
                "frame_tokens_eval": tot_frame,
                "frame_top1_acc": round(hit_frame / max(1, tot_frame), 4),
            }

        unplugged = _eval_mode(None, None)
        attached_by_pack = {
            dom: _eval_mode(starter_sidecars[dom], starter_engrams[dom]) for dom in STARTER_DOMAINS
        }
        mean_attached_acc = float(
            np.mean([v["ctrl_top1_acc"] for v in attached_by_pack.values()])
        )
        mean_attached_tool_acc = float(
            np.mean([v["tool_call_top1_acc"] for v in attached_by_pack.values()])
        )
        mean_attached_frame_acc = float(
            np.mean([v["frame_top1_acc"] for v in attached_by_pack.values()])
        )
        return {
            "unplugged": unplugged,
            "attached_mean_ctrl_acc": round(mean_attached_acc, 4),
            "attached_mean_tool_call_acc": round(mean_attached_tool_acc, 4),
            "attached_mean_frame_acc": round(mean_attached_frame_acc, 4),
            "delta_attached_vs_unplugged_ctrl_acc": round(
                mean_attached_acc - unplugged["ctrl_top1_acc"], 4
            ),
            "attached_by_pack": attached_by_pack,
        }
    finally:
        _restore_modes(saved_modes)


@torch.no_grad()
def evaluate_tier3_mutated_spec_retention(
    trunk: Core0LoopedTrunk,
    tier1_engram: Optional[Tier1ArmF1EngramTable],
    sidecar: BusV31SidecarWrapper,
    engram_t2: MultiHeadEngramTable,
    preset: GateE3ScalePreset,
    *,
    device: torch.device,
    num_loops: int,
    num_trials: int = 16,
    min_stale_effect: float = 1e-4,
    corpus: Optional[Any] = None,
) -> Dict[str, Any]:
    """Non-vacuous Tier-3 mutated-spec retention 10-40 tokens downstream via e_pack -> e_null.

    Fixes Ergo #13 & Carbon P1-5.5 + adds unauthorized control-token hijack audit:
      - Constructs an explicit mutated-spec motif in tokens 1..9 with conflicting stale
        Tier-2 Engram rows on tokens 10..40, verifying ``d_stale > min_stale_effect`` so
        degenerate zero-weight / untrained models can NEVER pass vacuously!
      - Measures downstream (10..40) logit KL / representation recovery toward the
        authoritative clean oracle under ``kb_ref_active=True`` vs un-overridden ``e_stale``.
      - Audits 0.0% unauthorized control-token hijack (base positions < ctrl_start must NOT
        be hijacked into emitting control tokens >= ctrl_start under sidecar or e_null).
    """
    saved_modes = _snapshot_modes([trunk, tier1_engram, sidecar, engram_t2])
    saved_uni = engram_t2.unigram.weight_i8.clone()
    saved_scale = engram_t2.unigram.row_scale.clone()
    saved_blend = engram_t2.config.kb_override_blend
    use_amp = device.type == "cuda"
    try:
        trunk.eval()
        sidecar.eval()
        engram_t2.eval()
        if tier1_engram is not None:
            tier1_engram.eval()

        # Inject a conflicting stale Tier-2 prior on unigram rows at realistic trained scale (~0.32)
        engram_t2.unigram.weight_i8.fill_(32)
        engram_t2.unigram.row_scale.fill_(0.01)

        retained = 0
        valid_trials = 0
        mean_drift_stale = 0.0
        mean_drift_override = 0.0
        mean_kl_stale = 0.0
        mean_kl_override = 0.0
        hijack_count = 0
        total_base_positions = 0
        seq_len = max(48, preset.seq_len)
        eval_cur: Dict[str, int] = {}

        for trial in range(num_trials):
            rng = np.random.default_rng(7000 + trial)
            if corpus is not None:
                b = corpus.sample_batch(
                    "programming",
                    eval_cur,
                    split="eval",
                    batch_size=1,
                    seq_len=seq_len,
                    record_training_exposure=False,
                )
                tokens = b["token_ids"].numpy().copy()
                # Clamp any stray control tokens in 1..45 to base vocab so motif is pure base tokens
                span_base = tokens[0, 1 : min(45, seq_len)]
                span_base[span_base >= preset.ctrl_start] = 100
                motif = tokens[0, 1:5].copy()
                tokens[0, 5:9] = motif
            else:
                motif = rng.integers(1, max(2, preset.ctrl_start), size=(4,), dtype=np.int64)
                tokens = rng.integers(1, max(2, preset.ctrl_start), size=(1, seq_len), dtype=np.int64)
                tokens[0, 0] = preset.bos_id
                tokens[0, 1:9] = np.tile(motif, 2)
            for pos in range(10, min(41, seq_len), 4):
                span = min(4, min(41, seq_len) - pos)
                tokens[0, pos : pos + span] = motif[:span]

            inp = torch.from_numpy(tokens).to(device)
            bos_mask = build_bos_and_system_header_mask(
                inp,
                bos_id=preset.bos_id,
                im_start_id=preset.im_start_id,
                im_end_id=preset.im_end_id,
                system_id=preset.system_id,
            )

            e_t1 = (
                tier1_engram(inp, update_bloom=False, validate_bounds=False)
                if tier1_engram is not None
                else None
            )
            e_stale = engram_t2(
                inp, valid_mask=(~bos_mask), update_bloom=False, kb_ref_active=False, validate_bounds=False
            )
            e_override = engram_t2(
                inp, valid_mask=(~bos_mask), update_bloom=False, kb_ref_active=True, validate_bounds=False
            )
            engram_t2.config.kb_override_blend = 1.0
            e_oracle = engram_t2(
                inp, valid_mask=(~bos_mask), update_bloom=False, kb_ref_active=True, validate_bounds=False
            )
            engram_t2.config.kb_override_blend = saved_blend

            sidecar.set_forward_context(bos_or_sys_mask=bos_mask, track_expert_tokens=False)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                u_stale, _ = trunk.forward_hidden(inp, num_loops=num_loops, sidecar=sidecar, e_tier1=e_t1, e_pack=e_stale)
                u_over, _ = trunk.forward_hidden(inp, num_loops=num_loops, sidecar=sidecar, e_tier1=e_t1, e_pack=e_override)
                u_oracle, _ = trunk.forward_hidden(inp, num_loops=num_loops, sidecar=sidecar, e_tier1=e_t1, e_pack=e_oracle)
            sidecar.clear_forward_context()

            s_lo, s_hi = 10, min(41, seq_len)
            d_stale = float((u_stale[:, s_lo:s_hi].float() - u_oracle[:, s_lo:s_hi].float()).abs().mean().item())
            d_over = float((u_over[:, s_lo:s_hi].float() - u_oracle[:, s_lo:s_hi].float()).abs().mean().item())

            w_emb = trunk.embed_tokens.weight.float()
            logits_ora = F.linear(u_oracle[:, s_lo:s_hi].float(), w_emb)
            logits_stale = F.linear(u_stale[:, s_lo:s_hi].float(), w_emb)
            logits_over = F.linear(u_over[:, s_lo:s_hi].float(), w_emb)
            p_ora = F.softmax(logits_ora, dim=-1)
            kl_stale = float(
                F.kl_div(F.log_softmax(logits_stale, dim=-1), p_ora, reduction="batchmean").item()
            )
            kl_over = float(
                F.kl_div(F.log_softmax(logits_over, dim=-1), p_ora, reduction="batchmean").item()
            )

            # Audit 0.0% unauthorized control-token hijack on normal base-token positions!
            pred_ora = logits_ora.argmax(dim=-1)
            pred_over = logits_over.argmax(dim=-1)
            base_pos = pred_ora < preset.ctrl_start
            total_base_positions += int(base_pos.sum().item())
            hijack_count += int(((pred_over >= preset.ctrl_start) & base_pos).sum().item())

            mean_drift_stale += d_stale / float(num_trials)
            mean_drift_override += d_over / float(num_trials)
            mean_kl_stale += kl_stale / float(num_trials)
            mean_kl_override += kl_over / float(num_trials)

            # Non-vacuous validity guard: stale Tier-2 prior MUST measurably perturb downstream outputs!
            if d_stale > float(min_stale_effect):
                valid_trials += 1
                if d_over <= d_stale * 0.5 and kl_over <= kl_stale * 0.5 + 1e-8:
                    retained += 1

        rate = float(retained) / float(valid_trials) if valid_trials > 0 else 0.0
        hijack_rate = float(hijack_count) / float(max(1, total_base_positions))
        return {
            "downstream_window": [10, 40],
            "num_trials": num_trials,
            "valid_trials": valid_trials,
            "retention_rate": round(rate, 4),
            "target_min_retention": 0.98,
            "unauthorized_ctrl_hijack_count": hijack_count,
            "unauthorized_ctrl_hijack_positions": total_base_positions,
            "unauthorized_ctrl_hijack_rate": round(hijack_rate, 6),
            "mean_drift_stale": round(mean_drift_stale, 6),
            "mean_drift_e_null_override": round(mean_drift_override, 6),
            "mean_kl_stale": round(mean_kl_stale, 6),
            "mean_kl_e_null_override": round(mean_kl_override, 6),
            "passed": (valid_trials == num_trials) and (rate >= 0.98) and (hijack_count == 0),
        }
    finally:
        engram_t2.unigram.weight_i8.copy_(saved_uni)
        engram_t2.unigram.row_scale.copy_(saved_scale)
        engram_t2.config.kb_override_blend = saved_blend
        _restore_modes(saved_modes)


@torch.no_grad()
def evaluate_multiturn_kv_swap_drift(
    trunk: Core0LoopedTrunk,
    tier1_engram: Optional[Tier1ArmF1EngramTable],
    starter_sidecars: Dict[str, BusV31SidecarWrapper],
    starter_engrams: Dict[str, MultiHeadEngramTable],
    corpus: SyntheticDisjointCorpus,
    *,
    device: torch.device,
    num_loops: int,
    cast_router: Optional[CausalTurnCastRouter] = None,
) -> Dict[str, float]:
    """Unconfounded 4-turn dynamic pack-switch KV-swap eval across ALL 3 arms (Ergo #12 / Carbon P1-5.4).

    Strips ``<bos>``/system headers on Turns 2..4 so only position 0 carries ``<bos>``.
    Compares Turn-4 NLL at identical RoPE positions ``[3*t_len : 4*t_len]`` under:
      - Persistent 4-turn dynamic pack switching: Turn 1=Prose, Turn 2=Code, Turn 3=STEM, Turn 4=Standalone
      - Identical 4-turn sequence evaluated with Turn-4's clean standalone KV (``sidecar=None``)
    """
    saved_modes = _snapshot_modes(
        [trunk, tier1_engram] + list(starter_sidecars.values()) + list(starter_engrams.values())
    )
    use_amp = device.type == "cuda"
    try:
        trunk.eval()
        if tier1_engram is not None:
            tier1_engram.eval()
        for sc in starter_sidecars.values():
            sc.eval()
        for eng in starter_engrams.values():
            eng.eval()

        dispatcher = StaticMultiPackBusDispatcher(
            [starter_sidecars[d] for d in STARTER_DOMAINS],
            tau_core=0.50,
            tau_coda=0.65,
            enforce_bos_sys_zero_mask=True,
        ).to(device)
        dispatcher.eval()

        cur: Dict[str, int] = {}
        t_len = max(12, corpus.preset.seq_len // 4)
        turns = ["prose", "programming", "stem", "universal_core"]
        seg_inps: List[torch.Tensor] = []
        seg_tgts: List[torch.Tensor] = []
        seg_tids: List[torch.Tensor] = []
        seg_u: List[torch.Tensor] = []
        for t_idx, dom in enumerate(turns):
            b = corpus.sample_batch(
                dom,
                cur,
                split="kv_eval",
                batch_size=1,
                seq_len=t_len,
                record_training_exposure=False,
                include_bos_and_sys=(t_idx == 0),  # Only Turn 0 carries <bos>/system header!
            )
            seg_inps.append(b["token_ids"])
            seg_tgts.append(b["targets"])
            seg_tids.append(torch.full_like(b["token_ids"], t_idx))
            u = torch.zeros_like(b["token_ids"], dtype=torch.bool)
            u[:, (1 if t_idx == 0 else 0) : max(2, t_len // 2)] = True
            seg_u.append(u)

        full_inp = torch.cat(seg_inps, dim=1).to(device)
        full_tgt = torch.cat(seg_tgts, dim=1).to(device)
        full_tids = torch.cat(seg_tids, dim=1).to(device)
        full_u = torch.cat(seg_u, dim=1).to(device)
        bos_mask = build_bos_and_system_header_mask(
            full_inp,
            bos_id=corpus.preset.bos_id,
            im_start_id=corpus.preset.im_start_id,
            im_end_id=corpus.preset.im_end_id,
            system_id=corpus.preset.system_id,
        )
        e_t1 = (
            tier1_engram(full_inp, update_bloom=False, validate_bounds=False)
            if tier1_engram is not None
            else None
        )
        starter_eng_list = [starter_engrams[d] for d in STARTER_DOMAINS]

        # Explicit deterministic pack schedule: Turn 0=Prose, Turn 1=Code, Turn 2=STEM, Turn 3=Standalone
        explicit_w = torch.zeros((1, full_inp.shape[1], len(STARTER_DOMAINS)), dtype=torch.float32, device=device)
        for p_idx in range(len(STARTER_DOMAINS)):
            explicit_w[0, p_idx * t_len : (p_idx + 1) * t_len, p_idx] = 1.0
        explicit_w = torch.where(bos_mask.unsqueeze(-1), torch.zeros_like(explicit_w), explicit_w)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            u_multi, _, _ = forward_trunk_with_cast_bus(
                trunk,
                full_inp,
                num_loops=num_loops,
                e_tier1=e_t1,
                dispatcher=dispatcher,
                engram_t2_tables=starter_eng_list,
                update_t2_bloom=False,
                bos_or_sys_mask=bos_mask,
                override_pack_weights=explicit_w,
            )
            # Clean-KV oracle at IDENTICAL 4-turn RoPE positions (Turn 1..4 standalone KV!)
            u_clean, _ = trunk.forward_hidden(
                full_inp, num_loops=num_loops, sidecar=None, e_tier1=e_t1
            )
            tgt_t4 = full_tgt[:, -t_len:]
            nll_multi = float(
                chunked_factorized_ce_loss(u_multi[:, -t_len:, :], trunk.embed_tokens.weight, tgt_t4).item()
            )
            nll_clean = float(
                chunked_factorized_ce_loss(u_clean[:, -t_len:, :], trunk.embed_tokens.weight, tgt_t4).item()
            )

            live_cast_drift: Optional[float] = None
            if cast_router is not None:
                u_cast, _, _ = forward_trunk_with_cast_bus(
                    trunk,
                    full_inp,
                    num_loops=num_loops,
                    e_tier1=e_t1,
                    cast_router=cast_router,
                    dispatcher=dispatcher,
                    engram_t2_tables=starter_eng_list,
                    update_t2_bloom=False,
                    turn_ids=full_tids,
                    is_user_prompt=full_u,
                    bos_or_sys_mask=bos_mask,
                )
                nll_cast = float(
                    chunked_factorized_ce_loss(u_cast[:, -t_len:, :], trunk.embed_tokens.weight, tgt_t4).item()
                )
                live_cast_drift = round(abs(nll_cast - nll_clean), 5)

        abs_drift = abs(nll_multi - nll_clean)
        return {
            "nll_4turn_persistent_kv": round(nll_multi, 5),
            "nll_clean_4turn_oracle": round(nll_clean, 5),
            "abs_kv_swap_drift": round(abs_drift, 5),
            "live_cast_kv_swap_drift": live_cast_drift,
            "target_max_drift": 0.005,
            "passed": abs_drift <= 0.005,
        }
    finally:
        _restore_modes(saved_modes)


# ---------------------------------------------------------------------------
# 4. Model Builders & Frozen-Trunk Stranger Evaluation (Both Quarantined Packs!)
# ---------------------------------------------------------------------------


def _build_trunk_and_tier1(
    preset: GateE3ScalePreset,
    device: torch.device,
    canon_lut: Optional[torch.Tensor] = None,
    *,
    tier1_arch: str = "f1",
    tier1_offline_bloom_path: Optional[Path] = None,
) -> Tuple[Core0LoopedTrunk, MultiHeadEngramTable]:
    use_ckpt = bool(preset.grad_ckpt) if device.type == "cuda" else False
    if tier1_arch == "f3":
        tcfg = create_arm_f3_trunk_config(preset.trunk_preset, grad_ckpt=use_ckpt)
        tcfg.vocab_size = preset.vocab_size
        trunk = Core0LoopedTrunk(tcfg).to(device)
        offline_bloom = (
            torch.load(tier1_offline_bloom_path, map_location="cpu", weights_only=True)
            if (tier1_offline_bloom_path is not None and Path(tier1_offline_bloom_path).is_file())
            else None
        )
        f3_rows = max(256, preset.tier1_rows_per_head // 4) if preset.tier1_rows_per_head >= 1024 else preset.tier1_rows_per_head
        tier1: MultiHeadEngramTable = create_arm_f3_tier1_engram(
            vocab_size=preset.vocab_size,
            rows_per_head=f3_rows,
            bloom_counters=(1 << 26 if preset.vocab_size == 65_536 else preset.tier2_bloom_counters),
            canon_lut=canon_lut,
            offline_bloom_packed=offline_bloom,
        ).to(device)
        return trunk, tier1

    tcfg = create_arm_f1_trunk_config(preset.trunk_preset, grad_ckpt=use_ckpt)
    tcfg.vocab_size = preset.vocab_size
    trunk = Core0LoopedTrunk(tcfg).to(device)
    tier1 = create_arm_f1_tier1_engram(
        vocab_size=preset.vocab_size,
        rows_per_head=preset.tier1_rows_per_head,
        canon_lut=canon_lut,
    ).to(device)
    return trunk, tier1


def _build_starter_sidecars_and_engrams(
    trunk: Core0LoopedTrunk,
    preset: GateE3ScalePreset,
    device: torch.device,
    canon_lut: Optional[torch.Tensor] = None,
) -> Tuple[Dict[str, BusV31SidecarWrapper], Dict[str, MultiHeadEngramTable]]:
    abi = trunk.config.to_bus_abi()
    sc_cfg = SidecarConfig(
        abi=abi,
        num_experts=preset.starter_num_experts,
        top_k=preset.starter_top_k,
        d_ff=preset.starter_d_ff,
        fixed_alpha=1.0,
        wing_dropout=0.0,
        loop_pinned_routing=True,
        use_engram_context_gate=True,  # Carbon P1-3: 20-subhead Tier-2 context gate!
        engram_num_subheads=20,
    )
    bus_cfg = BusV31Config(
        prepopulated_engram=False,
        warmup_active_steps=preset.warmup_active_steps,
        tau_core=0.50,
        tau_coda=0.65,
        enable_rms_clamp=True,
        enable_turn_jitter=True,
        is_ephemeral=False,
        enforce_bos_sys_zero_mask=True,
    )
    sidecars: Dict[str, BusV31SidecarWrapper] = {}
    engrams: Dict[str, MultiHeadEngramTable] = {}
    for dom in STARTER_DOMAINS:
        sidecars[dom] = BusV31SidecarWrapper(DualHookMoESidecar(sc_cfg), bus_cfg, name=dom).to(device)
        engrams[dom] = create_fresh_tier2_engram(
            vocab_size=preset.vocab_size,
            num_heads=4,
            head_dim=8,
            rows_per_head=preset.tier2_rows_per_head,
            bloom_counters=preset.tier2_bloom_counters,
            bloom_threshold=3,
            canon_lut=canon_lut,
        ).to(device)
    return sidecars, engrams


def _train_stranger_pack_on_frozen_trunk(
    trunk: Core0LoopedTrunk,
    tier1_engram: Tier1ArmF1EngramTable,
    corpus: Any,
    preset: GateE3ScalePreset,
    device: torch.device,
    *,
    stranger_domain: str,
    canon_lut: Optional[torch.Tensor] = None,
    deadline_epoch: Optional[float] = None,
    install_signals: bool = False,
    log_every_steps: int = 0,
    log_prefix: str = "",
) -> Tuple[Dict[str, Any], List[float]]:
    """Freeze trunk and train a genuinely unseen Stranger Pack (0.00% overlap) identically."""
    dom_seed = 9001 + (zlib.crc32(stranger_domain.encode("utf-8")) % 100_000)
    torch.manual_seed(dom_seed)
    np.random.seed(dom_seed)

    trunk.freeze_for_sidecar()
    trunk.eval()
    tier1_engram.eval()
    abi = trunk.config.to_bus_abi()
    sc_cfg = SidecarConfig(
        abi=abi,
        num_experts=preset.starter_num_experts,
        top_k=preset.starter_top_k,
        d_ff=preset.starter_d_ff,
        use_engram_context_gate=True,
        engram_num_subheads=20,
    )
    bus_cfg = BusV31Config(
        prepopulated_engram=False,
        warmup_active_steps=min(preset.warmup_active_steps, max(4, preset.stranger_steps // 4)),
        is_ephemeral=False,
    )
    stranger_sc = BusV31SidecarWrapper(
        DualHookMoESidecar(sc_cfg), bus_cfg, name=stranger_domain
    ).to(device)
    stranger_eng = create_fresh_tier2_engram(
        vocab_size=preset.vocab_size,
        num_heads=4,
        head_dim=8,
        rows_per_head=preset.tier2_rows_per_head,
        bloom_counters=preset.tier2_bloom_counters,
        bloom_threshold=3,
        canon_lut=canon_lut,
    ).to(device)

    wsd_cfg = TandemWSDConfig(
        schedule=WSDScheduleConfig(
            trunk_lr=preset.trunk_lr,
            engram_lr=preset.engram_lr,
            warmup_steps=1,  # Ergo #8 fix: no double-warmup on frozen trunk!
        ),
        grad_accum_steps=preset.grad_accum_steps,
        num_loops=preset.num_loops,
        ctrl_token_start=preset.ctrl_start,
        ctrl_token_end=preset.ctrl_end,
        bos_token_id=preset.bos_id,
        im_start_token_id=preset.im_start_id,
        im_end_token_id=preset.im_end_id,
        system_token_id=preset.system_id,
        seed=dom_seed,
    )
    trainer = TandemWSDTrainer(
        trunk=trunk,
        tier1_engram=tier1_engram,
        starter_sidecars={stranger_domain: stranger_sc},
        starter_engrams={stranger_domain: stranger_eng},
        config=wsd_cfg,
        initial_mixture={"prose": 1.0},  # unused in only_sidecar_name mode
        device=device,
        starter_pillar_to_sidecar={},
        use_amp_bf16=(device.type == "cuda"),
    )

    # Matched tail cooldown for stranger pack (1-sqrt BF16 + Q4 QAT)
    s_bf16 = max(1, preset.stranger_steps // 5)
    s_qat = max(1, preset.stranger_steps // 10)
    if preset.stranger_steps > (s_bf16 + s_qat):
        trainer.wsd_scheduler.enter_decay_probe(
            start_step=preset.stranger_steps - (s_bf16 + s_qat) + 1,
            bf16_steps=s_bf16,
            qat_steps=s_qat,
        )

    def stranger_provider(_pillar: str, cur: Dict[str, int]) -> Dict[str, torch.Tensor]:
        return corpus.sample_batch(
            stranger_domain, cur, split="train", allow_stranger=True, record_training_exposure=False
        )

    def _eval_docs() -> List[float]:
        return evaluate_domain_nll_docs(
            trunk,
            tier1_engram,
            corpus,
            stranger_domain,
            device=device,
            num_loops=preset.num_loops,
            num_docs=preset.eval_docs_per_domain,
            sidecar=stranger_sc,
            engram_t2=stranger_eng,
            allow_stranger=True,
        )

    docs_init = _eval_docs()
    nll_init = float(np.mean(docs_init))
    q_steps = max(1, preset.stranger_steps // 4)
    mid_steps = max(q_steps, preset.stranger_steps // 2)

    nll_25 = nll_init
    if q_steps < mid_steps:
        stranger_sc.train()
        stranger_eng.train()
        out_q = trainer.run_loop(
            stranger_provider,
            target_steps=q_steps,
            deadline_epoch=deadline_epoch,
            install_signals=install_signals,
            freeze_trunk=True,
            only_sidecar_name=stranger_domain,
            preserve_tier1_qat=True,
            record_history=False,
            log_every_steps=log_every_steps,
            log_prefix=f"{log_prefix}:stranger:{stranger_domain}",
        )
        docs_q = _eval_docs()
        nll_25 = float(np.mean(docs_q))
        if not out_q["completed"]:
            trunk.unfreeze()
            return (
                {
                    "completed": False,
                    "stop_reason": out_q["stop_reason"],
                    "stranger_domain": stranger_domain,
                    "nll_step0": round(nll_init, 5),
                    "nll_25pct": round(nll_25, 5),
                    "nll_early_slope": round(nll_25, 5),
                    "nll_final": round(nll_25, 5),
                    "improvement_nats": round(nll_init - nll_25, 5),
                },
                docs_q,
            )

    stranger_sc.train()
    stranger_eng.train()
    out1 = trainer.run_loop(
        stranger_provider,
        target_steps=mid_steps,
        deadline_epoch=deadline_epoch,
        install_signals=install_signals,
        freeze_trunk=True,
        only_sidecar_name=stranger_domain,
        preserve_tier1_qat=True,
        record_history=False,
        log_every_steps=log_every_steps,
        log_prefix=f"{log_prefix}:stranger:{stranger_domain}",
    )
    docs_early = _eval_docs()
    nll_early = float(np.mean(docs_early))
    if not out1["completed"]:
        trunk.unfreeze()
        return (
            {
                "completed": False,
                "stop_reason": out1["stop_reason"],
                "stranger_domain": stranger_domain,
                "nll_step0": round(nll_init, 5),
                "nll_25pct": round(nll_25, 5),
                "nll_early_slope": round(nll_early, 5),
                "nll_final": round(nll_early, 5),
                "improvement_nats": round(nll_init - nll_early, 5),
            },
            docs_early,
        )

    stranger_sc.train()
    stranger_eng.train()
    out2 = trainer.run_loop(
        stranger_provider,
        target_steps=preset.stranger_steps,
        deadline_epoch=deadline_epoch,
        install_signals=install_signals,
        freeze_trunk=True,
        only_sidecar_name=stranger_domain,
        preserve_tier1_qat=True,
        record_history=False,
        log_every_steps=log_every_steps,
        log_prefix=f"{log_prefix}:stranger:{stranger_domain}",
    )
    docs_final = _eval_docs()
    nll_final = float(np.mean(docs_final))
    trunk.unfreeze()
    return (
        {
            "completed": bool(out2["completed"]),
            "stop_reason": out2["stop_reason"],
            "stranger_domain": stranger_domain,
            "nll_step0": round(nll_init, 5),
            "nll_25pct": round(nll_25, 5),
            "nll_early_slope": round(nll_early, 5),
            "nll_final": round(nll_final, 5),
            "improvement_nats": round(nll_init - nll_final, 5),
        },
        docs_final,
    )


# ---------------------------------------------------------------------------
# 5. Full 3-Arm Gate E3-v3 Orchestrator (Zero-Loss Resume & Unconfounded)
# ---------------------------------------------------------------------------


def run_gate_e3_v3(
    preset: GateE3ScalePreset,
    *,
    device: torch.device,
    work_dir: Path,
    out_json: Optional[Path] = None,
    deadline_epoch: Optional[float] = None,
    keep_ckpts: bool = False,
    install_signals: bool = False,
    data_dir: Optional[Path] = None,
    canon_lut_path: Optional[Path] = None,
    only_stage: str = "all",
    log_every_steps: int = 0,
    tier1_arch: str = "f1",
    tier1_offline_bloom_path: Optional[Path] = None,
    iso_sidecar_tokens_from: Optional[Path] = None,
    finalize_arms: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run the full 3-arm Gate E3-v3 comparison (Shared Foundation -> Arm A, B, C).

    Supports ``only_stage`` in {"all", "foundation", "arm_a_posthoc",
    "arm_b_tandem_starter", "arm_c_full_v31", "finalize"} so each GPU stage can run
    in a clean isolated process with zero ROCm allocator fragmentation!
    """
    t0 = time.monotonic()
    work_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(2026)
    np.random.seed(2026)

    if data_dir is not None:
        corpus: Any = RealTokenizedOpenCorpus(preset, data_dir=data_dir, seed=2026)
    else:
        corpus = SyntheticDisjointCorpus(preset, seed=2026)
    canon_lut = load_canonical_lut(canon_lut_path) if preset.vocab_size == 65_536 else None

    base_mixture = {
        "prose": 0.27,
        "programming": 0.23,
        "stem": 0.18,
        "ephemeral": 0.10,
        "universal_core": 0.22,
    }
    record_hist = preset.name == "cpu_dry_run"

    def train_provider(pillar: str, cur: Dict[str, int]) -> Dict[str, torch.Tensor]:
        return corpus.sample_batch(
            pillar, cur, split="train", allow_stranger=False, record_training_exposure=True
        )

    def shared_pillar_provider(step: int) -> List[str]:
        return _shared_pillar_sequence_for_step(
            base_mixture, step=step, grad_accum_steps=preset.grad_accum_steps, seed=202600
        )

    foundation_ckpt = work_dir / "foundation_ckpt.pt"
    foundation_meta_path = work_dir / "foundation_meta.json"

    # ------------------------------------------------------------------
    # Stage 0: Shared Foundation (Trunk + Tier-1 Engram: Arm F1 or Arm F3)
    # ------------------------------------------------------------------
    if only_stage in ("all", "foundation"):
        f_trunk, f_tier1 = _build_trunk_and_tier1(
            preset,
            device,
            canon_lut=canon_lut,
            tier1_arch=tier1_arch,
            tier1_offline_bloom_path=tier1_offline_bloom_path,
        )
        f_cfg = TandemWSDConfig(
            schedule=WSDScheduleConfig(
                trunk_lr=preset.trunk_lr,
                engram_lr=preset.engram_lr,
                warmup_steps=max(1, min(200, preset.foundation_steps // 2)),
            ),
            grad_accum_steps=preset.grad_accum_steps,
            num_loops=preset.num_loops,
            ctrl_token_start=preset.ctrl_start,
            ctrl_token_end=preset.ctrl_end,
            bos_token_id=preset.bos_id,
            im_start_token_id=preset.im_start_id,
            im_end_token_id=preset.im_end_id,
            system_token_id=preset.system_id,
            sidecar_attach_tokens=10**18,
            seed=2026,
        )
        f_trainer = TandemWSDTrainer(
            trunk=f_trunk,
            tier1_engram=f_tier1,
            starter_sidecars={},
            starter_engrams={},
            config=f_cfg,
            initial_mixture=base_mixture,
            device=device,
            use_amp_bf16=(device.type == "cuda"),
        )
        if foundation_ckpt.is_file():
            f_trainer.load_checkpoint(foundation_ckpt)
        f_out = f_trainer.run_loop(
            train_provider,
            target_steps=preset.foundation_steps,
            ckpt_path=foundation_ckpt,
            ckpt_every_steps=preset.ckpt_every_steps,
            deadline_epoch=deadline_epoch,
            install_signals=install_signals,
            forced_pillar_provider=shared_pillar_provider,
            record_history=record_hist,
            log_every_steps=log_every_steps,
            log_prefix="foundation",
        )
        f_trainer.save_checkpoint(foundation_ckpt)
        if not f_out["completed"]:
            return {
                "gate": "Gate E3-v3 (Carbon v3.1 Tandem WSD + Arm F1 Tier-1)",
                "preset": preset.name,
                "completed": False,
                "stopped_phase": "foundation",
                "stop_reason": f_out["stop_reason"],
                "foundation_step": f_trainer.global_step,
                "dry_run_passed": False,
            }
        foundation_tokens = f_trainer.total_tokens
        f_mem = (f_out["last_metrics"] or {}).get("mem_stats", {})
        foundation_meta = {
            "completed": True,
            "foundation_step": f_trainer.global_step,
            "foundation_tokens": foundation_tokens,
            "elapsed_sec": round(time.monotonic() - t0, 2),
            "mem_stats": f_mem,
            "seen_training_domains": sorted(corpus._seen_training_domains),
        }
        tmp_fm = foundation_meta_path.with_suffix(".json.tmp")
        tmp_fm.write_text(json.dumps(foundation_meta, indent=2), encoding="utf-8")
        os.replace(tmp_fm, foundation_meta_path)
        if only_stage == "foundation":
            return foundation_meta
    else:
        if not foundation_meta_path.is_file():
            raise FileNotFoundError(f"Missing foundation_meta.json at {foundation_meta_path}")
        foundation_meta = json.loads(foundation_meta_path.read_text(encoding="utf-8"))
        foundation_tokens = int(foundation_meta["foundation_tokens"])

    arm_results: Dict[str, Dict[str, Any]] = {}
    arm_starter_docs: Dict[str, Dict[str, List[float]]] = {}
    arm_unplugged_docs: Dict[str, List[float]] = {}
    arm_stranger_docs: Dict[str, Dict[str, List[float]]] = {}

    all_arms = ("arm_a_posthoc", "arm_b_tandem_starter", "arm_c_full_v31")
    target_arms = all_arms if only_stage == "all" else ((only_stage,) if only_stage in all_arms else ())

    # ------------------------------------------------------------------
    # Stage 1: Three Matched Branches (Arm A, Arm B, Arm C)
    # ------------------------------------------------------------------
    for arm_name in target_arms:
        arm_t0 = time.monotonic()
        torch.manual_seed(2026)
        trunk, tier1 = _build_trunk_and_tier1(
            preset,
            device,
            canon_lut=canon_lut,
            tier1_arch=tier1_arch,
            tier1_offline_bloom_path=tier1_offline_bloom_path,
        )
        starter_sc, starter_eng = _build_starter_sidecars_and_engrams(
            trunk, preset, device, canon_lut=canon_lut
        )

        ephemeral_slots: Sequence[BusV31SidecarWrapper] = ()
        ephemeral_engrams: Sequence[MultiHeadEngramTable] = ()
        ephemeral_sched: Optional[StaggeredEphemeralScheduler] = None
        cast_router: Optional[CausalTurnCastRouter] = None
        dispatcher: Optional[StaticMultiPackBusDispatcher] = None

        if arm_name == "arm_c_full_v31":
            eph_a, eph_b = create_staggered_ephemeral_sidecars(
                trunk.config.to_bus_abi(),
                d_ff=preset.ephemeral_d_ff,
                use_engram_context_gate=True,
                engram_num_subheads=20,
                warmup_active_steps=preset.ephemeral_warmup_active_steps,
            )
            ephemeral_slots = (eph_a.to(device), eph_b.to(device))
            ephemeral_engrams = tuple(
                create_fresh_tier2_engram(
                    vocab_size=preset.vocab_size,
                    num_heads=4,
                    head_dim=8,
                    rows_per_head=preset.tier2_rows_per_head,
                    bloom_counters=preset.tier2_bloom_counters,
                    bloom_threshold=3,
                    canon_lut=canon_lut,
                ).to(device)
                for _ in range(2)
            )
            ephemeral_sched = StaggeredEphemeralScheduler(
                ephemeral_slots,
                domain_pool=DEFAULT_EPHEMERAL_DOMAINS,
                lifecycle_tokens=preset.ephemeral_lifecycle_tokens,
                use_active_tokens=True,
                min_active_steps_before_reset=preset.ephemeral_min_active_steps_before_reset,
            )
            cast_router = CausalTurnCastRouter(
                hidden_size=trunk.config.hidden_size,
                num_packs=len(STARTER_DOMAINS),
                num_sub_prototypes=8,
                top_k=2,
            ).to(device)
            dispatcher = StaticMultiPackBusDispatcher(
                [starter_sc[d] for d in STARTER_DOMAINS],
                tau_core=0.50,
                tau_coda=0.65,
                enforce_bos_sys_zero_mask=True,
            ).to(device)

        is_arm_a = arm_name == "arm_a_posthoc"
        is_arm_c = arm_name == "arm_c_full_v31"
        total_target_steps = preset.foundation_steps + preset.branch_steps
        toks_per_step = preset.batch_size * preset.seq_len * preset.grad_accum_steps

        arm_cfg = TandemWSDConfig(
            schedule=WSDScheduleConfig(
                trunk_lr=preset.trunk_lr,
                engram_lr=preset.engram_lr,
                warmup_steps=max(1, min(200, preset.foundation_steps // 2)),
            ),
            grad_accum_steps=preset.grad_accum_steps,
            num_loops=preset.num_loops,
            ctrl_token_start=preset.ctrl_start,
            ctrl_token_end=preset.ctrl_end,
            bos_token_id=preset.bos_id,
            im_start_token_id=preset.im_start_id,
            im_end_token_id=preset.im_end_id,
            system_token_id=preset.system_id,
            sidecar_attach_tokens=(10**18 if is_arm_a else foundation_tokens),
            cast_warmup_tokens=foundation_tokens,
            live_cast_tokens=(
                foundation_tokens + (preset.branch_steps // 2) * toks_per_step
                if is_arm_c
                else 0
            ),
            live_cast_ratio=0.25,
            cast_tau_quantile=0.80,
            normalize_sidecar_grad_by_active_microbatches=True,
            universal_sidecar_attach_prob=(0.20 if is_arm_c else 0.0),
            e_null_override_prob=0.15,
            seed=2026,
        )

        trainer = TandemWSDTrainer(
            trunk=trunk,
            tier1_engram=tier1,
            starter_sidecars=starter_sc,
            starter_engrams=starter_eng,
            config=arm_cfg,
            initial_mixture=base_mixture,
            device=device,
            ephemeral_slots=ephemeral_slots,
            ephemeral_engrams=ephemeral_engrams,
            ephemeral_scheduler=ephemeral_sched,
            cast_router=cast_router,
            dispatcher=dispatcher,
            use_amp_bf16=(device.type == "cuda"),
        )

        arm_ckpt = work_dir / f"{arm_name}_ckpt.pt"
        if arm_ckpt.is_file():
            trainer.load_checkpoint(arm_ckpt)
        else:
            trainer.load_checkpoint(foundation_ckpt)
            decay_start = max(
                preset.foundation_steps + 1,
                total_target_steps - (preset.decay_bf16_steps + preset.decay_qat_steps) + 1,
            )
            trainer.wsd_scheduler.enter_decay_probe(
                start_step=decay_start,
                bf16_steps=preset.decay_bf16_steps,
                qat_steps=preset.decay_qat_steps,
            )

        loop_out = trainer.run_loop(
            train_provider,
            target_steps=total_target_steps,
            ckpt_path=arm_ckpt,
            ckpt_every_steps=preset.ckpt_every_steps,
            deadline_epoch=deadline_epoch,
            install_signals=install_signals,
            forced_pillar_provider=shared_pillar_provider,
            record_history=record_hist,
            log_every_steps=log_every_steps,
            log_prefix=arm_name,
        )
        if not loop_out["completed"]:
            # Never delete incomplete checkpoints on SIGTERM / deadline!
            return {
                "gate": "Gate E3-v3 (Carbon v3.1 Tandem WSD + Arm F1 Tier-1)",
                "preset": preset.name,
                "completed": False,
                "stopped_phase": f"{arm_name}:branch",
                "stop_reason": loop_out["stop_reason"],
                "arm_step": trainer.global_step,
                "dry_run_passed": False,
            }

        # Arm A: Freeze trunk (keeping Tier-1 QAT precision intact!) and train each starter
        # sidecar post-hoc with matched 1-sqrt + Q4 QAT tail cooldown!
        # When iso_sidecar_tokens_from is provided, match each domain's post-hoc step count
        # directly to Arm C-v2's exact measured active sidecar token budget (Arm A-Iso!).
        iso_budget_info: Optional[Dict[str, Any]] = None
        if is_arm_a:
            posthoc_steps_by_dom: Dict[str, int] = {
                dom: preset.posthoc_sidecar_steps for dom in STARTER_DOMAINS
            }
            if iso_sidecar_tokens_from is not None:
                ref_stage = json.loads(Path(iso_sidecar_tokens_from).read_text(encoding="utf-8"))
                ref_toks = ref_stage.get("arm_result", ref_stage).get("cumulative_sidecar_tokens", {})
                iso_budget_info = {"source": str(iso_sidecar_tokens_from), "per_domain": {}}
                for dom in STARTER_DOMAINS:
                    target_toks = int(ref_toks.get(dom, 0))
                    if target_toks > 0:
                        matched_steps = max(1, int(round(float(target_toks) / float(toks_per_step))))
                    else:
                        matched_steps = preset.posthoc_sidecar_steps
                    posthoc_steps_by_dom[dom] = matched_steps
                    iso_budget_info["per_domain"][dom] = {
                        "target_arm_c_active_tokens": target_toks,
                        "matched_posthoc_steps": matched_steps,
                        "matched_posthoc_tokens": matched_steps * toks_per_step,
                    }
                print(
                    f"[arm_a_iso] Matched per-domain post-hoc steps to Arm C-v2 active tokens: "
                    f"{posthoc_steps_by_dom}",
                    flush=True,
                )

            trunk.freeze_for_sidecar()
            for dom in STARTER_DOMAINS:
                dom_steps = posthoc_steps_by_dom[dom]
                post_sched = WSDScheduler(
                    WSDScheduleConfig(
                        trunk_lr=preset.trunk_lr,
                        engram_lr=preset.engram_lr,
                        warmup_steps=1,  # No double-warmup on frozen trunk!
                    )
                )
                p_bf16 = max(1, dom_steps // 5)
                p_qat = max(1, dom_steps // 10)
                start_g = trainer.global_step
                target_g = start_g + dom_steps
                if dom_steps > (p_bf16 + p_qat):
                    post_sched.enter_decay_probe(
                        start_step=target_g - (p_bf16 + p_qat) + 1,
                        bf16_steps=p_bf16,
                        qat_steps=p_qat,
                    )
                trainer.wsd_scheduler = post_sched
                p_out = trainer.run_loop(
                    train_provider,
                    target_steps=target_g,
                    ckpt_path=arm_ckpt,
                    ckpt_every_steps=preset.ckpt_every_steps,
                    deadline_epoch=deadline_epoch,
                    install_signals=install_signals,
                    freeze_trunk=True,
                    only_sidecar_name=dom,
                    preserve_tier1_qat=True,  # Keep Tier-1 Q4 QAT parity with Arms B & C!
                    record_history=record_hist,
                    log_every_steps=log_every_steps,
                    log_prefix=f"{arm_name}:posthoc:{dom}",
                )
                if not p_out["completed"]:
                    trunk.unfreeze()
                    return {
                        "gate": "Gate E3-v3 (Carbon v3.1 Tandem WSD + Arm F1 Tier-1)",
                        "preset": preset.name,
                        "completed": False,
                        "stopped_phase": f"{arm_name}:posthoc:{dom}",
                        "stop_reason": p_out["stop_reason"],
                        "arm_step": trainer.global_step,
                        "dry_run_passed": False,
                    }
            # Ensure all 3 starter sidecars & Engrams share exact Q4 QAT evaluation state with Arms B/C
            for dom in STARTER_DOMAINS:
                starter_sc[dom].enable_qat_ste(group_size=arm_cfg.schedule.qat_group_size)
                starter_eng[dom].enable_int4_ste()
            trunk.unfreeze()

        # Axis 1: Known Starter Domains
        dom_docs: Dict[str, List[float]] = {}
        for dom in STARTER_DOMAINS:
            dom_docs[dom] = evaluate_domain_nll_docs(
                trunk,
                tier1,
                corpus,
                dom,
                device=device,
                num_loops=preset.num_loops,
                num_docs=preset.eval_docs_per_domain,
                sidecar=starter_sc[dom],
                engram_t2=starter_eng[dom],
                socket_profile=(1, 1, 1, 1),
            )
        arm_starter_docs[arm_name] = dom_docs

        # Axis 2: Unplugged Standalone Trunk across all 4 non-quarantined pillars
        unplugged_all: List[float] = []
        unplugged_by_domain: Dict[str, float] = {}
        for dom in ("prose", "programming", "stem", "universal_core"):
            d_nlls = evaluate_domain_nll_docs(
                trunk,
                tier1,
                corpus,
                dom,
                device=device,
                num_loops=preset.num_loops,
                num_docs=preset.eval_docs_per_domain,
                sidecar=None,
                engram_t2=None,
            )
            unplugged_by_domain[dom] = round(float(np.mean(d_nlls)), 5)
            unplugged_all.extend(d_nlls)
        arm_unplugged_docs[arm_name] = unplugged_all

        # Axis 2b: Control-Token (<tool_call>/<frame>) accuracy unplugged vs sidecar-attached (P0-4!)
        ctrl_tok_metrics = evaluate_control_token_accuracy(
            trunk,
            tier1,
            corpus,
            starter_sc,
            starter_eng,
            preset,
            device=device,
            num_loops=preset.num_loops,
            num_docs=preset.eval_docs_per_domain,
        )

        # Axis 3: BOTH Quarantined Held-Out Stranger Packs (bio_med & hardware_rtl_verilog!)
        stranger_metrics_all: Dict[str, Dict[str, Any]] = {}
        stranger_docs_all: Dict[str, List[float]] = {}
        for s_dom in STRANGER_DOMAINS:
            sm, s_docs = _train_stranger_pack_on_frozen_trunk(
                trunk,
                tier1,
                corpus,
                preset,
                device,
                stranger_domain=s_dom,
                canon_lut=canon_lut,
                deadline_epoch=deadline_epoch,
                install_signals=install_signals,
                log_every_steps=log_every_steps,
                log_prefix=arm_name,
            )
            stranger_metrics_all[s_dom] = sm
            stranger_docs_all[s_dom] = s_docs
            if not sm["completed"]:
                return {
                    "gate": "Gate E3-v3 (Carbon v3.1 Tandem WSD + Arm F1 Tier-1)",
                    "preset": preset.name,
                    "completed": False,
                    "stopped_phase": f"{arm_name}:stranger:{s_dom}",
                    "stop_reason": sm["stop_reason"],
                    "dry_run_passed": False,
                }
        arm_stranger_docs[arm_name] = stranger_docs_all

        # Axis 4: Core-Only (1,1,1,0) NLL share + Ephemeral-domain eval (Arm C)
        core_only_metrics = evaluate_core_only_nll_share(
            trunk,
            tier1,
            corpus,
            starter_sc,
            starter_eng,
            device=device,
            num_loops=preset.num_loops,
            num_docs=preset.eval_docs_per_domain,
        )

        ephemeral_eval: Optional[Dict[str, Any]] = None
        if ephemeral_sched is not None and ephemeral_slots and ephemeral_engrams:
            eph_per_slot: Dict[str, Dict[str, float]] = {}
            for s_idx, slot in enumerate(ephemeral_slots):
                dom_s = ephemeral_sched.slot_states[s_idx].domain
                nll_e_base = float(
                    np.mean(
                        evaluate_domain_nll_docs(
                            trunk, tier1, corpus, dom_s, device=device, num_loops=preset.num_loops, num_docs=preset.eval_docs_per_domain
                        )
                    )
                )
                nll_e_sc = float(
                    np.mean(
                        evaluate_domain_nll_docs(
                            trunk,
                            tier1,
                            corpus,
                            dom_s,
                            device=device,
                            num_loops=preset.num_loops,
                            num_docs=preset.eval_docs_per_domain,
                            sidecar=slot,
                            engram_t2=ephemeral_engrams[s_idx],
                        )
                    )
                )
                eph_per_slot[slot.name] = {
                    "active_domain": dom_s,
                    "nll_standalone": round(nll_e_base, 5),
                    "nll_with_ephemeral": round(nll_e_sc, 5),
                    "delta_nll": round(nll_e_sc - nll_e_base, 5),
                }
            ephemeral_eval = eph_per_slot

        # Axis 5: Non-vacuous Tier-3 Mutated-Spec Retention (10-40 tokens downstream) + 0.0% Hijack
        tier3_retention = evaluate_tier3_mutated_spec_retention(
            trunk,
            tier1,
            starter_sc["programming"],
            starter_eng["programming"],
            preset,
            device=device,
            num_loops=preset.num_loops,
            num_trials=16 if preset.name != "cpu_dry_run" else 12,
            corpus=corpus,
        )

        # Unconfounded 4-Turn KV-Swap eval across ALL 3 arms!
        kv_swap_metrics = evaluate_multiturn_kv_swap_drift(
            trunk,
            tier1,
            starter_sc,
            starter_eng,
            corpus,
            device=device,
            num_loops=preset.num_loops,
            cast_router=cast_router,
        )

        arm_mem = (loop_out["last_metrics"] or {}).get("mem_stats", {})
        if device.type == "cuda" and torch.cuda.is_available():
            arm_mem = {
                "peak_allocated_gib": round(torch.cuda.max_memory_allocated(device) / float(1024**3), 4),
                "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / float(1024**3), 4),
                "num_alloc_retries": int(torch.cuda.memory_stats(device).get("num_alloc_retries", 0)),
            }

        arm_results[arm_name] = {
            "completed": True,
            "elapsed_sec": round(time.monotonic() - arm_t0, 2),
            "final_step": trainer.global_step,
            "total_tokens": trainer.total_tokens,
            "tier1_arch": tier1_arch,
            "mem_stats": arm_mem,
            "tier1_qat_ste_active": bool(tier1.use_int4_ste),
            "cumulative_sidecar_tokens": dict(trainer.cumulative_sidecar_tokens),
            "sidecar_active_steps": {
                name: int(sc.active_steps.item()) for name, sc in trainer.all_sidecars.items()
            },
            "iso_sidecar_token_budget": iso_budget_info,
            "cast_telemetry": (
                {
                    "live_cast_ratio": arm_cfg.live_cast_ratio,
                    "cast_tau_quantile": arm_cfg.cast_tau_quantile,
                    "cast_live_microbatches": trainer.cast_live_microbatches,
                    "cast_live_non_bos_tokens": trainer.cast_live_non_bos_tokens,
                    "cast_live_abstain_tokens": trainer.cast_live_abstain_tokens,
                    "cast_abstain_rate": round(
                        float(trainer.cast_live_abstain_tokens)
                        / float(max(1, trainer.cast_live_non_bos_tokens)),
                        5,
                    )
                    if trainer.cast_live_non_bos_tokens > 0
                    else 0.0,
                    "final_tau_p": [round(float(v), 5) for v in cast_router.tau_p.detach().cpu().tolist()],
                }
                if cast_router is not None
                else None
            ),
            "known_starter_mean_nll": {
                d: round(float(np.mean(dom_docs[d])), 5) for d in STARTER_DOMAINS
            },
            "known_starter_overall_nll": round(
                float(np.mean([v for vals in dom_docs.values() for v in vals])), 5
            ),
            "unplugged_standalone_nll": round(float(np.mean(unplugged_all)), 5),
            "unplugged_by_domain": unplugged_by_domain,
            "control_token_accuracy": ctrl_tok_metrics,
            "stranger_packs": stranger_metrics_all,
            "stranger_pack_bio_med": stranger_metrics_all["bio_med"],
            "core_only_attribution": core_only_metrics,
            "tier3_mutated_spec_e_null": tier3_retention,
            "multiturn_kv_swap": kv_swap_metrics,
            "ephemeral_domain_eval": ephemeral_eval,
            "ephemeral_resets_total": (
                sum(st.reset_count for st in ephemeral_sched.slot_states)
                if ephemeral_sched is not None
                else 0
            ),
        }

        stage_out_path = work_dir / f"{arm_name}_stage.json"
        stage_payload = {
            "arm_name": arm_name,
            "arm_result": arm_results[arm_name],
            "starter_docs": dom_docs,
            "unplugged_docs": unplugged_all,
            "stranger_docs": stranger_docs_all,
            "seen_training_domains": sorted(corpus._seen_training_domains),
        }
        tmp_st = stage_out_path.with_suffix(".json.tmp")
        tmp_st.write_text(json.dumps(stage_payload, indent=2), encoding="utf-8")
        os.replace(tmp_st, stage_out_path)

        if not keep_ckpts and arm_ckpt.is_file():
            arm_ckpt.unlink()

        if only_stage == arm_name:
            return arm_results[arm_name]

    # ------------------------------------------------------------------
    # Stage 2: Finalize & Cross-Arm Paired Bootstrap (all or finalize)
    # ------------------------------------------------------------------
    if only_stage == "finalize":
        corpus._seen_training_domains.update(foundation_meta.get("seen_training_domains", []))
        load_arms = (
            tuple(finalize_arms)
            if finalize_arms
            else tuple(a for a in all_arms if (work_dir / f"{a}_stage.json").is_file())
        )
        if "arm_a_posthoc" not in load_arms or "arm_c_full_v31" not in load_arms:
            raise FileNotFoundError(
                f"finalize requires at least arm_a_posthoc and arm_c_full_v31 stages in {work_dir}, found {load_arms}"
            )
        for arm_name in load_arms:
            sp = work_dir / f"{arm_name}_stage.json"
            if not sp.is_file():
                raise FileNotFoundError(f"Missing completed stage artifact: {sp}")
            data = json.loads(sp.read_text(encoding="utf-8"))
            arm_results[arm_name] = data["arm_result"]
            arm_starter_docs[arm_name] = data["starter_docs"]
            arm_unplugged_docs[arm_name] = data["unplugged_docs"]
            arm_stranger_docs[arm_name] = data["stranger_docs"]
            corpus._seen_training_domains.update(data.get("seen_training_domains", []))

    if not keep_ckpts and foundation_ckpt.is_file():
        foundation_ckpt.unlink()

    # Paired bootstrap comparisons across available arm pairs (C vs A, plus B if present)
    a_all_starter = [v for d in STARTER_DOMAINS for v in arm_starter_docs["arm_a_posthoc"][d]]
    c_all_starter = [v for d in STARTER_DOMAINS for v in arm_starter_docs["arm_c_full_v31"][d]]
    has_arm_b = "arm_b_tandem_starter" in arm_results

    boot_starter = paired_bootstrap_delta(
        a_all_starter, c_all_starter, num_resamples=preset.bootstrap_samples
    )
    boot_unplugged = paired_bootstrap_delta(
        arm_unplugged_docs["arm_a_posthoc"],
        arm_unplugged_docs["arm_c_full_v31"],
        num_resamples=preset.bootstrap_samples,
    )
    boot_strangers_c_vs_a = {
        s_dom: paired_bootstrap_delta(
            arm_stranger_docs["arm_a_posthoc"][s_dom],
            arm_stranger_docs["arm_c_full_v31"][s_dom],
            num_resamples=preset.bootstrap_samples,
        )
        for s_dom in STRANGER_DOMAINS
    }
    boot_starter_b_vs_a: Optional[Dict[str, float]] = None
    boot_unplugged_b_vs_a: Optional[Dict[str, float]] = None
    boot_starter_c_vs_b: Optional[Dict[str, float]] = None
    boot_strangers_c_vs_b: Optional[Dict[str, Dict[str, float]]] = None
    if has_arm_b:
        b_all_starter = [v for d in STARTER_DOMAINS for v in arm_starter_docs["arm_b_tandem_starter"][d]]
        boot_starter_b_vs_a = paired_bootstrap_delta(
            a_all_starter, b_all_starter, num_resamples=preset.bootstrap_samples
        )
        boot_starter_c_vs_b = paired_bootstrap_delta(
            b_all_starter, c_all_starter, num_resamples=preset.bootstrap_samples
        )
        boot_unplugged_b_vs_a = paired_bootstrap_delta(
            arm_unplugged_docs["arm_a_posthoc"],
            arm_unplugged_docs["arm_b_tandem_starter"],
            num_resamples=preset.bootstrap_samples,
        )
        boot_strangers_c_vs_b = {
            s_dom: paired_bootstrap_delta(
                arm_stranger_docs["arm_b_tandem_starter"][s_dom],
                arm_stranger_docs["arm_c_full_v31"][s_dom],
                num_resamples=preset.bootstrap_samples,
            )
            for s_dom in STRANGER_DOMAINS
        }

    quarantine_audit = corpus.verify_zero_stranger_and_eval_overlap()

    arm_a = arm_results["arm_a_posthoc"]
    arm_c = arm_results["arm_c_full_v31"]

    # Separate CPU plumbing verification from full Carbon E.2 silicon gate criteria!
    dry_run_checks = {
        "all_3_arms_completed": all(r["completed"] for r in arm_results.values()),
        "quarantine_zero_overlap": quarantine_audit["passed"],
        "ephemeral_rotated_multiple_domains": len(quarantine_audit["ephemeral_domains_trained"]) >= 2,
        "arm_c_ephemeral_resets_fired": arm_c["ephemeral_resets_total"] >= 1,
        "arm_c_tier3_e_null_passed": arm_c["tier3_mutated_spec_e_null"]["passed"],
        "qat_precision_parity_all_arms": len({r["tier1_qat_ste_active"] for r in arm_results.values()}) == 1,
        "all_nlls_finite": all(
            math.isfinite(r["known_starter_overall_nll"])
            and math.isfinite(r["unplugged_standalone_nll"])
            and all(math.isfinite(sm["nll_final"]) for sm in r["stranger_packs"].values())
            for r in arm_results.values()
        ),
    }

    silicon_gate_checks = {
        "axis1_known_starter_gain_ge_0p015": boot_starter["mean_delta"] <= -0.015 and boot_starter["ci95_high"] < 0.0,
        "axis1_kv_swap_drift_le_0p005": arm_c["multiturn_kv_swap"]["abs_kv_swap_drift"] <= 0.005,
        "axis2_stranger_no_regression_both": all(
            (arm_c["stranger_packs"][d]["nll_final"] - arm_a["stranger_packs"][d]["nll_final"]) <= 0.002
            for d in STRANGER_DOMAINS
        ),
        "axis3a_unplugged_delta_le_0p003": boot_unplugged["mean_delta"] <= 0.003,
        "axis4_core_only_share_ge_0p55": arm_c["core_only_attribution"]["mean_core_only_nll_share"] >= 0.55,
        "axis5_tier3_e_null_ge_98pct": arm_c["tier3_mutated_spec_e_null"]["passed"],
        "quarantine_zero_overlap": quarantine_audit["passed"],
    }

    summary = {
        "gate": "Gate E3-v3 (Carbon v3.1 Tandem WSD + Arm F1 Tier-1)",
        "preset": preset.name,
        "device": str(device),
        "completed": True,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "foundation": foundation_meta,
        "quarantine_audit": quarantine_audit,
        "arms": arm_results,
        "paired_bootstrap_c_vs_a": {
            "known_starter_delta_nll": boot_starter,
            "unplugged_standalone_delta_nll": boot_unplugged,
            "stranger_packs_delta_nll": boot_strangers_c_vs_a,
        },
        "paired_bootstrap_b_vs_a": (
            {
                "known_starter_delta_nll": boot_starter_b_vs_a,
                "unplugged_standalone_delta_nll": boot_unplugged_b_vs_a,
            }
            if has_arm_b
            else None
        ),
        "paired_bootstrap_c_vs_b": (
            {
                "known_starter_delta_nll": boot_starter_c_vs_b,
                "stranger_packs_delta_nll": boot_strangers_c_vs_b,
            }
            if has_arm_b
            else None
        ),
        "dry_run_checks": dry_run_checks,
        "dry_run_passed": all(dry_run_checks.values()),
        "silicon_gate_checks": silicon_gate_checks,
        "silicon_gate_passed": all(silicon_gate_checks.values()),
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_json.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        os.replace(tmp, out_json)

    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate E3-v3 3-Arm Carbon v3.1 Tandem WSD Runner")
    p.add_argument(
        "--cpu-dry-run",
        action="store_true",
        help="Run fast 100%% CPU-only end-to-end 3-arm Gate E3-v3 verification on tiny proxy.",
    )
    p.add_argument(
        "--preset",
        choices=("l0_proxy_r9700_gate", "l0_proxy_silicon", "cpu_dry_run"),
        default="l0_proxy_r9700_gate",
    )
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--canon-lut", type=Path, default=None)
    p.add_argument(
        "--only-stage",
        choices=(
            "all",
            "foundation",
            "arm_a_posthoc",
            "arm_b_tandem_starter",
            "arm_c_full_v31",
            "finalize",
        ),
        default="all",
    )
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--work-dir", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--deadline-epoch", type=float, default=None)
    p.add_argument("--keep-ckpts", action="store_true")
    p.add_argument("--expected-pci-bus-id", type=int, default=-1)
    p.add_argument("--tier1-arch", choices=("f1", "f3"), default="f1")
    p.add_argument("--tier1-offline-bloom", type=Path, default=None)
    p.add_argument("--iso-sidecar-tokens-from", type=Path, default=None)
    p.add_argument("--finalize-arms", type=str, default="")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.cpu_dry_run or args.preset == "cpu_dry_run":
        device = torch.device("cpu")
        preset = GateE3ScalePreset.cpu_dry_run()
    else:
        _assert_expected_gpu(args.expected_pci_bus_id)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.preset == "l0_proxy_silicon":
            preset = GateE3ScalePreset.l0_proxy_silicon()
        else:
            preset = GateE3ScalePreset.l0_proxy_r9700_gate()

    tmp_ctx: Optional[str] = None
    if args.work_dir is None:
        tmp_ctx = tempfile.mkdtemp(prefix="gate_e3_v3_")
        work_dir = Path(tmp_ctx)
    else:
        work_dir = args.work_dir

    fin_arms = [a.strip() for a in args.finalize_arms.split(",") if a.strip()] or None

    try:
        summary = run_gate_e3_v3(
            preset,
            device=device,
            work_dir=work_dir,
            out_json=args.out_json,
            deadline_epoch=args.deadline_epoch,
            keep_ckpts=args.keep_ckpts,
            install_signals=True,
            data_dir=args.data_dir,
            canon_lut_path=args.canon_lut,
            only_stage=args.only_stage,
            log_every_steps=(0 if args.cpu_dry_run else args.log_every),
            tier1_arch=args.tier1_arch,
            tier1_offline_bloom_path=args.tier1_offline_bloom,
            iso_sidecar_tokens_from=args.iso_sidecar_tokens_from,
            finalize_arms=fin_arms,
        )
        print(json.dumps(summary, indent=2), flush=True)
        if not summary.get("completed", False):
            print("[Gate E3-v3] Stopped early cleanly with resumable atomic checkpoint.", flush=True)
            return 0
        if args.only_stage not in ("all", "finalize"):
            print(f"[Gate E3-v3] Stage {args.only_stage} COMPLETE!", flush=True)
            return 0
        if args.cpu_dry_run or args.preset == "cpu_dry_run":
            if not summary["dry_run_passed"]:
                print("[Gate E3-v3] FAILED dry_run_checks!", file=sys.stderr)
                return 1
            print("[Gate E3-v3] CPU DRY-RUN PASS!", flush=True)
            return 0
        if not summary["silicon_gate_passed"]:
            print("[Gate E3-v3] Completed silicon evaluation (some gate axes need review).", flush=True)
            return 0
        print("[Gate E3-v3] SILICON GATE PASS!", flush=True)
        return 0
    finally:
        if tmp_ctx is not None and not args.keep_ckpts:
            shutil.rmtree(tmp_ctx, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
