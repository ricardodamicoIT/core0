# SPDX-License-Identifier: Apache-2.0
"""Shared infrastructure for Core 0 Stage C2 — Gate M1a real R9700 silicon ablations.

Zero edits to pack_forge/ or fusion_primitives/coproc_c_cpp/!
Provides:
  - Exact Arm F1 (L0-Proxy + Post-Prelude Layer-2 + 5-head Context Gate + 1x32d No-Bloom)
    builder with bit-identical seed 2026 trunk initialization.
  - Ultra-fast C++17 BatchLexerBridge (calls shadow_lexer.cpp + ptr_relexer.cpp directly)
    with startup parity verification against shadow_lexer_num.py.
  - Extended held-out evaluation computing Overall, Prose, Code, Rare/Entity,
    Numeric/Digit, Pure-Numeric, Code Bracket/Delimiter, and Code Syntax losses.
  - Zero-loss SIGTERM / SIGINT atomic checkpointing & ROCm gfx1201 VRAM/retry guards.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import platform
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
_FUSION_DIR = _THIS_DIR.parent
_REPO_ROOT = _FUSION_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core0_lab.fusion_primitives.shadow_lexer_num import (
    Layer0StructuralNumericInjector,
    NativeShadowLexer,
    NUM_FEATURE_DIM,
    STRUCT_FIELD_CARDS,
)
from core0_lab.pack_forge.engram_multihead import EngramConfig
from core0_lab.pack_forge.profile_r9700 import (
    _check_gfx1201_allocator_hygiene,
    _disable_core_dumps,
)
from core0_lab.pack_forge.run_gate_e1ab import AblationEngramTable, _load_canonical_lut
from core0_lab.pack_forge.trunk_backbone import Core0LoopedTrunk, TrunkConfig


DEFAULT_DATA_DIR = Path("/srv/ai/caches/tmp/core0_e1ab_data")
DEFAULT_CKPT_DIR = Path("/srv/ai/caches/tmp/core0_m1a_ckpts")
DEFAULT_TOKENIZER_PATH = _REPO_ROOT / "core0_lab/tokenizer_64k/core0_64k_tokenizer.json"
DEFAULT_CANON_LUT_PATH = _REPO_ROOT / "core0_lab/tokenizer_64k/code_safe_canonical_lut.bin"
DEFAULT_E1A_V2_JSON = _REPO_ROOT / "core0_lab/pack_forge/gate_e1a_v2_results.json"

# ---------------------------------------------------------------------------
# 1. Clean SIGTERM / SIGINT Atomic Stop Flag
# ---------------------------------------------------------------------------

STOP_REQUESTED = False
STOP_SIGNAL_NAME = ""


def install_signal_handlers() -> None:
    def _handler(signum: int, _frame) -> None:
        global STOP_REQUESTED, STOP_SIGNAL_NAME
        STOP_REQUESTED = True
        STOP_SIGNAL_NAME = signal.Signals(signum).name
        print(
            f"[signal] Received {STOP_SIGNAL_NAME}; will save atomic resume checkpoint after current step!",
            flush=True,
        )

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)


def reset_stop_flag() -> None:
    global STOP_REQUESTED, STOP_SIGNAL_NAME
    STOP_REQUESTED = False
    STOP_SIGNAL_NAME = ""


def atomic_save_torch(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def atomic_save_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def check_vram_and_retries(device: torch.device, label: str, max_reserved_gib: float = 30.2) -> Tuple[float, float, int]:
    peak_alloc = torch.cuda.max_memory_allocated(device) / (1024**3)
    peak_res = torch.cuda.max_memory_reserved(device) / (1024**3)
    retries = int(torch.cuda.memory_stats(device).get("num_alloc_retries", 0))
    if retries != 0:
        raise RuntimeError(f"{label}: ROCm gfx1201 violation num_alloc_retries={retries} != 0")
    if peak_res > max_reserved_gib:
        raise RuntimeError(f"{label}: VRAM ceiling exceeded {peak_res:.2f} > {max_reserved_gib:.2f} GiB")
    return peak_alloc, peak_res, retries


# ---------------------------------------------------------------------------
# 2. Ultra-Fast C++17 Batch Shadow Lexer + Fourier-Log-Mantissa Bridge
# ---------------------------------------------------------------------------

_BATCH_LIB_CACHE: Dict[str, ctypes.CDLL] = {}


def _build_batch_lexer_so() -> Path:
    uid = os.getuid() if hasattr(os, "getuid") else 0
    bdir = Path(tempfile.gettempdir()) / f"core0_m1a_build_{uid}"
    bdir.mkdir(mode=0o700, parents=True, exist_ok=True)
    h = hashlib.sha256()
    for p in (
        _THIS_DIR / "batch_lexer_bridge.cpp",
        _FUSION_DIR / "shadow_lexer.hpp",
        _FUSION_DIR / "shadow_lexer.cpp",
        _FUSION_DIR / "ptr_relexer.hpp",
        _FUSION_DIR / "ptr_relexer.cpp",
    ):
        h.update(p.read_bytes())
    tag = f"{platform.machine()}_{'_'.join(platform.libc_ver())}_{h.hexdigest()[:12]}"
    so_path = bdir / f"libcore0_batch_lexer_{tag}.so"
    if so_path.exists():
        return so_path
    tmp_so = bdir / f".tmp_{os.getpid()}_{threading.get_ident()}_{so_path.name}"
    cmd = [
        "g++",
        "-std=c++17",
        "-O3",
        "-fPIC",
        "-shared",
        "-Wall",
        "-Wextra",
        str(_THIS_DIR / "batch_lexer_bridge.cpp"),
        str(_FUSION_DIR / "shadow_lexer.cpp"),
        str(_FUSION_DIR / "ptr_relexer.cpp"),
        "-o",
        str(tmp_so),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    os.replace(tmp_so, so_path)
    return so_path


class BatchLexerBridge:
    """Fast C++17 batch wrapper around `shadow_lexer.cpp` + `ptr_relexer.cpp`."""

    def __init__(self, tokenizer_path: Path = DEFAULT_TOKENIZER_PATH) -> None:
        so_path = _build_batch_lexer_so()
        key = str(so_path)
        if key not in _BATCH_LIB_CACHE:
            lib = ctypes.CDLL(key)
            lib.batch_lexer_create.argtypes = [ctypes.c_char_p]
            lib.batch_lexer_create.restype = ctypes.c_void_p
            lib.batch_lexer_destroy.argtypes = [ctypes.c_void_p]
            lib.batch_lexer_destroy.restype = None
            lib.batch_lexer_scan_and_encode.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint16),
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_int32,
            ]
            lib.batch_lexer_scan_and_encode.restype = ctypes.c_int32
            _BATCH_LIB_CACHE[key] = lib
        self._lib = _BATCH_LIB_CACHE[key]
        self._handle = self._lib.batch_lexer_create(str(tokenizer_path).encode("utf-8"))
        if not self._handle:
            raise RuntimeError(f"Failed to initialize BatchLexerBridge from {tokenizer_path}")
        self.tokenizer_path = tokenizer_path

    def scan_batch(
        self,
        token_ids_u16: np.ndarray,
        *,
        need_struct_num: bool = True,
        need_parser_state: bool = False,
        need_is_num_tok: bool = False,
        default_code_mode: bool = False,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        arr = np.ascontiguousarray(token_ids_u16, dtype=np.uint16)
        assert arr.ndim == 2
        bsz, seq_len = arr.shape

        struct_arr = np.empty((bsz, seq_len, 14), dtype=np.uint8) if need_struct_num else None
        num_arr = np.empty((bsz, seq_len, NUM_FEATURE_DIM), dtype=np.float32) if need_struct_num else None
        ps_arr = np.empty((bsz, seq_len), dtype=np.uint8) if need_parser_state else None
        isnum_arr = np.empty((bsz, seq_len), dtype=np.uint8) if need_is_num_tok else None

        rc = self._lib.batch_lexer_scan_and_encode(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            bsz,
            seq_len,
            struct_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if struct_arr is not None else None,
            num_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if num_arr is not None else None,
            ps_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if ps_arr is not None else None,
            isnum_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if isnum_arr is not None else None,
            1 if default_code_mode else 0,
        )
        if rc != bsz * seq_len:
            raise RuntimeError(f"batch_lexer_scan_and_encode failed: rc={rc} != {bsz * seq_len}")
        return struct_arr, num_arr, ps_arr, isnum_arr

    def verify_parity_against_python(self, sample_ids: Sequence[int]) -> float:
        """Verify exact parity of BatchLexerBridge against shadow_lexer_num.NativeShadowLexer."""
        with NativeShadowLexer(tokenizer_path=self.tokenizer_path) as ref:
            ref_s, ref_n = ref.scan_to_tensors(sample_ids)
        arr = np.asarray(sample_ids, dtype=np.uint16)[None, :]
        got_s, got_n, _, _ = self.scan_batch(arr, need_struct_num=True)
        assert got_s is not None and got_n is not None
        if not np.array_equal(ref_s.numpy(), got_s.astype(np.int64)):
            raise RuntimeError("BatchLexerBridge struct_ids mismatch vs NativeShadowLexer!")
        max_diff = float(np.max(np.abs(ref_n.numpy() - got_n)))
        if max_diff > 1e-5:
            raise RuntimeError(f"BatchLexerBridge num_feats max_diff={max_diff} > 1e-5!")
        return max_diff

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.batch_lexer_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


# ---------------------------------------------------------------------------
# 3. Exact Arm F1 Builder + Layer-0 Lex/Num Wrapper + Token-Class Masks
# ---------------------------------------------------------------------------


def build_arm_f1_trunk_and_engram(
    canon_lut: torch.Tensor,
    device: torch.device,
    *,
    grad_ckpt: bool = False,
    rows_per_head: int = 65_536,
    seed: int = 2026,
) -> Tuple[Core0LoopedTrunk, AblationEngramTable]:
    """Construct exact Arm F1 (L2 + 5-Head Context Gate + 1x32d No-Bloom + Carbon P0-2)."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    trunk_cfg = TrunkConfig.l0_proxy_213m(grad_ckpt=grad_ckpt)
    trunk_cfg.tier1_engram_layer = 2
    trunk_cfg.use_tier1_context_gate = True
    trunk_cfg.tier1_engram_num_subheads = 5

    trunk = Core0LoopedTrunk(trunk_cfg).to(device=device, dtype=torch.float32)

    e_cfg = EngramConfig(
        tier=1,
        vocab_size=65_536,
        num_heads=1,
        head_dim=32,
        rows_per_head=rows_per_head,
        bloom_counters=1 << 16,
        bloom_threshold=3,
        damped_rms_c=1.0,
        init_mode="zero",
    )
    engram = AblationEngramTable(
        e_cfg, canon_lut=canon_lut, bypass_bloom=True, legacy_e1b_mode=False
    ).to(device=device)
    return trunk, engram


def trunk_compute_e0(
    trunk: Core0LoopedTrunk,
    token_ids: torch.Tensor,
    *,
    e_tier1: Optional[torch.Tensor] = None,
    lex_injector: Optional[Layer0StructuralNumericInjector] = None,
    struct_ids: Optional[torch.Tensor] = None,
    num_feats: Optional[torch.Tensor] = None,
    use_ckpt: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Embed -> optional Layer-0 Lex/Num -> Prelude -> Layer-2 Context-Gated Engram -> (e_0, inj_e0, cos, sin, h0)."""
    _, seq_len = token_ids.shape
    x = trunk.w_in(trunk.embed_tokens(token_ids))
    if lex_injector is not None and struct_ids is not None and num_feats is not None:
        x = lex_injector(x, struct_ids, num_feats)

    cos, sin = trunk.rope(seq_len, device=x.device, dtype=x.dtype)
    prelude_ckpt = use_ckpt and (x.requires_grad or any(p.requires_grad for p in trunk.prelude.parameters()))
    h0 = x
    for p_idx, block in enumerate(trunk.prelude):
        x, _ = trunk._run_block(block, x, cos, sin, shared_kv=None, use_ckpt=prelude_ckpt)
        if p_idx == 0:
            h0 = x

    if e_tier1 is not None and trunk.config.tier1_engram_layer == 2:
        e_in = e_tier1 if torch.is_autocast_enabled() else e_tier1.to(trunk.tier1_engram_proj.weight.dtype)
        if trunk.tier1_engram_ctx_gate is not None and trunk.tier1_engram_norm is not None:
            bsz_t, seq_t, _ = x.shape
            n_sub = trunk.config.tier1_engram_num_subheads
            sub_dim = trunk.config.engram_dim // n_sub
            g = torch.sigmoid(trunk.tier1_engram_ctx_gate(trunk.tier1_engram_norm(x)))
            e_in = (
                e_in.view(bsz_t, seq_t, n_sub, sub_dim) * g.to(e_in.dtype).unsqueeze(-1)
            ).view(bsz_t, seq_t, trunk.config.engram_dim)
        x = x + trunk.tier1_engram_proj(e_in).to(x.dtype)

    e_0 = x
    inj_e0 = trunk.w_inj(e_0)
    return e_0, inj_e0, cos, sin, h0


class TrunkWithLayer0LexNum(nn.Module):
    """Wraps Core0LoopedTrunk + Layer0StructuralNumericInjector without modifying trunk_backbone.py."""

    def __init__(
        self,
        trunk: Core0LoopedTrunk,
        lex_injector: Layer0StructuralNumericInjector,
    ) -> None:
        super().__init__()
        self.trunk = trunk
        self.lex_injector = lex_injector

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
        e_0, inj_e0, cos, sin, h0 = trunk_compute_e0(
            self.trunk,
            token_ids,
            e_tier1=e_tier1,
            lex_injector=self.lex_injector,
            struct_ids=struct_ids,
            num_feats=num_feats,
            use_ckpt=grad_ckpt,
        )
        shared_core_kv: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [
            None for _ in range(self.trunk.config.n_core)
        ]
        state = e_0
        for r in range(num_loops):
            state = self.trunk._loop_inject(state, e_0, inj_e0, use_ckpt=grad_ckpt)
            for c_idx, block in enumerate(self.trunk.core):
                kv_in = shared_core_kv[c_idx] if (self.trunk.config.use_shared_kv and r > 0) else None
                state, kv_out = self.trunk._run_block(block, state, cos, sin, shared_kv=kv_in, use_ckpt=grad_ckpt)
                if r == 0 and self.trunk.config.use_shared_kv:
                    shared_core_kv[c_idx] = kv_out

        for block in self.trunk.coda:
            state, _ = self.trunk._run_block(block, state, cos, sin, shared_kv=None, use_ckpt=grad_ckpt)

        u_out = self.trunk.w_out(self.trunk.final_norm(state))
        return u_out, h0


def build_token_class_masks(tokenizer_path: Path, device: torch.device) -> Dict[str, torch.Tensor]:
    """Build exact deterministic vocab [65536] boolean masks for Numeric & Code Syntax splits."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))
    assert tok.get_vocab_size() == 65_536

    any_digit = np.zeros(65_536, dtype=np.bool_)
    pure_num = np.zeros(65_536, dtype=np.bool_)
    bracket_delim = np.zeros(65_536, dtype=np.bool_)
    syntax_all = np.zeros(65_536, dtype=np.bool_)

    delim_chars = set("()[]{}:;,\n\t")
    syntax_chars = set("()[]{}:;.,=<>+-*/!&|^~@#\\\"'\n\t")
    num_allowed = set("0123456789.-+eExX_ ")

    for tid in range(65_472):
        s = tok.decode([tid])
        if not s:
            continue
        has_dig = any("0" <= c <= "9" for c in s)
        if has_dig:
            any_digit[tid] = True
            stripped = s.strip()
            if stripped and all(c in num_allowed for c in stripped) and any("0" <= c <= "9" for c in stripped):
                pure_num[tid] = True
        if any(c in delim_chars for c in s) or (len(s) >= 2 and s.strip() == ""):
            bracket_delim[tid] = True
        if any(c in syntax_chars for c in s) or (len(s) >= 2 and s.strip() == ""):
            syntax_all[tid] = True

    return {
        "any_digit": torch.from_numpy(any_digit).to(device=device, dtype=torch.bool),
        "pure_num": torch.from_numpy(pure_num).to(device=device, dtype=torch.bool),
        "bracket_delim": torch.from_numpy(bracket_delim).to(device=device, dtype=torch.bool),
        "syntax_all": torch.from_numpy(syntax_all).to(device=device, dtype=torch.bool),
    }


def load_cached_e1ab_arrays(
    data_dir: Path = DEFAULT_DATA_DIR,
    seq_len: int = 1024,
    eval_seqs_per_domain: int = 256,
) -> Tuple[np.ndarray, torch.Tensor, torch.Tensor, np.ndarray]:
    train_u16 = np.fromfile(data_dir / "train.u16", dtype=np.uint16)
    val_prose_u16 = np.fromfile(data_dir / "val_prose.u16", dtype=np.uint16)
    val_code_u16 = np.fromfile(data_dir / "val_code.u16", dtype=np.uint16)
    rare_mask_np = np.load(data_dir / "rare_entity_mask.npy")

    stride = seq_len + 1
    n_vp = min(eval_seqs_per_domain, len(val_prose_u16) // stride)
    n_vc = min(eval_seqs_per_domain, len(val_code_u16) // stride)
    val_prose_seqs = torch.from_numpy(val_prose_u16[: n_vp * stride].reshape(n_vp, stride).astype(np.int64))
    val_code_seqs = torch.from_numpy(val_code_u16[: n_vc * stride].reshape(n_vc, stride).astype(np.int64))
    return train_u16, val_prose_seqs, val_code_seqs, rare_mask_np


@torch.no_grad()
def evaluate_heldout_extended(
    trunk: Core0LoopedTrunk,
    engram: AblationEngramTable,
    val_prose_seqs: torch.Tensor,
    val_code_seqs: torch.Tensor,
    rare_mask_gpu: torch.Tensor,
    class_masks: Dict[str, torch.Tensor],
    *,
    device: torch.device,
    num_loops: int = 2,
    eval_batch_size: int = 8,
    chunk_size: int = 512,
    lex_wrapper: Optional[TrunkWithLayer0LexNum] = None,
    val_prose_lex: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    val_code_lex: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Dict[str, float]:
    """Evaluate held-out val across Overall, Prose, Code, Rare, Numeric/Digit, and Code Bracket/Syntax."""
    trunk.eval()
    engram.eval()
    if lex_wrapper is not None:
        lex_wrapper.eval()

    any_dig_m = class_masks["any_digit"]
    pure_num_m = class_masks["pure_num"]
    brack_m = class_masks["bracket_delim"]
    synt_m = class_masks["syntax_all"]
    embed_w = trunk.embed_tokens.weight.float()

    def eval_domain(
        seqs: torch.Tensor,
        lex_pair: Optional[Tuple[np.ndarray, np.ndarray]],
    ) -> Dict[str, float]:
        sums = {"all": 0.0, "rare": 0.0, "dig": 0.0, "pnum": 0.0, "brack": 0.0, "synt": 0.0}
        cnts = {"all": 0, "rare": 0, "dig": 0, "pnum": 0, "brack": 0, "synt": 0}

        for start in range(0, seqs.shape[0], eval_batch_size):
            end = min(start + eval_batch_size, seqs.shape[0])
            batch = seqs[start:end].to(device, non_blocking=True)
            inp = batch[:, :-1]
            tgt = batch[:, 1:]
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

            u_flat = u_out.reshape(-1, u_out.shape[-1]).float()
            t_flat = tgt.reshape(-1)
            m_rare = rare_mask_gpu[t_flat]
            m_dig = any_dig_m[t_flat]
            m_pnum = pure_num_m[t_flat]
            m_brack = brack_m[t_flat]
            m_synt = synt_m[t_flat]

            for c0 in range(0, u_flat.shape[0], chunk_size):
                c1 = min(c0 + chunk_size, u_flat.shape[0])
                logits = F.linear(u_flat[c0:c1], embed_w)
                per_tok = F.cross_entropy(logits, t_flat[c0:c1], reduction="none")
                sums["all"] += float(per_tok.sum().item())
                cnts["all"] += c1 - c0
                for key, mask in (
                    ("rare", m_rare[c0:c1]),
                    ("dig", m_dig[c0:c1]),
                    ("pnum", m_pnum[c0:c1]),
                    ("brack", m_brack[c0:c1]),
                    ("synt", m_synt[c0:c1]),
                ):
                    mc = int(mask.sum().item())
                    if mc > 0:
                        sums[key] += float(per_tok[mask].sum().item())
                        cnts[key] += mc
        return {**{f"sum_{k}": v for k, v in sums.items()}, **{f"cnt_{k}": v for k, v in cnts.items()}}

    p = eval_domain(val_prose_seqs, val_prose_lex)
    c = eval_domain(val_code_seqs, val_code_lex)

    trunk.train()
    engram.train()
    if lex_wrapper is not None:
        lex_wrapper.train()

    p_loss = p["sum_all"] / max(1, p["cnt_all"])
    c_loss = c["sum_all"] / max(1, c["cnt_all"])
    ov_loss = (p["sum_all"] + c["sum_all"]) / max(1, p["cnt_all"] + c["cnt_all"])
    rare_loss = (p["sum_rare"] + c["sum_rare"]) / max(1, p["cnt_rare"] + c["cnt_rare"])
    dig_loss = (p["sum_dig"] + c["sum_dig"]) / max(1, p["cnt_dig"] + c["cnt_dig"])
    pnum_loss = (p["sum_pnum"] + c["sum_pnum"]) / max(1, p["cnt_pnum"] + c["cnt_pnum"])
    code_brack_loss = c["sum_brack"] / max(1, c["cnt_brack"])
    code_synt_loss = c["sum_synt"] / max(1, c["cnt_synt"])

    return {
        "overall_loss": round(ov_loss, 5),
        "overall_ppl": round(math.exp(min(ov_loss, 20.0)), 4),
        "prose_loss": round(p_loss, 5),
        "prose_ppl": round(math.exp(min(p_loss, 20.0)), 4),
        "code_loss": round(c_loss, 5),
        "code_ppl": round(math.exp(min(c_loss, 20.0)), 4),
        "rare_entity_loss": round(rare_loss, 5),
        "rare_entity_ppl": round(math.exp(min(rare_loss, 20.0)), 4),
        "numeric_digit_loss": round(dig_loss, 5),
        "numeric_digit_tokens": int(p["cnt_dig"] + c["cnt_dig"]),
        "pure_numeric_loss": round(pnum_loss, 5),
        "pure_numeric_tokens": int(p["cnt_pnum"] + c["cnt_pnum"]),
        "code_bracket_delim_loss": round(code_brack_loss, 5),
        "code_bracket_delim_tokens": int(c["cnt_brack"]),
        "code_syntax_all_loss": round(code_synt_loss, 5),
        "code_syntax_all_tokens": int(c["cnt_synt"]),
        "rare_eval_tokens": int(p["cnt_rare"] + c["cnt_rare"]),
        "total_eval_tokens": int(p["cnt_all"] + c["cnt_all"]),
    }


def save_engram_buffers(engram: AblationEngramTable) -> Dict[str, object]:
    return {
        "engram_state_dict": {k: v.cpu() for k, v in engram.state_dict().items()},
        "ng_weight_i8": engram._ng_weight_i8.detach().cpu(),
        "ng_row_scale": engram._ng_row_scale.detach().cpu(),
        "ng_ema_sq": engram._ng_ema_sq.detach().cpu(),
        "ng_row_steps": engram._ng_row_steps.detach().cpu(),
        "ng_global_step": engram._ng_global_step.detach().cpu(),
        "use_int4_ste": engram.use_int4_ste,
    }


def restore_engram_buffers(engram: AblationEngramTable, ck: Dict[str, object], device: torch.device) -> None:
    engram.load_state_dict(ck["engram_state_dict"])
    engram._ng_weight_i8.copy_(ck["ng_weight_i8"].to(device))
    engram._ng_row_scale.copy_(ck["ng_row_scale"].to(device))
    engram._ng_ema_sq.copy_(ck["ng_ema_sq"].to(device))
    engram._ng_row_steps.copy_(ck["ng_row_steps"].to(device))
    engram._ng_global_step.copy_(ck["ng_global_step"].to(device))
    engram._bind_ngram_views()
    if bool(ck.get("use_int4_ste", False)):
        engram.enable_int4_ste()
