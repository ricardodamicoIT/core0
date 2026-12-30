# SPDX-License-Identifier: Apache-2.0
"""Core 0 Stage C2: Zero-Hallucination Context `memcpy` (`ptr_copy.py`).

Hardened against all dual-audit findings:
  - Per-UID `0o700` `.so` build dir with `threading.get_ident()` atomic temp names.
  - Validates `0 <= tid < 65536` before packing into `uint16`.
  - `PointerCopyHead`:
      * Anchors recency distance `dist` to each row's last valid index (padding-invariant!).
      * `predict_span` sums normalized `log_softmax(s_logits)` + conditional
        `log_softmax(end_logits_cond)` (matching `compute_loss`!), truncates `hi`
        at the first `valid_mask == False` hole (never crosses KV-frame evictions!),
        and returns `(-1, -1, -inf)` if a row has zero valid tokens.
      * `compute_loss` safely masks out-of-window targets (`ignore_index=-100`)
        instead of spiking to `1e9`.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import platform
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bus_tokens import DEFAULT_TOKENIZER_PATH, VOCAB_SIZE

_THIS_DIR = Path(__file__).resolve().parent
_RELEXER_LIB_CACHE: Dict[str, ctypes.CDLL] = {}


def _secure_build_dir(build_dir: Optional[Path] = None) -> Path:
    if build_dir is not None:
        d = Path(build_dir)
        d.mkdir(parents=True, exist_ok=True)
        return d
    uid = os.getuid() if hasattr(os, "getuid") else 0
    d = Path(tempfile.gettempdir()) / f"core0_fusion_build_{uid}"
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    if hasattr(os, "getuid") and d.stat().st_uid != uid:
        raise PermissionError(f"Unsafe build directory owner on {d}")
    return d


def _relexer_abi_tag() -> str:
    libc = "_".join(platform.libc_ver())
    h = hashlib.sha256()
    for fname in ("ptr_relexer.hpp", "ptr_relexer.cpp"):
        h.update((_THIS_DIR / fname).read_bytes())
    return f"{platform.machine()}_{libc}_{h.hexdigest()[:12]}"


def build_relexer_shared_library(build_dir: Optional[Path] = None, force: bool = False) -> Path:
    """Compile `libcore0_ptr_relexer.so` with g++ -O3 -std=c++17 -fPIC -shared."""
    target_dir = _secure_build_dir(build_dir)
    so_path = target_dir / f"libcore0_ptr_relexer_{_relexer_abi_tag()}.so"
    if so_path.exists() and not force:
        return so_path

    tmp_so = target_dir / f".tmp_{os.getpid()}_{threading.get_ident()}_{so_path.name}"
    cmd = [
        "g++",
        "-std=c++17",
        "-O3",
        "-fPIC",
        "-shared",
        "-Wall",
        "-Wextra",
        str(_THIS_DIR / "ptr_relexer.cpp"),
        "-o",
        str(tmp_so),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    os.replace(tmp_so, so_path)
    return so_path


def _load_relexer_lib(so_path: Optional[Path] = None) -> ctypes.CDLL:
    path = so_path or build_relexer_shared_library()
    key = str(path)
    if key in _RELEXER_LIB_CACHE:
        return _RELEXER_LIB_CACHE[key]
    lib = ctypes.CDLL(key)
    lib.ptr_relexer_create.argtypes = [ctypes.c_char_p]
    lib.ptr_relexer_create.restype = ctypes.c_void_p
    lib.ptr_relexer_destroy.argtypes = [ctypes.c_void_p]
    lib.ptr_relexer_destroy.restype = None
    lib.ptr_relexer_relex_bytes.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_size_t,
    ]
    lib.ptr_relexer_relex_bytes.restype = ctypes.c_int32
    lib.ptr_relexer_relex_with_seam.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_size_t,
    ]
    lib.ptr_relexer_relex_with_seam.restype = ctypes.c_int32
    lib.ptr_relexer_decode_bytes.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
    ]
    lib.ptr_relexer_decode_bytes.restype = ctypes.c_int32
    lib.ptr_relexer_bench_us.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.c_int32,
    ]
    lib.ptr_relexer_bench_us.restype = ctypes.c_double
    _RELEXER_LIB_CACHE[key] = lib
    return lib


class NativeByteBoundaryRelexer:
    """Sub-microsecond C++17 Byte-Boundary BPE Re-Lexer backed by `core0_64k_tokenizer.json`."""

    def __init__(
        self,
        tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
        so_path: Optional[Path] = None,
    ) -> None:
        self._lib = _load_relexer_lib(so_path)
        self._handle = self._lib.ptr_relexer_create(str(tokenizer_path).encode("utf-8"))
        if not self._handle:
            raise RuntimeError(f"Failed to load tokenizer json into C++ re-lexer: {tokenizer_path}")

    def decode_bytes(self, token_ids: Sequence[int]) -> bytes:
        n = len(token_ids)
        if n == 0:
            return b""
        checked = []
        for t in token_ids:
            iv = int(t)
            if iv < 0 or iv >= VOCAB_SIZE:
                raise ValueError(f"Token ID {iv} out of uint16 range [0, {VOCAB_SIZE - 1}]")
            checked.append(iv)
        arr = (ctypes.c_uint16 * n)(*checked)
        cap = max(256, n * 32)
        while True:
            buf = (ctypes.c_uint8 * cap)()
            rc = self._lib.ptr_relexer_decode_bytes(self._handle, arr, n, buf, cap)
            if rc >= 0:
                return bytes(buf[:rc])
            cap *= 2
            if cap > 64 * 1024 * 1024:
                raise RuntimeError("decode_bytes exceeded 64 MiB safety cap")

    def relex_bytes(self, raw: bytes) -> List[int]:
        n = len(raw)
        if n == 0:
            return []
        in_arr = (ctypes.c_uint8 * n).from_buffer_copy(raw)
        out_arr = (ctypes.c_uint16 * n)()
        rc = self._lib.ptr_relexer_relex_bytes(self._handle, in_arr, n, out_arr, n)
        if rc < 0:
            raise RuntimeError("ptr_relexer_relex_bytes failed")
        return [int(out_arr[i]) for i in range(rc)]

    def relex_with_seam(self, prev_token_id: int, span_bytes: bytes) -> Tuple[int, List[int]]:
        n = len(span_bytes)
        if n == 0:
            return 0, []
        in_arr = (ctypes.c_uint8 * n).from_buffer_copy(span_bytes)
        out_cap = n + 32
        out_arr = (ctypes.c_uint16 * out_cap)()
        rewind = ctypes.c_int32(0)
        rc = self._lib.ptr_relexer_relex_with_seam(
            self._handle,
            int(prev_token_id),
            in_arr,
            n,
            ctypes.byref(rewind),
            out_arr,
            out_cap,
        )
        if rc < 0:
            raise RuntimeError("ptr_relexer_relex_with_seam failed")
        return int(rewind.value), [int(out_arr[i]) for i in range(rc)]

    def copy_context_span(
        self,
        context_tokens: Sequence[int],
        start_pos: int,
        end_pos: int,
        *,
        emitted_tokens: Optional[Sequence[int]] = None,
        trim_left_bytes: int = 0,
        trim_right_bytes: int = 0,
        strip_leading_space_after_punct: bool = False,
    ) -> Tuple[bytes, int, List[int]]:
        """Extract exact UTF-8 byte span from `context_tokens[start_pos..end_pos]` and re-lex.

        Returns `(copied_bytes, rewind_prev, new_token_ids)`.
        Guarantees:
          decode(emitted_tokens[:len(emitted_tokens) - rewind_prev] + new_token_ids)
            == decode(emitted_tokens) + copied_bytes
        to the exact byte!
        """
        if start_pos < 0 or end_pos < start_pos or end_pos >= len(context_tokens):
            raise IndexError(f"Invalid span ({start_pos}, {end_pos}) for context len {len(context_tokens)}")
        span_raw = self.decode_bytes(context_tokens[start_pos : end_pos + 1])
        if trim_left_bytes > 0 or trim_right_bytes > 0:
            end_b = len(span_raw) - trim_right_bytes
            if trim_left_bytes > end_b:
                span_raw = b""
            else:
                span_raw = span_raw[trim_left_bytes:end_b]

        prev_tok = -1
        if emitted_tokens:
            prev_tok = int(emitted_tokens[-1])
            if strip_leading_space_after_punct and span_raw.startswith(b" "):
                prev_bytes = self.decode_bytes([prev_tok])
                if prev_bytes and prev_bytes[-1:] in (b".", b":", b"(", b"[", b"{", b"/", b"\"", b"'"):
                    span_raw = span_raw[1:]

        rewind, new_ids = self.relex_with_seam(prev_tok, span_raw)
        return span_raw, rewind, new_ids

    def bench_us(self, raw: bytes, iters: int = 2000) -> float:
        n = len(raw)
        in_arr = (ctypes.c_uint8 * max(1, n))()
        for i, b in enumerate(raw):
            in_arr[i] = b
        return float(self._lib.ptr_relexer_bench_us(self._handle, in_arr, n, int(iters)))

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.ptr_relexer_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "NativeByteBoundaryRelexer":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


@dataclass
class PointerSpanPrediction:
    start_pos: torch.Tensor     # [B] int64 (-1 if no valid token in row)
    end_pos: torch.Tensor       # [B] int64 (-1 if no valid token in row)
    score: torch.Tensor         # [B] float32 (joint log-probability; -inf if invalid)
    start_logits: torch.Tensor  # [B, T] float32


class _PtrRMSNorm(nn.Module):
    """FP32-safe RMSNorm for PointerCopyHead QK-Norm (Gate M1a Patch B)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class PointerCopyHead(nn.Module):
    """128-dim RoPE-free Context Pointer Head predicting `(start_pos, end_pos)`.

    Hardened with Gate M1a Patch B (QK-Norm): FP32-safe RMSNorm on `K_ptr`,
    `Q_start`, `Q_end`, `U_s`, `U_e` + bounded learnable `log_temp` and
    `recency_alpha` to eliminate quartic `compat ~ ||K_ptr||^2` blowup during
    end-to-end trunk co-adaptation.
    """

    def __init__(
        self,
        hidden_size: int,
        ptr_dim: int = 128,
        compat_dim: int = 32,
        max_span_len: int = 64,
        top_k_starts: int = 16,
        use_qk_norm: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.ptr_dim = ptr_dim
        self.compat_dim = compat_dim
        self.max_span_len = max_span_len
        self.top_k_starts = top_k_starts
        self.use_qk_norm = bool(use_qk_norm)
        self.scale = 1.0 / math.sqrt(float(ptr_dim))
        self.compat_scale = 1.0 / math.sqrt(float(compat_dim))

        self.w_k_ptr = nn.Linear(hidden_size, ptr_dim, bias=False)
        self.w_q_start = nn.Linear(hidden_size, ptr_dim, bias=False)
        self.w_q_end = nn.Linear(hidden_size, ptr_dim, bias=False)
        self.w_compat_s = nn.Linear(ptr_dim, compat_dim, bias=False)
        self.w_compat_e = nn.Linear(ptr_dim, compat_dim, bias=False)
        if self.use_qk_norm:
            self.k_norm: nn.Module = _PtrRMSNorm(ptr_dim)
            self.qs_norm: nn.Module = _PtrRMSNorm(ptr_dim)
            self.qe_norm: nn.Module = _PtrRMSNorm(ptr_dim)
            self.us_norm: nn.Module = _PtrRMSNorm(compat_dim)
            self.ue_norm: nn.Module = _PtrRMSNorm(compat_dim)
        else:
            self.k_norm = nn.Identity()
            self.qs_norm = nn.Identity()
            self.qe_norm = nn.Identity()
            self.us_norm = nn.Identity()
            self.ue_norm = nn.Identity()
        self.log_temp = nn.Parameter(torch.zeros(1))
        self.recency_alpha = nn.Parameter(torch.zeros(1))

        self._init_weights()

    @torch.no_grad()
    def _init_weights(self) -> None:
        for mod in (self.w_k_ptr, self.w_q_start, self.w_q_end, self.w_compat_s, self.w_compat_e):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)
        self.log_temp.zero_()
        self.recency_alpha.zero_()

    def project_keys(self, h_context: torch.Tensor) -> torch.Tensor:
        return self.k_norm(self.w_k_ptr(h_context))

    def project_queries(self, h_query: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.qs_norm(self.w_q_start(h_query)), self.qe_norm(self.w_q_end(h_query))

    def score_start_and_end(
        self,
        k_ptr: torch.Tensor,
        h_query: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = k_ptr.shape
        q_s, q_e = self.project_queries(h_query)
        k_f = k_ptr.float()
        temp = torch.exp(self.log_temp.float().clamp(-2.0, 2.5))
        s_logits = torch.einsum("bd,btd->bt", q_s.float(), k_f) * (self.scale * temp)
        e_logits = torch.einsum("bd,btd->bt", q_e.float(), k_f) * (self.scale * temp)

        # Anchor recency distance to each row's last valid index (padding-invariant, RoPE-free!)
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

    @torch.no_grad()
    def predict_span(
        self,
        k_ptr: torch.Tensor,
        h_query: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> PointerSpanPrediction:
        """Select optimal contiguous valid `(start_pos, end_pos)` via joint log-probability."""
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
                # Never cross a `valid_mask == False` hole (e.g. evicted KV frame)!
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

        return PointerSpanPrediction(
            start_pos=best_start,
            end_pos=best_end,
            score=best_score,
            start_logits=s_logits,
        )

    def compute_loss(
        self,
        k_ptr: torch.Tensor,
        h_query: torch.Tensor,
        target_start: torch.Tensor,
        target_end: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Joint separable CE + conditional endpoint compatibility loss."""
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

        # Ignore out-of-window end targets cleanly instead of spiking loss to ~1e9
        in_window = (te >= ts) & (te < ts + self.max_span_len) & (te < seq_len)
        safe_te = torch.where(in_window, te, torch.full_like(te, -100))
        end_logits_cond = torch.where(
            span_valid,
            e_logits + compat,
            torch.tensor(-1e9, dtype=torch.float32, device=k_ptr.device),
        )
        if bool((safe_te != -100).any()):
            loss_e = F.cross_entropy(end_logits_cond, safe_te, ignore_index=-100)
        else:
            loss_e = s_logits.sum() * 0.0
        return 0.5 * (loss_s + loss_e)


class QKNormPointerCopyHead(PointerCopyHead):
    """Explicit alias/subclass of QK-Normalized PointerCopyHead (Gate M1a Patch B)."""

    def __init__(
        self,
        hidden_size: int,
        ptr_dim: int = 128,
        compat_dim: int = 32,
        max_span_len: int = 64,
        top_k_starts: int = 16,
    ) -> None:
        super().__init__(
            hidden_size=hidden_size,
            ptr_dim=ptr_dim,
            compat_dim=compat_dim,
            max_span_len=max_span_len,
            top_k_starts=top_k_starts,
            use_qk_norm=True,
        )
