# SPDX-License-Identifier: Apache-2.0
"""Core 0 Stage C2: Layer-0 Shadow Lexer `S_t` + Causal Fourier-Log-Mantissa Side-Channel.

Hardened against all dual-audit findings:
  - Per-UID `0o700` `.so` build dir with `threading.get_ident()`.
  - Validates `0 <= tid < 65536` before packing into `uint16`.
  - Properly shapes empty sequences `(0, 14)` / `(0, 64)` and `(1, 0, 14)` / `(1, 0, 64)`.
  - Clamps `struct_ids` per-field to `[0, card - 1]` and validates last dim == 14 in `forward`.
  - Uses inverted dropout scaling `1 / (1 - p)` on `struct_field_dropout`.
  - Clamps `vec[18]`, sets quadrant `vec[20] = 1.0` & `sign = 0` for `av == 0.0`,
    and handles integer detection cleanly up to `2^53`.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import platform
import subprocess
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .anytime_loop import ParserState
from .bus_tokens import DEFAULT_TOKENIZER_PATH, VOCAB_SIZE
from .ptr_copy import NativeByteBoundaryRelexer, _secure_build_dir

_THIS_DIR = Path(__file__).resolve().parent
_LEXER_LIB_CACHE: Dict[str, ctypes.CDLL] = {}


class CShadowState(ctypes.Structure):
    """Exact 32-byte ABI match to `core0::lexer::ShadowState`."""

    _fields_ = [
        ("paren_depth", ctypes.c_uint8),
        ("bracket_depth", ctypes.c_uint8),
        ("brace_depth", ctypes.c_uint8),
        ("underflow_error", ctypes.c_uint8),
        ("indent_level", ctypes.c_uint8),
        ("col_bucket", ctypes.c_uint8),
        ("string_state", ctypes.c_uint8),
        ("escape_pending", ctypes.c_uint8),
        ("comment_state", ctypes.c_uint8),
        ("code_fence_state", ctypes.c_uint8),
        ("fence_lang_id", ctypes.c_uint8),
        ("parser_mode", ctypes.c_uint8),
        ("json_state", ctypes.c_uint8),
        ("open_delim_top", ctypes.c_uint8),
        ("is_num_token", ctypes.c_uint8),
        ("is_num_boundary", ctypes.c_uint8),
        ("num_kind", ctypes.c_uint8),
        ("leading_zeros", ctypes.c_uint8),
        ("num_sign", ctypes.c_int8),
        ("digit_count", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 4),
        ("causal_val", ctypes.c_double),
    ]


assert ctypes.sizeof(CShadowState) == 32, f"Expected 32B ShadowState, got {ctypes.sizeof(CShadowState)}"


def _lexer_abi_tag() -> str:
    libc = "_".join(platform.libc_ver())
    h = hashlib.sha256()
    for fname in ("shadow_lexer.hpp", "shadow_lexer.cpp"):
        h.update((_THIS_DIR / fname).read_bytes())
    return f"{platform.machine()}_{libc}_{h.hexdigest()[:12]}"


def build_shadow_lexer_library(build_dir: Optional[Path] = None, force: bool = False) -> Path:
    """Compile `libcore0_shadow_lexer.so` with g++ -O3 -std=c++17 -fPIC -shared."""
    target_dir = _secure_build_dir(build_dir)
    so_path = target_dir / f"libcore0_shadow_lexer_{_lexer_abi_tag()}.so"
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
        str(_THIS_DIR / "shadow_lexer.cpp"),
        "-o",
        str(tmp_so),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    os.replace(tmp_so, so_path)
    return so_path


def _load_lexer_lib(so_path: Optional[Path] = None) -> ctypes.CDLL:
    path = so_path or build_shadow_lexer_library()
    key = str(path)
    if key in _LEXER_LIB_CACHE:
        return _LEXER_LIB_CACHE[key]
    lib = ctypes.CDLL(key)
    lib.shadow_lexer_create.argtypes = []
    lib.shadow_lexer_create.restype = ctypes.c_void_p
    lib.shadow_lexer_destroy.argtypes = [ctypes.c_void_p]
    lib.shadow_lexer_destroy.restype = None
    lib.shadow_lexer_reset.argtypes = [ctypes.c_void_p]
    lib.shadow_lexer_reset.restype = None
    lib.shadow_lexer_run_sequence.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.POINTER(CShadowState),
    ]
    lib.shadow_lexer_run_sequence.restype = ctypes.c_int32
    lib.shadow_lexer_bench_ns_per_tok.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.c_int32,
    ]
    lib.shadow_lexer_bench_ns_per_tok.restype = ctypes.c_double
    _LEXER_LIB_CACHE[key] = lib
    return lib


class NativeShadowLexer:
    """Incremental O(1)/token C++17 Shadow Lexer with frozen 64K token byte table."""

    def __init__(
        self,
        tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
        so_path: Optional[Path] = None,
    ) -> None:
        self._lib = _load_lexer_lib(so_path)
        self._handle = self._lib.shadow_lexer_create()
        if not self._handle:
            raise RuntimeError("Failed to create NativeShadowLexer handle")
        self._relexer = NativeByteBoundaryRelexer(tokenizer_path=tokenizer_path)

    def _pack_tokens(
        self, token_ids: Sequence[int], token_bytes_override: Optional[Sequence[bytes]] = None
    ) -> Tuple[ctypes.Array, ctypes.Array, ctypes.Array]:
        n = len(token_ids)
        tid_arr = (ctypes.c_uint16 * max(1, n))()
        off_arr = (ctypes.c_uint32 * (n + 1))()
        chunks: List[bytes] = []
        cursor = 0
        for i, tid in enumerate(token_ids):
            iv = int(tid)
            if iv < 0 or iv >= VOCAB_SIZE:
                raise ValueError(f"Token ID {iv} out of uint16 range [0, {VOCAB_SIZE - 1}]")
            tid_arr[i] = iv
            off_arr[i] = cursor
            b = token_bytes_override[i] if token_bytes_override is not None else self._relexer.decode_bytes([iv])
            chunks.append(b)
            cursor += len(b)
        off_arr[n] = cursor
        flat = b"".join(chunks)
        flat_arr = (ctypes.c_uint8 * max(1, len(flat)))()
        if flat:
            ctypes.memmove(flat_arr, flat, len(flat))
        return tid_arr, flat_arr, off_arr

    def scan_sequence(
        self,
        token_ids: Sequence[int],
        token_bytes_override: Optional[Sequence[bytes]] = None,
    ) -> List[CShadowState]:
        n = len(token_ids)
        if n == 0:
            return []
        tid_arr, flat_arr, off_arr = self._pack_tokens(token_ids, token_bytes_override)
        out_arr = (CShadowState * n)()
        rc = self._lib.shadow_lexer_run_sequence(
            self._handle, tid_arr, flat_arr, off_arr, n, out_arr
        )
        if rc != n:
            raise RuntimeError(f"shadow_lexer_run_sequence returned {rc} != {n}")
        return [out_arr[i] for i in range(n)]

    def scan_to_tensors(
        self,
        token_ids: Sequence[int],
        *,
        device: Optional[torch.device] = None,
        token_bytes_override: Optional[Sequence[bytes]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        states = self.scan_sequence(token_ids, token_bytes_override=token_bytes_override)
        struct_t, num_t = states_to_tensors(states, device=device)
        return struct_t.unsqueeze(0), num_t.unsqueeze(0)

    def bench_ns_per_tok(
        self,
        token_ids: Sequence[int],
        iters: int = 500,
        token_bytes_override: Optional[Sequence[bytes]] = None,
    ) -> float:
        n = len(token_ids)
        tid_arr, flat_arr, off_arr = self._pack_tokens(token_ids, token_bytes_override)
        return float(
            self._lib.shadow_lexer_bench_ns_per_tok(
                self._handle, tid_arr, flat_arr, off_arr, n, int(iters)
            )
        )

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.shadow_lexer_destroy(self._handle)
            self._handle = None
        if getattr(self, "_relexer", None):
            self._relexer.close()

    def __enter__(self) -> "NativeShadowLexer":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def shadow_state_to_parser_state(st: CShadowState) -> ParserState:
    """Map C++ Shadow Lexer state `S_t` -> `AnytimeHaltController` `ParserState`."""
    if st.parser_mode == 7:  # PTR
        return ParserState.PTR_COPY
    if st.parser_mode == 3:  # TOOL_CALL
        if st.json_state in (1, 2, 3):  # expect_key / in_key / expect_colon
            return ParserState.TOOL_CALL_KEY
        return ParserState.TOOL_CALL_VAL
    if st.parser_mode == 2:  # COPROC_C
        return ParserState.COPROC_EXPR
    if st.parser_mode in (1, 5):  # THINK / FRAME
        return ParserState.THINK
    if st.code_fence_state == 1:
        return ParserState.HARD_CODE
    return ParserState.PROSE


NUM_FEATURE_DIM: int = 64

_LOG10_FREQS: Tuple[float, ...] = (
    0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 0.125, 0.75, 1.5, 3.0
)
_MANT_FREQS: Tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)


def encode_causal_fourier_log_mantissa_single(st: CShadowState) -> List[float]:
    """Deterministically encode one causal numeric state into an exact 64-dim vector."""
    vec = [0.0] * NUM_FEATURE_DIM
    kind = int(st.num_kind)
    vec[0] = float(st.is_num_token)
    vec[1] = float(st.is_num_boundary)
    if 0 <= kind < 5:
        vec[2 + kind] = 1.0
    vec[7] = float(st.leading_zeros)

    if kind == 0 or kind == 4 or (st.is_num_token == 0 and st.is_num_boundary == 0):
        return vec

    val = float(st.causal_val)
    if not math.isfinite(val):
        val = 0.0
    av = abs(val)
    vec[8] = 0.0 if av == 0.0 else float(st.num_sign)
    vec[9] = float(min(31, int(st.digit_count))) / 31.0

    log2_v = max(-40.0, min(40.0, math.log2(av + 1e-12)))
    log10_v = max(-12.0, min(12.0, math.log10(av + 1e-12)))
    vec[10] = log2_v / 40.0
    vec[11] = log10_v / 12.0
    vec[12] = 1.0 if av == 0.0 else 0.0

    is_int = (kind in (1, 3) and av <= 9_007_199_254_740_992.0) or (
        av < 9_007_199_254_740_992.0 and abs(av - round(av)) < 1e-9
    )
    vec[13] = 1.0 if is_int else 0.0
    if is_int and av >= 1.0:
        iv = int(round(av))
        vec[14] = 1.0 if (iv & (iv - 1)) == 0 else 0.0
        vec[15] = 1.0 if (iv % 10) == 0 else 0.0

    if av > 0.0:
        m_half, exp2 = math.frexp(av)
        mant = 2.0 * m_half
        frac_mant = mant - 1.0
        vec[16] = frac_mant
        vec[17] = max(-1.0, min(1.0, float(exp2) / 64.0))
        vec[18] = min(1.0, math.log1p(av) / 30.0)
        vec[19] = av % 1.0
        vec[20] = 1.0 if av < 1.0 else 0.0
        vec[21] = 1.0 if 1.0 <= av < 1e3 else 0.0
        vec[22] = 1.0 if 1e3 <= av < 1e6 else 0.0
        vec[23] = 1.0 if av >= 1e6 else 0.0
    else:
        frac_mant = 0.0
        vec[20] = 1.0  # 0.0 belongs to < 1.0 quadrant

    idx = 24
    for f in _LOG10_FREQS:
        ang = 2.0 * math.pi * f * log10_v
        vec[idx] = math.sin(ang)
        vec[idx + 1] = math.cos(ang)
        idx += 2

    for f in _MANT_FREQS:
        ang = 2.0 * math.pi * f * frac_mant
        vec[idx] = math.sin(ang)
        vec[idx + 1] = math.cos(ang)
        idx += 2

    return vec


STRUCT_FIELD_CARDS: Tuple[int, ...] = (
    16,  # paren_depth (0..15)
    16,  # bracket_depth (0..15)
    16,  # brace_depth (0..15)
    2,   # underflow_error (0..1)
    16,  # indent_level (0..15)
    8,   # col_bucket (0..7)
    6,   # string_state (0..5)
    2,   # escape_pending (0..1)
    3,   # comment_state (0..2)
    2,   # code_fence_state (0..1)
    8,   # fence_lang_id (0..7)
    9,   # parser_mode (0..8)
    6,   # json_state (0..5)
    4,   # open_delim_top (0..3)
)


def states_to_tensors(
    states: Sequence[CShadowState],
    *,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert `List[CShadowState]` -> `(struct_ids [S, 14] int64, num_feats [S, 64] float32)`."""
    dev = device or torch.device("cpu")
    if len(states) == 0:
        return (
            torch.zeros((0, len(STRUCT_FIELD_CARDS)), dtype=torch.int64, device=dev),
            torch.zeros((0, NUM_FEATURE_DIM), dtype=torch.float32, device=dev),
        )
    s_rows: List[List[int]] = []
    n_rows: List[List[float]] = []
    for st in states:
        s_rows.append(
            [
                min(15, int(st.paren_depth)),
                min(15, int(st.bracket_depth)),
                min(15, int(st.brace_depth)),
                min(1, int(st.underflow_error)),
                min(15, int(st.indent_level)),
                min(7, int(st.col_bucket)),
                min(5, int(st.string_state)),
                min(1, int(st.escape_pending)),
                min(2, int(st.comment_state)),
                min(1, int(st.code_fence_state)),
                min(7, int(st.fence_lang_id)),
                min(8, int(st.parser_mode)),
                min(5, int(st.json_state)),
                min(3, int(st.open_delim_top)),
            ]
        )
        n_rows.append(encode_causal_fourier_log_mantissa_single(st))
    return (
        torch.tensor(s_rows, dtype=torch.int64, device=dev),
        torch.tensor(n_rows, dtype=torch.float32, device=dev),
    )


class Layer0StructuralNumericInjector(nn.Module):
    """Zero-init Layer-0 residual injector for `E_struct(S_t)` + `W_num(f_num)`."""

    def __init__(
        self,
        hidden_size: int,
        field_embed_dim: int = 8,
        num_feature_dim: int = NUM_FEATURE_DIM,
        num_hidden_dim: int = 64,
        struct_field_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not (0.0 <= struct_field_dropout < 1.0):
            raise ValueError(f"struct_field_dropout must be in [0, 1), got {struct_field_dropout}")
        self.hidden_size = hidden_size
        self.field_embed_dim = field_embed_dim
        self.num_feature_dim = num_feature_dim
        self.struct_field_dropout = float(struct_field_dropout)

        offsets: List[int] = []
        max_vals: List[int] = []
        total_vocab = 0
        for card in STRUCT_FIELD_CARDS:
            offsets.append(total_vocab)
            max_vals.append(card - 1)
            total_vocab += card
        self.register_buffer("field_offsets", torch.tensor(offsets, dtype=torch.int64), persistent=False)
        self.register_buffer("field_max_vals", torch.tensor(max_vals, dtype=torch.int64), persistent=False)
        self.struct_embed = nn.Embedding(total_vocab, field_embed_dim)
        struct_in_dim = len(STRUCT_FIELD_CARDS) * field_embed_dim
        self.w_struct_out = nn.Linear(struct_in_dim, hidden_size, bias=False)

        self.w_num_in = nn.Linear(num_feature_dim, num_hidden_dim, bias=True)
        self.w_num_out = nn.Linear(num_hidden_dim, hidden_size, bias=False)

        self._init_weights()

    @torch.no_grad()
    def _init_weights(self) -> None:
        nn.init.normal_(self.struct_embed.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_num_in.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.w_num_in.bias)
        self.w_struct_out.weight.zero_()
        self.w_num_out.weight.zero_()

    def forward(
        self,
        x_layer0: torch.Tensor,
        struct_ids: torch.Tensor,
        num_features: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x_layer0.shape
        if struct_ids.shape[-1] != len(STRUCT_FIELD_CARDS):
            raise ValueError(
                f"struct_ids last dim must be {len(STRUCT_FIELD_CARDS)}, got {struct_ids.shape[-1]}"
            )
        # Strict per-field bounds clamping prevents cross-field embedding aliasing / OOB!
        clamped = struct_ids.to(device=x_layer0.device, dtype=torch.int64).clamp(min=0)
        clamped = torch.minimum(clamped, self.field_max_vals.view(1, 1, -1))
        shifted = clamped + self.field_offsets.view(1, 1, -1)

        e_struct = self.struct_embed(shifted)
        if self.training and self.struct_field_dropout > 0.0:
            keep = (
                torch.rand((bsz, seq_len, len(STRUCT_FIELD_CARDS), 1), device=x_layer0.device)
                >= self.struct_field_dropout
            ).to(e_struct.dtype)
            e_struct = e_struct * (keep / (1.0 - self.struct_field_dropout))
        e_struct_flat = e_struct.reshape(bsz, seq_len, -1)
        delta_struct = self.w_struct_out(e_struct_flat).to(x_layer0.dtype)

        h_num = torch.nn.functional.silu(
            self.w_num_in(num_features.to(device=x_layer0.device, dtype=self.w_num_in.weight.dtype))
        )
        delta_num = self.w_num_out(h_num).to(x_layer0.dtype)

        return x_layer0 + delta_struct + delta_num
