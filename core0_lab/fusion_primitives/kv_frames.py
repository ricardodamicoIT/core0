# SPDX-License-Identifier: Apache-2.0
"""Core 0 Stage C2: Call-Stack KV Frames (`kv_frames.py`).

Implements exact `<frame>` / `</frame>` / `<ret>` / `</ret>` / `<abort/>`
block-sparse causal attention mask construction, RoPE position-ID stack rewind,
and physical KV-cache rewind simulation with bit-exact train/inference parity.

Hardened against all dual-audit findings:
  - Explicit `overflow_depth` counter when nesting exceeds `max_depth` across
    all three implementations (`build_frame_mask_and_positions`,
    `expand_for_exact_reprefill_training`, `FrameKVStack`) so over-depth opens
    and their matching closes NEVER pop real parent frames.
  - Propagates committed summary/tombstone tokens into enclosing `<ret>` spans
    if a nested frame closes inside an outer `<ret> ... </ret>`.
  - Includes committed `<ret>...</ret>` and `<abort/>` tombstone mappings in
    `post_frame_map` and re-anchors causal LM state after untombstoned rollback.
  - Pins `FrameAwareAttention.inv_freq` strictly to FP32 across `.to(bfloat16)`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bus_tokens import (
    TOK_ABORT,
    TOK_FRAME_CLOSE,
    TOK_FRAME_OPEN,
    TOK_RET_CLOSE,
    TOK_RET_OPEN,
)


@dataclass
class _FrameEntry:
    entry_visible: List[int]
    entry_rope_pos: int
    open_idx: int
    ret_open_idx: Optional[int] = None
    summary_indices: List[int] = field(default_factory=list)


@dataclass
class FrameLayout:
    """Block-sparse causal attention mask & RoPE position-ID layout for a sequence."""

    attn_mask: torch.Tensor        # [S, S] bool: True where query i may attend to key j
    position_ids: torch.Tensor     # [S] int64: logical RoPE position per token
    frame_depths: torch.Tensor     # [S] int64: active frame nesting depth at each token
    evicted_mask: torch.Tensor     # [S] bool: True for scratchpad tokens permanently evicted
    active_final_indices: List[int]
    final_rope_pos: int


def build_frame_mask_and_positions(
    token_ids: Sequence[int] | torch.Tensor,
    *,
    max_depth: int = 8,
    keep_abort_tombstone: bool = True,
    device: Optional[torch.device] = None,
) -> FrameLayout:
    """Build exact block-sparse causal attention mask & rewound RoPE position IDs."""
    if isinstance(token_ids, torch.Tensor):
        toks = token_ids.detach().cpu().tolist()
        dev = device or token_ids.device
    else:
        toks = [int(t) for t in token_ids]
        dev = device or torch.device("cpu")

    seq_len = len(toks)
    attn_mask = torch.zeros((seq_len, seq_len), dtype=torch.bool, device=dev)
    position_ids = torch.zeros((seq_len,), dtype=torch.int64, device=dev)
    frame_depths = torch.zeros((seq_len,), dtype=torch.int64, device=dev)
    evicted_mask = torch.zeros((seq_len,), dtype=torch.bool, device=dev)

    visible: List[int] = []
    rope_pos: int = 0
    stack: List[_FrameEntry] = []
    overflow_depth: int = 0
    overflow_in_ret: List[bool] = []
    expect_optional_frame_close: bool = False

    def _close_frame_with_summary(frame: _FrameEntry) -> None:
        nonlocal visible, rope_pos
        keep_set = set(frame.summary_indices)
        entry_set = set(frame.entry_visible)
        for idx in visible:
            if idx not in entry_set and idx not in keep_set:
                evicted_mask[idx] = True
        visible = list(frame.entry_visible) + list(frame.summary_indices)
        rope_pos = frame.entry_rope_pos + len(frame.summary_indices)
        # If enclosed inside an outer `<ret>`, propagate committed summary indices into parent!
        if stack and stack[-1].ret_open_idx is not None:
            stack[-1].summary_indices.extend(frame.summary_indices)

    for i, tok in enumerate(toks):
        if tok == TOK_FRAME_CLOSE and expect_optional_frame_close:
            expect_optional_frame_close = False
            frame_depths[i] = len(stack)
            position_ids[i] = rope_pos
            for j in visible:
                attn_mask[i, j] = True
            attn_mask[i, i] = True
            evicted_mask[i] = True
            continue
        expect_optional_frame_close = False

        if tok == TOK_FRAME_OPEN:
            if len(stack) < max_depth and overflow_depth == 0:
                stack.append(
                    _FrameEntry(
                        entry_visible=list(visible),
                        entry_rope_pos=rope_pos,
                        open_idx=i,
                    )
                )
            else:
                overflow_depth += 1
                overflow_in_ret.append(False)
            frame_depths[i] = len(stack)
            position_ids[i] = rope_pos
            visible.append(i)
            for j in visible:
                attn_mask[i, j] = True
            rope_pos += 1
            continue

        # Over-depth frames: consume their matching closes without popping the real stack!
        if overflow_depth > 0:
            if tok == TOK_RET_OPEN and overflow_in_ret and not overflow_in_ret[-1]:
                overflow_in_ret[-1] = True
            elif tok == TOK_RET_CLOSE and overflow_in_ret and overflow_in_ret[-1]:
                overflow_in_ret.pop()
                overflow_depth -= 1
                expect_optional_frame_close = True
            elif tok == TOK_ABORT:
                overflow_in_ret.pop()
                overflow_depth -= 1
                expect_optional_frame_close = True
            elif tok == TOK_FRAME_CLOSE:
                overflow_in_ret.pop()
                overflow_depth -= 1
            frame_depths[i] = len(stack)
            position_ids[i] = rope_pos
            visible.append(i)
            if stack and stack[-1].ret_open_idx is not None:
                stack[-1].summary_indices.append(i)
            for j in visible:
                attn_mask[i, j] = True
            rope_pos += 1
            continue

        if tok == TOK_RET_OPEN and stack and stack[-1].ret_open_idx is None:
            stack[-1].ret_open_idx = i
            stack[-1].summary_indices.append(i)
            frame_depths[i] = len(stack)
            position_ids[i] = rope_pos
            visible.append(i)
            for j in visible:
                attn_mask[i, j] = True
            rope_pos += 1
            continue

        if tok == TOK_RET_CLOSE and stack and stack[-1].ret_open_idx is not None:
            frame = stack.pop()
            frame.summary_indices.append(i)
            frame_depths[i] = len(stack) + 1
            position_ids[i] = rope_pos
            visible.append(i)
            for j in visible:
                attn_mask[i, j] = True
            _close_frame_with_summary(frame)
            expect_optional_frame_close = True
            continue

        if tok == TOK_ABORT and stack:
            frame = stack.pop()
            frame_depths[i] = len(stack) + 1
            entry_set = set(frame.entry_visible)
            for idx in visible:
                if idx not in entry_set:
                    evicted_mask[idx] = True
            if keep_abort_tombstone:
                position_ids[i] = frame.entry_rope_pos
                for j in frame.entry_visible:
                    attn_mask[i, j] = True
                attn_mask[i, i] = True
                visible = list(frame.entry_visible) + [i]
                if stack and stack[-1].ret_open_idx is not None:
                    stack[-1].summary_indices.append(i)
                rope_pos = frame.entry_rope_pos + 1
            else:
                position_ids[i] = rope_pos
                for j in visible:
                    attn_mask[i, j] = True
                attn_mask[i, i] = True
                evicted_mask[i] = True
                visible = list(frame.entry_visible)
                rope_pos = frame.entry_rope_pos
            expect_optional_frame_close = True
            continue

        if tok == TOK_FRAME_CLOSE and stack:
            frame = stack.pop()
            frame_depths[i] = len(stack) + 1
            position_ids[i] = rope_pos
            for j in visible:
                attn_mask[i, j] = True
            attn_mask[i, i] = True
            entry_set = set(frame.entry_visible)
            for idx in visible:
                if idx not in entry_set:
                    evicted_mask[idx] = True
            evicted_mask[i] = True
            visible = list(frame.entry_visible)
            rope_pos = frame.entry_rope_pos
            continue

        frame_depths[i] = len(stack)
        position_ids[i] = rope_pos
        visible.append(i)
        if stack and stack[-1].ret_open_idx is not None:
            stack[-1].summary_indices.append(i)
        for j in visible:
            attn_mask[i, j] = True
        rope_pos += 1

    return FrameLayout(
        attn_mask=attn_mask,
        position_ids=position_ids,
        frame_depths=frame_depths,
        evicted_mask=evicted_mask,
        active_final_indices=visible,
        final_rope_pos=rope_pos,
    )


# ---------------------------------------------------------------------------
# Bit-Exact Single-Pass Training Expansion <-> Physical KV-Rewind Inference
# ---------------------------------------------------------------------------


@dataclass
class ExpandedFrameSequence:
    expanded_tokens: torch.Tensor   # [S_exp] int64
    attn_mask: torch.Tensor         # [S_exp, S_exp] bool
    position_ids: torch.Tensor      # [S_exp] int64
    loss_mask: torch.Tensor         # [S_exp] bool (False on committed re-prefill duplicates)
    post_frame_map: List[Tuple[int, int]]  # (orig_idx, expanded_idx) for root/committed/post tokens
    final_active_tokens: List[int]
    final_rope_pos: int


def expand_for_exact_reprefill_training(
    token_ids: Sequence[int] | torch.Tensor,
    *,
    max_depth: int = 8,
    keep_abort_tombstone: bool = True,
    device: Optional[torch.device] = None,
) -> ExpandedFrameSequence:
    """Expand a sequence with loss-masked re-prefill commit spans for bit-exact train/infer parity."""
    if isinstance(token_ids, torch.Tensor):
        toks = token_ids.detach().cpu().tolist()
        dev = device or token_ids.device
    else:
        toks = [int(t) for t in token_ids]
        dev = device or torch.device("cpu")

    exp_toks: List[int] = []
    pos_list: List[int] = []
    loss_list: List[bool] = []
    row_visible: List[List[int]] = []
    orig_to_exp: List[Tuple[int, int]] = []

    visible: List[int] = []
    rope_pos: int = 0
    stack: List[Tuple[List[int], int, Optional[int], List[int]]] = []
    overflow_depth: int = 0
    overflow_in_ret: List[bool] = []
    expect_optional_frame_close = False

    def _emit(tok_val: int, vis_before: List[int], p: int, train_loss: bool) -> int:
        idx = len(exp_toks)
        exp_toks.append(tok_val)
        pos_list.append(p)
        loss_list.append(train_loss)
        row_visible.append(list(vis_before) + [idx])
        return idx

    def _reanchor_untombstoned(ev: List[int], er: int) -> Tuple[List[int], int]:
        """Re-anchor causal LM state after untombstoned rollback so next token never reads scratchpad."""
        if not ev or er <= 0:
            return list(ev), er
        last_vis = ev[-1]
        # Loss-masked copy of pre-frame tail token at exact pre-frame RoPE position (er - 1)
        anchor_idx = _emit(exp_toks[last_vis], ev[:-1], er - 1, False)
        return list(ev[:-1]) + [anchor_idx], er

    for orig_i, tok in enumerate(toks):
        if tok == TOK_FRAME_CLOSE and expect_optional_frame_close:
            expect_optional_frame_close = False
            continue
        expect_optional_frame_close = False

        if tok == TOK_FRAME_OPEN:
            if len(stack) < max_depth and overflow_depth == 0:
                stack.append((list(visible), rope_pos, None, []))
            else:
                overflow_depth += 1
                overflow_in_ret.append(False)
            idx = _emit(tok, visible, rope_pos, True)
            visible.append(idx)
            rope_pos += 1
            continue

        if overflow_depth > 0:
            if tok == TOK_RET_OPEN and overflow_in_ret and not overflow_in_ret[-1]:
                overflow_in_ret[-1] = True
            elif tok == TOK_RET_CLOSE and overflow_in_ret and overflow_in_ret[-1]:
                overflow_in_ret.pop()
                overflow_depth -= 1
                expect_optional_frame_close = True
            elif tok == TOK_ABORT:
                overflow_in_ret.pop()
                overflow_depth -= 1
                expect_optional_frame_close = True
            elif tok == TOK_FRAME_CLOSE:
                overflow_in_ret.pop()
                overflow_depth -= 1
            idx = _emit(tok, visible, rope_pos, True)
            visible.append(idx)
            if stack and stack[-1][2] is not None:
                stack[-1][3].append(tok)
            rope_pos += 1
            continue

        if tok == TOK_RET_OPEN and stack and stack[-1][2] is None:
            ev, er, _, sum_toks = stack[-1]
            sum_toks.append(tok)
            stack[-1] = (ev, er, orig_i, sum_toks)
            idx = _emit(tok, visible, rope_pos, True)
            visible.append(idx)
            rope_pos += 1
            continue

        if tok == TOK_RET_CLOSE and stack and stack[-1][2] is not None:
            ev, er, _, sum_toks = stack.pop()
            sum_toks.append(tok)
            _emit(tok, visible, rope_pos, True)
            committed_vis = list(ev)
            cur_r = er
            last_c_idx = -1
            for st_tok in sum_toks:
                last_c_idx = _emit(st_tok, committed_vis, cur_r, False)
                committed_vis.append(last_c_idx)
                cur_r += 1
            visible = committed_vis
            rope_pos = cur_r
            if stack and stack[-1][2] is not None:
                stack[-1][3].extend(sum_toks)
            elif not stack and last_c_idx >= 0:
                orig_to_exp.append((orig_i, last_c_idx))
            expect_optional_frame_close = True
            continue

        if tok == TOK_ABORT and stack:
            ev, er, _, _ = stack.pop()
            if keep_abort_tombstone:
                c_idx = _emit(tok, ev, er, True)
                visible = list(ev) + [c_idx]
                rope_pos = er + 1
                if stack and stack[-1][2] is not None:
                    stack[-1][3].append(tok)
                elif not stack:
                    orig_to_exp.append((orig_i, c_idx))
            else:
                _emit(tok, visible, rope_pos, True)
                visible, rope_pos = _reanchor_untombstoned(ev, er)
            expect_optional_frame_close = True
            continue

        if tok == TOK_FRAME_CLOSE and stack:
            ev, er, _, _ = stack.pop()
            _emit(tok, visible, rope_pos, True)
            visible, rope_pos = _reanchor_untombstoned(ev, er)
            continue

        idx = _emit(tok, visible, rope_pos, True)
        visible.append(idx)
        if stack and stack[-1][2] is not None:
            stack[-1][3].append(tok)
        elif not stack:
            orig_to_exp.append((orig_i, idx))
        rope_pos += 1

    s_exp = len(exp_toks)
    attn_mask = torch.zeros((s_exp, s_exp), dtype=torch.bool, device=dev)
    for r_i, cols in enumerate(row_visible):
        attn_mask[r_i, cols] = True

    return ExpandedFrameSequence(
        expanded_tokens=torch.tensor(exp_toks, dtype=torch.int64, device=dev),
        attn_mask=attn_mask,
        position_ids=torch.tensor(pos_list, dtype=torch.int64, device=dev),
        loss_mask=torch.tensor(loss_list, dtype=torch.bool, device=dev),
        post_frame_map=orig_to_exp,
        final_active_tokens=[exp_toks[i] for i in visible],
        final_rope_pos=rope_pos,
    )


# ---------------------------------------------------------------------------
# Frame-Aware RoPE + GQA Attention & Physical KV-Cache Stack Simulator
# ---------------------------------------------------------------------------


def _apply_rope_pos(
    x: torch.Tensor,
    position_ids: torch.Tensor,
    inv_freq: torch.Tensor,
) -> torch.Tensor:
    pos_f32 = position_ids.to(device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos_f32, inv_freq.to(device=x.device, dtype=torch.float32))
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(x.dtype).view(1, 1, pos_f32.shape[0], -1)
    sin = emb.sin().to(x.dtype).view(1, 1, pos_f32.shape[0], -1)
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return (x * cos) + (rotated * sin)


class FrameAwareAttention(nn.Module):
    """Minimal self-contained GQA attention supporting frame masks, RoPE rewind & KV cache."""

    def __init__(
        self,
        hidden_size: int = 64,
        num_heads: int = 4,
        num_kv_heads: int = 2,
        head_dim: int = 16,
        rope_base: float = 10_000.0,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_base = float(rope_base)
        self.num_groups = num_heads // num_kv_heads

        self.w_q = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.w_k = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.w_v = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.w_o = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        inv_freq = 1.0 / (
            self.rope_base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply(self, fn, recurse: bool = True):
        # Preserve FP32 inv_freq wavelengths across .to(dtype=torch.bfloat16)
        res = super()._apply(fn, recurse=recurse)
        if self.inv_freq.dtype != torch.float32:
            device = self.inv_freq.device
            self._buffers["inv_freq"] = 1.0 / (
                self.rope_base
                ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device) / self.head_dim)
            )
        return res

    def forward_masked(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.w_q(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope_pos(q, position_ids, self.inv_freq)
        k = _apply_rope_pos(k, position_ids, self.inv_freq)

        mask_4d = attn_mask.view(1, 1, seq_len, seq_len)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask_4d, is_causal=False, enable_gqa=(self.num_groups > 1)
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        return self.w_o(out)

    def forward_cached_step(
        self,
        x_step: torch.Tensor,
        step_pos_ids: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]],
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, m, _ = x_step.shape
        q = self.w_q(x_step).view(bsz, m, self.num_heads, self.head_dim).transpose(1, 2)
        k_new = self.w_k(x_step).view(bsz, m, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v_new = self.w_v(x_step).view(bsz, m, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope_pos(q, step_pos_ids, self.inv_freq)
        k_new = _apply_rope_pos(k_new, step_pos_ids, self.inv_freq)

        if kv_cache is None:
            k_all, v_all = k_new, v_new
        else:
            k_all = torch.cat([kv_cache[0], k_new], dim=2)
            v_all = torch.cat([kv_cache[1], v_new], dim=2)

        total_len = k_all.shape[2]
        past_len = total_len - m
        q_idx = torch.arange(m, device=x_step.device).unsqueeze(1) + past_len
        k_idx = torch.arange(total_len, device=x_step.device).unsqueeze(0)
        causal_mask = (k_idx <= q_idx).view(1, 1, m, total_len)

        out = F.scaled_dot_product_attention(
            q, k_all, v_all, attn_mask=causal_mask, is_causal=False, enable_gqa=(self.num_groups > 1)
        )
        out = out.transpose(1, 2).contiguous().view(bsz, m, self.num_heads * self.head_dim)
        return self.w_o(out), (k_all, v_all)


class FrameKVStack:
    """Inference-time physical KV-cache stack with RoPE rewind & summary re-prefill."""

    def __init__(
        self,
        embed: nn.Embedding,
        attn: FrameAwareAttention,
        *,
        max_depth: int = 8,
        keep_abort_tombstone: bool = True,
    ) -> None:
        self.embed = embed
        self.attn = attn
        self.max_depth = max_depth
        self.keep_abort_tombstone = keep_abort_tombstone
        self.kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self.rope_pos: int = 0
        self.active_tokens: List[int] = []
        self._stack: List[Tuple[int, int, bool, List[int]]] = []
        self._overflow_depth: int = 0
        self._overflow_in_ret: List[bool] = []
        self._expect_opt_close: bool = False

    def _kv_len(self) -> int:
        return 0 if self.kv_cache is None else int(self.kv_cache[0].shape[2])

    def _rewind_kv(self, target_len: int, target_rope: int) -> None:
        if target_len == 0:
            self.kv_cache = None
        elif self.kv_cache is not None:
            self.kv_cache = (
                self.kv_cache[0][:, :, :target_len, :].contiguous(),
                self.kv_cache[1][:, :, :target_len, :].contiguous(),
            )
        self.active_tokens = self.active_tokens[:target_len]
        self.rope_pos = target_rope

    @torch.no_grad()
    def _prefill_tokens(self, tok_ids: Sequence[int]) -> torch.Tensor:
        device = self.embed.weight.device
        t = torch.tensor(tok_ids, dtype=torch.int64, device=device)
        x = self.embed(t).unsqueeze(0)
        pos = torch.arange(self.rope_pos, self.rope_pos + len(tok_ids), dtype=torch.int64, device=device)
        out, self.kv_cache = self.attn.forward_cached_step(x, pos, self.kv_cache)
        self.active_tokens.extend(int(v) for v in tok_ids)
        self.rope_pos += len(tok_ids)
        return out

    @torch.no_grad()
    def step_token(self, tok: int) -> Optional[torch.Tensor]:
        """Feed one token through the physical KV-stack runtime; returns `[1, 1, H]` output."""
        if tok == TOK_FRAME_CLOSE and self._expect_opt_close:
            self._expect_opt_close = False
            return None
        self._expect_opt_close = False

        if tok == TOK_FRAME_OPEN:
            if len(self._stack) < self.max_depth and self._overflow_depth == 0:
                self._stack.append((self._kv_len(), self.rope_pos, False, []))
            else:
                self._overflow_depth += 1
                self._overflow_in_ret.append(False)
            return self._prefill_tokens([tok])

        if self._overflow_depth > 0:
            if tok == TOK_RET_OPEN and self._overflow_in_ret and not self._overflow_in_ret[-1]:
                self._overflow_in_ret[-1] = True
            elif tok == TOK_RET_CLOSE and self._overflow_in_ret and self._overflow_in_ret[-1]:
                self._overflow_in_ret.pop()
                self._overflow_depth -= 1
                self._expect_opt_close = True
            elif tok == TOK_ABORT:
                self._overflow_in_ret.pop()
                self._overflow_depth -= 1
                self._expect_opt_close = True
            elif tok == TOK_FRAME_CLOSE:
                self._overflow_in_ret.pop()
                self._overflow_depth -= 1
            if self._stack and self._stack[-1][2]:
                self._stack[-1][3].append(tok)
            return self._prefill_tokens([tok])

        if tok == TOK_RET_OPEN and self._stack and not self._stack[-1][2]:
            ekv, er, _, stoks = self._stack[-1]
            stoks.append(tok)
            self._stack[-1] = (ekv, er, True, stoks)
            return self._prefill_tokens([tok])

        if tok == TOK_RET_CLOSE and self._stack and self._stack[-1][2]:
            ekv, er, _, stoks = self._stack.pop()
            stoks.append(tok)
            self._rewind_kv(ekv, er)
            out = self._prefill_tokens(stoks)
            if self._stack and self._stack[-1][2]:
                self._stack[-1][3].extend(stoks)
            self._expect_opt_close = True
            return out[:, -1:, :]

        if tok == TOK_ABORT and self._stack:
            ekv, er, _, _ = self._stack.pop()
            self._rewind_kv(ekv, er)
            self._expect_opt_close = True
            if self.keep_abort_tombstone:
                if self._stack and self._stack[-1][2]:
                    self._stack[-1][3].append(tok)
                return self._prefill_tokens([tok])
            return None

        if tok == TOK_FRAME_CLOSE and self._stack:
            ekv, er, _, _ = self._stack.pop()
            self._rewind_kv(ekv, er)
            return None

        if self._stack and self._stack[-1][2]:
            self._stack[-1][3].append(tok)
        return self._prefill_tokens([tok])
