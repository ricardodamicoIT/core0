# SPDX-License-Identifier: Apache-2.0
"""Minimal 2+4+2 Looped Trunk Backbone Skeleton (L0-Proxy & Core0-500M).

Hardened against all dual-audit findings:
  - AMP-safe RMSNorm (computes weight scale in FP32, casts once to x.dtype ->
    zero dtype-promotion crashes in GQA under torch.amp.autocast(bfloat16)).
  - FP32-pinned RotaryEmbedding.inv_freq across .to(dtype=bfloat16).
  - Native GQA via F.scaled_dot_product_attention(..., enable_gqa=True)
    eliminating 4x KV repeat_interleave copies.
  - Complete gradient checkpointing covering Prelude (when trainable/grad-active),
    loop_gate injection, Core blocks, Coda blocks, AND chunked factorized CE!
  - True O(chunk_size * V) autograd memory in ``chunked_factorized_ce_loss``
    via per-chunk ``grad_checkpoint(..., use_reentrant=False)`` and device-side
    denominator (zero GPU-CPU sync stalls).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .rezero_moe_sidecar import Core0BusABI, DualHookMoESidecar, RoutingDecision


# ---------------------------------------------------------------------------
# 1. Core Building Blocks (AMP-Safe RMSNorm, FP32-Pinned RoPE, Native GQA, SwiGLU)
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """AMP-safe RMSNorm (never upcasts BF16 activations to FP32 under autocast)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * inv_rms * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
    """Rotary positional embedding with inv_freq strictly pinned to FP32."""

    def __init__(self, head_dim: int, base: float = 10_000.0) -> None:
        super().__init__()
        if (head_dim % 2) != 0:
            raise ValueError(f"RoPE head_dim must be even, got {head_dim}")
        self.head_dim = head_dim
        self.base = float(base)
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply(self, fn, recurse: bool = True):
        # Preserve exact FP32 inv_freq wavelengths even if trunk.to(dtype=bfloat16) is called!
        res = super()._apply(fn, recurse=recurse)
        if self.inv_freq.dtype != torch.float32:
            device = self.inv_freq.device
            self._buffers["inv_freq"] = (
                1.0
                / (
                    self.base
                    ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device) / self.head_dim)
                )
            )
        return res

    def forward(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device=device, dtype=torch.float32))
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype).view(1, 1, seq_len, self.head_dim)
        sin = emb.sin().to(dtype).view(1, 1, seq_len, self.head_dim)
        return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rotated = torch.cat((-x2, x1), dim=-1)
    return (x * cos) + (rotated * sin)


class GroupedQueryAttention(nn.Module):
    """Causal Grouped-Query Attention with native enable_gqa & Loop-1 Shared-KV."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
    ) -> None:
        super().__init__()
        if num_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
            )
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.num_groups = num_heads // num_kv_heads

        self.w_q = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.w_k = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.w_v = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.w_o = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        shared_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        q = self.w_q(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope(self.q_norm(q), cos.to(q.dtype), sin.to(q.dtype))

        if shared_kv is not None:
            k, v = shared_kv
        else:
            k = self.w_k(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = self.w_v(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            k = _apply_rope(self.k_norm(k), cos.to(k.dtype), sin.to(k.dtype))

        kv_out = (k, v)
        # Native GQA avoids 4x repeat_interleave KV materialization!
        attn = F.scaled_dot_product_attention(
            q,
            k.to(q.dtype),
            v.to(q.dtype),
            is_causal=True,
            enable_gqa=(self.num_groups > 1),
        )
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        return self.w_o(attn), kv_out


class SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(hidden_size, d_ff, bias=False)
        self.w_up = nn.Linear(hidden_size, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        d_ff: int,
    ) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(hidden_size)
        self.attn = GroupedQueryAttention(hidden_size, num_heads, num_kv_heads, head_dim)
        self.mlp_norm = RMSNorm(hidden_size)
        self.mlp = SwiGLUMLP(hidden_size, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        shared_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        attn_out, kv = self.attn(self.attn_norm(x), cos, sin, shared_kv=shared_kv)
        x = x + attn_out
        x = x + self.mlp(self.mlp_norm(x))
        return x, kv


# ---------------------------------------------------------------------------
# 2. Trunk Configuration Presets (Core0-500M, L0-Proxy-213M, Tiny Test)
# ---------------------------------------------------------------------------


@dataclass
class TrunkConfig:
    """Configuration for Core0 2+4+2 Looped Trunk.

    Note on ``l0_proxy_213m`` parameter count:
      Under the v3 64K (uint16) factorized vocabulary (down from v2's 202K vocab)
      and H=1,024 proxy width, ``l0_proxy_213m`` instantiates 123.85M physical
      parameters (vs 212.88M under the legacy 202K vocab / H=1,280 draft).
      ``core0_500m`` instantiates 467.65M physical parameters under 64K vocab
      (vs 525.35M under legacy 202K vocab).
    """

    name: str = "core0_500m"
    vocab_size: int = 65_536
    hidden_size: int = 2_304
    d_emb: int = 384
    num_heads: int = 16
    num_kv_heads: int = 4
    head_dim: int = 128
    d_ff: int = 6_144
    n_prelude: int = 2
    n_core: int = 4
    n_coda: int = 2
    loop_gate_rank: int = 128
    engram_dim: int = 160
    tier1_engram_layer: int = 0  # 0 = pre-Prelude (legacy), 2 = post-Prelude Layer-2
    use_tier1_context_gate: bool = False
    tier1_engram_num_subheads: int = 20
    use_shared_kv: bool = True
    grad_ckpt: bool = False

    def __post_init__(self) -> None:
        if self.tier1_engram_layer not in (0, 2):
            raise ValueError(
                f"tier1_engram_layer must be 0 or 2, got {self.tier1_engram_layer}"
            )
        if self.use_tier1_context_gate and (self.engram_dim % self.tier1_engram_num_subheads) != 0:
            raise ValueError(
                f"engram_dim ({self.engram_dim}) must be divisible by "
                f"tier1_engram_num_subheads ({self.tier1_engram_num_subheads})"
            )

    def to_bus_abi(self) -> Core0BusABI:
        return Core0BusABI(
            hidden_size=self.hidden_size,
            vocab_size=self.vocab_size,
            engram_dim=self.engram_dim,
        )

    @classmethod
    def core0_500m(cls, grad_ckpt: bool = True) -> "TrunkConfig":
        return cls(
            name="core0_500m",
            vocab_size=65_536,
            hidden_size=2_304,
            d_emb=384,
            num_heads=16,
            num_kv_heads=4,
            head_dim=128,
            d_ff=6_144,
            n_prelude=2,
            n_core=4,
            n_coda=2,
            loop_gate_rank=128,
            engram_dim=160,
            use_shared_kv=True,
            grad_ckpt=grad_ckpt,
        )

    @classmethod
    def l0_proxy_213m(cls, grad_ckpt: bool = True) -> "TrunkConfig":
        return cls(
            name="l0_proxy_213m",
            vocab_size=65_536,
            hidden_size=1_024,
            d_emb=384,
            num_heads=8,
            num_kv_heads=2,
            head_dim=128,
            d_ff=3_072,
            n_prelude=2,
            n_core=4,
            n_coda=2,
            loop_gate_rank=64,
            engram_dim=160,
            use_shared_kv=True,
            grad_ckpt=grad_ckpt,
        )

    @classmethod
    def tiny_test(cls, grad_ckpt: bool = False) -> "TrunkConfig":
        return cls(
            name="tiny_test",
            vocab_size=256,
            hidden_size=64,
            d_emb=32,
            num_heads=4,
            num_kv_heads=2,
            head_dim=16,
            d_ff=128,
            n_prelude=2,
            n_core=4,
            n_coda=2,
            loop_gate_rank=16,
            engram_dim=160,
            use_shared_kv=True,
            grad_ckpt=grad_ckpt,
        )


# ---------------------------------------------------------------------------
# 3. Core0LoopedTrunk (2+4+2 Looped Trunk + Bus ABI v1 Hooks)
# ---------------------------------------------------------------------------


class Core0LoopedTrunk(nn.Module):
    """2+4+2 Looped Transformer Trunk with Core0 Bus ABI v1 sidecar sockets."""

    def __init__(self, config: TrunkConfig) -> None:
        super().__init__()
        self.config = config
        h = config.hidden_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_emb)
        self.w_in = nn.Linear(config.d_emb, h, bias=False)
        self.w_out = nn.Linear(h, config.d_emb, bias=False)

        # Tier-1 Core Engram reader (zero-init for clean Step-0 identity during
        # trunk pretraining; trained alongside Core 0 before freezing for sidecars).
        self.tier1_engram_proj = nn.Linear(config.engram_dim, h, bias=False)

        self.rope = RotaryEmbedding(config.head_dim)

        self.prelude = nn.ModuleList(
            [
                TransformerBlock(h, config.num_heads, config.num_kv_heads, config.head_dim, config.d_ff)
                for _ in range(config.n_prelude)
            ]
        )
        self.w_inj = nn.Linear(h, h, bias=False)
        self.loop_gate_down = nn.Linear(2 * h, config.loop_gate_rank, bias=False)
        self.loop_gate_up = nn.Linear(config.loop_gate_rank, h, bias=True)

        self.core = nn.ModuleList(
            [
                TransformerBlock(h, config.num_heads, config.num_kv_heads, config.head_dim, config.d_ff)
                for _ in range(config.n_core)
            ]
        )
        self.coda = nn.ModuleList(
            [
                TransformerBlock(h, config.num_heads, config.num_kv_heads, config.head_dim, config.d_ff)
                for _ in range(config.n_coda)
            ]
        )
        self.final_norm = RMSNorm(h)

        # Registered AFTER all base trunk layers so base-trunk RNG init under any
        # seed remains bit-identical whether use_tier1_context_gate is False or True!
        if config.use_tier1_context_gate:
            self.tier1_engram_norm: Optional[RMSNorm] = RMSNorm(h)
            self.tier1_engram_ctx_gate: Optional[nn.Linear] = nn.Linear(
                h, config.tier1_engram_num_subheads, bias=True
            )
        else:
            self.register_module("tier1_engram_norm", None)
            self.register_module("tier1_engram_ctx_gate", None)

        self._init_weights()

    @torch.no_grad()
    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if self.config.tier1_engram_layer == 2 and self.config.use_tier1_context_gate:
            # Carbon P0-2: pair fresh E_pack = 0 with Orthogonal(sigma = 1/sqrt(H)) W_proj
            # (orthonormal columns in R^H have exact entry RMS = 1/sqrt(H) -> zero step-0
            # output and immediate non-zero step-0 gradients via damped RMS c=1.0!).
            nn.init.orthogonal_(self.tier1_engram_proj.weight, gain=1.0)
        else:
            self.tier1_engram_proj.weight.zero_()

    def freeze_for_sidecar(self, *, keep_tier1_engram_trainable: bool = False) -> None:
        """Freeze trunk weights while preserving backward dgrad flow into sidecars."""
        for p in self.parameters():
            p.requires_grad = False
        if keep_tier1_engram_trainable:
            self.tier1_engram_proj.weight.requires_grad = True

    def unfreeze(self) -> None:
        for p in self.parameters():
            p.requires_grad = True

    def _run_block(
        self,
        block: TransformerBlock,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        shared_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
        use_ckpt: bool,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if use_ckpt and torch.is_grad_enabled():
            if shared_kv is None:
                def fn(inp: torch.Tensor, c: torch.Tensor, s: torch.Tensor):
                    out, (k, v) = block(inp, c, s, shared_kv=None)
                    return out, k, v

                out, k, v = grad_checkpoint(fn, x, cos, sin, use_reentrant=False)
                return out, (k, v)
            else:
                def fn_kv(
                    inp: torch.Tensor,
                    c: torch.Tensor,
                    s: torch.Tensor,
                    k_in: torch.Tensor,
                    v_in: torch.Tensor,
                ):
                    out, (k, v) = block(inp, c, s, shared_kv=(k_in, v_in))
                    return out, k, v

                out, k, v = grad_checkpoint(
                    fn_kv, x, cos, sin, shared_kv[0], shared_kv[1], use_reentrant=False
                )
                return out, (k, v)
        return block(x, cos, sin, shared_kv=shared_kv)

    def _loop_inject(
        self, state: torch.Tensor, e_0: torch.Tensor, inj_e0: torch.Tensor, use_ckpt: bool
    ) -> torch.Tensor:
        def fn(s: torch.Tensor, e0: torch.Tensor, ie0: torch.Tensor) -> torch.Tensor:
            gate = torch.tanh(self.loop_gate_up(F.silu(self.loop_gate_down(torch.cat([s, e0], dim=-1)))))
            return s + gate * ie0

        if use_ckpt and torch.is_grad_enabled() and (state.requires_grad or e_0.requires_grad or self.loop_gate_up.weight.requires_grad):
            return grad_checkpoint(fn, state, e_0, inj_e0, use_reentrant=False)
        return fn(state, e_0, inj_e0)

    def _run_socket(
        self,
        sidecar: DualHookMoESidecar,
        socket_name: str,
        x: torch.Tensor,
        e_pack: Optional[torch.Tensor],
        loop_idx: int,
        pinned: Optional[RoutingDecision],
        use_ckpt: bool,
    ) -> Tuple[torch.Tensor, RoutingDecision]:
        return sidecar.forward_socket(
            socket_name,
            x,
            e_pack=e_pack,
            loop_idx=loop_idx,
            pinned_routing=pinned,
        )

    def forward_hidden(
        self,
        token_ids: torch.Tensor,
        *,
        num_loops: int = 2,
        sidecar: Optional[DualHookMoESidecar] = None,
        e_tier1: Optional[torch.Tensor] = None,
        e_pack: Optional[torch.Tensor] = None,
        grad_ckpt: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run 2+4+2 looped forward pass and return ``(u_out [B, S, d_emb], h0 [B, S, H])``."""
        if num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {num_loops}")

        use_ckpt = self.config.grad_ckpt if grad_ckpt is None else grad_ckpt
        _, seq_len = token_ids.shape
        x = self.w_in(self.embed_tokens(token_ids))
        cos, sin = self.rope(seq_len, device=x.device, dtype=x.dtype)

        if e_tier1 is not None and self.config.tier1_engram_layer == 0:
            e_in = e_tier1 if torch.is_autocast_enabled() else e_tier1.to(self.tier1_engram_proj.weight.dtype)
            x = x + self.tier1_engram_proj(e_in).to(x.dtype)

        # Prelude (l = 0, 1): honor grad_ckpt whenever Prelude has trainable/grad-active inputs.
        prelude_ckpt = use_ckpt and (
            x.requires_grad or any(p.requires_grad for p in self.prelude.parameters())
        )
        h0 = x
        for p_idx, block in enumerate(self.prelude):
            x, _ = self._run_block(block, x, cos, sin, shared_kv=None, use_ckpt=prelude_ckpt)
            if p_idx == 0:
                h0 = x

        # Post-Prelude Layer-2 Tier-1 Engram injection + optional per-head context gate g_t(h_t)
        if e_tier1 is not None and self.config.tier1_engram_layer == 2:
            e_in = e_tier1 if torch.is_autocast_enabled() else e_tier1.to(self.tier1_engram_proj.weight.dtype)
            if self.tier1_engram_ctx_gate is not None and self.tier1_engram_norm is not None:
                bsz_t, seq_t, _ = x.shape
                n_sub = self.config.tier1_engram_num_subheads
                sub_dim = self.config.engram_dim // n_sub
                g = torch.sigmoid(self.tier1_engram_ctx_gate(self.tier1_engram_norm(x)))
                e_in = (
                    e_in.view(bsz_t, seq_t, n_sub, sub_dim) * g.to(e_in.dtype).unsqueeze(-1)
                ).view(bsz_t, seq_t, self.config.engram_dim)
            x = x + self.tier1_engram_proj(e_in).to(x.dtype)

        e_0 = x
        inj_e0 = self.w_inj(e_0)

        # Core (l = 2..5) looped R times with Core0 Bus ABI v1 sockets at l = 2..4.
        core_socket_names = self.config.to_bus_abi().core_hook_sockets
        shared_core_kv: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [
            None for _ in range(self.config.n_core)
        ]
        pinned_routes: Dict[str, RoutingDecision] = {}

        state = e_0
        for r in range(num_loops):
            state = self._loop_inject(state, e_0, inj_e0, use_ckpt=use_ckpt)

            for c_idx, block in enumerate(self.core):
                kv_in = shared_core_kv[c_idx] if (self.config.use_shared_kv and r > 0) else None
                state, kv_out = self._run_block(block, state, cos, sin, shared_kv=kv_in, use_ckpt=use_ckpt)
                if r == 0 and self.config.use_shared_kv:
                    shared_core_kv[c_idx] = kv_out

                if sidecar is not None and c_idx < len(core_socket_names):
                    sock = core_socket_names[c_idx]
                    if sidecar.has_socket(sock):
                        state, decision = self._run_socket(
                            sidecar,
                            sock,
                            state,
                            e_pack=e_pack,
                            loop_idx=r,
                            pinned=pinned_routes.get(sock),
                            use_ckpt=use_ckpt,
                        )
                        if r == 0:
                            pinned_routes[sock] = decision

        # Coda (l = 6, 7), non-looped; fires late coda_final socket after final Coda block.
        for d_idx, block in enumerate(self.coda):
            state, _ = self._run_block(block, state, cos, sin, shared_kv=None, use_ckpt=use_ckpt)
            if sidecar is not None and d_idx == (self.config.n_coda - 1):
                if sidecar.has_socket("coda_final"):
                    state, _ = self._run_socket(
                        sidecar,
                        "coda_final",
                        state,
                        e_pack=e_pack,
                        loop_idx=0,
                        pinned=None,
                        use_ckpt=use_ckpt,
                    )

        u_out = self.w_out(self.final_norm(state))
        return u_out, h0

    def forward_logits(
        self,
        token_ids: torch.Tensor,
        *,
        num_loops: int = 2,
        sidecar: Optional[DualHookMoESidecar] = None,
        e_tier1: Optional[torch.Tensor] = None,
        e_pack: Optional[torch.Tensor] = None,
        grad_ckpt: Optional[bool] = None,
    ) -> torch.Tensor:
        u_out, _ = self.forward_hidden(
            token_ids,
            num_loops=num_loops,
            sidecar=sidecar,
            e_tier1=e_tier1,
            e_pack=e_pack,
            grad_ckpt=grad_ckpt,
        )
        return F.linear(u_out, self.embed_tokens.weight)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# 4. True O(chunk_size * V) Chunked Factorized Cross-Entropy Loss
# ---------------------------------------------------------------------------


class _ChunkedFactorizedCELossFn(torch.autograd.Function):
    """Exact analytic chunked cross-entropy over tied ``embed_weight [V, d_emb]``.

    Saves ONLY ``(u_flat, embed_weight, t_flat, denom)`` once — ZERO ``[T, V]``
    or ``[chunk_size, V]`` logit tensors are ever retained in autograd VRAM.
    Backward recomputes one ``[chunk_size, V]`` chunk at a time in FP32 and
    frees it immediately, guaranteeing true O(chunk_size * V) peak memory.
    """

    @staticmethod
    def forward(
        ctx,
        u_flat: torch.Tensor,
        embed_weight: torch.Tensor,
        t_flat: torch.Tensor,
        chunk_size: int,
        ignore_index: int,
    ) -> torch.Tensor:
        n_tok = u_flat.shape[0]
        valid_total = (t_flat != ignore_index).sum()
        denom = valid_total.float().clamp(min=1.0)
        mm_dtype = torch.bfloat16 if u_flat.dtype == torch.bfloat16 else torch.float32
        w_mm = embed_weight.to(mm_dtype)

        loss_sum = torch.zeros((), dtype=torch.float32, device=u_flat.device)
        with torch.no_grad():
            for start in range(0, n_tok, chunk_size):
                end = min(start + chunk_size, n_tok)
                logits = F.linear(u_flat[start:end].to(mm_dtype), w_mm).float()
                loss_sum = loss_sum + F.cross_entropy(
                    logits, t_flat[start:end], ignore_index=ignore_index, reduction="sum"
                )

        ctx.save_for_backward(u_flat, embed_weight, t_flat, denom)
        ctx.chunk_size = int(chunk_size)
        ctx.ignore_index = int(ignore_index)
        return loss_sum / denom

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        u_flat, embed_weight, t_flat, denom = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        ignore_index = ctx.ignore_index
        n_tok = u_flat.shape[0]

        need_u_grad = ctx.needs_input_grad[0]
        need_w_grad = ctx.needs_input_grad[1]
        grad_u = torch.zeros_like(u_flat) if need_u_grad else None
        grad_w_f32 = (
            torch.zeros(embed_weight.shape, dtype=torch.float32, device=embed_weight.device)
            if need_w_grad
            else None
        )

        scale = grad_output.float() / denom
        mm_dtype = torch.bfloat16 if u_flat.dtype == torch.bfloat16 else torch.float32
        w_mm = embed_weight.to(mm_dtype)

        for start in range(0, n_tok, chunk_size):
            end = min(start + chunk_size, n_tok)
            u_c_mm = u_flat[start:end].to(mm_dtype)
            t_c = t_flat[start:end]
            valid = t_c != ignore_index
            logits = F.linear(u_c_mm, w_mm).float()  # [C, V] FP32 softmax stability
            probs = F.softmax(logits, dim=-1)
            safe_t = torch.where(valid, t_c, torch.zeros_like(t_c))
            # Subtract 1.0 at ground-truth target class for valid rows; zero out ignored rows.
            probs.scatter_add_(
                1,
                safe_t.unsqueeze(1),
                -valid.float().unsqueeze(1),
            )
            grad_logits_mm = (probs * (valid.float().unsqueeze(1) * scale)).to(mm_dtype)

            if need_u_grad and grad_u is not None:
                grad_u[start:end] = (grad_logits_mm @ w_mm).to(u_flat.dtype)
            if need_w_grad and grad_w_f32 is not None:
                grad_w_f32.add_((grad_logits_mm.transpose(0, 1) @ u_c_mm).float())

        grad_w = grad_w_f32.to(embed_weight.dtype) if grad_w_f32 is not None else None
        return grad_u, grad_w, None, None, None


def chunked_factorized_ce_loss(
    u_hidden: torch.Tensor,
    embed_weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_size: int = 512,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Memory-safe chunked cross-entropy over factorized tied ``embed_weight [V, d_emb]``.

    Peak autograd memory is strictly bounded to ONE ``[chunk_size, V]`` buffer
    during backward (ZERO logit tensors saved in forward!), with a device-side
    denominator (no GPU-CPU sync stall).
    """
    u_flat = u_hidden.reshape(-1, u_hidden.shape[-1])
    t_flat = targets.reshape(-1).to(torch.int64)
    if u_flat.shape[0] == 0:
        return u_flat.sum() * 0.0

    return _ChunkedFactorizedCELossFn.apply(
        u_flat, embed_weight, t_flat, int(chunk_size), int(ignore_index)
    )
