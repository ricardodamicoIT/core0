# SPDX-License-Identifier: Apache-2.0
"""Core0 Bus ABI v1 ReZero Dual-Hook MoE Sidecar.

Directly enforces Carbon P0-2, P0-5, P1-2 and Dual-Audit fixes from:
  - 08_UNIFIED_ENGRAM_KB_DESIGN.md (v3)
  - 09_CARBON_HIGH_TIERED_ENGRAM_REVIEW.md
  - 10_SIDECAR_ROADMAP_PLAN.md (v2)

Key invariants:
  1. Core0 Bus ABI v1 frozen socket contract: H = 2,304 (configurable for
     L0-Proxy H = 1,024), 64K uint16 vocab, 4 named hook sockets:
     3 Looped Core layers (core_l2, core_l3, core_l4) + 1 Late Coda Readout
     (coda_final), totaling 228.12M params / 28.31M active expert params
     (29.94M active total) on Core0-500M.
  2. Carbon P0-2 fixed initialization: strictly FIXED alpha = 1.0 + zero-init
     ONLY on output projections (expert w_down and Engram w_up_engram).
     Guarantees exact step-0 identity (max |y - x| == 0.0) while delivering
     non-zero gradients to w_down/w_up_engram on step 0 and non-zero gradients
     to w_down, w_up, w_gate, and router on step 1 (ZERO alpha=0 deadlock!).
  3. Carbon P0-5 zero dead compute: strictly 0% wing-dropout on frozen trunk.
  4. DeepSeek-V3 sigmoid routing affinity (non-zero router gradients for BOTH
     top_k=1 and top_k>=2!), loop-pinned expert selection across r = 2..R, and
     FP32 aux-loss-free load-balancing biases (preserved across .to(bfloat16),
     accumulated across grad-accum steps, DDP all-reduced, zero-mean centered).
  5. Single-sort MoE dispatch with FP32 expert output accumulation (zero
     16x torch.where GPU-CPU sync stalls!).
  6. Radiance-native symmetric 4-bit group QAT/STE cooldown toggle with
     explicit finiteness and FP16 scale-overflow checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

_FP16_MAX = 65_504.0


# ---------------------------------------------------------------------------
# 1. Radiance-Native Symmetric 4-Bit Group QAT/STE (Final 10-15% Cooldown)
# ---------------------------------------------------------------------------


def quantize_symmetric_int4_ste(
    weight: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """Symmetric group-wise INT4 ([-7, +7]) fake-quantization with STE backward.

    Matches Radiance .rad Q4 group quantization along the last dimension.
    Rejects non-finite weights or FP16 scale overflow explicitly so QAT can
    never silently produce ``0 * inf = NaN``.
    """
    if group_size <= 0:
        raise ValueError(f"group_size must be > 0, got {group_size}")

    orig_shape = weight.shape
    last_dim = orig_shape[-1]
    w_flat = weight.reshape(-1, last_dim)

    rem = last_dim % group_size
    if rem != 0:
        pad = group_size - rem
        w_padded = F.pad(w_flat, (0, pad))
    else:
        pad = 0
        w_padded = w_flat

    num_groups = w_padded.shape[-1] // group_size
    w_g = w_padded.view(-1, num_groups, group_size).float()

    max_abs = w_g.abs().amax(dim=-1, keepdim=True)
    if not bool(torch.isfinite(w_g).all()):
        raise ValueError("Non-finite (NaN/Inf) weight passed to quantize_symmetric_int4_ste")
    scales_f32 = max_abs / 7.0
    if max_abs.numel() > 0 and float(scales_f32.max().item()) > _FP16_MAX:
        raise ValueError(
            f"QAT INT4 FP16 scale overflow: max(|w|)/7 = {scales_f32.max().item():.2e} > {_FP16_MAX}"
        )

    scale = scales_f32.to(torch.float16).float()
    scale_safe = torch.where(scale > 0.0, scale, torch.ones_like(scale))
    q = torch.clamp(torch.round(w_g / scale_safe), -7.0, 7.0)
    w_q = torch.where(scale > 0.0, q * scale, torch.zeros_like(w_g))

    w_q_flat = w_q.view(-1, num_groups * group_size)
    if pad != 0:
        w_q_flat = w_q_flat[:, :last_dim]
    w_q_out = w_q_flat.view(orig_shape).to(weight.dtype)
    return weight + (w_q_out - weight).detach()


def _qat_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    qat_enabled: bool = False,
    group_size: int = 128,
) -> torch.Tensor:
    w = quantize_symmetric_int4_ste(weight, group_size=group_size) if qat_enabled else weight
    # Under torch.amp.autocast, F.linear casts cleanly; outside autocast ensure matching dtypes.
    if not torch.is_autocast_enabled() and x.dtype != w.dtype:
        x = x.to(w.dtype)
    return F.linear(x, w, bias)


class _RMSNorm(nn.Module):
    """AMP-safe RMSNorm (computes weight multiply in FP32 and casts once to x.dtype)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * rms * self.weight.float()).to(x.dtype)


# ---------------------------------------------------------------------------
# 2. Core0 Bus ABI v1 Contract & Sidecar Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Core0BusABI:
    """Frozen Core0 Bus ABI v1 socket specification."""

    abi_version: str = "core0_bus_abi_v1"
    hidden_size: int = 2_304
    vocab_size: int = 65_536
    engram_dim: int = 160
    core_hook_sockets: Tuple[str, ...] = ("core_l2", "core_l3", "core_l4")
    coda_hook_sockets: Tuple[str, ...] = ("coda_final",)

    @property
    def all_sockets(self) -> Tuple[str, ...]:
        return self.core_hook_sockets + self.coda_hook_sockets

    @classmethod
    def core0_500m(cls) -> "Core0BusABI":
        return cls(hidden_size=2_304, vocab_size=65_536, engram_dim=160)

    @classmethod
    def l0_proxy_213m(cls) -> "Core0BusABI":
        return cls(hidden_size=1_024, vocab_size=65_536, engram_dim=160)


@dataclass
class SidecarConfig:
    """Configuration for DualHookMoESidecar on Core0 Bus ABI v1."""

    abi: Core0BusABI = Core0BusABI.core0_500m()
    num_experts: int = 16
    top_k: int = 2
    d_ff: int = 512
    # Carbon P0-2 & P0-5 hard invariants:
    fixed_alpha: float = 1.0  # Strictly 1.0 (zero-init W_down / W_up_engram instead!)
    wing_dropout: float = 0.0  # Carbon P0-5: strictly 0% on frozen-trunk single-pack training
    # Carbon P1-2 loop-pinned routing + optional explicit loop-index bias:
    loop_pinned_routing: bool = True
    max_loops: int = 16
    use_loop_index_bias: bool = False
    # Optional per-head context collision-rejection gate g_t(h_t, e_t) (Carbon P0-3):
    use_engram_context_gate: bool = False
    engram_num_subheads: int = 20  # 5 orders x 4 heads = 20 x 8d
    # Radiance-native QAT cooldown (disabled by default for first 85-90% BF16 training):
    qat_enabled: bool = False
    qat_group_size: int = 128

    def __post_init__(self) -> None:
        if self.fixed_alpha != 1.0:
            raise ValueError(
                f"Carbon P0-2 / Core0 Bus ABI v1 violation: fixed_alpha must be 1.0, got {self.fixed_alpha}"
            )
        if self.wing_dropout != 0.0:
            raise ValueError(
                f"Carbon P0-5 violation: wing_dropout must be 0.0 on frozen trunk, got {self.wing_dropout}"
            )
        if not (1 <= self.top_k <= self.num_experts):
            raise ValueError(f"top_k={self.top_k} must be in [1, num_experts={self.num_experts}]")
        if self.d_ff <= 0:
            raise ValueError("d_ff must be > 0")
        if self.use_engram_context_gate and (self.abi.engram_dim % self.engram_num_subheads) != 0:
            raise ValueError(
                f"engram_dim ({self.abi.engram_dim}) must be divisible by engram_num_subheads ({self.engram_num_subheads})"
            )

    @classmethod
    def core0_500m(cls) -> "SidecarConfig":
        return cls(abi=Core0BusABI.core0_500m(), num_experts=16, top_k=2, d_ff=512)

    @classmethod
    def l0_proxy_213m(cls) -> "SidecarConfig":
        return cls(abi=Core0BusABI.l0_proxy_213m(), num_experts=16, top_k=2, d_ff=256)


@dataclass
class RoutingDecision:
    """Cached Loop-1 MoE expert selection reused across loops r = 2..R."""

    expert_indices: torch.Tensor  # [B, S, top_k] int64
    expert_weights: torch.Tensor  # [B, S, top_k] float (current loop weights)


# ---------------------------------------------------------------------------
# 3. Single ReZero MoE + Engram Reader Socket Layer
# ---------------------------------------------------------------------------


class ReZeroMoELayer(nn.Module):
    """Single ReZero Dual-Hook MoE Sidecar layer."""

    def __init__(self, config: SidecarConfig, is_looped: bool = True) -> None:
        super().__init__()
        self.config = config
        self.is_looped = is_looped
        h = config.abi.hidden_size
        e_dim = config.abi.engram_dim
        n_exp = config.num_experts
        d_ff = config.d_ff

        self.hidden_size = h
        self.engram_dim = e_dim
        self.num_experts = n_exp
        self.top_k = config.top_k
        self.d_ff = d_ff
        self.qat_enabled = config.qat_enabled
        self.qat_group_size = config.qat_group_size

        self.register_buffer("alpha", torch.tensor(float(config.fixed_alpha), dtype=torch.float32))

        self.norm = _RMSNorm(h)
        self.router = nn.Linear(h, n_exp, bias=False)
        # Strictly FP32 bias + int64 accumulated token counts (immune to .to(bfloat16)!).
        self.register_buffer("expert_bias", torch.zeros(n_exp, dtype=torch.float32))
        self.register_buffer("last_expert_load", torch.zeros(n_exp, dtype=torch.int64))

        if is_looped and config.use_loop_index_bias:
            self.loop_router_bias: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros(config.max_loops, n_exp)
            )
        else:
            self.register_parameter("loop_router_bias", None)

        self.w_gate = nn.Parameter(torch.empty(n_exp, d_ff, h))
        self.w_up = nn.Parameter(torch.empty(n_exp, d_ff, h))
        self.w_down = nn.Parameter(torch.zeros(n_exp, h, d_ff))
        self.w_up_engram = nn.Parameter(torch.zeros(h, e_dim))

        if config.use_engram_context_gate:
            self.engram_ctx_gate: Optional[nn.Linear] = nn.Linear(
                h, config.engram_num_subheads, bias=True
            )
        else:
            self.register_module("engram_ctx_gate", None)

        self.reset_parameters()

    def _apply(self, fn, recurse: bool = True):
        # Keep alpha & expert_bias strictly FP32 and last_expert_load strictly int64
        # even when caller invokes sidecar.to(dtype=torch.bfloat16)!
        res = super()._apply(fn, recurse=recurse)
        if self.alpha.dtype != torch.float32:
            self._buffers["alpha"] = self.alpha.to(dtype=torch.float32)
        if self.expert_bias.dtype != torch.float32:
            self._buffers["expert_bias"] = self.expert_bias.to(dtype=torch.float32)
        if self.last_expert_load.dtype != torch.int64:
            self._buffers["last_expert_load"] = self.last_expert_load.to(dtype=torch.int64)
        return res

    @torch.no_grad()
    def reset_parameters(self) -> None:
        self.norm.weight.fill_(1.0)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_gate, mean=0.0, std=0.02)
        nn.init.normal_(self.w_up, mean=0.0, std=0.02)
        # Carbon P0-2: ONLY output projections are zero-initialized.
        self.w_down.zero_()
        self.w_up_engram.zero_()
        self.expert_bias.zero_()
        self.last_expert_load.zero_()
        if self.loop_router_bias is not None:
            self.loop_router_bias.zero_()
        if self.engram_ctx_gate is not None:
            nn.init.normal_(self.engram_ctx_gate.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.engram_ctx_gate.bias)

    def enable_qat_ste(self, group_size: int = 128) -> None:
        self.qat_enabled = True
        self.qat_group_size = int(group_size)

    def disable_qat_ste(self) -> None:
        self.qat_enabled = False

    def _affinity_weights(self, selected_logits: torch.Tensor) -> torch.Tensor:
        """DeepSeek-V3 sigmoid affinity weights (differentiable for BOTH top_k=1 & top_k>=2!)."""
        aff = torch.sigmoid(selected_logits)
        if self.top_k == 1:
            # Avoid 1-element renormalization (which would produce constant 1.0 & zero grad!).
            return aff
        return aff / aff.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    def _compute_routing(
        self,
        x_norm: torch.Tensor,
        loop_idx: int,
        pinned: Optional[RoutingDecision],
    ) -> Tuple[torch.Tensor, torch.Tensor, RoutingDecision]:
        """Compute or reuse loop-pinned top-k routing with aux-loss-free bias."""
        if loop_idx < 0:
            raise ValueError(f"loop_idx must be >= 0, got {loop_idx}")
        if self.loop_router_bias is not None and loop_idx >= self.loop_router_bias.shape[0]:
            raise ValueError(
                f"loop_idx={loop_idx} exceeds max_loops={self.loop_router_bias.shape[0]}"
            )

        logits = self.router(x_norm).float()  # [B, S, E]
        if self.loop_router_bias is not None:
            logits = logits + self.loop_router_bias[loop_idx].float().view(1, 1, -1)

        if self.is_looped and self.config.loop_pinned_routing and pinned is not None and loop_idx > 0:
            expected_shape = (x_norm.shape[0], x_norm.shape[1], self.top_k)
            if pinned.expert_indices.shape != expected_shape:
                raise ValueError(
                    f"pinned.expert_indices shape {tuple(pinned.expert_indices.shape)} != expected {expected_shape}"
                )
            topk_idx = pinned.expert_indices
            selected_logits = torch.gather(logits, dim=-1, index=topk_idx)
            topk_weights = self._affinity_weights(selected_logits)
            decision = RoutingDecision(
                expert_indices=topk_idx.detach(),
                expert_weights=topk_weights.detach(),
            )
            return topk_idx, topk_weights, decision

        # DeepSeek-V3 aux-loss-free selection: expert_bias affects top-k selection ONLY;
        # gating weights use unbiased logits!
        selection_scores = logits + self.expert_bias.float().view(1, 1, -1)
        _, topk_idx = torch.topk(selection_scores, k=self.top_k, dim=-1)
        selected_logits = torch.gather(logits, dim=-1, index=topk_idx)
        topk_weights = self._affinity_weights(selected_logits)

        if self.training:
            with torch.no_grad():
                flat_idx = topk_idx.reshape(-1)
                counts = torch.bincount(flat_idx, minlength=self.num_experts).to(torch.int64)
                # Accumulate across gradient-accumulation microbatches; cleared in update_load_balance_bias().
                self.last_expert_load.add_(counts)

        decision = RoutingDecision(
            expert_indices=topk_idx.detach(),
            expert_weights=topk_weights.detach(),
        )
        return topk_idx, topk_weights, decision

    @torch.no_grad()
    def update_load_balance_bias(
        self,
        gamma: float = 1e-3,
        *,
        sync_ddp: bool = True,
        process_group: Optional[object] = None,
    ) -> None:
        """DeepSeek-V3 aux-loss-free dynamic FP32 router bias update (DDP-synced & zero-centered)."""
        load = self.last_expert_load.clone()
        self.last_expert_load.zero_()

        if sync_ddp and dist.is_available() and dist.is_initialized():
            if dist.get_world_size(process_group) > 1:
                dist.all_reduce(load, op=dist.ReduceOp.SUM, group=process_group)

        load_f32 = load.float()
        total = load_f32.sum()
        if bool((total <= 0.0).item()):
            return
        avg_load = total / float(self.num_experts)
        err = avg_load - load_f32
        self.expert_bias.add_(torch.sign(err) * float(gamma))
        # Zero-mean center prevents unbounded drift over long training runs.
        self.expert_bias.sub_(self.expert_bias.mean())

    def forward(
        self,
        h: torch.Tensor,
        e_pack: Optional[torch.Tensor] = None,
        *,
        loop_idx: int = 0,
        pinned_routing: Optional[RoutingDecision] = None,
    ) -> Tuple[torch.Tensor, RoutingDecision]:
        """Compute additive ReZero MoE + Engram delta for hidden state ``h [B, S, H]``.

        Uses a single-sort grouped dispatch (eliminating 16x per-expert
        ``torch.where`` sync stalls) and accumulates expert outputs in FP32.
        """
        bsz, seq_len, hidden = h.shape
        x_norm = self.norm(h)
        topk_idx, topk_weights, decision = self._compute_routing(
            x_norm, loop_idx=loop_idx, pinned=pinned_routing
        )

        flat_x = x_norm.reshape(-1, hidden)  # [T, H]
        num_toks = flat_x.shape[0]

        # Single sort + single bincount dispatch across all E experts.
        flat_exp = topk_idx.reshape(-1)  # [T * K]
        flat_w = topk_weights.reshape(-1)  # [T * K], FP32
        flat_tok = (
            torch.arange(num_toks, dtype=torch.int64, device=h.device)
            .unsqueeze(1)
            .expand(num_toks, self.top_k)
            .reshape(-1)
        )

        order = torch.argsort(flat_exp)
        sorted_exp = flat_exp[order]
        sorted_tok = flat_tok[order]
        sorted_w = flat_w[order]

        exp_counts = torch.bincount(sorted_exp, minlength=self.num_experts).tolist()

        # Accumulate expert contributions in FP32 for numerical stability under BF16.
        moe_out_f32 = torch.zeros((num_toks, hidden), dtype=torch.float32, device=h.device)
        offset = 0
        for exp_id, cnt in enumerate(exp_counts):
            if cnt == 0:
                continue
            tok_slice = sorted_tok[offset : offset + cnt]
            w_slice = sorted_w[offset : offset + cnt].unsqueeze(-1)
            offset += cnt

            x_e = flat_x[tok_slice]
            gate = _qat_linear(
                x_e,
                self.w_gate[exp_id],
                qat_enabled=self.qat_enabled,
                group_size=self.qat_group_size,
            )
            up = _qat_linear(
                x_e,
                self.w_up[exp_id],
                qat_enabled=self.qat_enabled,
                group_size=self.qat_group_size,
            )
            mid = F.silu(gate) * up
            down = _qat_linear(
                mid,
                self.w_down[exp_id],
                qat_enabled=self.qat_enabled,
                group_size=self.qat_group_size,
            )
            moe_out_f32.index_add_(0, tok_slice, down.float() * w_slice)

        delta_f32 = moe_out_f32.view(bsz, seq_len, hidden)

        if e_pack is not None:
            e_in = e_pack
            if self.engram_ctx_gate is not None:
                # Per-head context collision-rejection gate g_t(h_t) over 20 x 8d subheads.
                g = torch.sigmoid(self.engram_ctx_gate(x_norm))  # [B, S, 20]
                sub_dim = self.engram_dim // self.config.engram_num_subheads
                e_in = (e_in.view(bsz, seq_len, self.config.engram_num_subheads, sub_dim) * g.unsqueeze(-1)).view(
                    bsz, seq_len, self.engram_dim
                )
            # Keep w_up_engram unquantized when engram_dim % group_size != 0?
            # Or use group_size=min(qat_group_size, engram_dim) / 32 for 160d exact tiling.
            eng_gs = self.qat_group_size if (self.engram_dim % self.qat_group_size == 0) else 32
            engram_delta = _qat_linear(
                e_in,
                self.w_up_engram,
                qat_enabled=self.qat_enabled,
                group_size=eng_gs,
            )
            delta_f32 = delta_f32 + engram_delta.float()

        delta = (delta_f32 * self.alpha.float()).to(h.dtype)
        return delta, decision


# ---------------------------------------------------------------------------
# 4. DualHookMoESidecar (3 Looped Core + 1 Late Coda Socket Bundle)
# ---------------------------------------------------------------------------


class DualHookMoESidecar(nn.Module):
    """Complete Core0 Bus ABI v1 Domain MoE Sidecar (3 Core + 1 Late Coda)."""

    def __init__(self, config: SidecarConfig) -> None:
        super().__init__()
        self.config = config
        self.abi = config.abi

        layers: Dict[str, ReZeroMoELayer] = {}
        for sock in self.abi.core_hook_sockets:
            layers[sock] = ReZeroMoELayer(config, is_looped=True)
        for sock in self.abi.coda_hook_sockets:
            layers[sock] = ReZeroMoELayer(config, is_looped=False)
        self.sockets = nn.ModuleDict(layers)

    def has_socket(self, socket_name: str) -> bool:
        return socket_name in self.sockets

    def forward_socket(
        self,
        socket_name: str,
        h: torch.Tensor,
        e_pack: Optional[torch.Tensor] = None,
        *,
        loop_idx: int = 0,
        pinned_routing: Optional[RoutingDecision] = None,
    ) -> Tuple[torch.Tensor, RoutingDecision]:
        if socket_name not in self.sockets:
            raise KeyError(
                f"Unknown socket '{socket_name}'; valid Core0 Bus ABI v1 sockets: {self.abi.all_sockets}"
            )
        layer: ReZeroMoELayer = self.sockets[socket_name]  # type: ignore[assignment]
        delta, decision = layer(
            h, e_pack=e_pack, loop_idx=loop_idx, pinned_routing=pinned_routing
        )
        return h + delta, decision

    def compute_socket_delta(
        self,
        socket_name: str,
        h: torch.Tensor,
        e_pack: Optional[torch.Tensor] = None,
        *,
        loop_idx: int = 0,
        pinned_routing: Optional[RoutingDecision] = None,
    ) -> Tuple[torch.Tensor, RoutingDecision]:
        if socket_name not in self.sockets:
            raise KeyError(
                f"Unknown socket '{socket_name}'; valid Core0 Bus ABI v1 sockets: {self.abi.all_sockets}"
            )
        layer: ReZeroMoELayer = self.sockets[socket_name]  # type: ignore[assignment]
        return layer(h, e_pack=e_pack, loop_idx=loop_idx, pinned_routing=pinned_routing)

    def enable_qat_ste(self, group_size: int = 128) -> None:
        self.config.qat_enabled = True
        self.config.qat_group_size = int(group_size)
        for layer in self.sockets.values():
            layer.enable_qat_ste(group_size=group_size)  # type: ignore[operator]

    def disable_qat_ste(self) -> None:
        self.config.qat_enabled = False
        for layer in self.sockets.values():
            layer.disable_qat_ste()  # type: ignore[operator]

    @torch.no_grad()
    def update_load_balance_biases(
        self,
        gamma: float = 1e-3,
        *,
        sync_ddp: bool = True,
        process_group: Optional[object] = None,
    ) -> None:
        for layer in self.sockets.values():
            layer.update_load_balance_bias(
                gamma=gamma, sync_ddp=sync_ddp, process_group=process_group
            )  # type: ignore[operator]

    def parameter_summary(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        per_layer_expert = 3 * self.abi.hidden_size * self.config.d_ff
        active_experts = len(self.sockets) * self.config.top_k * per_layer_expert
        non_expert = total - len(self.sockets) * self.config.num_experts * per_layer_expert
        return {
            "total_params": total,
            "active_expert_params": active_experts,
            "active_total_params": active_experts + non_expert,
            "num_sockets": len(self.sockets),
        }
