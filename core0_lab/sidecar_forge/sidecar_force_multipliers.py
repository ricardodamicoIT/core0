# SPDX-License-Identifier: Apache-2.0
"""Pre-Phase-2 Force-Multiplier Library for Modular Sidecars (Track 2).

100% open-source (Apache-2.0), strictly opt-in primitives implementing the
Track-2 Sidecar Mini-Tournament from ``core0_lab/18_FORCE_MULTIPLIER_TOURNAMENT_PLAN.md``:

  - ``S0`` (``Core0ZeroInitSidecar``): Strong zero-init control (exact ``p_theta == p_0``
    at step 0 while keeping inner layers non-zero for step-1 gradients).
  - ``SA`` (``Core0FourBlockGraft`` / S2): Clones Core 0's 4 core blocks into a
    228M-class dense sidecar in the native 2,304d Bus ABI v1 basis with small
    orthogonal ``W_bus_out`` (sigma = 1e-3 / sqrt(H)) and ``alpha_bus = 1e-2``
    (asserts step-0 drift < 0.0005 nats while delivering full-rank step-1 grads!).
  - ``SB`` (``LowReplayAnchorSilence`` / S5): Pre-cached Tap zero-delta ``||Delta h||^2 / H``
    + Contextual Relevance Gate ``g_t = hard_sigmoid(w_g^T h_tap0 + b_g)`` +
    chunked full-vocab cancellation-free ``KL(p_0 || p_theta)`` (Barron et al.,
    ``arXiv:2610.31642v3``, Eq. 9; zero-``one_hot``) + dual-updated drift controller
    targeting <= 0.005 nats worst-suite off-domain drift at 4%-5% replay +
    post-hoc scalar gain ``alpha`` calibration.
  - ``SC`` (``AnalyticalTier2PreSeeder`` / S4): 0-grad Analytical James-Stein
    shrunk residual projection pre-seeding of ``Tier2CartridgeEngram`` before
    Step 1 + counterfactual evaluation (Correct / Null / Shuffled triplets).
  - ``SD`` (``SafeCausalResidualFocus`` / S1): Offline ``(L_0, H_0)`` Causal-Span
    Residual Focus (strictly F_{<t}-measurable W_ctx -> ZERO Bayes tilt!) +
    bounded ZPD w_tok in [0.65, 1.30] + complement idle-delta penalty
    ``(1 - W_ctx) ||Delta h||^2 / H`` computed strictly AFTER ``SC``, enforcing
    exact deployment ``BusRMSClamp`` in training + easy-token calibration guard.
  - ``estimate_sidecar_vram_budget``: Explicit 228M vs 1.5B optimizer-state VRAM
    estimator detecting the 24-27 GB AdamW trap on 24 GB 3090 / 32 GB R9700!
  - ``evaluate_sidecar_pair_worst_suite_drift``: Full-vocab solo + 2-sidecar pair
    worst-suite off-domain drift and BusRMSClamp saturation verifier.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core0_lab.pack_forge.rezero_moe_sidecar import Core0BusABI, RoutingDecision
from core0_lab.pack_forge.trunk_backbone import (
    Core0LoopedTrunk,
    RMSNorm,
    TransformerBlock,
    chunked_factorized_ce_loss,
)
from core0_lab.rdna4_speedup.phase0_lossless import vectorized_bos_sys_mask_tensor
from core0_lab.sidecar_forge.sidecar_arch import (
    CORE0_SOCKET_ORDER,
    DEFAULT_GRADUATED_CLAMPS,
    StrangerSDKConfig,
    StrangerSDKRegularizer,
    Tier2CartridgeEngram,
    _sidecar_eod_context,
    forward_frozen_trunk_with_sidecar,
    get_sidecar_preset,
)
from core0_lab.tandem_wsd.bus_v31 import GlobalEnergyConservingBusMixer, bus_rms_clamp


# ---------------------------------------------------------------------------
# 1. Contextual Relevance Gate (<0.02M params, shared by SA/SB)
# ---------------------------------------------------------------------------


class ContextualRelevanceGate(nn.Module):
    """Lightweight ``g_t = hard_sigmoid(w_g^T RMSNorm(h_tap) + b_g)`` gate (<0.02M params)."""

    def __init__(self, hidden_size: int, *, init_bias: float = 0.0) -> None:
        super().__init__()
        self.norm = RMSNorm(hidden_size)
        self.proj = nn.Linear(hidden_size, 1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, float(init_bias))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Return per-token relevance gate ``g_t in [0, 1]`` of shape ``[B, S, 1]``."""
        x = self.norm(h)
        logits = self.proj(x.to(self.proj.weight.dtype))
        return F.hardsigmoid(logits).to(h.dtype)


# ---------------------------------------------------------------------------
# 2. SA: Core0 4-Block Orthogonal Graft (228M-Class Dense Sidecar) & S0 Control
# ---------------------------------------------------------------------------


class _GraftedDenseSocketBlock(nn.Module):
    """Single grafted Core-0 transformer block + small orthogonal ``W_bus_out`` & ``alpha_bus``."""

    def __init__(
        self,
        block: TransformerBlock,
        hidden_size: int,
        *,
        alpha_bus: float = 1e-2,
        zero_init_out: bool = False,
        seed: int = 2026,
    ) -> None:
        super().__init__()
        self.block = block
        self.hidden_size = int(hidden_size)
        self.out_norm = RMSNorm(self.hidden_size)
        self.w_bus_out = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.alpha_bus = nn.Parameter(torch.tensor(float(alpha_bus), dtype=torch.float32))
        self.reset_bus_out(zero_init=zero_init_out, seed=seed)

    @torch.no_grad()
    def reset_bus_out(self, *, zero_init: bool = False, seed: int = 2026) -> None:
        if zero_init:
            self.w_bus_out.weight.zero_()
        else:
            # Small orthogonal W_bus_out with entry std ~ 1e-3 / sqrt(H)
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            w = torch.empty_like(self.w_bus_out.weight, device="cpu", dtype=torch.float32)
            nn.init.orthogonal_(w, gain=1.0, generator=gen)
            # Orthonormal matrix has entry RMS = 1/sqrt(H); scale by 1e-3 -> RMS = 1e-3/sqrt(H)!
            w.mul_(1e-3)
            self.w_bus_out.weight.copy_(w.to(device=self.w_bus_out.weight.device, dtype=self.w_bus_out.weight.dtype))

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # Run grafted Core-0 transformer block in native 2,304d basis, then project residual delta
        h_blk, _ = self.block(h, cos, sin, shared_kv=None)
        delta_raw = self.w_bus_out(self.out_norm(h_blk - h))
        return delta_raw * self.alpha_bus.to(delta_raw.dtype)


class Core0FourBlockGraft(nn.Module):
    """Arm SA (S2): Clones Core 0's 4 core blocks into a 228M-class Bus ABI v1 sidecar.

    Architecture (4 x 54.26M core blocks = 217.0M + 4 x W_bus_out ~ 21.2M => ~228-238M):
      - Clones ``trunk.core[0..3]`` directly so all 4 blocks already live natively
        in Core 0's ``H = 2,304`` RoPE + Bus ABI v1 subspace (zero burn-in waste!).
      - Maps the 4 grafted blocks to the 4 canonical Bus ABI v1 sockets
        (``core_l2``, ``core_l3``, ``core_l4``, ``coda_final``).
      - Initializes ``W_bus_out`` with small orthogonal weights (``1e-3 / sqrt(H)``)
        and ``alpha_bus = 1e-2`` (NOT exact 0.0 -> step-0 drift < 0.0005 nats AND
        full-rank step-1 gradients to all 4 grafted blocks!).
      - Optional ``ContextualRelevanceGate`` (Arm SB) multiplies every socket delta
        by ``g_t in [0, 1]``.
    """

    def __init__(
        self,
        trunk: Core0LoopedTrunk,
        *,
        alpha_bus: float = 1e-2,
        zero_init_out: bool = False,
        enable_relevance_gate: bool = False,
        seed: int = 2026,
    ) -> None:
        super().__init__()
        self.abi: Core0BusABI = trunk.config.to_bus_abi()
        self.hidden_size = int(trunk.config.hidden_size)
        self.head_dim = int(trunk.config.head_dim)
        self.alpha_bus_init = float(alpha_bus)
        self.zero_init_out = bool(zero_init_out)
        self.socket_names: Tuple[str, ...] = tuple(self.abi.all_sockets)

        self.rope = copy.deepcopy(trunk.rope)
        self.sockets = nn.ModuleDict()
        n_core = len(trunk.core)
        for s_idx, s_name in enumerate(self.socket_names):
            src_block = copy.deepcopy(trunk.core[s_idx % n_core])
            for p in src_block.parameters():
                p.requires_grad = True
            self.sockets[s_name] = _GraftedDenseSocketBlock(
                src_block,
                self.hidden_size,
                alpha_bus=(1.0 if zero_init_out else alpha_bus),
                zero_init_out=zero_init_out,
                seed=int(seed) + s_idx * 97,
            )

        self.relevance_gate: Optional[ContextualRelevanceGate] = (
            ContextualRelevanceGate(self.hidden_size, init_bias=0.0)
            if enable_relevance_gate
            else None
        )
        # Compatibility shim for forward_frozen_trunk_with_sidecar check
        self.config = type("_GraftCompatCfg", (), {"use_engram_context_gate": False})()
        self._last_gate_values: Optional[torch.Tensor] = None

    @classmethod
    def create_zero_init_control(
        cls,
        trunk: Core0LoopedTrunk,
        *,
        enable_relevance_gate: bool = False,
        seed: int = 2026,
    ) -> "Core0FourBlockGraft":
        """Create Arm S0 strong control (random-init blocks + exact zero-init final projection)."""
        inst = cls(
            trunk,
            alpha_bus=1.0,
            zero_init_out=True,
            enable_relevance_gate=enable_relevance_gate,
            seed=seed,
        )
        # Re-initialize internal block weights randomly (non-zero!) while keeping w_bus_out == 0
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 55_001)
        with torch.no_grad():
            for s_name in inst.socket_names:
                blk = inst.sockets[s_name].block
                for m in blk.modules():
                    if isinstance(m, nn.Linear):
                        w = torch.empty(m.weight.shape, dtype=torch.float32).normal_(0.0, 0.02, generator=gen)
                        m.weight.copy_(w.to(device=m.weight.device, dtype=m.weight.dtype))
                    elif isinstance(m, RMSNorm):
                        m.weight.fill_(1.0)
                inst.sockets[s_name].w_bus_out.weight.zero_()
        return inst

    def has_socket(self, socket_name: str) -> bool:
        return socket_name in self.sockets

    def compute_socket_delta(
        self,
        socket_name: str,
        h: torch.Tensor,
        e_pack: Optional[torch.Tensor] = None,
        *,
        loop_idx: int = 0,
        pinned_routing: Optional[RoutingDecision] = None,
    ) -> Tuple[torch.Tensor, Optional[RoutingDecision]]:
        _ = (e_pack, loop_idx, pinned_routing)
        seq_len = int(h.shape[1])
        cos, sin = self.rope(seq_len, device=h.device, dtype=h.dtype)
        delta = self.sockets[socket_name](h, cos, sin)
        if self.relevance_gate is not None:
            g = self.relevance_gate(h)
            self._last_gate_values = g
            delta = delta * g
        return delta, None

    def forward_socket(
        self,
        socket_name: str,
        h: torch.Tensor,
        e_pack: Optional[torch.Tensor] = None,
        *,
        loop_idx: int = 0,
        pinned_routing: Optional[RoutingDecision] = None,
    ) -> Tuple[torch.Tensor, Optional[RoutingDecision]]:
        delta, dec = self.compute_socket_delta(
            socket_name, h, e_pack=e_pack, loop_idx=loop_idx, pinned_routing=pinned_routing
        )
        return h + delta, dec

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


@torch.no_grad()
def verify_graft_step0_drift(
    trunk: Core0LoopedTrunk,
    graft_sidecar: Core0FourBlockGraft,
    probe_tokens: torch.Tensor,
    probe_targets: torch.Tensor,
    *,
    max_drift_nats: float = 0.0005,
    chunk_ce_size: int = 256,
    num_loops: int = 2,
) -> Dict[str, Any]:
    """Assert SA step-0 NLL drift is ``< 0.0005`` nats vs frozen base trunk (S0)."""
    prev_t = trunk.training
    prev_s = graft_sidecar.training
    trunk.eval()
    graft_sidecar.eval()
    try:
        out_base = forward_frozen_trunk_with_sidecar(
            trunk, probe_tokens, sidecar=None, num_loops=num_loops
        )
        out_graft = forward_frozen_trunk_with_sidecar(
            trunk, probe_tokens, sidecar=graft_sidecar, num_loops=num_loops
        )
        nll_base = float(
            chunked_factorized_ce_loss(
                out_base["u_out"], trunk.embed_tokens.weight, probe_targets, chunk_size=chunk_ce_size
            ).item()
        )
        nll_graft = float(
            chunked_factorized_ce_loss(
                out_graft["u_out"], trunk.embed_tokens.weight, probe_targets, chunk_size=chunk_ce_size
            ).item()
        )
        drift = abs(nll_graft - nll_base)
        return {
            "nll_base": round(nll_base, 6),
            "nll_graft": round(nll_graft, 6),
            "abs_step0_drift_nats": round(drift, 6),
            "passed": bool(drift < float(max_drift_nats)),
        }
    finally:
        trunk.train(prev_t)
        graft_sidecar.train(prev_s)


# ---------------------------------------------------------------------------
# 3. SB: Low-Replay Anchor Silence (4%-5% Replay, Cached Tap ||Delta h||^2,
#    Full-Vocab Chunked KL(p_0 || p_theta), Dual Penalty, Post-Hoc Alpha)
# ---------------------------------------------------------------------------


def cancellation_free_log_softmax(z: torch.Tensor) -> torch.Tensor:
    """Zero-``one_hot`` cancellation-free log-softmax (Barron et al., ``arXiv:2610.31642v3``).

    Computes ``log_q = (z - z_max) - log1p(sum_{j != i_max} exp(z_j - z_max))``
    in FP32 (or FP64 if ``z`` is FP64) via index scatter without allocating a
    ``[C, V]`` ``one_hot`` tensor, eliminating Softmax Collapse at large margins.
    """
    work_dtype = torch.float64 if z.dtype == torch.float64 else torch.float32
    z_f = z.to(work_dtype)
    if z_f.numel() == 0:
        return z_f
    i_max = z_f.argmax(dim=-1, keepdim=True)
    z_max = z_f.gather(-1, i_max)
    use_inplace = not (torch.is_grad_enabled() and z_f.requires_grad)
    shifted = z_f - z_max
    if use_inplace:
        shifted.scatter_(-1, i_max, 0.0)
        exp_others = torch.exp(shifted)
        exp_others.scatter_(-1, i_max, 0.0)
    else:
        shifted = shifted.scatter(-1, i_max, 0.0)
        exp_others = torch.exp(shifted).scatter(-1, i_max, 0.0)
    s = exp_others.sum(dim=-1, keepdim=True)
    return shifted - torch.log1p(s)


def _expm1_minus_x(d: torch.Tensor) -> torch.Tensor:
    """Cancellation-free non-negative ``exp(d) - 1 - d >= 0`` across all finite ``d``."""
    thresh = 1e-2 if d.dtype == torch.float64 else 0.25
    small = d.abs() < thresh
    d_s = torch.where(small, d, torch.zeros_like(d))
    taylor = (d_s * d_s) * (
        0.5
        + d_s
        * (
            (1.0 / 6.0)
            + d_s
            * (
                (1.0 / 24.0)
                + d_s * ((1.0 / 120.0) + d_s * ((1.0 / 720.0) + d_s * (1.0 / 5040.0)))
            )
        )
    )
    direct = (torch.expm1(d) - d).clamp_min(0.0)
    return torch.where(small, taylor, direct)


class _CancellationFreeKLDivFn(torch.autograd.Function):
    """Autograd kernel for Barron et al. (``arXiv:2610.31642v3``, Eq. 9) cancellation-free KL.

    Forward returns exact per-row ``KL(p_teacher || p_student)`` in FP32 (or FP64);
    backward returns the exact zero-sum gradient ``g = ∂KL/∂z_student`` while saving
    only ``g`` (no ``one_hot``, no intermediate logit/probability graph retention).
    """

    @staticmethod
    def forward(
        ctx: Any,
        z_student: torch.Tensor,
        z_teacher: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = z_student.dtype
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        ctx.orig_dtype = orig_dtype
        if z_student.numel() == 0:
            if ctx.needs_input_grad[0]:
                ctx.save_for_backward(torch.empty_like(z_student, dtype=work_dtype))
            return torch.zeros(z_student.shape[:-1], dtype=work_dtype, device=z_student.device)

        with torch.no_grad():
            z_s = z_student.detach().to(work_dtype)
            z_t = z_teacher.detach().to(work_dtype)

            log_q = cancellation_free_log_softmax(z_s)
            log_p = cancellation_free_log_softmax(z_t)
            q = torch.exp(log_q)
            p = torch.exp(log_p)

            delta = z_s - z_t
            d = delta - (p * delta).sum(dim=-1, keepdim=True)

            # Overflow-safe log(sum_j p_j exp(d_j)):
            # For d_max <= 80.0 (mathematically incapable of overflowing FP32 since
            # sum_j p_j = 1 and exp(80) << FLT_MAX), sum_j p_j (expm1(d_j) - d_j) >= 0
            # eliminates first-order linear cancellation of sum(p * d) in both forward KL
            # and s_log_ratio. Extreme rows (d_max > 80.0) fall back to exact log_q - log_p
            # with zero device-host synchronization.
            d_max = d.amax(dim=-1, keepdim=True)
            use_small = d_max <= 80.0
            d_safe = d.clamp(max=80.0)
            sum_p_quad = (p * _expm1_minus_x(d_safe)).sum(dim=-1, keepdim=True).clamp_min(0.0)
            log_z_ratio_small = torch.log1p(sum_p_quad)

            kl_small = log_z_ratio_small.squeeze(-1)
            kl_large = (
                torch.where(p > 0.0, p * (log_p - log_q), torch.zeros_like(p))
                .sum(dim=-1)
                .clamp_min(0.0)
            )
            kl_fwd = torch.where(use_small.squeeze(-1), kl_small, kl_large)

            if ctx.needs_input_grad[0]:
                s_small = d - log_z_ratio_small
                s_large = log_q - log_p
                s_log_ratio = torch.where(use_small, s_small, s_large)

                # Clamp s inside expm1 so unselected branch never evaluates expm1(large).
                s_clamped = s_log_ratio.clamp(-1.0, 1.0)
                u = torch.where(s_log_ratio.abs() < 1.0, p * torch.expm1(s_clamped), q - p)
                g = u - q * u.sum(dim=-1, keepdim=True)
                ctx.save_for_backward(g)

        return kl_fwd

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> Tuple[Optional[torch.Tensor], None]:
        if not ctx.needs_input_grad[0]:
            return None, None
        (g,) = ctx.saved_tensors
        grad_z_s = grad_output.to(g.dtype).unsqueeze(-1) * g
        return grad_z_s.to(ctx.orig_dtype), None


def cancellation_free_kl_div(
    z_student: torch.Tensor,
    z_teacher: torch.Tensor,
    *,
    reduction: str = "none",
) -> torch.Tensor:
    """Cancellation-free forward ``KL(p_teacher || p_student)`` (Barron et al., ``arXiv:2610.31642v3``, Eq. 9).

    Eliminates both Softmax Collapse (via zero-``one_hot`` ``cancellation_free_log_softmax``)
    and ``q - p`` gradient / forward-KL catastrophic cancellation near ``z_student == z_teacher``,
    while guarding against FP32 ``expm1`` overflow at extreme logit divergences (``d > 80``).

    Args:
        z_student: Student logits of shape ``[..., V]`` (differentiable).
        z_teacher: Teacher/base logits of shape ``[..., V]`` (treated as constant target).
        reduction: ``"none"`` (returns ``[...]``), ``"mean"``, or ``"sum"``.
    """
    if z_student.shape != z_teacher.shape:
        raise ValueError(
            f"z_student and z_teacher must have identical shapes, got {tuple(z_student.shape)} vs {tuple(z_teacher.shape)}"
        )
    kl = _CancellationFreeKLDivFn.apply(z_student, z_teacher)
    if reduction == "none":
        return kl
    if reduction == "mean":
        return kl.mean()
    if reduction == "sum":
        return kl.sum()
    raise ValueError(f"Unsupported reduction {reduction!r}; expected 'none', 'mean', or 'sum'")


def chunked_full_vocab_kl_loss(
    u_student: torch.Tensor,
    u_base: torch.Tensor,
    embed_weight: torch.Tensor,
    *,
    valid_mask: Optional[torch.Tensor] = None,
    chunk_size: int = 2048,
    cancellation_free: bool = True,
) -> torch.Tensor:
    """Exact FULL-vocabulary ``KL(p_0 || p_theta)`` in O(``chunk_size * V``) VRAM.

    NEVER uses top-k truncation (catching tail-mass drift!) and NEVER materializes
    full ``[B*L, V]`` logits outside the chunk loop. Uses Barron et al.
    (``arXiv:2610.31642v3``, Eq. 9) cancellation-free KL by default
    (``cancellation_free=True``), with opt-out ``False`` for A/B comparison.
    """
    us_flat = u_student.reshape(-1, u_student.shape[-1])
    ub_flat = u_base.detach().reshape(-1, u_base.shape[-1])
    n_tok = int(us_flat.shape[0])
    if n_tok == 0:
        return us_flat.sum() * 0.0

    if valid_mask is not None:
        v_flat = valid_mask.reshape(-1).to(device=us_flat.device, dtype=torch.bool)
    else:
        v_flat = torch.ones((n_tok,), dtype=torch.bool, device=us_flat.device)

    denom = v_flat.float().sum().clamp(min=1.0)
    w_f = embed_weight.detach().float()
    kl_sum = torch.zeros((), dtype=torch.float32, device=us_flat.device)

    for s0 in range(0, n_tok, int(chunk_size)):
        s1 = min(s0 + int(chunk_size), n_tok)
        vm = v_flat[s0:s1]
        if not bool(vm.any().item()):
            continue
        with torch.no_grad():
            z0 = F.linear(ub_flat[s0:s1].float(), w_f)
        z_th = F.linear(us_flat[s0:s1].float(), w_f)
        if cancellation_free:
            kl_tok = cancellation_free_kl_div(z_th, z0)
        else:
            with torch.no_grad():
                log_p0 = F.log_softmax(z0, dim=-1)
                p0 = log_p0.exp()
            log_pth = F.log_softmax(z_th, dim=-1)
            kl_tok = (p0 * (log_p0 - log_pth)).sum(dim=-1).clamp(min=0.0)
        kl_sum = kl_sum + (kl_tok * vm.float()).sum()

    return kl_sum / denom


class LowReplayAnchorSilence:
    """Arm SB (S5): Slashes 25% Neg-Anchor replay down to 4%-5% via noiseless Tap zero-delta + KL.

    Components:
      1. Pre-cached unit-RMSNorm Tap ring buffer: computes ``||Delta h||^2 / H``
         directly through the sidecar ONLY (zero Core-0 forward, zero Core-0
         backward, zero ``lm_head`` FLOPs!).
      2. Contextual Relevance Gate silence penalty ``mean(g_t^2)`` on Neg-Anchors.
      3. Full-vocab ``KL(p_0 || p_theta)`` with dual Lagrange multiplier targeting
         ``target_drift_nats = 0.005`` (strict margin below 0.01 spec!).
      4. Post-hoc scalar residual gain ``alpha in [0, 1]`` calibration helper.
    """

    def __init__(
        self,
        *,
        replay_ratio: float = 0.05,
        target_drift_nats: float = 0.005,
        init_lambda_kl: float = 1.0,
        dual_lr: float = 0.5,
        lambda_kl_bounds: Tuple[float, float] = (0.1, 20.0),
        delta_l2_weight: float = 1.0,
        gate_silence_weight: float = 0.25,
        cancellation_free_kl: bool = True,
    ) -> None:
        if not (0.01 <= replay_ratio <= 0.25):
            raise ValueError(f"replay_ratio expected in [0.01, 0.25], got {replay_ratio}")
        self.replay_ratio = float(replay_ratio)
        self.target_drift_nats = float(target_drift_nats)
        self.lambda_kl = float(init_lambda_kl)
        self.dual_lr = float(dual_lr)
        self.lambda_kl_bounds = (float(lambda_kl_bounds[0]), float(lambda_kl_bounds[1]))
        self.delta_l2_weight = float(delta_l2_weight)
        self.gate_silence_weight = float(gate_silence_weight)
        self.cancellation_free_kl = bool(cancellation_free_kl)
        self.cached_taps: Dict[str, List[torch.Tensor]] = {}
        self.dual_updates: int = 0

    def compute_full_vocab_kl_loss(
        self,
        u_student: torch.Tensor,
        u_base: torch.Tensor,
        embed_weight: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        chunk_size: int = 2048,
        apply_lambda_kl: bool = False,
    ) -> torch.Tensor:
        """Compute chunked full-vocab ``KL(p_0 || p_theta)`` using ``self.cancellation_free_kl``."""
        kl = chunked_full_vocab_kl_loss(
            u_student,
            u_base,
            embed_weight,
            valid_mask=valid_mask,
            chunk_size=chunk_size,
            cancellation_free=self.cancellation_free_kl,
        )
        return (self.lambda_kl * kl) if apply_lambda_kl else kl

    @torch.no_grad()
    def cache_neutral_taps(
        self,
        trunk: Core0LoopedTrunk,
        anchor_token_batches: Sequence[torch.Tensor],
        *,
        tier1_engram: Optional[Any] = None,
        num_loops: int = 2,
    ) -> int:
        """Pre-cache frozen Core-0 Tap activations on CPU for 0-trunk-FLOP zero-delta steps."""
        prev_t = trunk.training
        trunk.eval()
        self.cached_taps = {s: [] for s in CORE0_SOCKET_ORDER}
        total_toks = 0
        try:
            for toks in anchor_token_batches:
                dev = next(trunk.parameters()).device
                t_dev = toks.to(device=dev, dtype=torch.int64)
                eos_id, _, attn_mask = _sidecar_eod_context(trunk, t_dev)
                seq_len = int(t_dev.shape[1])
                x = trunk.w_in(trunk.embed_tokens(t_dev))
                cos, sin = trunk.rope(seq_len, device=x.device, dtype=x.dtype)
                if tier1_engram is not None and trunk.config.tier1_engram_layer == 0:
                    e_t1 = tier1_engram(t_dev, update_bloom=False, validate_bounds=False, eod_token_id=eos_id)
                    x = x + trunk.tier1_engram_proj(e_t1.to(trunk.tier1_engram_proj.weight.dtype)).to(x.dtype)
                for blk in trunk.prelude:
                    x, _ = blk(x, cos, sin, shared_kv=None, attn_mask=attn_mask)
                if tier1_engram is not None and trunk.config.tier1_engram_layer == 2:
                    e_t1 = tier1_engram(t_dev, update_bloom=False, validate_bounds=False, eod_token_id=eos_id)
                    x = x + trunk.tier1_engram_proj(e_t1.to(trunk.tier1_engram_proj.weight.dtype)).to(x.dtype)

                e_0 = x
                inj_e0 = trunk.w_inj(e_0)
                state = e_0
                core_socks = trunk.config.to_bus_abi().core_hook_sockets
                captured: Dict[str, torch.Tensor] = {}
                for r in range(int(num_loops)):
                    state = trunk._loop_inject(state, e_0, inj_e0, use_ckpt=False)
                    for c_idx, blk in enumerate(trunk.core):
                        state, _ = blk(state, cos, sin, shared_kv=None, attn_mask=attn_mask)
                        if r == int(num_loops) - 1 and c_idx < len(core_socks):
                            captured[core_socks[c_idx]] = state.detach().cpu()
                for d_idx, blk in enumerate(trunk.coda):
                    state, _ = blk(state, cos, sin, shared_kv=None, attn_mask=attn_mask)
                    if d_idx == len(trunk.coda) - 1:
                        captured["coda_final"] = state.detach().cpu()
                for s_name, tens in captured.items():
                    self.cached_taps[s_name].append(tens)
                total_toks += int(t_dev.numel())
        finally:
            trunk.train(prev_t)
        return total_toks

    def compute_cached_tap_zero_delta_loss(
        self,
        sidecar: Any,
        *,
        batch_idx: int = 0,
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """Run ONLY the sidecar on pre-cached Neg-Anchor taps (zero Core-0 & zero lm_head FLOPs!)."""
        if not self.cached_taps or not any(self.cached_taps.values()):
            raise RuntimeError("No cached neutral taps available; call cache_neutral_taps() first!")
        delta_loss = torch.zeros((), dtype=torch.float32, device=device)
        gate_loss = torch.zeros((), dtype=torch.float32, device=device)
        n_socks = 0
        n_gates = 0
        for s_name, buf_list in self.cached_taps.items():
            if not buf_list or not sidecar.has_socket(s_name):
                continue
            h_tap = buf_list[int(batch_idx) % len(buf_list)].to(device=device)
            delta, _ = sidecar.compute_socket_delta(s_name, h_tap, e_pack=None, loop_idx=0)
            # Noiseless ||Delta h||^2 / H: exact 0 gradient when Delta h == 0!
            delta_loss = delta_loss + delta.float().pow(2).mean()
            n_socks += 1
            if getattr(sidecar, "relevance_gate", None) is not None and getattr(sidecar, "_last_gate_values", None) is not None:
                gate_loss = gate_loss + sidecar._last_gate_values.float().pow(2).mean()
                n_gates += 1

        delta_mean = delta_loss / float(max(1, n_socks))
        gate_mean = gate_loss / float(max(1, n_gates)) if n_gates > 0 else torch.zeros((), device=device)
        total = self.delta_l2_weight * delta_mean + self.gate_silence_weight * gate_mean
        return {
            "loss": total,
            "delta_l2": delta_mean.detach(),
            "gate_l2": gate_mean.detach(),
        }

    def update_dual_penalty(self, measured_worst_suite_kl: float) -> float:
        """Projected dual ascent on ``lambda_kl`` targeting ``<= target_drift_nats`` (0.005)."""
        err = float(measured_worst_suite_kl) - self.target_drift_nats
        self.lambda_kl = float(
            max(
                self.lambda_kl_bounds[0],
                min(self.lambda_kl_bounds[1], self.lambda_kl * math.exp(self.dual_lr * err * 20.0)),
            )
        )
        self.dual_updates += 1
        return self.lambda_kl

    @staticmethod
    @torch.no_grad()
    def calibrate_posthoc_scalar_gain(
        u_base_suites: Dict[str, torch.Tensor],
        u_sidecar_suites: Dict[str, torch.Tensor],
        embed_weight: torch.Tensor,
        *,
        max_worst_kl_nats: float = 0.005,
        chunk_size: int = 1024,
        grid_steps: int = 21,
        cancellation_free_kl: bool = True,
    ) -> Dict[str, float]:
        """Find largest scalar gain ``alpha in [0, 1]`` keeping worst-suite full-vocab KL <= budget."""
        best_alpha = 0.0
        best_worst_kl = 0.0
        for i in range(int(grid_steps)):
            alpha = float(i) / float(max(1, grid_steps - 1))
            worst_kl = 0.0
            for suite_name, ub in u_base_suites.items():
                us = u_sidecar_suites[suite_name]
                u_mix = ub + alpha * (us - ub)
                kl = float(
                    chunked_full_vocab_kl_loss(
                        u_mix,
                        ub,
                        embed_weight,
                        chunk_size=chunk_size,
                        cancellation_free=cancellation_free_kl,
                    ).item()
                )
                worst_kl = max(worst_kl, kl)
            if worst_kl <= float(max_worst_kl_nats):
                best_alpha = alpha
                best_worst_kl = worst_kl
        return {"alpha": round(best_alpha, 4), "worst_suite_kl_nats": round(best_worst_kl, 6)}


# ---------------------------------------------------------------------------
# 4. SC: 0-Grad Analytical James-Stein Tier-2 Engram Pre-Seeder + Counterfactual
# ---------------------------------------------------------------------------


class AnalyticalTier2PreSeeder:
    """Arm SC (S4): 0-neural-grad Analytical James-Stein pre-seeding of ``Tier2CartridgeEngram``.

    Computes exact residual projection before Step 1:
        ``E_2[r] <- Quant_INT8( (c_r / (c_r + shrink_k)) * RMSClamp( (1/c_r) sum P_eng^T W_head^T (e_y - p_0) ) )``
    strictly inside O(``chunk_size * V``) memory (never materializes full logits!).
    """

    def __init__(
        self,
        *,
        james_stein_k: float = 10.0,
        min_df_hits: int = 3,
        rms_clamp_cap: float = 0.50,
        scale_gain: float = 1.0,
    ) -> None:
        self.james_stein_k = float(james_stein_k)
        self.min_df_hits = int(min_df_hits)
        self.rms_clamp_cap = float(rms_clamp_cap)
        self.scale_gain = float(scale_gain)

    @torch.no_grad()
    def preseed_tier2(
        self,
        trunk: Core0LoopedTrunk,
        tier2: Tier2CartridgeEngram,
        domain_batches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
        *,
        tier1_engram: Optional[Any] = None,
        num_loops: int = 2,
        chunk_ce_size: int = 512,
        device: torch.device = torch.device("cpu"),
    ) -> Dict[str, Any]:
        """Populate ``tier2`` INT8 master weights via 0-grad James-Stein shrunk residual projections."""
        t0 = time.monotonic()
        prev_t = trunk.training
        trunk.eval()

        uni_sum = torch.zeros((tier2.vocab_size, tier2.order_dim), dtype=torch.float32, device="cpu")
        uni_cnt = torch.zeros((tier2.vocab_size,), dtype=torch.int64, device="cpu")
        ng_sum = torch.zeros((tier2.ngram_total_rows, tier2.head_dim), dtype=torch.float32, device="cpu")
        ng_cnt = torch.zeros((tier2.ngram_total_rows,), dtype=torch.int64, device="cpu")

        # Combined linear projection from d_emb -> 160d Tier-2 space: (W_out^T @ W_up_t2) [d_emb, 160]
        # Note: trunk.w_out has shape [d_emb, H], tier2.w_up_t2 has shape [H, 160]
        w_out_f = trunk.w_out.weight.detach().float().to(device)  # [d_emb, H]
        w_up_f = tier2.w_up_t2.detach().float().to(device)  # [H, 160]
        proj_demb_to_eng = (w_out_f @ w_up_f)  # [d_emb, 160]
        # Normalize projection operator norm to keep residual vectors well-scaled
        proj_scale = float(proj_demb_to_eng.norm().item()) / math.sqrt(float(tier2.total_dim))
        proj_demb_to_eng = proj_demb_to_eng / max(proj_scale, 1e-6)
        w_emb_f = trunk.embed_tokens.weight.detach().float().to(device)  # [V, d_emb]

        total_tokens = 0
        try:
            for x_cpu, y_cpu in domain_batches:
                x = x_cpu.to(device=device, dtype=torch.int64)
                y = y_cpu.to(device=device, dtype=torch.int64)
                bsz, seq_len = x.shape
                out = forward_frozen_trunk_with_sidecar(
                    trunk, x, tier1_engram=tier1_engram, sidecar=None, num_loops=num_loops
                )
                u_flat = out["u_out"].detach().float().reshape(-1, trunk.config.d_emb)
                y_flat = y.reshape(-1)
                n_tok = int(u_flat.shape[0])

                # Compute P_eng^T W_head^T (e_y - p_0) in O(chunk_ce_size * V) chunks!
                res_eng = torch.zeros((n_tok, tier2.total_dim), dtype=torch.float32, device=device)
                for s0 in range(0, n_tok, int(chunk_ce_size)):
                    s1 = min(s0 + int(chunk_ce_size), n_tok)
                    yc = y_flat[s0:s1]
                    vc = yc != -100
                    if not bool(vc.any().item()):
                        continue
                    logits = F.linear(u_flat[s0:s1], w_emb_f)  # [C, V]
                    probs = torch.softmax(logits, dim=-1)
                    safe_y = torch.where(vc, yc, torch.zeros_like(yc))
                    # residual_logits = e_y - p_0 (gradient direction reducing NLL!)
                    diff_p = -probs
                    diff_p.scatter_add_(1, safe_y.unsqueeze(1), vc.float().unsqueeze(1))
                    # Project [C, V] @ [V, d_emb] -> [C, d_emb] -> [C, 160]
                    grad_u = diff_p @ w_emb_f
                    res_eng[s0:s1] = (grad_u @ proj_demb_to_eng) * vc.float().unsqueeze(-1)

                res_eng_cpu = res_eng.view(bsz, seq_len, tier2.total_dim).cpu()
                valid_2d = (y != -100).cpu()
                total_tokens += int(valid_2d.sum().item())

                # Accumulate into unigram & 4-order x num_heads n-gram buckets
                from core0_lab.pack_forge.engram_multihead import (
                    _MASK63,
                    _splitmix64_mix,
                    canonicalize_token_ids,
                )

                canon = canonicalize_token_ids(
                    x.cpu(), tier2.canon_lut_i64.cpu(), valid_mask=valid_2d, validate_bounds=False
                )
                u_slice = res_eng_cpu[:, :, : tier2.order_dim].reshape(-1, tier2.order_dim)
                u_ids_flat = canon.reshape(-1)
                v_flat = valid_2d.reshape(-1)
                if bool(v_flat.any().item()):
                    uni_sum.index_add_(0, u_ids_flat[v_flat], u_slice[v_flat])
                    uni_cnt.index_add_(0, u_ids_flat[v_flat], torch.ones_like(u_ids_flat[v_flat]))

                _, doc_ids, _ = _sidecar_eod_context(trunk, x)
                keys, valids = tier2._extract_order_keys(
                    canon,
                    valid_mask=valid_2d,
                    doc_ids=(doc_ids.cpu() if doc_ids is not None else None),
                )
                mixed = _splitmix64_mix(
                    keys.unsqueeze(1) ^ tier2._ng_seeds_2d.cpu().unsqueeze(-1).unsqueeze(-1)
                )
                r_head = tier2.rows_per_head
                buckets = (mixed & (r_head - 1)) if (r_head & (r_head - 1)) == 0 else ((mixed & _MASK63) % r_head)
                comp_ids = buckets + tier2._ng_offsets_2d.cpu().unsqueeze(-1).unsqueeze(-1)  # [4, H, B, S]
                mask_4h = valids.unsqueeze(1).expand(4, tier2.num_heads, bsz, seq_len)

                ng_slice = (
                    res_eng_cpu[:, :, tier2.order_dim :]
                    .view(bsz, seq_len, 4, tier2.num_heads, tier2.head_dim)
                    .permute(2, 3, 0, 1, 4)
                    .reshape(-1, tier2.head_dim)
                )
                cid_flat = comp_ids.reshape(-1)
                m_flat = mask_4h.reshape(-1)
                if bool(m_flat.any().item()):
                    ng_sum.index_add_(0, cid_flat[m_flat], ng_slice[m_flat])
                    ng_cnt.index_add_(0, cid_flat[m_flat], torch.ones_like(cid_flat[m_flat]))

            # Apply James-Stein shrinkage c_r / (c_r + k) & per-row RMS clamp for df >= min_df_hits
            def _shrink_and_clamp(s_mat: torch.Tensor, c_vec: torch.Tensor) -> Tuple[torch.Tensor, int]:
                admitted = c_vec >= self.min_df_hits
                n_adm = int(admitted.sum().item())
                out_mat = torch.zeros_like(s_mat)
                if n_adm == 0:
                    return out_mat, 0
                c_f = c_vec[admitted].float().unsqueeze(-1)
                mean_v = s_mat[admitted] / c_f.clamp(min=1.0)
                rms = torch.sqrt(mean_v.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
                clamped = mean_v * torch.clamp(self.rms_clamp_cap / rms, max=1.0)
                js = c_f / (c_f + self.james_stein_k)
                out_mat[admitted] = clamped * js * self.scale_gain
                return out_mat, n_adm

            uni_fp32, n_uni = _shrink_and_clamp(uni_sum, uni_cnt)
            ng_fp32, n_ng = _shrink_and_clamp(ng_sum, ng_cnt)
            tier2.load_fp32_deltas(uni_fp32, ng_fp32, reset_optimizer_state=True)
        finally:
            trunk.train(prev_t)

        return {
            "prep_time_sec": round(time.monotonic() - t0, 3),
            "tokens_scanned": int(total_tokens),
            "preseeded_unigram_rows": int(n_uni),
            "preseeded_ngram_rows": int(n_ng),
            "james_stein_k": self.james_stein_k,
            "min_df_hits": self.min_df_hits,
        }


@torch.no_grad()
def eval_tier2_counterfactual(
    trunk: Core0LoopedTrunk,
    tier2: Tier2CartridgeEngram,
    eval_batches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    *,
    tier1_engram: Optional[Any] = None,
    sidecar: Optional[Any] = None,
    num_loops: int = 2,
    chunk_ce_size: int = 512,
    device: torch.device = torch.device("cpu"),
    seed: int = 2026,
) -> Dict[str, Any]:
    """Counterfactual Tier-2 Engram check (Correct / Null / Shuffled) proving true factual lookup."""
    prev_t = trunk.training
    prev_t2 = tier2.training
    trunk.eval()
    tier2.eval()
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 88_001)
    nll_sums = {"normal": 0.0, "engram_off": 0.0, "shuffled_rows": 0.0}
    tok_cnt = 0

    try:
        for x_cpu, y_cpu in eval_batches:
            x = x_cpu.to(device=device, dtype=torch.int64)
            y = y_cpu.to(device=device, dtype=torch.int64)
            n_val = int((y != -100).sum().item())
            if n_val == 0:
                continue

            # Normal (Correct Tier-2 retrieval)
            out_norm = forward_frozen_trunk_with_sidecar(
                trunk, x, tier1_engram=tier1_engram, tier2_engram=tier2, sidecar=sidecar, num_loops=num_loops
            )
            nll_sums["normal"] += float(
                chunked_factorized_ce_loss(out_norm["u_out"], trunk.embed_tokens.weight, y, chunk_size=chunk_ce_size).item()
            ) * n_val

            # Null (Tier-2 disabled)
            out_null = forward_frozen_trunk_with_sidecar(
                trunk, x, tier1_engram=tier1_engram, tier2_engram=None, sidecar=sidecar, num_loops=num_loops
            )
            nll_sums["engram_off"] += float(
                chunked_factorized_ce_loss(out_null["u_out"], trunk.embed_tokens.weight, y, chunk_size=chunk_ce_size).item()
            ) * n_val

            # Shuffled (permute token_ids passed ONLY to Tier-2 while keeping trunk token_ids intact!)
            bsz, seq_len = x.shape
            perm = torch.randperm(bsz * seq_len, generator=gen).to(device)
            if bsz * seq_len > 1 and bool((perm == torch.arange(bsz * seq_len, device=device)).all().item()):
                perm = torch.roll(perm, shifts=1)
            x_shuf = x.reshape(-1)[perm].view(bsz, seq_len)

            # Temporarily feed permuted keys into a lightweight proxy wrapper for Tier-2 lookup
            class _ShuffledTier2Proxy:
                def __init__(self, inner: Tier2CartridgeEngram, x_p: torch.Tensor) -> None:
                    self._inner = inner
                    self._x_p = x_p

                def __call__(self, _tok_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
                    return self._inner(self._x_p, **kwargs)

                def project_to_layer2(self, e_t2: torch.Tensor, target_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
                    return self._inner.project_to_layer2(e_t2, target_dtype=target_dtype)

            out_shuf = forward_frozen_trunk_with_sidecar(
                trunk,
                x,
                tier1_engram=tier1_engram,
                tier2_engram=_ShuffledTier2Proxy(tier2, x_shuf),  # type: ignore[arg-type]
                sidecar=sidecar,
                num_loops=num_loops,
            )
            nll_sums["shuffled_rows"] += float(
                chunked_factorized_ce_loss(out_shuf["u_out"], trunk.embed_tokens.weight, y, chunk_size=chunk_ce_size).item()
            ) * n_val
            tok_cnt += n_val
    finally:
        trunk.train(prev_t)
        tier2.train(prev_t2)

    if tok_cnt == 0:
        return {"evaluated_tokens": 0, "delta_correct": 0.0, "delta_shuffle": 0.0, "true_factual_lookup": False}
    nn_v = nll_sums["normal"] / tok_cnt
    nu_v = nll_sums["engram_off"] / tok_cnt
    ns_v = nll_sums["shuffled_rows"] / tok_cnt
    dc = nu_v - nn_v
    ds = nu_v - ns_v
    return {
        "evaluated_tokens": int(tok_cnt),
        "nll_normal": round(nn_v, 6),
        "nll_engram_off": round(nu_v, 6),
        "nll_shuffled_rows": round(ns_v, 6),
        "delta_correct": round(dc, 6),
        "delta_shuffle": round(ds, 6),
        "factual_selectivity": round(dc - ds, 6),
        "true_factual_lookup": bool(dc > ds),
    }


# ---------------------------------------------------------------------------
# 5. SD: Safe Causal-Span Residual Focus + Complement Idle-Delta Penalty (S1)
# ---------------------------------------------------------------------------


@dataclass
class SafeCausalResidualFocusConfig:
    w_ctx_min: float = 0.15
    w_ctx_max: float = 1.00
    ema_window: int = 12
    loss_floor_offset: float = 0.50
    loss_cap: float = 5.50
    entropy_coeff: float = 0.40
    w_tok_min: float = 0.65
    w_tok_max: float = 1.30
    lambda_idle: float = 0.10
    easy_token_thresh_nats: float = 0.50
    max_easy_token_regression_nats: float = 0.003
    max_clamp_saturation_frac: float = 0.015


class SafeCausalResidualFocus:
    """Arm SD (S1): Offline ``(L_0, H_0)`` Causal-Span Residual Focus + Complement Idle Penalty.

    MUST be computed strictly AFTER ``SC`` (with pre-seeded Tier-2 Engram active)
    so the neural sidecar only trains on residuals NOT already solved by ``Core 0 + Tier-2``!

    Properties:
      - ``W_ctx(x_{<t})`` is strictly F_{<t}-measurable -> ZERO Bayes tilt!
      - Bounded ``w_tok(y_t) in [0.65, 1.30]`` (kappa <= 2.0, annealed to 1.0 in cooldown).
      - Complement idle penalty ``lambda_idle * (1 - W_ctx) * ||Delta h||^2 / H``
        keeps BusRMSClamp saturation ``< 1.5%`` and easy-token regression ``<= 0.003`` nats!
    """

    def __init__(self, config: Optional[SafeCausalResidualFocusConfig] = None) -> None:
        self.config = config or SafeCausalResidualFocusConfig()
        self.computed_with_tier2: bool = False

    @torch.no_grad()
    def extract_offline_l0_h0(
        self,
        trunk: Core0LoopedTrunk,
        token_ids: torch.Tensor,
        targets: torch.Tensor,
        *,
        tier1_engram: Optional[Any] = None,
        tier2_engram: Optional[Tier2CartridgeEngram] = None,
        num_loops: int = 2,
        chunk_ce_size: int = 512,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute offline ``(L_0, H_0)`` WITH active pre-seeded Tier-2 Engram (0 runtime FLOPs!)."""
        from core0_lab.m3_train.force_multipliers import chunked_factorized_ce_with_zloss_and_entropy

        prev_t = trunk.training
        trunk.eval()
        try:
            self.computed_with_tier2 = tier2_engram is not None
            out = forward_frozen_trunk_with_sidecar(
                trunk,
                token_ids,
                tier1_engram=tier1_engram,
                tier2_engram=tier2_engram,
                sidecar=None,
                num_loops=num_loops,
            )
            res = chunked_factorized_ce_with_zloss_and_entropy(
                out["u_out"],
                trunk.embed_tokens.weight,
                targets,
                chunk_size=chunk_ce_size,
                z_loss_weight=0.0,
            )
            return res["per_token_loss"].detach(), res["per_token_entropy"].detach()
        finally:
            trunk.train(prev_t)

    @torch.no_grad()
    def compute_weights(
        self,
        l0: torch.Tensor,
        h0: torch.Tensor,
        targets: torch.Tensor,
        *,
        cooldown_anneal_alpha: float = 0.0,
        use_token_bandpass: bool = True,
        ignore_index: int = -100,
    ) -> Dict[str, torch.Tensor]:
        """Compute strictly causal ``W_ctx(x_{<t})`` in ``[0.15, 1.0]`` and ``w_tok`` in ``[0.65, 1.30]``."""
        cfg = self.config
        l0_f = l0.detach().float()
        h0_f = h0.detach().float()
        bsz, seq_len = l0_f.shape
        valid = targets != ignore_index

        # Lagged excess surprise over strictly past tokens s in [t - 12, t - 1]
        excess = torch.clamp(l0_f - cfg.loss_floor_offset, min=0.0, max=cfg.loss_cap) * valid.float()
        win = max(1, int(cfg.ema_window))
        lag_sum = torch.zeros_like(excess)
        lag_wt = torch.zeros_like(excess)
        decay = 0.85
        for off in range(1, min(win, seq_len) + 1):
            w_o = decay ** (off - 1)
            lag_sum[:, off:] += excess[:, :-off] * w_o
            lag_wt[:, off:] += valid[:, :-off].float() * w_o
        ema_lag = lag_sum / lag_wt.clamp(min=1e-6)

        sig = (ema_lag + cfg.entropy_coeff * h0_f) * valid.float()
        # Strictly causal prefix standardization (0..t) -> exact ZERO Bayes tilt at every t!
        pref_cnt = valid.float().cumsum(dim=1).clamp(min=1.0)
        mu = sig.cumsum(dim=1) / pref_cnt
        sq_m = sig.pow(2).cumsum(dim=1) / pref_cnt
        sd = torch.sqrt((sq_m - mu.pow(2)).clamp(min=0.0)).clamp(min=0.25)

        w_ctx = cfg.w_ctx_min + (cfg.w_ctx_max - cfg.w_ctx_min) * torch.sigmoid((sig - mu) / sd)
        w_ctx = torch.where(valid, w_ctx, torch.zeros_like(w_ctx))

        if use_token_bandpass:
            rise = torch.sigmoid((l0_f - 1.0) * 1.5)
            fall = torch.sigmoid((cfg.loss_cap - l0_f) * 1.5)
            w_tok = cfg.w_tok_min + (cfg.w_tok_max - cfg.w_tok_min) * (rise * fall)
            a = max(0.0, min(1.0, float(cooldown_anneal_alpha)))
            if a > 0.0:
                w_tok = (1.0 - a) * w_tok + a * 1.0
        else:
            w_tok = torch.ones_like(w_ctx)

        return {
            "weights": torch.where(valid, w_ctx * w_tok, torch.zeros_like(w_ctx)),
            "w_ctx": w_ctx,
            "w_tok": w_tok,
            "idle_weight": torch.where(valid, (1.0 - w_ctx).clamp(min=0.0), torch.zeros_like(w_ctx)),
            "easy_token_mask": valid & (l0_f < cfg.easy_token_thresh_nats),
        }

    def compute_sidecar_loss(
        self,
        u_out: torch.Tensor,
        embed_weight: torch.Tensor,
        targets: torch.Tensor,
        *,
        l0: torch.Tensor,
        h0: torch.Tensor,
        delta_l2_per_token: Optional[torch.Tensor] = None,
        chunk_ce_size: int = 512,
        cooldown_anneal_alpha: float = 0.0,
    ) -> Dict[str, Any]:
        """Compute ``W_ctx * w_tok * CE + lambda_idle * (1 - W_ctx) * ||Delta h||^2 / H``."""
        from core0_lab.m3_train.force_multipliers import chunked_factorized_ce_with_zloss_and_entropy

        w_info = self.compute_weights(
            l0, h0, targets, cooldown_anneal_alpha=cooldown_anneal_alpha
        )
        ce_res = chunked_factorized_ce_with_zloss_and_entropy(
            u_out,
            embed_weight,
            targets,
            token_weights=w_info["weights"],
            chunk_size=chunk_ce_size,
            z_loss_weight=0.0,
        )
        if delta_l2_per_token is not None:
            idle_w = w_info["idle_weight"].to(delta_l2_per_token.device)
            idle_pen = (idle_w * delta_l2_per_token.float()).sum() / idle_w.sum().clamp(min=1.0)
        else:
            idle_pen = torch.zeros((), dtype=torch.float32, device=u_out.device)

        total = ce_res["loss"] + self.config.lambda_idle * idle_pen

        # Easy-token (L_0 < 0.5 nats) calibration regression check!
        easy_m = w_info["easy_token_mask"]
        if bool(easy_m.any().item()):
            easy_l0 = float(l0[easy_m].mean().item())
            easy_l_th = float(ce_res["per_token_loss"][easy_m].mean().item())
            easy_reg = easy_l_th - easy_l0
        else:
            easy_reg = 0.0

        return {
            "loss": total,
            "weighted_ce": ce_res["ce_loss"].detach(),
            "idle_penalty": idle_pen.detach(),
            "easy_token_regression_nats": round(easy_reg, 6),
            "easy_token_guard_passed": bool(easy_reg <= self.config.max_easy_token_regression_nats),
            "w_info": w_info,
        }


# ---------------------------------------------------------------------------
# 6. 228M vs 1.5B Optimizer VRAM Budget Estimator (Ergo Trap #25)
# ---------------------------------------------------------------------------


def estimate_sidecar_vram_budget(
    preset_name: str,
    *,
    world_size: int = 1,
    zero1: bool = False,
    optimizer: str = "adamw",
    gpu_vram_gib: float = 24.0,
    include_frozen_core_bf16: bool = True,
    activation_headroom_gib: float = 2.5,
) -> Dict[str, Any]:
    """Analytically detect the 1.5B sidecar 24-27 GB AdamW optimizer-state VRAM trap!

    Breakdown per trainable parameter (standard mixed-precision AdamW):
      - BF16 weights (or FP32 weights): 2 B (or 4 B if FP32 master only)
      - FP32 master copy: 4 B
      - FP32 gradients: 4 B
      - FP32 AdamW m + v moments: 8 B (sharded by ``world_size`` when ``zero1=True``!)
      - Total unsharded AdamW: 16-18 B/param -> 1.588B params = ~23.7-26.6 GiB BEFORE
        activations and frozen Core 0!
    """
    cfg = get_sidecar_preset(preset_name)
    summary = cfg.expected_param_summary()
    n_params = int(summary["total_params"])
    ws = max(1, int(world_size))
    opt_k = optimizer.strip().lower()

    # Mixed-precision BF16 + FP32 master + FP32 grads + AdamW/Muon optimizer moments:
    #   BF16 model params (2 B) + FP32 master copy (4 B) + FP32 grads (4 B) = 10 B/param
    #   + AdamW FP32 m+v (8 B) = 18 B/param unsharded (~26.6 GiB for 1.588B before activations!)
    param_bytes = n_params * 6.0  # 2 B BF16 weights + 4 B FP32 master
    grad_bytes = n_params * 4.0  # 4 B FP32 gradients
    if opt_k == "adamw":
        moment_bytes_total = n_params * 8.0  # FP32 m + v
    elif opt_k == "muon":
        moment_bytes_total = n_params * 4.0  # Single FP32 momentum buffer for 2D projections
    else:
        raise ValueError(f"Unsupported optimizer {optimizer!r}")

    moment_bytes_per_gpu = moment_bytes_total / float(ws if zero1 else 1)
    # Frozen Core0-500M BF16 (~0.94 GiB) + sharded Tier-1 S3-1B (~2.52 GiB / ws)
    frozen_core_gib = (0.94 + (2.52 / float(min(ws, 4)))) if include_frozen_core_bf16 else 0.0
    # Tier-2 INT8 + RMSProp (2x16d, 2.09M rows/head = ~0.35 GiB)
    tier2_gib = 0.35 if cfg.enable_tier2_engram else 0.0

    sidecar_state_gib = (param_bytes + grad_bytes + moment_bytes_per_gpu) / (1024**3)
    total_est_gib = sidecar_state_gib + frozen_core_gib + tier2_gib + float(activation_headroom_gib)

    if 20.0 <= gpu_vram_gib <= 26.0:
        ceiling_gib = 22.0
    elif 30.0 <= gpu_vram_gib <= 34.0:
        ceiling_gib = 30.2
    else:
        ceiling_gib = round(0.90 * float(gpu_vram_gib), 2)

    fits = total_est_gib <= ceiling_gib
    optimizer_trap = (not fits) and (sidecar_state_gib >= 16.0)
    recommendation = "FITS"
    if not fits:
        if not zero1 or ws == 1:
            recommendation = (
                f"OOM TRAP ({total_est_gib:.2f} GiB > {ceiling_gib:.1f} GiB ceiling): "
                "enable ZeRO-1/FSDP across >=4x 24GB GPUs or 2x 32GB GPUs (or BF16-sharded master weights)!"
            )
        else:
            recommendation = (
                f"OOM TRAP ({total_est_gib:.2f} GiB > {ceiling_gib:.1f} GiB ceiling): "
                "ZeRO-1 alone leaves FP32 params+grads replicated; use FSDP/ZeRO-2/3 or BF16 params!"
            )

    return {
        "preset": cfg.name,
        "total_params": n_params,
        "optimizer": opt_k,
        "world_size": ws,
        "zero1": bool(zero1),
        "gpu_vram_gib": float(gpu_vram_gib),
        "vram_ceiling_gib": ceiling_gib,
        "sidecar_params_grads_opt_gib": round(sidecar_state_gib, 3),
        "frozen_core_and_t1_gib": round(frozen_core_gib, 3),
        "tier2_gib": round(tier2_gib, 3),
        "activation_headroom_gib": float(activation_headroom_gib),
        "estimated_peak_gib": round(total_est_gib, 3),
        "fits_ceiling": fits,
        "optimizer_vram_trap_detected": optimizer_trap,
        "recommendation": recommendation,
    }


# ---------------------------------------------------------------------------
# 7. Solo + 2-Sidecar Pair Worst-Suite Off-Domain Drift & Clamp Evaluator
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_sidecar_pair_worst_suite_drift(
    trunk: Core0LoopedTrunk,
    sidecar_a: Any,
    sidecar_b: Any,
    off_domain_suites: Dict[str, Sequence[Tuple[torch.Tensor, torch.Tensor]]],
    *,
    tier1_engram: Optional[Any] = None,
    num_loops: int = 2,
    chunk_ce_size: int = 512,
    max_worst_drift_nats: float = 0.006,
    max_clamp_sat_frac: float = 0.015,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    """Evaluate solo AND 2-sidecar composed worst-suite full-vocab KL & NLL drift + BusRMSClamp saturation."""
    prev_t = trunk.training
    prev_a = sidecar_a.training
    prev_b = sidecar_b.training
    trunk.eval()
    sidecar_a.eval()
    sidecar_b.eval()
    mixer = GlobalEnergyConservingBusMixer(tau_core=0.50, tau_coda=0.65).to(device)
    clamp_map = dict(zip(CORE0_SOCKET_ORDER, DEFAULT_GRADUATED_CLAMPS))

    def _run_composed_pair(toks: torch.Tensor) -> Tuple[torch.Tensor, float]:
        eos_id, _, attn_mask = _sidecar_eod_context(trunk, toks)
        bos_mask = vectorized_bos_sys_mask_tensor(toks).to(device=toks.device)
        seq_len = int(toks.shape[1])
        x = trunk.w_in(trunk.embed_tokens(toks))
        cos, sin = trunk.rope(seq_len, device=x.device, dtype=x.dtype)
        if tier1_engram is not None and trunk.config.tier1_engram_layer == 0:
            e_t1 = tier1_engram(toks, update_bloom=False, validate_bounds=False, eod_token_id=eos_id)
            x = x + trunk.tier1_engram_proj(e_t1.to(trunk.tier1_engram_proj.weight.dtype)).to(x.dtype)
        for blk in trunk.prelude:
            x, _ = blk(x, cos, sin, shared_kv=None, attn_mask=attn_mask)
        if tier1_engram is not None and trunk.config.tier1_engram_layer == 2:
            e_t1 = tier1_engram(toks, update_bloom=False, validate_bounds=False, eod_token_id=eos_id)
            x = x + trunk.tier1_engram_proj(e_t1.to(trunk.tier1_engram_proj.weight.dtype)).to(x.dtype)

        e_0 = x
        inj_e0 = trunk.w_inj(e_0)
        state = e_0
        core_socks = trunk.config.to_bus_abi().core_hook_sockets
        sat_hits = 0
        sat_total = 0

        def _mix_socket(s_name: str, h_cur: torch.Tensor, loop_i: int) -> torch.Tensor:
            nonlocal sat_hits, sat_total
            deltas: List[torch.Tensor] = []
            for sc in (sidecar_a, sidecar_b):
                if sc is not None and sc.has_socket(s_name):
                    d_raw, _ = sc.compute_socket_delta(s_name, h_cur, e_pack=None, loop_idx=loop_i)
                    d_raw = torch.where((~bos_mask).unsqueeze(-1), d_raw, torch.zeros_like(d_raw))
                    deltas.append(d_raw)
            if not deltas:
                return h_cur
            d_sum = sum(deltas[1:], deltas[0])
            tau = clamp_map.get(s_name, 0.50)
            h_rms = torch.sqrt(h_cur.float().pow(2).mean(dim=-1) + 1e-6)
            d_rms = torch.sqrt(d_sum.float().pow(2).mean(dim=-1) + 1e-12)
            sat_hits += int((d_rms > tau * h_rms).sum().item())
            sat_total += int(d_rms.numel())
            return mixer.mix_deltas(s_name, h_cur, deltas)

        for r in range(int(num_loops)):
            state = trunk._loop_inject(state, e_0, inj_e0, use_ckpt=False)
            for c_idx, blk in enumerate(trunk.core):
                state, _ = blk(state, cos, sin, shared_kv=None, attn_mask=attn_mask)
                if c_idx < len(core_socks):
                    state = _mix_socket(core_socks[c_idx], state, r)
        for d_idx, blk in enumerate(trunk.coda):
            state, _ = blk(state, cos, sin, shared_kv=None, attn_mask=attn_mask)
            if d_idx == len(trunk.coda) - 1:
                state = _mix_socket("coda_final", state, 0)
        return trunk.w_out(trunk.final_norm(state)), float(sat_hits) / float(max(1, sat_total))

    suite_metrics: Dict[str, Dict[str, float]] = {}
    worst_solo_a_kl = 0.0
    worst_solo_b_kl = 0.0
    worst_pair_kl = 0.0
    worst_pair_nll_drift = 0.0
    max_sat = 0.0

    try:
        for s_name, batches in off_domain_suites.items():
            kl_a_list, kl_b_list, kl_p_list, dnll_p_list, sat_list = [], [], [], [], []
            for x_cpu, y_cpu in batches:
                x = x_cpu.to(device=device, dtype=torch.int64)
                y = y_cpu.to(device=device, dtype=torch.int64)
                valid = y != -100
                u0 = forward_frozen_trunk_with_sidecar(trunk, x, tier1_engram=tier1_engram, sidecar=None, num_loops=num_loops)["u_out"]
                ua = forward_frozen_trunk_with_sidecar(trunk, x, tier1_engram=tier1_engram, sidecar=sidecar_a, num_loops=num_loops)["u_out"]
                ub = forward_frozen_trunk_with_sidecar(trunk, x, tier1_engram=tier1_engram, sidecar=sidecar_b, num_loops=num_loops)["u_out"]
                up, sat_f = _run_composed_pair(x)

                kl_a = float(chunked_full_vocab_kl_loss(ua, u0, trunk.embed_tokens.weight, valid_mask=valid, chunk_size=chunk_ce_size).item())
                kl_b = float(chunked_full_vocab_kl_loss(ub, u0, trunk.embed_tokens.weight, valid_mask=valid, chunk_size=chunk_ce_size).item())
                kl_p = float(chunked_full_vocab_kl_loss(up, u0, trunk.embed_tokens.weight, valid_mask=valid, chunk_size=chunk_ce_size).item())
                nll_0 = float(chunked_factorized_ce_loss(u0, trunk.embed_tokens.weight, y, chunk_size=chunk_ce_size).item())
                nll_p = float(chunked_factorized_ce_loss(up, trunk.embed_tokens.weight, y, chunk_size=chunk_ce_size).item())

                kl_a_list.append(kl_a)
                kl_b_list.append(kl_b)
                kl_p_list.append(kl_p)
                dnll_p_list.append(nll_p - nll_0)
                sat_list.append(sat_f)

            ma = float(np.mean(kl_a_list)) if kl_a_list else 0.0
            mb = float(np.mean(kl_b_list)) if kl_b_list else 0.0
            mp = float(np.mean(kl_p_list)) if kl_p_list else 0.0
            mdp = float(np.mean(dnll_p_list)) if dnll_p_list else 0.0
            msat = float(np.max(sat_list)) if sat_list else 0.0

            suite_metrics[s_name] = {
                "solo_a_kl_nats": round(ma, 6),
                "solo_b_kl_nats": round(mb, 6),
                "pair_kl_nats": round(mp, 6),
                "pair_nll_drift_nats": round(mdp, 6),
                "pair_clamp_sat_frac": round(msat, 6),
            }
            worst_solo_a_kl = max(worst_solo_a_kl, ma)
            worst_solo_b_kl = max(worst_solo_b_kl, mb)
            worst_pair_kl = max(worst_pair_kl, mp)
            worst_pair_nll_drift = max(worst_pair_nll_drift, mdp)
            max_sat = max(max_sat, msat)
    finally:
        trunk.train(prev_t)
        sidecar_a.train(prev_a)
        sidecar_b.train(prev_b)

    passed = (
        worst_solo_a_kl <= max_worst_drift_nats
        and worst_solo_b_kl <= max_worst_drift_nats
        and worst_pair_kl <= max_worst_drift_nats
        and max_sat <= max_clamp_sat_frac
    )
    return {
        "suites": suite_metrics,
        "worst_solo_a_kl_nats": round(worst_solo_a_kl, 6),
        "worst_solo_b_kl_nats": round(worst_solo_b_kl, 6),
        "worst_pair_kl_nats": round(worst_pair_kl, 6),
        "worst_pair_nll_drift_nats": round(worst_pair_nll_drift, 6),
        "max_pair_clamp_sat_frac": round(max_sat, 6),
        "passed_multi_sidecar_gate": bool(passed),
    }


# ---------------------------------------------------------------------------
# 8. Track-2 Sidecar Mini-Tournament Runner (S0, SA, SB, SC, SD, SA+SB+SC+SD)
# ---------------------------------------------------------------------------


def run_sidecar_tournament_arm(
    arm_name: str,
    trunk: Core0LoopedTrunk,
    domain_batches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    neg_anchor_batches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    *,
    num_steps: int = 4,
    lr: float = 1e-3,
    tier2_rows_per_head: int = 128,
    num_loops: int = 2,
    chunk_ce_size: int = 128,
    device: torch.device = torch.device("cpu"),
    seed: int = 2026,
) -> Dict[str, Any]:
    """Run one Track-2 Sidecar Mini-Tournament arm (``S0, SA, SB, SC, SD, SA+SB+SC+SD``)."""
    name = arm_name.strip().upper()
    valid_names = ("S0", "SA", "SB", "SC", "SD", "SA+SB+SC+SD")
    if name not in valid_names:
        raise ValueError(f"Unknown sidecar arm {arm_name!r}; expected one of {valid_names}")

    use_sa = name in ("SA", "SA+SB+SC+SD")
    use_sb = name in ("SB", "SA+SB+SC+SD")
    use_sc = name in ("SC", "SA+SB+SC+SD")
    use_sd = name in ("SD", "SA+SB+SC+SD")

    torch.manual_seed(int(seed))
    trunk.freeze_for_sidecar(keep_tier1_engram_trainable=False)
    trunk.eval()

    # 1. Construct Sidecar (SA 4-Block Graft vs S0 Zero-Init Control)
    if use_sa:
        sidecar = Core0FourBlockGraft(
            trunk, alpha_bus=1e-2, zero_init_out=False, enable_relevance_gate=use_sb, seed=seed
        ).to(device)
    else:
        sidecar = Core0FourBlockGraft.create_zero_init_control(
            trunk, enable_relevance_gate=use_sb, seed=seed
        ).to(device)

    step0_check = verify_graft_step0_drift(
        trunk, sidecar, domain_batches[0][0].to(device), domain_batches[0][1].to(device),
        chunk_ce_size=chunk_ce_size, num_loops=num_loops,
    )

    # 2. Construct Tier-2 Engram (+ optional SC Analytical Pre-Seed strictly BEFORE SD!)
    tier2 = Tier2CartridgeEngram(
        hidden_size=trunk.config.hidden_size,
        vocab_size=trunk.config.vocab_size,
        num_heads=2,
        head_dim=16,
        rows_per_head=int(tier2_rows_per_head),
    ).to(device)

    sc_info: Optional[Dict[str, Any]] = None
    if use_sc:
        preseeder = AnalyticalTier2PreSeeder(james_stein_k=10.0, min_df_hits=2)
        sc_info = preseeder.preseed_tier2(
            trunk, tier2, domain_batches, num_loops=num_loops, chunk_ce_size=chunk_ce_size, device=device
        )

    # 3. Optional SB Pre-Cached Tap Anchor Silence (4%-5% replay vs 25% S0 replay!)
    sb_ctrl: Optional[LowReplayAnchorSilence] = None
    if use_sb:
        sb_ctrl = LowReplayAnchorSilence(replay_ratio=0.05, target_drift_nats=0.005)
        sb_ctrl.cache_neutral_taps(trunk, [b[0] for b in neg_anchor_batches], num_loops=num_loops)

    # 4. Optional SD Offline (L_0, H_0) strictly AFTER SC!
    sd_ctrl: Optional[SafeCausalResidualFocus] = None
    cached_l0_h0: List[Tuple[torch.Tensor, torch.Tensor]] = []
    if use_sd:
        sd_ctrl = SafeCausalResidualFocus()
        for bx, by in domain_batches:
            l0, h0 = sd_ctrl.extract_offline_l0_h0(
                trunk,
                bx.to(device),
                by.to(device),
                tier2_engram=(tier2 if use_sc else None),
                num_loops=num_loops,
                chunk_ce_size=chunk_ce_size,
            )
            cached_l0_h0.append((l0, h0))

    reg = StrangerSDKRegularizer(StrangerSDKConfig(p_drop=0.0, p_interf=0.0)).to(device)
    optimizer = torch.optim.AdamW(sidecar.parameters(), lr=float(lr), weight_decay=0.01)

    t0 = time.monotonic()
    dom_losses: List[float] = []
    easy_regs: List[float] = []

    for step in range(int(num_steps)):
        optimizer.zero_grad(set_to_none=True)
        tier2.zero_sparse_grad()
        b_idx = step % len(domain_batches)
        dx, dy = domain_batches[b_idx]
        dx = dx.to(device)
        dy = dy.to(device)

        out = forward_frozen_trunk_with_sidecar(
            trunk, dx, tier2_engram=tier2, sidecar=sidecar, regularizer=reg, num_loops=num_loops, return_delta_l2=True
        )
        if sd_ctrl is not None:
            l0, h0 = cached_l0_h0[b_idx]
            sd_out = sd_ctrl.compute_sidecar_loss(
                out["u_out"],
                trunk.embed_tokens.weight,
                dy,
                l0=l0,
                h0=h0,
                delta_l2_per_token=torch.full_like(l0, float(out["delta_l2"].detach().item())),
                chunk_ce_size=chunk_ce_size,
            )
            loss = sd_out["loss"]
            easy_regs.append(float(sd_out["easy_token_regression_nats"]))
        else:
            loss = chunked_factorized_ce_loss(
                out["u_out"], trunk.embed_tokens.weight, dy, chunk_size=chunk_ce_size
            )

        if sb_ctrl is not None:
            sb_res = sb_ctrl.compute_cached_tap_zero_delta_loss(sidecar, batch_idx=step, device=device)
            loss = loss + 0.1 * sb_res["loss"]
        else:
            # S0/SA/SC/SD baseline 25% hard-label Neg-Anchor replay (1 step in 4)
            if step % 4 == 0:
                nx, ny = neg_anchor_batches[step % len(neg_anchor_batches)]
                n_out = forward_frozen_trunk_with_sidecar(
                    trunk, nx.to(device), tier2_engram=tier2, sidecar=sidecar, regularizer=reg, num_loops=num_loops
                )
                n_ce = chunked_factorized_ce_loss(
                    n_out["u_out"], trunk.embed_tokens.weight, ny.to(device), chunk_size=chunk_ce_size
                )
                loss = 0.75 * loss + 0.25 * n_ce

        loss.backward()
        torch.nn.utils.clip_grad_norm_(sidecar.parameters(), max_norm=1.0)
        optimizer.step()
        tier2.step_optimizer(lr=0.05, sync_ddp=False)
        dom_losses.append(float(loss.detach().item()))

    elapsed = max(1e-6, time.monotonic() - t0)

    # Final eval: in-domain NLL, off-domain full-vocab KL, and Tier-2 counterfactual!
    sidecar.eval()
    tier2.eval()
    with torch.no_grad():
        in_nll_sum = 0.0
        for dx, dy in domain_batches:
            o = forward_frozen_trunk_with_sidecar(trunk, dx.to(device), tier2_engram=tier2, sidecar=sidecar, num_loops=num_loops)
            in_nll_sum += float(chunked_factorized_ce_loss(o["u_out"], trunk.embed_tokens.weight, dy.to(device), chunk_size=chunk_ce_size).item())
        in_nll = in_nll_sum / max(1, len(domain_batches))

        off_kl_sum = 0.0
        for nx, _ in neg_anchor_batches:
            u0 = forward_frozen_trunk_with_sidecar(trunk, nx.to(device), sidecar=None, num_loops=num_loops)["u_out"]
            us = forward_frozen_trunk_with_sidecar(trunk, nx.to(device), tier2_engram=tier2, sidecar=sidecar, num_loops=num_loops)["u_out"]
            off_kl_sum += float(chunked_full_vocab_kl_loss(us, u0, trunk.embed_tokens.weight, chunk_size=chunk_ce_size).item())
        off_kl = off_kl_sum / max(1, len(neg_anchor_batches))

    t2_cf = eval_tier2_counterfactual(
        trunk, tier2, domain_batches, sidecar=sidecar, num_loops=num_loops, chunk_ce_size=chunk_ce_size, device=device, seed=seed
    )
    return {
        "arm": name,
        "steps": int(num_steps),
        "elapsed_sec": round(elapsed, 3),
        "step0_drift": step0_check,
        "sc_preseed": sc_info,
        "sd_computed_after_sc": bool(sd_ctrl.computed_with_tier2) if sd_ctrl is not None else False,
        "final_in_domain_nll": round(in_nll, 6),
        "off_domain_full_kl_nats": round(off_kl, 6),
        "max_easy_token_regression_nats": round(max(easy_regs), 6) if easy_regs else 0.0,
        "tier2_counterfactual": t2_cf,
        "sidecar": sidecar,
        "tier2": tier2,
    }
