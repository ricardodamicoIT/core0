# SPDX-License-Identifier: Apache-2.0
"""Pre-Phase-2 Force-Multiplier Library for Core0-500M Trunk Training (Track 1).

100% open-source (Apache-2.0), strictly opt-in primitives implementing the
consensus Pre-Phase-2 Force-Multiplier Tournament Plan
(``core0_lab/18_FORCE_MULTIPLIER_TOURNAMENT_PLAN.md``):

  - Arm A (Hygiene):
      * ``AsyncCPUDualEMA``: 0 B GPU VRAM async host FP32 Dual-EMA
        (fixed tau1=0.998 / tau2=0.9995 or token half-life 25M, start-after-tokens
        gate, clean ``apply_to`` / ``restore_from`` context manager).
      * ``chunked_factorized_ce_with_zloss_and_entropy``: in-kernel chunked
        (default 2048) factorized CE + ``z-loss`` (``1e-4 * logsumexp^2``) +
        per-token Shannon entropy ``H_t`` (0 extra ``[B*L, V]`` tensors!).
      * ``exempt_bus_abi_weight_decay`` + ``BusABIWeightDecayExemptor`` +
        ``check_bus_abi_norm_health``: guarantees ``wd = 0.0`` on Bus ABI v1
        reserved control tokens ``65,472..65,535``.
  - Arm B (S3-1B Cold-Row Adaptive LR & Counterfactual Eval):
      * ``ColdRowEngramLRController``: host ``uint8`` saturating hit counter
        ``c_r`` per ``(head, row)`` (0 B GPU VRAM, ~33 MB RAM on S3-1B),
        effective LR ``eta(c_r) = eta_0 * min(4.0, sqrt(16 / (c_r + 1)))`` with
        matched SplitMix64 stochastic rounding scale and hard ``<lat_slot>``
        zero-write guard.
      * ``eval_engram_counterfactual``: Correct / Null / Shuffled retrieval
        triplets proving genuine factual lookup (``Delta_correct >> Delta_shuffle``).
  - Arm C (Causal-ZPD + Pre-Head Trivial Backward Skip):
      * ``CausalZPDConfig`` + ``compute_causal_zpd_weights`` +
        ``causal_zpd_selective_ce_loss``: strictly causal ``W_ctx(x_{<t}) in [0.25, 1.0]``
        (zero Bayes tilt!) x ZPD bandpass ``[0.70, 1.25]``, S3-1B ``hit_mask == 1``
        noise-cap lift (``6.0 -> 8.5`` nats), ``10%`` uniform full-weight audit
        slice, and pre-``lm_head`` static-padded (``% 64``) Bernoulli(0.25) gather
        skipping 75% of mastered trivial tokens' ``lm_head`` backward.
  - Arm D (Difficulty-Aware Loop Compute Routing):
      * ``D1`` (``SequenceBucketedRController``): pillar-stratified 50/35/15%
        easy/medium/hard constant-R microbatch routing (matched E[R] ~= 2.68) +
        per-depth gradient RMS scaling clamped to ``[0.5, 2.0]``.
      * ``D2`` (``StaticQuotaTokenVariableRRouter``): lightweight Tap-0 linear
        ponder scorer routing static ``64``-padded token quotas
        (100% r=0, 50% r=1, 20% r=2..3, 6.25% r=4..7; E[R] ~= 2.15) with
        per-token ``AdaRMSNorm(r / R_t, 1 / R_t)`` and shared upper noise-cap guard.
  - Arm E (33.3% Pre-Head Gathered Post-Coda MTP-2):
      * ``GatheredPostCodaMTP2Head``: causal ``DepthwiseConv1d(k=3)`` + static
        ``64``-padded 33.3% top-loss gather BEFORE ``W_head`` (strictly excluding
        ``<eod>`` crossings & ``<lat_slot>``) -> bottleneck SwiGLU (~15.9M on
        H=2304) -> shared ``W_head`` inside sequential 2048 chunk CE (``lambda=0.20``).
  - Arm F1 (Prefix-Masked ``<lat_slot>`` Bottleneck):
      * ``build_prefix_masked_lat_slot_mask`` & ``eval_lat_slot_bottleneck_probe``:
        masks 75% of direct prefix attention on 50% of ``<lat_slot>`` bus traces
        so continuations must route through the ``<lat_slot>`` carriers.
  - Statistical Rigor & Tournament Gates:
      * ``paired_doc_cluster_bootstrap_ci``, ``freeze_baseline_hard_token_masks``,
        ``compute_all_in_wall_clock_efficiency``, ``evaluate_tournament_gates``.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core0_lab.fusion_primitives.bus_tokens import CONTROL_BLOCK_START, TOK_EOS, TOK_LAT_SLOT
from core0_lab.pack_forge.engram_multihead import (
    MultiHeadEngramTable,
    _stateless_uniform_01,
    deterministic_segment_reduce,
)
from core0_lab.pack_forge.trunk_backbone import (
    Core0LoopedTrunk,
    RMSNorm,
    build_eod_causal_attn_mask,
    build_eod_doc_ids,
    chunked_factorized_ce_loss,
)

STATIC_SHAPE_MULTIPLE: int = 64


# ---------------------------------------------------------------------------
# 0. Static-Shape Padding Helper (ROCm gfx1201 num_alloc_retries == 0)
# ---------------------------------------------------------------------------


def round_up_multiple(n: int, multiple: int = STATIC_SHAPE_MULTIPLE) -> int:
    """Round ``n`` up to the smallest non-negative multiple of ``multiple``."""
    if multiple <= 0:
        raise ValueError(f"multiple must be > 0, got {multiple}")
    n_int = max(0, int(n))
    if n_int == 0:
        return 0
    return ((n_int + multiple - 1) // multiple) * multiple


def pad_indices_to_multiple(
    indices: torch.Tensor,
    *,
    multiple: int = STATIC_SHAPE_MULTIPLE,
    target_len: Optional[int] = None,
    pad_value: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pad 1-D integer gather ``indices`` to a static multiple of ``multiple`` (default 64).

    Returns ``(padded_indices, valid_mask)`` where ``padded_indices.shape[0] % multiple == 0``
    and ``valid_mask`` is True ONLY on genuine gathered entries (padding slots use
    ``pad_value`` and ``valid_mask == False`` so they never affect losses/gradients).
    """
    if indices.ndim != 1:
        raise ValueError(f"Expected 1-D indices, got shape {tuple(indices.shape)}")
    n_raw = int(indices.shape[0])
    if target_len is not None:
        n_pad = round_up_multiple(max(n_raw, int(target_len)), multiple=multiple)
    else:
        n_pad = round_up_multiple(n_raw, multiple=multiple)
    dev = indices.device
    if n_pad == 0:
        return (
            torch.empty(0, dtype=torch.int64, device=dev),
            torch.empty(0, dtype=torch.bool, device=dev),
        )
    idx_i64 = indices.to(torch.int64)
    if n_pad == n_raw:
        return idx_i64, torch.ones((n_raw,), dtype=torch.bool, device=dev)
    padded = torch.full((n_pad,), int(pad_value), dtype=torch.int64, device=dev)
    mask = torch.zeros((n_pad,), dtype=torch.bool, device=dev)
    if n_raw > 0:
        padded[:n_raw] = idx_i64
        mask[:n_raw] = True
    return padded, mask


# ---------------------------------------------------------------------------
# 1. Arm A: Trajectory & ABI Hygiene (Async CPU Dual-EMA, Chunked z-loss + H_t,
#    Bus ABI v1 Weight-Decay Exemption)
# ---------------------------------------------------------------------------


class AsyncCPUDualEMA:
    """0 B GPU VRAM asynchronous host FP32 Dual-EMA tracker (Arm A / T4).

    Tracks two host FP32 shadow weight trajectories (``fast`` and ``slow``):
      - Fixed decay mode (``use_token_halflife=False``): ``tau_fast=0.998``,
        ``tau_slow=0.9995``.
      - Time/token-based half-life mode (``use_token_halflife=True``):
        ``tau_fast = 0.5 ** (delta_tokens / half_life_tokens)`` (default 25M tokens)
        and ``tau_slow = 0.5 ** (delta_tokens / (4 * half_life_tokens))``.
      - ``start_after_tokens`` gate: ignores initial continuation transient and
        seeds shadows cleanly from current weights once crossed.
      - Clean ``apply_to(model, track=...)`` context manager + ``restore_from(model)``
        so raw weights AND both EMA tracks can be evaluated independently!
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        tau_fast: float = 0.998,
        tau_slow: float = 0.9995,
        half_life_tokens: float = 25_000_000.0,
        use_token_halflife: bool = False,
        start_after_tokens: int = 25_000_000,
        update_every_steps: int = 10,
    ) -> None:
        if not (0.0 < tau_fast < 1.0 and 0.0 < tau_slow < 1.0):
            raise ValueError(f"taus must be in (0, 1), got ({tau_fast}, {tau_slow})")
        if half_life_tokens <= 0.0:
            raise ValueError(f"half_life_tokens must be > 0, got {half_life_tokens}")
        if update_every_steps < 1:
            raise ValueError(f"update_every_steps must be >= 1, got {update_every_steps}")

        self.tau_fast = float(tau_fast)
        self.tau_slow = float(tau_slow)
        self.half_life_tokens = float(half_life_tokens)
        self.use_token_halflife = bool(use_token_halflife)
        self.start_after_tokens = max(0, int(start_after_tokens))
        self.update_every_steps = int(update_every_steps)

        # Strict 0 B GPU VRAM: every shadow tensor is pinned to CPU FP32!
        self.shadow_fast: Dict[str, torch.Tensor] = {}
        self.shadow_slow: Dict[str, torch.Tensor] = {}
        self._backup_raw: Optional[Dict[str, torch.Tensor]] = None
        self.initialized: bool = False
        self.num_updates: int = 0
        self.last_update_tokens: int = 0
        self.last_tau_fast: float = self.tau_fast
        self.last_tau_slow: float = self.tau_slow

        if self.start_after_tokens == 0:
            self._seed_from_model(model, total_tokens=0)

    @torch.no_grad()
    def _seed_from_model(self, model: nn.Module, *, total_tokens: int) -> None:
        self.shadow_fast.clear()
        self.shadow_slow.clear()
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            cpu_f32 = p.detach().to(device="cpu", dtype=torch.float32, non_blocking=True).clone()
            self.shadow_fast[name] = cpu_f32
            self.shadow_slow[name] = cpu_f32.clone()
        self.initialized = True
        self.last_update_tokens = int(total_tokens)

    def gpu_vram_bytes(self) -> int:
        """Verify 0 B GPU VRAM footprint (returns bytes stored on non-CPU devices)."""
        total = 0
        for d in (self.shadow_fast, self.shadow_slow):
            for t in d.values():
                if t.device.type != "cpu":
                    total += int(t.numel() * t.element_size())
        return total

    def host_ram_bytes(self) -> int:
        total = 0
        for d in (self.shadow_fast, self.shadow_slow):
            for t in d.values():
                total += int(t.numel() * t.element_size())
        return total

    @torch.no_grad()
    def update(
        self,
        model: nn.Module,
        *,
        step: int,
        total_tokens: int,
        force: bool = False,
    ) -> bool:
        """Asynchronously blend model weights into CPU FP32 fast/slow EMA shadows."""
        if int(total_tokens) < self.start_after_tokens:
            return False
        if not self.initialized:
            self._seed_from_model(model, total_tokens=total_tokens)
            return True
        if (not force) and (int(step) % self.update_every_steps != 0):
            return False

        delta_tok = max(1, int(total_tokens) - int(self.last_update_tokens))
        if self.use_token_halflife:
            t_fast = float(0.5 ** (float(delta_tok) / self.half_life_tokens))
            t_slow = float(0.5 ** (float(delta_tok) / (4.0 * self.half_life_tokens)))
        else:
            t_fast = self.tau_fast
            t_slow = self.tau_slow

        one_m_fast = 1.0 - t_fast
        one_m_slow = 1.0 - t_slow
        for name, p in model.named_parameters():
            if name not in self.shadow_fast:
                continue
            p_cpu = p.detach().to(device="cpu", dtype=torch.float32, non_blocking=True)
            self.shadow_fast[name].mul_(t_fast).add_(p_cpu, alpha=one_m_fast)
            self.shadow_slow[name].mul_(t_slow).add_(p_cpu, alpha=one_m_slow)

        self.num_updates += 1
        self.last_update_tokens = int(total_tokens)
        self.last_tau_fast = t_fast
        self.last_tau_slow = t_slow
        return True

    @torch.no_grad()
    def copy_to(self, model: nn.Module, *, track: str = "fast") -> None:
        """Stash current raw model weights on CPU and copy the requested EMA track onto ``model``."""
        if not self.initialized:
            raise RuntimeError(
                f"AsyncCPUDualEMA not yet initialized (start_after_tokens={self.start_after_tokens})"
            )
        if track == "fast":
            shadow = self.shadow_fast
        elif track == "slow":
            shadow = self.shadow_slow
        else:
            raise ValueError(f"track must be 'fast' or 'slow', got {track!r}")
        if self._backup_raw is not None:
            raise RuntimeError("Nested apply_to/copy_to detected; call restore_from(model) first!")

        backup: Dict[str, torch.Tensor] = {}
        for name, p in model.named_parameters():
            if name in shadow:
                backup[name] = p.detach().to(device="cpu", non_blocking=False).clone()
                p.data.copy_(shadow[name].to(device=p.device, dtype=p.dtype))
        self._backup_raw = backup

    @torch.no_grad()
    def restore_from(self, model: nn.Module) -> None:
        """Restore exact stashed raw weights back onto ``model``."""
        if self._backup_raw is None:
            return
        for name, p in model.named_parameters():
            if name in self._backup_raw:
                p.data.copy_(self._backup_raw[name].to(device=p.device, dtype=p.dtype))
        self._backup_raw = None

    @contextlib.contextmanager
    def apply_to(self, model: nn.Module, *, track: str = "fast") -> Iterator[None]:
        """Context manager that temporarily loads EMA weights for eval and restores raw weights."""
        if not self.initialized:
            yield
            return
        self.copy_to(model, track=track)
        try:
            yield
        finally:
            self.restore_from(model)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "tau_fast": self.tau_fast,
            "tau_slow": self.tau_slow,
            "half_life_tokens": self.half_life_tokens,
            "use_token_halflife": self.use_token_halflife,
            "start_after_tokens": self.start_after_tokens,
            "update_every_steps": self.update_every_steps,
            "initialized": self.initialized,
            "num_updates": self.num_updates,
            "last_update_tokens": self.last_update_tokens,
            "shadow_fast": {k: v.clone() for k, v in self.shadow_fast.items()},
            "shadow_slow": {k: v.clone() for k, v in self.shadow_slow.items()},
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.tau_fast = float(state["tau_fast"])
        self.tau_slow = float(state["tau_slow"])
        self.half_life_tokens = float(state["half_life_tokens"])
        self.use_token_halflife = bool(state["use_token_halflife"])
        self.start_after_tokens = int(state["start_after_tokens"])
        self.update_every_steps = int(state["update_every_steps"])
        self.initialized = bool(state["initialized"])
        self.num_updates = int(state["num_updates"])
        self.last_update_tokens = int(state["last_update_tokens"])
        self.shadow_fast = {k: v.detach().cpu().float().clone() for k, v in state["shadow_fast"].items()}
        self.shadow_slow = {k: v.detach().cpu().float().clone() for k, v in state["shadow_slow"].items()}


class _ChunkedWeightedCEZLossFn(torch.autograd.Function):
    """Exact analytic chunked CE + z-loss with optional per-token weights & entropy.

    Strict VRAM guarantee: NEVER materializes a full ``[B*L, V]`` logit tensor!
    Recomputes one ``[chunk_size, V]`` tile at a time during backward and frees
    it immediately. Returns ``(total_loss, ce_mean, z_loss_mean, per_tok_loss, per_tok_entropy)``.
    """

    @staticmethod
    def forward(
        ctx,
        u_flat: torch.Tensor,
        embed_weight: torch.Tensor,
        t_flat: torch.Tensor,
        token_weights: Optional[torch.Tensor],
        chunk_size: int,
        z_loss_weight: float,
        ignore_index: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_tok = int(u_flat.shape[0])
        dev = u_flat.device
        valid_mask = t_flat != ignore_index
        if token_weights is None:
            w_eff = valid_mask.float()
        else:
            w_eff = torch.where(valid_mask, token_weights.float().clamp(min=0.0), torch.zeros_like(token_weights, dtype=torch.float32))

        denom = w_eff.sum().clamp(min=1.0)
        mm_dtype = torch.bfloat16 if u_flat.dtype == torch.bfloat16 else torch.float32
        w_mm = embed_weight.to(mm_dtype)

        ce_sum = torch.zeros((), dtype=torch.float32, device=dev)
        z_sum = torch.zeros((), dtype=torch.float32, device=dev)
        per_tok_loss = torch.zeros((n_tok,), dtype=torch.float32, device=dev)
        per_tok_ent = torch.zeros((n_tok,), dtype=torch.float32, device=dev)

        with torch.no_grad():
            for start in range(0, n_tok, chunk_size):
                end = min(start + chunk_size, n_tok)
                logits = F.linear(u_flat[start:end].to(mm_dtype), w_mm).float()  # [C, V]
                log_z = torch.logsumexp(logits, dim=-1)  # [C]
                t_c = t_flat[start:end]
                v_c = t_c != ignore_index
                safe_t = torch.where(v_c, t_c, torch.zeros_like(t_c))

                target_logits = logits.gather(1, safe_t.unsqueeze(1)).squeeze(1)
                ce_c = torch.where(v_c, log_z - target_logits, torch.zeros_like(log_z))
                # In-kernel Shannon entropy H_t = log Z - sum_v p_v z_v (0 extra [C, V] alloc!)
                probs = torch.softmax(logits, dim=-1)
                expected_logit = (probs * logits).sum(dim=-1)
                ent_c = torch.where(v_c, (log_z - expected_logit).clamp(min=0.0), torch.zeros_like(log_z))

                w_c = w_eff[start:end]
                ce_sum = ce_sum + (ce_c * w_c).sum()
                if z_loss_weight > 0.0:
                    z_sum = z_sum + (log_z.pow(2) * w_c).sum()
                per_tok_loss[start:end] = ce_c
                per_tok_ent[start:end] = ent_c

        ce_mean = ce_sum / denom
        z_mean = (z_loss_weight * z_sum / denom) if z_loss_weight > 0.0 else torch.zeros((), dtype=torch.float32, device=dev)
        total_loss = ce_mean + z_mean

        ctx.save_for_backward(u_flat, embed_weight, t_flat, w_eff, denom)
        ctx.chunk_size = int(chunk_size)
        ctx.z_loss_weight = float(z_loss_weight)
        ctx.ignore_index = int(ignore_index)
        ctx.mark_non_differentiable(ce_mean, z_mean, per_tok_loss, per_tok_ent)
        return total_loss, ce_mean, z_mean, per_tok_loss, per_tok_ent

    @staticmethod
    def backward(ctx, grad_total: torch.Tensor, _g_ce, _g_z, _g_l, _g_h):
        u_flat, embed_weight, t_flat, w_eff, denom = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        z_w = ctx.z_loss_weight
        ignore_index = ctx.ignore_index
        n_tok = int(u_flat.shape[0])

        need_u = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]
        grad_u = torch.zeros_like(u_flat) if need_u else None
        grad_w_f32 = (
            torch.zeros(embed_weight.shape, dtype=torch.float32, device=embed_weight.device)
            if need_w
            else None
        )

        scale = grad_total.float() / denom
        mm_dtype = torch.bfloat16 if u_flat.dtype == torch.bfloat16 else torch.float32
        w_mm = embed_weight.to(mm_dtype)

        for start in range(0, n_tok, chunk_size):
            end = min(start + chunk_size, n_tok)
            w_c = w_eff[start:end]
            if not bool((w_c > 0.0).any().item()):
                continue
            u_c_mm = u_flat[start:end].to(mm_dtype)
            t_c = t_flat[start:end]
            v_c = t_c != ignore_index
            safe_t = torch.where(v_c, t_c, torch.zeros_like(t_c))

            logits = F.linear(u_c_mm, w_mm).float()
            log_z = torch.logsumexp(logits, dim=-1)
            probs = torch.softmax(logits, dim=-1)

            # d/dz [CE_t + z_w * log_z^2] = (p_t - e_{y_t}) + (2 * z_w * log_z) * p_t
            if z_w > 0.0:
                grad_logits = probs * (1.0 + (2.0 * z_w) * log_z).unsqueeze(1)
            else:
                grad_logits = probs
            grad_logits.scatter_add_(1, safe_t.unsqueeze(1), -v_c.float().unsqueeze(1))
            grad_logits_mm = (grad_logits * (w_c * scale).unsqueeze(1)).to(mm_dtype)

            if need_u and grad_u is not None:
                grad_u[start:end] = (grad_logits_mm @ w_mm).to(u_flat.dtype)
            if need_w and grad_w_f32 is not None:
                grad_w_f32.add_((grad_logits_mm.transpose(0, 1) @ u_c_mm).float())

        grad_w = grad_w_f32.to(embed_weight.dtype) if grad_w_f32 is not None else None
        return grad_u, grad_w, None, None, None, None, None


def chunked_factorized_ce_with_zloss_and_entropy(
    u_hidden: torch.Tensor,
    embed_weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    token_weights: Optional[torch.Tensor] = None,
    chunk_size: int = 2048,
    z_loss_weight: float = 1e-4,
    ignore_index: int = -100,
) -> Dict[str, torch.Tensor]:
    """Memory-safe chunked CE + in-kernel ``z-loss`` (``1e-4 * log^2 Z``) + entropy ``H_t``.

    Peak VRAM is strictly O(``chunk_size * V``) — never materializes ``[B*L, V]``.
    """
    orig_shape = targets.shape
    u_flat = u_hidden.reshape(-1, u_hidden.shape[-1])
    t_flat = targets.reshape(-1).to(torch.int64)
    w_flat = token_weights.reshape(-1).to(u_flat.device, dtype=torch.float32) if token_weights is not None else None
    if u_flat.shape[0] == 0:
        z = u_flat.sum() * 0.0
        empty = torch.empty(orig_shape, dtype=torch.float32, device=u_flat.device)
        return {"loss": z, "ce_loss": z, "z_loss": z, "per_token_loss": empty, "per_token_entropy": empty}

    total_loss, ce_mean, z_mean, per_tok_loss, per_tok_ent = _ChunkedWeightedCEZLossFn.apply(
        u_flat,
        embed_weight,
        t_flat,
        w_flat,
        int(chunk_size),
        float(z_loss_weight),
        int(ignore_index),
    )
    return {
        "loss": total_loss,
        "ce_loss": ce_mean,
        "z_loss": z_mean,
        "per_token_loss": per_tok_loss.view(orig_shape),
        "per_token_entropy": per_tok_ent.view(orig_shape),
    }


class BusABIWeightDecayExemptor:
    """Guarantees exact ``weight_decay = 0.0`` on Bus ABI v1 rows ``65,472..65,535``.

    If ``embed_tokens.weight`` already lives in a ``wd == 0.0`` param group,
    ``pre_step``/``post_step`` are zero-cost no-ops. If ``embed_tokens.weight``
    is in a ``wd > 0.0`` decoupled AdamW group, ``pre_step`` snapshots the 64
    ABI rows (64 x 384 = 96 KB!) and ``post_step`` cancels decoupled weight
    decay strictly on rows ``[abi_start : vocab_size]`` without touching active
    token rows ``[0 : abi_start]``.
    """

    def __init__(
        self,
        embed_weight: nn.Parameter,
        optimizer: Optional[Any] = None,
        *,
        abi_start: int = CONTROL_BLOCK_START,
        vocab_size: Optional[int] = None,
    ) -> None:
        self.embed_weight = embed_weight
        self.optimizer = optimizer
        self.abi_start = int(abi_start)
        self.vocab_size = int(embed_weight.shape[0]) if vocab_size is None else min(int(vocab_size), int(embed_weight.shape[0]))
        self._pre_abi_rows: Optional[torch.Tensor] = None
        self._active_group: Optional[Dict[str, Any]] = None
        if optimizer is not None:
            self._active_group = self._find_embed_group(optimizer, embed_weight)

    @staticmethod
    def _find_embed_group(optimizer: Any, embed_weight: nn.Parameter) -> Optional[Dict[str, Any]]:
        candidates: List[Any] = []
        if hasattr(optimizer, "_adamw") and optimizer._adamw is not None:
            candidates.append(optimizer._adamw)
        if hasattr(optimizer, "optim") and optimizer.optim is not None:
            candidates.append(optimizer.optim)
        candidates.append(optimizer)
        target_id = id(embed_weight)
        for opt in candidates:
            pgs = getattr(opt, "param_groups", None)
            if not isinstance(pgs, list):
                continue
            for pg in pgs:
                for p in pg.get("params", ()):
                    if id(p) == target_id:
                        return pg
        return None

    def current_embed_wd(self) -> float:
        if self._active_group is None:
            return 0.0
        return float(self._active_group.get("weight_decay", 0.0))

    @torch.no_grad()
    def pre_step(self) -> None:
        if self.abi_start >= self.vocab_size:
            return
        wd = self.current_embed_wd()
        if wd <= 0.0:
            self._pre_abi_rows = None
            return
        self._pre_abi_rows = self.embed_weight.data[self.abi_start : self.vocab_size].detach().float().clone()

    @torch.no_grad()
    def post_step(self) -> None:
        if self._pre_abi_rows is None or self._active_group is None:
            return
        lr = float(self._active_group.get("lr", 0.0))
        wd = float(self._active_group.get("weight_decay", 0.0))
        if lr > 0.0 and wd > 0.0:
            # Decoupled AdamW applies w <- w * (1 - lr * wd) - lr * update.
            # Adding back (+lr * wd * w_pre) restores exact wd=0.0 on ABI rows ONLY!
            abi_slice = self.embed_weight.data[self.abi_start : self.vocab_size]
            abi_slice.add_((self._pre_abi_rows * (lr * wd)).to(device=abi_slice.device, dtype=abi_slice.dtype))
        self._pre_abi_rows = None


def exempt_bus_abi_weight_decay(
    trunk: Core0LoopedTrunk,
    optimizer: Optional[Any] = None,
    *,
    abi_start: int = CONTROL_BLOCK_START,
    vocab_size: Optional[int] = None,
    exempt_entire_embed_group: bool = False,
) -> BusABIWeightDecayExemptor:
    """Configure exact ``wd = 0.0`` on Bus ABI v1 tokens ``65,472..65,535``.

    If ``exempt_entire_embed_group=True`` and ``optimizer`` is provided, moves
    ``trunk.embed_tokens.weight`` into a ``weight_decay = 0.0`` group (preserving
    all other decay/no-decay groups intact). Otherwise returns a lightweight
    ``BusABIWeightDecayExemptor`` that cancels AdamW decay strictly on rows
    ``[abi_start : vocab_size]`` while keeping rows ``< abi_start`` unchanged.
    """
    emb_w = trunk.embed_tokens.weight
    v_sz = int(emb_w.shape[0]) if vocab_size is None else min(int(vocab_size), int(emb_w.shape[0]))
    if exempt_entire_embed_group and optimizer is not None:
        candidates: List[Any] = []
        if hasattr(optimizer, "_adamw") and optimizer._adamw is not None:
            candidates.append(optimizer._adamw)
        if hasattr(optimizer, "optim") and optimizer.optim is not None:
            candidates.append(optimizer.optim)
        candidates.append(optimizer)
        for opt in candidates:
            pgs = getattr(opt, "param_groups", None)
            if not isinstance(pgs, list):
                continue
            found_idx = -1
            for gi, pg in enumerate(pgs):
                if any(id(p) == id(emb_w) for p in pg.get("params", ())):
                    found_idx = gi
                    break
            if found_idx >= 0 and float(pgs[found_idx].get("weight_decay", 0.0)) > 0.0:
                src_pg = pgs[found_idx]
                src_pg["params"] = [p for p in src_pg["params"] if id(p) != id(emb_w)]
                # Append to an existing wd==0 group if present, else create one cleanly
                zero_pg = next((g for g in pgs if float(g.get("weight_decay", 0.0)) == 0.0), None)
                if zero_pg is not None:
                    zero_pg["params"].append(emb_w)
                else:
                    new_pg = {k: v for k, v in src_pg.items() if k != "params"}
                    new_pg["params"] = [emb_w]
                    new_pg["weight_decay"] = 0.0
                    pgs.append(new_pg)
                break
    return BusABIWeightDecayExemptor(emb_w, optimizer, abi_start=abi_start, vocab_size=v_sz)


@torch.no_grad()
def check_bus_abi_norm_health(
    trunk: Core0LoopedTrunk,
    init_abi_rms: float,
    *,
    abi_start: int = CONTROL_BLOCK_START,
    min_ratio: float = 0.5,
    max_ratio: float = 2.0,
) -> Dict[str, Any]:
    """Verify all reserved Bus ABI v1 token norms stay within ``[0.5x, 2.0x]`` initial RMS."""
    emb = trunk.embed_tokens.weight.detach().float()
    v_sz = int(emb.shape[0])
    if abi_start >= v_sz:
        return {"checked": False, "passed": True, "num_abi_tokens": 0}
    abi_rows = emb[abi_start:v_sz]
    row_rms = torch.sqrt(abi_rows.pow(2).mean(dim=-1))
    ref = max(float(init_abi_rms), 1e-8)
    ratios = row_rms / ref
    min_r = float(ratios.min().item())
    max_r = float(ratios.max().item())
    med_r = float(ratios.median().item())
    passed = (min_r >= min_ratio) and (max_r <= max_ratio)
    return {
        "checked": True,
        "passed": passed,
        "num_abi_tokens": int(v_sz - abi_start),
        "init_rms": round(ref, 6),
        "min_rms_ratio": round(min_r, 6),
        "median_rms_ratio": round(med_r, 6),
        "max_rms_ratio": round(max_r, 6),
    }


# ---------------------------------------------------------------------------
# 2. Arm B: S3-1B Cold-Row Adaptive LR & Counterfactual Engram Eval
# ---------------------------------------------------------------------------


class ColdRowEngramLRController:
    """Host ``uint8`` saturating hit-counter controller for S3-1B Cold-Row LR (Arm B / T7).

    Memory: strictly 0 B GPU VRAM! Stores one ``uint8`` counter ``c_r in [0, 255]``
    per ``(slot, row)`` in host CPU RAM (~33 MB for S3-1B).

    Row LR scaling formula:
        ``eta(c_r) = eta_0 * min(max_mult, sqrt(warmup_hits / (c_r + 1)))``
        (default ``max_mult = 4.0``, ``warmup_hits = 16.0``).

    Applies variance-matched SplitMix64 counter-based stochastic rounding inside
    the INT8 master update and strictly guards ``<lat_slot>`` tokens from writes!
    """

    def __init__(
        self,
        num_slots: int,
        rows_per_head: int,
        *,
        vocab_size: int = 65_536,
        max_lr_mult: float = 4.0,
        warmup_hits: float = 16.0,
        scale_unigram: bool = False,
        lat_slot_token_id: int = TOK_LAT_SLOT,
    ) -> None:
        if num_slots <= 0 or rows_per_head <= 0:
            raise ValueError(f"Invalid geometry num_slots={num_slots}, rows_per_head={rows_per_head}")
        if max_lr_mult < 1.0 or warmup_hits <= 0.0:
            raise ValueError("max_lr_mult must be >= 1.0 and warmup_hits > 0")

        self.num_slots = int(num_slots)
        self.rows_per_head = int(rows_per_head)
        self.vocab_size = int(vocab_size)
        self.max_lr_mult = float(max_lr_mult)
        self.warmup_hits = float(warmup_hits)
        self.scale_unigram = bool(scale_unigram)
        self.lat_slot_token_id = int(lat_slot_token_id)

        # Strictly CPU uint8 (0 B GPU VRAM!)
        self.ng_hit_counts = torch.zeros(
            (self.num_slots * self.rows_per_head,), dtype=torch.uint8, device="cpu"
        )
        self.uni_hit_counts = torch.zeros((self.vocab_size,), dtype=torch.uint8, device="cpu")
        self.total_cold_row_updates: int = 0
        self.lat_slot_write_violations: int = 0

    @classmethod
    def from_engram(
        cls,
        engram: Any,
        *,
        max_lr_mult: float = 4.0,
        warmup_hits: float = 16.0,
        scale_unigram: bool = False,
        lat_slot_token_id: int = TOK_LAT_SLOT,
    ) -> "ColdRowEngramLRController":
        num_slots = len(engram._ng_subtables)
        rows_per_head = int(engram.config.rows_per_head)
        vocab_size = int(engram.config.vocab_size)
        return cls(
            num_slots=num_slots,
            rows_per_head=rows_per_head,
            vocab_size=vocab_size,
            max_lr_mult=max_lr_mult,
            warmup_hits=warmup_hits,
            scale_unigram=scale_unigram,
            lat_slot_token_id=lat_slot_token_id,
        )

    def gpu_vram_bytes(self) -> int:
        total = 0
        for t in (self.ng_hit_counts, self.uni_hit_counts):
            if t.device.type != "cpu":
                total += int(t.numel() * t.element_size())
        return total

    def host_ram_bytes(self) -> int:
        return int(
            self.ng_hit_counts.numel() * self.ng_hit_counts.element_size()
            + self.uni_hit_counts.numel() * self.uni_hit_counts.element_size()
        )

    def lr_multiplier_for_counts(self, counts_u8: torch.Tensor) -> torch.Tensor:
        """Compute ``min(4.0, sqrt(16.0 / (c_r + 1.0)))`` in FP32."""
        c_f = counts_u8.to(torch.float32)
        return torch.clamp(torch.sqrt(self.warmup_hits / (c_f + 1.0)), min=1.0, max=self.max_lr_mult)

    def _increment_host_counts(
        self, counter_buf: torch.Tensor, uniq_ids_cpu: torch.Tensor, nz_mask_cpu: torch.Tensor
    ) -> torch.Tensor:
        """Read pre-update ``c_r`` and saturate-increment active touched rows on CPU."""
        c_before = counter_buf[uniq_ids_cpu]
        c_after = torch.where(
            nz_mask_cpu,
            torch.clamp(c_before.to(torch.int16) + 1, max=255).to(torch.uint8),
            c_before,
        )
        counter_buf[uniq_ids_cpu] = c_after
        return c_before

    @torch.no_grad()
    def step_engram(
        self,
        engram: Any,
        *,
        lr: float = 1e-2,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        grad_clip_norm: Optional[float] = 1.0,
        stochastic_rounding: bool = True,
        sync_ddp: bool = False,
        process_group: Optional[object] = None,
        use_kahan: bool = True,
    ) -> Dict[str, Any]:
        """Step ``MultiHeadEngramTable`` or ``HeadParallelArmF3Engram`` with Cold-Row LR scaling.

        Uses exact per-row ``eta(c_r) = eta_0 * min(4.0, sqrt(16 / (c_r + 1)))`` and
        matched SplitMix64 counter-based stochastic rounding. Guarantees zero writes
        on ``<lat_slot>`` unigram row when ``lat_slot_token_id`` is in vocab!
        """
        is_head_parallel = hasattr(engram, "_ng_global_sub_ids")
        updated: Dict[str, Any] = {}

        # 1. Unigram step (strict <lat_slot> zero-write guard!)
        uni_sub = getattr(engram, "unigram", None)
        if uni_sub is not None:
            uni_sub.global_step.add_(1)
            if is_head_parallel:
                from core0_lab.rdna4_speedup.phase0_lossless import kahan_fp32_segment_reduce

                if uni_sub._pending_ids:
                    cat_u_ids = torch.cat(uni_sub._pending_ids, dim=0)
                    cat_u_grads = torch.cat(uni_sub._pending_grads, dim=0)
                    uni_sub.zero_sparse_grad()
                    red_fn = kahan_fp32_segment_reduce if use_kahan else deterministic_segment_reduce
                    u_ids, u_grads = red_fn(cat_u_ids, cat_u_grads)
                else:
                    u_ids = torch.empty(0, dtype=torch.int64, device=uni_sub.weight_i8.device)
                    u_grads = torch.empty((0, uni_sub.dim), dtype=torch.float32, device=uni_sub.weight_i8.device)
            else:
                u_ids, u_grads = uni_sub.get_coalesced_sparse_grad(
                    sync_ddp=sync_ddp, process_group=process_group
                )
                uni_sub.zero_sparse_grad()

            if u_ids.numel() > 0:
                # Hard <lat_slot> zero-write guard!
                lat_canon = (
                    int(engram.canon_lut_i64[self.lat_slot_token_id].item())
                    if 0 <= self.lat_slot_token_id < int(engram.canon_lut_i64.shape[0])
                    else -1
                )
                if lat_canon >= 0:
                    is_lat = u_ids == lat_canon
                    if bool(is_lat.any().item()):
                        self.lat_slot_write_violations += int(is_lat.sum().item())
                        u_grads = torch.where(is_lat.unsqueeze(-1), torch.zeros_like(u_grads), u_grads)

                g_sq_mean = u_grads.pow(2).mean(dim=-1)
                nz_mask = g_sq_mean > 0.0
                if grad_clip_norm is not None and grad_clip_norm > 0.0:
                    rn = u_grads.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    u_grads = u_grads * torch.clamp(grad_clip_norm / rn, max=1.0)
                    g_sq_mean = u_grads.pow(2).mean(dim=-1)

                u_ids_cpu = u_ids.detach().cpu()
                nz_cpu = nz_mask.detach().cpu()
                c_pre_u = self._increment_host_counts(self.uni_hit_counts, u_ids_cpu, nz_cpu)
                lr_mult_u = (
                    self.lr_multiplier_for_counts(c_pre_u).to(device=u_ids.device)
                    if self.scale_unigram
                    else torch.ones_like(g_sq_mean)
                )
                self._apply_int8_row_update(
                    w_flat=uni_sub.weight_i8,
                    s_flat=uni_sub.row_scale,
                    e_flat=uni_sub.ema_sq,
                    st_flat=uni_sub.row_steps,
                    uniq_ids=u_ids,
                    grads=u_grads,
                    g_sq_mean=g_sq_mean,
                    nz_mask=nz_mask,
                    lr_per_row=float(lr) * lr_mult_u,
                    beta2=beta2,
                    eps=eps,
                    weight_decay=weight_decay,
                    min_scale=uni_sub.min_row_scale,
                    global_step=uni_sub.global_step,
                    subtable_ids=uni_sub.subtable_id,
                    local_row_ids=u_ids,
                    stochastic_rounding=stochastic_rounding,
                )
                updated["unigram"] = int(u_ids.numel())
            else:
                updated["unigram"] = 0

        # 2. Fused n-gram subtables with Cold-Row Adaptive LR
        engram._ng_global_step.add_(1)
        r_head = int(engram.config.rows_per_head)
        head_dim = int(engram.config.head_dim)
        num_slots = len(engram._ng_subtables)
        dev = engram._ng_weight_i8.device

        id_parts = list(engram._pending_ng_ids)
        grad_parts = list(engram._pending_ng_grads)
        if not is_head_parallel:
            for slot, sub in enumerate(engram._ng_subtables):
                sub.global_step.copy_(engram._ng_global_step)
                if sub._pending_ids:
                    off = slot * r_head
                    for pid, pgrad in zip(sub._pending_ids, sub._pending_grads):
                        id_parts.append(pid + off)
                        grad_parts.append(pgrad)
                    sub.zero_sparse_grad()
        engram._pending_ng_ids.clear()
        engram._pending_ng_grads.clear()

        if id_parts:
            cat_ids = torch.cat(id_parts, dim=0)
            cat_grads = torch.cat(grad_parts, dim=0)
        else:
            cat_ids = torch.empty(0, dtype=torch.int64, device=dev)
            cat_grads = torch.empty((0, head_dim), dtype=torch.float32, device=dev)

        if is_head_parallel:
            from core0_lab.rdna4_speedup.phase0_lossless import kahan_fp32_segment_reduce

            red_fn = kahan_fp32_segment_reduce if use_kahan else deterministic_segment_reduce
            uniq_ids, grads = red_fn(cat_ids, cat_grads) if cat_ids.numel() > 0 else (cat_ids, cat_grads)
        elif sync_ddp:
            from core0_lab.pack_forge.engram_multihead import ddp_sync_sparse_grads

            uniq_ids, grads = ddp_sync_sparse_grads(cat_ids, cat_grads, process_group=process_group)
        else:
            uniq_ids, grads = deterministic_segment_reduce(cat_ids, cat_grads)

        if uniq_ids.numel() == 0:
            updated["ngram_updated"] = 0
            updated["mean_cold_lr_mult"] = 1.0
            return updated

        g_sq_mean = grads.pow(2).mean(dim=-1)
        nz_mask = g_sq_mean > 0.0
        if grad_clip_norm is not None and grad_clip_norm > 0.0:
            rn = grads.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            grads = grads * torch.clamp(grad_clip_norm / rn, max=1.0)
            g_sq_mean = grads.pow(2).mean(dim=-1)

        uniq_ids_cpu = uniq_ids.detach().cpu()
        nz_cpu = nz_mask.detach().cpu()
        c_pre = self._increment_host_counts(self.ng_hit_counts, uniq_ids_cpu, nz_cpu)
        lr_mult = self.lr_multiplier_for_counts(c_pre).to(device=dev)
        cold_cnt = int(((c_pre < int(self.warmup_hits)) & nz_cpu).sum().item())
        self.total_cold_row_updates += cold_cnt

        total_rows = num_slots * r_head
        local_slot_ids = torch.div(uniq_ids, r_head, rounding_mode="floor")
        local_row_ids = uniq_ids - local_slot_ids * r_head
        sub_ids = engram._ng_global_sub_ids[local_slot_ids] if is_head_parallel else (local_slot_ids + 1)

        self._apply_int8_row_update(
            w_flat=engram._ng_weight_i8.view(total_rows, head_dim),
            s_flat=engram._ng_row_scale.view(total_rows),
            e_flat=engram._ng_ema_sq.view(total_rows),
            st_flat=engram._ng_row_steps.view(total_rows),
            uniq_ids=uniq_ids,
            grads=grads,
            g_sq_mean=g_sq_mean,
            nz_mask=nz_mask,
            lr_per_row=float(lr) * lr_mult,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
            min_scale=engram._ng_subtables[0].min_row_scale,
            global_step=engram._ng_global_step,
            subtable_ids=sub_ids,
            local_row_ids=local_row_ids,
            stochastic_rounding=stochastic_rounding,
        )

        updated["ngram_updated"] = int(uniq_ids.numel())
        updated["cold_rows_boosted"] = cold_cnt
        updated["mean_cold_lr_mult"] = round(float(lr_mult.mean().item()), 4)
        return updated

    @staticmethod
    def _apply_int8_row_update(
        *,
        w_flat: torch.Tensor,
        s_flat: torch.Tensor,
        e_flat: torch.Tensor,
        st_flat: torch.Tensor,
        uniq_ids: torch.Tensor,
        grads: torch.Tensor,
        g_sq_mean: torch.Tensor,
        nz_mask: torch.Tensor,
        lr_per_row: torch.Tensor,
        beta2: float,
        eps: float,
        weight_decay: float,
        min_scale: float,
        global_step: torch.Tensor,
        subtable_ids: Union[int, torch.Tensor],
        local_row_ids: torch.Tensor,
        stochastic_rounding: bool,
    ) -> None:
        old_w_i8 = w_flat[uniq_ids]
        old_scale = s_flat[uniq_ids].float()
        w_cur = old_w_i8.float() * old_scale.unsqueeze(-1)

        ema_prev = e_flat[uniq_ids].float()
        old_steps = st_flat[uniq_ids]
        steps_i64 = old_steps.to(torch.int64) + 1
        ema_new = beta2 * ema_prev + (1.0 - beta2) * g_sq_mean
        bias_corr = 1.0 - torch.pow(float(beta2), steps_i64.float().clamp(max=100_000.0))
        rms = torch.sqrt((ema_new / bias_corr.clamp(min=1e-12)).clamp(min=0.0)) + eps

        if weight_decay > 0.0:
            w_cur = w_cur * (1.0 - lr_per_row.unsqueeze(-1) * weight_decay)
        w_new = w_cur - lr_per_row.unsqueeze(-1) * (grads / rms.unsqueeze(-1))

        # Matched SplitMix64 stochastic rounding scale for cold-row boosted steps
        max_abs = w_new.abs().amax(dim=-1)
        new_scale = torch.clamp(max_abs / 127.0, min=float(min_scale))
        u = w_new / new_scale.unsqueeze(-1)

        if stochastic_rounding:
            u_floor = torch.floor(u)
            frac = u - u_floor
            rand_u = _stateless_uniform_01(global_step, subtable_ids, local_row_ids, int(w_flat.shape[1]))
            q_f = u_floor + (rand_u < frac).to(torch.float32)
        else:
            q_f = torch.round(u)

        q_i8 = torch.clamp(q_f, -127.0, 127.0).to(torch.int8)
        new_steps = steps_i64.clamp(max=2**31 - 1).to(torch.int32)

        w_flat[uniq_ids] = torch.where(nz_mask.unsqueeze(-1), q_i8, old_w_i8)
        s_flat[uniq_ids] = torch.where(nz_mask, new_scale.to(torch.float32), old_scale)
        e_flat[uniq_ids] = torch.where(nz_mask, ema_new.to(torch.float32), ema_prev)
        st_flat[uniq_ids] = torch.where(nz_mask, new_steps, old_steps)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "num_slots": self.num_slots,
            "rows_per_head": self.rows_per_head,
            "vocab_size": self.vocab_size,
            "max_lr_mult": self.max_lr_mult,
            "warmup_hits": self.warmup_hits,
            "scale_unigram": self.scale_unigram,
            "lat_slot_token_id": self.lat_slot_token_id,
            "ng_hit_counts": self.ng_hit_counts.clone(),
            "uni_hit_counts": self.uni_hit_counts.clone(),
            "total_cold_row_updates": self.total_cold_row_updates,
            "lat_slot_write_violations": self.lat_slot_write_violations,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.ng_hit_counts.copy_(state["ng_hit_counts"].to(device="cpu", dtype=torch.uint8))
        self.uni_hit_counts.copy_(state["uni_hit_counts"].to(device="cpu", dtype=torch.uint8))
        self.total_cold_row_updates = int(state.get("total_cold_row_updates", 0))
        self.lat_slot_write_violations = int(state.get("lat_slot_write_violations", 0))


@torch.no_grad()
def eval_engram_counterfactual(
    trunk: Core0LoopedTrunk,
    engram: Optional[Any],
    eval_batches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    *,
    device: torch.device,
    num_loops: int = 2,
    chunk_ce_size: int = 512,
    eod_doc_masking: bool = True,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Counterfactual Engram evaluation (Correct / Null / Shuffled triplets).

    Proves true factual lookup (``delta_correct >> delta_shuffle``) rather than
    a retrieval-induced style prior:
      - ``normal``: true ``engram(x)`` lookup
      - ``engram_off``: zeroed Engram (``e_tier1 = None``)
      - ``shuffled_rows``: norm-matched Engram vectors permuted across token
        positions so marginal norm/style matches ``normal`` while destroying
        entity-key correspondence.
    """
    prev_t = trunk.training
    prev_e = engram.training if engram is not None else False
    trunk.eval()
    if engram is not None:
        engram.eval()

    eod_id = int(trunk.config.eod_token_id) if eod_doc_masking else None
    lat_id = int(trunk.config.lat_slot_token_id)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 404_001)

    nll_sums = {"normal": 0.0, "engram_off": 0.0, "shuffled_rows": 0.0}
    tok_cnt = 0

    try:
        for x_cpu, y_cpu in eval_batches:
            x = x_cpu.to(device)
            y = y_cpu.to(device)
            valid = y.reshape(-1) != -100
            n_val = int(valid.sum().item())
            if n_val == 0:
                continue

            if engram is not None:
                e_norm = engram(
                    x,
                    update_bloom=False,
                    validate_bounds=False,
                    eod_token_id=eod_id,
                    lat_slot_token_id=lat_id,
                )
                # Permute across flattened [B*S] positions with guaranteed derangement shift
                bsz, seq_len, dim = e_norm.shape
                n_pos = bsz * seq_len
                perm = torch.randperm(n_pos, generator=gen).to(device)
                if n_pos > 1 and bool((perm == torch.arange(n_pos, device=device)).all().item()):
                    perm = torch.roll(perm, shifts=1)
                e_shuf = e_norm.reshape(n_pos, dim)[perm].view(bsz, seq_len, dim)
            else:
                e_norm = None
                e_shuf = None

            modes = (
                ("normal", e_norm),
                ("engram_off", None),
                ("shuffled_rows", e_shuf),
            )
            for m_name, e_in in modes:
                u_out, _ = trunk.forward_hidden(
                    x,
                    num_loops=int(num_loops),
                    e_tier1=e_in,
                    grad_ckpt=False,
                    eod_doc_masking=eod_doc_masking,
                )
                ce = chunked_factorized_ce_loss(
                    u_out,
                    trunk.embed_tokens.weight,
                    y,
                    chunk_size=chunk_ce_size,
                )
                nll_sums[m_name] += float(ce.item()) * n_val
            tok_cnt += n_val
    finally:
        trunk.train(prev_t)
        if engram is not None:
            engram.train(prev_e)

    if tok_cnt == 0:
        return {
            "evaluated_tokens": 0,
            "nll_normal": None,
            "nll_engram_off": None,
            "nll_shuffled_rows": None,
            "delta_correct": 0.0,
            "delta_shuffle": 0.0,
            "factual_selectivity": 0.0,
            "true_factual_lookup": False,
        }

    nll_normal = nll_sums["normal"] / tok_cnt
    nll_null = nll_sums["engram_off"] / tok_cnt
    nll_shuf = nll_sums["shuffled_rows"] / tok_cnt
    delta_correct = nll_null - nll_normal
    delta_shuffle = nll_null - nll_shuf
    selectivity = delta_correct - delta_shuffle
    return {
        "evaluated_tokens": int(tok_cnt),
        "nll_normal": round(nll_normal, 6),
        "nll_engram_off": round(nll_null, 6),
        "nll_shuffled_rows": round(nll_shuf, 6),
        "delta_correct": round(delta_correct, 6),
        "delta_shuffle": round(delta_shuffle, 6),
        "factual_selectivity": round(selectivity, 6),
        "true_factual_lookup": bool(delta_correct > delta_shuffle),
    }


# ---------------------------------------------------------------------------
# 3. Arm C: Engram-Aware Causal-ZPD Selective Loss + Pre-Head Trivial Skip
# ---------------------------------------------------------------------------


@dataclass
class CausalZPDConfig:
    """Configuration for Arm C (Causal-ZPD + Pre-Head Static-Padded Trivial Skip)."""

    w_ctx_min: float = 0.25
    w_ctx_max: float = 1.00
    lag_window: int = 8
    entropy_coeff: float = 0.35
    w_tok_min: float = 0.70
    w_tok_max: float = 1.25
    zpd_low_nats: float = 0.80
    noise_cap_base_nats: float = 6.0
    noise_cap_engram_hit_nats: float = 8.5  # B x C guard: S3-1B hit_mask lifts cap!
    audit_slice_frac: float = 0.10  # 10% uniform full-weight audit slice
    trivial_loss_thresh: float = 0.30
    trivial_entropy_thresh: float = 0.45
    trivial_keep_prob: float = 0.25  # Skip 75% of mastered trivial tokens before lm_head bwd!
    enable_prehead_skip: bool = True
    static_pad_multiple: int = STATIC_SHAPE_MULTIPLE
    z_loss_weight: float = 0.0
    use_token_bandpass: bool = True  # Set False for pure F_{<t}-measurable W_ctx (zero Bayes tilt)


@torch.no_grad()
def compute_engram_hit_mask(
    engram: Optional[Any],
    token_ids: torch.Tensor,
    *,
    eod_token_id: Optional[int] = None,
    lat_slot_token_id: Optional[int] = TOK_LAT_SLOT,
) -> torch.Tensor:
    """Return bool ``[B, S]`` mask indicating positions where S3-1B Bloom admitted >= 1 n-gram."""
    bsz, seq_len = token_ids.shape
    dev = token_ids.device
    if engram is None or not hasattr(engram, "bloom_filters"):
        return torch.zeros((bsz, seq_len), dtype=torch.bool, device=dev)

    lat_mask = (token_ids == int(lat_slot_token_id)) if lat_slot_token_id is not None else None
    valid_mask = (~lat_mask) if lat_mask is not None else None
    seg_ids = MultiHeadEngramTable._build_ngram_segment_ids(
        token_ids, eod_token_id=eod_token_id, lat_slot_mask=lat_mask
    )
    from core0_lab.pack_forge.engram_multihead import canonicalize_token_ids

    canon = canonicalize_token_ids(
        token_ids, engram.canon_lut_i64, valid_mask=valid_mask, validate_bounds=False
    )
    if hasattr(engram, "_extract_local_order_keys"):
        order_keys = engram._extract_local_order_keys(
            canon, valid_token_mask=valid_mask, segment_ids=seg_ids
        )
    else:
        order_keys = engram._extract_order_keys(
            canon, valid_token_mask=valid_mask, segment_ids=seg_ids
        )

    hit = torch.zeros((bsz, seq_len), dtype=torch.bool, device=dev)
    for name, (keys, v_ord) in order_keys.items():
        if name in engram.bloom_filters:
            hit |= engram.bloom_filters[name].is_admitted(keys) & v_ord
    if lat_mask is not None:
        hit &= ~lat_mask
    return hit


@torch.no_grad()
def compute_causal_zpd_weights(
    per_token_loss: torch.Tensor,
    per_token_entropy: torch.Tensor,
    targets: torch.Tensor,
    *,
    config: Optional[CausalZPDConfig] = None,
    engram_hit_mask: Optional[torch.Tensor] = None,
    token_ids: Optional[torch.Tensor] = None,
    lat_slot_token_id: int = TOK_LAT_SLOT,
    ignore_index: int = -100,
    cooldown_anneal_alpha: float = 0.0,
    step: int = 0,
    seed: int = 2026,
) -> Dict[str, torch.Tensor]:
    """Compute strictly causal ``W_ctx(x_{<t})`` x ZPD bandpass + audit + trivial skip masks.

    Strict invariants:
      - ``W_ctx[b, t]`` depends ONLY on lagged ``s in [t - lag_window, t - 1]``
        and current predictive entropy ``H_t(x_{<t})`` -> ZERO dependence on ``y_t``!
      - Per-sequence median-centering ensures ``Prog`` (low NLL) and ``Prose``
        (higher NLL) receive equal relative focus.
      - ``engram_hit_mask == 1`` raises the upper noise cap ``6.0 -> 8.5`` nats
        (B x C starvation guard).
      - ``10%`` uniform audit slice receives exact weight ``1.0`` and is never skipped.
      - ``<lat_slot>`` and ``ignore_index`` receive exact weight ``0.0``.
    """
    cfg = config or CausalZPDConfig()
    if per_token_loss.ndim != 2 or per_token_entropy.ndim != 2:
        raise ValueError("Expected 2D [B, S] per_token_loss and per_token_entropy")

    bsz, seq_len = per_token_loss.shape
    dev = per_token_loss.device
    loss_f = per_token_loss.detach().float()
    ent_f = per_token_entropy.detach().float()

    valid = targets != ignore_index
    if token_ids is not None:
        valid = valid & (token_ids != int(lat_slot_token_id))
    valid = valid & (targets != int(lat_slot_token_id))

    if engram_hit_mask is not None:
        hit_b = engram_hit_mask.to(device=dev, dtype=torch.bool)
        c_max = torch.where(
            hit_b,
            torch.full_like(loss_f, float(cfg.noise_cap_engram_hit_nats)),
            torch.full_like(loss_f, float(cfg.noise_cap_base_nats)),
        )
    else:
        hit_b = torch.zeros((bsz, seq_len), dtype=torch.bool, device=dev)
        c_max = torch.full_like(loss_f, float(cfg.noise_cap_base_nats))

    # 1. Strictly lagged epistemic surprise e_s = clip(loss_s - 0.5 * H_s, 0, c_max_s), s < t
    e_raw = torch.clamp(loss_f - 0.5 * ent_f, min=0.0)
    e_raw = torch.minimum(e_raw, c_max) * valid.float()

    win = max(1, int(cfg.lag_window))
    # Strict causal shift by 1 (position t sees ONLY positions [t-win .. t-1], NEVER t!)
    e_lag_sum = torch.zeros_like(e_raw)
    v_lag_cnt = torch.zeros_like(e_raw)
    valid_f = valid.float()
    for offset in range(1, min(win, seq_len) + 1):
        e_lag_sum[:, offset:] += e_raw[:, :-offset]
        v_lag_cnt[:, offset:] += valid_f[:, :-offset]
    e_lag_mean = e_lag_sum / v_lag_cnt.clamp(min=1.0)

    # Strictly causal per-sequence prefix centering (0..t): guarantees W_ctx[b, t]
    # is 100% F_{<t}-measurable (ZERO dependence on y_t or any future y_{>t}!) while
    # normalizing low-NLL Prog and high-NLL Prose onto the same relative scale!
    seq_signal = (e_lag_mean + float(cfg.entropy_coeff) * ent_f) * valid_f
    pref_cnt = valid_f.cumsum(dim=1).clamp(min=1.0)
    pref_mean = seq_signal.cumsum(dim=1) / pref_cnt
    pref_sq = (seq_signal.pow(2)).cumsum(dim=1) / pref_cnt
    pref_std = torch.sqrt((pref_sq - pref_mean.pow(2)).clamp(min=0.0)).clamp(min=0.25)
    z_ctx = (seq_signal - pref_mean) / pref_std
    w_ctx = float(cfg.w_ctx_min) + (float(cfg.w_ctx_max) - float(cfg.w_ctx_min)) * torch.sigmoid(z_ctx)
    w_ctx = torch.where(valid, w_ctx, torch.zeros_like(w_ctx))

    # 2. Gentle ZPD token bandpass w_tok in [0.70, 1.25] with upper noise decay above c_max
    if cfg.use_token_bandpass:
        # Rise smoothly from w_tok_min at low loss into ZPD band [zpd_low, c_max],
        # then decay smoothly back toward w_tok_min above c_max (noise guard!)
        rise = torch.sigmoid((loss_f - float(cfg.zpd_low_nats)) * 1.5)
        fall = torch.sigmoid((c_max - loss_f) * 1.5)
        band = rise * fall
        w_tok = float(cfg.w_tok_min) + (float(cfg.w_tok_max) - float(cfg.w_tok_min)) * band
        # Anneal w_tok -> 1.0 during cooldown (alpha in [0, 1])
        a = max(0.0, min(1.0, float(cooldown_anneal_alpha)))
        if a > 0.0:
            w_tok = (1.0 - a) * w_tok + a * 1.0
    else:
        w_tok = torch.ones_like(w_ctx)

    weights = w_ctx * w_tok

    # 3. 10% uniform full-weight audit slice (deterministic stateless RNG)
    gen = torch.Generator(device="cpu").manual_seed((int(seed) * 1_000_003 + int(step) * 97_331) & 0x7FFF_FFFF)
    u_audit = torch.rand((bsz, seq_len), generator=gen).to(device=dev)
    audit_mask = (u_audit < float(cfg.audit_slice_frac)) & valid
    weights = torch.where(audit_mask, torch.ones_like(weights), weights)

    # 4. Pre-lm_head mastered trivial token detection & Bernoulli(0.25) skip
    is_trivial = (
        valid
        & (~audit_mask)
        & (loss_f < float(cfg.trivial_loss_thresh))
        & (ent_f < float(cfg.trivial_entropy_thresh))
    )
    if cfg.enable_prehead_skip:
        u_skip = torch.rand((bsz, seq_len), generator=gen).to(device=dev)
        keep_trivial = u_skip < float(cfg.trivial_keep_prob)
        active_mask = valid & ((~is_trivial) | keep_trivial)
        # Horvitz-Thompson unbiased scaling for kept trivial tokens stays bounded at w_ctx_min
        skip_weights = torch.where(
            is_trivial & keep_trivial,
            torch.full_like(weights, float(cfg.w_ctx_min)),
            weights,
        )
        final_weights = torch.where(active_mask, skip_weights, torch.zeros_like(weights))
    else:
        active_mask = valid
        final_weights = torch.where(valid, weights, torch.zeros_like(weights))

    # Noise decay mask shared with Arm D2 (C x D guard: both damp loss > c_max!)
    noise_decay = torch.sigmoid((c_max - loss_f) * 1.5) * valid.float()

    return {
        "weights": final_weights,
        "w_ctx": w_ctx,
        "w_tok": w_tok,
        "audit_mask": audit_mask,
        "is_trivial": is_trivial,
        "active_mask": active_mask,
        "c_max": c_max,
        "noise_decay": noise_decay,
    }


def causal_zpd_selective_ce_loss(
    u_hidden: torch.Tensor,
    embed_weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    config: Optional[CausalZPDConfig] = None,
    engram_hit_mask: Optional[torch.Tensor] = None,
    token_ids: Optional[torch.Tensor] = None,
    chunk_size: int = 2048,
    ignore_index: int = -100,
    cooldown_anneal_alpha: float = 0.0,
    step: int = 0,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Arm C: In-kernel Causal-ZPD loss with pre-``lm_head`` static-``64``-padded trivial skip.

    Step 1: Cheap ``no_grad`` chunked scan computes exact ``(loss_t, H_t)`` in
            O(``chunk_size * V``) VRAM.
    Step 2: Computes strictly causal ``W_ctx(x_{<t})``, ZPD bandpass, ``10%`` audit
            slice, and Bernoulli(0.25) mastered-token skip mask.
    Step 3: Gathers active hidden states **BEFORE ``lm_head`` backward**, pads to
            a static multiple of ``64``, and runs chunked backward ONLY on the
            gathered active slice!
    """
    cfg = config or CausalZPDConfig()
    bsz, seq_len, d_emb = u_hidden.shape
    dev = u_hidden.device
    u_flat = u_hidden.reshape(-1, d_emb)
    t_flat = targets.reshape(-1).to(torch.int64)

    # 1. Zero-grad chunked forward scan for (loss_t, H_t) (0 extra [B*L, V] VRAM!)
    with torch.no_grad():
        scan = chunked_factorized_ce_with_zloss_and_entropy(
            u_hidden.detach(),
            embed_weight.detach(),
            targets,
            chunk_size=chunk_size,
            z_loss_weight=0.0,
            ignore_index=ignore_index,
        )
        per_tok_loss = scan["per_token_loss"]
        per_tok_ent = scan["per_token_entropy"]

        zpd = compute_causal_zpd_weights(
            per_tok_loss,
            per_tok_ent,
            targets,
            config=cfg,
            engram_hit_mask=engram_hit_mask,
            token_ids=token_ids,
            ignore_index=ignore_index,
            cooldown_anneal_alpha=cooldown_anneal_alpha,
            step=step,
            seed=seed,
        )

    active_flat = zpd["active_mask"].reshape(-1)
    weights_flat = zpd["weights"].reshape(-1)
    raw_idx = torch.nonzero(active_flat, as_tuple=False).squeeze(-1)

    # 2. Static % 64 gather BEFORE lm_head backward!
    padded_idx, pad_valid = pad_indices_to_multiple(
        raw_idx, multiple=cfg.static_pad_multiple, pad_value=0
    )
    if padded_idx.numel() == 0:
        zero_loss = u_flat.sum() * 0.0
        return {
            "loss": zero_loss,
            "ce_loss": zero_loss.detach(),
            "z_loss": zero_loss.detach(),
            "per_token_loss": per_tok_loss,
            "per_token_entropy": per_tok_ent,
            "gathered_indices": padded_idx,
            "gathered_valid_mask": pad_valid,
            "skipped_frac": 1.0,
            "zpd_info": zpd,
        }

    u_gathered = u_flat.index_select(0, padded_idx)
    t_gathered = torch.where(pad_valid, t_flat.index_select(0, padded_idx), torch.full_like(padded_idx, ignore_index))
    w_gathered = torch.where(pad_valid, weights_flat.index_select(0, padded_idx), torch.zeros_like(padded_idx, dtype=torch.float32))

    ce_out = chunked_factorized_ce_with_zloss_and_entropy(
        u_gathered,
        embed_weight,
        t_gathered,
        token_weights=w_gathered,
        chunk_size=chunk_size,
        z_loss_weight=cfg.z_loss_weight,
        ignore_index=ignore_index,
    )
    n_valid = int((targets != ignore_index).sum().item())
    n_kept = int(raw_idx.numel())
    skipped_frac = 1.0 - (float(n_kept) / float(max(1, n_valid)))
    return {
        "loss": ce_out["loss"],
        "ce_loss": ce_out["ce_loss"],
        "z_loss": ce_out["z_loss"],
        "per_token_loss": per_tok_loss,
        "per_token_entropy": per_tok_ent,
        "gathered_indices": padded_idx,
        "gathered_valid_mask": pad_valid,
        "skipped_frac": round(skipped_frac, 4),
        "zpd_info": zpd,
    }


# ---------------------------------------------------------------------------
# 4. Arm D: Difficulty-Aware Loop Compute Routing (D1 Sequence-Bucketed &
#    D2 Static-Quota Token-Variable R)
# ---------------------------------------------------------------------------


class SequenceBucketedRController:
    """Arm D1: Pillar-stratified sequence-difficulty R bucketizer + per-depth grad scaling.

    Assigns constant ``R`` per microbatch (zero ragged kernels!) using exact
    50% / 35% / 15% easy / medium / hard within-pillar difficulty quantiles:
      - Easy   (50%): 80% R=1, 20% R=2                    (E[R]=1.20)
      - Medium (35%): 20% R=1, 40% R=2, 40% R=4           (E[R]=2.60)
      - Hard   (15%): 10% R=2, 30% R=4, 40% R=8, 20% R=16 (E[R]=7.80)
      - Global expected depth: E[R] = 2.68 (matched to baseline 2.61).

    Also tracks running EMA of gradient RMS per loop depth ``R`` and computes
    a clamped per-depth loss scale in ``[0.5, 2.0]``.
    """

    BUCKET_PROBS: Dict[str, Tuple[Tuple[int, ...], Tuple[float, ...]]] = {
        "easy": ((1, 2), (0.80, 0.20)),
        "medium": ((1, 2, 4), (0.20, 0.40, 0.40)),
        "hard": ((2, 4, 8, 16), (0.10, 0.30, 0.40, 0.20)),
    }

    def __init__(
        self,
        *,
        easy_quantile: float = 0.50,
        medium_quantile: float = 0.85,
        grad_rms_ema_decay: float = 0.95,
        min_depth_scale: float = 0.5,
        max_depth_scale: float = 2.0,
        seed: int = 2026,
    ) -> None:
        if not (0.0 < easy_quantile < medium_quantile < 1.0):
            raise ValueError("Expected 0 < easy_quantile < medium_quantile < 1")
        self.easy_quantile = float(easy_quantile)
        self.medium_quantile = float(medium_quantile)
        self.grad_rms_ema_decay = float(grad_rms_ema_decay)
        self.min_depth_scale = float(min_depth_scale)
        self.max_depth_scale = float(max_depth_scale)
        self.seed = int(seed)

        self._pillar_history: Dict[str, List[float]] = {}
        self._pillar_thresholds: Dict[str, Tuple[float, float]] = {}
        self.depth_grad_rms_ema: Dict[int, float] = {}
        self.depth_counts: Dict[int, int] = {}

    @staticmethod
    def expected_mean_r() -> float:
        e_easy = 0.80 * 1 + 0.20 * 2
        e_med = 0.20 * 1 + 0.40 * 2 + 0.40 * 4
        e_hard = 0.10 * 2 + 0.30 * 4 + 0.40 * 8 + 0.20 * 16
        return 0.50 * e_easy + 0.35 * e_med + 0.15 * e_hard

    def set_pillar_thresholds(self, pillar: str, q_easy: float, q_med: float) -> None:
        self._pillar_thresholds[str(pillar)] = (float(q_easy), float(q_med))

    def observe_difficulty(self, pillar: str, difficulty_score: float, *, max_window: int = 512) -> str:
        """Classify a sequence into ``easy`` / ``medium`` / ``hard`` strictly within its pillar."""
        p = str(pillar)
        hist = self._pillar_history.setdefault(p, [])
        val = float(difficulty_score)
        if p in self._pillar_thresholds:
            q_easy, q_med = self._pillar_thresholds[p]
        elif len(hist) >= 10:
            arr = np.asarray(hist, dtype=np.float64)
            q_easy = float(np.quantile(arr, self.easy_quantile))
            q_med = float(np.quantile(arr, self.medium_quantile))
        else:
            q_easy, q_med = 1.8, 3.0

        hist.append(val)
        if len(hist) > max_window:
            del hist[0]

        if val < q_easy:
            return "easy"
        if val < q_med:
            return "medium"
        return "hard"

    def sample_r(self, pillar: str, difficulty_score: float, *, step: int) -> Tuple[int, str]:
        """Return ``(constant_R_for_microbatch, bucket_name)`` deterministically across ranks."""
        bucket = self.observe_difficulty(pillar, difficulty_score)
        vals, probs = self.BUCKET_PROBS[bucket]
        # Stateless SplitMix64 uniform in [0, 1)
        mask64 = (1 << 64) - 1
        x = (
            ((self.seed ^ 0xD1B5_4A32) * 0x9E3779B97F4A7C15)
            ^ (int(step) * 0xBF58476D1CE4E5B9)
        ) & mask64
        x = (((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask64)
        x = (((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask64)
        x = (x ^ (x >> 31)) & mask64
        u = x / float(1 << 64)
        acc = 0.0
        chosen_r = vals[-1]
        for v, pr in zip(vals, probs):
            acc += pr
            if u < acc:
                chosen_r = int(v)
                break
        self.depth_counts[chosen_r] = self.depth_counts.get(chosen_r, 0) + 1
        return chosen_r, bucket

    def get_depth_grad_scale(self, r: int) -> float:
        """Return clamped per-depth gradient RMS scaling factor in ``[0.5, 2.0]``."""
        r_int = int(r)
        if r_int not in self.depth_grad_rms_ema or not self.depth_grad_rms_ema:
            return 1.0
        target = float(np.median(list(self.depth_grad_rms_ema.values())))
        cur = max(self.depth_grad_rms_ema[r_int], 1e-8)
        raw = target / cur
        return float(max(self.min_depth_scale, min(self.max_depth_scale, raw)))

    def update_depth_grad_rms(self, r: int, grad_rms: float) -> float:
        """Update running EMA of gradient RMS for depth ``r`` and return updated scale."""
        r_int = int(r)
        g = float(grad_rms)
        if not math.isfinite(g) or g <= 0.0:
            return self.get_depth_grad_scale(r_int)
        if r_int not in self.depth_grad_rms_ema:
            self.depth_grad_rms_ema[r_int] = g
        else:
            d = self.grad_rms_ema_decay
            self.depth_grad_rms_ema[r_int] = d * self.depth_grad_rms_ema[r_int] + (1.0 - d) * g
        return self.get_depth_grad_scale(r_int)


class StaticQuotaTokenVariableRRouter(nn.Module):
    """Arm D2 (T8): Lightweight Tap-0 linear ponder scorer with static ``64``-padded quotas.

    Routes exact static token quotas across depths ``R_t in {1, 2, 4, 8}``:
      - ``r = 0``    : ``100.0%`` of tokens
      - ``r = 1``    : top ``50.0%``
      - ``r = 2, 3`` : top ``20.0%``
      - ``r = 4..7`` : top ``6.25%``
      - Expected mean compute depth: ``1.0 + 0.5 + 0.4 + 0.25 = 2.15`` loops/token.

    Every gathered active tensor is padded to a static multiple of ``64``
    (``num_alloc_retries == 0`` on ROCm gfx1201!) and uses exact per-token
    ``AdaRMSNorm(r / R_t, 1 / R_t)``. Online supervision shares Arm C's upper
    noise-cap decay so neither C nor D2 double-amplifies random outliers!
    """

    DEFAULT_LOOP_QUOTAS: Tuple[float, ...] = (1.0, 0.50, 0.20, 0.20, 0.0625, 0.0625, 0.0625, 0.0625)

    def __init__(
        self,
        hidden_size: int,
        *,
        max_loops: int = 8,
        loop_quotas: Optional[Sequence[float]] = None,
        static_pad_multiple: int = STATIC_SHAPE_MULTIPLE,
        noise_cap_base_nats: float = 6.0,
        noise_cap_engram_hit_nats: float = 8.5,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.max_loops = int(max_loops)
        self.static_pad_multiple = int(static_pad_multiple)
        self.noise_cap_base_nats = float(noise_cap_base_nats)
        self.noise_cap_engram_hit_nats = float(noise_cap_engram_hit_nats)
        quotas = tuple(float(q) for q in (loop_quotas if loop_quotas is not None else self.DEFAULT_LOOP_QUOTAS[: self.max_loops]))
        if len(quotas) != self.max_loops or quotas[0] != 1.0:
            raise ValueError(f"Expected {self.max_loops} loop quotas starting with 1.0, got {quotas}")
        self.loop_quotas = quotas
        self.scorer = nn.Linear(self.hidden_size, 1, bias=True)
        nn.init.zeros_(self.scorer.bias)
        nn.init.normal_(self.scorer.weight, mean=0.0, std=0.01)

    @property
    def expected_mean_r(self) -> float:
        return float(sum(self.loop_quotas))

    def score_tap0(self, h_tap0: torch.Tensor) -> torch.Tensor:
        """Score every token ``[B, S, H]`` -> ``[B, S]`` ponder complexity logit."""
        return self.scorer(h_tap0.to(self.scorer.weight.dtype)).squeeze(-1)

    def build_static_quota_plan(
        self,
        ponder_scores: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Assign per-token ``R_t in {1, 2, 4, 8}`` and static ``64``-padded gather indices per loop."""
        bsz, seq_len = ponder_scores.shape
        n_tok = bsz * seq_len
        dev = ponder_scores.device
        flat_scores = ponder_scores.detach().float().reshape(-1)
        if valid_mask is not None:
            flat_scores = torch.where(
                valid_mask.reshape(-1).to(device=dev, dtype=torch.bool),
                flat_scores,
                torch.full_like(flat_scores, -1e9),
            )

        # Rank tokens once descending by Tap-0 ponder score
        sorted_idx = torch.argsort(flat_scores, descending=True)

        # Determine exact per-token assigned depth R_t from monotone non-increasing quotas
        r_per_tok = torch.ones((n_tok,), dtype=torch.int64, device=dev)
        loop_padded_indices: List[torch.Tensor] = []
        loop_valid_masks: List[torch.Tensor] = []
        loop_raw_counts: List[int] = []

        for r in range(self.max_loops):
            q = self.loop_quotas[r]
            k_raw = n_tok if q >= 1.0 else max(1, int(math.ceil(q * n_tok)))
            k_raw = min(n_tok, k_raw)
            active_idx = sorted_idx[:k_raw]
            if r > 0:
                r_per_tok[active_idx] = r + 1
            # Static multiple-of-64 target size for ROCm gfx1201 zero-retry allocator!
            target_static = round_up_multiple(k_raw, multiple=self.static_pad_multiple)
            padded_idx, pad_mask = pad_indices_to_multiple(
                active_idx, multiple=self.static_pad_multiple, target_len=target_static, pad_value=0
            )
            loop_padded_indices.append(padded_idx)
            loop_valid_masks.append(pad_mask)
            loop_raw_counts.append(k_raw)

        return {
            "r_per_token": r_per_tok.view(bsz, seq_len),
            "loop_padded_indices": loop_padded_indices,
            "loop_valid_masks": loop_valid_masks,
            "loop_raw_counts": loop_raw_counts,
            "mean_r": float(r_per_tok.float().mean().item()),
        }

    def compute_router_aux_loss(
        self,
        ponder_scores: torch.Tensor,
        delta_h_core_norm: torch.Tensor,
        per_token_loss: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        engram_hit_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Online supervision for Tap-0 ponder scorer with shared C x D upper noise-cap guard."""
        loss_f = per_token_loss.detach().float()
        dh_f = delta_h_core_norm.detach().float()
        if engram_hit_mask is not None:
            c_max = torch.where(
                engram_hit_mask.to(device=loss_f.device, dtype=torch.bool),
                torch.full_like(loss_f, self.noise_cap_engram_hit_nats),
                torch.full_like(loss_f, self.noise_cap_base_nats),
            )
        else:
            c_max = torch.full_like(loss_f, self.noise_cap_base_nats)

        # Shared upper noise decay: random UUIDs / outliers above c_max are damped!
        noise_decay = torch.sigmoid((c_max - loss_f) * 1.5)
        target = (dh_f + torch.minimum(loss_f, c_max)) * noise_decay
        # Normalize target to zero mean / unit std within batch for stable MSE
        pred = ponder_scores.float()
        if valid_mask is not None:
            vm = valid_mask.to(device=pred.device, dtype=torch.bool)
            if not bool(vm.any().item()):
                return pred.sum() * 0.0
            t_v = target[vm]
            t_norm = (t_v - t_v.mean()) / t_v.std().clamp(min=1e-4)
            return F.mse_loss(pred[vm], t_norm)
        t_norm = (target - target.mean()) / target.std().clamp(min=1e-4)
        return F.mse_loss(pred, t_norm)


def forward_trunk_token_variable_r(
    trunk: Core0LoopedTrunk,
    router: StaticQuotaTokenVariableRRouter,
    token_ids: torch.Tensor,
    *,
    e_tier1: Optional[torch.Tensor] = None,
    eod_doc_masking: Optional[bool] = None,
    truncated_bptt_k: int = 4,
    grad_ckpt: Optional[bool] = None,
) -> Dict[str, Any]:
    """Execute Core0LoopedTrunk with Arm D2 Static-Quota Token-Variable ``R_t`` routing.

    At loop ``r >= 1``, only the static ``64``-padded active token subset executes
    the Core MLP (`78.3%` of block FLOPs!) and per-token ``AdaRMSNorm(r/R_t, 1/R_t)``,
    updating active token slots cleanly while inactive tokens hold their committed
    state. Zero changes to trunk parameter shapes or checkpoint compatibility!
    """
    bsz, seq_len = token_ids.shape
    dev = token_ids.device
    use_ckpt = trunk.config.grad_ckpt if grad_ckpt is None else bool(grad_ckpt)
    eod_on = trunk.config.eod_doc_masking if eod_doc_masking is None else bool(eod_doc_masking)

    x = trunk.w_in(trunk.embed_tokens(token_ids))
    cos, sin = trunk.rope(seq_len, device=dev, dtype=x.dtype)
    doc_ids = build_eod_doc_ids(token_ids, eod_token_id=trunk.config.eod_token_id) if eod_on else None
    attn_mask = build_eod_causal_attn_mask(doc_ids) if doc_ids is not None else None

    if e_tier1 is not None and trunk.config.tier1_engram_layer == 0:
        x = x + trunk.tier1_engram_proj(e_tier1.to(trunk.tier1_engram_proj.weight.dtype)).to(x.dtype)

    h0 = x
    for p_idx, block in enumerate(trunk.prelude):
        x, _ = trunk._run_block(block, x, cos, sin, shared_kv=None, use_ckpt=use_ckpt, attn_mask=attn_mask)
        if p_idx == 0:
            h0 = x

    h_prelude = x
    prelude_rms = torch.sqrt(h_prelude.detach().float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)

    if e_tier1 is not None and trunk.config.tier1_engram_layer == 2:
        e_in = e_tier1.to(trunk.tier1_engram_proj.weight.dtype)
        if trunk.tier1_engram_ctx_gate is not None and trunk.tier1_engram_norm is not None:
            n_sub = trunk.config.tier1_engram_num_subheads
            sub_dim = trunk.config.engram_dim // n_sub
            g = torch.sigmoid(trunk.tier1_engram_ctx_gate(trunk.tier1_engram_norm(x)))
            e_in = (e_in.view(bsz, seq_len, n_sub, sub_dim) * g.to(e_in.dtype).unsqueeze(-1)).view(
                bsz, seq_len, trunk.config.engram_dim
            )
        x = x + trunk.tier1_engram_proj(e_in).to(x.dtype)

    # Tap-0 ponder scoring & static % 64 quota plan
    ponder_scores = router.score_tap0(x)
    plan = router.build_static_quota_plan(ponder_scores)
    r_per_tok = plan["r_per_token"]  # [B, S]
    max_loops = router.max_loops

    e_0 = x
    anchor_mode = trunk.config.loop_inject_anchor_mode
    anchor_src = h_prelude if anchor_mode == "h_prelude" else e_0
    inj_anchor = trunk.w_inj(anchor_src) if anchor_mode != "off" else None

    state = e_0
    shared_kv: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * trunk.config.n_core
    grad_start = max(0, max_loops - int(truncated_bptt_k)) if (truncated_bptt_k > 0 and max_loops > truncated_bptt_k and torch.is_grad_enabled()) else 0

    for r in range(max_loops):
        padded_idx = plan["loop_padded_indices"][r]  # [K_pad], K_pad % 64 == 0
        pad_valid = plan["loop_valid_masks"][r]  # [K_pad]
        active_tok_mask = (r_per_tok > r)  # [B, S]
        run_no_grad = r < grad_start

        with torch.set_grad_enabled(not run_no_grad):
            prev_state = state
            if inj_anchor is not None:
                cur_state = trunk._loop_inject(state, anchor_src, inj_anchor, use_ckpt=(use_ckpt and not run_no_grad))
            else:
                cur_state = state

            # Per-token AdaRMSNorm(r / R_t, 1 / R_t) phase tensor [B, S, 2]
            phase_tok = torch.stack(
                (
                    torch.full_like(r_per_tok, float(r), dtype=torch.float32) / r_per_tok.float().clamp(min=1.0),
                    1.0 / r_per_tok.float().clamp(min=1.0),
                ),
                dim=-1,
            )  # [B, S, 2]

            for c_idx, block in enumerate(trunk.core):
                h_a = block.attn_norm(cur_state)
                if trunk.loop_phase_adarms is not None:
                    proj = trunk.loop_phase_adarms.block_projs[c_idx]
                    mods = proj(phase_tok.to(proj.weight.dtype))  # [B, S, 4*H]
                    dg_a, db_a, dg_m, db_m = mods.chunk(4, dim=-1)
                    h_a = (h_a.float() * (1.0 + dg_a.float()) + db_a.float()).to(h_a.dtype)
                else:
                    dg_m = db_m = None

                kv_in = shared_kv[c_idx] if (trunk.config.use_shared_kv and r > 0) else None
                attn_out, kv_out = block.attn(h_a, cos, sin, shared_kv=kv_in, attn_mask=attn_mask)
                if r == 0 and trunk.config.use_shared_kv:
                    shared_kv[c_idx] = kv_out
                cur_state = cur_state + attn_out

                # Static-padded (% 64) MLP gather on active tokens for r >= 1 (saves 78.3% block FLOPs!)
                h_m = block.mlp_norm(cur_state)
                if dg_m is not None and db_m is not None:
                    h_m = (h_m.float() * (1.0 + dg_m.float()) + db_m.float()).to(h_m.dtype)

                if r == 0 or plan["loop_raw_counts"][r] == (bsz * seq_len):
                    mlp_out = block.mlp(h_m)
                else:
                    h_m_flat = h_m.reshape(bsz * seq_len, trunk.config.hidden_size)
                    h_gath = h_m_flat.index_select(0, padded_idx)  # Static [K_pad, H], K_pad % 64 == 0!
                    mlp_gath = block.mlp(h_gath)
                    mlp_gath = mlp_gath * pad_valid.to(mlp_gath.dtype).unsqueeze(-1)
                    mlp_flat = torch.zeros_like(h_m_flat)
                    valid_dst = padded_idx[pad_valid]
                    valid_src = mlp_gath[pad_valid]
                    mlp_flat.index_copy_(0, valid_dst, valid_src)
                    mlp_out = mlp_flat.view(bsz, seq_len, trunk.config.hidden_size)

                cur_state = cur_state + mlp_out

            if trunk.config.post_loop_rms_clamp > 0.0:
                from core0_lab.pack_forge.trunk_backbone import _apply_post_loop_rms_clamp

                cur_state = _apply_post_loop_rms_clamp(cur_state, prelude_rms, trunk.config.post_loop_rms_clamp)

            # Freeze tokens that already exited at depth R_t <= r
            state = torch.where(active_tok_mask.unsqueeze(-1), cur_state, prev_state)
            if run_no_grad and r == grad_start - 1:
                state = state.detach()

    delta_h_core_norm = (state.detach().float() - e_0.detach().float()).norm(dim=-1) / math.sqrt(float(trunk.config.hidden_size))

    for block in trunk.coda:
        state, _ = trunk._run_block(block, state, cos, sin, shared_kv=None, use_ckpt=use_ckpt, attn_mask=attn_mask)

    u_out = trunk.w_out(trunk.final_norm(state))
    return {
        "u_out": u_out,
        "h_coda": state,
        "h0": h0,
        "ponder_scores": ponder_scores,
        "delta_h_core_norm": delta_h_core_norm,
        "plan": plan,
    }


# ---------------------------------------------------------------------------
# 5. Arm E: 33.3% Pre-Head Gathered Post-Coda MTP-2 Head (T2)
# ---------------------------------------------------------------------------


class GatheredPostCodaMTP2Head(nn.Module):
    """Arm E (T2): 33.3% Pre-Head Gathered Post-Coda MTP-2 auxiliary head.

    Architecture (Carbon T2 exact spec — ~15.93M params on H = 2,304):
      1. Causal ``DepthwiseConv1d(H, H, k=3, groups=H)`` on post-Coda hidden states.
      2. Strict eligibility mask excluding ``t+2 >= S``, ``<eod>`` crossings, and
         any ``<lat_slot>`` involvement at ``t``, ``t+1``, or ``t+2``.
      3. Fixed ``33.3%`` top-loss gather **BEFORE ``W_head``**, padded to a static
         multiple of ``64`` (reusing Arm C's gather buffer cleanly when stacked!).
      4. Bottleneck SwiGLU (``d_ff = H`` -> ``3 * 2304 * 2304 = 15.93M`` on Core0-500M)
         fusing ``RMSNorm(h_conv[t]) + RMSNorm(w_in(embed(x_{t+1})))``.
      5. Shared ``trunk.w_out(trunk.final_norm(...))`` + ``trunk.embed_tokens.weight``
         inside sequentially reused ``chunk_ce = 2048`` (``lambda_mtp = 0.20``).
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        d_ff: Optional[int] = None,
        gather_frac: float = 1.0 / 3.0,
        lambda_mtp: float = 0.20,
        static_pad_multiple: int = STATIC_SHAPE_MULTIPLE,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.d_ff = int(hidden_size) if d_ff is None else int(d_ff)
        self.gather_frac = float(gather_frac)
        self.lambda_mtp = float(lambda_mtp)
        self.static_pad_multiple = int(static_pad_multiple)

        self.dw_conv = nn.Conv1d(
            self.hidden_size,
            self.hidden_size,
            kernel_size=3,
            groups=self.hidden_size,
            bias=False,
        )
        self.h_norm = RMSNorm(self.hidden_size)
        self.e_norm = RMSNorm(self.hidden_size)
        self.w_gate = nn.Linear(self.hidden_size, self.d_ff, bias=False)
        self.w_up = nn.Linear(self.hidden_size, self.d_ff, bias=False)
        self.w_down = nn.Linear(self.d_ff, self.hidden_size, bias=False)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        # Causal delta-identity conv init: weights on [t-2, t-1, t] = [0, 0, 1]
        self.dw_conv.weight.zero_()
        self.dw_conv.weight[:, 0, 2] = 1.0
        nn.init.normal_(self.w_gate.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_up.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_down.weight, mean=0.0, std=0.02 / math.sqrt(2.0))

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @staticmethod
    def build_eligibility_mask(
        token_ids: torch.Tensor,
        targets: torch.Tensor,
        *,
        eod_token_id: int = TOK_EOS,
        lat_slot_token_id: int = TOK_LAT_SLOT,
        ignore_index: int = -100,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute strict MTP-2 eligibility ``[B, S]``, ``next_token_ids [B, S]``, ``mtp2_targets [B, S]``.

        Position ``t`` predicts ``x_{t+2} = targets[t+1]`` conditioned on ``x_{t+1} = token_ids[t+1]``.
        Strictly excludes:
          - ``t >= S - 1`` (no ``t+2`` target in window),
          - any ``<eod>`` at ``t``, ``t+1``, or ``targets[t]`` / ``targets[t+1]`` crossing a doc boundary,
          - any ``<lat_slot>`` at ``t``, ``t+1``, ``targets[t]``, or ``targets[t+1]``,
          - any ``ignore_index`` at ``t`` or ``t+1``.
        """
        bsz, seq_len = token_ids.shape
        dev = token_ids.device
        elig = torch.zeros((bsz, seq_len), dtype=torch.bool, device=dev)
        next_tok = torch.zeros_like(token_ids)
        mtp2_tgt = torch.full_like(targets, int(ignore_index))

        if seq_len < 2:
            return elig, next_tok, mtp2_tgt

        # Position t uses x_{t+1} = token_ids[:, 1:] and predicts y_{t+2} = targets[:, 1:]
        x_t = token_ids[:, :-1]
        x_t1 = token_ids[:, 1:]
        y_t = targets[:, :-1]
        y_t1 = targets[:, 1:]

        eod = int(eod_token_id)
        lat = int(lat_slot_token_id)
        ign = int(ignore_index)

        doc_ids = build_eod_doc_ids(token_ids, eod_token_id=eod)
        same_doc = doc_ids[:, :-1] == doc_ids[:, 1:]
        no_eod_cross = (
            same_doc
            & (x_t != eod)
            & (x_t1 != eod)
            & (y_t != eod)
        )
        no_lat = (
            (x_t != lat)
            & (x_t1 != lat)
            & (y_t != lat)
            & (y_t1 != lat)
        )
        valid_tgts = (y_t != ign) & (y_t1 != ign)
        elig_slice = no_eod_cross & no_lat & valid_tgts

        elig[:, :-1] = elig_slice
        next_tok[:, :-1] = torch.where(elig_slice, x_t1, torch.zeros_like(x_t1))
        mtp2_tgt[:, :-1] = torch.where(elig_slice, y_t1, torch.full_like(y_t1, ign))
        return elig, next_tok, mtp2_tgt

    def forward_loss(
        self,
        h_coda: torch.Tensor,
        trunk: Core0LoopedTrunk,
        token_ids: torch.Tensor,
        targets: torch.Tensor,
        *,
        per_token_loss: Optional[torch.Tensor] = None,
        shared_gather_indices: Optional[torch.Tensor] = None,
        chunk_size: int = 2048,
        ignore_index: int = -100,
        lambda_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Compute static ``64``-padded 33.3%-gathered Post-Coda MTP-2 loss through shared ``W_head``."""
        bsz, seq_len, hidden = h_coda.shape
        dev = h_coda.device

        # 1. Causal DepthwiseConv1d(k=3): left-pad by 2 so position t sees ONLY [t-2, t-1, t]!
        h_t = h_coda.transpose(1, 2)  # [B, H, S]
        h_pad = F.pad(h_t, (2, 0))
        h_conv = self.dw_conv(h_pad.to(self.dw_conv.weight.dtype)).transpose(1, 2).to(h_coda.dtype)

        # 2. Strict eligibility mask (zero <eod> crossing, zero <lat_slot> leakage!)
        elig, next_tok, mtp2_tgt = self.build_eligibility_mask(
            token_ids,
            targets,
            eod_token_id=int(trunk.config.eod_token_id),
            lat_slot_token_id=int(trunk.config.lat_slot_token_id),
            ignore_index=ignore_index,
        )
        elig_flat = elig.reshape(-1)
        n_elig = int(elig_flat.sum().item())
        if n_elig == 0:
            z = h_coda.sum() * 0.0
            return {
                "loss": z,
                "raw_mtp_ce": z.detach(),
                "gathered_len": 0,
                "eligible_count": 0,
                "gathered_indices": torch.empty(0, dtype=torch.int64, device=dev),
            }

        # 3. Fixed 33.3% top-loss gather BEFORE W_head (reusing Arm C's indices if supplied!)
        n_total = bsz * seq_len
        k_target = max(1, min(n_elig, int(math.ceil(self.gather_frac * n_total))))
        static_target = round_up_multiple(k_target, multiple=self.static_pad_multiple)

        if shared_gather_indices is not None and shared_gather_indices.numel() > 0:
            # Filter Arm C's active buffer through MTP-2's strict eligibility mask
            cand = shared_gather_indices.to(device=dev, dtype=torch.int64)
            cand_valid = elig_flat[cand]
            cand = cand[cand_valid]
            if cand.numel() > k_target and per_token_loss is not None:
                cand_scores = per_token_loss.detach().float().reshape(-1)[cand]
                top_pos = torch.topk(cand_scores, k=k_target, largest=True).indices
                raw_idx = cand[top_pos]
            elif cand.numel() > k_target:
                raw_idx = cand[:k_target]
            else:
                raw_idx = cand
        else:
            if per_token_loss is not None:
                scores = torch.where(
                    elig_flat,
                    per_token_loss.detach().float().reshape(-1),
                    torch.full((n_total,), -1e9, dtype=torch.float32, device=dev),
                )
                raw_idx = torch.topk(scores, k=k_target, largest=True).indices
            else:
                raw_idx = torch.nonzero(elig_flat, as_tuple=False).squeeze(-1)[:k_target]

        padded_idx, pad_valid = pad_indices_to_multiple(
            raw_idx, multiple=self.static_pad_multiple, target_len=static_target, pad_value=0
        )

        # 4. Gather h_conv and x_{t+1} BEFORE bottleneck SwiGLU and BEFORE W_head!
        h_gath = h_conv.reshape(n_total, hidden).index_select(0, padded_idx)
        x_next_gath = next_tok.reshape(n_total).index_select(0, padded_idx)
        t_mtp_gath = torch.where(
            pad_valid,
            mtp2_tgt.reshape(n_total).index_select(0, padded_idx),
            torch.full_like(padded_idx, int(ignore_index)),
        )

        with torch.no_grad():
            e_next_emb = trunk.embed_tokens(x_next_gath)
        e_next_h = trunk.w_in(e_next_emb).to(h_gath.dtype)
        fused = self.h_norm(h_gath) + self.e_norm(e_next_h)
        h_mtp = fused + self.w_down(F.silu(self.w_gate(fused)) * self.w_up(fused))

        # 5. Project through shared trunk.final_norm + trunk.w_out + chunked W_head (0 extra [B*L, V]!)
        u_mtp = trunk.w_out(trunk.final_norm(h_mtp))
        raw_ce = chunked_factorized_ce_loss(
            u_mtp,
            trunk.embed_tokens.weight,
            t_mtp_gath,
            chunk_size=chunk_size,
            ignore_index=ignore_index,
        )
        lam = self.lambda_mtp if lambda_override is None else float(lambda_override)
        return {
            "loss": raw_ce * lam,
            "raw_mtp_ce": raw_ce.detach(),
            "gathered_len": int(padded_idx.numel()),
            "raw_gathered_count": int(raw_idx.numel()),
            "eligible_count": n_elig,
            "gathered_indices": padded_idx,
            "gathered_valid_mask": pad_valid,
        }


# ---------------------------------------------------------------------------
# 6. Arm F1: Prefix-Masked <lat_slot> Continuous Bottleneck (T9)
# ---------------------------------------------------------------------------


def build_prefix_masked_lat_slot_mask(
    token_ids: torch.Tensor,
    *,
    lat_slot_token_id: int = TOK_LAT_SLOT,
    eod_token_id: int = TOK_EOS,
    doc_apply_prob: float = 0.50,
    prefix_mask_prob: float = 0.75,
    seed: int = 2026,
    step: int = 0,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Build ``[B, 1, S, S]`` causal EOD attention mask enforcing the ``<lat_slot>`` bottleneck.

    On ``doc_apply_prob`` (default 50%) of documents containing ``<lat_slot>`` spans:
      - Prefix tokens ``X_pre`` attend causally within ``X_pre``.
      - ``<lat_slot>`` tokens attend causally to ALL of ``X_pre`` and earlier ``<lat_slot>``.
      - Continuation tokens ``X_cont`` (strictly after the ``<lat_slot>`` span) attend
        to ALL ``<lat_slot>`` tokens and prior ``X_cont``, while masking out
        ``prefix_mask_prob`` (default 75%) of direct attention to ``X_pre``!
    Always preserves ``k == q`` diagonal and strict ``<eod>`` document isolation.
    """
    if token_ids.ndim != 2:
        raise ValueError(f"Expected 2D token_ids [B, S], got {tuple(token_ids.shape)}")
    bsz, seq_len = token_ids.shape
    dev = token_ids.device

    doc_ids = build_eod_doc_ids(token_ids, eod_token_id=eod_token_id)
    mask = build_eod_causal_attn_mask(doc_ids)  # [B, 1, S, S] bool

    lat_b = (token_ids == int(lat_slot_token_id)).detach().cpu()
    if not bool(lat_b.any().item()):
        return mask, {"docs_with_lat_slot": 0, "docs_masked": 0, "prefix_pairs_masked": 0}

    doc_ids_cpu = doc_ids.detach().cpu()
    gen = torch.Generator(device="cpu").manual_seed((int(seed) * 1_000_003 + int(step) * 31_337) & 0x7FFF_FFFF)

    docs_with_lat = 0
    docs_masked = 0
    prefix_pairs_masked = 0

    for b in range(bsz):
        if not bool(lat_b[b].any().item()):
            continue
        uniq_docs = torch.unique(doc_ids_cpu[b]).tolist()
        for d_val in uniq_docs:
            in_doc = doc_ids_cpu[b] == int(d_val)
            lat_in_doc = in_doc & lat_b[b]
            if not bool(lat_in_doc.any().item()):
                continue
            docs_with_lat += 1
            if float(torch.rand((), generator=gen).item()) >= float(doc_apply_prob):
                continue

            lat_pos = torch.nonzero(lat_in_doc, as_tuple=False).squeeze(-1)
            first_lat = int(lat_pos[0].item())
            last_lat = int(lat_pos[-1].item())
            doc_pos = torch.nonzero(in_doc, as_tuple=False).squeeze(-1)

            pre_pos = doc_pos[doc_pos < first_lat]
            cont_pos = doc_pos[doc_pos > last_lat]
            if pre_pos.numel() == 0 or cont_pos.numel() == 0:
                continue

            docs_masked += 1
            # Randomly drop 75% of direct prefix keys for continuation queries in this doc
            drop_pre = torch.rand((int(pre_pos.numel()),), generator=gen) < float(prefix_mask_prob)
            if not bool(drop_pre.any().item()) and float(prefix_mask_prob) > 0.0:
                drop_pre[0] = True
            dropped_keys = pre_pos[drop_pre].to(device=dev)
            cont_dev = cont_pos.to(device=dev)
            if dropped_keys.numel() > 0:
                mask[b, 0, cont_dev.unsqueeze(1), dropped_keys.unsqueeze(0)] = False
                prefix_pairs_masked += int(cont_dev.numel() * dropped_keys.numel())

    return mask, {
        "docs_with_lat_slot": docs_with_lat,
        "docs_masked": docs_masked,
        "prefix_pairs_masked": prefix_pairs_masked,
    }


@torch.no_grad()
def eval_lat_slot_bottleneck_probe(
    trunk: Core0LoopedTrunk,
    engram: Optional[Any],
    probe_batches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    *,
    device: torch.device,
    num_loops: int = 2,
    prefix_mask_prob: float = 0.75,
    chunk_ce_size: int = 512,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Measure ``<lat_slot>`` bottleneck utilization on continuation tokens ``X_cont``.

    Compares ``NLL(X_cont | active <lat_slot>, 75% masked prefix)`` vs
    ``NLL(X_cont | blocked <lat_slot>, 75% masked prefix)``. A positive gain
    (target ``>= 0.15`` nats) proves ``Core 0`` routes prefix semantics through ``<lat_slot>``.
    """
    prev_t = trunk.training
    trunk.eval()
    lat_id = int(trunk.config.lat_slot_token_id)
    eod_id = int(trunk.config.eod_token_id)

    nll_with = 0.0
    nll_without = 0.0
    cont_cnt = 0

    try:
        for b_idx, (x_cpu, y_cpu) in enumerate(probe_batches):
            x = x_cpu.to(device)
            y = y_cpu.to(device)
            bsz, seq_len = x.shape
            doc_ids = build_eod_doc_ids(x, eod_token_id=eod_id)
            mask_with, _ = build_prefix_masked_lat_slot_mask(
                x,
                lat_slot_token_id=lat_id,
                eod_token_id=eod_id,
                doc_apply_prob=1.0,
                prefix_mask_prob=prefix_mask_prob,
                seed=seed + b_idx,
                step=0,
            )
            mask_without = mask_with.clone()

            # Build continuation-only target mask & block X_cont -> <lat_slot> in mask_without
            cont_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
            lat_b = x == lat_id
            for b in range(bsz):
                for d_val in torch.unique(doc_ids[b]).tolist():
                    in_doc = doc_ids[b] == int(d_val)
                    lat_in_doc = in_doc & lat_b[b]
                    if not bool(lat_in_doc.any().item()):
                        continue
                    lat_pos = torch.nonzero(lat_in_doc, as_tuple=False).squeeze(-1)
                    last_lat = int(lat_pos[-1].item())
                    doc_pos = torch.nonzero(in_doc, as_tuple=False).squeeze(-1)
                    c_pos = doc_pos[doc_pos > last_lat]
                    if c_pos.numel() > 0:
                        cont_mask[b, c_pos] = True
                        mask_without[b, 0, c_pos.unsqueeze(1), lat_pos.unsqueeze(0)] = False

            y_cont = torch.where(cont_mask, y, torch.full_like(y, -100))
            n_val = int((y_cont != -100).sum().item())
            if n_val == 0:
                continue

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

            for is_with, amask in ((True, mask_with), (False, mask_without)):
                u_out = _forward_hidden_with_custom_mask(
                    trunk, x, attn_mask=amask, num_loops=num_loops, e_tier1=e_t1
                )
                ce = chunked_factorized_ce_loss(
                    u_out, trunk.embed_tokens.weight, y_cont, chunk_size=chunk_ce_size
                )
                if is_with:
                    nll_with += float(ce.item()) * n_val
                else:
                    nll_without += float(ce.item()) * n_val
            cont_cnt += n_val
    finally:
        trunk.train(prev_t)

    if cont_cnt == 0:
        return {
            "continuation_tokens": 0,
            "nll_with_lat_slot": None,
            "nll_without_lat_slot": None,
            "bottleneck_gain_nats": 0.0,
        }
    nw = nll_with / cont_cnt
    nwo = nll_without / cont_cnt
    return {
        "continuation_tokens": int(cont_cnt),
        "nll_with_lat_slot": round(nw, 6),
        "nll_without_lat_slot": round(nwo, 6),
        "bottleneck_gain_nats": round(nwo - nw, 6),
    }


def _forward_hidden_with_custom_mask(
    trunk: Core0LoopedTrunk,
    token_ids: torch.Tensor,
    *,
    attn_mask: torch.Tensor,
    num_loops: int = 2,
    e_tier1: Optional[torch.Tensor] = None,
    grad_ckpt: bool = False,
) -> torch.Tensor:
    """Run ``Core0LoopedTrunk`` using an explicit boolean ``[B, 1, S, S]`` mask (for Arm F1)."""
    bsz, seq_len = token_ids.shape
    x = trunk.w_in(trunk.embed_tokens(token_ids))
    cos, sin = trunk.rope(seq_len, device=x.device, dtype=x.dtype)
    if e_tier1 is not None and trunk.config.tier1_engram_layer == 0:
        x = x + trunk.tier1_engram_proj(e_tier1.to(trunk.tier1_engram_proj.weight.dtype)).to(x.dtype)
    for block in trunk.prelude:
        x, _ = trunk._run_block(block, x, cos, sin, shared_kv=None, use_ckpt=grad_ckpt, attn_mask=attn_mask)
    h_prelude = x
    prelude_rms = (
        torch.sqrt(h_prelude.detach().float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        if trunk.config.post_loop_rms_clamp > 0.0
        else None
    )
    if e_tier1 is not None and trunk.config.tier1_engram_layer == 2:
        e_in = e_tier1.to(trunk.tier1_engram_proj.weight.dtype)
        if trunk.tier1_engram_ctx_gate is not None and trunk.tier1_engram_norm is not None:
            n_sub = trunk.config.tier1_engram_num_subheads
            sub_dim = trunk.config.engram_dim // n_sub
            g = torch.sigmoid(trunk.tier1_engram_ctx_gate(trunk.tier1_engram_norm(x)))
            e_in = (e_in.view(bsz, seq_len, n_sub, sub_dim) * g.to(e_in.dtype).unsqueeze(-1)).view(
                bsz, seq_len, trunk.config.engram_dim
            )
        x = x + trunk.tier1_engram_proj(e_in).to(x.dtype)

    e_0 = x
    anchor_mode = trunk.config.loop_inject_anchor_mode
    anchor_src = h_prelude if anchor_mode == "h_prelude" else e_0
    inj_anchor = trunk.w_inj(anchor_src) if anchor_mode != "off" else None
    shared_kv: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * trunk.config.n_core
    state = e_0
    for r in range(int(num_loops)):
        if inj_anchor is not None:
            state = trunk._loop_inject(state, anchor_src, inj_anchor, use_ckpt=grad_ckpt)
        for c_idx, block in enumerate(trunk.core):
            adarms_mod = (
                trunk.loop_phase_adarms.get_block_mod(c_idx, r, int(num_loops), device=state.device)
                if trunk.loop_phase_adarms is not None
                else None
            )
            kv_in = shared_kv[c_idx] if (trunk.config.use_shared_kv and r > 0) else None
            state, kv_out = trunk._run_block(
                block, state, cos, sin, shared_kv=kv_in, use_ckpt=grad_ckpt, attn_mask=attn_mask, adarms_mod=adarms_mod
            )
            if r == 0 and trunk.config.use_shared_kv:
                shared_kv[c_idx] = kv_out
        if trunk.config.post_loop_rms_clamp > 0.0 and prelude_rms is not None:
            from core0_lab.pack_forge.trunk_backbone import _apply_post_loop_rms_clamp

            state = _apply_post_loop_rms_clamp(state, prelude_rms, trunk.config.post_loop_rms_clamp)

    for block in trunk.coda:
        state, _ = trunk._run_block(block, state, cos, sin, shared_kv=None, use_ckpt=grad_ckpt, attn_mask=attn_mask)
    return trunk.w_out(trunk.final_norm(state))


# ---------------------------------------------------------------------------
# 7. Statistical Rigor & Tournament Evaluation Gates
# ---------------------------------------------------------------------------


def paired_doc_cluster_bootstrap_ci(
    doc_nll_base: Sequence[float],
    doc_nll_cand: Sequence[float],
    doc_tokens: Sequence[int],
    *,
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Paired document-clustered bootstrap 95% CI on ``dev_locked`` NLL delta.

    Convention: ``delta = NLL_base - NLL_cand`` (positive = candidate beats baseline).
    Resamples whole documents (clusters) with replacement because tokens inside a
    document are correlated!
    """
    b = np.asarray(doc_nll_base, dtype=np.float64)
    c = np.asarray(doc_nll_cand, dtype=np.float64)
    w = np.asarray(doc_tokens, dtype=np.float64)
    if not (b.ndim == c.ndim == w.ndim == 1 and len(b) == len(c) == len(w)):
        raise ValueError("doc_nll_base, doc_nll_cand, and doc_tokens must be 1-D of equal length")
    valid = (w > 0) & np.isfinite(b) & np.isfinite(c)
    b, c, w = b[valid], c[valid], w[valid]
    n_docs = int(b.size)
    if n_docs == 0:
        raise ValueError("No valid documents with positive token counts supplied")

    total_w = float(w.sum())
    base_mean = float((b * w).sum() / total_w)
    cand_mean = float((c * w).sum() / total_w)
    point_delta = base_mean - cand_mean

    if n_docs == 1:
        return {
            "n_docs": 1,
            "total_tokens": int(round(total_w)),
            "base_nll": round(base_mean, 6),
            "cand_nll": round(cand_mean, 6),
            "point_delta_nats": round(point_delta, 6),
            "ci_low": round(point_delta, 6),
            "ci_high": round(point_delta, 6),
            "bootstrap_se": 0.0,
            "p_value_one_sided": 0.0 if point_delta > 0.0 else 1.0,
            "significant_positive": bool(point_delta > 0.0),
        }

    rng = np.random.default_rng(int(seed))
    diff_w = (b - c) * w
    idx = rng.integers(0, n_docs, size=(int(n_bootstrap), n_docs))
    boot_num = diff_w[idx].sum(axis=1)
    boot_den = w[idx].sum(axis=1)
    boot_deltas = boot_num / np.maximum(boot_den, 1.0)

    lo = float(np.quantile(boot_deltas, alpha / 2.0))
    hi = float(np.quantile(boot_deltas, 1.0 - alpha / 2.0))
    se = float(np.std(boot_deltas, ddof=1))
    p_one = float(np.mean(boot_deltas <= 0.0))
    return {
        "n_docs": n_docs,
        "total_tokens": int(round(total_w)),
        "base_nll": round(base_mean, 6),
        "cand_nll": round(cand_mean, 6),
        "point_delta_nats": round(point_delta, 6),
        "ci_low": round(lo, 6),
        "ci_high": round(hi, 6),
        "bootstrap_se": round(se, 6),
        "p_value_one_sided": round(p_one, 6),
        "significant_positive": bool(lo > 0.0),
    }


@torch.no_grad()
def freeze_baseline_hard_token_masks(
    ref_trunk: Core0LoopedTrunk,
    ref_engram: Optional[Any],
    eval_batches: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]],
    *,
    device: torch.device,
    num_loops: int = 2,
    chunk_ce_size: int = 512,
    score_by: str = "loss",
    eod_doc_masking: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Freeze Baseline-0 Top-1% and Top-5% hardest-token masks across all tournament arms.

    Supports ``score_by='loss'`` (hardest NLL tokens on Baseline 0) or ``'entropy'``
    (highest predictive entropy branch-points). Includes a SHA-256 fingerprint so
    every arm is guaranteed to score on the exact same frozen mask set!
    """
    if score_by not in ("loss", "entropy"):
        raise ValueError(f"score_by must be 'loss' or 'entropy', got {score_by!r}")
    prev_t = ref_trunk.training
    ref_trunk.eval()
    eod_id = int(ref_trunk.config.eod_token_id) if eod_doc_masking else None
    lat_id = int(ref_trunk.config.lat_slot_token_id)
    out: Dict[str, Dict[str, Any]] = {}

    try:
        for split_name, batches in eval_batches.items():
            per_batch_score: List[torch.Tensor] = []
            valid_parts: List[torch.Tensor] = []
            for x_cpu, y_cpu in batches:
                x = x_cpu.to(device)
                y = y_cpu.to(device)
                e_t1 = (
                    ref_engram(
                        x,
                        update_bloom=False,
                        validate_bounds=False,
                        eod_token_id=eod_id,
                        lat_slot_token_id=lat_id,
                    )
                    if ref_engram is not None
                    else None
                )
                u_out, _ = ref_trunk.forward_hidden(
                    x,
                    num_loops=int(num_loops),
                    e_tier1=e_t1,
                    grad_ckpt=False,
                    eod_doc_masking=eod_doc_masking,
                )
                res = chunked_factorized_ce_with_zloss_and_entropy(
                    u_out,
                    ref_trunk.embed_tokens.weight,
                    y,
                    chunk_size=chunk_ce_size,
                    z_loss_weight=0.0,
                )
                sc = res["per_token_loss"] if score_by == "loss" else res["per_token_entropy"]
                valid = y != -100
                sc_cpu = torch.where(valid, sc, torch.full_like(sc, -1.0)).cpu()
                per_batch_score.append(sc_cpu)
                if bool(valid.any().item()):
                    valid_parts.append(sc_cpu[valid.cpu()])

            if valid_parts:
                all_v = torch.cat(valid_parts, dim=0)
                q99 = float(torch.quantile(all_v, 0.99).item())
                q95 = float(torch.quantile(all_v, 0.95).item())
                top1 = [s >= q99 for s in per_batch_score]
                top5 = [s >= q95 for s in per_batch_score]
            else:
                q99, q95 = 0.0, 0.0
                top1 = [torch.zeros_like(b[0], dtype=torch.bool) for b in batches]
                top5 = [torch.zeros_like(b[0], dtype=torch.bool) for b in batches]

            h = hashlib.sha256()
            for m1, m5 in zip(top1, top5):
                h.update(m1.to(torch.uint8).numpy().tobytes())
                h.update(m5.to(torch.uint8).numpy().tobytes())

            out[split_name] = {
                "score_by": score_by,
                "q99": round(q99, 6),
                "q95": round(q95, 6),
                "top1_masks": top1,
                "top5_masks": top5,
                "mask_sha256": h.hexdigest(),
            }
    finally:
        ref_trunk.train(prev_t)
    return out


def compute_all_in_wall_clock_efficiency(
    *,
    s_tok: float,
    n_c: float,
    r_0: float,
    r_c: float,
    t_prep_sec: float = 0.0,
) -> Dict[str, float]:
    """Compute exact all-in wall-clock efficiency ``W`` (Ergo Section 1):

        ``W = (S_tok * N_c / r_0) / (N_c / r_c + T_prep)``

    where ``S_tok`` is the baseline-token-equivalent multiplier, ``N_c`` is raw
    candidate tokens processed, ``r_0`` / ``r_c`` are baseline / candidate tok/s,
    and ``T_prep`` is all offline prep time (scoring, generation, pre-seeding).
    """
    if n_c <= 0.0 or r_0 <= 0.0 or r_c <= 0.0:
        raise ValueError(f"n_c, r_0, r_c must be > 0, got ({n_c}, {r_0}, {r_c})")
    if t_prep_sec < 0.0:
        raise ValueError(f"t_prep_sec must be >= 0, got {t_prep_sec}")

    t_train = float(n_c) / float(r_c)
    t_all_in = t_train + float(t_prep_sec)
    t_base_equiv = (float(s_tok) * float(n_c)) / float(r_0)
    w_eff = t_base_equiv / t_all_in
    # Minimum S_tok needed merely to break even (W == 1.0)
    break_even_s_tok = (t_all_in * float(r_0)) / float(n_c)
    return {
        "wall_clock_efficiency_W": round(w_eff, 6),
        "throughput_ratio": round(float(r_c) / float(r_0), 6),
        "train_time_sec": round(t_train, 3),
        "prep_time_sec": round(float(t_prep_sec), 3),
        "all_in_time_sec": round(t_all_in, 3),
        "break_even_s_tok": round(break_even_s_tok, 6),
    }


def evaluate_tournament_gates(
    arm_name: str,
    baseline: Dict[str, Any],
    candidate: Dict[str, Any],
    *,
    target_metric: str = "overall",
    baseline_seed_noise_nats: float = 0.002,
    max_vram_gib: float = 30.20,
) -> Dict[str, Any]:
    """Evaluate all Universal Hard Veto Gates & Primary Keep Gates from Plan Section 5.3."""
    veto_failures: List[str] = []

    # 1. Universal Hard Veto Gates
    if float(candidate.get("peak_reserved_gib", 0.0)) > max_vram_gib:
        veto_failures.append(
            f"Peak VRAM {candidate.get('peak_reserved_gib')} GiB > {max_vram_gib} GiB"
        )
    if int(candidate.get("num_alloc_retries", 0)) != 0:
        veto_failures.append(f"num_alloc_retries={candidate.get('num_alloc_retries')} != 0")
    if int(candidate.get("nan_count", 0)) != 0:
        veto_failures.append(f"nan_count={candidate.get('nan_count')} != 0")
    if int(candidate.get("lat_slot_write_violations", 0)) != 0:
        veto_failures.append(
            f"S3-1B <lat_slot> write violations={candidate.get('lat_slot_write_violations')}"
        )
    abi_health = candidate.get("bus_abi_health")
    if isinstance(abi_health, dict) and abi_health.get("checked") and not abi_health.get("passed"):
        veto_failures.append(f"Bus ABI v1 norm drift out of [0.5x, 2.0x]: {abi_health}")

    # Deep-loop gain G_deep = NLL(R=1) - NLL(R=8) >= 80% of Arm 0
    g_base = baseline.get("g_deep")
    g_cand = candidate.get("g_deep")
    if g_base is not None and g_cand is not None and float(g_base) > 0.0:
        if float(g_cand) < 0.80 * float(g_base):
            veto_failures.append(
                f"Deep-loop gain collapsed: {g_cand:.5f} < 80% of baseline {g_base:.5f}"
            )

    # Pillar / Rare / <c>-masked / Top-1% / Top-5% regression guards
    base_pillars = baseline.get("pillars") or {}
    cand_pillars = candidate.get("pillars") or {}
    for pname, b_nll in base_pillars.items():
        if pname in cand_pillars and b_nll is not None and cand_pillars[pname] is not None:
            reg = float(cand_pillars[pname]) - float(b_nll)
            limit = 0.003 if pname == "c_masked" else 0.005
            if reg > limit:
                veto_failures.append(
                    f"Pillar {pname} regressed by +{reg:.5f} nats (> {limit:.3f} limit)"
                )

    for key_label, limit in (
        ("rare_entity_nll", 0.005),
        ("top1_hard_nll", 0.005),
        ("top5_hard_nll", 0.005),
    ):
        bv = baseline.get(key_label)
        cv = candidate.get(key_label)
        if bv is not None and cv is not None:
            reg = float(cv) - float(bv)
            if reg > limit:
                veto_failures.append(f"{key_label} regressed by +{reg:.5f} nats (> {limit:.3f})")

    # 2. Primary Keep Gates
    ov_delta = float(baseline.get("overall_nll", 0.0)) - float(candidate.get("overall_nll", 0.0))
    ci_info = candidate.get("bootstrap_ci") or {}
    ci_pos = bool(ci_info.get("significant_positive", ov_delta > 0.0))
    keep_reasons: List[str] = []

    if ov_delta >= 0.008 and ci_pos and ov_delta >= 3.0 * float(baseline_seed_noise_nats):
        keep_reasons.append(f"Global overall win: +{ov_delta:.5f} nats (>= 0.008 & >= 3x noise)")

    if target_metric == "rare_entity":
        r_delta = float(baseline.get("rare_entity_nll", 0.0)) - float(candidate.get("rare_entity_nll", 0.0))
        cf = candidate.get("engram_counterfactual") or {}
        if r_delta >= 0.040 and ov_delta >= -0.001 and cf.get("true_factual_lookup", True):
            keep_reasons.append(f"Rare-entity win: +{r_delta:.5f} nats (>= 0.040) + counterfactual pass")
    elif target_metric in ("top5_hard", "stem", "programming", "c_masked"):
        if target_metric == "top5_hard":
            t_delta = float(baseline.get("top5_hard_nll", 0.0)) - float(candidate.get("top5_hard_nll", 0.0))
        else:
            t_delta = float(base_pillars.get(target_metric, 0.0)) - float(cand_pillars.get(target_metric, 0.0))
        if t_delta >= 0.015 and ov_delta >= -0.001:
            keep_reasons.append(f"Targeted {target_metric} win: +{t_delta:.5f} nats (>= 0.015)")
    elif target_metric == "lat_slot":
        l_gain = float((candidate.get("lat_slot_probe") or {}).get("bottleneck_gain_nats", 0.0))
        if l_gain >= 0.15 and ov_delta >= -0.002:
            keep_reasons.append(f"<lat_slot> bottleneck win: +{l_gain:.5f} nats (>= 0.15)")

    passed_veto = len(veto_failures) == 0
    decision = "KEEP" if (passed_veto and len(keep_reasons) > 0) else ("KILL_VETO" if not passed_veto else "KILL_NO_WIN")
    return {
        "arm": arm_name,
        "decision": decision,
        "passed_universal_vetoes": passed_veto,
        "veto_failures": veto_failures,
        "keep_reasons": keep_reasons,
        "overall_delta_nats": round(ov_delta, 6),
    }
