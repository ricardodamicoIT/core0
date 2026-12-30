# SPDX-License-Identifier: Apache-2.0
"""Core 0 Stage C2: C++-Controlled Anytime Loop Halting (`anytime_loop.py`).

Deterministic runtime loop-halting controller for Core 0's 2+4+2 looped trunk:
  1. Hidden-state relative convergence: ||h_r - h_{r-1}||_2 / (||h_r||_2 + eps)
  2. Exit logit confidence: Top-2 logit margin & Shannon entropy
  3. Live C++ parser-state overrides (force R=1 on <ptr> copy / boilerplate JSON keys;
     allow deeper R=2..8 inside <think> / hard code / <c> expressions)
  4. Zero-retraining `reasoning_effort` presets (`low` / `medium` / `high`)
  5. Clean `L0-Proxy` `0 / A / B` FLOP-matched evaluation harness with bit-exact
     Arm A vs Arm B Coda parity when given identical `halt_depths`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from core0_lab.pack_forge.trunk_backbone import Core0LoopedTrunk


class ParserState(IntEnum):
    """Live parser state emitted by C++ Shadow Lexer `S_t`."""

    PROSE = 0
    THINK = 1
    COPROC_EXPR = 2
    TOOL_CALL_KEY = 3  # JSON schema key / boilerplate -> force R=1
    TOOL_CALL_VAL = 4  # Tool argument value -> allow moderate R
    PTR_COPY = 5       # Verbatim <ptr> copy span -> force R=1
    BOILERPLATE = 6    # Punctuation / closing delimiters -> force R=1
    HARD_CODE = 7      # Algorithmic code body -> allow deep R


DEFAULT_PARSER_BOUNDS: Dict[ParserState, Tuple[int, int]] = {
    ParserState.PROSE: (1, 2),
    ParserState.THINK: (2, 8),
    ParserState.COPROC_EXPR: (2, 8),
    ParserState.TOOL_CALL_KEY: (1, 1),
    ParserState.TOOL_CALL_VAL: (1, 4),
    ParserState.PTR_COPY: (1, 1),
    ParserState.BOILERPLATE: (1, 1),
    ParserState.HARD_CODE: (2, 8),
}


@dataclass
class AnytimeLoopConfig:
    """Configuration for deterministic C++-controlled anytime loop halting."""

    min_loops: int = 1
    max_loops: int = 8
    conv_tol: float = 0.05
    conv_eps: float = 1e-6
    margin_threshold: float = 3.0
    entropy_threshold: float = 0.35
    halt_policy: str = "converged_or_confident"
    reasoning_effort: str = "medium"
    parser_bounds: Dict[ParserState, Tuple[int, int]] = field(
        default_factory=lambda: dict(DEFAULT_PARSER_BOUNDS)
    )

    def __post_init__(self) -> None:
        if self.min_loops < 1:
            raise ValueError(f"min_loops must be >= 1, got {self.min_loops}")
        if self.max_loops < self.min_loops:
            raise ValueError(
                f"max_loops ({self.max_loops}) must be >= min_loops ({self.min_loops})"
            )
        if self.halt_policy not in {
            "converged_or_confident",
            "converged_and_confident",
            "converged_only",
            "confident_only",
        }:
            raise ValueError(f"Unsupported halt_policy: {self.halt_policy}")
        if self.reasoning_effort not in {"low", "medium", "high"}:
            raise ValueError(f"Unsupported reasoning_effort: {self.reasoning_effort}")

    def effective_thresholds(self) -> Tuple[float, float, float, int]:
        """Scale thresholds by `reasoning_effort` without any weight retraining."""
        if self.reasoning_effort == "low":
            return (
                self.conv_tol * 2.0,
                self.margin_threshold * 0.65,
                self.entropy_threshold * 1.6,
                max(self.min_loops, min(self.max_loops, 3)),
            )
        if self.reasoning_effort == "high":
            return (
                self.conv_tol * 0.4,
                self.margin_threshold * 1.5,
                self.entropy_threshold * 0.5,
                self.max_loops,
            )
        return (
            self.conv_tol,
            self.margin_threshold,
            self.entropy_threshold,
            self.max_loops,
        )

    def bounds_for_state(self, state: ParserState) -> Tuple[int, int]:
        """Return effective `(min_r, max_r)` clamped by effort & global config."""
        _, _, _, eff_max = self.effective_thresholds()
        p_min, p_max = self.parser_bounds.get(state, (self.min_loops, eff_max))
        if p_max == 1:
            return (1, 1)
        lo = max(self.min_loops, min(p_min, eff_max))
        hi = max(lo, min(p_max, eff_max))
        return (lo, hi)


def compute_convergence_metric(
    h_curr: torch.Tensor,
    h_prev: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute exact FP32 relative hidden-state delta: ||h_r - h_{r-1}|| / (||h_r|| + eps)."""
    hc = h_curr.float()
    hp = h_prev.float()
    diff_norm = torch.linalg.vector_norm(hc - hp, ord=2, dim=-1)
    curr_norm = torch.linalg.vector_norm(hc, ord=2, dim=-1)
    return diff_norm / (curr_norm + eps)


def compute_logit_confidence(logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(top2_margin, shannon_entropy)` in FP32 over the vocabulary dimension."""
    z = logits.float()
    top2 = torch.topk(z, k=min(2, z.shape[-1]), dim=-1).values
    if top2.shape[-1] == 2:
        margin = top2[..., 0] - top2[..., 1]
    else:
        margin = torch.full_like(top2[..., 0], float("inf"))
    log_probs = F.log_softmax(z, dim=-1)
    probs = log_probs.exp()
    entropy = (-(probs * log_probs).sum(dim=-1)).clamp(min=0.0)
    return margin, entropy


@dataclass
class AnytimeStepDecision:
    """Per-token halting decision at loop iteration `r` (1-indexed)."""

    should_halt: torch.Tensor      # [B, S] bool
    converged: torch.Tensor        # [B, S] bool
    confident: torch.Tensor        # [B, S] bool
    parser_capped: torch.Tensor    # [B, S] bool
    rel_delta: torch.Tensor        # [B, S] float32
    top2_margin: torch.Tensor      # [B, S] float32
    entropy: torch.Tensor          # [B, S] float32


class AnytimeHaltController:
    """Deterministic C++-equivalent controller deciding per-token loop exits."""

    def __init__(self, config: Optional[AnytimeLoopConfig] = None) -> None:
        self.config = config or AnytimeLoopConfig()

    def bounds_for_state(self, state: ParserState) -> Tuple[int, int]:
        return self.config.bounds_for_state(state)

    def _state_bounds_tensors(
        self, parser_states: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = parser_states.device
        max_enum = max(int(s) for s in ParserState) + 1
        min_lut = torch.full((max_enum,), self.config.min_loops, dtype=torch.int64, device=device)
        max_lut = torch.full((max_enum,), self.config.max_loops, dtype=torch.int64, device=device)
        for st in ParserState:
            lo, hi = self.config.bounds_for_state(st)
            min_lut[int(st)] = lo
            max_lut[int(st)] = hi
        clamped = parser_states.to(torch.int64).clamp(0, max_enum - 1)
        return min_lut[clamped], max_lut[clamped]

    @torch.no_grad()
    def decide_step(
        self,
        loop_idx_1based: int,
        h_curr: torch.Tensor,
        h_prev: torch.Tensor,
        logits: torch.Tensor,
        parser_states: Optional[torch.Tensor] = None,
    ) -> AnytimeStepDecision:
        """Evaluate exact halting condition for loop `r = loop_idx_1based`.

        Relative hidden-state convergence compares consecutive Core iterations
        (`r >= 2`, i.e., `h^{(r)}` vs `h^{(r-1)}`), while exit confidence and
        parser hard caps can halt immediately at `r == 1`.
        """
        if loop_idx_1based < 1:
            raise ValueError(f"loop_idx_1based must be >= 1, got {loop_idx_1based}")

        shape = h_curr.shape[:-1]
        device = h_curr.device
        if parser_states is None:
            parser_states = torch.zeros(shape, dtype=torch.int64, device=device)

        min_r, max_r = self._state_bounds_tensors(parser_states)
        conv_tol, margin_thr, ent_thr, _ = self.config.effective_thresholds()

        rel_delta = compute_convergence_metric(h_curr, h_prev, eps=self.config.conv_eps)
        margin, entropy = compute_logit_confidence(logits)

        converged = (rel_delta < conv_tol) & (loop_idx_1based >= 2)
        confident = (margin >= margin_thr) & (entropy <= ent_thr)

        policy = self.config.halt_policy
        if policy == "converged_or_confident":
            signal_halt = converged | confident
        elif policy == "converged_and_confident":
            signal_halt = converged & confident
        elif policy == "converged_only":
            signal_halt = converged
        else:
            signal_halt = confident

        parser_capped = loop_idx_1based >= max_r
        can_halt = loop_idx_1based >= min_r
        should_halt = parser_capped | (can_halt & signal_halt)

        return AnytimeStepDecision(
            should_halt=should_halt,
            converged=converged,
            confident=confident,
            parser_capped=parser_capped,
            rel_delta=rel_delta,
            top2_margin=margin,
            entropy=entropy,
        )


@dataclass
class AnytimeRunResult:
    """Output of running `Core0LoopedTrunk` under anytime halting or per-token depths."""

    logits: torch.Tensor                  # [B, S, V]
    halt_depths: torch.Tensor             # [B, S] int64 in [1..R_max]
    total_core_iters: int                 # Logical active token-iterations: sum(halt_depths)
    dense_core_iters: int                 # Dense parallel batch token-passes: B * S * max(halt_depths)
    mean_r: float
    rel_deltas: List[torch.Tensor] = field(default_factory=list)
    entropies: List[torch.Tensor] = field(default_factory=list)
    margins: List[torch.Tensor] = field(default_factory=list)


def _coda_to_logits(
    trunk: Core0LoopedTrunk,
    state: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Run Coda + factorized lm_head on a Core state."""
    x = state
    for block in trunk.coda:
        x, _ = block(x, cos, sin, shared_kv=None)
    u_out = trunk.w_out(trunk.final_norm(x))
    return F.linear(u_out, trunk.embed_tokens.weight)


def _run_freeze_masked_core_step(
    trunk: Core0LoopedTrunk,
    state: torch.Tensor,
    e_0: torch.Tensor,
    inj_e0: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    active_mask_2d: torch.Tensor,
    r_1based: int,
    core_kv_cache: List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
) -> torch.Tensor:
    """Run one Core loop iteration enforcing strict Monotone Token-Freeze on states & KVs.

    When `use_shared_kv=True`, all loops `r >= 2` reuse Loop-1 KV (`core_kv_cache[c_idx]`).
    When `use_shared_kv=False`, halted tokens (`~active_mask_2d`) strictly alias/freeze
    their prior-loop `(K, V)` BEFORE attention runs, preventing unfrozen KV leakage!
    """
    active_h = active_mask_2d.unsqueeze(-1)
    active_kv = active_mask_2d[:, None, :, None]

    injected = trunk._loop_inject(state, e_0, inj_e0, use_ckpt=False)
    cur = torch.where(active_h, injected, state)

    for c_idx, block in enumerate(trunk.core):
        if trunk.config.use_shared_kv:
            kv_in = core_kv_cache[c_idx] if r_1based > 1 else None
            nxt, kv_out = block(cur, cos, sin, shared_kv=kv_in)
            if r_1based == 1:
                core_kv_cache[c_idx] = kv_out
        else:
            # Per-loop KV with strict Monotone Token-Freeze on halted positions
            if r_1based == 1 or core_kv_cache[c_idx] is None:
                nxt, kv_out = block(cur, cos, sin, shared_kv=None)
                core_kv_cache[c_idx] = kv_out
            else:
                k_prev, v_prev = core_kv_cache[c_idx]  # type: ignore[misc]
                # Compute candidate KV for active positions, strictly preserving halted KV
                normed = block.attn_norm(cur)
                bsz, seq_len, _ = normed.shape
                k_new = block.attn.w_k(normed).view(bsz, seq_len, block.attn.num_kv_heads, block.attn.head_dim).transpose(1, 2)
                v_new = block.attn.w_v(normed).view(bsz, seq_len, block.attn.num_kv_heads, block.attn.head_dim).transpose(1, 2)
                from core0_lab.pack_forge.trunk_backbone import _apply_rope
                k_new = _apply_rope(block.attn.k_norm(k_new), cos.to(k_new.dtype), sin.to(k_new.dtype))
                k_frozen = torch.where(active_kv, k_new, k_prev)
                v_frozen = torch.where(active_kv, v_new, v_prev)
                nxt, _ = block(cur, cos, sin, shared_kv=(k_frozen, v_frozen))
                core_kv_cache[c_idx] = (k_frozen, v_frozen)
        cur = torch.where(active_h, nxt, cur)

    return torch.where(active_h, cur, state)


@torch.no_grad()
def run_trunk_with_anytime_controller(
    trunk: Core0LoopedTrunk,
    token_ids: torch.Tensor,
    controller: AnytimeHaltController,
    parser_states: Optional[torch.Tensor] = None,
) -> AnytimeRunResult:
    """Execute `Core0LoopedTrunk` with Monotone Token-Freeze + Anytime Halting.

    Final logits are computed ONCE via `_coda_to_logits` on the finalized
    frozen Core state `state`, matching `run_trunk_with_explicit_depths`
    bit-for-bit (`max_abs_diff == 0.0`) whenever `target_depths == halt_depths`!
    """
    bsz, seq_len = token_ids.shape
    device = token_ids.device
    if parser_states is None:
        parser_states = torch.zeros((bsz, seq_len), dtype=torch.int64, device=device)

    x = trunk.w_in(trunk.embed_tokens(token_ids))
    cos, sin = trunk.rope(seq_len, device=device, dtype=x.dtype)
    for block in trunk.prelude:
        x, _ = block(x, cos, sin, shared_kv=None)
    e_0 = x
    inj_e0 = trunk.w_inj(e_0)

    _, _, _, max_r = controller.config.effective_thresholds()
    core_kv_cache: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [
        None for _ in range(trunk.config.n_core)
    ]

    state = e_0
    halted = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
    halt_depths = torch.zeros((bsz, seq_len), dtype=torch.int64, device=device)

    rel_deltas: List[torch.Tensor] = []
    entropies: List[torch.Tensor] = []
    margins: List[torch.Tensor] = []
    loops_executed = 0

    for r in range(1, max_r + 1):
        loops_executed = r
        prev_state = state
        active_mask = ~halted
        state = _run_freeze_masked_core_step(
            trunk, state, e_0, inj_e0, cos, sin, active_mask, r, core_kv_cache
        )

        probe_logits = _coda_to_logits(trunk, state, cos, sin)
        decision = controller.decide_step(
            loop_idx_1based=r,
            h_curr=state,
            h_prev=prev_state,
            logits=probe_logits,
            parser_states=parser_states,
        )
        rel_deltas.append(decision.rel_delta)
        entropies.append(decision.entropy)
        margins.append(decision.top2_margin)

        newly_halted = (~halted) & decision.should_halt
        if r == max_r:
            newly_halted = ~halted
        halt_depths = torch.where(newly_halted, torch.full_like(halt_depths, r), halt_depths)
        halted = halted | newly_halted
        if bool(halted.all()):
            break

    # Final Coda readout on completely finalized frozen prefix states (exact Arm A/B parity!)
    final_logits = _coda_to_logits(trunk, state, cos, sin)
    total_iters = int(halt_depths.sum().item())
    dense_iters = bsz * seq_len * loops_executed
    return AnytimeRunResult(
        logits=final_logits,
        halt_depths=halt_depths,
        total_core_iters=total_iters,
        dense_core_iters=dense_iters,
        mean_r=float(total_iters) / float(max(1, bsz * seq_len)),
        rel_deltas=rel_deltas,
        entropies=entropies,
        margins=margins,
    )


@torch.no_grad()
def run_trunk_with_explicit_depths(
    trunk: Core0LoopedTrunk,
    token_ids: torch.Tensor,
    target_depths: torch.Tensor,
) -> AnytimeRunResult:
    """Execute `Core0LoopedTrunk` with explicit per-token halt depths `target_depths [B, S]`."""
    bsz, seq_len = token_ids.shape
    device = token_ids.device
    depths = target_depths.to(device=device, dtype=torch.int64)
    if depths.numel() == 0 or int(depths.min().item()) < 1:
        raise ValueError("All target_depths entries must be >= 1")
    max_r = int(depths.max().item())

    x = trunk.w_in(trunk.embed_tokens(token_ids))
    cos, sin = trunk.rope(seq_len, device=device, dtype=x.dtype)
    for block in trunk.prelude:
        x, _ = block(x, cos, sin, shared_kv=None)
    e_0 = x
    inj_e0 = trunk.w_inj(e_0)

    core_kv_cache: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [
        None for _ in range(trunk.config.n_core)
    ]
    state = e_0
    for r in range(1, max_r + 1):
        active_mask = depths >= r
        state = _run_freeze_masked_core_step(
            trunk, state, e_0, inj_e0, cos, sin, active_mask, r, core_kv_cache
        )

    logits = _coda_to_logits(trunk, state, cos, sin)
    total_iters = int(depths.sum().item())
    return AnytimeRunResult(
        logits=logits,
        halt_depths=depths,
        total_core_iters=total_iters,
        dense_core_iters=bsz * seq_len * max_r,
        mean_r=float(total_iters) / float(max(1, bsz * seq_len)),
    )


def sample_flop_matched_random_depths(
    reference_depths: torch.Tensor,
    *,
    seed: int = 1337,
) -> torch.Tensor:
    """Permute the exact multiset of `reference_depths` for identical logical Core FLOPs."""
    flat = reference_depths.reshape(-1)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    perm = torch.randperm(flat.numel(), generator=gen).to(flat.device)
    return flat[perm].view_as(reference_depths)


@torch.no_grad()
def run_flop_matched_ab_eval(
    trunk: Core0LoopedTrunk,
    token_ids: torch.Tensor,
    targets: torch.Tensor,
    controller: AnytimeHaltController,
    parser_states: Optional[torch.Tensor] = None,
    *,
    fixed_r: Optional[int] = None,
    seed: int = 1337,
) -> Dict[str, object]:
    """Run clean `0 / A / B` FLOP-matched evaluation on `L0-Proxy` or `tiny_test`."""
    arm_b = run_trunk_with_anytime_controller(trunk, token_ids, controller, parser_states)
    rand_depths = sample_flop_matched_random_depths(arm_b.halt_depths, seed=seed)
    arm_a = run_trunk_with_explicit_depths(trunk, token_ids, rand_depths)

    r_fixed = fixed_r if fixed_r is not None else max(1, int(round(arm_b.mean_r)))
    fixed_depths = torch.full_like(arm_b.halt_depths, r_fixed)
    arm_0 = run_trunk_with_explicit_depths(trunk, token_ids, fixed_depths)

    def _ce(logits: torch.Tensor) -> float:
        return float(
            F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(),
                targets.reshape(-1).to(torch.int64),
            ).item()
        )

    per_state_mean_r: Dict[str, float] = {}
    if parser_states is not None:
        for st in ParserState:
            mask = parser_states == int(st)
            if bool(mask.any()):
                per_state_mean_r[st.name] = float(arm_b.halt_depths[mask].float().mean().item())

    ce_0, ce_a, ce_b = _ce(arm_0.logits), _ce(arm_a.logits), _ce(arm_b.logits)
    return {
        "arm_0_fixed": {
            "r_fixed": r_fixed,
            "total_core_iters": arm_0.total_core_iters,
            "dense_core_iters": arm_0.dense_core_iters,
            "mean_r": arm_0.mean_r,
            "ce_loss": ce_0,
            "ppl": math.exp(min(ce_0, 50.0)),
        },
        "arm_a_random_matched": {
            "total_core_iters": arm_a.total_core_iters,
            "dense_core_iters": arm_a.dense_core_iters,
            "mean_r": arm_a.mean_r,
            "ce_loss": ce_a,
            "ppl": math.exp(min(ce_a, 50.0)),
        },
        "arm_b_anytime": {
            "total_core_iters": arm_b.total_core_iters,
            "dense_core_iters": arm_b.dense_core_iters,
            "mean_r": arm_b.mean_r,
            "ce_loss": ce_b,
            "ppl": math.exp(min(ce_b, 50.0)),
            "per_state_mean_r": per_state_mean_r,
        },
        "exact_flop_match_a_vs_b": arm_a.total_core_iters == arm_b.total_core_iters,
    }
