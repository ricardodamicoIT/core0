# SPDX-License-Identifier: Apache-2.0
"""Core 0 Stage C2: Freeze-Masked `R=1 -> K` Self-Speculative Decoding (`self_spec.py`).

Hardened against all dual-audit findings:
  - Enforces strict Monotone Token-Freeze on both states AND per-loop KVs
    (both `use_shared_kv=True` and `use_shared_kv=False`) and validates
    `halt_depths.min() >= 1`.
  - Self-speculative drafting preserves verified prefix tokens at `R=K` via
    `freeze_masked_core_forward` (matching real zero-extra-VRAM KV-cached
    inference where prefix Coda KVs come from `h_prefix^{(K)}`).
  - Exact subnormal-safe rejection sampling probability (`accept_p = 1.0` when
    `tp >= dp`, `0.0` when `tp <= 0.0`, else `tp / dp`).
  - Accurate bandwidth cost accounting counting EVERY `R=1` probe call
    (including `gamma == 0` probes) and skipping probes when `remaining <= 1`
    or `max_gamma == 0`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from core0_lab.pack_forge.trunk_backbone import Core0LoopedTrunk

from .anytime_loop import _coda_to_logits, _run_freeze_masked_core_step


def freeze_masked_core_forward(
    trunk: Core0LoopedTrunk,
    token_ids: torch.Tensor,
    halt_depths: torch.Tensor,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Run `Core0LoopedTrunk` enforcing the Monotone Token-Freeze Invariant."""
    if halt_depths.numel() == 0 or int(halt_depths.min().item()) < 1:
        raise ValueError("All halt_depths entries must be >= 1")
    max_r = int(halt_depths.max().item())

    _, seq_len = token_ids.shape
    x = trunk.w_in(trunk.embed_tokens(token_ids))
    cos, sin = trunk.rope(seq_len, device=x.device, dtype=x.dtype)
    for block in trunk.prelude:
        x, _ = block(x, cos, sin, shared_kv=None)
    e_0 = x
    inj_e0 = trunk.w_inj(e_0)

    core_kv_cache: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [
        None for _ in range(trunk.config.n_core)
    ]
    state = e_0
    states_per_loop: List[torch.Tensor] = []

    for r in range(1, max_r + 1):
        active = halt_depths >= r
        state = _run_freeze_masked_core_step(
            trunk, state, e_0, inj_e0, cos, sin, active, r, core_kv_cache
        )
        states_per_loop.append(state)

    logits = _coda_to_logits(trunk, state, cos, sin)
    return logits, states_per_loop


def speculative_verify_distribution(
    p_draft: torch.Tensor,
    p_target: torch.Tensor,
) -> torch.Tensor:
    """Analytical marginal output distribution of speculative rejection sampling."""
    q = p_draft.double()
    p = p_target.double()
    accepted_mass = torch.minimum(q, p)
    beta = accepted_mass.sum(dim=-1, keepdim=True)
    residual = torch.clamp(p - q, min=0.0)
    res_sum = residual.sum(dim=-1, keepdim=True)
    res_dist = torch.where(
        res_sum > 0.0, residual / res_sum.clamp(min=1e-300), torch.zeros_like(residual)
    )
    return accepted_mass + (1.0 - beta) * res_dist


def sample_residual(
    p_target: torch.Tensor,
    p_draft: torch.Tensor,
    generator: torch.Generator,
) -> int:
    """Sample from normalized `max(0, p_target - p_draft)`."""
    diff = torch.clamp(p_target.float() - p_draft.float(), min=0.0)
    total = float(diff.sum().item())
    if total <= 1e-12:
        probs = p_target.float()
    else:
        probs = diff / total
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


@dataclass
class SelfSpecConfig:
    target_loops: int = 4
    draft_loops: int = 1
    max_gamma: int = 4
    adaptive_margin_low: float = 0.5
    adaptive_margin_high: float = 2.5
    use_adaptive_gamma: bool = True
    temperature: float = 0.0
    seed: int = 42


@dataclass
class SelfSpecStats:
    tokens_generated: int
    verify_calls: int
    r1_calls: int
    total_drafted: int
    total_accepted: int
    acceptance_rate: float
    mean_tokens_per_verify: float
    theoretical_speedup_bw_model: float


class SelfSpeculativeDecoder:
    """Zero-extra-VRAM `R=1 -> R=K` self-speculative decoder for `Core0LoopedTrunk`."""

    def __init__(self, trunk: Core0LoopedTrunk, config: Optional[SelfSpecConfig] = None) -> None:
        self.trunk = trunk
        self.config = config or SelfSpecConfig()
        if self.config.target_loops < self.config.draft_loops:
            raise ValueError("target_loops must be >= draft_loops")
        if self.config.draft_loops < 1:
            raise ValueError("draft_loops must be >= 1")

    @staticmethod
    def _validate_prompt(prompt_ids: torch.Tensor) -> None:
        if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1 or prompt_ids.shape[1] < 1:
            raise ValueError(
                f"prompt_ids must have shape [1, S >= 1], got {tuple(prompt_ids.shape)}"
            )

    def _choose_gamma(self, draft_logits_1d: torch.Tensor, remaining: int) -> int:
        max_g = min(self.config.max_gamma, max(0, remaining - 1))
        if max_g == 0:
            return 0
        if not self.config.use_adaptive_gamma:
            return max_g
        top2 = torch.topk(draft_logits_1d.float(), k=min(2, draft_logits_1d.numel())).values
        margin = float((top2[0] - top2[1]).item()) if top2.numel() == 2 else 10.0
        if margin < self.config.adaptive_margin_low:
            return 0
        if margin >= self.config.adaptive_margin_high:
            return max_g
        frac = (margin - self.config.adaptive_margin_low) / max(
            1e-6, self.config.adaptive_margin_high - self.config.adaptive_margin_low
        )
        return max(1, int(round(frac * max_g)))

    @staticmethod
    def _logits_to_probs(logits_1d: torch.Tensor, temperature: float) -> torch.Tensor:
        return F.softmax(logits_1d.float() / float(temperature), dim=-1)

    @torch.no_grad()
    def _draft_logits_with_verified_prefix(
        self, cur_seq: torch.Tensor, verified_prefix_len: int
    ) -> torch.Tensor:
        """Evaluate draft token logits with verified prefix frozen at `R=K` and tail at `R=draft_loops`.

        Matches zero-extra-VRAM KV-cached inference where committed prefix KV/Coda
        states remain at `R=target_loops` while newly drafted tokens run `R=draft_loops`.
        """
        seq_len = int(cur_seq.shape[1])
        depths = torch.full((1, seq_len), self.config.draft_loops, dtype=torch.int64, device=cur_seq.device)
        if verified_prefix_len > 1:
            # Verified positions [0..verified_prefix_len-2] are already at R=K;
            # the active prediction position [verified_prefix_len-1..] runs at draft_loops!
            depths[:, : verified_prefix_len - 1] = self.config.target_loops
        logits, _ = freeze_masked_core_forward(self.trunk, cur_seq, depths)
        return logits[0, -1]

    @torch.no_grad()
    def generate_standard(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Reference sequential `R=K` generation (ground truth for exact parity)."""
        self._validate_prompt(prompt_ids)
        temp = self.config.temperature if temperature is None else temperature
        greedy = temp < 1e-5
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.config.seed if seed is None else seed)

        seq = prompt_ids.clone()
        for _ in range(max_new_tokens):
            logits = self.trunk.forward_logits(seq, num_loops=self.config.target_loops, grad_ckpt=False)
            last = logits[0, -1]
            if greedy:
                nxt = int(torch.argmax(last).item())
            else:
                probs = self._logits_to_probs(last, temp).cpu()
                nxt = int(torch.multinomial(probs, num_samples=1, generator=gen).item())
            seq = torch.cat([seq, torch.tensor([[nxt]], dtype=seq.dtype, device=seq.device)], dim=1)
        return seq

    @torch.no_grad()
    def generate_self_spec(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> Tuple[torch.Tensor, SelfSpecStats]:
        """Generate `max_new_tokens` via `R=1` burst draft + parallel `R=K` verify."""
        self._validate_prompt(prompt_ids)
        temp = self.config.temperature if temperature is None else temperature
        greedy = temp < 1e-5
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.config.seed if seed is None else seed)

        seq = prompt_ids.clone()
        prompt_len = int(seq.shape[1])
        generated = 0
        verify_calls = 0
        r1_calls = 0
        total_drafted = 0
        total_accepted = 0

        while generated < max_new_tokens:
            remaining = max_new_tokens - generated
            verified_len = int(seq.shape[1])

            # Skip unnecessary R=1 probe if remaining <= 1 or max_gamma == 0
            if remaining <= 1 or self.config.max_gamma <= 0:
                t_logits = self.trunk.forward_logits(seq, num_loops=self.config.target_loops, grad_ckpt=False)
                verify_calls += 1
                last = t_logits[0, -1]
                if greedy:
                    nxt = int(torch.argmax(last).item())
                else:
                    probs = self._logits_to_probs(last, temp).cpu()
                    nxt = int(torch.multinomial(probs, num_samples=1, generator=gen).item())
                seq = torch.cat([seq, torch.tensor([[nxt]], dtype=seq.dtype, device=seq.device)], dim=1)
                generated += 1
                continue

            # Step 1: R=1 probe (with verified prefix frozen at R=K)
            first_draft_logits = self._draft_logits_with_verified_prefix(seq, verified_len)
            r1_calls += 1
            gamma = self._choose_gamma(first_draft_logits, remaining)

            if gamma == 0:
                t_logits = self.trunk.forward_logits(seq, num_loops=self.config.target_loops, grad_ckpt=False)
                verify_calls += 1
                last = t_logits[0, -1]
                if greedy:
                    nxt = int(torch.argmax(last).item())
                else:
                    probs = self._logits_to_probs(last, temp).cpu()
                    nxt = int(torch.multinomial(probs, num_samples=1, generator=gen).item())
                seq = torch.cat([seq, torch.tensor([[nxt]], dtype=seq.dtype, device=seq.device)], dim=1)
                generated += 1
                continue

            # Step 2: Draft `gamma` tokens at draft_loops (reusing first_draft_logits for d_i == 0)
            draft_tokens: List[int] = []
            draft_probs_list: List[torch.Tensor] = []
            cur_seq = seq
            cur_logits = first_draft_logits

            for d_i in range(gamma):
                if greedy:
                    dtok = int(torch.argmax(cur_logits).item())
                    draft_probs_list.append(F.softmax(cur_logits.float(), dim=-1))
                else:
                    dp = self._logits_to_probs(cur_logits, temp).cpu()
                    dtok = int(torch.multinomial(dp, num_samples=1, generator=gen).item())
                    draft_probs_list.append(dp)
                draft_tokens.append(dtok)
                cur_seq = torch.cat(
                    [cur_seq, torch.tensor([[dtok]], dtype=seq.dtype, device=seq.device)], dim=1
                )
                if d_i + 1 < gamma:
                    cur_logits = self._draft_logits_with_verified_prefix(cur_seq, verified_len)
                    r1_calls += 1

            total_drafted += gamma

            # Step 3: Verify ALL `gamma + 1` positions in ONE parallel R=K pass!
            verify_logits = self.trunk.forward_logits(
                cur_seq, num_loops=self.config.target_loops, grad_ckpt=False
            )
            verify_calls += 1
            base_pos = verified_len - 1

            accepted_tokens: List[int] = []
            rejected = False
            for i in range(gamma):
                target_logits_i = verify_logits[0, base_pos + i]
                dtok = draft_tokens[i]
                if greedy:
                    ttok = int(torch.argmax(target_logits_i).item())
                    if ttok == dtok:
                        accepted_tokens.append(dtok)
                        total_accepted += 1
                    else:
                        accepted_tokens.append(ttok)
                        rejected = True
                        break
                else:
                    tp = self._logits_to_probs(target_logits_i, temp).cpu()
                    dp = draft_probs_list[i]
                    tp_v = float(tp[dtok].item())
                    dp_v = float(dp[dtok].item())
                    # Exact subnormal-safe acceptance probability
                    if tp_v >= dp_v:
                        accept_p = 1.0
                    elif tp_v <= 0.0:
                        accept_p = 0.0
                    else:
                        accept_p = tp_v / dp_v
                    u = float(torch.rand((), generator=gen).item())
                    if u < accept_p:
                        accepted_tokens.append(dtok)
                        total_accepted += 1
                    else:
                        corr = sample_residual(tp, dp, gen)
                        accepted_tokens.append(corr)
                        rejected = True
                        break

            if not rejected and (generated + len(accepted_tokens) < max_new_tokens):
                bonus_logits = verify_logits[0, base_pos + gamma]
                if greedy:
                    btok = int(torch.argmax(bonus_logits).item())
                else:
                    bp = self._logits_to_probs(bonus_logits, temp).cpu()
                    btok = int(torch.multinomial(bp, num_samples=1, generator=gen).item())
                accepted_tokens.append(btok)

            take = accepted_tokens[: max_new_tokens - generated]
            seq = torch.cat(
                [seq, torch.tensor([take], dtype=seq.dtype, device=seq.device)], dim=1
            )
            generated += len(take)

        assert int(seq.shape[1]) == prompt_len + max_new_tokens
        acc_rate = float(total_accepted) / float(max(1, total_drafted))
        mean_tok_per_verify = float(generated) / float(max(1, verify_calls))

        # Exact memory-bandwidth cost model accounting for ALL r1_calls (incl. gamma==0 probes)
        n_pre = self.trunk.config.n_prelude
        n_core = self.trunk.config.n_core
        n_coda = self.trunk.config.n_coda
        cost_r1 = float(n_pre + n_core * self.config.draft_loops + n_coda)
        cost_rk = float(n_pre + n_core * self.config.target_loops + n_coda)
        total_spec_cost = float(r1_calls) * cost_r1 + float(verify_calls) * 1.10 * cost_rk
        total_serial_cost = float(generated) * cost_rk
        theoretical_speedup = total_serial_cost / max(1e-6, total_spec_cost)

        stats = SelfSpecStats(
            tokens_generated=generated,
            verify_calls=verify_calls,
            r1_calls=r1_calls,
            total_drafted=total_drafted,
            total_accepted=total_accepted,
            acceptance_rate=acc_rate,
            mean_tokens_per_verify=mean_tok_per_verify,
            theoretical_speedup_bw_model=theoretical_speedup,
        )
        return seq, stats
