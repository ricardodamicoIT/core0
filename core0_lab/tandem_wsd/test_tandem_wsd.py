# SPDX-License-Identifier: Apache-2.0
"""Comprehensive 100% CPU-Only Unit Tests for Core0 Carbon v3.1 Tandem WSD & Gate E3-v3.

Verifies every single Carbon v3.1 invariant on CPU (zero GPU touch!):
  1. P0-2: Fresh Tier-2 E_pack=0 + Orthogonal w_up_engram -> exact 0.0 step-0 output
           & non-zero step-1 Engram grad (zero 0x0 deadlock) + Arm F1 Layer-2 INT4 parity.
  2. P0-3: Input-bus backward ramp beta(s) (bit-exact BF16 forward, exact beta-scaled
           trunk dgrad), 500-step LR warmup Step-1 operator-norm bound, active-only sidecar
           stepping & bit-exact 0-token expert weight/m_t/v_t freeze.
  3. P0-4 & P1-2: Intra-step stratified 50/50 micro-batching, 20% Universal Core
           control-token KL invariance anchor, and turn-scoped 15% e_pack -> e_null mask.
  4. P0-5 & P0-6: Phase-staggered 2x 4E top-1 Ephemeral sidecar resets (180-deg out of
           phase, zero trunk shock post-reset) + hard Stranger-Domain quarantine.
  5. P0-7: Causal User-Turn K=8 Spherical EMA CAST Router (future/assistant token
           perturbation invariance, zero h0 grad, null-slack abstinence) + real 2-rank
           CPU Gloo DDP + ZeRO-1 zero-deadlock static dispatch.
  6. P0-8 & P1-3: WSD 1-sqrt BF16 decay + tail Q4 QAT LR guard (eta <= 0.15 eta_max),
           250-step linear mixture ramp, decoupled grad-norm clipping, & cloud beta scaling.
  7. P0-9: Bit-exact <bos> & system-header framing delta zeroing across all 4 sockets.
  8. P1-1: Zero-preserving BusRMSClamp (tau_core=0.50, tau_coda=0.65), turn-coherent
           [0.30, 1.15] gate jitter, & Ephemeral Core-only/Coda-only profile dropout.
  9. Zero-Loss SIGTERM Atomic Checkpoint -> bit-exact step-for-step resume parity!
 10. End-to-end Gate E3-v3 3-arm --cpu-dry-run PASS!
"""

from __future__ import annotations

import os
import shutil
import signal
import socket
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from core0_lab.fusion_primitives.bus_tokens import (
    CONTROL_BLOCK_START,
    TOK_BOS,
    TOK_IM_END,
    TOK_IM_START,
    TOK_SYSTEM,
    TOK_TOOL_CALL_OPEN,
)
from core0_lab.pack_forge.rezero_moe_sidecar import Core0BusABI, DualHookMoESidecar, SidecarConfig
from core0_lab.pack_forge.trunk_backbone import Core0LoopedTrunk, TrunkConfig
from core0_lab.tandem_wsd.bus_v31 import (
    DEFAULT_EPHEMERAL_DOMAINS,
    BusV31Config,
    BusV31SidecarWrapper,
    CausalTurnCastRouter,
    StaggeredEphemeralScheduler,
    StaticMultiPackBusDispatcher,
    assert_domain_not_quarantined,
    build_bos_and_system_header_mask,
    bus_rms_clamp,
    create_arm_f1_tier1_engram,
    create_arm_f1_trunk_config,
    create_arm_f3_tier1_engram,
    create_arm_f3_trunk_config,
    create_fresh_tier2_engram,
    create_staggered_ephemeral_sidecars,
    forward_trunk_with_cast_bus,
    input_bus_backward_ramp,
    sample_ephemeral_profile_mask,
    sample_turn_coherent_jitter,
)
from core0_lab.tandem_wsd.run_gate_e3_v3 import GateE3ScalePreset, run_gate_e3_v3
from core0_lab.tandem_wsd.wsd_trainer import (
    MixtureRampScheduler,
    StratifiedMicroBatchPlanner,
    TandemWSDConfig,
    TandemWSDTrainer,
    WSDScheduleConfig,
    WSDScheduler,
    assert_qat_lr_safe,
    build_decay_param_groups,
    build_wsd_optimizer,
    compute_control_token_kl_anchor,
    decoupled_clip_grad_norms,
    rescale_adam_betas_for_batch_scale,
    sample_turn_scoped_e_null_mask,
    step_sidecar_adamw_skip_idle_experts,
)


def _tiny_abi() -> Core0BusABI:
    return Core0BusABI(hidden_size=64, vocab_size=256, engram_dim=160)


def _make_tiny_sidecar_wrapper(
    *,
    num_experts: int = 4,
    top_k: int = 2,
    d_ff: int = 32,
    prepopulated_engram: bool = False,
    warmup_active_steps: int = 500,
    is_ephemeral: bool = False,
    name: str = "test_sc",
) -> BusV31SidecarWrapper:
    sc_cfg = SidecarConfig(
        abi=_tiny_abi(),
        num_experts=num_experts,
        top_k=top_k,
        d_ff=d_ff,
    )
    bus_cfg = BusV31Config(
        prepopulated_engram=prepopulated_engram,
        warmup_active_steps=warmup_active_steps,
        is_ephemeral=is_ephemeral,
    )
    return BusV31SidecarWrapper(DualHookMoESidecar(sc_cfg), bus_cfg, name=name)


# ---------------------------------------------------------------------------
# Test 1: P0-2 Fresh Tier-2 E_pack=0 + Orthogonal w_up_engram & Arm F1 Parity
# ---------------------------------------------------------------------------


def test_p0_2_engram_init_and_arm_f1_parity() -> None:
    torch.manual_seed(101)
    # 1a. Verify H >= e_dim exact sigma = 1/sqrt(H) orthogonal RMS & exact 0 step-0 output
    abi_large = Core0BusABI(hidden_size=256, vocab_size=256, engram_dim=160)
    sc_cfg = SidecarConfig(abi=abi_large, num_experts=4, top_k=1, d_ff=32)
    wrap_fresh = BusV31SidecarWrapper(
        DualHookMoESidecar(sc_cfg), BusV31Config(prepopulated_engram=False)
    )
    w_eng = wrap_fresh.sidecar.sockets["core_l2"].w_up_engram
    rms = float(w_eng.pow(2).mean().sqrt().item())
    expected_rms = 1.0 / (256.0**0.5)
    assert abs(rms - expected_rms) < 1e-5, f"Expected Orthogonal RMS {expected_rms}, got {rms}"

    # Prepopulated Engram must keep w_up_engram == 0
    wrap_pre = BusV31SidecarWrapper(
        DualHookMoESidecar(sc_cfg), BusV31Config(prepopulated_engram=True)
    )
    assert float(wrap_pre.sidecar.sockets["core_l2"].w_up_engram.abs().max().item()) == 0.0

    # 1b. Fresh Tier-2 Engram E_pack=0 -> exact 0 step-0 delta AND non-zero step-1 Engram update!
    engram_t2 = create_fresh_tier2_engram(
        vocab_size=256, num_heads=4, head_dim=8, rows_per_head=64, bloom_counters=256, bloom_threshold=3
    )
    # Repeat identical sequence 3 times so Bloom count hits 3 cleanly on step 0
    toks = torch.tensor([[10, 20, 30, 10, 20, 30, 10, 20, 30]], dtype=torch.int64)
    e_pack = engram_t2(toks, update_bloom=True, kb_ref_active=False)
    assert float(e_pack.abs().max().item()) == 0.0, "Fresh Tier-2 E_pack must be exact 0.0 on step 0"

    h = torch.randn(1, toks.shape[1], 256, requires_grad=True)
    delta, _ = wrap_fresh.compute_socket_delta("core_l2", h, e_pack=e_pack)
    assert float(delta.abs().max().item()) == 0.0, "Step-0 output delta must be exact 0.0"

    # Backward must deliver NON-ZERO gradients into Tier-2 Engram even when E_pack == 0!
    loss = (delta * torch.randn_like(delta)).sum()
    loss.backward()
    upd = engram_t2.step_ema_rmsprop(lr=1e-2)
    assert upd["unigram"] > 0, "Expected non-zero unigram Engram update on step 1"
    assert any(v > 0 for k, v in upd.items() if k != "unigram"), "Expected non-zero n-gram update on step 1"
    assert bool((engram_t2.unigram.weight_i8 != 0).any()), "Unigram INT8 master remained dead (0x0 saddle!)"
    assert bool((engram_t2._ng_weight_i8 != 0).any()), "N-gram INT8 master remained dead (0x0 saddle!)"

    # 1c. Locked Arm F1 Tier-1 Engram: Post-Prelude Layer 2 + 5-Head Context Gate + 1x32d No-Bloom
    tcfg = create_arm_f1_trunk_config("tiny_test", grad_ckpt=False)
    assert tcfg.tier1_engram_layer == 2 and tcfg.use_tier1_context_gate and tcfg.tier1_engram_num_subheads == 5
    trunk = Core0LoopedTrunk(tcfg)
    t1 = create_arm_f1_tier1_engram(vocab_size=256, rows_per_head=64)
    e1 = t1(toks)
    assert float(e1.abs().max().item()) == 0.0
    u_out, _ = trunk.forward_hidden(toks, num_loops=2, e_tier1=e1)
    u_out.pow(2).mean().backward()
    t1.step_ema_rmsprop(lr=2e-2)
    assert bool((t1._ng_weight_i8 != 0).any()), "Arm F1 Tier-1 failed to update on step 1"
    parity_ok, max_err = t1.verify_int4_export_parity(toks)
    assert parity_ok and max_err <= 1e-6, f"Arm F1 INT4 export parity failed: {max_err}"
    print("[PASS] test_p0_2_engram_init_and_arm_f1_parity")


# ---------------------------------------------------------------------------
# Test 2: P0-3 Beta(s) Ramp, Step-1 Norm Bound & 0-Token Expert Freeze
# ---------------------------------------------------------------------------


def test_p0_3_beta_ramp_norm_bound_and_idle_expert_freeze() -> None:
    torch.manual_seed(202)
    # 2a. Bit-exact forward identity even in BF16 & exact beta-scaled trunk dgrad
    h_bf16 = torch.randn(2, 8, 64, dtype=torch.bfloat16, requires_grad=True)
    for beta in (0.0, 0.25, 0.5, 1.0):
        out = input_bus_backward_ramp(h_bf16, beta)
        assert torch.equal(out, h_bf16), f"Forward distortion at beta={beta} in BF16!"

    # Verify trunk dgrad scaling vs sidecar param grad invariance
    wrap = _make_tiny_sidecar_wrapper(warmup_active_steps=500)
    with torch.no_grad():
        for sock in wrap.abi.all_sockets:
            wrap.sidecar.sockets[sock].w_down.normal_(0.0, 0.05)

    h_base = torch.randn(2, 6, 64)
    g_out = torch.randn_like(h_base)

    def grad_at_active_step(s: int):
        wrap.set_active_steps(s)
        wrap.zero_grad(set_to_none=True)
        h_fixed = h_base.detach().clone().requires_grad_(True)
        # Carbon P1-1 check: apply_rms_clamp=True must ALSO deliver exact 0 trunk dgrad at beta=0!
        d, _ = wrap.compute_socket_delta("core_l2", h_fixed, apply_rms_clamp=True)
        (d * g_out).sum().backward()
        hg = torch.zeros_like(h_fixed) if h_fixed.grad is None else h_fixed.grad.clone()
        return hg, wrap.sidecar.sockets["core_l2"].w_down.grad.clone()

    h_g0, w_g0 = grad_at_active_step(0)
    h_g250, w_g250 = grad_at_active_step(250)
    h_g500, w_g500 = grad_at_active_step(500)
    assert float(h_g0.abs().max().item()) == 0.0, "beta(0)=0 must give exact 0 trunk dgrad!"
    assert torch.allclose(h_g250, 0.5 * h_g500, atol=1e-5), "beta(250)=0.5 must halve trunk dgrad!"
    assert torch.allclose(w_g0, w_g500, atol=1e-5), "Sidecar param grad must be 100% exact at beta=0!"

    # 2b. Step-1 AdamW operator norm bound under 500-step linear warmup vs un-warmed plateau
    wrap_warm = _make_tiny_sidecar_wrapper(warmup_active_steps=500)
    wrap_cold = _make_tiny_sidecar_wrapper(warmup_active_steps=1)
    wrap_cold.load_state_dict(wrap_warm.state_dict())
    base_lr = 9e-4
    opt_warm = torch.optim.AdamW(wrap_warm.parameters(), lr=base_lr, betas=(0.9, 0.95))
    opt_cold = torch.optim.AdamW(wrap_cold.parameters(), lr=base_lr, betas=(0.9, 0.95))

    h_in = torch.randn(2, 8, 64)
    g_t = torch.randn_like(h_in)
    for w_mod, opt in ((wrap_warm, opt_warm), (wrap_cold, opt_cold)):
        w_mod.reset_step_token_tracking()
        d, _ = w_mod.compute_socket_delta("core_l2", h_in, apply_rms_clamp=False)
        (d * g_t).sum().backward()
        step_sidecar_adamw_skip_idle_experts(w_mod, opt, base_sidecar_lr=base_lr)

    op_warm = float(torch.linalg.matrix_norm(wrap_warm.sidecar.sockets["core_l2"].w_down[0], ord=2).item())
    op_cold = float(torch.linalg.matrix_norm(wrap_cold.sidecar.sockets["core_l2"].w_down[0], ord=2).item())
    assert op_cold > 0.0 and op_warm <= op_cold / 400.0, (
        f"Expected ~500x smaller Step-1 op-norm: warm={op_warm:.6f}, cold={op_cold:.6f}"
    )

    # 2c. 0-token expert weight & m_t/v_t bit-exact freeze + inactive sidecar skip
    wrap_e = _make_tiny_sidecar_wrapper(num_experts=4, top_k=1, warmup_active_steps=10)
    opt_e = torch.optim.AdamW(wrap_e.parameters(), lr=1e-2, betas=(0.9, 0.95), weight_decay=0.1)
    # Step 1: seed AdamW state across all experts via normal bias
    layer = wrap_e.sidecar.sockets["core_l2"]
    with torch.no_grad():
        layer.w_down.normal_(0.0, 0.1)
    h_big = torch.randn(4, 16, 64)
    wrap_e.reset_step_token_tracking()
    d1, _ = wrap_e.compute_socket_delta("core_l2", h_big)
    d1.pow(2).sum().backward()
    step_sidecar_adamw_skip_idle_experts(wrap_e, opt_e, base_sidecar_lr=1e-2)

    # Step 2: Force expert 3 to receive strictly 0 tokens via large negative router bias
    with torch.no_grad():
        layer.expert_bias.copy_(torch.tensor([5.0, 5.0, 5.0, -100.0]))
    w_e3_before = layer.w_gate[3].detach().clone()
    m_e3_before = opt_e.state[layer.w_gate]["exp_avg"][3].detach().clone()
    v_e3_before = opt_e.state[layer.w_gate]["exp_avg_sq"][3].detach().clone()

    opt_e.zero_grad(set_to_none=True)
    wrap_e.reset_step_token_tracking()
    d2, _ = wrap_e.compute_socket_delta("core_l2", h_big)
    d2.pow(2).sum().backward()
    info = step_sidecar_adamw_skip_idle_experts(wrap_e, opt_e, base_sidecar_lr=1e-2)
    assert info["stepped"] is True and info["idle_experts"] >= 1
    assert torch.equal(layer.w_gate[3], w_e3_before), "0-token expert suffered weight decay!"
    assert torch.equal(opt_e.state[layer.w_gate]["exp_avg"][3], m_e3_before), "0-token expert m_t drifted!"
    assert torch.equal(opt_e.state[layer.w_gate]["exp_avg_sq"][3], v_e3_before), "0-token expert v_t drifted!"

    # Inactive sidecar (0 tokens) must NOT step or increment active_steps
    prev_steps = int(wrap_e.active_steps.item())
    info_idle = step_sidecar_adamw_skip_idle_experts(wrap_e, opt_e, base_sidecar_lr=1e-2)
    assert info_idle["stepped"] is False and int(wrap_e.active_steps.item()) == prev_steps
    print("[PASS] test_p0_3_beta_ramp_norm_bound_and_idle_expert_freeze")


# ---------------------------------------------------------------------------
# Test 3: P0-4 Stratified 50/50 + Control-Token KL Anchor + P1-2 e_null Mask
# ---------------------------------------------------------------------------


def test_p0_4_stratified_50_50_ctrl_kl_and_e_null() -> None:
    torch.manual_seed(303)
    planner = StratifiedMicroBatchPlanner(
        grad_accum_steps=8,
        starter_pillar_to_sidecar={"prose": "prose", "programming": "programming", "stem": "stem"},
        ephemeral_sidecar_names=("ephemeral_a", "ephemeral_b"),
        universal_sidecar_attach_prob=0.20,
        e_null_override_prob=0.15,
    )
    mix = {"prose": 0.27, "programming": 0.23, "stem": 0.18, "ephemeral": 0.10, "universal_core": 0.22}
    gen = torch.Generator().manual_seed(42)

    univ_kl_count = 0
    # Verify Carbon P0-5 marginal preservation (Universal Core stays ~22%, NOT starved to 13.7%!)
    univ_total = 0
    total_mb = 0
    for step in range(1, 301):
        plans = planner.plan_step(mix, step=step, sidecars_enabled=True, generator=gen)
        n_st = sum(1 for p in plans if p.mode == "standalone")
        n_sc = sum(1 for p in plans if p.mode != "standalone")
        assert n_st == 4 and n_sc == 4, f"Step {step} violated 50/50 stratification: {n_st}/{n_sc}"
        univ_kl_count += sum(1 for p in plans if p.apply_ctrl_kl_anchor)
        univ_total += sum(1 for p in plans if p.is_universal_core)
        total_mb += len(plans)
    assert univ_kl_count > 0, "Expected Universal Core sidecar-attached KL anchor micro-batches!"
    univ_frac = univ_total / float(total_mb)
    assert 0.18 <= univ_frac <= 0.26, f"Universal Core marginal starved: {univ_frac:.4f} vs 0.22!"

    # Verify Carbon P0-4 (K+1)-partition KL catches non-top-K domain-token hijacking!
    u_st = torch.randn(2, 16, 32)
    u_sc = u_st.clone().requires_grad_(True)
    embed_w = torch.randn(256, 32) * 0.05
    tgts = torch.randint(0, 100, (2, 16))
    tgts[0, 3] = 230
    tgts[1, 7] = 240
    kl_zero, n_ctrl = compute_control_token_kl_anchor(
        u_sc, u_st, embed_w, tgts, ctrl_token_start=224, ctrl_token_end=255, top_k=16
    )
    assert n_ctrl == 2 and abs(float(kl_zero.item())) < 1e-5

    # Construct a hijack where sidecar pushes a NON-top-16 token strongly upward!
    with torch.no_grad():
        logits_st_probe = torch.nn.functional.linear(u_st[0, 3].float(), embed_w.float())
        non_top_idx = int(torch.argmin(logits_st_probe).item())
        hijack_dir = embed_w[non_top_idx] / (embed_w[non_top_idx].norm() + 1e-6)
    u_sc_hijack = u_st.clone()
    u_sc_hijack[0, 3] = u_sc_hijack[0, 3] + 50.0 * hijack_dir
    u_sc_hijack = u_sc_hijack.detach().requires_grad_(True)
    kl_hijack, n_ctrl2 = compute_control_token_kl_anchor(
        u_sc_hijack, u_st, embed_w, tgts, ctrl_token_start=224, ctrl_token_end=255, top_k=16
    )
    assert n_ctrl2 == 2 and float(kl_hijack.item()) > 0.01, (
        f"(K+1) KL failed to catch non-top-K hijack: {kl_hijack.item()}"
    )
    kl_hijack.backward()
    assert float(u_sc_hijack.grad[0, 0].abs().max().item()) == 0.0
    assert float(u_sc_hijack.grad[0, 3].abs().max().item()) > 0.0

    # Verify P1-2 turn-scoped 15% e_pack -> e_null mask is constant within each turn
    tids = torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2], [0, 0, 1, 1, 1, 2, 2, 2]])
    m_all = []
    for _ in range(200):
        m = sample_turn_scoped_e_null_mask(tids, prob=0.15, training=True, generator=gen)
        for b in range(2):
            for t in (0, 1, 2):
                vals = m[b][tids[b] == t]
                assert bool((vals == vals[0]).all()), "e_null mask must be strictly turn-coherent!"
        m_all.append(m.float().mean().item())
    mean_rate = float(np.mean(m_all))
    assert 0.10 <= mean_rate <= 0.22, f"Expected ~15% e_null rate, got {mean_rate:.3f}"
    print("[PASS] test_p0_4_stratified_50_50_ctrl_kl_and_e_null")


# ---------------------------------------------------------------------------
# Test 4: P0-5 & P0-6 Staggered 4E top-1 Ephemeral Reset + Quarantine
# ---------------------------------------------------------------------------


def test_p0_5_staggered_ephemeral_and_p0_6_quarantine() -> None:
    torch.manual_seed(404)
    # 1a. Verify Core0-500M 4E top-1 param count (~58.14M-58.65M with 20-head ctx gate)
    eph_a_500m, eph_b_500m = create_staggered_ephemeral_sidecars(
        Core0BusABI.core0_500m(), d_ff=512
    )
    p_cnt = eph_a_500m.parameter_summary()["total_params"]
    assert 58_000_000 <= p_cnt <= 59_000_000, f"Unexpected Core0-500M 4E top-1 params: {p_cnt}"
    del eph_a_500m, eph_b_500m

    # Verify quarantine blocks bio_med & hardware_rtl_verilog
    for bad in ("bio_med", "Bio/Med", "hardware_rtl_verilog", "Hardware/RTL-Verilog"):
        try:
            assert_domain_not_quarantined(bad)
            raise AssertionError(f"Quarantine failed to reject {bad}")
        except ValueError:
            pass

    # Verify 180-deg staggered resets + zero trunk shock on post-reset step!
    eph_a, eph_b = create_staggered_ephemeral_sidecars(_tiny_abi(), d_ff=32, warmup_active_steps=10)
    eng_a = create_fresh_tier2_engram(vocab_size=256, rows_per_head=32, bloom_counters=128)
    eng_b = create_fresh_tier2_engram(vocab_size=256, rows_per_head=32, bloom_counters=128)
    opt_a = torch.optim.AdamW(eph_a.parameters(), lr=1e-3, betas=(0.9, 0.95))
    opt_b = torch.optim.AdamW(eph_b.parameters(), lr=1e-3, betas=(0.9, 0.95))
    sched = StaggeredEphemeralScheduler(
        [eph_a, eph_b], domain_pool=DEFAULT_EPHEMERAL_DOMAINS, lifecycle_tokens=1000
    )

    # Simulate trained state on Eph-A before its staggered reset at +500 tokens
    with torch.no_grad():
        eph_a.sidecar.sockets["core_l2"].w_down.fill_(0.05)
        eph_a.set_active_steps(25)
        eng_a.unigram.weight_i8.fill_(10)
    h = torch.randn(1, 4, 64, requires_grad=True)
    d, _ = eph_a.compute_socket_delta("core_l2", h)
    d.pow(2).sum().backward()
    opt_a.step()
    assert len(opt_a.state) > 0

    # Advance +500 tokens -> ONLY Slot 0 (eph_a) resets; Slot 1 (eph_b) does NOT!
    ev1 = sched.advance_global_tokens(500, slot_optimizers=[opt_a, opt_b], slot_engrams=[eng_a, eng_b])
    assert len(ev1) == 1 and ev1[0][0] == 0, f"Expected staggered Slot 0 reset only, got {ev1}"
    assert int(eph_a.active_steps.item()) == 0 and eph_a.current_beta() == 0.0
    assert len(opt_a.state) == 0, "Optimizer state must be cleared on ephemeral reset!"
    assert float(eph_a.sidecar.sockets["core_l2"].w_down.abs().max().item()) == 0.0
    assert int(eng_a.unigram.weight_i8.abs().max().item()) == 0

    # Verify ZERO trunk gradient shock right after reset!
    h_post = torch.randn(1, 4, 64, requires_grad=True)
    d_post, _ = eph_a.compute_socket_delta("core_l2", h_post)
    assert float(d_post.abs().max().item()) == 0.0
    (d_post * torch.randn_like(d_post)).sum().backward()
    assert h_post.grad is None or float(h_post.grad.abs().max().item()) == 0.0

    # Advance another +500 tokens -> ONLY Slot 1 (eph_b) resets!
    ev2 = sched.advance_global_tokens(500, slot_optimizers=[opt_a, opt_b], slot_engrams=[eng_a, eng_b])
    assert len(ev2) == 1 and ev2[0][0] == 1, f"Expected staggered Slot 1 reset only, got {ev2}"
    print("[PASS] test_p0_5_staggered_ephemeral_and_p0_6_quarantine")


# ---------------------------------------------------------------------------
# Test 5: P0-7 Causal CAST Router + 2-Rank CPU Gloo DDP & ZeRO-1 Dispatch
# ---------------------------------------------------------------------------


def _ddp_worker_p0_7(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(777)
        p0 = _make_tiny_sidecar_wrapper(num_experts=4, top_k=1, d_ff=16, name="p0")
        p1 = _make_tiny_sidecar_wrapper(num_experts=4, top_k=1, d_ff=16, name="p1")
        with torch.no_grad():
            for w in (p0, p1):
                w.set_active_steps(500)
                for s in w.abi.all_sockets:
                    w.sidecar.sockets[s].w_down.normal_(0.0, 0.02)

        disp = StaticMultiPackBusDispatcher([p0, p1])
        ddp_disp = DDP(disp)
        opt = build_wsd_optimizer(
            build_decay_param_groups(list(ddp_disp.parameters()), 0.01),
            lr=1e-3,
            betas=(0.9, 0.95),
            use_zero1=True,
        )

        # Asymmetric routing across ranks:
        #   Rank 0 -> 100% Pack 0 (0 tokens to Pack 1!)
        #   Rank 1 -> 100% Pack 1 (0 tokens to Pack 0!)
        h = torch.randn(2, 6, 64, requires_grad=True)
        weights = torch.zeros(2, 6, 2)
        weights[:, :, rank] = 1.0

        opt.zero_grad(set_to_none=True)
        out = h
        for sock in ("core_l2", "core_l3", "core_l4", "coda_final"):
            out, _ = ddp_disp.module.dispatch_socket(sock, out, weights)
        # Execute via DDP forward wrapper or explicit reducer sync using a thin Module wrapper
        loss = out.pow(2).mean()
        loss.backward()
        # Manually verify identical DDP collective on a DDP-wrapped module calling dispatch_socket!
        opt.step()

        # Also test direct DDP.forward() path (exercises PyTorch DDP reducer buckets end-to-end!)
        class _DDPDispatchModule(torch.nn.Module):
            def __init__(self, d: StaticMultiPackBusDispatcher) -> None:
                super().__init__()
                self.d = d

            def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
                cur = x
                for s in ("core_l2", "core_l3", "core_l4", "coda_final"):
                    cur, _ = self.d.dispatch_socket(s, cur, w)
                return cur

        torch.manual_seed(888)
        q0 = _make_tiny_sidecar_wrapper(num_experts=4, top_k=1, d_ff=16, name="q0")
        q1 = _make_tiny_sidecar_wrapper(num_experts=4, top_k=1, d_ff=16, name="q1")
        with torch.no_grad():
            for w in (q0, q1):
                w.set_active_steps(500)
                for s in w.abi.all_sockets:
                    w.sidecar.sockets[s].w_down.normal_(0.0, 0.02)
        ddp_mod = DDP(_DDPDispatchModule(StaticMultiPackBusDispatcher([q0, q1])))
        z_opt = build_wsd_optimizer(
            build_decay_param_groups(list(ddp_mod.parameters()), 0.01),
            lr=1e-3,
            betas=(0.9, 0.95),
            use_zero1=True,
        )
        z_opt.zero_grad(set_to_none=True)
        y = ddp_mod(torch.randn(2, 6, 64), weights)
        y.pow(2).mean().backward()
        z_opt.step()

        # Verify parameters are bit-identical across both ranks after ZeRO-1 + DDP step!
        p_check = q0.sidecar.sockets["core_l2"].w_down.detach().clone()
        gathered = [torch.zeros_like(p_check) for _ in range(world_size)]
        dist.all_gather(gathered, p_check)
        assert torch.allclose(gathered[0], gathered[1], atol=1e-6), "DDP/ZeRO-1 params diverged!"

        # Also test full 2-rank TandemWSDTrainer + ZeRO-1 + explicit grad all_reduce +
        # global token count + ephemeral reset + rank-0 atomic checkpoint/resume!
        ckpt_dir = Path(tempfile.gettempdir()) / f"test_ddp_trainer_{port}"
        ckpt_path = ckpt_dir / "ddp_resume.pt"
        if rank == 0:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
        dist.barrier()

        torch.manual_seed(1234 + rank)  # Intentionally different init seed per rank -> __init__ must broadcast!
        tcfg = create_arm_f1_trunk_config("tiny_test", grad_ckpt=False)
        trunk = Core0LoopedTrunk(tcfg)
        t1 = create_arm_f1_tier1_engram(vocab_size=256, rows_per_head=32)
        sc0 = _make_tiny_sidecar_wrapper(name="prose", warmup_active_steps=5)
        e0 = create_fresh_tier2_engram(vocab_size=256, rows_per_head=32, bloom_counters=128)
        ea, eb = create_staggered_ephemeral_sidecars(_tiny_abi(), d_ff=16, warmup_active_steps=5)
        eea = create_fresh_tier2_engram(vocab_size=256, rows_per_head=32, bloom_counters=128)
        eeb = create_fresh_tier2_engram(vocab_size=256, rows_per_head=32, bloom_counters=128)
        esched = StaggeredEphemeralScheduler([ea, eb], lifecycle_tokens=128)
        trainer = TandemWSDTrainer(
            trunk=trunk,
            tier1_engram=t1,
            starter_sidecars={"prose": sc0},
            starter_engrams={"prose": e0},
            config=TandemWSDConfig(
                schedule=WSDScheduleConfig(trunk_lr=1e-3, engram_lr=1e-2, warmup_steps=2),
                grad_accum_steps=2,
                num_loops=2,
                ctrl_token_start=224,
                ctrl_token_end=255,
                bos_token_id=224,
                use_zero1=True,
                seed=2026,
            ),
            initial_mixture={"prose": 0.6, "ephemeral": 0.2, "universal_core": 0.2},
            device=torch.device("cpu"),
            ephemeral_slots=(ea, eb),
            ephemeral_engrams=(eea, eeb),
            ephemeral_scheduler=esched,
        )

        # Rank-local distinct batches
        def rank_provider(pillar: str, cursor: Dict[str, int]) -> Dict[str, torch.Tensor]:
            idx = cursor.get(pillar, 0)
            cursor[pillar] = idx + 1
            rng = np.random.default_rng(5000 + rank * 1000 + idx * 13 + (zlib.crc32(pillar.encode()) % 97))
            arr = rng.integers(1, 200, size=(2, 17), dtype=np.int64)
            arr[:, 0] = 224
            return {
                "token_ids": torch.from_numpy(arr[:, :-1]),
                "targets": torch.from_numpy(arr[:, 1:]),
                "turn_ids": torch.zeros((2, 16), dtype=torch.int64),
                "is_user_prompt": torch.ones((2, 16), dtype=torch.bool),
                "bos_or_sys_mask": torch.from_numpy(arr[:, :-1] == 224),
            }

        m1 = trainer.train_step(rank_provider)
        m2 = trainer.train_step(rank_provider)
        # Global tokens = world_size (2) * grad_accum (2) * B (2) * S (16) = 128 per step!
        assert m1["total_tokens"] == 128 and m2["total_tokens"] == 256, f"Bad global tokens: {m2['total_tokens']}"

        # Verify trunk & freshly reset ephemeral weights are bit-identical across Rank 0 and Rank 1!
        for t_check in (
            trainer.trunk.embed_tokens.weight.detach().clone(),
            ea.sidecar.sockets["core_l2"].w_up_engram.detach().clone(),
        ):
            g_list = [torch.zeros_like(t_check) for _ in range(world_size)]
            dist.all_gather(g_list, t_check)
            assert torch.allclose(g_list[0], g_list[1], atol=1e-6), "2-rank ZeRO-1 trainer diverged!"

        # Multi-rank atomic save + load must NOT clobber optimizer state and must restore per-rank cursors!
        trainer.dataloader_cursor["rank_tag"] = 100 + rank
        trainer.save_checkpoint(ckpt_path)
        trainer.dataloader_cursor["rank_tag"] = -1
        trainer.load_checkpoint(ckpt_path)
        assert trainer.dataloader_cursor["rank_tag"] == 100 + rank
        dist.barrier()
        if rank == 0:
            shutil.rmtree(ckpt_dir, ignore_errors=True)
    finally:
        dist.destroy_process_group()


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_p0_7_causal_cast_and_2rank_gloo_ddp() -> None:
    torch.manual_seed(505)
    router = CausalTurnCastRouter(
        hidden_size=64, num_packs=3, num_sub_prototypes=8, top_k=2, init_tau=0.20, tau_slack=0.10
    )

    # 5a. Causal future-token & assistant-token perturbation invariance!
    h0 = torch.randn(2, 12, 64, requires_grad=True)
    turn_ids = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]] * 2)
    is_user = torch.tensor([[1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0]] * 2, dtype=torch.bool)

    w1, h_hat1 = router(h0, turn_ids, is_user)
    assert not w1.requires_grad, "CAST router weights must detach from h0 (zero routing grad!)"

    # Perturb Turn 0 assistant tokens (3..5) AND all of Turn 1 (6..11) massively!
    h0_pert = h0.detach().clone()
    h0_pert[:, 3:6, :] += 100.0
    h0_pert[:, 6:12, :] -= 250.0
    w2, _ = router(h0_pert, turn_ids, is_user)
    assert torch.equal(w1[:, :6, :], w2[:, :6, :]), (
        "CAUSALITY VIOLATION: future/assistant tokens leaked into Turn 0 CAST weights!"
    )

    # 5b. Null-slack abstinence on Universal Core turns (all sims <= tau_p -> exact 0.0!)
    router.tau_p.fill_(0.9999)
    w_null, _ = router(h0, turn_ids, is_user)
    assert float(w_null.abs().max().item()) == 0.0, "Expected exact 0.0 weights under null slack!"

    # 5c. Online K=8 spherical EMA seeding & unit-norm invariance
    router.tau_p.fill_(0.10)
    for k in range(10):
        vec = torch.randn(1, 64)
        router.update_prototypes_ema(vec, torch.tensor([0]))
    assert bool(router.proto_seeded[0].all()), "All K=8 sub-prototypes should be seeded!"
    norms = router.prototypes[0].norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    # 5d. Bit-exact parity between forward_trunk_with_cast_bus(dispatcher=None) and trunk.forward_hidden
    tcfg = create_arm_f1_trunk_config("tiny_test", grad_ckpt=False)
    trunk = Core0LoopedTrunk(tcfg)
    toks = torch.randint(0, 200, (2, 12))
    u_ref, h0_ref = trunk.forward_hidden(toks, num_loops=2, sidecar=None)
    u_bus, h0_bus, pw = forward_trunk_with_cast_bus(trunk, toks, num_loops=2, dispatcher=None)
    assert pw is None and torch.equal(u_ref, u_bus) and torch.equal(h0_ref, h0_bus)

    # 5d-2. Carbon P0-7 routed-only Tier-2 Bloom isolation (Pack 1 Bloom stays 0 when w=[1,0]!)
    p_a = _make_tiny_sidecar_wrapper(name="pa")
    p_b = _make_tiny_sidecar_wrapper(name="pb")
    e_a = create_fresh_tier2_engram(vocab_size=256, rows_per_head=32, bloom_counters=128)
    e_b = create_fresh_tier2_engram(vocab_size=256, rows_per_head=32, bloom_counters=128)
    disp_iso = StaticMultiPackBusDispatcher([p_a, p_b])
    w_only_a = torch.zeros(2, 12, 2)
    w_only_a[:, :, 0] = 1.0
    forward_trunk_with_cast_bus(
        trunk,
        toks,
        num_loops=2,
        dispatcher=disp_iso,
        engram_t2_tables=[e_a, e_b],
        update_t2_bloom=True,
        override_pack_weights=w_only_a,
    )
    assert int(e_a.bloom_filters["bigram"].packed_counters.sum().item()) > 0
    assert int(e_b.bloom_filters["bigram"].packed_counters.sum().item()) == 0, (
        "Cross-domain Bloom pollution: Pack 1 Bloom updated on 0-weight tokens!"
    )

    # 5e. Real 2-rank CPU Gloo DDP + ZeRO-1 zero-deadlock dispatch!
    port = _find_free_port()
    mp.spawn(_ddp_worker_p0_7, args=(2, port), nprocs=2, join=True)
    print("[PASS] test_p0_7_causal_cast_and_2rank_gloo_ddp")


# ---------------------------------------------------------------------------
# Test 6: P0-8 & P1-3 WSD 1-sqrt + QAT Guard + 250-Step Ramp + Decoupled Clip
# ---------------------------------------------------------------------------


def test_p0_8_and_p1_3_wsd_schedule_ramp_and_clips() -> None:
    sched_cfg = WSDScheduleConfig(trunk_lr=6e-4, warmup_steps=10, beta2=0.95, qat_group_size=64)
    sched = WSDScheduler(sched_cfg)
    assert sched.lr_for_step(5) == (3e-4, "warmup", False)
    assert sched.lr_for_step(15) == (6e-4, "plateau", False)

    # Constant-budget decay probe: 750M BF16 1-sqrt + 250M tail Q4 QAT
    sched.enter_decay_probe(start_step=21, bf16_steps=6, qat_steps=2)
    lr_b1, ph1, q1 = sched.lr_for_step(21)
    lr_b6, ph6, q6 = sched.lr_for_step(26)
    lr_q1, pq1, qq1 = sched.lr_for_step(27)
    lr_q2, pq2, qq2 = sched.lr_for_step(28)
    assert ph1 == "decay_bf16" and not q1 and lr_b1 < 6e-4
    assert ph6 == "decay_bf16" and not q6 and abs(lr_b6 - 0.05 * 6e-4) < 1e-10
    assert pq1 == "decay_qat" and qq1 is True and lr_q1 <= 0.15 * 6e-4
    assert pq2 == "decay_qat" and qq2 is True and abs(lr_q2 - 0.005 * 6e-4) < 1e-10

    # Hard P0-8 QAT guard must reject high-LR QAT!
    try:
        assert_qat_lr_safe(cur_lr=3e-4, max_lr=6e-4)
        raise AssertionError("Expected assert_qat_lr_safe to reject eta > 0.15 * eta_max")
    except ValueError:
        pass

    # Cloud 8x B200 beta rescaling rule (P1-3)
    b1_k, b2_k = rescale_adam_betas_for_batch_scale(0.9, 0.95, 4.0)
    assert abs(b1_k - (0.9**4)) < 1e-12 and abs(b2_k - (0.95**4)) < 1e-12

    # 250-step linear mixture ramp on >2x jump (P1-3)
    mix = MixtureRampScheduler(
        {"prose": 0.5, "programming": 0.5}, initial_tag_densities={"<c>": 0.005}
    )
    jumped = mix.schedule_course_correction(
        {"prose": 0.5, "programming": 0.5},
        current_step=100,
        ramp_steps=10,  # Should be auto-promoted to 250 because <c> jumped 20x!
        new_tag_densities={"<c>": 0.10},
    )
    assert jumped is True
    assert abs(mix.tag_densities_at_step(100)["<c>"] - 0.005) < 1e-9
    assert abs(mix.tag_densities_at_step(225)["<c>"] - 0.0525) < 1e-6
    assert abs(mix.tag_densities_at_step(350)["<c>"] - 0.10) < 1e-9

    # Decoupled grad-norm clip: huge embed spike must NOT crush trunk_blocks grad!
    trunk = Core0LoopedTrunk(create_arm_f1_trunk_config("tiny_test", grad_ckpt=False))
    with torch.no_grad():
        trunk.embed_tokens.weight.grad = torch.full_like(trunk.embed_tokens.weight, 100.0)
        trunk.core[0].mlp.w_down.weight.grad = torch.full_like(
            trunk.core[0].mlp.w_down.weight, 0.001
        )
    before_block = trunk.core[0].mlp.w_down.weight.grad.clone()
    norms = decoupled_clip_grad_norms(trunk, {}, max_norm_embed=1.0, max_norm_trunk=1.0)
    assert norms["embed_lm_head"] > 100.0 and norms["trunk_blocks"] < 1.0
    assert torch.equal(trunk.core[0].mlp.w_down.weight.grad, before_block), (
        "Embed spike crushed trunk block gradient!"
    )
    print("[PASS] test_p0_8_and_p1_3_wsd_schedule_ramp_and_clips")


# ---------------------------------------------------------------------------
# Test 7: P0-9 Bit-Exact <bos> & System-Header Framing Delta Zeroing
# ---------------------------------------------------------------------------


def test_p0_9_bos_and_system_header_delta_zeroing() -> None:
    torch.manual_seed(606)
    wrap = _make_tiny_sidecar_wrapper()
    with torch.no_grad():
        for sock in wrap.abi.all_sockets:
            wrap.sidecar.sockets[sock].w_down.normal_(0.0, 0.2)

    toks = torch.tensor(
        [[TOK_BOS, TOK_IM_START, TOK_SYSTEM, 42, 43, TOK_IM_END, 10, 11, 12, 13]], dtype=torch.int64
    )
    mask = build_bos_and_system_header_mask(toks)
    expected_mask = torch.tensor([[True, True, True, True, True, True, False, False, False, False]])
    assert torch.equal(mask, expected_mask), f"Unexpected bos/sys mask: {mask}"

    h = torch.randn(1, toks.shape[1], 64)
    wrap.set_forward_context(bos_or_sys_mask=mask)
    for sock in ("core_l2", "core_l3", "core_l4", "coda_final"):
        delta, _ = wrap.compute_socket_delta(sock, h)
        assert float(delta[:, :6, :].abs().max().item()) == 0.0, f"{sock} leaked delta onto <bos>/sys!"
        assert float(delta[:, 6:, :].abs().max().item()) > 0.0, f"{sock} unexpectedly zeroed body tokens!"
    wrap.clear_forward_context()

    # Also verify StaticMultiPackBusDispatcher enforces P0-9 across all 4 sockets!
    disp = StaticMultiPackBusDispatcher([wrap])
    pw = torch.ones(1, toks.shape[1], 1)
    for sock in ("core_l2", "core_l3", "core_l4", "coda_final"):
        out, _ = disp.dispatch_socket(sock, h, pw, bos_or_sys_mask=mask)
        assert torch.equal(out[:, :6, :], h[:, :6, :]), f"Dispatcher leaked delta onto <bos>/sys at {sock}!"
    print("[PASS] test_p0_9_bos_and_system_header_delta_zeroing")


# ---------------------------------------------------------------------------
# Test 8: P1-1 BusRMSClamp, Turn-Coherent Jitter & Ephemeral Profile Dropout
# ---------------------------------------------------------------------------


def test_p1_1_bus_rms_clamp_jitter_and_profile_dropout() -> None:
    torch.manual_seed(707)
    h = torch.randn(2, 8, 64)
    h_rms = torch.sqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

    # Zero-preserving & slope-1.0 Jacobian at delta=0
    d_zero = torch.zeros_like(h, requires_grad=True)
    out_zero = bus_rms_clamp(h, d_zero, tau=0.50)
    assert float(out_zero.abs().max().item()) == 0.0
    g_probe = torch.randn_like(h)
    (out_zero * g_probe).sum().backward()
    assert torch.allclose(d_zero.grad, g_probe, atol=1e-5), "BusRMSClamp slope at 0 must be exact 1.0!"

    # Strict asymptotic RMS bound tau_core=0.50, tau_coda=0.65 even under 1000x huge delta
    d_huge = torch.randn_like(h) * 1000.0
    for tau in (0.50, 0.65):
        clamped = bus_rms_clamp(h, d_huge, tau=tau)
        c_rms = clamped.pow(2).mean(dim=-1, keepdim=True).sqrt()
        assert bool((c_rms <= tau * h_rms + 1e-5).all()), f"BusRMSClamp exceeded tau={tau}"

    # Turn-coherent [0.30, 1.15] continuous gate jitter
    tids = torch.tensor([[0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 2, 2]])
    gen = torch.Generator().manual_seed(123)
    jit = sample_turn_coherent_jitter(tids, training=True, generator=gen)
    assert float(jit.min().item()) >= 0.30 - 1e-6 and float(jit.max().item()) <= 1.15 + 1e-6
    for b in range(2):
        for t in tids[b].unique().tolist():
            vals = jit[b, tids[b] == t, 0]
            assert torch.equal(vals, vals[0].expand_as(vals)), "Jitter must be constant per turn!"
    jit_eval = sample_turn_coherent_jitter(tids, training=False)
    assert torch.equal(jit_eval, torch.ones_like(jit_eval))

    # Ephemeral profile dropout distribution (~80% full / ~10% core-only / ~10% coda-only)
    counts = {(1, 1, 1, 1): 0, (1, 1, 1, 0): 0, (0, 0, 0, 1): 0}
    for _ in range(1000):
        prof = sample_ephemeral_profile_mask(training=True, generator=gen)
        counts[prof] += 1
    assert 740 <= counts[(1, 1, 1, 1)] <= 860
    assert 60 <= counts[(1, 1, 1, 0)] <= 140
    assert 60 <= counts[(0, 0, 0, 1)] <= 140

    # Verify Core-Only (1,1,1,0) zeroes coda_final and Coda-Only (0,0,0,1) zeroes core_l2..l4
    wrap = _make_tiny_sidecar_wrapper()
    with torch.no_grad():
        for sock in wrap.abi.all_sockets:
            wrap.sidecar.sockets[sock].w_down.normal_(0.0, 0.2)
    wrap.set_forward_context(socket_profile=(1, 1, 1, 0))
    dc, _ = wrap.compute_socket_delta("coda_final", h)
    dl2, _ = wrap.compute_socket_delta("core_l2", h)
    assert float(dc.abs().max().item()) == 0.0 and float(dl2.abs().max().item()) > 0.0
    wrap.set_forward_context(socket_profile=(0, 0, 0, 1))
    dc2, _ = wrap.compute_socket_delta("coda_final", h)
    dl2_2, _ = wrap.compute_socket_delta("core_l2", h)
    assert float(dl2_2.abs().max().item()) == 0.0 and float(dc2.abs().max().item()) > 0.0
    print("[PASS] test_p1_1_bus_rms_clamp_jitter_and_profile_dropout")


# ---------------------------------------------------------------------------
# Test 9: Zero-Loss SIGTERM Atomic Checkpoint -> Bit-Exact Resume Parity!
# ---------------------------------------------------------------------------


def _build_identical_trainer(seed: int = 2026) -> TandemWSDTrainer:
    torch.manual_seed(seed)
    np.random.seed(seed)
    tcfg = create_arm_f1_trunk_config("tiny_test", grad_ckpt=False)
    trunk = Core0LoopedTrunk(tcfg)
    t1 = create_arm_f1_tier1_engram(vocab_size=256, rows_per_head=64)
    sc_prose = _make_tiny_sidecar_wrapper(name="prose", warmup_active_steps=10)
    sc_code = _make_tiny_sidecar_wrapper(name="programming", warmup_active_steps=10)
    eng_prose = create_fresh_tier2_engram(vocab_size=256, rows_per_head=64, bloom_counters=256)
    eng_code = create_fresh_tier2_engram(vocab_size=256, rows_per_head=64, bloom_counters=256)
    eph_a, eph_b = create_staggered_ephemeral_sidecars(_tiny_abi(), d_ff=16, warmup_active_steps=10)
    eph_ea = create_fresh_tier2_engram(vocab_size=256, rows_per_head=32, bloom_counters=128)
    eph_eb = create_fresh_tier2_engram(vocab_size=256, rows_per_head=32, bloom_counters=128)
    eph_sched = StaggeredEphemeralScheduler([eph_a, eph_b], lifecycle_tokens=200)
    cast = CausalTurnCastRouter(hidden_size=64, num_packs=2, num_sub_prototypes=8, top_k=2)

    cfg = TandemWSDConfig(
        schedule=WSDScheduleConfig(trunk_lr=1e-3, engram_lr=1e-2, warmup_steps=3),
        grad_accum_steps=2,
        num_loops=2,
        ctrl_token_start=224,
        ctrl_token_end=255,
        sidecar_attach_tokens=0,
        cast_warmup_tokens=0,
        seed=seed,
    )
    mix = {"prose": 0.35, "programming": 0.35, "ephemeral": 0.15, "universal_core": 0.15}
    return TandemWSDTrainer(
        trunk=trunk,
        tier1_engram=t1,
        starter_sidecars={"prose": sc_prose, "programming": sc_code},
        starter_engrams={"prose": eng_prose, "programming": eng_code},
        config=cfg,
        initial_mixture=mix,
        device=torch.device("cpu"),
        ephemeral_slots=(eph_a, eph_b),
        ephemeral_engrams=(eph_ea, eph_eb),
        ephemeral_scheduler=eph_sched,
        cast_router=cast,
    )


def _deterministic_batch_provider(pillar: str, cursor: Dict[str, int]) -> Dict[str, torch.Tensor]:
    idx = cursor.get(pillar, 0)
    cursor[pillar] = idx + 1
    rng = np.random.default_rng(10_000 + (zlib.crc32(pillar.encode("utf-8")) % 997) + idx * 17)
    arr = rng.integers(1, 200, size=(2, 17), dtype=np.int64)
    arr[:, 0] = 224  # BOS
    if pillar == "universal_core":
        arr[:, 5] = 230  # Control token
    inp = torch.from_numpy(arr[:, :-1])
    tgt = torch.from_numpy(arr[:, 1:])
    tids = torch.tensor([[0] * 8 + [1] * 8] * 2, dtype=torch.int64)
    is_u = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0]] * 2, dtype=torch.bool)
    return {
        "token_ids": inp,
        "targets": tgt,
        "turn_ids": tids,
        "is_user_prompt": is_u,
        "bos_or_sys_mask": (inp == 224),
    }


def test_sigterm_atomic_checkpoint_bit_exact_resume() -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="test_sigterm_wsd_"))
    try:
        ckpt_path = tmp_dir / "tandem_resume.pt"

        # Reference continuous 6-step run (no interruption)
        t_ref = _build_identical_trainer(seed=2026)
        out_ref = t_ref.run_loop(_deterministic_batch_provider, target_steps=6, install_signals=False)
        assert out_ref["completed"] is True and out_ref["final_step"] == 6

        # Interrupted run: send real SIGTERM during step 3!
        t_part1 = _build_identical_trainer(seed=2026)
        sigterm_sent = {"done": False}

        def interrupting_provider(pillar: str, cursor: Dict[str, int]) -> Dict[str, torch.Tensor]:
            batch = _deterministic_batch_provider(pillar, cursor)
            if t_part1.global_step == 2 and not sigterm_sent["done"]:
                sigterm_sent["done"] = True
                os.kill(os.getpid(), signal.SIGTERM)
            return batch

        out_p1 = t_part1.run_loop(
            interrupting_provider, target_steps=6, ckpt_path=ckpt_path, install_signals=True
        )
        assert out_p1["stopped_early"] is True and out_p1["stop_reason"] == "SIGTERM"
        assert out_p1["final_step"] == 3
        assert ckpt_path.is_file()
        assert not ckpt_path.with_name(ckpt_path.name + ".tmp").exists(), "Temp file left behind!"

        # Brand-new trainer resumes from atomic checkpoint for steps 4..6
        t_part2 = _build_identical_trainer(seed=9999)  # Intentionally different init seed!
        t_part2.load_checkpoint(ckpt_path)
        assert t_part2.global_step == 3
        out_p2 = t_part2.run_loop(_deterministic_batch_provider, target_steps=6, install_signals=False)
        assert out_p2["completed"] is True and out_p2["final_step"] == 6

        # Verify BIT-EXACT loss parity on every resumed step (4, 5, 6)!
        for s_idx in range(3):
            ref_m = out_ref["history"][3 + s_idx]
            res_m = out_p2["history"][s_idx]
            assert ref_m["step"] == res_m["step"]
            assert ref_m["ce_loss"] == res_m["ce_loss"], (
                f"Step {ref_m['step']} ce_loss mismatch: ref={ref_m['ce_loss']} vs res={res_m['ce_loss']}"
            )
            assert ref_m["kl_loss"] == res_m["kl_loss"]

        # Verify BIT-EXACT parameter & Engram & Bloom parity!
        for k, v_ref in t_ref.trunk.state_dict().items():
            assert torch.equal(v_ref, t_part2.trunk.state_dict()[k]), f"Trunk param {k} diverged!"
        assert torch.equal(t_ref.tier1_engram._ng_weight_i8, t_part2.tier1_engram._ng_weight_i8)
        assert torch.equal(t_ref.tier1_engram.unigram.weight_i8, t_part2.tier1_engram.unigram.weight_i8)
        for name in t_ref.all_sidecars:
            for k, v_ref in t_ref.all_sidecars[name].state_dict().items():
                assert torch.equal(v_ref, t_part2.all_sidecars[name].state_dict()[k]), (
                    f"Sidecar {name}.{k} diverged!"
                )
        for name in t_ref.all_tier2_engrams:
            e_r = t_ref.all_tier2_engrams[name]
            e_2 = t_part2.all_tier2_engrams[name]
            assert torch.equal(e_r._ng_weight_i8, e_2._ng_weight_i8), f"T2 {name} _ng_weight_i8 diverged!"
            assert torch.equal(e_r.unigram.weight_i8, e_2.unigram.weight_i8)
            for ord_name in e_r.ORDER_NAMES:
                assert torch.equal(
                    e_r.bloom_filters[ord_name].packed_counters,
                    e_2.bloom_filters[ord_name].packed_counters,
                )
        assert t_ref.dataloader_cursor == t_part2.dataloader_cursor
        assert t_ref.ephemeral_scheduler.state_dict() == t_part2.ephemeral_scheduler.state_dict()
        print("[PASS] test_sigterm_atomic_checkpoint_bit_exact_resume")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Test 10: End-to-End Gate E3-v3 --cpu-dry-run PASS
# ---------------------------------------------------------------------------


def test_gate_e3_v3_cpu_dry_run() -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="test_gate_e3_v3_"))
    try:
        out_json = tmp_dir / "gate_e3_v3_dry_run.json"
        summary = run_gate_e3_v3(
            GateE3ScalePreset.cpu_dry_run(),
            device=torch.device("cpu"),
            work_dir=tmp_dir / "ckpts",
            out_json=out_json,
            keep_ckpts=False,
        )
        assert out_json.is_file()
        assert summary["dry_run_passed"] is True, f"Dry-run failed: {summary['dry_run_checks']}"
        assert summary["quarantine_audit"]["token_overlap_rate"] == 0.0
        assert summary["arms"]["arm_c_full_v31"]["tier3_mutated_spec_e_null"]["retention_rate"] >= 0.98
        print("[PASS] test_gate_e3_v3_cpu_dry_run")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_gate_e3_v3_fixes_and_arm_f3_support() -> None:
    """Verify Gate E3-v3 §4.2 Fixes 1 & 2 + Optional Arm F3 Tier-1 Engram Support."""
    torch.manual_seed(808)
    # 1. Fix 1: Bounded live_cast_ratio=0.25 keeps ~75% of starter microbatches oracle-routed!
    planner = StratifiedMicroBatchPlanner(
        grad_accum_steps=4,
        starter_pillar_to_sidecar={"prose": "prose", "programming": "programming", "stem": "stem"},
        ephemeral_sidecar_names=("ephemeral_a", "ephemeral_b"),
        universal_sidecar_attach_prob=0.20,
        live_cast_ratio=0.25,
    )
    mix = {"prose": 0.27, "programming": 0.23, "stem": 0.18, "ephemeral": 0.10, "universal_core": 0.22}
    gen = torch.Generator().manual_seed(2026)
    n_cast = 0
    n_oracle_starter = 0
    for step in range(1, 501):
        plans = planner.plan_step(mix, step=step, sidecars_enabled=True, live_cast_enabled=True, generator=gen)
        for p in plans:
            if p.mode == "cast_live":
                n_cast += 1
            elif p.mode == "sidecar_active" and p.pillar in ("prose", "programming", "stem"):
                n_oracle_starter += 1
    cast_frac = n_cast / float(max(1, n_cast + n_oracle_starter))
    assert 0.18 <= cast_frac <= 0.32, f"Expected ~25% live_cast ratio, got {cast_frac:.4f}"

    # 2. Fix 1b: Default CAST tau_p calibration uses 80th percentile (strictly lower than 95th)
    router = CausalTurnCastRouter(hidden_size=32, num_packs=2, num_sub_prototypes=4)
    u_vecs = torch.randn(200, 32)
    tau_80 = router.calibrate_null_thresholds(u_vecs).clone()
    tau_95 = router.calibrate_null_thresholds(u_vecs, quantile=0.95).clone()
    assert bool((tau_80 <= tau_95 + 1e-6).all()) and bool((tau_80 < tau_95).any()), (
        f"Expected 80th percentile tau_p < 95th: {tau_80} vs {tau_95}"
    )

    # 3. Fix 2a: Active-microbatch sidecar grad normalization (1 / n_sc_micro) eliminates GA x dilution!
    def _run_grad_probe(ga_steps: int, normalize: bool) -> float:
        torch.manual_seed(909)
        tcfg = create_arm_f1_trunk_config("tiny_test", grad_ckpt=False)
        trunk = Core0LoopedTrunk(tcfg)
        sc = _make_tiny_sidecar_wrapper(name="prose", warmup_active_steps=10)
        with torch.no_grad():
            for s in sc.abi.all_sockets:
                sc.sidecar.sockets[s].w_down.normal_(0.0, 0.05)
        cfg = TandemWSDConfig(
            schedule=WSDScheduleConfig(trunk_lr=1e-3, engram_lr=1e-2, warmup_steps=2),
            grad_accum_steps=ga_steps,
            num_loops=2,
            ctrl_token_start=224,
            ctrl_token_end=255,
            normalize_sidecar_grad_by_active_microbatches=normalize,
            max_norm_sidecar=1e6,
            seed=909,
        )
        tr = TandemWSDTrainer(
            trunk=trunk,
            tier1_engram=None,
            starter_sidecars={"prose": sc},
            starter_engrams={},
            config=cfg,
            initial_mixture={"prose": 0.5, "universal_core": 0.5},
            device=torch.device("cpu"),
        )
        # Force exact 1 prose sidecar microbatch out of GA microbatches
        forced = ["prose"] + ["universal_core"] * (ga_steps - 1)
        tr.microbatch_planner.universal_sidecar_attach_prob = 0.0
        # Capture post-normalized grad norm before clipping/step
        m = tr.train_step(_deterministic_batch_provider, forced_pillars=forced)
        return float(m["grad_norms"]["sidecar:prose"])

    gn_ga2_norm = _run_grad_probe(2, normalize=True)
    gn_ga4_norm = _run_grad_probe(4, normalize=True)
    gn_ga4_raw = _run_grad_probe(4, normalize=False)
    assert gn_ga2_norm > 0.0 and abs(gn_ga2_norm - gn_ga4_norm) / gn_ga2_norm < 0.05, (
        f"Expected GA-invariant sidecar grad norm: ga2={gn_ga2_norm:.5f}, ga4={gn_ga4_norm:.5f}"
    )
    assert gn_ga4_norm > 3.5 * gn_ga4_raw, (
        f"Expected ~4x recovery over diluted GA=4 grad: norm={gn_ga4_norm:.5f}, raw={gn_ga4_raw:.5f}"
    )

    # 4. Fix 2b: Active-token StaggeredEphemeralScheduler enforces >= 3x warmup_active_steps!
    eph_a, eph_b = create_staggered_ephemeral_sidecars(_tiny_abi(), d_ff=16, warmup_active_steps=4)
    esched = StaggeredEphemeralScheduler(
        [eph_a, eph_b], lifecycle_tokens=100, use_active_tokens=True
    )
    assert esched.min_active_steps_for_slot(0) == 12  # 3 * 4
    # Even if tokens >= lifecycle_tokens, must NOT reset while active_steps < 12!
    eph_a.set_active_steps(5)
    ev_blocked = esched.advance_active_slot_tokens({"ephemeral_a": 500, "ephemeral_b": 0})
    assert ev_blocked == [], f"Reset fired prematurely at active_steps=5 < 12: {ev_blocked}"
    # Once active_steps >= 12, reset fires cleanly!
    eph_a.set_active_steps(12)
    ev_fired = esched.advance_active_slot_tokens({"ephemeral_a": 10, "ephemeral_b": 0})
    assert len(ev_fired) == 1 and ev_fired[0][0] == 0 and int(eph_a.active_steps.item()) == 0

    # 5. Optional Arm F3 Tier-1 Engram (L2 + 20-Head Context Gate + 4x8d + Static Bloom)
    f3_cfg = create_arm_f3_trunk_config("tiny_test", grad_ckpt=False)
    assert f3_cfg.tier1_engram_layer == 2 and f3_cfg.use_tier1_context_gate and f3_cfg.tier1_engram_num_subheads == 20
    f3_trunk = Core0LoopedTrunk(f3_cfg)
    f3_t1 = create_arm_f3_tier1_engram(vocab_size=256, rows_per_head=32, bloom_counters=256)
    toks = torch.tensor([[10, 20, 30, 10, 20, 30, 10, 20, 30]], dtype=torch.int64)
    # Populate offline static df>=3 Bloom, then run forward with update_bloom=False
    _ = f3_t1(toks, update_bloom=True)
    e_f3 = f3_t1(toks, update_bloom=False)
    u_f3, _ = f3_trunk.forward_hidden(toks, num_loops=2, e_tier1=e_f3)
    u_f3.pow(2).mean().backward()
    upd_f3 = f3_t1.step_ema_rmsprop(lr=2e-2)
    assert upd_f3["unigram"] > 0 and bool((f3_t1._ng_weight_i8 != 0).any())
    print("[PASS] test_gate_e3_v3_fixes_and_arm_f3_support")


def main() -> int:
    assert not torch.cuda.is_available(), "Tests must run strictly CPU-ONLY!"
    test_p0_2_engram_init_and_arm_f1_parity()
    test_p0_3_beta_ramp_norm_bound_and_idle_expert_freeze()
    test_p0_4_stratified_50_50_ctrl_kl_and_e_null()
    test_p0_5_staggered_ephemeral_and_p0_6_quarantine()
    test_p0_7_causal_cast_and_2rank_gloo_ddp()
    test_p0_8_and_p1_3_wsd_schedule_ramp_and_clips()
    test_p0_9_bos_and_system_header_delta_zeroing()
    test_p1_1_bus_rms_clamp_jitter_and_profile_dropout()
    test_sigterm_atomic_checkpoint_bit_exact_resume()
    test_gate_e3_v3_fixes_and_arm_f3_support()
    test_gate_e3_v3_cpu_dry_run()
    print("\nALL 11/11 CARBON v3.1 TANDEM WSD CPU TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
