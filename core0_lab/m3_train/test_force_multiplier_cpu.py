# SPDX-License-Identifier: Apache-2.0
"""100% CPU-Only Verification Suite for Pre-Phase-2 Force-Multiplier Tournament Harness.

Covers BOTH Track 1 (Core0-500M Trunk: Arms 0, A, B, C, D1, D2, E, F1, ABC, ACE, ABCD)
AND Track 2 (Modular Sidecars: Arms S0, SA, SB, SC, SD, SA+SB+SC+SD, 2-sidecar pair drift,
and 228M vs 1.5B optimizer-state VRAM budget trap detector).

Runs strictly on CPU (CUDA/HIP/ROCR_VISIBLE_DEVICES="", HSA_ENABLE_COREDUMP=0).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HSA_ENABLE_COREDUMP"] = "0"

import numpy as np
import torch
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
_CORE0_LAB_DIR = _THIS_DIR.parent
_REPO_ROOT = _CORE0_LAB_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core0_lab.fusion_primitives.bus_tokens import TOK_BOS, TOK_EOS, TOK_LAT_SLOT
from core0_lab.m3_train.force_multipliers import (
    AsyncCPUDualEMA,
    CausalZPDConfig,
    ColdRowEngramLRController,
    GatheredPostCodaMTP2Head,
    SequenceBucketedRController,
    StaticQuotaTokenVariableRRouter,
    build_prefix_masked_lat_slot_mask,
    causal_zpd_selective_ce_loss,
    check_bus_abi_norm_health,
    chunked_factorized_ce_with_zloss_and_entropy,
    compute_all_in_wall_clock_efficiency,
    compute_causal_zpd_weights,
    eval_engram_counterfactual,
    eval_lat_slot_bottleneck_probe,
    evaluate_tournament_gates,
    exempt_bus_abi_weight_decay,
    forward_trunk_token_variable_r,
    freeze_baseline_hard_token_masks,
    pad_indices_to_multiple,
    paired_doc_cluster_bootstrap_ci,
)
from core0_lab.m3_train.run_core0_500m_m3 import parse_args as m3_parse_args
from core0_lab.m3_train.run_force_multiplier_tournament import (
    parse_args as tourney_parse_args,
    run_tournament,
)
from core0_lab.pack_forge.engram_multihead import EngramConfig, MultiHeadEngramTable
from core0_lab.pack_forge.trunk_backbone import Core0LoopedTrunk, TrunkConfig
from core0_lab.sidecar_forge.sidecar_arch import Tier2CartridgeEngram
from core0_lab.sidecar_forge.sidecar_force_multipliers import (
    AnalyticalTier2PreSeeder,
    Core0FourBlockGraft,
    LowReplayAnchorSilence,
    SafeCausalResidualFocus,
    cancellation_free_kl_div,
    cancellation_free_log_softmax,
    chunked_full_vocab_kl_loss,
    estimate_sidecar_vram_budget,
    eval_tier2_counterfactual,
    evaluate_sidecar_pair_worst_suite_drift,
    run_sidecar_tournament_arm,
    verify_graft_step0_drift,
)
from core0_lab.tandem_wsd.bus_v31 import create_arm_f3_trunk_config


def _make_tiny_trunk_and_engram(
    *,
    vocab_size: int = 256,
    use_adarms: bool = True,
    seed: int = 2026,
) -> Tuple[Core0LoopedTrunk, MultiHeadEngramTable]:
    torch.manual_seed(seed)
    cfg = create_arm_f3_trunk_config("tiny_test", grad_ckpt=False)
    cfg.vocab_size = vocab_size
    cfg.eod_token_id = vocab_size - 4
    cfg.lat_slot_token_id = vocab_size - 3
    cfg.use_loop_phase_adarms = use_adarms
    trunk = Core0LoopedTrunk(cfg)

    ecfg = EngramConfig(
        tier=1,
        vocab_size=vocab_size,
        num_heads=4,
        head_dim=8,
        rows_per_head=128,
        bloom_counters=256,
        bloom_hashes=2,
        bloom_threshold=1,
    )
    engram = MultiHeadEngramTable(ecfg)
    return trunk, engram


def _make_synthetic_shard_tree(root: Path, *, vocab_size: int = 256) -> Path:
    rng = np.random.default_rng(777)
    (root / "train").mkdir(parents=True, exist_ok=True)
    (root / "dev_locked").mkdir(parents=True, exist_ok=True)
    bos_id = vocab_size - 5
    eos_id = vocab_size - 4
    lat_id = vocab_size - 3
    for pillar in ("prose", "programming", "stem", "universal_core"):
        p_dir = root / "train" / pillar
        p_dir.mkdir(parents=True, exist_ok=True)
        toks: List[int] = []
        offs: List[int] = [0]
        for d in range(20):
            body = rng.integers(5, vocab_size - 16, size=(42,), dtype=np.int64).tolist()
            if d % 4 == 0:
                body[16:20] = [lat_id, lat_id, lat_id, lat_id]
            doc = [bos_id] + body + [eos_id]
            toks.extend(doc)
            offs.append(len(toks))
        np.asarray(toks, dtype=np.uint16).tofile(p_dir / "shard_00000.u16")
        np.asarray(offs, dtype=np.uint64).tofile(p_dir / "shard_00000.doc_offsets.u64")

        vtoks: List[int] = []
        voffs: List[int] = [0]
        for d in range(10):
            body = rng.integers(5, vocab_size - 16, size=(42,), dtype=np.int64).tolist()
            doc = [bos_id] + body + [eos_id]
            vtoks.extend(doc)
            voffs.append(len(vtoks))
        np.asarray(vtoks, dtype=np.uint16).tofile(root / "dev_locked" / f"val_{pillar}.u16")
        np.asarray(voffs, dtype=np.uint64).tofile(root / "dev_locked" / f"val_{pillar}.doc_offsets.u64")
    return root


class TestForceMultipliersCPU(unittest.TestCase):
    # ------------------------------------------------------------------
    # 0. Backward Compatibility & Static % 64 Padding
    # ------------------------------------------------------------------
    def test_00_defaults_unchanged_and_static_pad64(self) -> None:
        m3_defaults = m3_parse_args([])
        self.assertEqual(m3_defaults.z_loss_weight, 0.0)
        self.assertFalse(m3_defaults.exempt_bus_abi_wd)
        self.assertFalse(m3_defaults.cold_row_engram_lr)

        for n in (0, 1, 17, 63, 64, 65, 130):
            idx = torch.arange(n, dtype=torch.int64)
            padded, mask = pad_indices_to_multiple(idx, multiple=64)
            self.assertEqual(padded.shape[0] % 64, 0)
            self.assertEqual(int(mask.sum().item()), n)
            if n > 0:
                self.assertTrue(torch.equal(padded[:n], idx))
                if padded.shape[0] > n:
                    self.assertFalse(bool(mask[n:].any().item()))

    # ------------------------------------------------------------------
    # 1. Arm A: Async CPU Dual-EMA + Chunked z-loss/H_t + Bus ABI wd=0
    # ------------------------------------------------------------------
    def test_01_arm_a_cpu_dual_ema_zloss_and_bus_abi_wd(self) -> None:
        trunk, _ = _make_tiny_trunk_and_engram(vocab_size=256, seed=11)

        # 1a. AsyncCPUDualEMA: 0 B VRAM, start_after_tokens gate, apply_to/restore_from exact parity
        ema = AsyncCPUDualEMA(
            trunk,
            tau_fast=0.9,
            tau_slow=0.99,
            start_after_tokens=100,
            update_every_steps=1,
        )
        self.assertEqual(ema.gpu_vram_bytes(), 0)
        self.assertFalse(ema.initialized)
        self.assertFalse(ema.update(trunk, step=1, total_tokens=50))
        self.assertFalse(ema.initialized)
        self.assertTrue(ema.update(trunk, step=2, total_tokens=100))
        self.assertTrue(ema.initialized)
        self.assertEqual(ema.gpu_vram_bytes(), 0)

        orig_w = trunk.w_in.weight.detach().clone()
        with torch.no_grad():
            trunk.w_in.weight.add_(0.5)
        shifted_w = trunk.w_in.weight.detach().clone()
        self.assertTrue(ema.update(trunk, step=3, total_tokens=200))

        with ema.apply_to(trunk, track="fast"):
            ema_fast_w = trunk.w_in.weight.detach().clone()
            # fast tau=0.9 -> 0.9*orig + 0.1*shifted
            self.assertTrue(torch.allclose(ema_fast_w, 0.9 * orig_w + 0.1 * shifted_w, atol=1e-5))
        # Raw weights restored bit-identically!
        self.assertTrue(torch.equal(trunk.w_in.weight.detach(), shifted_w))

        with ema.apply_to(trunk, track="slow"):
            ema_slow_w = trunk.w_in.weight.detach().clone()
            self.assertTrue(torch.allclose(ema_slow_w, 0.99 * orig_w + 0.01 * shifted_w, atol=1e-5))
        self.assertTrue(torch.equal(trunk.w_in.weight.detach(), shifted_w))

        # Token half-life mode check
        ema_hl = AsyncCPUDualEMA(
            trunk, half_life_tokens=25_000_000.0, use_token_halflife=True, start_after_tokens=0, update_every_steps=1
        )
        ema_hl.update(trunk, step=1, total_tokens=25_000_000)
        self.assertAlmostEqual(ema_hl.last_tau_fast, 0.5, places=5)

        # 1b. Chunked CE + z-loss + entropy exact parity vs dense PyTorch autograd
        torch.manual_seed(12)
        u = torch.randn(2, 20, trunk.config.d_emb, requires_grad=True)
        w = trunk.embed_tokens.weight.detach().clone().requires_grad_(True)
        tgt = torch.randint(0, 256, (2, 20))
        tgt[0, 3] = -100
        tw = torch.rand(2, 20) * 0.8 + 0.2

        res = chunked_factorized_ce_with_zloss_and_entropy(
            u, w, tgt, token_weights=tw, chunk_size=7, z_loss_weight=1e-4
        )
        res["loss"].backward()
        gu_chunk, gw_chunk = u.grad.clone(), w.grad.clone()

        u_ref = u.detach().clone().requires_grad_(True)
        w_ref = w.detach().clone().requires_grad_(True)
        logits = F.linear(u_ref, w_ref).float()
        log_z = torch.logsumexp(logits, dim=-1)
        ce_tok = F.cross_entropy(logits.reshape(-1, 256), tgt.reshape(-1), ignore_index=-100, reduction="none").view(2, 20)
        valid = (tgt != -100).float()
        w_eff = tw * valid
        ref_loss = ((ce_tok + 1e-4 * log_z.pow(2)) * w_eff).sum() / w_eff.sum()
        ref_loss.backward()

        probs = torch.softmax(logits.detach(), dim=-1)
        ref_ent = -(probs * torch.log_softmax(logits.detach(), dim=-1)).sum(dim=-1) * valid

        self.assertAlmostEqual(float(res["loss"].item()), float(ref_loss.item()), places=5)
        self.assertLess(float((res["per_token_entropy"] - ref_ent).abs().max().item()), 1e-5)
        self.assertLess(float((gu_chunk - u_ref.grad).abs().max().item()), 1e-5)
        self.assertLess(float((gw_chunk - w_ref.grad).abs().max().item()), 1e-5)

        # 1c. Bus ABI weight decay exemption (exact wd=0 on ABI rows even when embed_tokens has wd=0.1!)
        abi_start = 240
        opt = torch.optim.AdamW([{"params": [trunk.embed_tokens.weight], "lr": 0.1, "weight_decay": 0.5}])
        exemptor = exempt_bus_abi_weight_decay(trunk, opt, abi_start=abi_start, vocab_size=256)
        pre_abi = trunk.embed_tokens.weight.detach()[abi_start:].clone()
        pre_active = trunk.embed_tokens.weight.detach()[:abi_start].clone()
        init_rms = float(torch.sqrt(pre_abi.pow(2).mean()).item())

        # Zero gradient step: active rows MUST decay by (1 - lr*wd), ABI rows MUST stay exact!
        trunk.embed_tokens.weight.grad = torch.zeros_like(trunk.embed_tokens.weight)
        exemptor.pre_step()
        opt.step()
        exemptor.post_step()

        post_abi = trunk.embed_tokens.weight.detach()[abi_start:]
        post_active = trunk.embed_tokens.weight.detach()[:abi_start]
        self.assertLess(float((post_abi - pre_abi).abs().max().item()), 1e-6)
        self.assertGreater(float((post_active - pre_active).abs().mean().item()), 1e-4)
        health = check_bus_abi_norm_health(trunk, init_rms, abi_start=abi_start)
        self.assertTrue(health["passed"])

    # ------------------------------------------------------------------
    # 2. Arm B: S3-1B Cold-Row Adaptive LR + <lat_slot> Guard + Counterfactual
    # ------------------------------------------------------------------
    def test_02_arm_b_cold_row_engram_lr_and_counterfactual(self) -> None:
        trunk, engram = _make_tiny_trunk_and_engram(vocab_size=256, seed=21)
        lat_id = trunk.config.lat_slot_token_id
        ctrl = ColdRowEngramLRController.from_engram(engram, lat_slot_token_id=lat_id)
        self.assertEqual(ctrl.gpu_vram_bytes(), 0)

        # Exact formula check: min(4.0, sqrt(16 / (c_r + 1)))
        c_test = torch.tensor([0, 3, 15, 64, 255], dtype=torch.uint8)
        mults = ctrl.lr_multiplier_for_counts(c_test).tolist()
        self.assertAlmostEqual(mults[0], 4.0, places=5)
        self.assertAlmostEqual(mults[1], 2.0, places=5)
        self.assertAlmostEqual(mults[2], 1.0, places=5)
        self.assertAlmostEqual(mults[4], 1.0, places=5)

        # Verify cold row gets larger step than warm row & <lat_slot> never written!
        x = torch.tensor([[10, 11, 12, lat_id, 14, 15, 16, 17]], dtype=torch.int64)
        engram.unigram.weight_i8[lat_id].zero_()
        e_out = engram(x, update_bloom=True, lat_slot_token_id=lat_id)
        self.assertEqual(float(e_out[0, 3].abs().sum().item()), 0.0)
        loss = e_out.pow(2).sum()
        loss.backward()
        info = ctrl.step_engram(engram, lr=0.05, stochastic_rounding=True)
        self.assertGreater(info["ngram_updated"], 0)
        self.assertGreater(info["mean_cold_lr_mult"], 1.5)
        self.assertEqual(ctrl.lat_slot_write_violations, 0)
        self.assertEqual(int(engram.unigram.weight_i8[lat_id].abs().sum().item()), 0)

        # Counterfactual Engram test (Correct / Null / Shuffled) with planted factual signal
        torch.manual_seed(22)
        x_cf = torch.randint(5, 120, (2, 16), dtype=torch.int64)
        y_cf = torch.randint(5, 120, (2, 16), dtype=torch.int64)
        # Train Engram briefly on (x_cf, y_cf) with frozen trunk so normal retrieval genuinely reduces NLL
        trunk.eval()
        for p in trunk.parameters():
            p.requires_grad = False
        # Ensure tier1_engram_proj is non-zero orthogonal so Engram signal enters trunk
        with torch.no_grad():
            torch.nn.init.orthogonal_(trunk.tier1_engram_proj.weight, gain=2.0)
        for _ in range(15):
            engram.zero_sparse_grad()
            e_t = engram(x_cf, update_bloom=True, lat_slot_token_id=lat_id)
            u_o, _ = trunk.forward_hidden(x_cf, num_loops=1, e_tier1=e_t)
            ce = F.cross_entropy(F.linear(u_o, trunk.embed_tokens.weight).reshape(-1, 256), y_cf.reshape(-1))
            ce.backward()
            ctrl.step_engram(engram, lr=0.15, stochastic_rounding=True)

        cf_res = eval_engram_counterfactual(trunk, engram, [(x_cf, y_cf)], device=torch.device("cpu"), num_loops=1)
        self.assertGreater(cf_res["delta_correct"], cf_res["delta_shuffle"])
        self.assertTrue(cf_res["true_factual_lookup"])

    # ------------------------------------------------------------------
    # 3. Arm C: Zero Bayes-Tilt Causal W_ctx + S3 hit_mask Lift + Static % 64 Skip
    # ------------------------------------------------------------------
    def test_03_arm_c_causal_zpd_zero_bayes_tilt_and_prehead_skip(self) -> None:
        torch.manual_seed(31)
        bsz, seq_len = 2, 40
        loss_a = torch.rand(bsz, seq_len) * 3.0 + 0.5
        ent_a = torch.rand(bsz, seq_len) * 1.5 + 0.2
        tgt = torch.randint(5, 200, (bsz, seq_len))

        # 3a. Strict causality (ZERO Bayes tilt): perturbing loss at ANY interior position t_probe
        #     MUST NOT change W_ctx at positions <= t_probe (strictly F_{<t}-measurable)!
        loss_b = loss_a.clone()
        t_probe = 15
        loss_b[:, t_probe] = 12.0  # Massive target surprise at interior position t=15
        cfg_pure = CausalZPDConfig(use_token_bandpass=False, enable_prehead_skip=False)
        out_a = compute_causal_zpd_weights(loss_a, ent_a, tgt, config=cfg_pure, step=1)
        out_b = compute_causal_zpd_weights(loss_b, ent_a, tgt, config=cfg_pure, step=1)
        self.assertEqual(
            float((out_a["w_ctx"][:, : t_probe + 1] - out_b["w_ctx"][:, : t_probe + 1]).abs().max().item()),
            0.0,
            "W_ctx leaked current target loss_t (violating zero Bayes tilt!)",
        )

        # 3b. S3-1B hit_mask == 1 lifts upper noise cap 6.0 -> 8.5 nats!
        loss_rare = torch.full((1, 16), 7.5)
        ent_rare = torch.full((1, 16), 1.0)
        tgt_rare = torch.randint(5, 200, (1, 16))
        hit_off = torch.zeros((1, 16), dtype=torch.bool)
        hit_on = torch.ones((1, 16), dtype=torch.bool)
        r_off = compute_causal_zpd_weights(loss_rare, ent_rare, tgt_rare, engram_hit_mask=hit_off, step=2)
        r_on = compute_causal_zpd_weights(loss_rare, ent_rare, tgt_rare, engram_hit_mask=hit_on, step=2)
        self.assertAlmostEqual(float(r_off["c_max"].mean().item()), 6.0, places=4)
        self.assertAlmostEqual(float(r_on["c_max"].mean().item()), 8.5, places=4)
        self.assertGreater(float(r_on["w_tok"].mean().item()), float(r_off["w_tok"].mean().item()))

        # 3c. Audit slice gets exact weight 1.0 & pre-head skip pads gathered indices to % 64!
        trunk, _ = _make_tiny_trunk_and_engram(vocab_size=256, seed=32)
        x = torch.randint(5, 200, (2, 48))
        y = torch.randint(5, 200, (2, 48))
        u_out, _ = trunk.forward_hidden(x, num_loops=1)
        # Force half of positions to be confident mastered trivial tokens (loss < 0.30, H < 0.45)
        with torch.no_grad():
            for b in range(2):
                for s in range(0, 24):
                    e_dir = F.normalize(trunk.embed_tokens.weight.data[y[b, s]], dim=-1)
                    u_out.data[b, s] = e_dir * 500.0
        u_req = u_out.detach().clone().requires_grad_(True)
        zpd_out = causal_zpd_selective_ce_loss(
            u_req, trunk.embed_tokens.weight, y, token_ids=x, chunk_size=32, step=5
        )
        self.assertEqual(zpd_out["gathered_indices"].shape[0] % 64, 0)
        self.assertGreater(zpd_out["skipped_frac"], 0.10)
        audit_m = zpd_out["zpd_info"]["audit_mask"]
        if bool(audit_m.any().item()):
            self.assertTrue(torch.allclose(zpd_out["zpd_info"]["weights"][audit_m], torch.ones_like(zpd_out["zpd_info"]["weights"][audit_m])))
        zpd_out["loss"].backward()
        self.assertTrue(bool(torch.isfinite(u_req.grad).all().item()))

    # ------------------------------------------------------------------
    # 4. Arm D: D1 Sequence-Bucketed R + D2 Static-Quota Token-Variable R
    # ------------------------------------------------------------------
    def test_04_arm_d1_and_d2_loop_compute_routing(self) -> None:
        # 4a. D1 exact E[R] = 2.68 and clamped per-depth grad scaling [0.5, 2.0]
        d1 = SequenceBucketedRController(seed=41)
        self.assertAlmostEqual(d1.expected_mean_r(), 2.68, places=6)
        d1.set_pillar_thresholds("stem", q_easy=1.5, q_med=2.8)
        r_easy, b_easy = d1.sample_r("stem", 0.9, step=1)
        r_hard, b_hard = d1.sample_r("stem", 3.5, step=2)
        self.assertEqual(b_easy, "easy")
        self.assertIn(r_easy, (1, 2))
        self.assertEqual(b_hard, "hard")
        self.assertIn(r_hard, (2, 4, 8, 16))

        d1.update_depth_grad_rms(1, 1.0)
        d1.update_depth_grad_rms(16, 100.0)
        s16 = d1.get_depth_grad_scale(16)
        self.assertGreaterEqual(s16, 0.5)
        self.assertLessEqual(s16, 2.0)

        # 4b. D2 Static-Quota Token-Variable R: E[R] == 2.15, every loop % 64, finite grads!
        trunk, engram = _make_tiny_trunk_and_engram(vocab_size=256, use_adarms=True, seed=42)
        router = StaticQuotaTokenVariableRRouter(hidden_size=trunk.config.hidden_size, max_loops=8)
        self.assertAlmostEqual(router.expected_mean_r, 2.15, places=5)

        x = torch.randint(5, 200, (2, 48))
        y = torch.randint(5, 200, (2, 48))
        e_t1 = engram(x, update_bloom=False)
        d2_out = forward_trunk_token_variable_r(trunk, router, x, e_tier1=e_t1, truncated_bptt_k=4)
        for r_idx, p_idx in enumerate(d2_out["plan"]["loop_padded_indices"]):
            self.assertEqual(
                p_idx.shape[0] % 64,
                0,
                f"D2 loop r={r_idx} produced ragged tensor length {p_idx.shape[0]}!",
            )
        ce_res = chunked_factorized_ce_with_zloss_and_entropy(
            d2_out["u_out"], trunk.embed_tokens.weight, y, chunk_size=32, z_loss_weight=0.0
        )
        aux = router.compute_router_aux_loss(
            d2_out["ponder_scores"], d2_out["delta_h_core_norm"], ce_res["per_token_loss"]
        )
        total = ce_res["loss"] + 0.01 * aux
        total.backward()
        self.assertTrue(bool(torch.isfinite(router.scorer.weight.grad).all().item()))
        self.assertGreater(float(router.scorer.weight.grad.abs().sum().item()), 0.0)

    # ------------------------------------------------------------------
    # 5. Arm E: 33.3% Pre-Head Gathered Post-Coda MTP-2 (0 <eod>/<lat_slot> leak)
    # ------------------------------------------------------------------
    def test_05_arm_e_gathered_post_coda_mtp2(self) -> None:
        # 5a. Parameter budget on H=2304 (~15.93M!)
        head_500m = GatheredPostCodaMTP2Head(hidden_size=2_304)
        p_cnt = head_500m.parameter_count()
        self.assertGreater(p_cnt, 15_800_000)
        self.assertLess(p_cnt, 16_200_000)

        # 5b. Strict exclusion of <eod> crossings & <lat_slot>, static % 64 gather, shared Arm C buffer
        trunk, _ = _make_tiny_trunk_and_engram(vocab_size=256, seed=51)
        eod_id = trunk.config.eod_token_id
        lat_id = trunk.config.lat_slot_token_id
        mtp = GatheredPostCodaMTP2Head(hidden_size=trunk.config.hidden_size, lambda_mtp=0.20)

        x = torch.randint(5, 180, (2, 48))
        x[0, 10] = eod_id
        x[0, 20:24] = lat_id
        y = torch.roll(x, shifts=-1, dims=1)
        y[:, -1] = -100

        elig, _, _ = mtp.build_eligibility_mask(x, y, eod_token_id=eod_id, lat_slot_token_id=lat_id)
        # Position 9 has x[10]=eod, position 10 is eod -> BOTH must be excluded!
        self.assertFalse(bool(elig[0, 9].item()))
        self.assertFalse(bool(elig[0, 10].item()))
        # Position 19 has x[20]=lat_slot, positions 20..23 are lat_slot -> ALL excluded!
        for p in range(19, 24):
            self.assertFalse(bool(elig[0, p].item()))
        # Last position S-1 has no t+2 target -> excluded!
        self.assertFalse(bool(elig[0, -1].item()))

        u_out, _, diag = trunk.forward_hidden(
            x, num_loops=2, return_diagnostics=True, return_coda_hidden=True
        )
        zpd_out = causal_zpd_selective_ce_loss(u_out, trunk.embed_tokens.weight, y, token_ids=x, chunk_size=32)
        mtp_out = mtp.forward_loss(
            diag["h_coda"],
            trunk,
            x,
            y,
            per_token_loss=zpd_out["per_token_loss"],
            shared_gather_indices=zpd_out["gathered_indices"],
            chunk_size=32,
        )
        self.assertEqual(mtp_out["gathered_len"] % 64, 0)
        # Verify EVERY valid gathered position respects eligibility (0 <eod>/<lat_slot> leakage!)
        valid_g = mtp_out["gathered_indices"][mtp_out["gathered_valid_mask"]]
        self.assertTrue(bool(elig.reshape(-1)[valid_g].all().item()))

        (zpd_out["loss"] + mtp_out["loss"]).backward()
        self.assertTrue(bool(torch.isfinite(mtp.w_gate.weight.grad).all().item()))
        self.assertGreater(float(mtp.w_gate.weight.grad.abs().sum().item()), 0.0)

    # ------------------------------------------------------------------
    # 6. Arm F1: Prefix-Masked <lat_slot> Bottleneck & Probe
    # ------------------------------------------------------------------
    def test_06_arm_f1_prefix_masked_lat_slot_bottleneck(self) -> None:
        trunk, engram = _make_tiny_trunk_and_engram(vocab_size=256, seed=61)
        eod_id = trunk.config.eod_token_id
        lat_id = trunk.config.lat_slot_token_id

        # Doc 0: [prefix 0..9] [<lat_slot> 10..13] [cont 14..23] [<eod> 24] [Doc 1 25..31]
        x = torch.randint(5, 180, (2, 32))
        x[:, 10:14] = lat_id
        x[:, 24] = eod_id
        y = torch.roll(x, shifts=-1, dims=1)
        y[:, 24] = -100
        y[:, -1] = -100

        mask, info = build_prefix_masked_lat_slot_mask(
            x,
            lat_slot_token_id=lat_id,
            eod_token_id=eod_id,
            doc_apply_prob=1.0,
            prefix_mask_prob=0.75,
            seed=61,
        )
        self.assertEqual(info["docs_masked"], 2)
        self.assertGreater(info["prefix_pairs_masked"], 0)
        # Diagonal always True
        diag_idx = torch.arange(32)
        self.assertTrue(bool(mask[:, 0, diag_idx, diag_idx].all().item()))
        # <lat_slot> (10..13) MUST attend to 100% of prefix (0..9)!
        self.assertTrue(bool(mask[:, 0, 10:14, 0:10].all().item()))
        # Continuation (14..23) MUST attend to 100% of <lat_slot> (10..13)!
        self.assertTrue(bool(mask[:, 0, 14:24, 10:14].all().item()))
        # Continuation (14..23) MUST mask out a large fraction of direct prefix (0..9)!
        direct_pre_rate = float(mask[:, 0, 14:24, 0:10].float().mean().item())
        self.assertLess(direct_pre_rate, 0.60)
        # Doc 1 (25..31) MUST NEVER attend to Doc 0 (0..24)!
        self.assertFalse(bool(mask[:, 0, 25:32, 0:25].any().item()))

        probe = eval_lat_slot_bottleneck_probe(trunk, engram, [(x, y)], device=torch.device("cpu"), num_loops=2)
        self.assertGreater(probe["continuation_tokens"], 0)
        self.assertTrue(math.isfinite(probe["bottleneck_gain_nats"]))

    # ------------------------------------------------------------------
    # 7. Statistical Rigor + End-to-End Tournament (0 vs ABC, ACE, ABCD)
    # ------------------------------------------------------------------
    def test_07_bootstrap_ci_efficiency_gates_and_end_to_end_tournament(self) -> None:
        # 7a. Paired document-clustered bootstrap CI
        base_docs = [3.0 + 0.1 * (i % 5) for i in range(40)]
        cand_win = [v - 0.05 for v in base_docs]
        toks = [128] * 40
        ci_win = paired_doc_cluster_bootstrap_ci(base_docs, cand_win, toks, n_bootstrap=1000, seed=71)
        self.assertTrue(ci_win["significant_positive"])
        self.assertGreater(ci_win["ci_low"], 0.04)

        ci_null = paired_doc_cluster_bootstrap_ci(base_docs, base_docs, toks, n_bootstrap=1000, seed=71)
        self.assertFalse(ci_null["significant_positive"])

        # 7b. All-in wall-clock efficiency W exact arithmetic
        eff = compute_all_in_wall_clock_efficiency(
            s_tok=1.5, n_c=200_000_000, r_0=25_000.0, r_c=25_000.0, t_prep_sec=4000.0
        )
        # t_base_equiv = 1.5 * 8000 = 12000s; t_all_in = 8000 + 4000 = 12000s => W == 1.000
        self.assertAlmostEqual(eff["wall_clock_efficiency_W"], 1.0, places=5)

        # 7c. Universal Hard Veto Gate enforcement
        base_m = {
            "overall_nll": 2.50,
            "rare_entity_nll": 4.00,
            "top1_hard_nll": 5.00,
            "top5_hard_nll": 4.20,
            "g_deep": 0.10,
            "pillars": {"programming": 1.70, "stem": 2.20, "prose": 3.10, "c_masked": 1.50},
        }
        bad_vram = dict(base_m, overall_nll=2.40, peak_reserved_gib=30.5, num_alloc_retries=0)
        g_bad = evaluate_tournament_gates("bad_vram", base_m, bad_vram)
        self.assertEqual(g_bad["decision"], "KILL_VETO")

        good_win = dict(
            base_m,
            overall_nll=2.48,
            peak_reserved_gib=27.5,
            num_alloc_retries=0,
            bootstrap_ci={"significant_positive": True},
        )
        g_good = evaluate_tournament_gates("good_win", base_m, good_win)
        self.assertEqual(g_good["decision"], "KEEP")

        # 7d. End-to-End tiny_cpu_test tournament run: Arm 0 vs ABC, ACE, ABCD!
        tmp = Path(tempfile.mkdtemp(prefix="core0_fm_tourney_cpu_"))
        try:
            shard_dir = _make_synthetic_shard_tree(tmp / "shards", vocab_size=256)
            work_dir = tmp / "work"
            args = tourney_parse_args(
                [
                    "--arm", "0,ABC,ACE,ABCD",
                    "--shard-dir", str(shard_dir),
                    "--work-dir", str(work_dir),
                    "--preset", "tiny_cpu_test",
                    "--vocab-size", "256",
                    "--micro-batch-size", "2",
                    "--seq-len", "32",
                    "--grad-accum-steps", "2",
                    "--chunk-ce-size", "32",
                    "--eval-seq-len", "32",
                    "--eval-batch-size", "2",
                    "--max-eval-tokens-per-pillar", "256",
                    "--eval-r-values", "1,2,4",
                    "--wall-clock-seconds", "300",
                    "--max-steps", "2",
                    "--milestone-interval-sec", "0",
                    "--iso-token-checkpoint", "128",
                    "--ema-start-after-tokens", "0",
                    "--ema-update-every-steps", "1",
                    "--force-cpu",
                    "--seed", "2026",
                ]
            )
            out = run_tournament(args)
            sb = out["scoreboard"]
            for arm_k in ("0", "ABC", "ACE", "ABCD"):
                self.assertIn(arm_k, sb["arms"])
                self.assertEqual(out["arm_results"][arm_k]["nan_count"], 0)
                self.assertEqual(out["arm_results"][arm_k]["ema_gpu_vram_bytes"], 0)
                self.assertEqual(out["arm_results"][arm_k]["cold_row_gpu_vram_bytes"], 0)
            self.assertIsNotNone(out["arm_results"]["ABC"]["ema_fast_eval"])
            self.assertIsNotNone(out["arm_results"]["ABC"]["ema_slow_eval"])
            self.assertTrue((work_dir / "tournament_scoreboard.json").is_file())
            self.assertTrue((work_dir / "tournament_scoreboard.md").is_file())
            self.assertTrue((work_dir / "arm_0" / "milestones" / "iso_tokens_128" / "milestone_state.pt").is_file())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # ------------------------------------------------------------------
    # 8. Track 2: Sidecar Mini-Tournament (S0, SA, SB, SC, SD, SA+SB+SC+SD,
    #    2-Sidecar Pair Drift, and 1.5B Optimizer VRAM Trap Detector)
    # ------------------------------------------------------------------
    def test_08_track2_sidecar_arms_pair_drift_and_vram_estimator(self) -> None:
        trunk, _ = _make_tiny_trunk_and_engram(vocab_size=256, seed=81)
        trunk.freeze_for_sidecar()

        torch.manual_seed(82)
        dom_batches = [
            (torch.randint(5, 120, (2, 32)), torch.randint(5, 120, (2, 32)))
            for _ in range(3)
        ]
        neg_batches = [
            (torch.randint(120, 240, (2, 32)), torch.randint(120, 240, (2, 32)))
            for _ in range(2)
        ]

        # 8a. SA 4-Block Graft: step-0 drift < 0.0005 nats AND full-rank step-1 grads to ALL 4 blocks!
        sa_sc = Core0FourBlockGraft(trunk, alpha_bus=1e-2, zero_init_out=False, seed=82)
        s0_sc = Core0FourBlockGraft.create_zero_init_control(trunk, seed=82)
        d0_sa = verify_graft_step0_drift(trunk, sa_sc, dom_batches[0][0], dom_batches[0][1], chunk_ce_size=32)
        d0_s0 = verify_graft_step0_drift(trunk, s0_sc, dom_batches[0][0], dom_batches[0][1], chunk_ce_size=32)
        self.assertTrue(d0_sa["passed"], f"SA step-0 drift exceeded 0.0005 nats: {d0_sa}")
        self.assertAlmostEqual(d0_s0["abs_step0_drift_nats"], 0.0, places=6)

        # Verify step-0 gradient reaches ALL 4 grafted core blocks in SA (unlike zero-init S0!)
        from core0_lab.sidecar_forge.sidecar_arch import forward_frozen_trunk_with_sidecar

        out_sa = forward_frozen_trunk_with_sidecar(trunk, dom_batches[0][0], sidecar=sa_sc, num_loops=2)
        loss_sa = F.cross_entropy(F.linear(out_sa["u_out"], trunk.embed_tokens.weight).reshape(-1, 256), dom_batches[0][1].reshape(-1))
        loss_sa.backward()
        for s_name in sa_sc.socket_names:
            blk_grad = sum(
                float(p.grad.abs().sum().item())
                for p in sa_sc.sockets[s_name].block.parameters()
                if p.grad is not None
            )
            self.assertGreater(blk_grad, 0.0, f"SA grafted block {s_name} got 0 step-0 grad!")

        # 8b. SB chunked full-vocab KL exact parity vs dense PyTorch KL + dual penalty + alpha calib
        u_s = torch.randn(2, 16, trunk.config.d_emb)
        u_b = torch.randn(2, 16, trunk.config.d_emb)
        kl_chunk = float(chunked_full_vocab_kl_loss(u_s, u_b, trunk.embed_tokens.weight, chunk_size=7).item())
        z_s = F.linear(u_s.float(), trunk.embed_tokens.weight.float())
        z_b = F.linear(u_b.float(), trunk.embed_tokens.weight.float())
        p_b = F.softmax(z_b, dim=-1)
        kl_dense = float((p_b * (F.log_softmax(z_b, dim=-1) - F.log_softmax(z_s, dim=-1))).sum(dim=-1).mean().item())
        self.assertAlmostEqual(kl_chunk, kl_dense, places=5)

        sb_ctrl = LowReplayAnchorSilence(replay_ratio=0.05, target_drift_nats=0.005)
        lam_before = sb_ctrl.lambda_kl
        lam_after = sb_ctrl.update_dual_penalty(0.020)  # Above 0.005 target -> must increase penalty!
        self.assertGreater(lam_after, lam_before)
        alpha_cal = sb_ctrl.calibrate_posthoc_scalar_gain(
            {"suite1": u_b}, {"suite1": u_s}, trunk.embed_tokens.weight, max_worst_kl_nats=0.005, chunk_size=16
        )
        self.assertLessEqual(alpha_cal["worst_suite_kl_nats"], 0.005)

        # 8c. Run ALL Track-2 arms: S0, SA, SB, SC, SD, SA+SB+SC+SD!
        arm_runs = {}
        for s_arm in ("S0", "SA", "SB", "SC", "SD", "SA+SB+SC+SD"):
            res = run_sidecar_tournament_arm(
                s_arm,
                trunk,
                dom_batches,
                neg_batches,
                num_steps=3,
                tier2_rows_per_head=128,
                chunk_ce_size=32,
                seed=82,
            )
            arm_runs[s_arm] = res
            self.assertTrue(math.isfinite(res["final_in_domain_nll"]))
            self.assertTrue(math.isfinite(res["off_domain_full_kl_nats"]))

        # Verify SC pre-seeded rows BEFORE Step 1 and SD in SA+SB+SC+SD ran strictly AFTER SC!
        self.assertGreater(arm_runs["SC"]["sc_preseed"]["preseeded_unigram_rows"], 0)
        self.assertTrue(arm_runs["SA+SB+SC+SD"]["sd_computed_after_sc"])

        # Verify SD causal W_ctx has exact ZERO Bayes tilt at interior position t=12!
        sd_focus = SafeCausalResidualFocus()
        l0_sd = torch.rand(2, 24) * 3.0 + 0.5
        h0_sd = torch.rand(2, 24) * 1.2 + 0.2
        y_sd = torch.randint(5, 200, (2, 24))
        l0_sd_pert = l0_sd.clone()
        l0_sd_pert[:, 12] = 10.0
        w_sd_a = sd_focus.compute_weights(l0_sd, h0_sd, y_sd, use_token_bandpass=False)["w_ctx"]
        w_sd_b = sd_focus.compute_weights(l0_sd_pert, h0_sd, y_sd, use_token_bandpass=False)["w_ctx"]
        self.assertEqual(float((w_sd_a[:, :13] - w_sd_b[:, :13]).abs().max().item()), 0.0)

        # 8d. 2-Sidecar Pair Worst-Suite Off-Domain Drift Evaluator (solo + pair!)
        sc_a = Core0FourBlockGraft(trunk, alpha_bus=1e-2, seed=91)
        sc_b = Core0FourBlockGraft(trunk, alpha_bus=1e-2, seed=92)
        pair_eval = evaluate_sidecar_pair_worst_suite_drift(
            trunk,
            sc_a,
            sc_b,
            {"suite_prose": neg_batches[:1], "suite_stem": neg_batches[1:]},
            chunk_ce_size=32,
            max_worst_drift_nats=0.006,
        )
        self.assertTrue(pair_eval["passed_multi_sidecar_gate"], f"Pair drift failed: {pair_eval}")
        self.assertLessEqual(pair_eval["worst_pair_kl_nats"], 0.006)

        # 8e. Explicit 228M vs 1.5B Optimizer-State VRAM Budget Trap Detector!
        v228_3090 = estimate_sidecar_vram_budget("228m_a28m", world_size=1, zero1=False, gpu_vram_gib=24.0)
        v15b_3090_unsharded = estimate_sidecar_vram_budget("1_5b_a100m", world_size=1, zero1=False, gpu_vram_gib=24.0)
        v15b_r9700_unsharded = estimate_sidecar_vram_budget("1_5b_a100m", world_size=1, zero1=False, gpu_vram_gib=32.0)
        v15b_r9700_2gpu_z1 = estimate_sidecar_vram_budget("1_5b_a100m", world_size=2, zero1=True, gpu_vram_gib=32.0)

        self.assertTrue(v228_3090["fits_ceiling"])
        self.assertFalse(v15b_3090_unsharded["fits_ceiling"])
        self.assertTrue(v15b_3090_unsharded["optimizer_vram_trap_detected"])
        self.assertGreater(v15b_3090_unsharded["sidecar_params_grads_opt_gib"], 22.0)
        self.assertFalse(v15b_r9700_unsharded["fits_ceiling"])
        self.assertTrue(v15b_r9700_2gpu_z1["fits_ceiling"])

    # ------------------------------------------------------------------
    # 9. Barron et al. (arXiv:2610.31642v3, Eq. 9) Cancellation-Free KL
    #    Improve-Then-Test-Both vs Standard KL & FP64 Ground Truth
    # ------------------------------------------------------------------
    def test_09_barron_cancellation_free_kl_and_arm_sb_integration(self) -> None:
        torch.manual_seed(2026)

        def _fp64_exact_kl_and_grad(z_s_f32: torch.Tensor, z_t_f32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            z_s64 = z_s_f32.detach().to(torch.float64).requires_grad_(True)
            z_t64 = z_t_f32.detach().to(torch.float64)
            log_p64 = F.log_softmax(z_t64, dim=-1)
            p64 = log_p64.exp()
            log_q64 = F.log_softmax(z_s64, dim=-1)
            kl64 = (p64 * (log_p64 - log_q64)).sum(dim=-1)
            (g64,) = torch.autograd.grad(kl64.sum(), z_s64)
            return kl64.detach(), g64.detach()

        def _std_fp32_kl_and_grad(z_s_f32: torch.Tensor, z_t_f32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            z_s = z_s_f32.detach().clone().requires_grad_(True)
            log_p = F.log_softmax(z_t_f32.detach(), dim=-1)
            p = log_p.exp()
            log_q = F.log_softmax(z_s, dim=-1)
            kl = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
            (g,) = torch.autograd.grad(kl.sum(), z_s)
            return kl.detach(), g.detach()

        def _barron_asis_fp32_kl_and_grad(z_s_f32: torch.Tensor, z_t_f32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            # External As-Is (Barron Eq. 9 verbatim with sum(p * expm1(d)) & p*(log_p - log_q) fwd)
            z_s = z_s_f32.detach().float()
            z_t = z_t_f32.detach().float()
            log_q = cancellation_free_log_softmax(z_s)
            log_p = cancellation_free_log_softmax(z_t)
            q = torch.exp(log_q)
            p = torch.exp(log_p)
            delta = z_s - z_t
            d = delta - (p * delta).sum(dim=-1, keepdim=True)
            s_lr = d - torch.log1p((p * torch.expm1(d)).sum(dim=-1, keepdim=True).clamp_min(0.0))
            u = torch.where(s_lr.abs() < 1.0, p * torch.expm1(s_lr), q - p)
            g = u - q * u.sum(dim=-1, keepdim=True)
            kl = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
            return kl, g

        def _cf_fp32_kl_and_grad(z_s_f32: torch.Tensor, z_t_f32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            z_s = z_s_f32.detach().clone().requires_grad_(True)
            kl = cancellation_free_kl_div(z_s, z_t_f32.detach())
            (g,) = torch.autograd.grad(kl.sum(), z_s)
            return kl.detach(), g.detach()

        # 9a. Exact z_S == z_T: assert exact 0.0 max gradient norm AND exact 0.0 forward KL!
        z_eq = torch.randn(8, 2048, dtype=torch.float32) * 3.0
        z_eq[:, 0] += 20.0  # Include confident margin regime where F.log_softmax collapses!
        kl_std_eq, g_std_eq = _std_fp32_kl_and_grad(z_eq, z_eq)
        kl_cf_eq, g_cf_eq = _cf_fp32_kl_and_grad(z_eq, z_eq)
        self.assertEqual(float(g_cf_eq.abs().max().item()), 0.0)
        self.assertEqual(float(kl_cf_eq.abs().max().item()), 0.0)

        # 9b. Tiny perturbation z_S = z_T + 1e-7 * noise (FP32 vs FP64 exact ground truth)
        #     Compare Baseline (Standard) -> External As-Is -> Our Improved cancellation_free_kl_div
        z_t_tiny = torch.randn(16, 1024, dtype=torch.float32) * 2.0
        eps_noise = torch.randn_like(z_t_tiny) * 1e-7
        z_s_tiny = z_t_tiny + eps_noise

        kl_ref_tiny, g_ref_tiny = _fp64_exact_kl_and_grad(z_s_tiny, z_t_tiny)
        kl_std_tiny, g_std_tiny = _std_fp32_kl_and_grad(z_s_tiny, z_t_tiny)
        kl_asis_tiny, g_asis_tiny = _barron_asis_fp32_kl_and_grad(z_s_tiny, z_t_tiny)
        kl_cf_tiny, g_cf_tiny = _cf_fp32_kl_and_grad(z_s_tiny, z_t_tiny)

        g_ref_norm = float(g_ref_tiny.norm().item())
        std_rel_l2 = float((g_std_tiny.double() - g_ref_tiny).norm().item()) / g_ref_norm
        asis_rel_l2 = float((g_asis_tiny.double() - g_ref_tiny).norm().item()) / g_ref_norm
        cf_rel_l2 = float((g_cf_tiny.double() - g_ref_tiny).norm().item()) / g_ref_norm
        cf_sum_g_max = float(g_cf_tiny.sum(dim=-1).abs().max().item())
        std_sum_g_max = float(g_std_tiny.sum(dim=-1).abs().max().item())

        # Independent FP64 exact forward KL for tiny d ~ 1e-7 (where even naive FP64
        # p*(log_p - log_q) suffers ~9% cancellation because KL ~ 4e-15 is ~18 FP64 ULPs!):
        # KL(p || q) = log1p(sum_j p_j (e^{d_j} - 1 - d_j)) = log1p(sum_j p_j (d_j^2/2 + d_j^3/6 + O(d^4))).
        p64_tiny = F.softmax(z_t_tiny.double(), dim=-1)
        delta64_tiny = z_s_tiny.double() - z_t_tiny.double()
        d64_tiny = delta64_tiny - (p64_tiny * delta64_tiny).sum(dim=-1, keepdim=True)
        kl_exact64_tiny = torch.log1p(
            (p64_tiny * (0.5 * d64_tiny.pow(2) + (1.0 / 6.0) * d64_tiny.pow(3))).sum(dim=-1)
        )
        kl_exact_norm = float(kl_exact64_tiny.norm().item())
        std_kl_rel = float((kl_std_tiny.double() - kl_exact64_tiny).norm().item()) / kl_exact_norm
        asis_kl_rel = float((kl_asis_tiny.double() - kl_exact64_tiny).norm().item()) / kl_exact_norm
        naive64_kl_rel = float((kl_ref_tiny - kl_exact64_tiny).norm().item()) / kl_exact_norm
        cf_kl_rel = float((kl_cf_tiny.double() - kl_exact64_tiny).norm().item()) / kl_exact_norm

        self.assertLess(cf_rel_l2, 1e-3, f"CF grad rel L2 too high: {cf_rel_l2:.3e}")
        self.assertLess(cf_sum_g_max, 1e-12, f"CF |sum(g)| too high: {cf_sum_g_max:.3e}")
        self.assertLess(cf_rel_l2 * 100.0, std_rel_l2, f"CF ({cf_rel_l2:.3e}) should beat std ({std_rel_l2:.3e}) decisively")
        # Our improved _expm1_minus_x forward KL in FP32 beats Standard, As-Is, AND even naive FP64!
        self.assertLess(cf_kl_rel, 1e-5, f"CF forward KL rel error too high: {cf_kl_rel:.3e}")
        self.assertLess(cf_kl_rel * 1000.0, naive64_kl_rel)
        self.assertLess(cf_kl_rel * 1000.0, asis_kl_rel)

        # 9c. Extreme large-margin |s_k| >= 1, confident m = 20.0, AND overflow-guard d > 88.7 regime!
        z_t_m20 = torch.zeros(4, 1024, dtype=torch.float32)
        z_t_m20[:, 0] = 20.0
        z_s_m20 = z_t_m20.clone()
        z_s_m20[:, 1] += 2.5  # |s_1| >= 1.0 in confident m=20 regime
        z_s_m20[:, 2] -= 2.5
        z_s_m20[:, 3] += 0.2  # |s_3| < 1.0 in confident m=20 regime
        kl_ref_m20, g_ref_m20 = _fp64_exact_kl_and_grad(z_s_m20, z_t_m20)
        kl_std_m20, g_std_m20 = _std_fp32_kl_and_grad(z_s_m20, z_t_m20)
        kl_cf_m20, g_cf_m20 = _cf_fp32_kl_and_grad(z_s_m20, z_t_m20)

        self.assertTrue(bool(torch.isfinite(kl_cf_m20).all().item()))
        self.assertTrue(bool(torch.isfinite(g_cf_m20).all().item()))
        m20_sum_g = float(g_cf_m20.sum(dim=-1).abs().max().item())
        m20_cf_rel = float((g_cf_m20.double() - g_ref_m20).norm().item()) / float(g_ref_m20.norm().item())
        m20_std_rel = float((g_std_m20.double() - g_ref_m20).norm().item()) / float(g_ref_m20.norm().item())
        self.assertLess(m20_sum_g, 1e-6)
        self.assertLess(m20_cf_rel, 1e-4, f"m=20 CF grad rel err too high: {m20_cf_rel:.3e}")
        # Verify Standard collapses argmax logit grad at m=20 while CF stays exact!
        self.assertLess(m20_cf_rel * 100.0, m20_std_rel)

        # Extreme d > 88.7 overflow guard (where unguarded expm1(d) overflows FP32 to inf/NaN!)
        z_t_ovf = torch.zeros(2, 256, dtype=torch.float32)
        z_t_ovf[:, 0] = 20.0
        z_t_ovf[:, 1] = -100.0
        z_s_ovf = z_t_ovf.clone()
        z_s_ovf[:, 1] = 10.0  # delta_1 = +110.0 > 88.7!
        kl_ref_ovf, g_ref_ovf = _fp64_exact_kl_and_grad(z_s_ovf, z_t_ovf)
        kl_asis_ovf, g_asis_ovf = _barron_asis_fp32_kl_and_grad(z_s_ovf, z_t_ovf)
        kl_cf_ovf, g_cf_ovf = _cf_fp32_kl_and_grad(z_s_ovf, z_t_ovf)
        self.assertTrue(bool(torch.isfinite(kl_cf_ovf).all().item()))
        self.assertTrue(bool(torch.isfinite(g_cf_ovf).all().item()))
        ovf_sum_g = float(g_cf_ovf.sum(dim=-1).abs().max().item())
        ovf_rel = float((g_cf_ovf.double() - g_ref_ovf).norm().item()) / float(g_ref_ovf.norm().item())
        self.assertLess(ovf_sum_g, 1e-6)
        self.assertLess(ovf_rel, 1e-4)

        # Verify cancellation_free_log_softmax accuracy at m = 20.0 vs F.log_softmax collapse
        ls_ref = F.log_softmax(z_t_m20.double(), dim=-1)
        ls_cf = cancellation_free_log_softmax(z_t_m20)
        ls_std = F.log_softmax(z_t_m20, dim=-1)
        ls_std_rel = abs(float(ls_std[0, 0].item()) - float(ls_ref[0, 0].item())) / abs(float(ls_ref[0, 0].item()))
        ls_cf_rel = abs(float(ls_cf[0, 0].item()) - float(ls_ref[0, 0].item())) / abs(float(ls_ref[0, 0].item()))
        self.assertGreater(ls_std_rel, 0.10)  # Standard loses >10% precision on V=1024 @ m=20
        self.assertLess(ls_cf_rel, 1e-5)

        # Single runner-up at m = 20.0 -> sum_{j != max} exp(-20) = 2.06e-9 < 2^-24 -> total collapse!
        z_collapse = torch.tensor([[20.0, 0.0, -10.0, -10.0]], dtype=torch.float32)
        ls_col_ref = F.log_softmax(z_collapse.double(), dim=-1)
        ls_col_std = F.log_softmax(z_collapse, dim=-1)
        ls_col_cf = cancellation_free_log_softmax(z_collapse)
        self.assertEqual(float(ls_col_std[0, 0].item()), 0.0)  # Total Softmax Collapse to 0.0!
        ls_col_cf_rel = abs(float(ls_col_cf[0, 0].item()) - float(ls_col_ref[0, 0].item())) / abs(float(ls_col_ref[0, 0].item()))
        self.assertLess(ls_col_cf_rel, 1e-5)

        # 9d. LowReplayAnchorSilence (Arm SB) integration test:
        #     Zero-delta sidecar (p_theta == p_0) -> 0 NaNs, exact 0.0 KL, exact 0.0 anchor gradient!
        trunk, _ = _make_tiny_trunk_and_engram(vocab_size=256, seed=909)
        trunk.freeze_for_sidecar()
        zero_sc = Core0FourBlockGraft.create_zero_init_control(trunk, enable_relevance_gate=True, seed=909)
        sb_cf = LowReplayAnchorSilence(replay_ratio=0.05, target_drift_nats=0.005, cancellation_free_kl=True)
        sb_std = LowReplayAnchorSilence(replay_ratio=0.05, target_drift_nats=0.005, cancellation_free_kl=False)
        self.assertTrue(sb_cf.cancellation_free_kl)
        self.assertFalse(sb_std.cancellation_free_kl)

        from core0_lab.sidecar_forge.sidecar_arch import forward_frozen_trunk_with_sidecar

        toks_sb = torch.randint(5, 240, (2, 32), dtype=torch.int64)
        with torch.no_grad():
            u_base = forward_frozen_trunk_with_sidecar(trunk, toks_sb, sidecar=None, num_loops=2)["u_out"]
        zero_sc.zero_grad(set_to_none=True)
        u_stud = forward_frozen_trunk_with_sidecar(trunk, toks_sb, sidecar=zero_sc, num_loops=2)["u_out"]
        kl_sb = sb_cf.compute_full_vocab_kl_loss(
            u_stud, u_base, trunk.embed_tokens.weight, chunk_size=16, apply_lambda_kl=True
        )
        self.assertTrue(bool(torch.isfinite(kl_sb).item()))
        self.assertEqual(float(kl_sb.item()), 0.0)
        kl_sb.backward()
        max_sb_grad = 0.0
        for p in zero_sc.parameters():
            if p.grad is not None:
                self.assertTrue(bool(torch.isfinite(p.grad).all().item()))
                max_sb_grad = max(max_sb_grad, float(p.grad.abs().max().item()))
        self.assertEqual(max_sb_grad, 0.0)

        # Also verify non-zero perturbation on Arm SB produces finite, FP64-accurate anchor gradients
        sa_sc = Core0FourBlockGraft(trunk, alpha_bus=1e-2, zero_init_out=False, enable_relevance_gate=True, seed=909)
        sa_sc.zero_grad(set_to_none=True)
        u_sa = forward_frozen_trunk_with_sidecar(trunk, toks_sb, sidecar=sa_sc, num_loops=2)["u_out"]
        kl_sa_cf = sb_cf.compute_full_vocab_kl_loss(u_sa, u_base, trunk.embed_tokens.weight, chunk_size=16)
        kl_sa_std = sb_std.compute_full_vocab_kl_loss(u_sa.detach(), u_base, trunk.embed_tokens.weight, chunk_size=16)
        self.assertTrue(bool(torch.isfinite(kl_sa_cf).item()))
        self.assertTrue(bool(torch.isfinite(kl_sa_std).item()))
        kl_sa_cf.backward()
        sa_grad_norm = sum(float(p.grad.norm().item()) for p in sa_sc.parameters() if p.grad is not None)
        self.assertGreater(sa_grad_norm, 0.0)

        print(
            "\n[BARRON_KL_RECEIPT]"
            f"\n  exact_eq (m=20):       std_max_g={float(g_std_eq.abs().max().item()):.3e} | cf_max_g={float(g_cf_eq.abs().max().item()):.3e} | cf_kl={float(kl_cf_eq.abs().max().item()):.3e}"
            f"\n  tiny_1e-7 grad_rel_l2: std={std_rel_l2:.3e} | as_is={asis_rel_l2:.3e} | improved_cf={cf_rel_l2:.3e}"
            f"\n  tiny_1e-7 sum_g_max:   std={std_sum_g_max:.3e} | improved_cf={cf_sum_g_max:.3e}"
            f"\n  tiny_1e-7 kl_fwd_rel:  std={std_kl_rel:.3e} | as_is={asis_kl_rel:.3e} | naive_fp64={naive64_kl_rel:.3e} | improved_cf_fp32={cf_kl_rel:.3e}"
            f"\n  margin_m20 grad_rel:   std={m20_std_rel:.3e} | improved_cf={m20_cf_rel:.3e} | cf_sum_g={m20_sum_g:.3e}"
            f"\n  margin_m20 log_sm_rel: std_v1024_rel={ls_std_rel:.3e} | cf_v1024_rel={ls_cf_rel:.3e} | std_single_collapsed={float(ls_col_std[0, 0].item()):.1f} | cf_single_rel={ls_col_cf_rel:.3e}"
            f"\n  overflow_d110:         as_is_finite={bool(torch.isfinite(g_asis_ovf).all().item())} | cf_finite={bool(torch.isfinite(g_cf_ovf).all().item())} | cf_grad_rel={ovf_rel:.3e}"
            f"\n  arm_sb_zero_delta:     kl={float(kl_sb.item()):.3e} | max_param_grad={max_sb_grad:.3e} | sa_grad_norm={sa_grad_norm:.3e}",
            flush=True,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
