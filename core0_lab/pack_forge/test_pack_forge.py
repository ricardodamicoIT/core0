# SPDX-License-Identifier: Apache-2.0
"""Comprehensive CPU Unit & Adversarial Regression Suite for Core 0 Pack-Forge.

Proves all 7 Stage C1 / P0 requirements PLUS every adversarial regression
identified in the dual clean-context audits (Gemini Carbon High + Amazon Ergo 1.0):
  01. Exact step-0 identity (max |y - x| == 0.0) & non-zero step-1 W_down, W_up,
      W_gate, W_up_engram, and router gradients (P0-2: zero alpha=0 deadlock).
  02. Damped RMS (c = 1.0) vs standard RMSNorm(0) 1,000x Jacobian blowup,
      FP32 ema_sq decay under beta2=0.999 (Carbon P0-1), AND multi-step INT8
      counter-based SR update progress at max_abs >= 2.0 & lr = 1e-3 (Carbon P0-2).
  03. 2-bit saturating Bloom admission (count < 3 blocked, count >= 3 admitted)
      + 4-head x 8d collision resilience + padding valid_mask isolation (P0-3).
  04. Code-safe uint32_t[65,536] canonicalizer LUT: Foo != foo, operators/indents
      intact, explicit decoded_utf8 / sentencepiece / gpt2_byte_bpe handling
      (Ċ/ĉ never misclassified as alphabetic!), and negative token ID rejection.
  05. Turn-scoped Tier-2 e_pack -> bounded e_null override (including e_null
      backward grads + DDP anchor) while Tier-1 remains bit-identical (P0-4).
  06. QAT STE + scale overflow/NaN rejection + invalid nibble 15 rejection +
      chunked INT4 export parity + atomic-free deterministic FP64 segment reduce
      under torch.use_deterministic_algorithms(True) + BF16 Layer-0 CAST
      convexity & prompt_mask + loop-pinned routing + top_k=1 non-zero router
      grads + AMP BF16 autocast + FP32-pinned RoPE & 600-step BF16 expert_bias +
      true O(chunk_size * V) autograd saved-tensor memory in chunked CE +
      frozen-trunk grad_ckpt dgrad parity.
  07. Real 2-rank CPU Gloo DDP test: unequal row counts U_0 != U_1, Rank 1 with
      0 admitted trigrams (no collective deadlock!), BloomAdmissionFilter DDP
      parity, and ReZeroMoELayer aux-free router bias DDP parity!
  08. profile_r9700.py --cpu-dry-run on BOTH L0-Proxy-213M and Core0-500M
      verifying 0 NaNs, frozen-trunk 0-grad, non-zero sidecar grad, and
      non-unigram Bloom-admitted row updates > 0.
"""

from __future__ import annotations

import os
import socket
import sys
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

if __package__ in (None, ""):
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    _PARENT_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
    if _PARENT_DIR not in sys.path:
        sys.path.insert(0, _PARENT_DIR)

from core0_lab.pack_forge.engram_multihead import (
    BloomAdmissionFilter,
    EngramConfig,
    Layer0CastPackRouter,
    MultiHeadEngramTable,
    build_code_safe_lut,
    canonicalize_token_ids,
    damped_rms_norm,
    ddp_sync_sparse_grads,
    dequantize_int4_packed,
    deterministic_segment_reduce,
    hash_ngram_keys,
    hash_to_buckets,
    mix_pack_deltas,
    quantize_int4_packed,
    sync_sparse_grads_multi_rank,
)
from core0_lab.pack_forge.profile_r9700 import main as profile_main
from core0_lab.pack_forge.rezero_moe_sidecar import (
    Core0BusABI,
    DualHookMoESidecar,
    SidecarConfig,
    quantize_symmetric_int4_ste,
)
from core0_lab.pack_forge.trunk_backbone import (
    Core0LoopedTrunk,
    RotaryEmbedding,
    TrunkConfig,
    chunked_factorized_ce_loss,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ddp_worker(rank: int, world_size: int, port: int, result_queue) -> None:
    """Real 2-rank CPU Gloo worker exercising DDP sparse sync, Bloom sync & router bias sync."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        # 1. Unequal nonempty row counts U_0=3 != U_1=1 with D=8 (catches Ergo P0-1 slice bug!).
        if rank == 0:
            ids = torch.tensor([1, 5, 9], dtype=torch.int64)
            grads = torch.tensor(
                [[1.0] * 8, [2.0] * 8, [3.0] * 8], dtype=torch.float32
            )
        else:
            ids = torch.tensor([5], dtype=torch.int64)
            grads = torch.tensor([[4.0] * 8], dtype=torch.float32)

        u_ids, u_grads = ddp_sync_sparse_grads(ids, grads, average=True)
        assert torch.equal(u_ids, torch.tensor([1, 5, 9], dtype=torch.int64)), f"rank {rank}: {u_ids}"
        expected = torch.tensor([[0.5] * 8, [3.0] * 8, [1.5] * 8], dtype=torch.float32)
        assert torch.allclose(u_grads, expected, atol=1e-6), f"rank {rank}: {u_grads}"

        # 2. Empty-rank deadlock test + Bloom DDP sync (Carbon P0-3/P0-4 & Ergo P0-2):
        #    Rank 0 sees key [10, 11, 12] twice (local count 2) and [20, 21, 22] 3 times (admitted!).
        #    Rank 1 sees key [10, 11, 12] twice (local count 2 -> global 4 >= 3!) and NO admitted trigrams initially!
        torch.manual_seed(777)
        cfg = EngramConfig(tier=2, vocab_size=64, rows_per_head=32, bloom_counters=512, init_mode="small_ternary")
        engram = MultiHeadEngramTable(cfg)

        if rank == 0:
            # Repeat [20,21,22] 3x so Rank 0 has admitted trigrams, plus [10,11,12] 2x.
            toks = torch.tensor([[20, 21, 22, 20, 21, 22, 20, 21, 22, 10, 11, 12, 10, 11, 12]])
        else:
            # Rank 1 has [10,11,12] 2x (NOT admitted locally yet -> 0 admitted trigrams!).
            toks = torch.tensor([[10, 11, 12, 10, 11, 12, 30, 31, 32, 33, 34, 35, 36, 37, 38]])

        out = engram(toks, update_bloom=True, record_bloom_for_ddp=True)
        out.sum().backward()
        # Rank 1 has 0 pending grads on trigram heads, Rank 0 has >0 -> MUST NOT deadlock!
        engram.step_ema_rmsprop(lr=1e-2, beta2=0.999, sync_ddp=True)
        engram.sync_bloom_ddp()

        # Verify bit-identical weights and Bloom counters across Rank 0 and Rank 1!
        # Also verify [10, 11, 12] (2 on R0 + 2 on R1 = 4 >= 3) is NOW admitted on BOTH ranks!
        test_seq = torch.tensor([[10, 11, 12]])
        trigram_key = hash_ngram_keys(
            (test_seq[:, 0:1], test_seq[:, 1:2], test_seq[:, 2:3]),
            engram.ORDER_SALTS[3],
        )
        admitted_both = bool(engram.bloom_filters["trigram"].is_admitted(trigram_key).item())
        assert admitted_both, f"rank {rank}: global count=4 trigram not admitted after sync_bloom_ddp!"

        # Check all-rank bit-exact parity of trigram.head0 weight_i8 & Bloom packed_counters.
        w_local = engram.ngram_heads["trigram"][0].weight_i8.clone()
        b_local = engram.bloom_filters["trigram"].packed_counters.clone()
        w_list = [torch.zeros_like(w_local) for _ in range(world_size)]
        b_list = [torch.zeros_like(b_local) for _ in range(world_size)]
        dist.all_gather(w_list, w_local)
        dist.all_gather(b_list, b_local)
        assert torch.equal(w_list[0], w_list[1]), "INT8 weights diverged across DDP ranks!"
        assert torch.equal(b_list[0], b_list[1]), "Bloom counters diverged across DDP ranks!"

        # 3. Aux-loss-free router bias DDP sync parity (Ergo P1-3 / Carbon P1-5):
        torch.manual_seed(999)
        abi = Core0BusABI(hidden_size=32, vocab_size=64, engram_dim=160)
        sc = DualHookMoESidecar(SidecarConfig(abi=abi, num_experts=4, top_k=2, d_ff=16))
        x_rank = torch.full((2, 4, 32), float(rank + 1) * 0.5)
        sc.forward_socket("core_l2", x_rank)
        sc.update_load_balance_biases(gamma=1e-2, sync_ddp=True)

        bias_local = sc.sockets["core_l2"].expert_bias.clone()
        bias_list = [torch.zeros_like(bias_local) for _ in range(world_size)]
        dist.all_gather(bias_list, bias_local)
        assert torch.equal(bias_list[0], bias_list[1]), "expert_bias diverged across DDP ranks!"

        result_queue.put((rank, "OK"))
    except Exception as exc:
        result_queue.put((rank, f"FAIL: {exc!r}"))
        raise
    finally:
        dist.destroy_process_group()


class TestPackForgeP0Invariants(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    # ------------------------------------------------------------------
    # Test 1: Exact step-0 identity + non-zero step-1 gradients (P0-2)
    # ------------------------------------------------------------------
    def test_01_rezero_step0_identity_and_step1_nonzero_gradients(self) -> None:
        abi = Core0BusABI(hidden_size=64, vocab_size=256, engram_dim=160)
        cfg = SidecarConfig(
            abi=abi, num_experts=8, top_k=2, d_ff=32, use_engram_context_gate=True
        )
        sidecar = DualHookMoESidecar(cfg)

        x = torch.randn(2, 6, 64)
        e_pack = torch.randn(2, 6, 160) * 0.1

        for sock in abi.all_sockets:
            y, _ = sidecar.forward_socket(sock, x, e_pack=e_pack, loop_idx=0)
            self.assertEqual(float((y - x).abs().max().item()), 0.0)

        trunk_cfg = TrunkConfig.tiny_test(grad_ckpt=False)
        trunk = Core0LoopedTrunk(trunk_cfg)
        trunk.freeze_for_sidecar()

        token_ids = torch.randint(0, trunk_cfg.vocab_size, (2, 8))
        targets = torch.randint(0, trunk_cfg.vocab_size, (2, 8))
        e_pack_seq = torch.randn(2, 8, 160) * 0.1

        with torch.no_grad():
            base_u, _ = trunk.forward_hidden(token_ids, num_loops=2, sidecar=None)
            sc_u, _ = trunk.forward_hidden(token_ids, num_loops=2, sidecar=sidecar, e_pack=e_pack_seq)
            self.assertEqual(float((sc_u - base_u).abs().max().item()), 0.0)

        opt = torch.optim.SGD(sidecar.parameters(), lr=0.1)

        # Step 0 backward: W_down and W_up_engram receive non-zero gradients.
        opt.zero_grad()
        u0, _ = trunk.forward_hidden(token_ids, num_loops=2, sidecar=sidecar, e_pack=e_pack_seq)
        loss0 = chunked_factorized_ce_loss(u0, trunk.embed_tokens.weight, targets)
        loss0.backward()
        for sock, layer in sidecar.sockets.items():
            self.assertGreater(float(layer.w_down.grad.abs().max().item()), 0.0, sock)
            self.assertGreater(float(layer.w_up_engram.grad.abs().max().item()), 0.0, sock)

        opt.step()

        # Step 1 backward: W_down, W_up, W_gate, W_up_engram, context gate, AND router ALL non-zero!
        opt.zero_grad()
        u1, _ = trunk.forward_hidden(token_ids, num_loops=2, sidecar=sidecar, e_pack=e_pack_seq)
        loss1 = chunked_factorized_ce_loss(u1, trunk.embed_tokens.weight, targets)
        loss1.backward()
        for sock, layer in sidecar.sockets.items():
            self.assertGreater(float(layer.w_down.grad.abs().max().item()), 0.0, f"{sock} w_down")
            self.assertGreater(float(layer.w_up.grad.abs().max().item()), 0.0, f"{sock} w_up")
            self.assertGreater(float(layer.w_gate.grad.abs().max().item()), 0.0, f"{sock} w_gate")
            self.assertGreater(float(layer.w_up_engram.grad.abs().max().item()), 0.0, f"{sock} w_up_engram")
            self.assertGreater(float(layer.engram_ctx_gate.weight.grad.abs().max().item()), 0.0, f"{sock} ctx_gate")
            self.assertGreater(float(layer.router.weight.grad.abs().max().item()), 0.0, f"{sock} router")

        # Strict ABI invariants:
        with self.assertRaises(ValueError):
            SidecarConfig(abi=abi, fixed_alpha=0.0)
        with self.assertRaises(ValueError):
            SidecarConfig(abi=abi, fixed_alpha=0.5)
        with self.assertRaises(ValueError):
            SidecarConfig(abi=abi, wing_dropout=0.5)

    # ------------------------------------------------------------------
    # Test 2: Damped RMS + FP32 EMA decay + Counter-SR INT8 small-LR progress
    # ------------------------------------------------------------------
    def test_02_damped_rms_fp32_ema_decay_and_sr_int8_progress(self) -> None:
        # 2a. Direct falsification of RMSNorm(0) 1,000x blowup vs damped RMS c=1.0:
        e_zero_std = torch.zeros((2, 4, 160), requires_grad=True)
        std_rmsnorm = e_zero_std / torch.sqrt(e_zero_std.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        std_rmsnorm.backward(torch.ones_like(std_rmsnorm))
        self.assertAlmostEqual(float(e_zero_std.grad.abs().max().item()), 1000.0, delta=1e-2)

        e_zero_damped = torch.zeros((2, 4, 160), requires_grad=True)
        damped_rms_norm(e_zero_damped, c=1.0).backward(torch.ones_like(e_zero_damped))
        self.assertAlmostEqual(float(e_zero_damped.grad.abs().max().item()), 1.0, delta=1e-6)

        # 2b. MultiHeadEngramTable step-0 bounded grads under zero-init:
        cfg = EngramConfig(
            tier=1, vocab_size=128, rows_per_head=64, bloom_counters=512, damped_rms_c=1.0, init_mode="zero"
        )
        engram = MultiHeadEngramTable(cfg)
        toks = torch.tensor([[10, 11, 12, 13, 10, 11, 12, 13, 10, 11, 12, 13]])
        e_out = engram(toks, update_bloom=True)
        e_out.sum().backward()
        for name, sub in engram.all_subtables():
            u_ids, grads = sub.get_coalesced_sparse_grad()
            self.assertGreater(u_ids.numel(), 0, name)
            self.assertTrue(bool(torch.isfinite(grads).all()), name)
            self.assertLessEqual(float(grads.abs().max().item()), 4.0, name)

        # Zero gradient must NOT falsely increment row_steps (Carbon P0-2):
        engram.zero_sparse_grad()
        engram.unigram.accumulate_sparse_grad(torch.tensor([7]), torch.zeros(1, 32))
        engram.unigram.step_ema_rmsprop(lr=1e-2)
        self.assertEqual(int(engram.unigram.row_steps[7].item()), 0)

        # 2c. Carbon P0-1 regression: FP32 ema_sq MUST decay smoothly at beta2=0.999!
        sub = engram.unigram
        row = torch.tensor([1])
        # Inject an initial large gradient spike (g = 10.0 -> g^2 = 100.0):
        sub.accumulate_sparse_grad(row, torch.full((1, 32), 10.0))
        sub.step_ema_rmsprop(lr=1e-2, beta2=0.999, grad_clip_norm=None)
        ema_after_spike = float(sub.ema_sq[1].item())
        self.assertGreater(ema_after_spike, 0.05)

        # Now apply 300 steps of 100x smaller gradient (g = 0.1 -> g^2 = 0.01):
        # Under BF16, ema_sq could NEVER decay (would remain == ema_after_spike forever!).
        # Under FP32, ema_sq decays exponentially (~exp(-0.3) = 0.74x)!
        for _ in range(300):
            sub.accumulate_sparse_grad(row, torch.full((1, 32), 0.1))
            sub.step_ema_rmsprop(lr=1e-3, beta2=0.999, grad_clip_norm=None)
        ema_after_decay = float(sub.ema_sq[1].item())
        self.assertLess(
            ema_after_decay,
            ema_after_spike * 0.85,
            f"ema_sq failed to decay under beta2=0.999: {ema_after_spike} -> {ema_after_decay}",
        )

        # 2d. Carbon P0-2 / Ergo P1-5 regression: Counter-based SR MUST make steady
        #     progress at max_abs = 2.5 and small lr = 1e-3 (where deterministic round freezes!).
        with torch.no_grad():
            sub.weight_i8[2].fill_(127)
            sub.row_scale[2] = 2.5 / 127.0  # max_abs = 2.5 -> half-ULP = 0.0098 >> lr = 1e-3!
            sub.ema_sq[2] = 1.0
            sub.row_steps[2] = 1000
        w_start = float((sub.weight_i8[2].float() * sub.row_scale[2]).mean().item())
        for _ in range(400):
            sub.accumulate_sparse_grad(torch.tensor([2]), torch.ones(1, 32))
            sub.step_ema_rmsprop(lr=1e-3, beta2=0.999, grad_clip_norm=None, stochastic_rounding=True)
        w_end = float((sub.weight_i8[2].float() * sub.row_scale[2]).mean().item())
        # Expected shift ~ -400 * 1e-3 = -0.40 (deterministic round would have shifted 0.0!).
        self.assertLess(
            w_end,
            w_start - 0.20,
            f"INT8 master stalled at max_abs=2.5, lr=1e-3: {w_start:.4f} -> {w_end:.4f}",
        )

    # ------------------------------------------------------------------
    # Test 3: 2-bit Bloom admission (count >= 3) + 4-head + padding mask
    # ------------------------------------------------------------------
    def test_03_bloom_admission_4head_and_padding_isolation(self) -> None:
        bloom = BloomAdmissionFilter(num_counters=4096, num_hashes=3, threshold=3)
        key_a = torch.tensor([123456789], dtype=torch.int64)
        key_b = torch.tensor([987654321], dtype=torch.int64)

        self.assertFalse(bool(bloom.is_admitted(key_a).item()))
        self.assertFalse(bool(bloom.observe(key_a).item()))
        self.assertEqual(int(bloom.query_counts(key_a).item()), 1)
        self.assertFalse(bool(bloom.observe(key_a).item()))
        self.assertEqual(int(bloom.query_counts(key_a).item()), 2)
        self.assertTrue(bool(bloom.observe(key_a).item()))
        self.assertEqual(int(bloom.query_counts(key_a).item()), 3)
        self.assertTrue(bool(bloom.observe(key_a).item()))
        self.assertEqual(int(bloom.query_counts(key_a).item()), 3)  # Saturates at 3!
        self.assertFalse(bool(bloom.is_admitted(key_b).item()))

        cfg = EngramConfig(tier=1, vocab_size=256, rows_per_head=32, bloom_counters=8192)
        engram = MultiHeadEngramTable(cfg)
        with torch.no_grad():
            for name, sub in engram.all_subtables():
                if name != "unigram":
                    sub.weight_i8.fill_(64)
                    sub.row_scale.fill_(0.01)

        seq = torch.tensor([[5, 6, 7, 8]])
        for obs_idx in range(2):
            engram.zero_sparse_grad()
            raw = engram(seq, update_bloom=True, return_raw=True)
            self.assertEqual(float(raw[:, :, 32:].abs().max().item()), 0.0)
            raw.sum().backward()
            for name, sub in engram.all_subtables():
                if name != "unigram":
                    u_ids, _ = sub.get_coalesced_sparse_grad()
                    self.assertEqual(u_ids.numel(), 0)

        engram.zero_sparse_grad()
        raw3 = engram(seq, update_bloom=True, return_raw=True)
        self.assertGreater(float(raw3[0, 3, 32:].abs().min().item()), 0.0)
        raw3.sum().backward()
        u_ids, _ = engram.ngram_heads["trigram"][0].get_coalesced_sparse_grad()
        self.assertGreater(u_ids.numel(), 0)

        # Padding valid_mask prevents padded positions from polluting Bloom or grads!
        pad_seq = torch.tensor([[40, 41, 42, -100, -100]])
        pad_mask = torch.tensor([[True, True, True, False, False]])
        raw_pad = engram(pad_seq, valid_mask=pad_mask, update_bloom=True, return_raw=True)
        self.assertEqual(float(raw_pad[0, 3:, :].abs().max().item()), 0.0)

        # 4-head collision resilience check:
        pairs = torch.stack([torch.arange(1, 201), torch.arange(2, 202)], dim=0)
        keys = hash_ngram_keys((pairs[0], pairs[1]), engram.ORDER_SALTS[0])
        seeds = engram._head_seeds["bigram"]
        head_buckets = torch.stack([hash_to_buckets(keys, s, cfg.rows_per_head) for s in seeds], dim=-1)
        self.assertLessEqual(torch.unique(head_buckets[:, 0]).numel(), 32)
        self.assertGreater(torch.unique(head_buckets, dim=0).shape[0], 195)

    # ------------------------------------------------------------------
    # Test 4: Code-safe uint32_t[65,536] LUT + GPT-2 byte-BPE + bounds check
    # ------------------------------------------------------------------
    def test_04_code_safe_canonicalizer_lut_and_encodings(self) -> None:
        vocab_utf8 = [
            "Foo", "foo", " Foo", " foo", "camelCase", "camelcase",
            "!=", "->", "::", "==", "**", "{", "}",
            "*ptr", "&ptr", ".ptr", "->ptr", "ptr",
            " ", "  ", "\t",
            " the", "\u00a0the", "caf\u00e9", "cafe\u0301",
            "\u0120en",  # Maltese letter 'Ġen' in decoded UTF-8 MUST NOT lose 'Ġ'!
            " en",
        ]
        lut = build_code_safe_lut(vocab_utf8, vocab_size=65_536, token_encoding="decoded_utf8")
        self.assertEqual(lut.dtype, torch.uint32)
        self.assertEqual(lut.shape, (65_536,))

        self.assertNotEqual(int(lut[0].item()), int(lut[1].item()))    # Foo != foo
        self.assertNotEqual(int(lut[2].item()), int(lut[3].item()))    # " Foo" != " foo"
        self.assertNotEqual(int(lut[4].item()), int(lut[5].item()))    # camelCase != camelcase
        op_ids = [int(lut[i].item()) for i in range(6, 18)]
        self.assertEqual(len(set(op_ids)), len(op_ids))
        self.assertNotEqual(int(lut[18].item()), int(lut[19].item()))  # " " != "  "
        self.assertNotEqual(int(lut[18].item()), int(lut[20].item()))  # " " != "\t"
        self.assertEqual(int(lut[21].item()), int(lut[22].item()))     # " the" == NBSP+"the"
        self.assertEqual(int(lut[23].item()), int(lut[24].item()))     # NFC == NFD
        self.assertNotEqual(int(lut[25].item()), int(lut[26].item()))  # Maltese 'Ġen' != " en"

        # GPT-2 byte-level BPE encoding: 'Ġ'=' ', 'Ċ'='\n', 'ĉ'='\t' (Carbon P1-4!)
        vocab_gpt2 = ["\u0120the", "\u0120\u010a", "\u010a", "\u0109", "\u0120Foo", "\u0120foo"]
        lut_gpt2 = build_code_safe_lut(vocab_gpt2, vocab_size=64, token_encoding="gpt2_byte_bpe")
        # " \n" != "\n" != "\t" and " Foo" != " foo":
        self.assertEqual(len({int(lut_gpt2[i].item()) for i in range(6)}), 6)

        # SentencePiece encoding: '▁the' == ' the':
        lut_sp = build_code_safe_lut(["\u2581the", " the", "\u2581Foo", "\u2581foo"], vocab_size=64, token_encoding="sentencepiece")
        self.assertEqual(int(lut_sp[0].item()), int(lut_sp[1].item()))
        self.assertNotEqual(int(lut_sp[2].item()), int(lut_sp[3].item()))

        # Negative and out-of-range token IDs rejected cleanly (Carbon P1-3 / Ergo P2-2):
        with self.assertRaises(IndexError):
            canonicalize_token_ids(torch.tensor([[-1, 0]]), lut)
        with self.assertRaises(IndexError):
            canonicalize_token_ids(torch.tensor([[0, 65_536]]), lut)

    # ------------------------------------------------------------------
    # Test 5: Turn-scoped Tier-2 e_pack -> bounded e_null override (P0-4)
    # ------------------------------------------------------------------
    def test_05_turn_scoped_tier2_override_and_e_null_grad(self) -> None:
        toks = torch.randint(0, 128, (2, 48))

        t1 = MultiHeadEngramTable(EngramConfig(tier=1, vocab_size=128, rows_per_head=64, bloom_counters=512))
        t1.eval()
        self.assertEqual(
            float((t1(toks, update_bloom=False, kb_ref_active=False) - t1(toks, update_bloom=False, kb_ref_active=True)).abs().max().item()),
            0.0,
        )
        self.assertIsNone(t1.e_null)

        t2 = MultiHeadEngramTable(
            EngramConfig(tier=2, vocab_size=128, rows_per_head=64, bloom_counters=512, kb_override_blend=0.8)
        )
        with torch.no_grad():
            t2.e_null.fill_(0.5)

        out_off = t2(toks, update_bloom=False, kb_ref_active=False)
        out_all_on = t2(toks, update_bloom=False, kb_ref_active=True)
        e_null_bounded = damped_rms_norm(t2.e_null.view(1, 1, -1), c=1.0)
        expected = 0.2 * out_off + 0.8 * e_null_bounded
        self.assertTrue(torch.allclose(out_all_on, expected, atol=1e-6))

        # Per-batch selective override + e_null gradient flow check (tokens 10..45 downstream):
        batch_mask = torch.tensor([True, False])
        out_mixed = t2(toks, update_bloom=False, kb_ref_active=batch_mask)
        self.assertTrue(torch.allclose(out_mixed[0, 10:45], expected[0, 10:45], atol=1e-6))
        self.assertEqual(float((out_mixed[1] - out_off[1]).abs().max().item()), 0.0)
        out_mixed.sum().backward()
        self.assertIsNotNone(t2.e_null.grad)
        self.assertGreater(float(t2.e_null.grad.abs().max().item()), 0.0)

        # Even with kb_ref_active=False, e_null has a 0-grad DDP anchor (not None!).
        t2.zero_grad(set_to_none=True)
        t2(toks, update_bloom=False, kb_ref_active=False).sum().backward()
        self.assertIsNotNone(t2.e_null.grad)

    # ------------------------------------------------------------------
    # Test 6: QAT STE + Export + Deterministic Reduce + BF16/AMP + Chunked CE
    # ------------------------------------------------------------------
    def test_06_qat_ste_determinism_bf16_amp_top1_and_chunked_ce_memory(self) -> None:
        # 6a. Radiance-native 4-bit QAT STE forward & backward + overflow/NaN rejection:
        w = torch.randn(32, 256, requires_grad=True)
        w_q = quantize_symmetric_int4_ste(w, group_size=128)
        self.assertGreater(float((w_q - w).abs().max().item()), 0.0)
        (w_q * 2.5).sum().backward()
        self.assertTrue(torch.allclose(w.grad, torch.full_like(w, 2.5), atol=1e-6))

        with self.assertRaises(ValueError):
            quantize_symmetric_int4_ste(torch.tensor([[1e6] * 128]), group_size=128)
        with self.assertRaises(ValueError):
            quantize_symmetric_int4_ste(torch.tensor([[float("nan")] * 128]), group_size=128)
        with self.assertRaises(ValueError):
            quantize_int4_packed(torch.tensor([[1e6, 0.0]]))
        # Invalid nibble 15 rejected in dequantize_int4_packed:
        with self.assertRaises(ValueError):
            dequantize_int4_packed(torch.tensor([[0xFF]], dtype=torch.uint8), torch.tensor([1.0], dtype=torch.float16))

        # 6b. top_k == 1 MUST produce non-zero router gradients (Carbon P0-8 / Ergo P1-18)!
        abi = Core0BusABI(hidden_size=64, vocab_size=256, engram_dim=160)
        sc_top1 = DualHookMoESidecar(SidecarConfig(abi=abi, num_experts=8, top_k=1, d_ff=32))
        with torch.no_grad():
            for layer in sc_top1.sockets.values():
                layer.w_down.normal_(0.0, 0.05)
        y_t1, _ = sc_top1.forward_socket("core_l2", torch.randn(2, 6, 64))
        y_t1.sum().backward()
        self.assertGreater(float(sc_top1.sockets["core_l2"].router.weight.grad.abs().max().item()), 0.0)

        # 6c. Loop-pinned routing + QAT STE + FP32-pinned expert_bias over 600 BF16 steps (Carbon P0-7):
        sc = DualHookMoESidecar(SidecarConfig(abi=abi, num_experts=8, top_k=2, d_ff=32))
        sc.to(dtype=torch.bfloat16)
        layer = sc.sockets["core_l2"]
        self.assertEqual(layer.expert_bias.dtype, torch.float32)
        self.assertEqual(layer.last_expert_load.dtype, torch.int64)
        # Simulate 600 biased steps: expert 0 always overloaded, others underloaded -> must cross 0.5!
        for _ in range(600):
            layer.last_expert_load.zero_()
            layer.last_expert_load[0] = 100
            layer.update_load_balance_bias(gamma=1e-3, sync_ddp=False)
        self.assertLess(float(layer.expert_bias[0].item()), -0.5)

        # Loop-pinned routing reuse check:
        sc_f32 = DualHookMoESidecar(SidecarConfig(abi=abi, num_experts=8, top_k=2, d_ff=32))
        with torch.no_grad():
            for lyr in sc_f32.sockets.values():
                lyr.w_down.normal_(0.0, 0.05)
        sc_f32.enable_qat_ste(group_size=32)
        x = torch.randn(2, 6, 64)
        _, d0 = sc_f32.forward_socket("core_l2", x, loop_idx=0)
        _, d1 = sc_f32.forward_socket("core_l2", x + 5.0 * torch.randn_like(x), loop_idx=1, pinned_routing=d0)
        self.assertTrue(torch.equal(d0.expert_indices, d1.expert_indices))

        # 6d. RotaryEmbedding.inv_freq stays FP32 after .to(dtype=bfloat16) (Ergo P1-1 / Carbon P0-7):
        rope_f32 = RotaryEmbedding(head_dim=128)
        rope_bf16 = RotaryEmbedding(head_dim=128).to(dtype=torch.bfloat16)
        self.assertEqual(rope_bf16.inv_freq.dtype, torch.float32)
        cos_a, sin_a = rope_f32(2048, device=torch.device("cpu"), dtype=torch.float32)
        cos_b, sin_b = rope_bf16(2048, device=torch.device("cpu"), dtype=torch.float32)
        self.assertEqual(float((cos_a - cos_b).abs().max().item()), 0.0)

        # 6e. Atomic-free deterministic FP64 segment reduce under torch.use_deterministic_algorithms(True)
        #     + non-associative [1e7, -1e7, 1.0] permutation invariance (Ergo P0-4):
        prev_det = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            ids = torch.tensor([5, 2, 5, 5, 2])
            vals = torch.tensor([[1e7, 1.0], [10.0, -5.0], [-1e7, 2.0], [1.0, 3.0], [-10.0, 5.0]])
            perm = torch.tensor([3, 1, 0, 4, 2])
            u1, g1 = deterministic_segment_reduce(ids, vals)
            u2, g2 = deterministic_segment_reduce(ids[perm], vals[perm])
            self.assertTrue(torch.equal(u1, u2))
            self.assertTrue(torch.allclose(g1, g2, atol=0.0))
            idx5 = int((u1 == 5).nonzero(as_tuple=True)[0].item())
            self.assertTrue(torch.allclose(g1[idx5], torch.tensor([1.0, 6.0]), atol=0.0))
        finally:
            torch.use_deterministic_algorithms(prev_det)

        # 6f. BF16 Layer-0 CAST router + prompt_mask causal pooling + mix_pack_deltas (Ergo P0-3 / Carbon P1-1):
        cast_router = Layer0CastPackRouter(hidden_size=64, num_packs=4, top_k=2)
        h0_bf16 = torch.randn(3, 10, 64, dtype=torch.bfloat16)
        prompt_mask = torch.zeros(3, 10, dtype=torch.bool)
        prompt_mask[:, :4] = True
        p_idx, p_w = cast_router(h0_bf16, prompt_mask=prompt_mask)
        self.assertEqual(p_w.dtype, torch.float32)  # Always FP32!
        # Perturbing future assistant tokens [4:] MUST NOT change routing when prompt_mask is set!
        h0_future_changed = h0_bf16.clone()
        h0_future_changed[:, 4:] = 99.0
        p_idx2, p_w2 = cast_router(h0_future_changed, prompt_mask=prompt_mask)
        self.assertTrue(torch.equal(p_idx, p_idx2))
        self.assertTrue(torch.allclose(p_w, p_w2, atol=0.0))
        # Even explicitly BF16-rounded [0.9, 0.1] weights (sum=0.998535) must not crash mix_pack_deltas!
        w_bf16_nontrivial = torch.tensor([[0.9, 0.1], [0.9, 0.1], [0.9, 0.1]], dtype=torch.bfloat16)
        clamped = mix_pack_deltas(
            h0_bf16,
            [torch.randn_like(h0_bf16) * 50.0, torch.randn_like(h0_bf16) * 50.0],
            w_bf16_nontrivial,
            max_rms_ratio=0.5,
        )
        rms_b = torch.sqrt(h0_bf16.float().pow(2).mean(dim=-1) + 1e-6)
        rms_c = torch.sqrt(clamped.float().pow(2).mean(dim=-1) + 1e-6)
        self.assertTrue(bool((rms_c <= 0.505 * rms_b).all()))

        # 6g. Chunked INT4 export parity:
        engram = MultiHeadEngramTable(EngramConfig(tier=2, vocab_size=128, rows_per_head=64, bloom_counters=512))
        toks = torch.tensor([[1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]])
        _ = engram(toks, update_bloom=True)
        ok, max_err = engram.verify_int4_export_parity(toks, atol=1e-6)
        self.assertTrue(ok, f"INT4 parity failed: {max_err}")

        # 6h. True O(chunk_size * V) autograd saved-tensor memory + FP64 dense grad parity (Carbon P0-5):
        vocab_v = 4096
        u_hid = torch.randn(256, 32, requires_grad=True)
        emb_w = torch.randn(vocab_v, 32, requires_grad=True)
        tgts = torch.randint(0, vocab_v, (256,))
        tgts[:10] = -100  # Exercise ignore_index masking!
        saved_bytes_total = 0

        def pack_hook(t: torch.Tensor):
            nonlocal saved_bytes_total
            saved_bytes_total += t.numel() * t.element_size()
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack_hook, lambda x: x):
            loss_ce = chunked_factorized_ce_loss(u_hid, emb_w, tgts, chunk_size=32)
        # Saves ONLY u_hid (32 KB) + emb_w (512 KB) + tgts (2 KB) + denom (4 B) ~= 559 KB
        # (ZERO [256, 4096] = 4.19 MB logit tensors saved!).
        self.assertLess(
            saved_bytes_total,
            700_000,
            f"chunked_factorized_ce_loss saved {saved_bytes_total} bytes (leaking full logits!)",
        )
        loss_ce.backward()
        self.assertIsNotNone(u_hid.grad)
        self.assertIsNotNone(emb_w.grad)

        # Verify exact FP64 dense reference parity for loss, u_hid.grad, AND emb_w.grad:
        u_ref = u_hid.detach().double().requires_grad_(True)
        w_ref = emb_w.detach().double().requires_grad_(True)
        loss_ref = torch.nn.functional.cross_entropy(
            torch.nn.functional.linear(u_ref, w_ref), tgts, ignore_index=-100
        )
        loss_ref.backward()
        self.assertAlmostEqual(float(loss_ce.item()), float(loss_ref.item()), places=5)
        self.assertTrue(torch.allclose(u_hid.grad.double(), u_ref.grad, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(emb_w.grad.double(), w_ref.grad, atol=1e-5, rtol=1e-5))

        # 6i. Standard PyTorch AMP BF16 autocast + grad_ckpt parity on Core0LoopedTrunk + Sidecar (Carbon P0-6):
        t_cfg = TrunkConfig.tiny_test(grad_ckpt=False)
        trunk = Core0LoopedTrunk(t_cfg)
        trunk.freeze_for_sidecar()
        sc_a = DualHookMoESidecar(SidecarConfig(abi=t_cfg.to_bus_abi(), num_experts=4, top_k=2, d_ff=32))
        with torch.no_grad():
            for lyr in sc_a.sockets.values():
                lyr.w_down.normal_(0.0, 0.05)
                lyr.w_up_engram.normal_(0.0, 0.05)
        sc_b = DualHookMoESidecar(SidecarConfig(abi=t_cfg.to_bus_abi(), num_experts=4, top_k=2, d_ff=32))
        sc_b.load_state_dict(sc_a.state_dict())

        ids_t = torch.randint(0, t_cfg.vocab_size, (2, 8))
        tgt_t = torch.randint(0, t_cfg.vocab_size, (2, 8))
        ep_t = torch.randn(2, 8, 160) * 0.1

        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            u_a, _ = trunk.forward_hidden(ids_t, num_loops=2, sidecar=sc_a, e_pack=ep_t, grad_ckpt=False)
            loss_a = chunked_factorized_ce_loss(u_a, trunk.embed_tokens.weight, tgt_t, chunk_size=4)
        loss_a.backward()

        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            u_b, _ = trunk.forward_hidden(ids_t, num_loops=2, sidecar=sc_b, e_pack=ep_t, grad_ckpt=True)
            loss_b = chunked_factorized_ce_loss(u_b, trunk.embed_tokens.weight, tgt_t, chunk_size=4)
        loss_b.backward()

        self.assertTrue(torch.allclose(loss_a, loss_b, atol=1e-4))
        for (na, pa), (_, pb) in zip(sc_a.named_parameters(), sc_b.named_parameters()):
            self.assertIsNotNone(pa.grad, na)
            self.assertIsNotNone(pb.grad, na)
            self.assertTrue(torch.allclose(pa.grad, pb.grad, atol=2e-3, rtol=2e-3), na)

    # ------------------------------------------------------------------
    # Test 7: Real 2-Rank CPU Gloo DDP Test (Carbon P0-3/P0-4 & Ergo P0-1/P0-2)
    # ------------------------------------------------------------------
    def test_07_real_two_rank_gloo_ddp_sparse_bloom_and_router_sync(self) -> None:
        port = _find_free_port()
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        mp.spawn(_ddp_worker, args=(2, port, q), nprocs=2, join=True)
        results = [q.get(timeout=10) for _ in range(2)]
        self.assertEqual(len(results), 2)
        for rank, status in results:
            self.assertEqual(status, "OK", f"DDP rank {rank} failed: {status}")

    # ------------------------------------------------------------------
    # Test 8: profile_r9700.py --cpu-dry-run for L0-Proxy-213M & Core0-500M
    # ------------------------------------------------------------------
    def test_08_profile_r9700_cpu_dry_run_both_configs(self) -> None:
        expected_total = 4 * (16 * 3 * 2304 * 512 + 160 * 2304 + 2304 * 16 + 2304)
        self.assertEqual(expected_total, 228_123_648)

        rc = profile_main(
            [
                "--cpu-dry-run",
                "--config",
                "both",
                "--batch-size",
                "1",
                "--seq-len",
                "8",
                "--num-loops",
                "2",
                "--measure-steps",
                "2",
            ]
        )
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
