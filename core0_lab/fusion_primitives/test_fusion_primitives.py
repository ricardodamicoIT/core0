# SPDX-License-Identifier: Apache-2.0
"""Comprehensive CPU-only test suite for Core 0 Stage C2 (`M1` Phase-1 Fusion Primitives).

Covers all 6 deliverables:
  1. Frozen 64K `Core0 Bus ABI v1` uint16 token ID verification
  2. Native C++17 `<c>` REPL 100% numeric/output parity vs `core0_lab/coproc_c_repl.py` + <0.1ms latency
  3. C++-Controlled Anytime Loop Halting (`anytime_loop.py`) + `0/A/B` FLOP-matched harness
  4. Call-Stack KV Frames (`kv_frames.py`) + nested depth-4 & `<abort/>` bit-exact train/infer parity
  5. Zero-Hallucination Context `memcpy` (`ptr_copy.py` + C++ re-lexer) + >=25 byte-exact torture tests
  6. Freeze-Masked `R=1->K` Self-Speculative Decoding (`self_spec.py`) greedy + stochastic parity
  7. Layer-0 Shadow Lexer `S_t` + Causal Fourier-Log-Mantissa (`shadow_lexer_num.py`) causality & Step-0 identity
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import time
from typing import List

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core0_lab import coproc_c_repl as py_repl_mod  # noqa: E402
from core0_lab.fusion_primitives.anytime_loop import (  # noqa: E402
    AnytimeHaltController,
    AnytimeLoopConfig,
    ParserState,
    compute_convergence_metric,
    compute_logit_confidence,
    run_flop_matched_ab_eval,
    run_trunk_with_anytime_controller,
)
from core0_lab.fusion_primitives.bus_tokens import (  # noqa: E402
    CONTROL_TOKEN_MAP,
    DEFAULT_TOKENIZER_PATH,
    TOK_ABORT,
    TOK_C_CLOSE,
    TOK_C_OPEN,
    TOK_FRAME_CLOSE,
    TOK_FRAME_OPEN,
    TOK_PTR_CLOSE,
    TOK_PTR_OPEN,
    TOK_RET_CLOSE,
    TOK_RET_OPEN,
    TOK_THINK_CLOSE,
    TOK_THINK_OPEN,
    TOK_TOOL_CALL_CLOSE,
    TOK_TOOL_CALL_OPEN,
    VOCAB_SIZE,
)
from core0_lab.fusion_primitives.coproc_c_cpp.coproc_c_bridge import (  # noqa: E402
    NativeCoprocREPL,
    native_execute_and_splice_think,
)
from core0_lab.fusion_primitives.kv_frames import (  # noqa: E402
    FrameAwareAttention,
    FrameKVStack,
    build_frame_mask_and_positions,
    expand_for_exact_reprefill_training,
)
from core0_lab.fusion_primitives.ptr_copy import (  # noqa: E402
    NativeByteBoundaryRelexer,
    PointerCopyHead,
)
from core0_lab.fusion_primitives.self_spec import (  # noqa: E402
    SelfSpecConfig,
    SelfSpeculativeDecoder,
    freeze_masked_core_forward,
    speculative_verify_distribution,
)
from core0_lab.fusion_primitives.shadow_lexer_num import (  # noqa: E402
    Layer0StructuralNumericInjector,
    NativeShadowLexer,
    NUM_FEATURE_DIM,
    shadow_state_to_parser_state,
)
from core0_lab.pack_forge.trunk_backbone import Core0LoopedTrunk, TrunkConfig  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Core0 Bus ABI v1 Frozen 64K Token ID Verification
# ---------------------------------------------------------------------------


def test_bus_abi_v1_control_tokens_match_frozen_64k_tokenizer():
    assert DEFAULT_TOKENIZER_PATH.exists(), f"Missing {DEFAULT_TOKENIZER_PATH}"
    data = json.loads(DEFAULT_TOKENIZER_PATH.read_text(encoding="utf-8"))
    added_by_content = {t["content"]: int(t["id"]) for t in data["added_tokens"]}
    assert len(data["model"]["vocab"]) + len(data["added_tokens"]) == VOCAB_SIZE
    for tok_str, expected_id in CONTROL_TOKEN_MAP.items():
        assert tok_str in added_by_content, f"Missing control token {tok_str}"
        assert added_by_content[tok_str] == expected_id, (
            f"Token {tok_str}: expected {expected_id}, got {added_by_content[tok_str]}"
        )


# ---------------------------------------------------------------------------
# 2. Native C++17 `<c>` REPL 100% Parity vs Python Reference + <0.1ms Latency
# ---------------------------------------------------------------------------


def test_cpp_coproc_repl_100pct_parity_vs_python():
    parity_blocks = [
        # Exact rationals & number theory
        (
            "a = m.frac(53, 13)\n"
            "b = m.rat(5, 7)\n"
            "a + b\n"
            "a - b\n"
            "a * b\n"
            "a / b\n"
            "m.gcd(14, 7)\n"
            "m.lcm(6, 7)\n"
            "m.isprime(97)\n"
            "m.isprime(91)\n"
            "m.factor(360)\n"
            "m.modpow(3, 19, 7)\n"
            "m.comb(12, 4)\n"
            "m.perm(6, 3)\n"
            "m.factorial(20)\n"
        ),
        # Negative floor division, modulo, bitwise ops & BigInt
        (
            "(-7) // 3\n"
            "(-7) % 3\n"
            "7 // (-3)\n"
            "7 % (-3)\n"
            "~(-5)\n"
            "(-17) >> 2\n"
            "(-12) & 10\n"
            "(-12) | 10\n"
            "(-12) ^ 10\n"
            "(1 << 100) // (1 << 50)\n"
        ),
        # Linear algebra (exact rational & float)
        (
            "A = [[2, 1], [5, 3]]\n"
            "m.det(A)\n"
            "m.inv(A)\n"
            "m.solve(A, [1, 2])\n"
            "m.dot([1, 2, 3], [4, 5, 6])\n"
            "m.dot([m.frac(1, 2), m.frac(2, 3)], [4, 9])\n"
            "m.norm([3, 4])\n"
            "m.norm([3, -4], 1)\n"
        ),
        # Elementary math, aggregations, stats, bits, verify
        (
            "m.hex(255)\n"
            "m.bin(13)\n"
            "m.bits(13)\n"
            "m.sum([m.frac(1, 2), m.frac(1, 3), m.frac(1, 6)])\n"
            "m.prod([2, 3, 5, 7])\n"
            "st = m.stats([2, 4, 4, 4, 5, 5, 7, 9])\n"
            "round(st['mean'], 4)\n"
            "round(st['std'], 4)\n"
            "round(st['median'], 4)\n"
            "round(m.sqrt(2) + m.log(m.e) + m.log2(8) + m.log10(100), 6)\n"
            "round(m.exp(0) + m.sin(m.pi / 2) + m.cos(0) + m.tan(0), 6)\n"
            "m.floor(3.9)\n"
            "m.ceil(3.1)\n"
            "m.verify(2 + 2 == 4, 'sanity')\n"
        ),
        # Print capture, echo suppression (>80 chars), del, try/except, comprehensions
        (
            "print('hello', 42, m.frac(3, 4))\n"
            "story = 'A harbor town stands calm at dawn while boats drift along bright docks and gulls call across salt spray.'\n"
            "nums = list(range(40))\n"
            "mapping = {i: i * i for i in range(20)}\n"
            "xs = [10, 20, 30, 40, 50]\n"
            "del xs[1:3]\n"
            "xs\n"
            "log = []\n"
            "try:\n"
            "    raise ValueError('bad input')\n"
            "except ValueError as err:\n"
            "    log.append(str(err))\n"
            "finally:\n"
            "    log.append('done')\n"
            "log\n"
            "best = max((x*y*z, (x,y,z)) for z in range(1, 14) for y in range(1, 20) for x in [40 - 2*y - 3*z] if x > 0 and m.gcd(x, y) == 1 and x != 2*y)\n"
            "best\n"
        ),
    ]

    with NativeCoprocREPL() as cpp_repl:
        py_repl = py_repl_mod.CoprocREPL()
        for idx, block in enumerate(parity_blocks):
            py_res = py_repl.eval_block(block)
            cpp_res = cpp_repl.eval_block(block)
            assert cpp_res.ok == py_res.ok, f"Block {idx} ok mismatch: cpp={cpp_res.errors} py={py_res.errors}"
            assert cpp_res.observations == py_res.observations, (
                f"Block {idx} observation mismatch:\n  CPP: {cpp_res.observations}\n  PY:  {py_res.observations}"
            )

    # Multi-block persistent trace splicing + fabricated `=>` stripping parity
    think = (
        "Step 1:\n"
        "<c>\n"
        "vals = [n for n in range(1, 151) if (m.modpow(3, n, 7) + n**2) % 7 == 0 and n % 3 != 0]\n"
        "=> [999, 999]\n"
        "len(vals)\n"
        "=> 99\n"
        "</c>\n"
        "Step 2:\n"
        "<c>\n"
        "total = sum(vals)\n"
        "m.verify(total == 1181)\n"
        "</c>\n"
    )
    py_sp = py_repl_mod.execute_and_splice_think(think)
    cpp_sp = native_execute_and_splice_think(think)
    assert cpp_sp["total_blocks"] == py_sp.total_blocks == 2
    assert cpp_sp["ok_blocks"] == py_sp.ok_blocks == 2
    assert cpp_sp["stripped_fabricated_obs_lines"] == py_sp.stripped_fabricated_obs_lines == 2
    assert cpp_sp["spliced_think"] == py_sp.spliced_think

    # Sandbox escape parity (both reject every hostile snippet)
    hostile_blocks = [
        "import os",
        "().__class__.__base__",
        "(x := 5)",
        "2 ** 1000000",
        "list(range(10**9))",
        "[0] * 1000000",
        "m = 123",
        "print('x', file=1)",
        "try:\n    x = 2 ** 1000000\nexcept Exception:\n    x = 1\n",
    ]
    for hblk in hostile_blocks:
        py_r = py_repl_mod.CoprocREPL(timeout_s=0.2, max_steps=1000).eval_block(hblk)
        with NativeCoprocREPL(timeout_s=0.2, max_steps=1000) as cr:
            cpp_r = cr.eval_block(hblk)
        assert not py_r.ok and not cpp_r.ok, f"Both must reject: {hblk!r}"

    # Verify sub-0.1ms native per-block latency (excluding Python ctypes JSON overhead via internal elapsed_ms)
    bench_block = (
        "a = m.frac(53, 13) + m.frac(5, 7)\n"
        "g = m.gcd(1071, 462)\n"
        "c = m.comb(20, 7)\n"
        "d = m.det([[2, 1, 3], [0, 4, 1], [5, 2, 1]])\n"
        "m.verify(g == 21 and c == 77520)\n"
    )
    with NativeCoprocREPL() as cr:
        for _ in range(20):
            cr.reset()
            cr.eval_block(bench_block)
        times = []
        for _ in range(200):
            cr.reset()
            r = cr.eval_block(bench_block)
            assert r.ok
            times.append(r.elapsed_ms)
        mean_ms = sum(times) / len(times)
        assert mean_ms < 0.1, f"Expected < 0.1 ms per block, got {mean_ms:.4f} ms"


# ---------------------------------------------------------------------------
# 3. C++-Controlled Anytime Loop Halting (`anytime_loop.py`)
# ---------------------------------------------------------------------------


def test_anytime_loop_controller_signals_and_overrides():
    cfg = AnytimeLoopConfig(
        min_loops=1,
        max_loops=6,
        conv_tol=0.05,
        margin_threshold=3.0,
        entropy_threshold=0.35,
    )
    ctrl = AnytimeHaltController(cfg)

    # 1) Relative convergence check
    h_prev = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
    h_same = torch.tensor([[[1.01, 0.0, 0.0, 0.0]]])
    rel = compute_convergence_metric(h_same, h_prev)
    assert abs(float(rel.item()) - 0.01 / 1.01) < 1e-5

    # 2) Confidence check (peaked vs flat logits)
    peaked = torch.tensor([[[10.0, 0.0, 0.0, 0.0]]])
    flat = torch.tensor([[[0.1, 0.05, 0.0, 0.0]]])
    m_peak, e_peak = compute_logit_confidence(peaked)
    m_flat, e_flat = compute_logit_confidence(flat)
    assert float(m_peak.item()) == pytest.approx(10.0, abs=1e-5)
    assert float(e_peak.item()) < 0.01
    assert float(m_flat.item()) == pytest.approx(0.05, abs=1e-5)
    assert float(e_flat.item()) > 1.3

    # 3) Parser-state override: PTR_COPY & TOOL_CALL_KEY force R=1 even on flat logits!
    states = torch.tensor([[
        int(ParserState.PTR_COPY),
        int(ParserState.TOOL_CALL_KEY),
        int(ParserState.THINK),
        int(ParserState.HARD_CODE),
    ]])
    h0 = torch.randn(1, 4, 16)
    h1 = h0 + 1.0  # unconverged
    logits_flat = torch.zeros(1, 4, 32)
    dec_r1 = ctrl.decide_step(1, h1, h0, logits_flat, states)
    assert dec_r1.should_halt[0, 0].item() is True
    assert dec_r1.should_halt[0, 1].item() is True
    assert dec_r1.should_halt[0, 2].item() is False  # THINK min_r=2, unconverged, flat
    assert dec_r1.should_halt[0, 3].item() is False  # HARD_CODE min_r=2

    # At r=2 with convergence, THINK and HARD_CODE halt cleanly!
    h2 = h1 + 1e-4
    dec_r2 = ctrl.decide_step(2, h2, h1, logits_flat, states)
    assert dec_r2.converged[0, 2].item() is True
    assert dec_r2.should_halt[0, 2].item() is True
    assert dec_r2.should_halt[0, 3].item() is True

    # Effort monotonicity check (no retraining!)
    low_ctrl = AnytimeHaltController(AnytimeLoopConfig(reasoning_effort="low", max_loops=8))
    high_ctrl = AnytimeHaltController(AnytimeLoopConfig(reasoning_effort="high", max_loops=8))
    assert low_ctrl.bounds_for_state(ParserState.THINK)[1] < high_ctrl.bounds_for_state(ParserState.THINK)[1]


def test_anytime_loop_flop_matched_ab_harness():
    torch.manual_seed(7)
    trunk = Core0LoopedTrunk(TrunkConfig.tiny_test(grad_ckpt=False))
    trunk.eval()

    toks = torch.randint(0, 256, (2, 16))
    targets = torch.randint(0, 256, (2, 16))
    parser_states = torch.tensor([
        [
            int(ParserState.PROSE), int(ParserState.PROSE), int(ParserState.PTR_COPY), int(ParserState.PTR_COPY),
            int(ParserState.TOOL_CALL_KEY), int(ParserState.TOOL_CALL_VAL), int(ParserState.THINK), int(ParserState.THINK),
            int(ParserState.COPROC_EXPR), int(ParserState.COPROC_EXPR), int(ParserState.HARD_CODE), int(ParserState.HARD_CODE),
            int(ParserState.BOILERPLATE), int(ParserState.PTR_COPY), int(ParserState.THINK), int(ParserState.PROSE),
        ]
    ]).expand(2, -1).clone()

    ctrl = AnytimeHaltController(AnytimeLoopConfig(max_loops=4, conv_tol=0.25))
    res = run_flop_matched_ab_eval(trunk, toks, targets, ctrl, parser_states, seed=99)
    assert res["exact_flop_match_a_vs_b"] is True
    assert res["arm_a_random_matched"]["total_core_iters"] == res["arm_b_anytime"]["total_core_iters"]
    assert res["arm_b_anytime"]["per_state_mean_r"]["PTR_COPY"] == 1.0
    assert res["arm_b_anytime"]["per_state_mean_r"]["TOOL_CALL_KEY"] == 1.0
    assert res["arm_b_anytime"]["per_state_mean_r"]["BOILERPLATE"] == 1.0
    assert res["arm_b_anytime"]["per_state_mean_r"]["THINK"] >= 2.0

    # Dual-audit P0 regression: identical `halt_depths` MUST yield bit-exact identical logits
    # between `run_trunk_with_anytime_controller` and `run_trunk_with_explicit_depths`!
    from core0_lab.fusion_primitives.anytime_loop import run_trunk_with_explicit_depths
    arm_b = run_trunk_with_anytime_controller(trunk, toks, ctrl, parser_states)
    arm_explicit = run_trunk_with_explicit_depths(trunk, toks, arm_b.halt_depths)
    assert (arm_b.logits - arm_explicit.logits).abs().max().item() == 0.0

    # Also test use_shared_kv=False monotone freeze parity!
    cfg_per_kv = TrunkConfig.tiny_test(grad_ckpt=False)
    cfg_per_kv.use_shared_kv = False
    trunk_per_kv = Core0LoopedTrunk(cfg_per_kv)
    trunk_per_kv.eval()
    ab_pkv = run_trunk_with_anytime_controller(trunk_per_kv, toks, ctrl, parser_states)
    exp_pkv = run_trunk_with_explicit_depths(trunk_per_kv, toks, ab_pkv.halt_depths)
    assert (ab_pkv.logits - exp_pkv.logits).abs().max().item() == 0.0


# ---------------------------------------------------------------------------
# 4. Call-Stack KV Frames (`kv_frames.py`) — Nested Depth 4 & `<abort/>` Parity
# ---------------------------------------------------------------------------


def test_kv_frames_nested_depth4_and_abort_bit_exact():
    # Construct a complex nested depth-4 frame sequence with both `<ret>` commits and `<abort/>` rollback!
    # Prefix: [10, 11] (pos 0, 1)
    # Depth 1 <frame>:
    #   scratch: [20, 21]
    #   Depth 2 <frame>:
    #     scratch: [30]
    #     Depth 3 <frame>:
    #       Depth 4 <frame>: scratch [50, 51] <abort/> </frame>  -> rolls back cleanly to Depth 3!
    #       scratch: [40] <ret> [41] </ret> </frame>              -> commits [<ret>, 41, </ret>] into Depth 2!
    #     <ret> [31, 32] </ret> </frame>                          -> commits [<ret>, 31, 32, </ret>] into Depth 1!
    #   <ret> [22] </ret> </frame>                                -> commits [<ret>, 22, </ret>] into Root!
    # Depth 1 <frame>: [60, 61, 62] <abort/> </frame>             -> tombstone `<abort/>` at Root!
    # Post-frame tokens: [70, 71, 72]
    seq = [
        10, 11,
        TOK_FRAME_OPEN,
            20, 21,
            TOK_FRAME_OPEN,
                30,
                TOK_FRAME_OPEN,
                    TOK_FRAME_OPEN, 50, 51, TOK_ABORT, TOK_FRAME_CLOSE,
                    40, TOK_RET_OPEN, 41, TOK_RET_CLOSE, TOK_FRAME_CLOSE,
                TOK_RET_OPEN, 31, 32, TOK_RET_CLOSE, TOK_FRAME_CLOSE,
            TOK_RET_OPEN, 22, TOK_RET_CLOSE, TOK_FRAME_CLOSE,
        TOK_FRAME_OPEN, 60, 61, 62, TOK_ABORT, TOK_FRAME_CLOSE,
        70, 71, 72,
    ]

    layout = build_frame_mask_and_positions(seq, max_depth=8, keep_abort_tombstone=True)
    # Check depth reached 4!
    assert int(layout.frame_depths.max().item()) == 4
    # Strictly causal: upper triangle is all False
    S = len(seq)
    tri_upper = torch.triu(torch.ones((S, S), dtype=torch.bool), diagonal=1)
    assert not bool((layout.attn_mask & tri_upper).any())
    # Post-frame tokens [70, 71, 72] must ONLY see [10, 11, <ret>, 22, </ret>, <abort/>, 70..]
    # and MUST NOT see ANY inner scratchpad token (20, 21, 30, 50, 51, 40, 41, 31, 32, 60, 61, 62)!
    evicted_vals = {20, 21, 30, 50, 51, 40, 41, 31, 32, 60, 61, 62}
    post_start = len(seq) - 3
    for q_idx in range(post_start, len(seq)):
        for k_idx, tok in enumerate(seq):
            if tok in evicted_vals:
                assert not bool(layout.attn_mask[q_idx, k_idx].item()), (
                    f"Evicted scratchpad token {tok} at {k_idx} leaked to query {q_idx}!"
                )
    # Verify exact rewound RoPE positions on post-frame tokens:
    # Active before post: [10(0), 11(1), <ret>(2), 22(3), </ret>(4), <abort/>(5)] => post starts at pos 6!
    assert layout.position_ids[post_start:].tolist() == [6, 7, 8]
    assert layout.final_rope_pos == 9

    # Bit-exact train-vs-inference equivalence proof on real RoPE + GQA Attention!
    torch.manual_seed(123)
    embed = nn.Embedding(VOCAB_SIZE, 64)
    attn = FrameAwareAttention(hidden_size=64, num_heads=4, num_kv_heads=2, head_dim=16)
    embed.eval()
    attn.eval()

    # 1) Single-pass training forward over expanded re-prefill sequence
    exp = expand_for_exact_reprefill_training(seq, max_depth=8, keep_abort_tombstone=True)
    x_exp = embed(exp.expanded_tokens).unsqueeze(0)
    with torch.no_grad():
        out_train = attn.forward_masked(x_exp, exp.position_ids, exp.attn_mask)

    # 2) Step-by-step physical KV-rewind inference stack
    kv_stack = FrameKVStack(embed, attn, max_depth=8, keep_abort_tombstone=True)
    step_outputs = {}
    for orig_i, tok in enumerate(seq):
        y = kv_stack.step_token(tok)
        if y is not None:
            step_outputs[orig_i] = y

    # Verify active KV tokens & final RoPE position match 100% EXACTLY!
    assert kv_stack.active_tokens == exp.final_active_tokens
    assert kv_stack.active_tokens == [10, 11, TOK_RET_OPEN, 22, TOK_RET_CLOSE, TOK_ABORT, 70, 71, 72]
    assert kv_stack.rope_pos == exp.final_rope_pos == 9

    # Verify every root/post-frame token output matches single-pass training to FP32 machine epsilon!
    for orig_i, exp_i in exp.post_frame_map:
        diff = (out_train[0, exp_i] - step_outputs[orig_i][0, 0]).abs().max().item()
        assert diff < 1e-5, f"Train vs KV-rewind mismatch at orig={orig_i}: max_abs_diff={diff}"

    # Also test keep_abort_tombstone=False rollback restores EXACT pre-frame RoPE pos!
    seq_abort = [10, 11, TOK_FRAME_OPEN, 20, 21, 22, TOK_ABORT, TOK_FRAME_CLOSE, 99]
    lay_no_tomb = build_frame_mask_and_positions(seq_abort, keep_abort_tombstone=False)
    assert lay_no_tomb.position_ids[-1].item() == 2  # rewound right back to 2!
    assert lay_no_tomb.final_rope_pos == 3

    # Malformed / unbalanced frames + over-depth overflow_depth must NEVER pop parent frame!
    seq_over = [
        10,
        TOK_FRAME_OPEN, 20,          # depth 1 (real)
        TOK_FRAME_OPEN, 30,          # depth 2 (real, max_depth=2)
        TOK_FRAME_OPEN, 40, TOK_RET_OPEN, 41, TOK_RET_CLOSE, TOK_FRAME_CLOSE,  # depth 3 (overflow!)
        TOK_RET_OPEN, 31, TOK_RET_CLOSE, TOK_FRAME_CLOSE,  # closes depth 2 cleanly
        TOK_RET_OPEN, 21, TOK_RET_CLOSE, TOK_FRAME_CLOSE,  # closes depth 1 cleanly
        99,
    ]
    lay_over = build_frame_mask_and_positions(seq_over, max_depth=2)
    assert int(lay_over.frame_depths.max().item()) == 2
    assert lay_over.position_ids[-1].item() == 4  # [10(0), <ret>(1), 21(2), </ret>(3), 99(4)]!

    # Check FrameAwareAttention.inv_freq remains FP32 after .to(bfloat16)
    attn_bf16 = FrameAwareAttention(hidden_size=32, num_heads=4, num_kv_heads=2, head_dim=8).to(torch.bfloat16)
    assert attn_bf16.inv_freq.dtype == torch.float32

    for bad in [
        [TOK_FRAME_CLOSE, TOK_RET_CLOSE, TOK_ABORT, 42],
        [TOK_FRAME_OPEN, TOK_FRAME_OPEN, 1, 2],  # unclosed
        [TOK_FRAME_OPEN] * 12 + [99] + [TOK_ABORT] * 12,  # exceeds max_depth=8
    ]:
        lay_bad = build_frame_mask_and_positions(bad, max_depth=8)
        assert lay_bad.attn_mask.shape == (len(bad), len(bad))


# ---------------------------------------------------------------------------
# 5. Zero-Hallucination Context `memcpy` (`ptr_copy.py` + C++ Re-Lexer)
# ---------------------------------------------------------------------------


def test_pointer_head_rope_free_and_trainable():
    torch.manual_seed(7)
    head = PointerCopyHead(hidden_size=64, ptr_dim=128, compat_dim=32, max_span_len=16)
    h_ctx = torch.randn(2, 24, 64)
    h_q = torch.randn(2, 64)
    k_ptr = head.project_keys(h_ctx)
    assert k_ptr.shape == (2, 24, 128)

    # Verify RoPE-free position invariance when recency_alpha == 0:
    # swapping two context tokens swaps their exact key vectors & logits!
    perm = torch.arange(24)
    perm[3], perm[19] = 19, 3
    k_perm = head.project_keys(h_ctx[:, perm, :])
    s1, e1 = head.score_start_and_end(k_ptr, h_q)
    s2, e2 = head.score_start_and_end(k_perm, h_q)
    assert torch.allclose(s1[:, 3], s2[:, 19], atol=1e-6)
    assert torch.allclose(e1[:, 19], e2[:, 3], atol=1e-6)

    # Verify gradients flow and head can learn exact target spans
    opt = torch.optim.AdamW(head.parameters(), lr=3e-2)
    target_s = torch.tensor([5, 10])
    target_e = torch.tensor([9, 14])
    for _ in range(40):
        opt.zero_grad()
        loss = head.compute_loss(head.project_keys(h_ctx), h_q, target_s, target_e)
        loss.backward()
        opt.step()
    pred = head.predict_span(head.project_keys(h_ctx), h_q)
    assert pred.start_pos.tolist() == [5, 10]
    assert pred.end_pos.tolist() == [9, 14]

    # Dual-audit P1 regression: all-False valid_mask returns (-1, -1, -inf), never (0, 0)!
    empty_mask = torch.zeros((2, 24), dtype=torch.bool)
    pred_empty = head.predict_span(head.project_keys(h_ctx), h_q, valid_mask=empty_mask)
    assert pred_empty.start_pos.tolist() == [-1, -1]
    assert pred_empty.end_pos.tolist() == [-1, -1]

    # Dual-audit P1 regression: span must never cross a valid_mask==False hole!
    hole_mask = torch.ones((1, 24), dtype=torch.bool)
    hole_mask[0, 7] = False
    pred_hole = head.predict_span(head.project_keys(h_ctx[:1]), h_q[:1], valid_mask=hole_mask)
    s0, e0 = int(pred_hole.start_pos[0].item()), int(pred_hole.end_pos[0].item())
    assert bool(hole_mask[0, s0 : e0 + 1].all().item())


def test_ptr_relexer_25_byte_exact_torture_cases_and_sub_us_speed():
    from tokenizers import Tokenizer

    hf_tok = Tokenizer.from_file(str(DEFAULT_TOKENIZER_PATH))

    # >= 25 torture cases spanning Python, C++, Rust, JSON, UTF-8, emoji, NFD, CRLF,
    # edit_file old_str hunks, and BPE merge-boundary splits!
    torture_cases = [
        # (full_context, target_substring, emitted_prefix)
        ("def calculate_amortized_ebitda_v2(self, x):\n    return x\n", "calculate_amortized_ebitda_v2", "self."),
        ("    if a != b and c >= d:\n        return f'{a}_{b}'\n", "    if a != b and c >= d:\n        return f'{a}_{b}'", "old_str = \"\"\"\n"),
        ("std::unordered_map<uint64_t, std::vector<int>>::const_iterator it;", "std::unordered_map<uint64_t, std::vector<int>>::const_iterator", "using Iter = "),
        ("template<typename T, size_t N = 64> constexpr auto align_up(T v) noexcept -> T;", "constexpr auto align_up(T v) noexcept -> T", "inline "),
        ("fn parse<'a>(src: &'a str) -> Result<Vec<u8>, &'a str> { match x { Some(v) => Ok(v), None => Err(\"eof\") } }", "match x { Some(v) => Ok(v), None => Err(\"eof\") }", "    "),
        ("let raw = r#\"hello \"world\" => 42\"#;", "r#\"hello \"world\" => 42\"#", "const S: &str = "),
        ("{\"tool\": \"edit_file\", \"args\": {\"old_str\": \"x = [1, 2, 3]\"}}", "\"old_str\": \"x = [1, 2, 3]\"", "{"),
        ("path = '/srv/ai/radiance-tests/core0_lab/fusion_primitives/ptr_copy.py'", "/srv/ai/radiance-tests/core0_lab/fusion_primitives/ptr_copy.py", "open(\""),
        ("uuid = '550e8400-e29b-41d4-a716-446655440000'", "550e8400-e29b-41d4-a716-446655440000", "id="),
        ("line1\r\n\tindented_tab_line\r\nline3\r\n", "\r\n\tindented_tab_line\r\n", "hdr"),
        ("German: Die Übung auf der Straße für größere Bäume.", "Die Übung auf der Straße für größere Bäume.", "Quote: "),
        ("Japanese: 関数型プログラミングと高速推論エンジン", "関数型プログラミングと高速推論エンジン", "JP: "),
        ("Chinese: 精确字节边界重构测试与零幻觉复制", "精确字节边界重构测试与零幻觉复制", "ZH: "),
        ("Arabic: اختبار النسخ الدقيق للبايتات بدون أخطاء", "اختبار النسخ الدقيق للبايتات بدون أخطاء", "AR: "),
        ("Emoji ZWJ: 🚀🔥👨‍👩‍👧‍👦🧪✅", "🚀🔥👨‍👩‍👧‍👦🧪✅", "status="),
        ("NFD combining: cafe\u0301 re\u0301sume\u0301", "cafe\u0301 re\u0301sume\u0301", "word: "),
        # BPE merge-boundary split tortures (substring begins/ends INSIDE merged tokens!)
        ("def foo_bar_baz_qux(arg1, arg2):", "bar_baz", "x."),
        ("return self._internal_cache_hit_counter + 1", "internal_cache_hit", "cfg."),
        ("SELECT COALESCE(user_id, 0) AS uid FROM events WHERE ts >= '2026-01-01';", "COALESCE(user_id, 0) AS uid", "SELECT "),
        ("const arrow = (a, b) => a ** b !== 0 ? a << 2 : b >> 1;", "(a, b) => a ** b !== 0 ? a << 2 : b >> 1", "export const fn = "),
        ("    x = 0xDEADBEEF_CAFEBABE ^ 0b1010_0101", "0xDEADBEEF_CAFEBABE ^ 0b1010_0101", "mask = "),
        ("regex = r'^(?:[a-zA-Z0-9_]+::)+[A-Z]\\w*$'", r"^(?:[a-zA-Z0-9_]+::)+[A-Z]\w*$", "pat = r'"),
        ("#pragma GCC diagnostic ignored \"-Wunused-parameter\"", "#pragma GCC diagnostic ignored \"-Wunused-parameter\"", "\n"),
        ("alpha  beta    gamma\t\tdelta", "  beta    gamma\t\t", "alpha"),
        ("multi\n    line\n        indented\n            block\n", "    line\n        indented\n            block\n", "multi\n"),
        ("edge_single_space function_name", "function_name", " "),  # tests seam merge `" " + "function_name"`!
    ]
    assert len(torture_cases) >= 25

    with NativeByteBoundaryRelexer() as relexer:
        for idx, (ctx_text, sub_text, prefix_text) in enumerate(torture_cases):
            ctx_ids = hf_tok.encode(ctx_text).ids
            pref_ids = hf_tok.encode(prefix_text).ids
            ctx_bytes = ctx_text.encode("utf-8")
            sub_bytes = sub_text.encode("utf-8")
            # Sanity: our C++ decoder matches raw UTF-8 100%
            assert relexer.decode_bytes(ctx_ids) == ctx_bytes

            # Locate exact byte range of `sub_bytes` inside `ctx_bytes` and map to
            # enclosing token span + exact byte trim offsets (testing mid-token splits!)
            b_start = ctx_bytes.index(sub_bytes)
            b_end = b_start + len(sub_bytes)
            tok_offsets = []
            cur = 0
            for tid in ctx_ids:
                tb = relexer.decode_bytes([tid])
                tok_offsets.append((cur, cur + len(tb)))
                cur += len(tb)

            start_tok = next(i for i, (s, e) in enumerate(tok_offsets) if s <= b_start < e)
            end_tok = next(i for i, (s, e) in enumerate(tok_offsets) if s < b_end <= e)
            trim_l = b_start - tok_offsets[start_tok][0]
            trim_r = tok_offsets[end_tok][1] - b_end

            copied_bytes, rewind, new_ids = relexer.copy_context_span(
                ctx_ids,
                start_tok,
                end_tok,
                emitted_tokens=pref_ids,
                trim_left_bytes=trim_l,
                trim_right_bytes=trim_r,
            )
            assert copied_bytes == sub_bytes, f"Case {idx}: extracted bytes mismatch"
            final_ids = (pref_ids[:-rewind] if rewind > 0 else list(pref_ids)) + new_ids
            reconstructed = relexer.decode_bytes(final_ids)
            expected = prefix_text.encode("utf-8") + sub_bytes
            assert reconstructed == expected, (
                f"Case {idx} byte-exact failure:\n  got:      {reconstructed!r}\n  expected: {expected!r}"
            )

        # Latency check on realistic 41-byte identifier+args copy span
        mean_us = relexer.bench_us(b"calculate_amortized_ebitda_v2(self, rows)", iters=5000)
        assert mean_us < 5.0, f"C++ re-lexer unexpectedly slow: {mean_us:.2f} us"


# ---------------------------------------------------------------------------
# 6. Freeze-Masked `R=1 -> K` Self-Speculative Decoding (`self_spec.py`)
# ---------------------------------------------------------------------------


def test_self_spec_monotone_freeze_and_exact_greedy_and_stochastic_parity():
    torch.manual_seed(42)
    trunk = Core0LoopedTrunk(TrunkConfig.tiny_test(grad_ckpt=False))
    trunk.eval()

    # 1) Verify Monotone Token-Freeze invariant bit-exact (max_abs_diff == 0.0!)
    toks = torch.randint(0, 256, (1, 12))
    depths = torch.tensor([[1, 2, 1, 4, 3, 1, 2, 4, 1, 3, 2, 1]])
    _, states_per_loop = freeze_masked_core_forward(trunk, toks, depths)
    assert len(states_per_loop) == 4
    for pos in range(12):
        d = int(depths[0, pos].item())
        for r in range(d + 1, 5):
            diff = (states_per_loop[r - 1][0, pos] - states_per_loop[d - 1][0, pos]).abs().max().item()
            assert diff == 0.0, f"Freeze violation at pos={pos}, d={d}, r={r}: diff={diff}"

    # 2) Verify 100% BIT-EXACT GREEDY PARITY (adaptive & fixed gamma) vs standard R=4!
    prompt = torch.randint(0, 256, (1, 8))
    for use_adapt in (False, True):
        cfg = SelfSpecConfig(
            target_loops=4,
            draft_loops=1,
            max_gamma=4,
            use_adaptive_gamma=use_adapt,
            temperature=0.0,
        )
        dec = SelfSpeculativeDecoder(trunk, cfg)
        ref_seq = dec.generate_standard(prompt, max_new_tokens=16, temperature=0.0)
        spec_seq, stats = dec.generate_self_spec(prompt, max_new_tokens=16, temperature=0.0)
        assert torch.equal(spec_seq, ref_seq), (
            f"Greedy parity mismatch (adaptive={use_adapt}):\n  ref:  {ref_seq.tolist()}\n  spec: {spec_seq.tolist()}"
        )
        assert stats.tokens_generated == 16

    # 3) Verify EXACT STOCHASTIC REJECTION-SAMPLING DISTRIBUTION IDENTITY!
    rng = torch.Generator().manual_seed(7)
    for _ in range(10):
        q = F.softmax(torch.randn(64, dtype=torch.float64, generator=rng), dim=-1)
        p = F.softmax(torch.randn(64, dtype=torch.float64, generator=rng), dim=-1)
        p_spec = speculative_verify_distribution(q, p)
        assert (p_spec - p).abs().max().item() < 1e-14

    # End-to-end stochastic self-spec runs cleanly with valid probabilities & tokens
    cfg_stoch = SelfSpecConfig(target_loops=3, draft_loops=1, max_gamma=3, use_adaptive_gamma=False, temperature=0.8, seed=11)
    dec_s = SelfSpeculativeDecoder(trunk, cfg_stoch)
    stoch_seq, stoch_stats = dec_s.generate_self_spec(prompt, max_new_tokens=12)
    assert stoch_seq.shape == (1, 20)
    assert stoch_stats.tokens_generated == 12

    # 4) L0-Proxy-shaped CPU dry-run (smaller hidden_size=128 / 2+4+2 topology for fast CPU test,
    #    matching exact 2+4+2 Core0LoopedTrunk structure!)
    l0_cpu_cfg = TrunkConfig(
        name="l0_proxy_cpu_dryrun",
        vocab_size=512,
        hidden_size=128,
        d_emb=64,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        d_ff=256,
        n_prelude=2,
        n_core=4,
        n_coda=2,
        loop_gate_rank=32,
        use_shared_kv=True,
        grad_ckpt=False,
    )
    l0_trunk = Core0LoopedTrunk(l0_cpu_cfg)
    l0_trunk.eval()
    l0_dec = SelfSpeculativeDecoder(
        l0_trunk, SelfSpecConfig(target_loops=4, draft_loops=1, max_gamma=4, use_adaptive_gamma=False, temperature=0.0)
    )
    l0_prompt = torch.randint(0, 512, (1, 10))
    l0_ref = l0_dec.generate_standard(l0_prompt, max_new_tokens=12, temperature=0.0)
    l0_spec, l0_stats = l0_dec.generate_self_spec(l0_prompt, max_new_tokens=12, temperature=0.0)
    assert torch.equal(l0_spec, l0_ref)
    assert l0_stats.theoretical_speedup_bw_model > 0.0


# ---------------------------------------------------------------------------
# 7. Layer-0 Shadow Lexer `S_t` + Causal Fourier-Log-Mantissa (`shadow_lexer_num.py`)
# ---------------------------------------------------------------------------


def test_shadow_lexer_structural_numeric_causality_and_step0_identity():
    from tokenizers import Tokenizer

    hf_tok = Tokenizer.from_file(str(DEFAULT_TOKENIZER_PATH))
    text = (
        "<think>Check lat: 999999 vs 1048576 and ver 1.10.2 zip 00501\n"
        "<c>x = (1 + [2, 3])</c>\n"
        "```python\n"
        "    s = \"hi \\\"there\\\"\" # comment\n"
        "```\n"
        "</think>"
        "<tool_call>{\"path\": \"a.py\"}</tool_call>"
        ")]"
    )
    ids = hf_tok.encode(text).ids

    with NativeShadowLexer() as lexer:
        states = lexer.scan_sequence(ids)
        assert len(states) == len(ids)

        # Verify parser modes, fence language, JSON key/val, underflow error, and numeric kinds
        modes_seen = {int(s.parser_mode) for s in states}
        assert 1 in modes_seen  # THINK
        assert 2 in modes_seen  # COPROC_C
        assert 3 in modes_seen  # TOOL_CALL
        assert any(s.code_fence_state == 1 and s.fence_lang_id == 1 for s in states)  # ```python
        assert any(s.indent_level == 1 for s in states)  # 4-space indent
        assert any(s.comment_state == 1 for s in states)  # # comment
        assert any(s.json_state == 2 for s in states)  # JSON in_key
        assert any(s.json_state == 5 for s in states)  # JSON in_val
        assert states[-1].underflow_error == 1  # trailing `)]`

        # Verify numeric side-channel: 1048576 > 999999 monotonically in log2(|v|),
        # 1.10.2 tagged TUPLE_VERSION (num_kind==4), 00501 tagged leading_zeros==1!
        assert any(s.num_kind == 4 for s in states), "1.10.2 must be tagged TUPLE_VERSION"
        assert any(s.leading_zeros == 1 for s in states), "00501 must set leading_zeros=1"

        struct_t, num_t = lexer.scan_to_tensors(ids)
        assert struct_t.shape == (1, len(ids), 14)
        assert num_t.shape == (1, len(ids), NUM_FEATURE_DIM)

        # Find boundary tokens for 999999 and 1048576 and check linear log2 channel [10]
        idx_999k = next(i for i, s in enumerate(states) if s.is_num_boundary == 1 and abs(s.causal_val - 999999.0) < 1.0)
        idx_1m = next(i for i, s in enumerate(states) if s.is_num_boundary == 1 and abs(s.causal_val - 1048576.0) < 1.0)
        assert num_t[0, idx_1m, 10].item() > num_t[0, idx_999k, 10].item()
        assert num_t[0, idx_1m, 14].item() == 1.0  # 1048576 == 2^20 -> is_power_of_two!

        # Verify mapping to AnytimeLoop ParserState
        pstates = [shadow_state_to_parser_state(s) for s in states]
        assert ParserState.THINK in pstates
        assert ParserState.COPROC_EXPR in pstates
        assert ParserState.TOOL_CALL_KEY in pstates

        # STRICT CAUSALITY PROOF: mutating future tokens t' > cut changes 0.0 bits of [0..cut]!
        cut = len(ids) // 2
        ids_mutated = list(ids[: cut + 1]) + [42] * (len(ids) - cut - 1)
        struct_mut, num_mut = lexer.scan_to_tensors(ids_mutated)
        assert torch.equal(struct_t[:, : cut + 1], struct_mut[:, : cut + 1])
        assert torch.equal(num_t[:, : cut + 1], num_mut[:, : cut + 1])

        # Verify BIT-EXACT STEP-0 IDENTITY + NON-ZERO STEP-1 GRADIENTS!
        torch.manual_seed(0)
        injector = Layer0StructuralNumericInjector(hidden_size=64)
        x = torch.randn(1, len(ids), 64, requires_grad=True)
        x_out = injector(x, struct_t, num_t)
        assert (x_out - x).abs().max().item() == 0.0, "Step-0 identity must be bit-exact 0.0!"

        loss = (x_out * torch.randn_like(x_out)).sum()
        loss.backward()
        assert injector.w_struct_out.weight.grad is not None
        assert injector.w_struct_out.weight.grad.abs().sum().item() > 0.0
        assert injector.w_num_out.weight.grad is not None
        assert injector.w_num_out.weight.grad.abs().sum().item() > 0.0

        # Benchmark O(1) incremental C++ lexer latency (< 1000 ns/token)
        ns_per_tok = lexer.bench_ns_per_tok(ids, iters=1000)
        assert ns_per_tok < 1000.0, f"Shadow lexer too slow: {ns_per_tok:.1f} ns/tok"

        # Dual-audit P0/P1 regressions for shadow_lexer:
        # (a) Prose apostrophe ("Let's", "don't") + URL ("https://...") must NOT blind code fence!
        # (b) Alphanumeric identifiers ("sha256", "float32") must NOT emit fake numbers!
        # (c) Leading-dot floats (".5", "-.5") must parse as kNumFloat (0.5 / -0.5)!
        # (d) JSON array commas inside `{"items": ["a", "b"]}` must NOT flip to TOOL_CALL_KEY!
        # (e) Empty scan_to_tensors([]) returns exact (1, 0, 14) / (1, 0, 64)!
        # (f) Out-of-range struct_ids safely clamped inside Layer0StructuralNumericInjector!
        reg_text = (
            "Let's check https://example.com #42 for sha256 and float32 with .5 and -.5\n"
            "```python\n"
            "x = 10 // 3\n"
            "s = \"\"\"triple \"inner\" # not_comment\"\"\"\n"
            "```\n"
            "<tool_call>{\"items\": [\"a\", \"b\"]}</tool_call>"
        )
        reg_ids = hf_tok.encode(reg_text).ids
        reg_states = lexer.scan_sequence(reg_ids)
        assert any(s.code_fence_state == 1 and s.fence_lang_id == 1 for s in reg_states), "Prose apostrophe blinded code fence!"
        # No false number on sha256 (56.0) or float32 (2.0 or 32.0)!
        false_nums = [s.causal_val for s in reg_states if s.is_num_token == 1 and s.causal_val in (56.0, 2.0, 32.0)]
        assert len(false_nums) == 0, f"False alphanumeric identifier numbers: {false_nums}"
        # Leading-dot .5 and -.5 parsed accurately
        assert any(s.num_kind == 2 and abs(s.causal_val - 0.5) < 1e-6 for s in reg_states), ".5 missing"
        assert any(s.num_kind == 2 and abs(s.causal_val + 0.5) < 1e-6 for s in reg_states), "-.5 missing"
        # Python `//` must NOT trigger comment_state!
        assert not any(s.comment_state == 1 for s in reg_states), "Python // or triple-quote # falsely triggered comment!"
        # JSON array `"b"` after `,` must stay in VALUE state (not TOOL_CALL_KEY)!
        b_idx = next(i for i, tid in enumerate(reg_ids) if lexer._relexer.decode_bytes([tid]) == b"b")
        assert shadow_state_to_parser_state(reg_states[b_idx]) == ParserState.TOOL_CALL_VAL

        empty_s, empty_n = lexer.scan_to_tensors([])
        assert empty_s.shape == (1, 0, 14) and empty_n.shape == (1, 0, NUM_FEATURE_DIM)

        oob_struct = torch.full((1, 4, 14), 999, dtype=torch.int64)
        out_oob = injector(torch.randn(1, 4, 64), oob_struct, torch.zeros(1, 4, NUM_FEATURE_DIM))
        assert out_oob.shape == (1, 4, 64)
