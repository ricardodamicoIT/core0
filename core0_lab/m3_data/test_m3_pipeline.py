# SPDX-License-Identifier: Apache-2.0
"""Unit Tests for Core 0 Stage C3 M3 Shard Pipeline & Arm F3 Offline Cross-Doc Bloom."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

import ctypes
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core0_lab.m3_data.build_arm_f3_bloom import (
    BLOOM_SEED_BASES,
    ORDER_NAMES,
    ORDER_SALTS,
    ArmF3StaticBloom,
    build_arm_f3_bloom,
    hash_ngram_keys_np_u64,
    load_native_accel,
    splitmix64_np_u64,
)
from core0_lab.m3_data.build_m3_shards import (
    DEFAULT_TOKENIZER_PATH,
    DEFAULT_VAULT_SIG_PATH,
    check_quarantine,
    is_clean_prose_license,
    is_permissive_code_license,
)


def test_spdx_license_gates() -> None:
    assert is_permissive_code_license(["MIT"])
    assert is_permissive_code_license(["Apache-2.0", "BSD-3-Clause"])
    assert is_permissive_code_license(["CC0-1.0"])
    assert not is_permissive_code_license(["GPL-3.0"])
    assert not is_permissive_code_license(["MIT", "LGPL-2.1"])
    assert not is_permissive_code_license(["AGPL-3.0"])
    assert not is_permissive_code_license(["CC-BY-NC-4.0"])
    assert not is_permissive_code_license([])

    assert is_clean_prose_license("Public Domain")
    assert is_clean_prose_license("CC-BY-4.0")
    assert is_clean_prose_license("CC-BY-SA-4.0")
    assert is_clean_prose_license("ODC-By-1.0")
    assert not is_clean_prose_license("CC-BY-NC-SA-4.0")
    assert not is_clean_prose_license("CC-BY-ND-4.0")
    assert not is_clean_prose_license("GPL-2.0")
    assert not is_clean_prose_license("All rights reserved")


def test_stranger_quarantine_p0_6() -> None:
    assert check_quarantine("module alu(input clk); always @(posedge clk) q <= d; endmodule") == "hardware_rtl_verilog"
    assert check_quarantine("clean python code", {"language": "Verilog"}) == "hardware_rtl_verilog"
    assert check_quarantine("clean code", {"path": "/src/rtl/core.sv"}) == "hardware_rtl_verilog"
    assert check_quarantine("Randomized controlled trial of 200 patients with carcinoma (PMID: 123456).") == "bio_med"
    assert check_quarantine("clean text", {"s2fieldsofstudy": ["Medicine"]}) == "bio_med"
    assert check_quarantine("clean text", {"site": "biology.stackexchange.com"}) == "bio_med"
    assert check_quarantine("clean text", {"url": "https://bio.libretexts.org/foo"}) == "bio_med"
    assert check_quarantine(
        "def quicksort(arr): return arr if len(arr) <= 1 else quicksort([x for x in arr[1:] if x < arr[0]])",
        {"language": "Python", "path": "/src/sort.py"},
    ) is None


def test_cpp_vs_numpy_hash_and_crossdoc_df3_exactness() -> None:
    """Verify:
    1. C++ SplitMix64 hash_ngram_keys matches NumPy bit-for-bit across all 4 orders.
    2. Within-document repeats (e.g. 500x in 1 doc, or 2 docs) are REJECTED (df < 3).
    3. Cross-document boundary tokens NEVER form bogus n-grams.
    4. Exact cross-document df >= 3 keys are 100% admitted, with FPR < 0.1%.
    5. 1-bit -> 2-bit BloomAdmissionFilter expansion matches bit-for-bit.
    """
    lib = load_native_accel()
    lut = np.fromfile(_REPO_ROOT / "core0_lab/tokenizer_64k/code_safe_canonical_lut.bin", dtype="<u4")
    assert lut.size == 65_536

    # 1. Hash parity
    sample = lut[:128].copy()
    for o_idx, name in enumerate(ORDER_NAMES):
        n_out = len(sample) - (1 if o_idx == 0 else (3 if o_idx == 2 else 2))
        c_out = np.empty(n_out, dtype=np.uint64)
        lib.c0_hash_order_array(
            sample.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.c_uint64(len(sample)),
            ctypes.c_int(o_idx),
            c_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        salt = ORDER_SALTS[o_idx]
        if o_idx == 0:
            py_out = hash_ngram_keys_np_u64((sample[:-1], sample[1:]), salt)
        elif o_idx == 1:
            py_out = hash_ngram_keys_np_u64((sample[:-2], sample[2:]), salt)
        elif o_idx == 2:
            py_out = hash_ngram_keys_np_u64((sample[:-3], sample[3:]), salt)
        else:
            py_out = hash_ngram_keys_np_u64((sample[:-2], sample[1:-1], sample[2:]), salt)
        assert np.array_equal(c_out, py_out), f"Hash mismatch on {name}"

    # 2. Construct synthetic train shard with exact doc boundaries:
    #   - N-gram (100, 200, 300, 400): appears in 3 distinct docs -> MUST be admitted (df = 3)!
    #   - N-gram (500, 600, 700, 800): repeats 50x inside ONE doc -> MUST be REJECTED (df = 1)!
    #   - N-gram (900, 901, 902, 903): appears in 2 distinct docs -> MUST be REJECTED (df = 2)!
    #   - Cross-boundary pair (1111 at end of doc, 2222 at start of next doc) x 5 -> MUST be REJECTED (df = 0)!
    docs = [
        [100, 200, 300, 400, 1111],
        [2222, 100, 200, 300, 400, 1111],
        [2222, 100, 200, 300, 400, 1111],
        [2222] + [500, 600, 700, 800] * 50 + [1111],
        [2222, 900, 901, 902, 903, 1111],
        [2222, 900, 901, 902, 903],
    ]
    flat = []
    offsets = [0]
    for d in docs:
        flat.extend(d)
        offsets.append(len(flat))

    with tempfile.TemporaryDirectory(prefix="test_m3_f3_") as td:
        root = Path(td)
        sh_dir = root / "train" / "prose"
        sh_dir.mkdir(parents=True)
        np.asarray(flat, dtype=np.uint16).tofile(sh_dir / "shard_0000.u16")
        np.asarray(offsets, dtype=np.uint64).tofile(sh_dir / "shard_0000.doc_offsets.u64")

        out_bin = root / "arm_f3.bin"
        out_js = root / "arm_f3.json"
        receipt = build_arm_f3_bloom(
            shard_dir=root,
            lut_path=_REPO_ROOT / "core0_lab/tokenizer_64k/code_safe_canonical_lut.bin",
            out_bin_path=out_bin,
            out_json_path=out_js,
            min_df=3,
            min_num_slots=(1 << 20),
            min_slots_per_key=32,
            num_stripes=2,
            threads=2,
        )
        assert receipt["orders"]["bigram"]["empirical_fpr"] < 0.001

        bloom = ArmF3StaticBloom.load(out_bin)
        # Check bigram order
        c_ok = lut[np.asarray([100, 200], dtype=np.int64)]
        c_rep1 = lut[np.asarray([500, 600], dtype=np.int64)]
        c_df2 = lut[np.asarray([900, 901], dtype=np.int64)]
        c_cross = lut[np.asarray([1111, 2222], dtype=np.int64)]

        k_ok = hash_ngram_keys_np_u64((c_ok[:1], c_ok[1:]), ORDER_SALTS[0])
        k_rep1 = hash_ngram_keys_np_u64((c_rep1[:1], c_rep1[1:]), ORDER_SALTS[0])
        k_df2 = hash_ngram_keys_np_u64((c_df2[:1], c_df2[1:]), ORDER_SALTS[0])
        k_cross = hash_ngram_keys_np_u64((c_cross[:1], c_cross[1:]), ORDER_SALTS[0])

        bg = bloom.orders["bigram"]
        assert bool(bg.is_admitted_keys(k_ok)[0]) is True
        assert bool(bg.is_admitted_keys(k_rep1)[0]) is False
        assert bool(bg.is_admitted_keys(k_df2)[0]) is False
        assert bool(bg.is_admitted_keys(k_cross)[0]) is False

        # Check 1-bit -> 2-bit BloomAdmissionFilter expansion exact equivalence!
        packed2 = bg.to_2bit_packed_counters()
        assert packed2.size == bg.num_slots // 4
        seeds_u64 = np.asarray(bg.seeds, dtype=np.uint64)
        test_keys = np.concatenate([k_ok, k_rep1, k_df2, k_cross])
        for k, expected in zip(test_keys, [True, False, False, False]):
            min_cnt = 3
            for s in seeds_u64:
                pos = int(splitmix64_np_u64(np.asarray([k ^ s], dtype=np.uint64))[0] & np.uint64(bg.num_slots - 1))
                cnt = (int(packed2[pos >> 2]) >> ((pos & 3) * 2)) & 0x03
                min_cnt = min(min_cnt, cnt)
            assert (min_cnt >= 3) is expected
