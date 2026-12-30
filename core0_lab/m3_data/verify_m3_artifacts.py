# SPDX-License-Identifier: Apache-2.0
"""Independent Post-Build Verification Audit for Core 0 Stage C3 M3 Shards & Arm F3 Bloom."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_CORE0_LAB = _THIS_DIR.parent
_REPO_ROOT = _CORE0_LAB.parent
_TOK_DIR = _CORE0_LAB / "tokenizer_64k"
for _p in (str(_REPO_ROOT), str(_TOK_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sealed_vault_firewall import SealedVaultFirewall
from tokenizers import Tokenizer
from core0_lab.m3_data.build_arm_f3_bloom import (
    ORDER_NAMES,
    ArmF3StaticBloom,
    splitmix64_np_u64,
)
from core0_lab.m3_data.build_m3_shards import (
    DEFAULT_OUT_DIR,
    DEFAULT_TOKENIZER_PATH,
    DEFAULT_VAULT_SIG_PATH,
    STRANGER_BIOMED_RE,
    STRANGER_RTL_RE,
    TOK_BOS,
    TOK_EOS,
)


def main() -> None:
    t0 = time.monotonic()
    root = DEFAULT_OUT_DIR
    manifest = json.loads((root / "shard_manifest.json").read_text(encoding="utf-8"))
    dev_manifest = json.loads((root / "dev_locked" / "dev_locked_manifest.json").read_text(encoding="utf-8"))
    bloom_json = json.loads((root / "arm_f3_crossdoc_bloom.json").read_text(encoding="utf-8"))

    tok = Tokenizer.from_file(str(DEFAULT_TOKENIZER_PATH))
    fw = SealedVaultFirewall.load(DEFAULT_VAULT_SIG_PATH)

    # 1. Verify EVERY shard's doc_offsets integrity & BOS/EOS framing
    all_shard_entries = []
    for grp_key in ("train_pillars", "ephemeral_pools", "stranger_eval"):
        for dom, dm in manifest[grp_key].items():
            for sm in dm["shards"]:
                all_shard_entries.append((grp_key, dom, sm))

    for grp_key, dom, sm in all_shard_entries:
        tp = root / sm["tokens_file"]
        op = root / sm["doc_offsets_file"]
        assert tp.is_file() and op.is_file(), f"Missing shard files: {tp}"
        n_tok = tp.stat().st_size // 2
        assert tp.stat().st_size % 2 == 0
        assert n_tok == int(sm["num_tokens"]), f"Token count mismatch on {tp}"
        offs = np.fromfile(op, dtype=np.uint64)
        assert offs.size == int(sm["num_docs"]) + 1
        assert int(offs[0]) == 0 and int(offs[-1]) == n_tok
        assert bool(np.all(offs[1:] > offs[:-1])), f"Non-monotonic offsets in {op}"
        # Spot-check first & last doc framing
        mm = np.memmap(tp, dtype=np.uint16, mode="r")
        assert int(mm[0]) == TOK_BOS and int(mm[int(offs[1]) - 1]) == TOK_EOS
        assert int(mm[int(offs[-2])]) == TOK_BOS and int(mm[-1]) == TOK_EOS

    # 2. Independent Stratified Decoded-Document Audit (2,400 docs across all non-stranger shards!)
    rng = np.random.default_rng(20261230)
    checked_non_stranger = 0
    fw_leaks = 0
    biomed_leaks = 0
    rtl_leaks = 0

    for grp_key in ("train_pillars", "ephemeral_pools"):
        for dom, dm in manifest[grp_key].items():
            for sm in dm["shards"]:
                tp = root / sm["tokens_file"]
                op = root / sm["doc_offsets_file"]
                mm = np.memmap(tp, dtype=np.uint16, mode="r")
                offs = np.fromfile(op, dtype=np.uint64)
                n_docs = offs.size - 1
                n_pick = min(40, n_docs)
                picks = rng.choice(n_docs, size=n_pick, replace=False)
                for d in picks:
                    a, b = int(offs[d]), int(offs[d + 1])
                    # Strip outer BOS/EOS
                    ids = mm[a + 1 : b - 1].tolist()
                    txt = tok.decode(ids, skip_special_tokens=True)
                    checked_non_stranger += 1
                    if fw.check_text(txt).contaminated:
                        fw_leaks += 1
                    if STRANGER_BIOMED_RE.search(txt):
                        biomed_leaks += 1
                    if STRANGER_RTL_RE.search(txt):
                        rtl_leaks += 1

    # Also check dev_balanced_2m.u16 (100 docs)
    db_mm = np.memmap(root / "dev_locked" / "dev_balanced_2m.u16", dtype=np.uint16, mode="r")
    db_offs = np.fromfile(root / "dev_locked" / "dev_balanced_2m.doc_offsets.u64", dtype=np.uint64)
    for d in rng.choice(db_offs.size - 1, size=min(100, db_offs.size - 1), replace=False):
        a, b = int(db_offs[d]), int(db_offs[d + 1])
        txt = tok.decode(db_mm[a + 1 : b - 1].tolist(), skip_special_tokens=True)
        checked_non_stranger += 1
        if fw.check_text(txt).contaminated:
            fw_leaks += 1
        if STRANGER_BIOMED_RE.search(txt):
            biomed_leaks += 1
        if STRANGER_RTL_RE.search(txt):
            rtl_leaks += 1

    # Verify Stranger Eval domains have authentic target domain content & 0 Sealed-Vault overlap
    stranger_audit: Dict[str, Dict[str, object]] = {}
    for sdom, pat in (("bio_med", STRANGER_BIOMED_RE), ("hardware_rtl_verilog", STRANGER_RTL_RE)):
        tp = root / "stranger_eval" / sdom / "eval.u16"
        op = root / "stranger_eval" / sdom / "eval.doc_offsets.u64"
        mm = np.memmap(tp, dtype=np.uint16, mode="r")
        offs = np.fromfile(op, dtype=np.uint64)
        n_pick = min(100, offs.size - 1)
        s_fw = 0
        s_match = 0
        for d in rng.choice(offs.size - 1, size=n_pick, replace=False):
            a, b = int(offs[d]), int(offs[d + 1])
            txt = tok.decode(mm[a + 1 : b - 1].tolist(), skip_special_tokens=True)
            if fw.check_text(txt).contaminated:
                s_fw += 1
            if pat.search(txt):
                s_match += 1
        stranger_audit[sdom] = {
            "docs_checked": n_pick,
            "sealed_vault_leaks": s_fw,
            "domain_signal_match_pct": round(100.0 * s_match / max(n_pick, 1), 1),
        }

    # 3. Independent Reload & FPR Check on arm_f3_crossdoc_bloom.bin
    bloom = ArmF3StaticBloom.load(root / "arm_f3_crossdoc_bloom.bin")
    bloom_audit: Dict[str, Dict[str, object]] = {}
    for o_idx, name in enumerate(ORDER_NAMES):
        ob = bloom.orders[name]
        unseen = rng.integers(0, (1 << 63) - 1, size=200_000, dtype=np.uint64)
        fpr = float(ob.is_admitted_keys(unseen).mean())
        assert fpr < 0.001, f"Bloom FPR exceeded 0.1% on {name}: {fpr}"
        # Verify 1-bit -> 2-bit parity on 1,000 keys (check byte-level mapping directly without allocating full 2B array)
        probe_keys = unseen[:1000]
        res_1b = ob.is_admitted_keys(probe_keys)
        mask = np.uint64(ob.num_slots - 1)
        res_manual = np.ones(probe_keys.size, dtype=np.bool_)
        for s in ob.seeds:
            pos = splitmix64_np_u64(probe_keys ^ np.uint64(s)) & mask
            bit = (ob.bits[pos >> np.uint64(3)] >> (pos & np.uint64(7))) & np.uint8(1)
            res_manual &= (bit == 1)
        assert np.array_equal(res_1b, res_manual), f"C++ vs NumPy Bloom query mismatch on {name}"
        bloom_audit[name] = {
            "num_slots": ob.num_slots,
            "num_hashes": ob.num_hashes,
            "bytes_mib": round(ob.bits.size / (1024 * 1024), 2),
            "independent_200k_fpr_pct": round(fpr * 100.0, 5),
            "cpp_vs_numpy_query_parity": True,
        }

    # 4. Assert zero leaks!
    assert fw_leaks == 0, f"Sealed-Vault leaks detected: {fw_leaks}/{checked_non_stranger}"
    assert biomed_leaks == 0, f"bio_med quarantine leaks detected: {biomed_leaks}/{checked_non_stranger}"
    assert rtl_leaks == 0, f"RTL quarantine leaks detected: {rtl_leaks}/{checked_non_stranger}"
    for sdom, sa in stranger_audit.items():
        assert sa["sealed_vault_leaks"] == 0, f"Stranger {sdom} Sealed-Vault leak!"

    result = {
        "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "total_shards_checked": len(all_shard_entries),
        "non_stranger_decoded_docs_audited": checked_non_stranger,
        "sealed_vault_leaks": fw_leaks,
        "quarantine_biomed_leaks": biomed_leaks,
        "quarantine_rtl_leaks": rtl_leaks,
        "stranger_eval_audit": stranger_audit,
        "arm_f3_bloom_audit": bloom_audit,
        "dev_locked_balanced_tokens": dev_manifest["balanced_suite"]["total_tokens"],
        "dev_locked_c_masked_tokens": dev_manifest["c_masked_suite"]["total_tokens"],
        "all_checks_passed": True,
    }
    (root / "verification_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
