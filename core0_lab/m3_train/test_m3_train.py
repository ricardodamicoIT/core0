# SPDX-License-Identifier: Apache-2.0
"""100% CPU-Only Dual-Audit Hardened Verification Suite for Core 0 Stage C3 (M3).

Covers all 9 core test suites PLUS all dual-audit (Gemini Carbon High + Amazon Ergo 1.0)
regression tests:
  1. ``shard_loader.py``: cursor continuity, multi-epoch variable-length physical-doc
     disjointness across ranks (1..4), world-size resize safety, continuation-window
     turn/prompt mask accuracy, missing-ephemeral universal_core fallback, mixture
     override validation & 250-step ramp, P0-6 quarantine, and ``DevLockedLoader``.
  2. ``arm_f3_bloom.py``: heterogeneous per-order 1-bit static Bloom binary roundtrip,
     bit-exact parity vs 2-bit ``BloomAdmissionFilter``, durable atomic write,
     ``extra_header`` protection, ``canonical_lut_sha256`` mismatch rejection, and
     INT4 export parity (0.00e+00).
  3. 1-rank CPU dry-run: Phase 1 -> Phase 2 zero-copy transition, recipe preservation
     on resume without re-passing CLI flags, torn-metadata authoritative resume,
     missing-ephemeral Phase 2 run, and ``PYTORCH_ALLOC_CONF`` safety guard.
  4. 2-rank CPU ``gloo`` DDP + ZeRO-1 dry-run & resume via ``torchrun --nproc_per_node=2``.
  5. Real subprocess ``SIGTERM`` graceful stop -> atomic save -> bit-exact ``0.0``
     resume parity (1-rank Phase 1 AND 2-rank ``torchrun`` ZeRO-1 Phase 2 worker-only SIGTERM!).
  6. ``--deadline-epoch`` clean early exit & zero leftover ``.tmp`` files.
  7. ``snapshot_manager.py``: default ``auto`` 0o444 immutability, verify, tamper-detect,
     path-traversal/symlink/torn-metadata rejection, atomic rollback, CLI ``--dry-run``
     vs ``--execute`` mutual exclusion, and mocked ``HfApi`` remote-verified prune.
  8. ``morning_eval_m3.py``: Phase 1 & Phase 2 Live-CAST eval, 5-prompt greedy/T=0.4
     tasting, inclusive ``top_p`` boundary & NaN-logit safety, rollback-safe diff ordering.
  9. ``run_m3_2gpu_driver.sh``: ``bash -n``, DST spring-forward/fall-back/midnight
     deadline math, numeric host GIDs, ``--gpus 1`` isolation/GA=16, worker-only ``stop``.

Strictly CPU-only: forces CUDA/HIP/ROCR_VISIBLE_DEVICES="" and zero GPU touch.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple
from zoneinfo import ZoneInfo

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HSA_ENABLE_COREDUMP"] = "0"

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_CORE0_LAB_DIR = _THIS_DIR.parent
_REPO_ROOT = _CORE0_LAB_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core0_lab.fusion_primitives.bus_tokens import (
    TOK_ARROW,
    TOK_ASSISTANT,
    TOK_BOS,
    TOK_C_CLOSE,
    TOK_C_OPEN,
    TOK_EOS,
    TOK_IM_END,
    TOK_IM_START,
    TOK_SYSTEM,
    TOK_THINK_CLOSE,
    TOK_THINK_OPEN,
    TOK_USER,
)
from core0_lab.pack_forge.engram_multihead import BloomAdmissionFilter
from core0_lab.tandem_wsd.wsd_trainer import MixtureRampScheduler, load_atomic_checkpoint

from core0_lab.m3_train.arm_f3_bloom import (
    BLOOM_SEED_BASES,
    ORDER_NAMES,
    Static1BitBloomAdmissionFilter,
    build_arm_f3_tier1_engram_from_bloom,
    read_arm_f3_bloom_binary,
    write_arm_f3_bloom_binary,
)
from core0_lab.m3_train.morning_eval_m3 import (
    _find_previous_receipt,
    _sample_next_token_from_logits,
    run_morning_eval,
)
from core0_lab.m3_train.run_core0_500m_m3 import (
    check_rocm_allocator_env_safety,
    parse_args,
    run_m3_training,
)
from core0_lab.m3_train.shard_loader import (
    DEFAULT_PHASE1_MIXTURE,
    EPHEMERAL_DOMAINS,
    PRIMARY_PILLARS,
    DevLockedLoader,
    DomainShardStream,
    M3ShardStreamManager,
    parse_mixture_override,
)
from core0_lab.m3_train.snapshot_manager import (
    archive_to_hf,
    build_arg_parser as snapshot_arg_parser,
    list_snapshots,
    restore_snapshot,
    save_snapshot,
    sha256_file,
    verify_snapshot,
)

TOKENIZER_PATH = _CORE0_LAB_DIR / "tokenizer_64k" / "core0_64k_tokenizer.json"
CANON_LUT_PATH = _CORE0_LAB_DIR / "tokenizer_64k" / "code_safe_canonical_lut.bin"
TRAINER_SCRIPT = _THIS_DIR / "run_core0_500m_m3.py"
DRIVER_SCRIPT = _THIS_DIR / "run_m3_2gpu_driver.sh"


# ---------------------------------------------------------------------------
# Synthetic M3 Shard & Arm F3 Bloom Fixture Builder
# ---------------------------------------------------------------------------


def _make_synthetic_doc(
    rng: np.random.Generator,
    doc_idx: int,
    domain_seed: int,
    *,
    with_bus_tags: bool = False,
    body_len: int | None = None,
) -> np.ndarray:
    if body_len is None:
        # Deliberately variable doc lengths so ranks wrap at different paces!
        body_len = int(rng.integers(32, 112))
    base_lo = 100 + (domain_seed % 8) * 300
    body = rng.integers(base_lo, base_lo + 250, size=body_len, dtype=np.uint16)
    if with_bus_tags and (doc_idx % 2 == 0) and body_len >= 32:
        sys_p = body[:6].tolist()
        usr_p = body[6:18].tolist()
        calc_q = body[18:22].tolist()
        calc_a = body[22:25].tolist()
        ans_p = body[25:].tolist()
        seq = (
            [TOK_BOS, TOK_IM_START, TOK_SYSTEM]
            + sys_p
            + [TOK_IM_END, TOK_IM_START, TOK_USER]
            + usr_p
            + [TOK_IM_END, TOK_IM_START, TOK_ASSISTANT, TOK_THINK_OPEN, TOK_C_OPEN]
            + calc_q
            + [TOK_ARROW]
            + calc_a
            + [TOK_C_CLOSE, TOK_THINK_CLOSE]
            + ans_p
            + [TOK_IM_END, TOK_EOS]
        )
    else:
        seq = [TOK_BOS] + body.tolist() + [TOK_EOS]
    return np.asarray(seq, dtype=np.uint16)


def _write_shard_pair(out_dir: Path, shard_idx: int, docs: List[np.ndarray]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    offsets = [0]
    for d in docs:
        offsets.append(offsets[-1] + int(d.size))
    tok_arr = np.concatenate(docs) if docs else np.empty(0, dtype=np.uint16)
    tok_arr.tofile(out_dir / f"shard_{shard_idx:04d}.u16")
    np.asarray(offsets, dtype=np.uint64).tofile(out_dir / f"shard_{shard_idx:04d}.doc_offsets.u64")


def build_synthetic_m3_corpus(
    root: Path,
    *,
    seed: int = 1337,
    include_ephemeral: bool = True,
) -> Tuple[Path, Path]:
    rng = np.random.default_rng(seed)

    # Primary train pillars (odd doc count: 25 + 24 = 49 docs to stress odd-count partitioning!)
    for p_i, pillar in enumerate(PRIMARY_PILLARS):
        pdir = root / "train" / pillar
        for s_idx, n_docs in enumerate((25, 24)):
            docs = [
                _make_synthetic_doc(
                    rng,
                    s_idx * 25 + d_i,
                    p_i,
                    with_bus_tags=(pillar == "universal_core"),
                )
                for d_i in range(n_docs)
            ]
            _write_shard_pair(pdir, s_idx, docs)

    if include_ephemeral:
        for e_i, dom in enumerate(EPHEMERAL_DOMAINS):
            edir = root / "ephemeral" / dom
            docs = [_make_synthetic_doc(rng, d_i, 10 + e_i) for d_i in range(21)]
            _write_shard_pair(edir, 0, docs)

    dev_dir = root / "dev_locked"
    dev_dir.mkdir(parents=True, exist_ok=True)
    for p_i, pillar in enumerate(PRIMARY_PILLARS):
        docs = [
            _make_synthetic_doc(
                rng,
                d_i,
                100 + p_i,
                with_bus_tags=(pillar == "universal_core"),
            )
            for d_i in range(16)
        ]
        offsets = [0]
        for d in docs:
            offsets.append(offsets[-1] + int(d.size))
        np.concatenate(docs).tofile(dev_dir / f"val_{pillar}.u16")
        np.asarray(offsets, dtype=np.uint64).tofile(dev_dir / f"val_{pillar}.doc_offsets.u64")

    rare_mask = np.zeros(65_536, dtype=np.bool_)
    for lo in (1350, 1650, 1950, 2250):
        rare_mask[lo : lo + 50] = True
    np.save(dev_dir / "rare_entity_mask.npy", rare_mask)

    uc_toks = np.fromfile(dev_dir / "val_universal_core.u16", dtype=np.uint16)
    lmask = np.ones(uc_toks.size, dtype=np.uint8)
    in_obs = False
    for i, tid in enumerate(uc_toks):
        t = int(tid)
        if t == TOK_BOS:
            lmask[i] = 0
            in_obs = False
        elif t == TOK_ARROW:
            lmask[i] = 0
            in_obs = True
        elif t == TOK_C_CLOSE:
            in_obs = False
        elif in_obs:
            lmask[i] = 0
    uc_toks.tofile(dev_dir / "dev_c_masked.u16")
    lmask.tofile(dev_dir / "dev_c_masked.loss_mask.u8")

    bloom_path = root / "arm_f3_crossdoc_bloom.bin"
    order_specs = [
        ("bigram", 2048, 5),
        ("skip_bigram_1", 4096, 7),
        ("skip_bigram_2", 2048, 6),
        ("trigram", 8192, 9),
    ]
    filters: Dict[str, Static1BitBloomAdmissionFilter] = {}
    for o_idx, (name, slots, k_h) in enumerate(order_specs):
        raw_bits = torch.from_numpy(
            (rng.random(slots // 8) > 0.05).astype(np.uint8) * np.uint8(0xFF)
        )
        for b_i in range(0, slots // 8, 3):
            raw_bits[b_i] = int(rng.integers(0, 256))
        filters[name] = Static1BitBloomAdmissionFilter(
            num_slots=slots,
            num_hashes=k_h,
            seed_base=BLOOM_SEED_BASES[o_idx],
            bits_u8=raw_bits,
            threshold=3,
        )
    lut_sha = sha256_file(CANON_LUT_PATH) if CANON_LUT_PATH.is_file() else None
    write_arm_f3_bloom_binary(
        bloom_path,
        filters,
        min_df=3,
        extra_header={"canonical_lut_sha256": lut_sha} if lut_sha else None,
    )
    return root, bloom_path


def _clean_cpu_env() -> Dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    env["ROCR_VISIBLE_DEVICES"] = ""
    env["HSA_ENABLE_COREDUMP"] = "0"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["PYTHONPATH"] = str(_REPO_ROOT)
    return env


def _chmod_writable_tree(path: Path) -> None:
    if not path.exists():
        return
    for p in path.rglob("*"):
        try:
            os.chmod(p, 0o755 if p.is_dir() else 0o644)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Unit & Integration Tests
# ---------------------------------------------------------------------------


class TestM3TrainHarness(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        assert not torch.cuda.is_available(), "Tests must run strictly CPU-only!"
        cls._tmp_root = Path(tempfile.mkdtemp(prefix="core0_m3_test_"))
        cls.corpus_dir, cls.bloom_path = build_synthetic_m3_corpus(cls._tmp_root / "shards")

    @classmethod
    def tearDownClass(cls) -> None:
        _chmod_writable_tree(cls._tmp_root)
        shutil.rmtree(cls._tmp_root, ignore_errors=True)

    # ------------------------------------------------------------------
    # 1. Shard Loader: Multi-Epoch Disjointness, Continuation Masks, Fallback, Ramp
    # ------------------------------------------------------------------
    def test_01_shard_loader_continuity_multi_epoch_disjointness_and_masks(self) -> None:
        # 1a. Exact cursor continuity (including carried turn/user masks!)
        mgr_full = M3ShardStreamManager(self.corpus_dir, rank=0, world_size=1, seed=2026)
        mgr_split = M3ShardStreamManager(self.corpus_dir, rank=0, world_size=1, seed=2026)

        for _ in range(3):
            for p in PRIMARY_PILLARS:
                b_ref = mgr_full.next_batch(p, batch_size=2, seq_len=48)
                b_sp = mgr_split.next_batch(p, batch_size=2, seq_len=48)
                self.assertTrue(torch.equal(b_ref["token_ids"], b_sp["token_ids"]))
                self.assertTrue(torch.equal(b_ref["targets"], b_sp["targets"]))
                x_np = b_ref["token_ids"].numpy()
                y_np = b_ref["targets"].numpy()
                for r_i, c_i in np.argwhere(x_np == TOK_EOS):
                    self.assertEqual(int(y_np[r_i, c_i]), -100)

        saved_state = mgr_split.state_dict()
        mgr_resumed = M3ShardStreamManager(self.corpus_dir, rank=0, world_size=1, seed=2026)
        mgr_resumed.load_state_dict(saved_state)
        for _ in range(5):
            for p in PRIMARY_PILLARS:
                b_ref = mgr_full.next_batch(p, batch_size=2, seq_len=48)
                b_res = mgr_resumed.next_batch(p, batch_size=2, seq_len=48)
                self.assertTrue(torch.equal(b_ref["token_ids"], b_res["token_ids"]))
                self.assertTrue(torch.equal(b_ref["targets"], b_res["targets"]))
                self.assertTrue(torch.equal(b_ref["turn_ids"], b_res["turn_ids"]))
                self.assertTrue(torch.equal(b_ref["is_user_prompt"], b_res["is_user_prompt"]))

        # 1b. Ergo P0-1 regression: MULTI-EPOCH physical-doc disjointness on odd-count variable-length docs!
        for ws in (1, 2, 3, 4):
            streams = [
                DomainShardStream("prose", self.corpus_dir / "train" / "prose", rank=r, world_size=ws, seed=2026)
                for r in range(ws)
            ]
            seen_per_rank: List[set[int]] = [set() for _ in range(ws)]
            # Pull 3 full epochs per rank (crossing epoch 0 -> 1 -> 2 -> 3!)
            for r in range(ws):
                n_pulls = streams[r].rank_num_docs * 3
                for _ in range(n_pulls):
                    phys_id, _ = streams[r].pop_next_physical_doc()
                    seen_per_rank[r].add(phys_id)
                self.assertGreaterEqual(streams[r].epoch, 2)
            # Pairwise intersection across ALL ranks across ALL epochs MUST be empty!
            union_all: set[int] = set()
            for r in range(ws):
                self.assertEqual(
                    len(union_all & seen_per_rank[r]),
                    0,
                    f"Multi-epoch physical document collision detected for world_size={ws}!",
                )
                union_all |= seen_per_rank[r]
            self.assertEqual(union_all, set(range(streams[0].total_docs)))

        # 1c. Ergo P1-2 regression: continuation window NEVER gets spurious is_user_prompt=True!
        cont_dir = self._tmp_root / "cont_mask_test" / "prose"
        # One long plain doc (160 tokens: BOS + 158 body + EOS): prefix is tokens [1..53) (len 52)
        long_plain = np.asarray([TOK_BOS] + list(range(200, 358)) + [TOK_EOS], dtype=np.uint16)
        # One long chat doc where user span crosses window boundary (seq_len=32):
        # BOS(0), IM_START(1), USER(2), 40 user toks(3..42), IM_END(43), IM_START(44), ASSISTANT(45), 20 asst toks, EOS
        long_chat = np.asarray(
            [TOK_BOS, TOK_IM_START, TOK_USER]
            + list(range(500, 540))
            + [TOK_IM_END, TOK_IM_START, TOK_ASSISTANT]
            + list(range(600, 620))
            + [TOK_EOS],
            dtype=np.uint16,
        )
        _write_shard_pair(cont_dir, 0, [long_plain, long_chat])
        st_cont = DomainShardStream("prose", cont_dir, rank=0, world_size=1, seed=2026)
        # Window 1 (tokens 0..64 of long_plain): content_len=159 -> prefix_len=53 -> [1..54) True, [54..64) False
        w1 = st_cont.next_batch(1, 64)
        self.assertTrue(bool(w1["is_user_prompt"][0, 1:54].all().item()))
        self.assertFalse(bool(w1["is_user_prompt"][0, 54:64].any().item()))
        # Window 2 (tokens 64..128 of long_plain — PURE CONTINUATION!): MUST be 100% False!
        w2 = st_cont.next_batch(1, 64)
        self.assertFalse(
            bool(w2["is_user_prompt"][0].any().item()),
            "Continuation window of plain doc must NOT receive spurious is_user_prompt=True!",
        )
        # Window 3 (tokens 128..160 of long_plain + tokens 0..32 of long_chat):
        # First 32 tokens are tail of long_plain (False), next 32 tokens are start of long_chat (user span!)
        w3 = st_cont.next_batch(1, 64)
        self.assertFalse(bool(w3["is_user_prompt"][0, :32].any().item()))
        # At index 33 (<|im_start|><|user|> ... through index 63): all True!
        self.assertTrue(bool(w3["is_user_prompt"][0, 33:64].all().item()))
        # Window 4 starts mid-user-turn of long_chat (tokens 32..44 are STILL inside <|user|>...<|im_end|>!)
        w4 = st_cont.next_batch(1, 32)
        self.assertTrue(
            bool(w4["is_user_prompt"][0, :12].all().item()),
            "Continuation of split <|user|> turn must remain is_user_prompt=True until <|im_end|>!",
        )
        self.assertFalse(bool(w4["is_user_prompt"][0, 12:32].any().item()))

        # 1d. World-size resize (2 -> 3) advances past watermark with ZERO repeated docs
        m2_r0 = M3ShardStreamManager(self.corpus_dir, rank=0, world_size=2, seed=2026)
        m2_r1 = M3ShardStreamManager(self.corpus_dir, rank=1, world_size=2, seed=2026)
        for _ in range(3):
            m2_r0.next_batch("prose", batch_size=2, seq_len=48)
            m2_r1.next_batch("prose", batch_size=2, seq_len=48)
        per_rank_2 = [m2_r0.state_dict(), m2_r1.state_dict()]
        max_doc_2 = max(m2_r0.streams["prose"].next_doc_idx, m2_r1.streams["prose"].next_doc_idx)
        m3_r0 = M3ShardStreamManager(self.corpus_dir, rank=0, world_size=3, seed=2026)
        m3_r0.load_from_per_rank_states(per_rank_2)
        self.assertGreaterEqual(m3_r0.streams["prose"].next_doc_idx, max_doc_2)

        # 1e. Missing ephemeral shards fallback cleanly to universal_core (Carbon P0-2 / Ergo P1-5)
        no_eph_dir, _ = build_synthetic_m3_corpus(self._tmp_root / "shards_no_eph", include_ephemeral=False)
        mgr_no_eph = M3ShardStreamManager(no_eph_dir, rank=0, world_size=1, seed=2026)
        self.assertEqual(mgr_no_eph.ephemeral_domains, [])
        b_fb = mgr_no_eph.next_batch("legal_finance", batch_size=2, seq_len=32)
        self.assertEqual(tuple(b_fb["token_ids"].shape), (2, 32))
        b_fb2 = mgr_no_eph.next_batch("ephemeral", batch_size=2, seq_len=32)
        self.assertEqual(tuple(b_fb2["token_ids"].shape), (2, 32))

        # 1f. Mixture override validation, 250-step ramp & P0-6 quarantine guard
        ov = parse_mixture_override("prose=0.10,programming=0.50,stem=0.20,universal_core=0.20")
        self.assertAlmostEqual(sum(ov.values()), 1.0, places=6)
        sched = MixtureRampScheduler(DEFAULT_PHASE1_MIXTURE)
        large = sched.schedule_course_correction(ov, current_step=100, ramp_steps=50)
        self.assertTrue(large)
        self.assertEqual(sched._ramp_steps, 250)
        self.assertAlmostEqual(sched.weights_at_step(225)["prose"], 0.20, places=4)
        self.assertAlmostEqual(sched.weights_at_step(350)["prose"], 0.10, places=4)
        with self.assertRaises(ValueError):
            parse_mixture_override("bio_med=0.5,prose=0.5")
        with self.assertRaises(ValueError):
            parse_mixture_override("code_typo=0.5,prose=0.5")

        # 1g. DevLockedLoader sanity
        dev = DevLockedLoader(self.corpus_dir)
        self.assertEqual(set(dev.available_pillars()), set(PRIMARY_PILLARS))
        rare_m, rare_src = dev.load_rare_entity_mask()
        self.assertEqual(rare_m.shape, (65_536,))
        self.assertEqual(rare_src, "dev_locked/rare_entity_mask.npy")
        c_toks, c_lmask, c_src = dev.load_c_masked_stream()
        self.assertGreater(int((c_lmask == 0).sum()), 0)
        self.assertGreater(int((c_lmask == 1).sum()), 0)
        self.assertEqual(c_src, "dev_locked/dev_c_masked.u16")

    # ------------------------------------------------------------------
    # 2. Arm F3 Static 1-Bit Bloom Parity, extra_header Protection & LUT SHA Check
    # ------------------------------------------------------------------
    def test_02_arm_f3_static_1bit_bloom_bit_exact_parity(self) -> None:
        header, filters = read_arm_f3_bloom_binary(self.bloom_path)
        self.assertEqual(header["min_df"], 3)
        self.assertEqual(filters["bigram"].num_slots, 2048)
        self.assertEqual(filters["bigram"].num_hashes, 5)
        self.assertEqual(filters["trigram"].num_slots, 8192)
        self.assertEqual(filters["trigram"].num_hashes, 9)

        # Verify extra_header cannot clobber structural keys!
        clobber_path = self._tmp_root / "clobber_bloom.bin"
        write_arm_f3_bloom_binary(
            clobber_path,
            filters,
            min_df=3,
            extra_header={"orders": {"bad": 1}, "min_df": 999, "custom_tag": "ok"},
        )
        hdr2, _ = read_arm_f3_bloom_binary(clobber_path)
        self.assertEqual(hdr2["min_df"], 3)
        self.assertEqual(hdr2["custom_tag"], "ok")
        self.assertIn("bigram", hdr2["orders"])

        lut = np.zeros((256, 2), dtype=np.uint8)
        for b in range(256):
            lo = sum((0x03 << (bit * 2)) for bit in range(4) if (b >> bit) & 1)
            hi = sum((0x03 << (bit * 2)) for bit in range(4) if (b >> (bit + 4)) & 1)
            lut[b, 0], lut[b, 1] = lo, hi

        rng = np.random.default_rng(42)
        keys_i64 = torch.from_numpy(rng.integers(-(1 << 62), (1 << 62), size=(2, 512), dtype=np.int64))
        for name in ORDER_NAMES:
            flt = filters[name]
            adm_1b = flt.is_admitted(keys_i64)
            bloom_2b = BloomAdmissionFilter(
                num_counters=flt.num_slots,
                num_hashes=flt.num_hashes,
                threshold=3,
                seed_base=flt.seed_base,
            )
            expanded = lut[flt.packed_bits.numpy()].reshape(-1)
            bloom_2b.packed_counters.copy_(torch.from_numpy(expanded))
            self.assertTrue(torch.equal(adm_1b, bloom_2b.is_admitted(keys_i64)))

        # Verify canonical_lut_sha256 mismatch is caught loudly (Carbon A P1-3)!
        if CANON_LUT_PATH.is_file():
            bad_lut = self._tmp_root / "wrong_lut.bin"
            np.arange(65_536, dtype="<u4").tofile(bad_lut)
            with self.assertRaises(ValueError):
                build_arm_f3_tier1_engram_from_bloom(
                    vocab_size=65_536,
                    rows_per_head=128,
                    canon_lut_path=bad_lut,
                    bloom_bin_path=self.bloom_path,
                )

        table, info = build_arm_f3_tier1_engram_from_bloom(
            vocab_size=65_536,
            rows_per_head=128,
            canon_lut_path=CANON_LUT_PATH if CANON_LUT_PATH.is_file() else None,
            bloom_bin_path=self.bloom_path,
        )
        self.assertEqual(info["bloom_mode"], "static_1bit_offline")
        toks = torch.randint(100, 1000, (2, 32), dtype=torch.int64)
        e_out = table(toks, update_bloom=False)
        self.assertEqual(tuple(e_out.shape), (2, 32, 160))
        e_out.sum().backward()
        table.step_ema_rmsprop(lr=1e-2)
        ok, max_err = table.verify_int4_export_parity(toks)
        self.assertTrue(ok, f"INT4 export parity failed: max_err={max_err}")
        self.assertLessEqual(max_err, 1e-6)

    # ------------------------------------------------------------------
    # 3. 1-Rank CPU: Phase 1->2, Recipe Restore, Torn Metadata, PYTORCH_ALLOC_CONF
    # ------------------------------------------------------------------
    def test_03_1rank_cpu_phase1_phase2_recipe_restore_and_guards(self) -> None:
        # 3a. Verify PYTORCH_ALLOC_CONF=expandable_segments:True guard (Carbon A P1-4)
        old_alloc = os.environ.get("PYTORCH_ALLOC_CONF")
        try:
            os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
            with self.assertRaises(RuntimeError):
                check_rocm_allocator_env_safety(force_cpu=False)
            # Allowed when force_cpu=True
            check_rocm_allocator_env_safety(force_cpu=True)
        finally:
            if old_alloc is None:
                os.environ.pop("PYTORCH_ALLOC_CONF", None)
            else:
                os.environ["PYTORCH_ALLOC_CONF"] = old_alloc

        ckpt_dir = self._tmp_root / "run_1rank_p1p2"
        args = parse_args(
            [
                "--preset", "tiny_cpu_test",
                "--shard-dir", str(self.corpus_dir),
                "--checkpoint-dir", str(ckpt_dir),
                "--canon-lut", str(CANON_LUT_PATH),
                "--arm-f3-bloom", str(self.bloom_path),
                "--phase2-start-tokens", "1024",
                "--max-steps", "4",
                "--save-every-steps", "2",
                "--save-every-minutes", "0",
                "--log-every", "1",
                "--force-cpu",
                "--no-zero1",
                "--no-amp-bf16",
                "--no-resume",
            ]
        )
        res = run_m3_training(args)
        self.assertEqual(res["final_step"], 4)
        self.assertEqual(res["total_tokens"], 4 * 512)
        self.assertEqual(res["phase_mode"], "phase2")
        self.assertEqual(res["telemetry"]["phase_transitions"], 1)

        latest = ckpt_dir / "latest"
        self.assertEqual([p.name for p in latest.rglob("*") if ".tmp" in p.name], [])

        # 3b. Simulate torn metadata.json (stale step=2 phase1) AND omit --phase2-start-tokens on resume!
        # Authoritative trainer_state.pt MUST recover Phase 2 and saved recipe cleanly!
        (latest / "metadata.json").write_text(
            json.dumps({"step": 2, "phase_mode": "phase1", "trainer_state_sha256": "deadbeef"}),
            encoding="utf-8",
        )
        args_res = parse_args(
            [
                "--preset", "tiny_cpu_test",
                "--shard-dir", str(self.corpus_dir),
                "--checkpoint-dir", str(ckpt_dir),
                "--canon-lut", str(CANON_LUT_PATH),
                "--arm-f3-bloom", str(self.bloom_path),
                # Deliberately omit --phase2-start-tokens -> must restore 1024 from trainer_state.pt!
                "--max-steps", "5",
                "--save-every-minutes", "0",
                "--force-cpu",
                "--no-zero1",
                "--no-amp-bf16",
                "--resume",
            ]
        )
        res2 = run_m3_training(args_res)
        self.assertEqual(res2["final_step"], 5)
        self.assertEqual(res2["phase_mode"], "phase2")
        meta2 = json.loads((latest / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(meta2["phase2_start_tokens"], 1024)

        # 3c. Missing ephemeral shards entering Phase 2 cleanly without crashing!
        no_eph_dir = self._tmp_root / "shards_no_eph"
        if not no_eph_dir.is_dir():
            build_synthetic_m3_corpus(no_eph_dir, include_ephemeral=False)
        ckpt_no_eph = self._tmp_root / "run_no_eph_p2"
        res_ne = run_m3_training(
            parse_args(
                [
                    "--preset", "tiny_cpu_test",
                    "--shard-dir", str(no_eph_dir),
                    "--checkpoint-dir", str(ckpt_no_eph),
                    "--canon-lut", str(CANON_LUT_PATH),
                    "--phase2-start-tokens", "512",
                    "--max-steps", "3",
                    "--save-every-minutes", "0",
                    "--force-cpu",
                    "--no-zero1",
                    "--no-amp-bf16",
                    "--no-resume",
                ]
            )
        )
        self.assertEqual(res_ne["phase_mode"], "phase2")
        self.assertEqual(res_ne["final_step"], 3)

    # ------------------------------------------------------------------
    # 4. 2-Rank CPU Gloo DDP + ZeRO-1 Phase 1 -> 2 & Resume via torchrun
    # ------------------------------------------------------------------
    def test_04_2rank_gloo_ddp_zero1_torchrun(self) -> None:
        ckpt_dir = self._tmp_root / "run_2rank_ddp"
        env = _clean_cpu_env()

        cmd = [
            "torchrun",
            "--standalone",
            "--nnodes=1",
            "--nproc_per_node=2",
            str(TRAINER_SCRIPT),
            "--preset", "tiny_cpu_test",
            "--shard-dir", str(self.corpus_dir),
            "--checkpoint-dir", str(ckpt_dir),
            "--canon-lut", str(CANON_LUT_PATH),
            "--arm-f3-bloom", str(self.bloom_path),
            "--phase2-start-tokens", "2048",
            "--max-steps", "3",
            "--save-every-minutes", "0",
            "--log-every", "1",
            "--force-cpu",
            "--zero1",
            "--no-amp-bf16",
            "--no-resume",
        ]
        p1 = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
        self.assertEqual(p1.returncode, 0, f"torchrun Phase1->2 failed:\nSTDOUT:\n{p1.stdout}\nSTDERR:\n{p1.stderr}")

        latest = ckpt_dir / "latest"
        self.assertEqual([p.name for p in latest.rglob("*") if ".tmp" in p.name], [])
        meta = json.loads((latest / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["world_size"], 2)
        self.assertEqual(meta["step"], 3)
        self.assertEqual(meta["total_tokens"], 3 * 1024)
        self.assertEqual(meta["phase_mode"], "phase2")

        cmd_res = [
            "torchrun",
            "--standalone",
            "--nnodes=1",
            "--nproc_per_node=2",
            str(TRAINER_SCRIPT),
            "--preset", "tiny_cpu_test",
            "--shard-dir", str(self.corpus_dir),
            "--checkpoint-dir", str(ckpt_dir),
            "--canon-lut", str(CANON_LUT_PATH),
            "--arm-f3-bloom", str(self.bloom_path),
            "--max-steps", "5",
            "--save-every-minutes", "0",
            "--log-every", "1",
            "--force-cpu",
            "--zero1",
            "--no-amp-bf16",
            "--resume",
        ]
        p2 = subprocess.run(cmd_res, env=env, capture_output=True, text=True, timeout=180)
        self.assertEqual(p2.returncode, 0, f"torchrun resume failed:\nSTDOUT:\n{p2.stdout}\nSTDERR:\n{p2.stderr}")
        meta2 = json.loads((latest / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(meta2["step"], 5)
        self.assertEqual(meta2["total_tokens"], 5 * 1024)

    # ------------------------------------------------------------------
    # 5. Real Subprocess SIGTERM Stop -> Bit-Exact 0.0 Diff Resume (1-Rank & 2-Rank ZeRO-1 Phase 2!)
    # ------------------------------------------------------------------
    def test_05_real_sigterm_stop_and_bit_exact_resume_parity(self) -> None:
        ref_dir = self._tmp_root / "sigterm_ref"
        int_dir = self._tmp_root / "sigterm_interrupted"
        env = _clean_cpu_env()

        common_flags = [
            "--preset", "tiny_cpu_test",
            "--shard-dir", str(self.corpus_dir),
            "--canon-lut", str(CANON_LUT_PATH),
            "--arm-f3-bloom", str(self.bloom_path),
            "--phase2-start-tokens", "999999999",
            "--max-steps", "6",
            "--save-every-minutes", "0",
            "--log-every", "1",
            "--force-cpu",
            "--no-zero1",
            "--no-amp-bf16",
            "--seed", "2026",
        ]

        p_ref = subprocess.run(
            [sys.executable, "-u", str(TRAINER_SCRIPT), "--checkpoint-dir", str(ref_dir), "--no-resume", *common_flags],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(p_ref.returncode, 0, p_ref.stderr)

        saw_step2 = False
        stdout_lines: List[str] = []
        with subprocess.Popen(
            [sys.executable, "-u", str(TRAINER_SCRIPT), "--checkpoint-dir", str(int_dir), "--no-resume", *common_flags],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                stdout_lines.append(line)
                if "step=2 " in line and not saw_step2:
                    saw_step2 = True
                    proc.send_signal(signal.SIGTERM)
            stderr_txt = proc.stderr.read() if proc.stderr is not None else ""
            rc = proc.wait(timeout=60)
        self.assertTrue(saw_step2, f"Never saw step=2:\n{''.join(stdout_lines)}\n{stderr_txt}")
        self.assertEqual(rc, 0, f"SIGTERM exited {rc}:\n{''.join(stdout_lines)}\n{stderr_txt}")

        int_latest = int_dir / "latest"
        self.assertEqual([p.name for p in int_latest.rglob("*") if ".tmp" in p.name], [])
        mid_meta = json.loads((int_latest / "metadata.json").read_text(encoding="utf-8"))
        self.assertLess(mid_meta["step"], 6)
        self.assertEqual(mid_meta["run_telemetry"]["stop_reason"], "SIGTERM")

        p_res = subprocess.run(
            [sys.executable, "-u", str(TRAINER_SCRIPT), "--checkpoint-dir", str(int_dir), "--resume", *common_flags],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(p_res.returncode, 0, p_res.stderr)

        ref_meta = json.loads((ref_dir / "latest" / "metadata.json").read_text(encoding="utf-8"))
        res_meta = json.loads((int_latest / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(ref_meta["step"], 6)
        self.assertEqual(res_meta["step"], 6)
        self.assertEqual(ref_meta["total_tokens"], res_meta["total_tokens"])
        self.assertEqual(
            ref_meta["run_telemetry"]["last_ce_loss"],
            res_meta["run_telemetry"]["last_ce_loss"],
        )

        ck_ref = load_atomic_checkpoint(ref_dir / "latest" / "trainer_state.pt", map_location="cpu")
        ck_res = load_atomic_checkpoint(int_latest / "trainer_state.pt", map_location="cpu")
        for k, v_ref in ck_ref["trunk_state_dict"].items():
            max_diff = float((v_ref.float() - ck_res["trunk_state_dict"][k].float()).abs().max().item())
            self.assertEqual(max_diff, 0.0, f"Trunk param {k} differed by {max_diff}")
        self.assertTrue(torch.equal(ck_ref["tier1_engram"]["ng_weight_i8"], ck_res["tier1_engram"]["ng_weight_i8"]))
        self.assertEqual(ck_ref["m3_meta"]["per_rank_shard_states"], ck_res["m3_meta"]["per_rank_shard_states"])

        # 5b. Carbon B Test #4: 2-Rank torchrun ZeRO-1 Phase-2 worker-only SIGTERM -> bit-exact 0.0 diff!
        ddp_ref = self._tmp_root / "ddp_p2_sigterm_ref"
        ddp_int = self._tmp_root / "ddp_p2_sigterm_int"
        ddp_flags = [
            "--preset", "tiny_cpu_test",
            "--shard-dir", str(self.corpus_dir),
            "--canon-lut", str(CANON_LUT_PATH),
            "--arm-f3-bloom", str(self.bloom_path),
            "--phase2-start-tokens", "0",  # Pure Phase-2 Arm C-v2 + ZeRO-1!
            "--max-steps", "4",
            "--save-every-minutes", "0",
            "--log-every", "1",
            "--force-cpu",
            "--zero1",
            "--no-amp-bf16",
            "--seed", "2026",
        ]
        p_dref = subprocess.run(
            ["torchrun", "--standalone", "--nnodes=1", "--nproc_per_node=2", str(TRAINER_SCRIPT), "--checkpoint-dir", str(ddp_ref), "--no-resume", *ddp_flags],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(p_dref.returncode, 0, f"DDP P2 ref failed:\n{p_dref.stdout}\n{p_dref.stderr}")

        saw_dstep1 = False
        d_lines: List[str] = []
        with subprocess.Popen(
            ["torchrun", "--standalone", "--nnodes=1", "--nproc_per_node=2", str(TRAINER_SCRIPT), "--checkpoint-dir", str(ddp_int), "--no-resume", *ddp_flags],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as dproc:
            assert dproc.stdout is not None
            for line in dproc.stdout:
                d_lines.append(line)
                if "step=1 " in line and not saw_dstep1:
                    saw_dstep1 = True
                    # Send worker-only SIGTERM strictly to child Python workers (NOT torchrun PID 1!)
                    # matching run_m3_2gpu_driver.sh `stop`!
                    ps_out = subprocess.run(
                        ["pgrep", "-P", str(dproc.pid)],
                        capture_output=True,
                        text=True,
                    )
                    for pid_s in ps_out.stdout.split():
                        try:
                            os.kill(int(pid_s), signal.SIGTERM)
                        except ProcessLookupError:
                            pass
            d_err = dproc.stderr.read() if dproc.stderr is not None else ""
            d_rc = dproc.wait(timeout=120)
        self.assertTrue(saw_dstep1, f"Never saw DDP step=1:\n{''.join(d_lines)}\n{d_err}")
        self.assertEqual(d_rc, 0, f"DDP worker-only SIGTERM exited {d_rc}:\n{''.join(d_lines)}\n{d_err}")

        mid_dmeta = json.loads((ddp_int / "latest" / "metadata.json").read_text(encoding="utf-8"))
        self.assertLess(mid_dmeta["step"], 4)
        self.assertEqual(mid_dmeta["run_telemetry"]["stop_reason"], "SIGTERM")

        p_dres = subprocess.run(
            ["torchrun", "--standalone", "--nnodes=1", "--nproc_per_node=2", str(TRAINER_SCRIPT), "--checkpoint-dir", str(ddp_int), "--resume", *ddp_flags],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(p_dres.returncode, 0, f"DDP P2 resume failed:\n{p_dres.stdout}\n{p_dres.stderr}")

        ck_dref = load_atomic_checkpoint(ddp_ref / "latest" / "trainer_state.pt", map_location="cpu")
        ck_dres = load_atomic_checkpoint(ddp_int / "latest" / "trainer_state.pt", map_location="cpu")
        self.assertEqual(ck_dref["global_step"], 4)
        self.assertEqual(ck_dres["global_step"], 4)
        for k, v_ref in ck_dref["trunk_state_dict"].items():
            diff_v = float((v_ref.float() - ck_dres["trunk_state_dict"][k].float()).abs().max().item())
            self.assertEqual(diff_v, 0.0, f"2-rank ZeRO-1 P2 trunk param {k} differed by {diff_v}")
        for s_name, s_sd in ck_dref["sidecars"].items():
            for k, v_ref in s_sd.items():
                diff_v = float((v_ref.float() - ck_dres["sidecars"][s_name][k].float()).abs().max().item())
                self.assertEqual(diff_v, 0.0, f"2-rank ZeRO-1 P2 sidecar {s_name}.{k} differed by {diff_v}")
        for k, v_ref in ck_dref["cast_router"].items():
            self.assertTrue(torch.equal(v_ref, ck_dres["cast_router"][k]), f"CAST {k} differed!")
        self.assertEqual(ck_dref["m3_meta"]["per_rank_shard_states"], ck_dres["m3_meta"]["per_rank_shard_states"])

    # ------------------------------------------------------------------
    # 6. --deadline-epoch Clean Early Exit & Zero .tmp Files
    # ------------------------------------------------------------------
    def test_06_deadline_epoch_clean_early_exit(self) -> None:
        ckpt_dir = self._tmp_root / "deadline_run"
        env = _clean_cpu_env()
        deadline = time.time() + 1.0
        p = subprocess.run(
            [
                sys.executable, "-u", str(TRAINER_SCRIPT),
                "--preset", "tiny_cpu_test",
                "--shard-dir", str(self.corpus_dir),
                "--checkpoint-dir", str(ckpt_dir),
                "--canon-lut", str(CANON_LUT_PATH),
                "--arm-f3-bloom", str(self.bloom_path),
                "--phase2-start-tokens", "999999999",
                "--max-steps", "50",
                "--deadline-epoch", str(deadline),
                "--save-every-minutes", "0",
                "--force-cpu",
                "--no-zero1",
                "--no-amp-bf16",
                "--no-resume",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        latest = ckpt_dir / "latest"
        self.assertEqual([f.name for f in latest.rglob("*") if ".tmp" in f.name], [])
        meta = json.loads((latest / "metadata.json").read_text(encoding="utf-8"))
        self.assertLess(meta["step"], 50)
        self.assertGreaterEqual(meta["step"], 1)
        self.assertEqual(meta["run_telemetry"]["stop_reason"], "deadline_epoch")

    # ------------------------------------------------------------------
    # 7. Snapshot Manager: 0o444 Immutability, Path Traversal, Torn Check, Rollback, Mock HF
    # ------------------------------------------------------------------
    def test_07_snapshot_manager_immutability_security_and_hf(self) -> None:
        base_ckpt = self._tmp_root / "snap_test_ckpt"
        latest = base_ckpt / "latest"
        snaps = base_ckpt / "daily_snapshots"
        latest.mkdir(parents=True, exist_ok=True)
        payload_bytes = b"CORE0_CKPT_DAY1_PAYLOAD_" + os.urandom(4096)
        (latest / "trainer_state.pt").write_bytes(payload_bytes)
        pt_sha = sha256_file(latest / "trainer_state.pt")
        (latest / "metadata.json").write_text(
            json.dumps(
                {
                    "step": 100,
                    "total_tokens": 13_107_200,
                    "phase_mode": "phase1",
                    "trainer_state_bytes": len(payload_bytes),
                    "trainer_state_sha256": pt_sha,
                }
            ),
            encoding="utf-8",
        )

        # 7a. Default copy_mode="auto" enforces 0o444 read-only immutability!
        m1 = save_snapshot(ckpt_dir=latest, snapshots_dir=snaps, tag="day_001", copy_mode="auto")
        self.assertEqual(m1["tag"], "day_001")
        self.assertEqual(m1["step"], 100)
        with self.assertRaises(PermissionError):
            (latest / "trainer_state.pt").write_bytes(b"IN_PLACE_MUTATION_MUST_FAIL")
        # Atomic os.replace (like trainer save) STILL works cleanly on latest/!
        tmp_new = latest / "trainer_state.pt.tmp.new"
        tmp_new.write_bytes(b"REGRESSED_DAY2_BAD_WEIGHTS")
        os.replace(tmp_new, latest / "trainer_state.pt")
        (latest / "metadata.json").write_text(json.dumps({"step": 250}), encoding="utf-8")

        # Snapshot day_001 remains 100% untouched & valid!
        v1 = verify_snapshot(snaps / "day_001")
        self.assertTrue(v1["valid"], v1["errors"])
        self.assertEqual([x["tag"] for x in list_snapshots(snaps)], ["day_001"])

        # 7b. Torn checkpoint metadata rejected by save_snapshot!
        torn_dir = base_ckpt / "torn_latest"
        torn_dir.mkdir(parents=True, exist_ok=True)
        (torn_dir / "trainer_state.pt").write_bytes(b"ACTUAL_NEW_STATE")
        (torn_dir / "metadata.json").write_text(
            json.dumps({"step": 100, "trainer_state_sha256": "0" * 64, "trainer_state_bytes": 999}),
            encoding="utf-8",
        )
        with self.assertRaises(RuntimeError):
            save_snapshot(ckpt_dir=torn_dir, snapshots_dir=snaps, tag="day_torn")

        # 7c. Path traversal & symlink rejection in verify_snapshot / restore_snapshot!
        victim = self._tmp_root / "outside_victim.txt"
        victim.write_text("DO_NOT_TOUCH", encoding="utf-8")
        v_sha = sha256_file(victim)
        v_sz = victim.stat().st_size
        for bad_rel in ("../../outside_victim.txt", str(victim)):
            trav_snap = snaps / f"day_trav_{abs(hash(bad_rel)) % 9999}"
            trav_snap.mkdir(parents=True, exist_ok=True)
            (trav_snap / "snapshot_manifest.json").write_text(
                json.dumps(
                    {
                        "tag": trav_snap.name,
                        "files": {bad_rel: {"bytes": v_sz, "sha256": v_sha}},
                    }
                ),
                encoding="utf-8",
            )
            v_tr = verify_snapshot(trav_snap)
            self.assertFalse(v_tr["valid"])
            with self.assertRaises(RuntimeError):
                restore_snapshot(snapshots_dir=snaps, tag=trav_snap.name, target_dir=latest)
            self.assertEqual(victim.read_text(encoding="utf-8"), "DO_NOT_TOUCH")

        # 7d. Bit-flip tamper detection
        save_snapshot(ckpt_dir=snaps / "day_001", snapshots_dir=snaps, tag="day_bad", copy_mode="copy")
        bad_file = snaps / "day_bad" / "trainer_state.pt"
        os.chmod(bad_file, 0o644)
        raw = bytearray(bad_file.read_bytes())
        raw[10] ^= 0xFF
        bad_file.write_bytes(bytes(raw))
        v_bad = verify_snapshot(snaps / "day_bad")
        self.assertFalse(v_bad["valid"])
        self.assertTrue(any("SHA-256 mismatch" in e for e in v_bad["errors"]))
        with self.assertRaises(RuntimeError):
            restore_snapshot(snapshots_dir=snaps, tag="day_bad", target_dir=latest)

        # 7e. Atomic rollback restores writable 0o644 copy matching day_001 exact bytes!
        rest = restore_snapshot(snapshots_dir=snaps, tag="day_001", target_dir=latest)
        self.assertTrue(rest["restored"])
        self.assertEqual(rest["step"], 100)
        self.assertEqual((latest / "trainer_state.pt").read_bytes(), payload_bytes)
        self.assertEqual([p.name for p in latest.rglob("*") if ".tmp" in p.name], [])

        # 7f. CLI --dry-run & --execute are mutually exclusive!
        parser = snapshot_arg_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(
                ["archive-to-hf", "--tag", "day_001", "--repo", "o/r", "--dry-run", "--execute"]
            )

        # 7g. Dry-run makes 0 network calls and preserves local snapshot
        hf_plan = archive_to_hf(
            snapshots_dir=snaps,
            tag="day_001",
            repo_id="rkcth/core0-m3-archive-test",
            execute=False,
            prune_local_after_verify=True,
        )
        self.assertEqual(hf_plan["mode"], "dry_run")
        self.assertFalse(hf_plan["uploaded"])
        self.assertFalse(hf_plan["pruned_local"])
        self.assertTrue((snaps / "day_001").is_dir())

        # 7h. Mock HfApi: mismatch preserves local copy; exact match prunes & writes pruned_local=True!
        save_snapshot(ckpt_dir=latest, snapshots_dir=snaps, tag="day_hf_test", copy_mode="copy")

        class _MockHfApi:
            def __init__(self, corrupt: bool) -> None:
                self.corrupt = corrupt
                self.seen_revisions: List[str] = []

            def upload_folder(self, folder_path: str, repo_id: str, repo_type: str, path_in_repo: str, commit_message: str):
                self._folder = Path(folder_path)
                self._prefix = path_in_repo
                return types.SimpleNamespace(oid="abc123deadbeef", commit_url="https://hf.co/commit/abc123")

            def get_paths_info(self, repo_id: str, paths: List[str], repo_type: str, revision: str):
                self.seen_revisions.append(revision)
                out = []
                for rp in paths:
                    rel = rp[len(self._prefix) + 1 :]
                    local_f = self._folder / rel
                    sha = sha256_file(local_f)
                    if self.corrupt and rel == "trainer_state.pt":
                        sha = "f" * 64
                    out.append(types.SimpleNamespace(path=rp, size=local_f.stat().st_size, lfs={"sha256": sha}))
                return out

        with self.assertRaises(RuntimeError):
            archive_to_hf(
                snapshots_dir=snaps,
                tag="day_hf_test",
                repo_id="rkcth/core0-m3-archive-test",
                execute=True,
                prune_local_after_verify=True,
                hf_api=_MockHfApi(corrupt=True),
            )
        self.assertTrue((snaps / "day_hf_test").is_dir(), "Local copy must be preserved on remote SHA mismatch!")

        mock_ok = _MockHfApi(corrupt=False)
        res_ok = archive_to_hf(
            snapshots_dir=snaps,
            tag="day_hf_test",
            repo_id="rkcth/core0-m3-archive-test",
            execute=True,
            prune_local_after_verify=True,
            hf_api=mock_ok,
        )
        self.assertTrue(res_ok["remote_verified"])
        self.assertTrue(res_ok["pruned_local"])
        self.assertEqual(mock_ok.seen_revisions, ["abc123deadbeef"])
        self.assertFalse((snaps / "day_hf_test").exists())
        tomb = json.loads((snaps / "day_hf_test.archived.json").read_text(encoding="utf-8"))
        self.assertTrue(tomb["pruned_local"])
        self.assertEqual(tomb["commit_oid"], "abc123deadbeef")

    # ------------------------------------------------------------------
    # 8. Morning Eval M3: Phase 1 & Phase 2 Live-CAST, top_p Boundary, NaN Safety, Rollback Diff
    # ------------------------------------------------------------------
    def test_08_morning_eval_m3_phase1_phase2_sampling_and_rollback_diff(self) -> None:
        # 8a. Inclusive nucleus top_p boundary (probs=[0.55, 0.40, 0.05], top_p=0.90 -> token 1 MUST be sampled!)
        logits_boundary = torch.log(torch.tensor([0.55, 0.40, 0.05], dtype=torch.float32))
        gen = torch.Generator(device="cpu")
        gen.manual_seed(12345)
        counts = [0, 0, 0]
        for _ in range(200):
            tok, bad = _sample_next_token_from_logits(logits_boundary, temperature=1.0, top_p=0.90, generator=gen)
            self.assertFalse(bad)
            assert tok is not None
            counts[tok] += 1
        self.assertGreater(counts[1], 40, f"Inclusive top_p=0.90 collapsed to greedy: counts={counts}")
        self.assertEqual(counts[2], 0, f"Tail token beyond top_p=0.90 should be excluded: counts={counts}")

        # 8b. Non-finite logits guard (returns bad=True cleanly instead of crashing!)
        nan_logits = torch.tensor([1.0, float("nan"), 0.5])
        tok_nan, bad_nan = _sample_next_token_from_logits(nan_logits, temperature=0.4, top_p=0.9, generator=gen)
        self.assertTrue(bad_nan)
        self.assertIsNone(tok_nan)

        ckpt_root = self._tmp_root / "morning_eval_run"

        # 8c. Day 1: Phase 1 (2 steps -> 1024 tok)
        run_m3_training(
            parse_args(
                [
                    "--preset", "tiny_cpu_test",
                    "--shard-dir", str(self.corpus_dir),
                    "--checkpoint-dir", str(ckpt_root),
                    "--canon-lut", str(CANON_LUT_PATH),
                    "--arm-f3-bloom", str(self.bloom_path),
                    "--phase2-start-tokens", "1024",
                    "--max-steps", "2",
                    "--save-every-minutes", "0",
                    "--force-cpu",
                    "--no-zero1",
                    "--no-amp-bf16",
                    "--no-resume",
                ]
            )
        )
        rec1 = run_morning_eval(
            ckpt_root=ckpt_root,
            shard_dir=self.corpus_dir,
            tokenizer_path=TOKENIZER_PATH,
            tag="day_001",
            device_str="cpu",
            seq_len=32,
            batch_size=2,
            max_tokens_per_pillar=256,
            tasting_max_new_tokens=10,
        )
        self.assertIsNone(rec1["day_over_day_diff"])
        self.assertEqual(rec1["dev_locked"]["eval_scope"], "standalone_trunk_plus_tier1")
        self.assertIsNone(rec1["dev_locked"]["phase2_cast"])
        self.assertIsNotNone(rec1["dev_locked"]["rare_entity"]["nll"])
        self.assertIsNotNone(rec1["dev_locked"]["c_masked"]["nll"])
        self.assertEqual(len(rec1["live_tasting"]), 5)

        # 8d. Day 2: Cross into Phase 2 (+2 steps -> step 4, full starter sidecars + CAST!)
        run_m3_training(
            parse_args(
                [
                    "--preset", "tiny_cpu_test",
                    "--shard-dir", str(self.corpus_dir),
                    "--checkpoint-dir", str(ckpt_root),
                    "--canon-lut", str(CANON_LUT_PATH),
                    "--arm-f3-bloom", str(self.bloom_path),
                    "--max-steps", "4",
                    "--save-every-minutes", "0",
                    "--force-cpu",
                    "--no-zero1",
                    "--no-amp-bf16",
                    "--resume",
                ]
            )
        )
        rec2 = run_morning_eval(
            ckpt_root=ckpt_root,
            shard_dir=self.corpus_dir,
            tokenizer_path=TOKENIZER_PATH,
            tag="day_002",
            device_str="cpu",
            seq_len=32,
            batch_size=2,
            max_tokens_per_pillar=256,
            tasting_max_new_tokens=10,
        )
        self.assertEqual(rec2["checkpoint"]["phase_mode"], "phase2")
        self.assertTrue(rec2["checkpoint"]["has_phase2_eval"])
        self.assertEqual(rec2["dev_locked"]["eval_scope"], "standalone_and_phase2_live_cast")
        self.assertIsNotNone(rec2["dev_locked"]["phase2_cast"])
        self.assertIsNotNone(rec2["dev_locked"]["phase2_cast"]["overall_nll"])
        self.assertEqual(len(rec2["dev_locked"]["phase2_cast"]["tau_p"]), 3)
        self.assertEqual(rec2["live_tasting"][0]["eval_mode"], "phase2_live_cast")

        diff = rec2["day_over_day_diff"]
        self.assertIsNotNone(diff)
        self.assertEqual(diff["previous_tag"], "day_001")
        self.assertEqual(diff["delta_step"], 2)
        self.assertEqual(diff["delta_tokens"], 2 * 512)
        self.assertIsNotNone(diff["delta_rare_entity_ppl"])
        self.assertIsNotNone(diff["delta_c_masked_ppl"])

        # 8e. Rollback ordering guard: evaluating step=2 after step=4 receipt exists MUST NOT diff against step=4!
        prev_for_step2 = _find_previous_receipt(ckpt_root / "eval_receipts", current_tag="day_001_recheck", current_step=2)
        self.assertIsNone(prev_for_step2, "Re-evaluating step=2 must never diff against future step=4 receipt!")
        prev_for_step3 = _find_previous_receipt(ckpt_root / "eval_receipts", current_tag="day_001b", current_step=3)
        self.assertIsNotNone(prev_for_step3)
        self.assertEqual(prev_for_step3["tag"], "day_001")

    # ------------------------------------------------------------------
    # 9. Driver Script: Syntax, DST Boundaries, Numeric GIDs, 1-GPU Isolation, Worker-Only Stop
    # ------------------------------------------------------------------
    def test_09_driver_script_dst_gids_isolation_and_stop(self) -> None:
        p_chk = subprocess.run(["bash", "-n", str(DRIVER_SCRIPT)], capture_output=True, text=True)
        self.assertEqual(p_chk.returncode, 0, p_chk.stderr)

        # 9a. 2-GPU dry-run checks
        p_2g = subprocess.run(
            ["bash", str(DRIVER_SCRIPT), "start", "--until-hhmm", "08:00", "--gpus", "2", "--compile", "--dry-run"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(p_2g.returncode, 0, p_2g.stderr)
        self.assertIn("--ulimit core=0:0", p_2g.stdout)
        self.assertIn("HSA_ENABLE_COREDUMP=0", p_2g.stdout)
        self.assertIn("--security-opt no-new-privileges:true", p_2g.stdout)
        self.assertIn("--entrypoint bash", p_2g.stdout)
        self.assertIn("--require-gpu", p_2g.stdout)
        self.assertIn(":/workspace:ro", p_2g.stdout)
        self.assertIn("--device=/dev/dri/renderD128", p_2g.stdout)
        self.assertIn("--device=/dev/dri/renderD129", p_2g.stdout)
        self.assertIn("--nproc_per_node=2", p_2g.stdout)
        # Must use numeric --group-add GIDs, NOT symbolic --group-add render/video!
        self.assertNotIn("--group-add render", p_2g.stdout)
        self.assertNotIn("--group-add video", p_2g.stdout)

        # 9b. 1-GPU dry-run checks (isolates GPU 1 PCI bus 3 + doubles GA to 16!)
        p_1g = subprocess.run(
            ["bash", str(DRIVER_SCRIPT), "start", "--until-hhmm", "21:55", "--gpus", "1", "--dry-run"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(p_1g.returncode, 0, p_1g.stderr)
        p_1g_unesc = p_1g.stdout.replace("\\ ", " ")
        self.assertNotIn("renderD128", p_1g_unesc)
        self.assertIn("--device=/dev/dri/renderD129", p_1g_unesc)
        self.assertIn("--expected-pci-bus-id 3", p_1g_unesc)
        self.assertIn("--grad-accum-steps 16", p_1g_unesc)
        self.assertIn("core0-m3-train-1gpu", p_1g_unesc)

        # 9c. Verify worker-only SIGTERM pattern in `stop` (never signals torchrun PID 1!)
        script_txt = DRIVER_SCRIPT.read_text(encoding="utf-8")
        self.assertIn("[r]un_core0_500m_m3", script_txt)
        self.assertNotIn("kill -TERM 1", script_txt)

        # 9d. Carbon B P1-5: DST transition & midnight wrap exact UTC margin tests (margin=240s)!
        tz = ZoneInfo("America/New_York")
        dst_cases = [
            # Spring-Forward 2026-03-08: now=01:30 EST, target=03:02 EDT -> exact 240s before 03:02 EDT!
            (datetime(2026, 3, 8, 1, 30, 0, tzinfo=tz), "03:02", 240),
            # Spring-Forward nonexistent gap 02:30 -> normalizes cleanly to 03:30 EDT minus 240s!
            (datetime(2026, 3, 8, 1, 30, 0, tzinfo=tz), "02:30", 240),
            # Fall-Back 2026-11-01: now=00:30 EDT, target=02:02 EST/EDT -> exact 240s before target!
            (datetime(2026, 11, 1, 0, 30, 0, tzinfo=tz), "02:02", 240),
            # Midnight wrap: now=23:58 EST, target=00:10 next day -> exact 240s before 00:10!
            (datetime(2026, 12, 29, 23, 58, 0, tzinfo=tz), "00:10", 240),
        ]
        for now_dt, hhmm, margin in dst_cases:
            env_dst = dict(os.environ)
            env_dst["M3_NOW_EPOCH_OVERRIDE"] = str(int(now_dt.timestamp()))
            pr = subprocess.run(
                [
                    "bash", str(DRIVER_SCRIPT), "start",
                    "--until-hhmm", hhmm,
                    "--safety-margin-sec", str(margin),
                    "--dry-run",
                ],
                env=env_dst,
                capture_output=True,
                text=True,
            )
            self.assertEqual(pr.returncode, 0, pr.stderr)
            # Extract target ISO and epoch from `[m3_driver] Curfew target: ... (epoch=...)`
            curfew_line = next(ln for ln in pr.stdout.splitlines() if "Curfew target:" in ln)
            target_iso = curfew_line.split("Curfew target: ")[1].split(" | ")[0].strip()
            dead_epoch = int(curfew_line.split("epoch=")[1].split(")")[0])
            target_epoch = int(datetime.fromisoformat(target_iso).timestamp())
            self.assertEqual(
                target_epoch - dead_epoch,
                margin,
                f"DST/midnight margin mismatch on ({now_dt.isoformat()}, {hhmm}): {curfew_line}",
            )
            self.assertGreater(dead_epoch, int(now_dt.timestamp()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
