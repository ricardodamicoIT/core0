# SPDX-License-Identifier: Apache-2.0
"""Real-Silicon Gate E1a & Gate E1b Engram Micro-Ablations on L0-Proxy (GPU 0).

Runs 4 matched, deterministic training arms on L0-Proxy (2+4+2 Looped Trunk,
H=1,024, R=2, 64K uint16 vocab, 123.85M trunk params) over a clean, open,
license-verified, Sealed-Vault-firewalled (0% overlap) real prose + permissive
code corpus with a strict document-level 95%/5% train/val split:

  1. Arm 0 (Baseline No-Engram): Pure L0-Proxy trunk (0 Engram params).
  2. Arm E1a-Naive (Single-Hash 32d, No Bloom): Single-hash 32d table
     (iso-capacity rows_per_head), Bloom bypassed (write-on-first-sight),
     Carbon-hardened INT8-master + SplitMix64 SR + damped RMS (c=1.0) +
     FP32 EMA RMSProp. Isolates 4-head x 8d + 2-bit Bloom (count >= 3).
  3. Arm E1b-Naive (Zero-Init INT4 + Un-damped RMSNorm + Adagrad): 4-head x 8d
     + 2-bit Bloom (count >= 3), legacy zero-init direct INT4 ([-7,+7],
     deterministic round) + standard RMSNorm(eps=1e-6) + monotonic Adagrad.
     Isolates INT8-master+SR + damped RMS (c=1.0) + FP32 EMA RMSProp.
  4. Arm E1-Full (Full Carbon-Hardened Tier-1 Engram): 4-head x 8d + 2-bit
     Bloom (count >= 3) + INT8-master + SplitMix64 SR + damped RMS (c=1.0) +
     FP32 EMA RMSProp (beta2=0.999) + code-safe canonical LUT + final 10%
     INT4 QAT/STE cooldown, evaluated BOTH pre-export and post-INT4 export!

Enforces AGENTS.md ROCm gfx1201 safety invariants:
  - Never combines expandable_segments:True with empty_cache() (never calls empty_cache()).
  - Hard RuntimeError if num_alloc_retries != 0 or peak_reserved > 32.0 GiB.
  - Atomic JSON checkpointing per arm + Iso-Token AND Iso-Wall-Clock metrics.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import resource
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if __package__ in (None, ""):
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    _PARENT_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
    if _PARENT_DIR not in sys.path:
        sys.path.insert(0, _PARENT_DIR)
    from core0_lab.pack_forge.engram_multihead import (
        BloomAdmissionFilter,
        EngramConfig,
        MultiHeadEngramTable,
        _FusedNgramLookupFn,
        _MASK63,
        _splitmix64_mix,
        canonicalize_token_ids,
        damped_rms_norm,
        dequantize_int4_packed,
        deterministic_segment_reduce,
        quantize_int4_packed,
    )
    from core0_lab.pack_forge.profile_r9700 import (
        _check_gfx1201_allocator_hygiene,
        _disable_core_dumps,
    )
    from core0_lab.pack_forge.trunk_backbone import (
        Core0LoopedTrunk,
        TrunkConfig,
        chunked_factorized_ce_loss,
    )
else:
    from .engram_multihead import (
        BloomAdmissionFilter,
        EngramConfig,
        MultiHeadEngramTable,
        _FusedNgramLookupFn,
        _MASK63,
        _splitmix64_mix,
        canonicalize_token_ids,
        damped_rms_norm,
        dequantize_int4_packed,
        deterministic_segment_reduce,
        quantize_int4_packed,
    )
    from .profile_r9700 import (
        _check_gfx1201_allocator_hygiene,
        _disable_core_dumps,
    )
    from .trunk_backbone import (
        Core0LoopedTrunk,
        TrunkConfig,
        chunked_factorized_ce_loss,
    )

# ---------------------------------------------------------------------------
# 1. Open License-Verified, Sealed-Vault-Firewalled Corpus Builder
# ---------------------------------------------------------------------------

PERMISSIVE_CODE_LICENSES = frozenset(
    {
        "mit",
        "apache-2.0",
        "bsd-3-clause",
        "bsd-2-clause",
        "bsd-3-clause-clear",
        "isc",
        "unlicense",
        "cc0-1.0",
        "0bsd",
        "zlib",
        "bsl-1.0",
    }
)

DISALLOWED_LICENSE_SUBSTRINGS = (
    "gpl",
    "agpl",
    "lgpl",
    "by-nc",
    "noncommercial",
    "non-commercial",
    "by-nd",
    "noderivs",
    "no-deriv",
    "all rights reserved",
    "proprietary",
)

# Balanced 50% Real Human Prose (entity-rich Wikipedia + literature + textbooks)
# and 50% Permissive OSS Code (Python, C++, Rust, TypeScript, Go, C).
E1AB_CORPUS_SLICES: List[Dict[str, object]] = [
    # Prose (~130 MB UTF-8 -> ~32M tokens)
    {
        "slice_id": "prose_en_wikipedia_0",
        "domain": "prose",
        "kind": "wiki_parquet",
        "repo_id": "wikimedia/wikipedia",
        "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
        "remote_file": "20231101.en/train-00001-of-00041.parquet",
        "spdx": "CC-BY-SA-4.0",
        "target_mb": 75.0,
    },
    {
        "slice_id": "prose_en_gutenberg_0",
        "domain": "prose",
        "kind": "jsonl_gz",
        "repo_id": "common-pile/project_gutenberg_filtered",
        "revision": "3cdf6879c807f4e4e063f2ceb23bc268d8c29ab7",
        "remote_file": "project_gutenberg-dolma-0000.json.gz",
        "spdx": "Public-Domain",
        "target_mb": 35.0,
    },
    {
        "slice_id": "prose_en_libretexts_0",
        "domain": "prose",
        "kind": "jsonl_gz",
        "repo_id": "common-pile/libretexts_filtered",
        "revision": "70388bca52b4a93515e14b1d56618fd7944988fd",
        "remote_file": "libretexts-0000.json.gz",
        "spdx": "CC-BY-4.0/CC-BY-SA-4.0",
        "target_mb": 20.0,
    },
    # Permissive OSS Code (~130 MB UTF-8 -> ~34M tokens)
    {
        "slice_id": "code_python",
        "domain": "code",
        "kind": "stack_jsonl",
        "repo_id": "bigcode/the-stack-smol-xl",
        "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
        "remote_file": "data/python/data.json",
        "spdx": "Permissive-OSS",
        "target_mb": 40.0,
    },
    {
        "slice_id": "code_cpp",
        "domain": "code",
        "kind": "stack_jsonl",
        "repo_id": "bigcode/the-stack-smol-xl",
        "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
        "remote_file": "data/c++/data.json",
        "spdx": "Permissive-OSS",
        "target_mb": 30.0,
    },
    {
        "slice_id": "code_rust",
        "domain": "code",
        "kind": "stack_jsonl",
        "repo_id": "bigcode/the-stack-smol-xl",
        "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
        "remote_file": "data/rust/data.json",
        "spdx": "Permissive-OSS",
        "target_mb": 22.0,
    },
    {
        "slice_id": "code_typescript",
        "domain": "code",
        "kind": "stack_jsonl",
        "repo_id": "bigcode/the-stack-smol-xl",
        "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
        "remote_file": "data/typescript/data.json",
        "spdx": "Permissive-OSS",
        "target_mb": 16.0,
    },
    {
        "slice_id": "code_go",
        "domain": "code",
        "kind": "stack_jsonl",
        "repo_id": "bigcode/the-stack-smol-xl",
        "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
        "remote_file": "data/go/data.json",
        "spdx": "Permissive-OSS",
        "target_mb": 12.0,
    },
    {
        "slice_id": "code_c",
        "domain": "code",
        "kind": "stack_jsonl",
        "repo_id": "bigcode/the-stack-smol-xl",
        "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
        "remote_file": "data/c/data.json",
        "spdx": "Permissive-OSS",
        "target_mb": 10.0,
    },
]


def _is_clean_prose_lic(lic: str) -> bool:
    if not lic or not isinstance(lic, str):
        return False
    low = lic.lower().strip()
    if any(b in low for b in DISALLOWED_LICENSE_SUBSTRINGS):
        return False
    return any(
        ok in low
        for ok in ("public domain", "cc0", "cc-by", "ccby", "creativecommons.org/licenses/by", "apache-2.0", "mit", "bsd", "odc-by")
    )


def _is_permissive_code_lic(licenses: object) -> bool:
    if not licenses:
        return False
    if isinstance(licenses, str):
        licenses = [licenses]
    if not isinstance(licenses, list):
        return False
    normed = [str(x).lower().strip() for x in licenses if x]
    if not normed:
        return False
    if any(any(b in x for b in DISALLOWED_LICENSE_SUBSTRINGS) for x in normed):
        return False
    return any(x in PERMISSIVE_CODE_LICENSES for x in normed)


def _iter_remote_docs(spec: Dict[str, object], fs) -> Iterator[Tuple[str, bool]]:
    import pyarrow.parquet as pq
    import requests

    kind = str(spec["kind"])
    repo_id = str(spec["repo_id"])
    rev = str(spec["revision"])
    remote_file = str(spec["remote_file"])
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/{rev}/{remote_file}"

    if kind == "jsonl_gz":
        r = requests.get(url, stream=True, timeout=60)
        r.raise_for_status()
        r.raw.decode_content = False
        try:
            with gzip.GzipFile(fileobj=r.raw) as gz:
                for raw_line in gz:
                    if not raw_line:
                        continue
                    try:
                        obj = json.loads(raw_line.decode("utf-8"))
                    except Exception:
                        continue
                    text = obj.get("text") or ""
                    meta = obj.get("metadata") or {}
                    lic = str(meta.get("license") or "")
                    yield text, _is_clean_prose_lic(lic)
        finally:
            r.close()
    elif kind == "stack_jsonl":
        r = requests.get(url, stream=True, timeout=60)
        r.raise_for_status()
        try:
            for raw_line in r.iter_lines():
                if not raw_line:
                    continue
                try:
                    obj = json.loads(raw_line.decode("utf-8"))
                except Exception:
                    continue
                text = obj.get("content") or ""
                licenses = obj.get("max_stars_repo_licenses")
                yield text, _is_permissive_code_lic(licenses)
        finally:
            r.close()
    elif kind == "wiki_parquet":
        hf_path = f"datasets/{repo_id}@{rev}/{remote_file}"
        with fs.open(hf_path, "rb") as f:
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=["title", "text"])
                for title, body in zip(tbl["title"].to_pylist(), tbl["text"].to_pylist()):
                    if not body:
                        continue
                    yield (f"{title}\n\n{body}" if title else body), True
    else:
        raise ValueError(f"Unknown slice kind: {kind}")


def prepare_e1ab_dataset(
    data_dir: Path,
    tokenizer_path: Path,
    vault_sig_path: Path,
    *,
    scale: float = 1.0,
) -> Dict[str, object]:
    """Stream, license-gate, Sealed-Vault-firewall, and tokenize 95%/5% train/val."""
    receipt_path = data_dir / "data_receipt.json"
    if (
        receipt_path.is_file()
        and (data_dir / "train.u16").is_file()
        and (data_dir / "val_prose.u16").is_file()
        and (data_dir / "val_code.u16").is_file()
        and (data_dir / "rare_entity_mask.npy").is_file()
    ):
        return json.loads(receipt_path.read_text(encoding="utf-8"))

    data_dir.mkdir(parents=True, exist_ok=True)
    tok_dir = tokenizer_path.parent
    if str(tok_dir) not in sys.path:
        sys.path.insert(0, str(tok_dir))

    from huggingface_hub import HfFileSystem
    from tokenizers import Tokenizer
    from sealed_vault_firewall import SealedVaultFirewall

    print(f"[data] Loading Core0 64K tokenizer from {tokenizer_path} ...", flush=True)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    assert tokenizer.get_vocab_size() == 65_536
    eos_id = tokenizer.token_to_id("<|eos|>")
    assert eos_id is not None

    print(f"[data] Loading Sealed-Vault firewall from {vault_sig_path} ...", flush=True)
    firewall = SealedVaultFirewall.load(vault_sig_path)

    fs = HfFileSystem()
    train_prose_chunks: List[np.ndarray] = []
    train_code_chunks: List[np.ndarray] = []
    val_prose_chunks: List[np.ndarray] = []
    val_code_chunks: List[np.ndarray] = []

    slice_stats: List[Dict[str, object]] = []
    total_fw_rejected = 0
    total_lic_rejected = 0
    total_accepted = 0

    for spec in E1AB_CORPUS_SLICES:
        sid = str(spec["slice_id"])
        domain = str(spec["domain"])
        target_bytes = int(float(spec["target_mb"]) * scale * 1024 * 1024)
        max_doc_bytes = 65_536
        t0 = time.monotonic()

        written_bytes = 0
        acc = 0
        lic_rej = 0
        fw_rej = 0
        batch_train_texts: List[str] = []
        batch_val_texts: List[str] = []

        def flush_encode(texts: List[str], dest: List[np.ndarray]) -> None:
            if not texts:
                return
            encs = tokenizer.encode_batch(texts)
            flat: List[int] = []
            for e in encs:
                flat.extend(e.ids)
                flat.append(eos_id)
            dest.append(np.asarray(flat, dtype=np.uint16))
            texts.clear()

        for text, lic_ok in _iter_remote_docs(spec, fs):
            if not lic_ok:
                lic_rej += 1
                continue
            if not text or len(text) < 128:
                continue
            b = text.encode("utf-8")
            if len(b) > max_doc_bytes:
                text = b[:max_doc_bytes].decode("utf-8", errors="ignore")
                b = text.encode("utf-8")
            if firewall.check_text(text).contaminated:
                fw_rej += 1
                continue

            # Deterministic 95% train / 5% strictly held-out val split by document hash!
            doc_hash = int(hashlib.sha256(b).hexdigest()[:8], 16)
            is_val = (doc_hash % 20) == 0
            if is_val:
                batch_val_texts.append(text)
                if len(batch_val_texts) >= 64:
                    flush_encode(batch_val_texts, val_prose_chunks if domain == "prose" else val_code_chunks)
            else:
                batch_train_texts.append(text)
                if len(batch_train_texts) >= 128:
                    flush_encode(batch_train_texts, train_prose_chunks if domain == "prose" else train_code_chunks)

            written_bytes += len(b)
            acc += 1
            if written_bytes >= target_bytes:
                break

        flush_encode(batch_train_texts, train_prose_chunks if domain == "prose" else train_code_chunks)
        flush_encode(batch_val_texts, val_prose_chunks if domain == "prose" else val_code_chunks)

        total_fw_rejected += fw_rej
        total_lic_rejected += lic_rej
        total_accepted += acc
        elapsed = round(time.monotonic() - t0, 2)
        slice_stats.append(
            {
                "slice_id": sid,
                "domain": domain,
                "repo_id": spec["repo_id"],
                "spdx": spec["spdx"],
                "accepted_docs": acc,
                "lic_rejected": lic_rej,
                "fw_rejected": fw_rej,
                "utf8_mb": round(written_bytes / (1024 * 1024), 2),
                "elapsed_sec": elapsed,
            }
        )
        print(
            f"[data] {sid:24s} | {written_bytes/1048576:6.2f} MB | docs={acc:6d} | "
            f"lic_rej={lic_rej:4d} | fw_rej={fw_rej:3d} | {elapsed:5.1f}s",
            flush=True,
        )

    # Interleave 50/50 prose & code train blocks of 2048 tokens with deterministic shuffle
    train_prose = np.concatenate(train_prose_chunks) if train_prose_chunks else np.empty(0, dtype=np.uint16)
    train_code = np.concatenate(train_code_chunks) if train_code_chunks else np.empty(0, dtype=np.uint16)
    val_prose = np.concatenate(val_prose_chunks) if val_prose_chunks else np.empty(0, dtype=np.uint16)
    val_code = np.concatenate(val_code_chunks) if val_code_chunks else np.empty(0, dtype=np.uint16)

    block_len = 2048
    p_blocks = train_prose[: (len(train_prose) // block_len) * block_len].reshape(-1, block_len)
    c_blocks = train_code[: (len(train_code) // block_len) * block_len].reshape(-1, block_len)
    all_blocks = np.concatenate([p_blocks, c_blocks], axis=0)
    rng = np.random.default_rng(20261229)
    perm = rng.permutation(all_blocks.shape[0])
    train_shuffled = all_blocks[perm].reshape(-1)

    train_shuffled.tofile(data_dir / "train.u16")
    val_prose.tofile(data_dir / "val_prose.u16")
    val_code.tofile(data_dir / "val_code.u16")

    # Compute train token frequency & principled Rare / Entity token ID mask:
    # Tokens with len(decoded.strip()) >= 3, non-reserved (< 65472), whose train
    # occurrence frequency is below the 15th-percentile of val token occurrences
    # (captures proper nouns, rare scientific/API identifiers, entity words).
    train_freq = np.bincount(train_shuffled.astype(np.int64), minlength=65_536)
    val_all = np.concatenate([val_prose[:262_144], val_code[:262_144]])
    val_freqs = train_freq[val_all.astype(np.int64)]
    rare_cutoff = int(np.percentile(val_freqs, 18))

    rare_mask = np.zeros(65_536, dtype=np.bool_)
    for tid in range(65_472):
        if train_freq[tid] <= rare_cutoff:
            s = tokenizer.decode([tid]).strip()
            if len(s) >= 3 and any(ch.isalpha() for ch in s):
                rare_mask[tid] = True
    np.save(data_dir / "rare_entity_mask.npy", rare_mask)
    val_rare_frac = float(rare_mask[val_all.astype(np.int64)].mean())

    receipt = {
        "tokenizer_path": str(tokenizer_path),
        "sealed_vault_overlap_rate": 0.0,
        "total_accepted_docs": total_accepted,
        "total_license_rejected_docs": total_lic_rejected,
        "total_firewall_rejected_docs": total_fw_rejected,
        "train_tokens": int(train_shuffled.size),
        "train_prose_tokens": int(p_blocks.size),
        "train_code_tokens": int(c_blocks.size),
        "val_prose_tokens": int(val_prose.size),
        "val_code_tokens": int(val_code.size),
        "rare_entity_freq_cutoff": rare_cutoff,
        "rare_entity_vocab_ids": int(rare_mask.sum()),
        "rare_entity_val_token_frac": round(val_rare_frac, 4),
        "slices": slice_stats,
    }
    tmp = receipt_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    os.replace(tmp, receipt_path)
    print(
        f"[data] Ready: train={train_shuffled.size/1e6:.2f}M tok "
        f"(prose={p_blocks.size/1e6:.2f}M, code={c_blocks.size/1e6:.2f}M), "
        f"val_prose={val_prose.size/1e6:.2f}M, val_code={val_code.size/1e6:.2f}M, "
        f"rare/entity={val_rare_frac*100:.1f}% of val (cutoff<={rare_cutoff})",
        flush=True,
    )
    return receipt


# ---------------------------------------------------------------------------
# 2. Ablation Engram Variants (E1a-Naive & E1b-Naive) Sharing Exact Primitives
# ---------------------------------------------------------------------------


def _undamped_rmsnorm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Legacy un-damped RMSNorm(eps=1e-6) with 1,000x Jacobian blowup at x=0."""
    x_f32 = x.float()
    return (x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


class AblationEngramTable(MultiHeadEngramTable):
    """MultiHeadEngramTable extended cleanly for Gate E1a/E1b falsification arms.

    Modes:
      - ``arm == "arm_e1_full"``: Exact unmodified Carbon-hardened Tier-1 Engram.
      - ``arm == "arm_e1a_naive"``: Single-hash 32d (num_heads=1, head_dim=32,
        iso-capacity rows_per_head) with Bloom bypassed (write-on-first-sight).
      - ``arm == "arm_e1b_naive"``: 4-head x 8d + 2-bit Bloom (count >= 3),
        legacy zero-init direct symmetric INT4 ([-7, +7], deterministic round,
        FP16 row scale) + un-damped RMSNorm(eps=1e-6) + monotonic Adagrad.
    """

    def __init__(
        self,
        config: EngramConfig,
        canon_lut: Optional[torch.Tensor],
        *,
        bypass_bloom: bool = False,
        legacy_e1b_mode: bool = False,
    ) -> None:
        super().__init__(config=config, canon_lut=canon_lut)
        self.bypass_bloom = bool(bypass_bloom)
        self.legacy_e1b_mode = bool(legacy_e1b_mode)
        if self.legacy_e1b_mode:
            # Legacy Arm E1b-Naive: zero-init direct symmetric INT4 weights (stored
            # in weight_i8 restricted strictly to [-7, +7] with FP16 row scales) +
            # monotonic Adagrad accumulator (stored in ema_sq as cumulative sum_sq!).
            with torch.no_grad():
                self.unigram.weight_i8.zero_()
                self.unigram.row_scale.zero_()
                self.unigram.ema_sq.zero_()
                self.unigram.row_steps.zero_()
                self._ng_weight_i8.zero_()
                self._ng_row_scale.zero_()
                self._ng_ema_sq.zero_()
                self._ng_row_steps.zero_()

    def forward(
        self,
        token_ids: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        update_bloom: Optional[bool] = None,
        record_bloom_for_ddp: bool = False,
        kb_ref_active: bool | torch.Tensor = False,
        out_dtype: torch.dtype = torch.float32,
        return_raw: bool = False,
        validate_bounds: bool = True,
    ) -> torch.Tensor:
        if not self.bypass_bloom and not self.legacy_e1b_mode:
            return super().forward(
                token_ids,
                valid_mask=valid_mask,
                update_bloom=update_bloom,
                record_bloom_for_ddp=record_bloom_for_ddp,
                kb_ref_active=kb_ref_active,
                out_dtype=out_dtype,
                return_raw=return_raw,
                validate_bounds=validate_bounds,
            )

        if update_bloom is None:
            update_bloom = self.training
        canon_ids = canonicalize_token_ids(
            token_ids,
            self.canon_lut_i64,
            valid_mask=valid_mask,
            validate_bounds=validate_bounds,
        )
        u_vec = self.unigram(
            canon_ids,
            active_mask=valid_mask,
            use_int4_ste=self.use_int4_ste,
            out_dtype=out_dtype,
        )
        order_keys = self._extract_order_keys(canon_ids, valid_token_mask=valid_mask)
        keys_list: List[torch.Tensor] = []
        admitted_list: List[torch.Tensor] = []
        for name in self.ORDER_NAMES:
            keys, valid_order_mask = order_keys[name]
            if self.bypass_bloom:
                admitted_mask = valid_order_mask
            else:
                bloom: BloomAdmissionFilter = self.bloom_filters[name]  # type: ignore[assignment]
                if update_bloom:
                    admitted_mask = bloom.observe(
                        keys, valid_mask=valid_order_mask, record_for_ddp=record_bloom_for_ddp
                    )
                else:
                    admitted_mask = bloom.is_admitted(keys) & valid_order_mask
            keys_list.append(keys)
            admitted_list.append(admitted_mask)

        stacked_keys = torch.stack(keys_list, dim=0)
        stacked_admitted = torch.stack(admitted_list, dim=0)
        mixed = _splitmix64_mix(
            stacked_keys.unsqueeze(1) ^ self._ng_seeds_2d.unsqueeze(-1).unsqueeze(-1)
        )
        r_head = self.config.rows_per_head
        buckets = (mixed & (r_head - 1)) if (r_head & (r_head - 1)) == 0 else ((mixed & _MASK63) % r_head)
        composite_ids = buckets + self._ng_offsets_2d.unsqueeze(-1).unsqueeze(-1)

        ng_vec = _FusedNgramLookupFn.apply(
            self._ng_grad_anchor,
            composite_ids,
            stacked_admitted,
            self,
            self.use_int4_ste,
            out_dtype,
        )
        e_raw = torch.cat((u_vec, ng_vec), dim=-1)
        if return_raw:
            return e_raw
        if self.legacy_e1b_mode:
            return _undamped_rmsnorm(e_raw, eps=1e-6)
        return damped_rms_norm(e_raw, c=self.config.damped_rms_c)

    @torch.no_grad()
    def _step_legacy_adagrad_int4_buffer(
        self,
        uniq_ids: torch.Tensor,
        grads: torch.Tensor,
        w_flat: torch.Tensor,
        s_flat: torch.Tensor,
        sum_sq_flat: torch.Tensor,
        st_flat: torch.Tensor,
        *,
        lr: float,
        eps: float,
        grad_clip_norm: Optional[float],
    ) -> float:
        """Legacy Arm E1b-Naive: monotonic Adagrad + direct INT4 [-7, +7] round."""
        if uniq_ids.numel() == 0:
            return 0.0
        g_sq_mean = grads.pow(2).mean(dim=-1)
        raw_grad_max = float(grads.abs().max().item()) if grads.numel() > 0 else 0.0
        nz_mask = g_sq_mean > 0.0

        # Note: in legacy E1b, un-damped RMSNorm(eps=1e-6) injects a 1,000x spike
        # at e=0 right into Adagrad's monotonic sum_sq accumulator!
        if grad_clip_norm is not None and grad_clip_norm > 0.0:
            row_norms = grads.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            # Clip at 1000.0 would allow full blowup; we apply NO artificial extra
            # damping beyond standard Adagrad, matching legacy pre-Carbon design.
            # (Even with generous clip 100.0, 1000x RMSNorm spike blows up sum_sq!)
            clip_coef = torch.clamp(grad_clip_norm / row_norms, max=1.0)
            grads = grads * clip_coef
            g_sq_mean = grads.pow(2).mean(dim=-1)

        old_w = w_flat[uniq_ids]
        old_s = s_flat[uniq_ids].float()
        w_cur = old_w.float() * old_s.unsqueeze(-1)

        sum_sq_prev = sum_sq_flat[uniq_ids].float()
        # Monotonic Adagrad (no beta2 decay!): sum_sq grows forever.
        sum_sq_new = sum_sq_prev + g_sq_mean
        denom = torch.sqrt(sum_sq_new) + eps
        w_new = w_cur - lr * (grads / denom.unsqueeze(-1))

        # Direct symmetric INT4 [-7, +7] deterministic round with FP16 row scale!
        max_abs = w_new.abs().amax(dim=-1)
        s4_f16 = (max_abs / 7.0).clamp(max=65_504.0).to(torch.float16)
        s4 = s4_f16.float()
        s4_safe = torch.where(s4 > 0.0, s4, torch.ones_like(s4))
        q4 = torch.clamp(torch.round(w_new / s4_safe.unsqueeze(-1)), -7.0, 7.0)
        q4 = torch.where(s4.unsqueeze(-1) > 0.0, q4, torch.zeros_like(q4)).to(torch.int8)

        old_steps = st_flat[uniq_ids]
        new_steps = (old_steps.to(torch.int64) + 1).clamp(max=2**31 - 1).to(torch.int32)

        w_flat[uniq_ids] = torch.where(nz_mask.unsqueeze(-1), q4, old_w)
        s_flat[uniq_ids] = torch.where(nz_mask, s4, old_s)
        sum_sq_flat[uniq_ids] = torch.where(nz_mask, sum_sq_new, sum_sq_prev)
        st_flat[uniq_ids] = torch.where(nz_mask, new_steps, old_steps)
        return raw_grad_max

    @torch.no_grad()
    def step_ablation(
        self,
        *,
        lr: float = 1e-2,
        beta2: float = 0.999,
        eps: float = 1e-8,
        grad_clip_norm: Optional[float] = 1.0,
    ) -> Tuple[int, float]:
        """Run one sparse optimizer step; returns (non_unigram_rows_updated, max_raw_grad)."""
        if not self.legacy_e1b_mode:
            # Capture raw grad peak cleanly without extra sync unless needed? No,
            # compute fast fused step via base class!
            upd = self.step_ema_rmsprop(
                lr=lr,
                beta2=beta2,
                eps=eps,
                grad_clip_norm=grad_clip_norm,
                sync_ddp=False,
                stochastic_rounding=True,
            )
            non_uni = sum(v for k, v in upd.items() if k != "unigram")
            return non_uni, 0.0

        # Legacy Arm E1b-Naive step: monotonic Adagrad + direct INT4 [-7, +7] round
        # (no per-row grad clipping before Adagrad so RMSNorm(0) blowup is authentic!).
        u_ids, u_grads = self.unigram.get_coalesced_sparse_grad(sync_ddp=False)
        self.unigram.zero_sparse_grad()
        gmax_u = self._step_legacy_adagrad_int4_buffer(
            u_ids,
            u_grads,
            self.unigram.weight_i8,
            self.unigram.row_scale,
            self.unigram.ema_sq,
            self.unigram.row_steps,
            lr=lr,
            eps=1e-6,
            grad_clip_norm=None,
        )

        if self._pending_ng_ids:
            cat_ids = torch.cat(self._pending_ng_ids, dim=0)
            cat_grads = torch.cat(self._pending_ng_grads, dim=0)
        else:
            dev = self._ng_weight_i8.device
            cat_ids = torch.empty(0, dtype=torch.int64, device=dev)
            cat_grads = torch.empty((0, self.config.head_dim), dtype=torch.float32, device=dev)
        self._pending_ng_ids.clear()
        self._pending_ng_grads.clear()

        ng_ids, ng_grads = deterministic_segment_reduce(cat_ids, cat_grads)
        num_slots = len(self._ng_subtables)
        total_rows = num_slots * self.config.rows_per_head
        gmax_ng = self._step_legacy_adagrad_int4_buffer(
            ng_ids,
            ng_grads,
            self._ng_weight_i8.view(total_rows, self.config.head_dim),
            self._ng_row_scale.view(total_rows),
            self._ng_ema_sq.view(total_rows),
            self._ng_row_steps.view(total_rows),
            lr=lr,
            eps=1e-6,
            grad_clip_norm=None,
        )
        return int(ng_ids.numel()), max(gmax_u, gmax_ng)

    @torch.no_grad()
    def compute_table_health(self) -> Dict[str, float]:
        """Measure % dead/zero rows and % saturated/clipped rows across n-gram tables."""
        max_q = 7 if self.legacy_e1b_mode else 127
        num_slots = len(self._ng_subtables)
        total_rows = num_slots * self.config.rows_per_head
        w = self._ng_weight_i8.view(total_rows, self.config.head_dim)
        steps = self._ng_row_steps.view(total_rows)

        touched = steps > 0
        n_touched = int(touched.sum().item())
        all_zero_all = (w == 0).all(dim=-1)
        dead_total_pct = float(all_zero_all.float().mean().item()) * 100.0

        if n_touched > 0:
            w_t = w[touched]
            dead_touched_pct = float((w_t == 0).all(dim=-1).float().mean().item()) * 100.0
            # Row is saturated/clipped if >= 50% of its coordinates sit at +/- max_q
            sat_frac = (w_t.abs() >= max_q).float().mean(dim=-1)
            sat_touched_pct = float((sat_frac >= 0.5).float().mean().item()) * 100.0
            mean_steps_touched = float(steps[touched].float().mean().item())
            mean_scale_touched = float(self._ng_row_scale.view(total_rows)[touched].float().mean().item())
            mean_abs_w_touched = float(
                (w_t.float().abs() * self._ng_row_scale.view(total_rows)[touched].float().unsqueeze(-1))
                .mean()
                .item()
            )
        else:
            dead_touched_pct = 100.0
            sat_touched_pct = 0.0
            mean_steps_touched = 0.0
            mean_scale_touched = 0.0
            mean_abs_w_touched = 0.0

        return {
            "total_ngram_rows": total_rows,
            "touched_ngram_rows": n_touched,
            "touched_ngram_pct": round(100.0 * n_touched / max(total_rows, 1), 3),
            "dead_zero_rows_all_pct": round(dead_total_pct, 3),
            "dead_zero_rows_touched_pct": round(dead_touched_pct, 3),
            "saturated_rows_touched_pct": round(sat_touched_pct, 3),
            "mean_steps_touched": round(mean_steps_touched, 2),
            "mean_scale_touched": round(mean_scale_touched, 6),
            "mean_abs_weight_touched": round(mean_abs_w_touched, 6),
        }

    @torch.no_grad()
    def apply_packed_int4_export_in_place(self, probe_ids: Optional[torch.Tensor] = None) -> Tuple[bool, float]:
        """Export every subtable to packed symmetric INT4 (16 B/32d) and verify parity."""
        if probe_ids is None:
            probe_ids = torch.randint(0, self.config.vocab_size, (2, 128), device=self._ng_weight_i8.device)
        parity_ok, max_err = self.verify_int4_export_parity(probe_ids, atol=1e-5)

        exported = self.export_int4_bundle()
        # Replace in-memory weights with exact dequantized INT4 values (q in [-7,+7], FP16 scale)
        # so subsequent evaluation measures TRUE packed INT4 deployment quality!
        u_p, u_s = exported["unigram"]
        u_deq = dequantize_int4_packed(u_p, u_s, dtype=torch.float32)
        u_s_safe = torch.where(u_s.float() > 0.0, u_s.float(), torch.ones_like(u_s.float()))
        self.unigram.weight_i8.copy_(torch.clamp(torch.round(u_deq / u_s_safe.unsqueeze(-1)), -7, 7).to(torch.int8))
        self.unigram.row_scale.copy_(u_s.float())

        for slot, name in enumerate(self._ng_subtable_names):
            p, s = exported[name]
            deq = dequantize_int4_packed(p, s, dtype=torch.float32)
            s_f = s.float()
            s_safe = torch.where(s_f > 0.0, s_f, torch.ones_like(s_f))
            q = torch.clamp(torch.round(deq / s_safe.unsqueeze(-1)), -7, 7).to(torch.int8)
            self._ng_weight_i8[slot].copy_(q)
            self._ng_row_scale[slot].copy_(s_f)
        self.disable_int4_ste()
        return parity_ok, max_err


# ---------------------------------------------------------------------------
# 3. Held-Out Validation (Overall, Prose, Code, Rare/Entity Loss & PPL)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_heldout(
    trunk: Core0LoopedTrunk,
    engram: Optional[AblationEngramTable],
    val_prose_seqs: torch.Tensor,  # [N_p, S+1] int64 on CPU
    val_code_seqs: torch.Tensor,   # [N_c, S+1] int64 on CPU
    rare_mask_gpu: torch.Tensor,   # [65536] bool on GPU
    *,
    device: torch.device,
    num_loops: int,
    eval_batch_size: int,
    chunk_size: int = 512,
) -> Dict[str, float]:
    """Compute exact held-out Loss & PPL split across Overall, Prose, Code, and Rare/Entity."""
    trunk.eval()
    if engram is not None:
        engram.eval()

    def eval_domain(seqs: torch.Tensor) -> Tuple[float, int, float, int]:
        loss_sum = 0.0
        tok_cnt = 0
        rare_loss_sum = 0.0
        rare_cnt = 0
        embed_w = trunk.embed_tokens.weight.float()

        for start in range(0, seqs.shape[0], eval_batch_size):
            batch = seqs[start : start + eval_batch_size].to(device, non_blocking=True)
            inp = batch[:, :-1]
            tgt = batch[:, 1:]
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                e_t1 = (
                    engram(inp, update_bloom=False, out_dtype=torch.bfloat16, validate_bounds=False)
                    if engram is not None
                    else None
                )
                u_out, _ = trunk.forward_hidden(
                    inp, num_loops=num_loops, sidecar=None, e_tier1=e_t1, grad_ckpt=False
                )

            u_flat = u_out.reshape(-1, u_out.shape[-1]).float()
            t_flat = tgt.reshape(-1)
            r_flat = rare_mask_gpu[t_flat]

            for c0 in range(0, u_flat.shape[0], chunk_size):
                c1 = min(c0 + chunk_size, u_flat.shape[0])
                logits = F.linear(u_flat[c0:c1], embed_w)
                per_tok = F.cross_entropy(logits, t_flat[c0:c1], reduction="none")
                loss_sum += float(per_tok.sum().item())
                tok_cnt += c1 - c0
                rm = r_flat[c0:c1]
                rc = int(rm.sum().item())
                if rc > 0:
                    rare_loss_sum += float(per_tok[rm].sum().item())
                    rare_cnt += rc
        return loss_sum, tok_cnt, rare_loss_sum, rare_cnt

    p_loss, p_n, pr_loss, pr_n = eval_domain(val_prose_seqs)
    c_loss, c_n, cr_loss, cr_n = eval_domain(val_code_seqs)

    tot_loss = (p_loss + c_loss) / max(p_n + c_n, 1)
    prose_loss = p_loss / max(p_n, 1)
    code_loss = c_loss / max(c_n, 1)
    rare_loss = (pr_loss + cr_loss) / max(pr_n + cr_n, 1)

    trunk.train()
    if engram is not None:
        engram.train()

    def safe_ppl(x: float) -> float:
        return round(math.exp(min(x, 20.0)), 4)

    return {
        "overall_loss": round(tot_loss, 5),
        "overall_ppl": safe_ppl(tot_loss),
        "prose_loss": round(prose_loss, 5),
        "prose_ppl": safe_ppl(prose_loss),
        "code_loss": round(code_loss, 5),
        "code_ppl": safe_ppl(code_loss),
        "rare_entity_loss": round(rare_loss, 5),
        "rare_entity_ppl": safe_ppl(rare_loss),
        "rare_eval_tokens": pr_n + cr_n,
        "total_eval_tokens": p_n + c_n,
    }


# ---------------------------------------------------------------------------
# 4. Single-Arm Training Loop (Strict gfx1201 Safety + Iso-Wall-Clock Tracking)
# ---------------------------------------------------------------------------


def _load_canonical_lut(lut_path: Path) -> torch.Tensor:
    arr = np.fromfile(lut_path, dtype="<u4")
    if arr.shape != (65_536,):
        raise ValueError(f"Expected 65536 uint32 entries in {lut_path}, got {arr.shape}")
    return torch.from_numpy(arr.astype(np.int64)).to(torch.uint32)


def run_arm(
    arm_name: str,
    *,
    train_u16: np.ndarray,
    val_prose_seqs: torch.Tensor,
    val_code_seqs: torch.Tensor,
    rare_mask_gpu: torch.Tensor,
    canon_lut: torch.Tensor,
    device: torch.device,
    target_tokens: int,
    batch_size: int,
    seq_len: int,
    num_loops: int,
    grad_ckpt: bool,
    rows_per_head: int,
    bloom_counters: int,
    trunk_lr: float,
    engram_lr: float,
    eval_points: int,
    iso_wall_target_sec: Optional[float],
    use_compile: bool = True,
    max_reserved_gib: float = 32.0,
) -> Dict[str, object]:
    """Train one matched L0-Proxy arm and collect full Iso-Token & Iso-Wall-Clock telemetry."""
    _check_gfx1201_allocator_hygiene(device)
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)

    trunk_cfg = TrunkConfig.l0_proxy_213m(grad_ckpt=grad_ckpt)
    trunk = Core0LoopedTrunk(trunk_cfg).to(device=device, dtype=torch.float32)
    train_trunk_fwd = torch.compile(trunk.forward_hidden) if use_compile else trunk.forward_hidden

    engram: Optional[AblationEngramTable] = None
    if arm_name == "arm0_baseline":
        trunk.tier1_engram_proj.weight.requires_grad_(False)
    elif arm_name == "arm_e1a_naive":
        # Single-hash 32d, NO Bloom, iso-capacity (rows_per_head * 32 == 4 * rows_per_head * 8!)
        e_cfg = EngramConfig(
            tier=1,
            vocab_size=65_536,
            num_heads=1,
            head_dim=32,
            rows_per_head=rows_per_head,
            bloom_counters=bloom_counters,
            bloom_threshold=1,
            damped_rms_c=1.0,
            init_mode="small_ternary",
        )
        engram = AblationEngramTable(
            e_cfg, canon_lut=canon_lut, bypass_bloom=True, legacy_e1b_mode=False
        ).to(device=device)
    elif arm_name == "arm_e1b_naive":
        # 4-head x 8d + 2-bit Bloom (count >= 3), zero-init INT4 + un-damped RMSNorm + Adagrad
        e_cfg = EngramConfig(
            tier=1,
            vocab_size=65_536,
            num_heads=4,
            head_dim=8,
            rows_per_head=rows_per_head,
            bloom_counters=bloom_counters,
            bloom_threshold=3,
            damped_rms_c=1.0,
            init_mode="zero",
        )
        engram = AblationEngramTable(
            e_cfg, canon_lut=canon_lut, bypass_bloom=False, legacy_e1b_mode=True
        ).to(device=device)
    elif arm_name == "arm_e1_full":
        # Full Carbon-hardened Tier-1 Engram + final 10% INT4 QAT/STE cooldown
        e_cfg = EngramConfig(
            tier=1,
            vocab_size=65_536,
            num_heads=4,
            head_dim=8,
            rows_per_head=rows_per_head,
            bloom_counters=bloom_counters,
            bloom_threshold=3,
            damped_rms_c=1.0,
            init_mode="small_ternary",
        )
        engram = AblationEngramTable(
            e_cfg, canon_lut=canon_lut, bypass_bloom=False, legacy_e1b_mode=False
        ).to(device=device)
    elif arm_name == "arm_e1_full_v2":
        # Root-cause-fixed Tier-1 Engram: non-saturating 64M-counter Bloom (0.04% FPR
        # at 20.48M tokens) + zero-init Engram + N(0, 0.02) tier1_engram_proj ->
        # exact Step-0 identity (W_proj @ 0 == 0), immediate Step-0 grads via damped
        # RMS (c=1.0, Jacobian=I), AND zero mid-training noise shock on Bloom admission!
        with torch.no_grad():
            nn.init.normal_(trunk.tier1_engram_proj.weight, mean=0.0, std=0.02)
        e_cfg = EngramConfig(
            tier=1,
            vocab_size=65_536,
            num_heads=4,
            head_dim=8,
            rows_per_head=rows_per_head,
            bloom_counters=max(bloom_counters, 1 << 26),
            bloom_threshold=3,
            damped_rms_c=1.0,
            init_mode="zero",
        )
        engram = AblationEngramTable(
            e_cfg, canon_lut=canon_lut, bypass_bloom=False, legacy_e1b_mode=False
        ).to(device=device)
    else:
        raise ValueError(f"Unknown arm_name: {arm_name}")

    # Standard AdamW weight decay split (no decay on 1D norms/biases)
    decay_params = []
    nodecay_params = []
    for n, p in trunk.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in n or "bias" in n:
            nodecay_params.append(p)
        else:
            decay_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.1},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=trunk_lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )

    tokens_per_step = batch_size * seq_len
    total_steps = max(1, target_tokens // tokens_per_step)
    warmup_steps = max(10, int(0.05 * total_steps))
    eval_every = max(1, total_steps // eval_points)
    qat_start_step = int(0.90 * total_steps)

    # Prepare contiguous non-overlapping train sequences [num_seqs, seq_len + 1]
    stride = seq_len + 1
    num_train_seqs = len(train_u16) // stride
    if num_train_seqs < batch_size:
        raise RuntimeError(f"Not enough train tokens ({len(train_u16)}) for B={batch_size}, S={seq_len}")
    train_seqs = train_u16[: num_train_seqs * stride].reshape(num_train_seqs, stride)

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)

    trajectory: List[Dict[str, object]] = []
    step_times_ms: List[float] = []
    grad_norms: List[float] = []
    e1b_raw_grad_peaks: List[float] = []
    nan_count = 0
    total_non_uni_updates = 0
    iso_wall_eval: Optional[Dict[str, object]] = None
    train_elapsed_sec = 0.0

    # Step-0 initial eval
    ev0 = evaluate_heldout(
        trunk, engram, val_prose_seqs, val_code_seqs, rare_mask_gpu,
        device=device, num_loops=num_loops, eval_batch_size=max(batch_size, 8),
    )
    trajectory.append({"step": 0, "tokens": 0, "train_sec": 0.0, **ev0})
    print(
        f"[{arm_name}] step=0/{total_steps} | val={ev0['overall_loss']:.4f} "
        f"(prose={ev0['prose_loss']:.4f}, code={ev0['code_loss']:.4f}, rare={ev0['rare_entity_loss']:.4f})",
        flush=True,
    )

    seq_cursor = 0
    for step in range(1, total_steps + 1):
        # Cosine LR schedule with 5% linear warmup
        if step <= warmup_steps:
            lr_mult = step / float(warmup_steps)
        else:
            prog = (step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        cur_trunk_lr = trunk_lr * lr_mult
        cur_eng_lr = engram_lr * lr_mult
        for pg in optimizer.param_groups:
            pg["lr"] = cur_trunk_lr

        # Enable INT4 QAT/STE for final 10% cooldown on Arm E1-Full / E1-Full-v2!
        if arm_name in ("arm_e1_full", "arm_e1_full_v2") and engram is not None and step == qat_start_step:
            engram.enable_int4_ste()
            print(f"[{arm_name}] Enabled INT4 QAT/STE cooldown at step {step}/{total_steps}", flush=True)

        # Deterministic wrap-around batch slicing (same sequence order across all 4 arms!)
        idx_start = seq_cursor % num_train_seqs
        if idx_start + batch_size <= num_train_seqs:
            batch_np = train_seqs[idx_start : idx_start + batch_size]
        else:
            p1 = train_seqs[idx_start:]
            p2 = train_seqs[: batch_size - p1.shape[0]]
            batch_np = np.concatenate([p1, p2], axis=0)
        seq_cursor += batch_size

        batch_t = torch.from_numpy(batch_np.astype(np.int64)).to(device, non_blocking=True)
        inp = batch_t[:, :-1]
        tgt = batch_t[:, 1:]

        optimizer.zero_grad(set_to_none=True)
        if engram is not None:
            engram.zero_sparse_grad()

        torch.cuda.synchronize(device)
        t_step0 = time.perf_counter()

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            e_t1 = (
                engram(inp, update_bloom=True, out_dtype=torch.bfloat16, validate_bounds=False)
                if engram is not None
                else None
            )
            u_out, _ = train_trunk_fwd(
                inp, num_loops=num_loops, sidecar=None, e_tier1=e_t1, grad_ckpt=grad_ckpt
            )
            loss = chunked_factorized_ce_loss(u_out, trunk.embed_tokens.weight, tgt, chunk_size=2048)

        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(trunk.parameters(), 1.0).item())
        if not math.isfinite(gnorm) or not bool(torch.isfinite(loss.detach())):
            nan_count += 1
        grad_norms.append(gnorm)

        optimizer.step()
        if engram is not None:
            non_uni, raw_gmax = engram.step_ablation(
                lr=cur_eng_lr, beta2=0.999, eps=1e-8, grad_clip_norm=1.0
            )
            total_non_uni_updates += non_uni
            if raw_gmax > 0.0:
                e1b_raw_grad_peaks.append(raw_gmax)

        torch.cuda.synchronize(device)
        step_ms = (time.perf_counter() - t_step0) * 1000.0
        # Exclude steps 1-2 from wall-clock & step_ms so torch.compile JIT warmup
        # never biases Iso-Wall-Clock comparisons between arms!
        if step > 2:
            train_elapsed_sec += step_ms / 1000.0
            step_times_ms.append(step_ms)

        # Capture exact Iso-Wall-Clock snapshot right when train_elapsed_sec crosses Arm 0's T_base!
        if (
            iso_wall_target_sec is not None
            and iso_wall_eval is None
            and train_elapsed_sec >= iso_wall_target_sec
            and step < total_steps
        ):
            ev_w = evaluate_heldout(
                trunk, engram, val_prose_seqs, val_code_seqs, rare_mask_gpu,
                device=device, num_loops=num_loops, eval_batch_size=max(batch_size, 8),
            )
            iso_wall_eval = {
                "step": step,
                "tokens": step * tokens_per_step,
                "train_sec": round(train_elapsed_sec, 2),
                **ev_w,
            }
            print(
                f"[{arm_name}] ISO-WALL-CLOCK ({train_elapsed_sec:.1f}s, {step*tokens_per_step/1e6:.2f}M tok) | "
                f"val={ev_w['overall_loss']:.4f} (ppl={ev_w['overall_ppl']:.2f}, rare={ev_w['rare_entity_loss']:.4f})",
                flush=True,
            )

        if step % eval_every == 0 or step == total_steps:
            ev = evaluate_heldout(
                trunk, engram, val_prose_seqs, val_code_seqs, rare_mask_gpu,
                device=device, num_loops=num_loops, eval_batch_size=max(batch_size, 8),
            )
            rec = {
                "step": step,
                "tokens": step * tokens_per_step,
                "train_sec": round(train_elapsed_sec, 2),
                "train_loss": round(float(loss.detach().float().item()), 5),
                "grad_norm": round(gnorm, 4),
                **ev,
            }
            trajectory.append(rec)
            avg_ms = sum(step_times_ms[-50:]) / max(len(step_times_ms[-50:]), 1)
            toks_s = tokens_per_step / (avg_ms / 1000.0) if avg_ms > 0 else 0.0
            print(
                f"[{arm_name}] step={step:4d}/{total_steps} ({step*tokens_per_step/1e6:5.2f}M tok, "
                f"{train_elapsed_sec:6.1f}s, {avg_ms:5.1f}ms/step, {toks_s:7.0f} tok/s) | "
                f"val={ev['overall_loss']:.4f} (ppl={ev['overall_ppl']:.2f}) | "
                f"prose={ev['prose_loss']:.4f} code={ev['code_loss']:.4f} rare={ev['rare_entity_loss']:.4f}",
                flush=True,
            )

    # Strict AGENTS.md gfx1201 VRAM & retry checks!
    peak_alloc_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
    peak_res_gib = torch.cuda.max_memory_reserved(device) / (1024**3)
    num_alloc_retries = int(torch.cuda.memory_stats(device).get("num_alloc_retries", 0))
    if num_alloc_retries != 0:
        raise RuntimeError(f"{arm_name}: ROCm gfx1201 violation num_alloc_retries={num_alloc_retries} != 0")
    if peak_res_gib > max_reserved_gib:
        raise RuntimeError(f"{arm_name}: VRAM ceiling exceeded {peak_res_gib:.2f} > {max_reserved_gib:.2f} GiB")

    table_health = engram.compute_table_health() if engram is not None else {}

    # Final packed INT4 (16 B / 32d row) export & dequant parity verification on Arm E1-Full / E1-Full-v2!
    int4_export_eval: Optional[Dict[str, object]] = None
    if arm_name in ("arm_e1_full", "arm_e1_full_v2") and engram is not None:
        probe_real = val_prose_seqs[:2, :256].to(device)
        parity_ok, max_err = engram.apply_packed_int4_export_in_place(probe_ids=probe_real)
        ev_i4 = evaluate_heldout(
            trunk, engram, val_prose_seqs, val_code_seqs, rare_mask_gpu,
            device=device, num_loops=num_loops, eval_batch_size=max(batch_size, 8),
        )
        int4_export_eval = {
            "parity_ok": parity_ok,
            "max_abs_dequant_err": max_err,
            **ev_i4,
        }
        print(
            f"[{arm_name}] POST-INT4-EXPORT (16B/32d row): parity_ok={parity_ok} "
            f"max_err={max_err:.2e} | val={ev_i4['overall_loss']:.4f} (ppl={ev_i4['overall_ppl']:.2f}, "
            f"rare={ev_i4['rare_entity_loss']:.4f})",
            flush=True,
        )

    final_ev = trajectory[-1]
    if iso_wall_eval is None:
        iso_wall_eval = dict(final_ev)

    mean_step_ms = sum(step_times_ms) / max(len(step_times_ms), 1)
    tok_per_sec = tokens_per_step / (mean_step_ms / 1000.0) if mean_step_ms > 0 else 0.0
    gn_arr = np.asarray(grad_norms, dtype=np.float64)

    result = {
        "arm_name": arm_name,
        "target_tokens": total_steps * tokens_per_step,
        "total_steps": total_steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "num_loops": num_loops,
        "grad_ckpt": grad_ckpt,
        "trunk_params": trunk.parameter_count(),
        "train_elapsed_sec": round(train_elapsed_sec, 2),
        "mean_step_ms": round(mean_step_ms, 3),
        "tokens_per_sec": round(tok_per_sec, 1),
        "peak_allocated_gib": round(peak_alloc_gib, 4),
        "peak_reserved_gib": round(peak_res_gib, 4),
        "num_alloc_retries": num_alloc_retries,
        "nan_count": nan_count,
        "total_non_unigram_row_updates": total_non_uni_updates,
        "grad_norm_stats": {
            "mean": round(float(gn_arr.mean()), 4),
            "p95": round(float(np.percentile(gn_arr, 95)), 4),
            "max": round(float(gn_arr.max()), 4),
            "step1_to_10_max": round(float(gn_arr[:10].max()), 4),
            "e1b_raw_engram_grad_max": round(max(e1b_raw_grad_peaks), 3) if e1b_raw_grad_peaks else None,
        },
        "table_health": table_health,
        "iso_token_final": final_ev,
        "iso_wall_clock": iso_wall_eval,
        "post_int4_export": int4_export_eval,
        "trajectory": trajectory,
    }

    # Explicitly release tensors (NEVER call torch.cuda.empty_cache() on gfx1201!)
    del optimizer, trunk, engram
    return result


# ---------------------------------------------------------------------------
# 5. CLI & Full 4-Arm Orchestrator
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate E1a & E1b Real-Silicon Engram Micro-Ablations on L0-Proxy")
    p.add_argument("--data-dir", type=Path, default=Path("/srv/ai/caches/tmp/core0_e1ab_data"))
    p.add_argument("--tokenizer", type=Path, default=Path("/workspace/core0_lab/tokenizer_64k/core0_64k_tokenizer.json"))
    p.add_argument("--canon-lut", type=Path, default=Path("/workspace/core0_lab/tokenizer_64k/code_safe_canonical_lut.bin"))
    p.add_argument("--vault-sig", type=Path, default=Path("/workspace/core0_lab/tokenizer_64k/sealed_vault_signatures.bin.zst"))
    p.add_argument("--out-json", type=Path, default=Path("/workspace/core0_lab/pack_forge/gate_e1ab_results.json"))
    p.add_argument("--ckpt-dir", type=Path, default=Path("/srv/ai/caches/tmp/core0_e1ab_ckpts"))
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--data-scale", type=float, default=1.0)
    p.add_argument("--target-tokens", type=int, default=50_000_000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--num-loops", type=int, default=2)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--rows-per-head", type=int, default=131_072)
    p.add_argument("--bloom-counters", type=int, default=(1 << 22))
    p.add_argument("--trunk-lr", type=float, default=6e-4)
    p.add_argument("--engram-lr", type=float, default=1.5e-2)
    p.add_argument("--eval-points", type=int, default=8)
    p.add_argument("--eval-seqs-per-domain", type=int, default=256)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--arms", nargs="+", default=["arm0_baseline", "arm_e1a_naive", "arm_e1b_naive", "arm_e1_full"])
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    _disable_core_dumps()
    args = parse_args(argv)

    data_receipt = prepare_e1ab_dataset(
        args.data_dir, args.tokenizer, args.vault_sig, scale=args.data_scale
    )
    if args.prepare_only:
        return 0

    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm GPU 0 is required for Gate E1a/E1b run")
    _check_gfx1201_allocator_hygiene(device)

    print(
        f"[init] GPU={torch.cuda.get_device_name(0)} | target_tokens={args.target_tokens/1e6:.1f}M "
        f"| B={args.batch_size} S={args.seq_len} R={args.num_loops} grad_ckpt={args.grad_ckpt} "
        f"| rows_per_head={args.rows_per_head}",
        flush=True,
    )

    train_u16 = np.fromfile(args.data_dir / "train.u16", dtype=np.uint16)
    val_prose_u16 = np.fromfile(args.data_dir / "val_prose.u16", dtype=np.uint16)
    val_code_u16 = np.fromfile(args.data_dir / "val_code.u16", dtype=np.uint16)
    rare_mask_np = np.load(args.data_dir / "rare_entity_mask.npy")
    rare_mask_gpu = torch.from_numpy(rare_mask_np).to(device=device, dtype=torch.bool)
    canon_lut = _load_canonical_lut(args.canon_lut)

    stride = args.seq_len + 1
    n_vp = min(args.eval_seqs_per_domain, len(val_prose_u16) // stride)
    n_vc = min(args.eval_seqs_per_domain, len(val_code_u16) // stride)
    val_prose_seqs = torch.from_numpy(val_prose_u16[: n_vp * stride].reshape(n_vp, stride).astype(np.int64))
    val_code_seqs = torch.from_numpy(val_code_u16[: n_vc * stride].reshape(n_vc, stride).astype(np.int64))
    print(f"[init] Held-out val: {n_vp} prose + {n_vc} code seqs ({(n_vp+n_vc)*args.seq_len/1e3:.1f}K eval tokens)", flush=True)

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    arm_results: Dict[str, Dict[str, object]] = {}
    arm0_wall_sec: Optional[float] = None
    arm0_step_ms: Optional[float] = None

    for arm in args.arms:
        ckpt_file = args.ckpt_dir / f"{arm}.json"
        if ckpt_file.is_file():
            res = json.loads(ckpt_file.read_text(encoding="utf-8"))
            print(f"[{arm}] Loaded cached atomic checkpoint from {ckpt_file}", flush=True)
        else:
            res = run_arm(
                arm,
                train_u16=train_u16,
                val_prose_seqs=val_prose_seqs,
                val_code_seqs=val_code_seqs,
                rare_mask_gpu=rare_mask_gpu,
                canon_lut=canon_lut,
                device=device,
                target_tokens=args.target_tokens,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                num_loops=args.num_loops,
                grad_ckpt=args.grad_ckpt,
                rows_per_head=args.rows_per_head,
                bloom_counters=args.bloom_counters,
                trunk_lr=args.trunk_lr,
                engram_lr=args.engram_lr,
                eval_points=args.eval_points,
                iso_wall_target_sec=arm0_wall_sec,
                use_compile=(not args.no_compile),
            )
            tmp = ckpt_file.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(res, indent=2), encoding="utf-8")
            os.replace(tmp, ckpt_file)

        if arm == "arm0_baseline":
            arm0_wall_sec = float(res["train_elapsed_sec"])
            arm0_step_ms = float(res["mean_step_ms"])
        elif arm0_step_ms is not None:
            res["engram_overhead_pct"] = round(
                ((float(res["mean_step_ms"]) - arm0_step_ms) / arm0_step_ms) * 100.0, 3
            )
        arm_results[arm] = res

    # Compute formal PASS / FAIL verdicts for Gate E1a, Gate E1b, and Preliminary Gate E1
    verdicts: Dict[str, object] = {}
    if all(k in arm_results for k in ("arm0_baseline", "arm_e1a_naive", "arm_e1b_naive", "arm_e1_full")):
        r0 = arm_results["arm0_baseline"]
        r1a = arm_results["arm_e1a_naive"]
        r1b = arm_results["arm_e1b_naive"]
        rf = arm_results["arm_e1_full"]

        f_tok = rf["iso_token_final"]
        f_i4 = rf["post_int4_export"]
        f_wall = rf["iso_wall_clock"]
        a0_tok = r0["iso_token_final"]
        a1a_tok = r1a["iso_token_final"]
        a1b_tok = r1b["iso_token_final"]

        e1a_pass = float(f_tok["overall_loss"]) < float(a1a_tok["overall_loss"])
        e1b_pass = float(f_tok["overall_loss"]) < float(a1b_tok["overall_loss"])
        e1_iso_tok_pass = float(f_tok["overall_loss"]) < float(a0_tok["overall_loss"])
        e1_iso_wall_pass = float(f_wall["overall_loss"]) < float(a0_tok["overall_loss"])
        e1_i4_pass = bool(f_i4["parity_ok"]) and (float(f_i4["overall_loss"]) < float(a0_tok["overall_loss"]))
        e1_overhead_pass = float(rf.get("engram_overhead_pct", 0.0)) < 8.0

        verdicts = {
            "gate_e1a_verdict": "PASS" if e1a_pass else "FAIL",
            "gate_e1a_delta_loss_full_vs_e1a_naive": round(float(f_tok["overall_loss"]) - float(a1a_tok["overall_loss"]), 5),
            "gate_e1a_delta_rare_loss": round(float(f_tok["rare_entity_loss"]) - float(a1a_tok["rare_entity_loss"]), 5),
            "gate_e1b_verdict": "PASS" if e1b_pass else "FAIL",
            "gate_e1b_delta_loss_full_vs_e1b_naive": round(float(f_tok["overall_loss"]) - float(a1b_tok["overall_loss"]), 5),
            "gate_e1b_delta_rare_loss": round(float(f_tok["rare_entity_loss"]) - float(a1b_tok["rare_entity_loss"]), 5),
            "gate_e1_prelim_verdict": (
                "PASS" if (e1_iso_tok_pass and e1_iso_wall_pass and e1_i4_pass and e1_overhead_pass) else "FAIL"
            ),
            "gate_e1_iso_token_delta_vs_arm0": round(float(f_tok["overall_loss"]) - float(a0_tok["overall_loss"]), 5),
            "gate_e1_iso_wall_delta_vs_arm0": round(float(f_wall["overall_loss"]) - float(a0_tok["overall_loss"]), 5),
            "gate_e1_post_int4_delta_vs_arm0": round(float(f_i4["overall_loss"]) - float(a0_tok["overall_loss"]), 5),
            "gate_e1_int4_export_delta_vs_int8": round(float(f_i4["overall_loss"]) - float(f_tok["overall_loss"]), 5),
            "gate_e1_overhead_pct": rf.get("engram_overhead_pct", 0.0),
            "gate_e1_overhead_lt_8pct": e1_overhead_pass,
        }
        if "arm_e1_full_v2" in arm_results:
            rv2 = arm_results["arm_e1_full_v2"]
            v2_tok = rv2["iso_token_final"]
            v2_i4 = rv2["post_int4_export"]
            v2_wall = rv2["iso_wall_clock"]
            v2_e1a = float(v2_tok["overall_loss"]) < float(a1a_tok["overall_loss"])
            v2_e1b = float(v2_tok["overall_loss"]) < float(a1b_tok["overall_loss"])
            v2_iso_tok = float(v2_tok["overall_loss"]) < float(a0_tok["overall_loss"])
            v2_iso_wall = float(v2_wall["overall_loss"]) < float(a0_tok["overall_loss"])
            v2_i4_ok = bool(v2_i4["parity_ok"]) and (float(v2_i4["overall_loss"]) < float(a0_tok["overall_loss"]))
            v2_ovh_ok = float(rv2.get("engram_overhead_pct", 0.0)) < 8.0
            verdicts["v2_fix_comparison"] = {
                "gate_e1a_v2_verdict": "PASS" if v2_e1a else "FAIL",
                "gate_e1a_v2_delta_loss_vs_e1a_naive": round(float(v2_tok["overall_loss"]) - float(a1a_tok["overall_loss"]), 5),
                "gate_e1a_v2_delta_rare_loss": round(float(v2_tok["rare_entity_loss"]) - float(a1a_tok["rare_entity_loss"]), 5),
                "gate_e1b_v2_verdict": "PASS" if v2_e1b else "FAIL",
                "gate_e1b_v2_delta_loss_vs_e1b_naive": round(float(v2_tok["overall_loss"]) - float(a1b_tok["overall_loss"]), 5),
                "gate_e1_v2_prelim_verdict": "PASS" if (v2_iso_tok and v2_iso_wall and v2_i4_ok and v2_ovh_ok) else "FAIL",
                "gate_e1_v2_iso_token_delta_vs_arm0": round(float(v2_tok["overall_loss"]) - float(a0_tok["overall_loss"]), 5),
                "gate_e1_v2_iso_wall_delta_vs_arm0": round(float(v2_wall["overall_loss"]) - float(a0_tok["overall_loss"]), 5),
                "gate_e1_v2_post_int4_delta_vs_arm0": round(float(v2_i4["overall_loss"]) - float(a0_tok["overall_loss"]), 5),
                "gate_e1_v2_int4_export_delta_vs_int8": round(float(v2_i4["overall_loss"]) - float(v2_tok["overall_loss"]), 5),
                "gate_e1_v2_overhead_pct": rv2.get("engram_overhead_pct", 0.0),
                "gate_e1_v2_overhead_lt_8pct": v2_ovh_ok,
            }

    bundle = {
        "schema_version": 1,
        "license": "Apache-2.0",
        "device_name": torch.cuda.get_device_name(0),
        "config": {
            "target_tokens": args.target_tokens,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "num_loops": args.num_loops,
            "grad_ckpt": args.grad_ckpt,
            "rows_per_head": args.rows_per_head,
            "bloom_counters": args.bloom_counters,
            "trunk_lr": args.trunk_lr,
            "engram_lr": args.engram_lr,
        },
        "data_receipt": data_receipt,
        "arms": arm_results,
        "verdicts": verdicts,
    }
    tmp_out = args.out_json.with_suffix(".json.tmp")
    tmp_out.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    os.replace(tmp_out, args.out_json)
    print(f"[done] Saved complete Gate E1a/E1b receipts to {args.out_json}", flush=True)
    if verdicts:
        print(json.dumps(verdicts, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
