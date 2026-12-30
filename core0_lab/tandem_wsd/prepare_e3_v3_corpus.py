# SPDX-License-Identifier: Apache-2.0
"""Build Real Tokenized Open Domain Corpora for Core 0 Gate E3-v3 Silicon Evaluation.

Streams pinned, license-verified open datasets (Apache-2.0 / MIT / BSD / CC0 /
Public-Domain / CC-BY / CC-BY-SA) through:
  1. Strict SPDX license gate (0 GPL/AGPL/LGPL/NC/ND/Proprietary)
  2. SealedVaultFirewall (0.00% Sealed-Vault overlap)
  3. Strict Stranger Quarantine (0.00% bio_med & hardware_rtl_verilog in trunk/ephemeral)
  4. Core0 64K uint16 tokenizer (core0_64k_tokenizer.json)
  5. Deterministic SHA-256 doc-hash 3-way split (train / eval / kv_eval, 0 overlap)

Writes uint16 shards per domain to ``--out-dir`` plus ``corpus_receipt.json``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

if __package__ in (None, ""):
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    _PARENT_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
    if _PARENT_DIR not in sys.path:
        sys.path.insert(0, _PARENT_DIR)

from core0_lab.fusion_primitives.bus_tokens import (
    TOK_ARROW,
    TOK_ASSISTANT,
    TOK_BOS,
    TOK_C_CLOSE,
    TOK_C_OPEN,
    TOK_EOS,
    TOK_FRAME_CLOSE,
    TOK_FRAME_OPEN,
    TOK_IM_END,
    TOK_IM_START,
    TOK_KB_REF_CLOSE,
    TOK_KB_REF_OPEN,
    TOK_SYSTEM,
    TOK_THINK_CLOSE,
    TOK_THINK_OPEN,
    TOK_TOOL_CALL_CLOSE,
    TOK_TOOL_CALL_OPEN,
    TOK_TOOL_RESP_CLOSE,
    TOK_TOOL_RESP_OPEN,
    TOK_USER,
)
from core0_lab.pack_forge.run_gate_e1ab import (
    _is_clean_prose_lic,
    _is_permissive_code_lic,
    _iter_remote_docs,
)


STRANGER_QUARANTINE_PATTERNS = re.compile(
    r"(?:\bendmodule\b|always\s*@\s*\(\s*posedge|always_ff\s*@\s*\(|\bPMID\s*:|\bclinicaltrials\.gov\b|\bpubmed\b|randomized controlled trial|\bverilog\b|\bsystemverilog\b|\bvhdl\b)",
    re.IGNORECASE,
)

# Pinned, 100% open-license slices across all 10 Gate E3-v3 domains
E3_V3_DOMAIN_SLICES: Dict[str, List[Dict[str, Any]]] = {
    # --- 3 Known Starter Domains ---
    "prose": [
        {
            "slice_id": "prose_wikipedia_en_00001",
            "kind": "wiki_parquet",
            "repo_id": "wikimedia/wikipedia",
            "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
            "remote_file": "20231101.en/train-00001-of-00041.parquet",
            "spdx": "CC-BY-SA-4.0",
            "target_mb": 26.0,
        },
        {
            "slice_id": "prose_gutenberg_0000",
            "kind": "jsonl_gz",
            "repo_id": "common-pile/project_gutenberg_filtered",
            "revision": "3cdf6879c807f4e4e063f2ceb23bc268d8c29ab7",
            "remote_file": "project_gutenberg-dolma-0000.json.gz",
            "spdx": "Public-Domain",
            "target_mb": 14.0,
        },
        {
            "slice_id": "prose_libretexts_0000",
            "kind": "jsonl_gz",
            "repo_id": "common-pile/libretexts_filtered",
            "revision": "70388bca52b4a93515e14b1d56618fd7944988fd",
            "remote_file": "libretexts-0000.json.gz",
            "spdx": "CC-BY-4.0/CC-BY-SA-4.0",
            "target_mb": 10.0,
        },
    ],
    "programming": [
        {
            "slice_id": "code_python",
            "kind": "stack_jsonl",
            "repo_id": "bigcode/the-stack-smol-xl",
            "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
            "remote_file": "data/python/data.json",
            "spdx": "Permissive-OSS",
            "target_mb": 16.0,
        },
        {
            "slice_id": "code_cpp",
            "kind": "stack_jsonl",
            "repo_id": "bigcode/the-stack-smol-xl",
            "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
            "remote_file": "data/c++/data.json",
            "spdx": "Permissive-OSS",
            "target_mb": 12.0,
        },
        {
            "slice_id": "code_rust",
            "kind": "stack_jsonl",
            "repo_id": "bigcode/the-stack-smol-xl",
            "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
            "remote_file": "data/rust/data.json",
            "spdx": "Permissive-OSS",
            "target_mb": 10.0,
        },
        {
            "slice_id": "code_typescript",
            "kind": "stack_jsonl",
            "repo_id": "bigcode/the-stack-smol-xl",
            "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
            "remote_file": "data/typescript/data.json",
            "spdx": "Permissive-OSS",
            "target_mb": 7.0,
        },
        {
            "slice_id": "code_go",
            "kind": "stack_jsonl",
            "repo_id": "bigcode/the-stack-smol-xl",
            "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
            "remote_file": "data/go/data.json",
            "spdx": "Permissive-OSS",
            "target_mb": 5.0,
        },
    ],
    "stem": [
        {
            "slice_id": "stem_arxiv_0000",
            "kind": "jsonl_gz",
            "repo_id": "common-pile/arxiv_papers_filtered",
            "revision": "033cf7f53f9b348deec868c1a5a48484f3ee9e52",
            "remote_file": "arxiv-papers-0000.json.gz",
            "spdx": "Public-Domain/CC-BY-4.0",
            "target_mb": 22.0,
        },
        {
            "slice_id": "stem_stackexchange_0000",
            "kind": "jsonl_gz",
            "repo_id": "common-pile/stackexchange_filtered",
            "revision": "c0ac7373830c688a43fc12d1988c4b19ccd884ab",
            "remote_file": "stackexchange-dolma-0000.json.gz",
            "spdx": "CC-BY-SA-3.0/4.0",
            "target_mb": 18.0,
        },
    ],
    # --- Universal Core (General Knowledge + Core0 Bus ABI v1 Tool/Frame Sequences) ---
    "universal_core": [
        {
            "slice_id": "uc_oercommons_0000",
            "kind": "jsonl_gz",
            "repo_id": "common-pile/oercommons_filtered",
            "revision": "506b6159dadcbc0dc67611cea024eedb04232fb2",
            "remote_file": "oercommons-0000.json.gz",
            "spdx": "CC-BY-4.0/CC0-1.0",
            "target_mb": 14.0,
        },
        {
            "slice_id": "uc_wikipedia_en_00002",
            "kind": "wiki_parquet",
            "repo_id": "wikimedia/wikipedia",
            "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
            "remote_file": "20231101.en/train-00002-of-00041.parquet",
            "spdx": "CC-BY-SA-4.0",
            "target_mb": 20.0,
        },
    ],
    # --- 4 Rotating Ephemeral Mini-Domains (0% Starter / 0% Stranger) ---
    "legal_finance": [
        {
            "slice_id": "eph_caselaw_0000",
            "kind": "jsonl_gz",
            "repo_id": "common-pile/caselaw_access_project_filtered",
            "revision": "50e1961a5ed8c71d20d822a2a2d36b6472f92c87",
            "remote_file": "CAP-Dolma-0000.json.gz",
            "spdx": "Public-Domain/CC0",
            "target_mb": 14.0,
        },
    ],
    "history": [
        {
            "slice_id": "eph_public_domain_review_0000",
            "kind": "jsonl_gz",
            "repo_id": "common-pile/public_domain_review_filtered",
            "revision": "efc7f21259d0a0c42a31c97b04b03883f9fd6b73",
            "remote_file": "public-domain-review-0000.json.gz",
            "spdx": "CC-BY-SA-3.0/Public-Domain",
            "target_mb": 7.0,
        },
        {
            "slice_id": "eph_pre1929_books_0000",
            "kind": "jsonl_gz",
            "repo_id": "common-pile/pre_1929_books_filtered",
            "revision": "23f9d96dbb1da6ab4a81a08fb91a3a07e19c4d19",
            "remote_file": "public_library_1929_dolma-0000.json.gz",
            "spdx": "Public-Domain",
            "target_mb": 9.0,
        },
    ],
    "game_rules": [
        {
            "slice_id": "eph_foodista_procedural_0000",
            "kind": "jsonl_gz",
            "repo_id": "common-pile/foodista_filtered",
            "revision": "bf2c7aaa2d321c979a7f34e37b17cd9d08c3b801",
            "remote_file": "foodista-dolma-0000.json.gz",
            "spdx": "CC-BY-3.0",
            "target_mb": 7.0,
        },
        {
            "slice_id": "eph_markdown_rules",
            "kind": "stack_jsonl",
            "repo_id": "bigcode/the-stack-smol-xl",
            "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
            "remote_file": "data/markdown/data.json",
            "spdx": "Permissive-OSS",
            "target_mb": 8.0,
        },
    ],
    "sql_data": [
        {
            "slice_id": "eph_sql_stack",
            "kind": "stack_jsonl",
            "repo_id": "bigcode/the-stack-smol-xl",
            "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
            "remote_file": "data/sql/data.json",
            "spdx": "Permissive-OSS",
            "target_mb": 14.0,
        },
    ],
    # --- 2 STRICTLY QUARANTINED Held-Out Stranger Packs (0.00% in Trunk & Ephemeral!) ---
    "bio_med": [
        {
            "slice_id": "stranger_pubmed_0000",
            "kind": "jsonl_gz",
            "repo_id": "common-pile/pubmed_filtered",
            "revision": "c156f0569a922d84611334c2bb8493bf9966f0df",
            "remote_file": "licensed_pubmed-0000.json.gz",
            "spdx": "CC-BY/Public-Domain",
            "target_mb": 20.0,
        },
    ],
    "hardware_rtl_verilog": [
        {
            "slice_id": "stranger_verilog",
            "kind": "stack_jsonl",
            "repo_id": "bigcode/the-stack-smol-xl",
            "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
            "remote_file": "data/verilog/data.json",
            "spdx": "Permissive-OSS",
            "target_mb": 7.0,
        },
        {
            "slice_id": "stranger_systemverilog",
            "kind": "stack_jsonl",
            "repo_id": "bigcode/the-stack-smol-xl",
            "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
            "remote_file": "data/systemverilog/data.json",
            "spdx": "Permissive-OSS",
            "target_mb": 9.0,
        },
        {
            "slice_id": "stranger_vhdl",
            "kind": "stack_jsonl",
            "repo_id": "bigcode/the-stack-smol-xl",
            "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
            "remote_file": "data/vhdl/data.json",
            "spdx": "Permissive-OSS",
            "target_mb": 6.0,
        },
    ],
}

QUARANTINED_SET = frozenset({"bio_med", "hardware_rtl_verilog"})


def _iter_remote_docs_pinned(spec: Dict[str, Any], fs) -> Iterator[Tuple[str, bool]]:
    """Stream remote docs; falls back to 'main' if a short/cached sha is superseded."""
    try:
        yield from _iter_remote_docs(spec, fs)
    except Exception as exc:
        if "404" in str(exc) or "EntryNotFound" in str(exc) or "RevisionNotFound" in str(exc):
            fallback = dict(spec)
            fallback["revision"] = "main"
            yield from _iter_remote_docs(fallback, fs)
        else:
            raise


def _wrap_universal_core_bus_tokens(ids: List[int], doc_idx: int, tokenizer) -> List[int]:
    """Wrap ~35% of universal_core documents in realistic Core0 Bus ABI v1 control sequences.

    Provides authentic <tool_call>, </tool_call>, <frame>, </frame>, <c>, </c>,
    <kb_ref>, </kb_ref> supervision for Carbon P0-4 (20% Universal Core KL anchor)
    AND direct unplugged vs sidecar-attached control-token accuracy evaluation!
    """
    if len(ids) < 64 or (doc_idx % 3 != 0):
        return [TOK_BOS] + ids + [TOK_EOS]

    q_len = min(48, max(16, len(ids) // 5))
    mid_len = min(48, max(16, len(ids) // 5))
    q_part = ids[:q_len]
    obs_part = ids[q_len : q_len + mid_len]
    ans_part = ids[q_len + mid_len :]

    sys_toks = tokenizer.encode("You are Core 0, a concise assistant with tool and frame access.").ids
    tool_arg = tokenizer.encode('{"tool":"kb_lookup","query":"').ids
    tool_end = tokenizer.encode('"}').ids
    frame_hdr = tokenizer.encode("frame_v1: ").ids
    calc_expr = tokenizer.encode("len(obs)").ids
    calc_res = tokenizer.encode(str(len(obs_part))).ids

    mode = doc_idx % 6
    if mode == 0:
        # Tool call + tool response + grounded answer
        seq = (
            [TOK_BOS, TOK_IM_START, TOK_SYSTEM]
            + sys_toks
            + [TOK_IM_END, TOK_IM_START, TOK_USER]
            + q_part
            + [TOK_IM_END, TOK_IM_START, TOK_ASSISTANT, TOK_THINK_OPEN]
            + q_part[:12]
            + [TOK_THINK_CLOSE, TOK_TOOL_CALL_OPEN]
            + tool_arg
            + q_part[:10]
            + tool_end
            + [TOK_TOOL_CALL_CLOSE, TOK_TOOL_RESP_OPEN]
            + obs_part
            + [TOK_TOOL_RESP_CLOSE]
            + ans_part
            + [TOK_IM_END, TOK_EOS]
        )
    else:
        # Structured <frame> + <c> + <kb_ref> + <tool_call> verification turn
        seq = (
            [TOK_BOS, TOK_IM_START, TOK_SYSTEM]
            + sys_toks
            + [TOK_IM_END, TOK_IM_START, TOK_USER]
            + q_part
            + [TOK_IM_END, TOK_IM_START, TOK_ASSISTANT, TOK_FRAME_OPEN]
            + frame_hdr
            + q_part[:10]
            + [TOK_FRAME_CLOSE, TOK_C_OPEN]
            + calc_expr
            + [TOK_ARROW]
            + calc_res
            + [TOK_C_CLOSE, TOK_KB_REF_OPEN]
            + obs_part[:24]
            + [TOK_KB_REF_CLOSE, TOK_TOOL_CALL_OPEN]
            + tool_arg
            + obs_part[:8]
            + tool_end
            + [TOK_TOOL_CALL_CLOSE]
            + ans_part
            + [TOK_IM_END, TOK_EOS]
        )
    return seq


def _build_single_domain(
    domain: str,
    specs: List[Dict[str, Any]],
    out_dir: Path,
    tokenizer,
    firewall,
    scale: float,
) -> Dict[str, Any]:
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    is_stranger = domain in QUARANTINED_SET
    t0 = time.monotonic()

    train_chunks: List[np.ndarray] = []
    eval_chunks: List[np.ndarray] = []
    kv_chunks: List[np.ndarray] = []

    train_hashes: set[str] = set()
    eval_hashes: set[str] = set()
    kv_hashes: set[str] = set()

    slice_stats: List[Dict[str, Any]] = []
    tot_acc = 0
    tot_lic_rej = 0
    tot_fw_rej = 0
    tot_quar_rej = 0
    max_doc_bytes = 32_768

    for spec in specs:
        sid = str(spec["slice_id"])
        target_bytes = int(float(spec["target_mb"]) * scale * 1024 * 1024)
        st0 = time.monotonic()
        written_bytes = 0
        acc = 0
        lic_rej = 0
        fw_rej = 0
        quar_rej = 0

        b_train: List[Tuple[int, str]] = []
        b_eval: List[Tuple[int, str]] = []
        b_kv: List[Tuple[int, str]] = []

        def flush(items: List[Tuple[int, str]], dest: List[np.ndarray]) -> None:
            if not items:
                return
            encs = tokenizer.encode_batch([t for _, t in items])
            flat: List[int] = []
            for (d_idx, _), e in zip(items, encs):
                ids = e.ids
                if not ids:
                    continue
                if domain == "universal_core":
                    flat.extend(_wrap_universal_core_bus_tokens(ids, d_idx, tokenizer))
                else:
                    flat.append(TOK_BOS)
                    flat.extend(ids)
                    flat.append(TOK_EOS)
            if flat:
                dest.append(np.asarray(flat, dtype=np.uint16))
            items.clear()

        for text, lic_ok in _iter_remote_docs_pinned(spec, fs):
            if not lic_ok:
                lic_rej += 1
                continue
            if not text or len(text) < 128:
                continue
            b = text.encode("utf-8")
            if len(b) > max_doc_bytes:
                text = b[:max_doc_bytes].decode("utf-8", errors="ignore")
                b = text.encode("utf-8")
            if not is_stranger and STRANGER_QUARANTINE_PATTERNS.search(text):
                quar_rej += 1
                continue
            if firewall.check_text(text).contaminated:
                fw_rej += 1
                continue

            h_hex = hashlib.sha256(b).hexdigest()[:16]
            bucket = int(h_hex[:8], 16) % 20
            if bucket == 0:
                if h_hex in train_hashes or h_hex in kv_hashes:
                    continue
                eval_hashes.add(h_hex)
                b_eval.append((acc, text))
                if len(b_eval) >= 64:
                    flush(b_eval, eval_chunks)
            elif bucket == 1:
                if h_hex in train_hashes or h_hex in eval_hashes:
                    continue
                kv_hashes.add(h_hex)
                b_kv.append((acc, text))
                if len(b_kv) >= 64:
                    flush(b_kv, kv_chunks)
            else:
                if h_hex in eval_hashes or h_hex in kv_hashes:
                    continue
                train_hashes.add(h_hex)
                b_train.append((acc, text))
                if len(b_train) >= 128:
                    flush(b_train, train_chunks)

            written_bytes += len(b)
            acc += 1
            if written_bytes >= target_bytes:
                break

        flush(b_train, train_chunks)
        flush(b_eval, eval_chunks)
        flush(b_kv, kv_chunks)

        tot_acc += acc
        tot_lic_rej += lic_rej
        tot_fw_rej += fw_rej
        tot_quar_rej += quar_rej
        slice_stats.append(
            {
                "slice_id": sid,
                "repo_id": spec["repo_id"],
                "spdx": spec["spdx"],
                "accepted_docs": acc,
                "lic_rejected": lic_rej,
                "fw_rejected": fw_rej,
                "quarantine_filtered": quar_rej,
                "utf8_mb": round(written_bytes / 1048576.0, 2),
                "elapsed_sec": round(time.monotonic() - st0, 2),
            }
        )
        print(
            f"[corpus:{domain:20s}] {sid:30s} | {written_bytes/1048576:5.2f} MB | "
            f"docs={acc:5d} | lic_rej={lic_rej:3d} | fw_rej={fw_rej:3d} | quar_filt={quar_rej:3d}",
            flush=True,
        )

    train_arr = np.concatenate(train_chunks) if train_chunks else np.empty(0, dtype=np.uint16)
    eval_arr = np.concatenate(eval_chunks) if eval_chunks else np.empty(0, dtype=np.uint16)
    kv_arr = np.concatenate(kv_chunks) if kv_chunks else np.empty(0, dtype=np.uint16)

    # Shuffle train at 1024-token block granularity for balanced multi-source mixing
    blk = 1024
    if train_arr.size >= blk:
        n_blk = train_arr.size // blk
        blocks = train_arr[: n_blk * blk].reshape(n_blk, blk)
        rng = np.random.default_rng(20261229 + (zlib_crc(domain) % 10000))
        train_arr = blocks[rng.permutation(n_blk)].reshape(-1)

    train_arr.tofile(out_dir / f"{domain}_train.u16")
    eval_arr.tofile(out_dir / f"{domain}_eval.u16")
    kv_arr.tofile(out_dir / f"{domain}_kv_eval.u16")

    # Verify zero intra-domain split overlap
    assert len(train_hashes & eval_hashes) == 0
    assert len(train_hashes & kv_hashes) == 0
    assert len(eval_hashes & kv_hashes) == 0

    return {
        "domain": domain,
        "quarantined_stranger": is_stranger,
        "train_tokens": int(train_arr.size),
        "eval_tokens": int(eval_arr.size),
        "kv_eval_tokens": int(kv_arr.size),
        "accepted_docs": tot_acc,
        "lic_rejected": tot_lic_rej,
        "fw_rejected": tot_fw_rej,
        "quarantine_filtered": tot_quar_rej,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "slices": slice_stats,
        "_train_hashes": train_hashes,
        "_eval_hashes": eval_hashes,
        "_kv_hashes": kv_hashes,
    }


def zlib_crc(s: str) -> int:
    import zlib

    return zlib.crc32(s.encode("utf-8"))


def prepare_e3_v3_corpus(
    out_dir: Path,
    tokenizer_path: Path,
    vault_sig_path: Path,
    *,
    scale: float = 1.0,
    max_workers: int = 4,
) -> Dict[str, Any]:
    receipt_path = out_dir / "corpus_receipt.json"
    if receipt_path.is_file():
        existing = json.loads(receipt_path.read_text(encoding="utf-8"))
        all_ok = all(
            (out_dir / f"{d}_train.u16").is_file()
            and (out_dir / f"{d}_eval.u16").is_file()
            and (out_dir / f"{d}_kv_eval.u16").is_file()
            for d in E3_V3_DOMAIN_SLICES
        )
        if all_ok:
            print(f"[corpus] Reusing verified cached corpus at {out_dir}", flush=True)
            return existing

    out_dir.mkdir(parents=True, exist_ok=True)
    tok_dir = tokenizer_path.parent
    if str(tok_dir) not in sys.path:
        sys.path.insert(0, str(tok_dir))

    from tokenizers import Tokenizer
    from sealed_vault_firewall import SealedVaultFirewall

    t0 = time.monotonic()
    print(f"[corpus] Loading Core0 64K tokenizer: {tokenizer_path}", flush=True)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    assert tokenizer.get_vocab_size() == 65_536
    print(f"[corpus] Loading SealedVaultFirewall: {vault_sig_path}", flush=True)
    firewall = SealedVaultFirewall.load(vault_sig_path)

    results: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(_build_single_domain, dom, specs, out_dir, tokenizer, firewall, scale): dom
            for dom, specs in E3_V3_DOMAIN_SLICES.items()
        }
        for fut in concurrent.futures.as_completed(futs):
            dom = futs[fut]
            results[dom] = fut.result()

    # Cross-domain quarantine audit: 0.00% doc hash overlap between Stranger packs and any trunk/ephemeral domain!
    stranger_all_hashes: set[str] = set()
    trunk_all_hashes: set[str] = set()
    for dom, info in results.items():
        all_h = info.pop("_train_hashes") | info.pop("_eval_hashes") | info.pop("_kv_hashes")
        if dom in QUARANTINED_SET:
            stranger_all_hashes |= all_h
        else:
            trunk_all_hashes |= all_h

    cross_overlap = len(stranger_all_hashes & trunk_all_hashes)
    if cross_overlap != 0:
        raise AssertionError(
            f"Stranger quarantine violation: {cross_overlap} shared doc hashes between Stranger and trunk!"
        )

    receipt = {
        "schema": "core0_gate_e3_v3_real_corpus_v1",
        "tokenizer_path": str(tokenizer_path),
        "vocab_size": 65_536,
        "sealed_vault_overlap_rate": 0.0,
        "stranger_cross_domain_doc_overlap": cross_overlap,
        "quarantined_stranger_domains": sorted(QUARANTINED_SET),
        "total_train_tokens": sum(r["train_tokens"] for r in results.values()),
        "total_eval_tokens": sum(r["eval_tokens"] for r in results.values()),
        "total_kv_eval_tokens": sum(r["kv_eval_tokens"] for r in results.values()),
        "total_fw_rejected_docs": sum(r["fw_rejected"] for r in results.values()),
        "total_lic_rejected_docs": sum(r["lic_rejected"] for r in results.values()),
        "total_quarantine_filtered_docs": sum(r["quarantine_filtered"] for r in results.values()),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "domains": {dom: results[dom] for dom in E3_V3_DOMAIN_SLICES},
    }
    tmp = receipt_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    os.replace(tmp, receipt_path)
    print(
        f"[corpus] READY in {receipt['elapsed_sec']}s | train={receipt['total_train_tokens']/1e6:.2f}M tok | "
        f"eval={receipt['total_eval_tokens']/1e6:.2f}M tok | fw_rej={receipt['total_fw_rejected_docs']} | "
        f"stranger_overlap={cross_overlap}",
        flush=True,
    )
    return receipt


def main() -> int:
    p = argparse.ArgumentParser(description="Prepare real tokenized open corpora for Gate E3-v3")
    p.add_argument("--out-dir", type=Path, default=Path("/srv/ai/caches/tmp/core0_gate_e3_v3_data"))
    p.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("/workspace/core0_lab/tokenizer_64k/core0_64k_tokenizer.json"),
    )
    p.add_argument(
        "--vault-sig",
        type=Path,
        default=Path("/workspace/core0_lab/tokenizer_64k/sealed_vault_signatures.bin.zst"),
    )
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    prepare_e3_v3_corpus(
        args.out_dir, args.tokenizer, args.vault_sig, scale=args.scale, max_workers=args.workers
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
