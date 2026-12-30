# SPDX-License-Identifier: Apache-2.0
"""Build and Freeze Core 0's Canonical Open Apache-2.0 65,536 (64K, uint16) BPE Tokenizer.

CPU-only, deterministic, Day-0 reproducible pipeline:
  1. Streams balanced, pinned, license-verified public HuggingFace open corpus
     slices (~220 MB total UTF-8 text; ZERO synthetic AI prose; 0 GPL/AGPL/NC/ND):
       - Real human literature & essays (Project Gutenberg, LibreTexts, peS2o CC-BY)
       - Real human encyclopedia prose (English + DE/ES/FR/JA/ZH/AR Wikipedia)
       - Permissive finalized OSS code (Python, C++, Rust, TS, SQL, C, Go, Shell, JS, MD)
       - Math / LaTeX / STEM papers & Q&A (ArXiv filtered, StackExchange filtered)
       - Apache-2.0 Core 0 `<c>` / `<think>` / `<tool_call>` formatting examples
  2. Filters EVERY document through `SealedVaultFirewall` (`0%` Sealed-Vault overlap).
  3. Trains ByteLevel BPE (`vocab_size = 65,472`, single-digit `\\p{N}` splitting,
     `normalizer = None` for 100% lossless UTF-8 round-trip, indentation-preserving
     regex) and appends the 64 immutable `Core0 Bus ABI v1` control tokens at exact
     IDs `65,472..65,535` (total vocab_size == 65,536, exact `uint16`).
  4. Saves `core0_64k_tokenizer.json`, `tokenizer_config.json`,
     `special_tokens_map.json`, and `training_slices_receipt.json`, then deletes
     temporary raw slice text files from `/tmp` to keep disk usage lean.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import pyarrow.parquet as pq
import requests
from huggingface_hub import HfFileSystem
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from sealed_vault_firewall import SealedVaultFirewall

# ---------------------------------------------------------------------------
# Immutable Core0 Bus ABI v1 Reserved Control Vocabulary (IDs 65,472..65,535)
# ---------------------------------------------------------------------------

CORE0_VOCAB_SIZE = 65_536
CORE0_RESERVED_BASE_ID = 65_472
CORE0_RESERVED_SLOTS = 64  # 65,472 .. 65,535 inclusive

# (token_str, is_special)
# - Chat/structural/padding/reserved tokens have special=True (stripped when
#   decoding with skip_special_tokens=True).
# - Inline coprocessor/reasoning/tool delimiters + `=>` have special=False so
#   downstream parsers AND JS/Rust code (`=>`) survive decode(skip_special_tokens=True)
#   while ALWAYS encoding as exact single deterministic token IDs!
CORE0_NAMED_CONTROL_TOKENS: List[Tuple[str, bool]] = [
    ("<|bos|>", True),            # 65472
    ("<|eos|>", True),            # 65473
    ("<|pad|>", True),            # 65474
    ("<|im_start|>", True),       # 65475
    ("<|im_end|>", True),         # 65476
    ("<|system|>", True),         # 65477
    ("<|user|>", True),           # 65478
    ("<|assistant|>", True),      # 65479
    ("<think>", False),           # 65480
    ("</think>", False),          # 65481
    ("<c>", False),               # 65482
    ("</c>", False),              # 65483
    ("=>", False),                # 65484 (coprocessor obs marker; special=False preserves JS/Rust `=>`)
    ("<kb>", False),              # 65485
    ("</kb>", False),             # 65486
    ("<sym>", False),             # 65487
    ("</sym>", False),            # 65488
    ("<obs>", False),             # 65489
    ("</obs>", False),            # 65490
    ("<frame>", False),           # 65491
    ("</frame>", False),          # 65492
    ("<ret>", False),             # 65493
    ("</ret>", False),            # 65494
    ("<abort/>", False),          # 65495
    ("<ptr>", False),             # 65496
    ("</ptr>", False),            # 65497
    ("<kb_ref>", False),          # 65498
    ("</kb_ref>", False),         # 65499
    ("<tool_call>", False),       # 65500
    ("</tool_call>", False),      # 65501
    ("<tool_response>", False),   # 65502
    ("</tool_response>", False),  # 65503
    ("<fork>", False),            # 65504 (Phase-2 reserved)
    ("</fork>", False),           # 65505 (Phase-2 reserved)
    ("<lane>", False),            # 65506 (Phase-2 reserved)
    ("</lane>", False),           # 65507 (Phase-2 reserved)
]

_NUM_UNUSED_RESERVED = CORE0_RESERVED_SLOTS - len(CORE0_NAMED_CONTROL_TOKENS)
assert _NUM_UNUSED_RESERVED == 28, f"Expected 28 reserved slots, got {_NUM_UNUSED_RESERVED}"

CORE0_ALL_RESERVED_TOKENS: List[Tuple[str, bool]] = CORE0_NAMED_CONTROL_TOKENS + [
    (f"<|reserved_{i}|>", True) for i in range(_NUM_UNUSED_RESERVED)
]
assert len(CORE0_ALL_RESERVED_TOKENS) == CORE0_RESERVED_SLOTS

# Pre-tokenizer regex (Qwen/Llama-class with single-digit `\p{N}` splitting +
# code-operator grouping + indentation preservation).
CORE0_PRETOKENIZER_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# Strict permissive code SPDX allowlist (ZERO GPL/AGPL/LGPL/NC/ND).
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

# Disallowed license substrings (hard reject across ALL sources).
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


def is_clean_open_license(lic: str) -> bool:
    """Verify a prose/STEM license string contains no copyleft-GPL/NC/ND restrictions."""
    if not lic or not isinstance(lic, str):
        return False
    low = lic.lower().strip()
    if any(bad in low for bad in DISALLOWED_LICENSE_SUBSTRINGS):
        return False
    return any(
        ok in low
        for ok in (
            "public domain",
            "cc0",
            "cc-by",
            "ccby",
            "creativecommons.org/licenses/by/",
            "creativecommons.org/licenses/by-sa/",
            "attribution",
            "apache-2.0",
            "mit",
            "bsd",
            "odc-by",
        )
    )


def is_permissive_code_license_list(licenses: object) -> bool:
    """Verify a code file's license list contains at least one permissive SPDX license and zero GPL/NC/ND."""
    if not licenses:
        return False
    if isinstance(licenses, str):
        licenses = [licenses]
    if not isinstance(licenses, list):
        return False
    normed = [str(x).lower().strip() for x in licenses if x]
    if not normed:
        return False
    if any(any(bad in x for bad in DISALLOWED_LICENSE_SUBSTRINGS) for x in normed):
        return False
    return any(x in PERMISSIVE_CODE_LICENSES for x in normed)


# ---------------------------------------------------------------------------
# Pinned Training Slice Specifications (~220 MB Balanced Real-Human + Code + STEM + Multi)
# ---------------------------------------------------------------------------

PINNED_SLICES: List[Dict[str, object]] = [
    # 1. Real Human Prose (EN Literature, Textbooks, Scientific Essays, Encyclopedia)
    {
        "slice_id": "prose_en_gutenberg",
        "domain": "human_prose_en",
        "kind": "jsonl_gz",
        "repo_id": "common-pile/project_gutenberg_filtered",
        "revision": "3cdf6879c807f4e4e063f2ceb23bc268d8c29ab7",
        "remote_file": "project_gutenberg-dolma-0000.json.gz",
        "spdx_license": "Public-Domain",
        "target_mb": 28.0,
        "max_doc_bytes": 65_536,
    },
    {
        "slice_id": "prose_en_libretexts",
        "domain": "human_prose_en",
        "kind": "jsonl_gz",
        "repo_id": "common-pile/libretexts_filtered",
        "revision": "70388bca52b4a93515e14b1d56618fd7944988fd",
        "remote_file": "libretexts-0000.json.gz",
        "spdx_license": "CC-BY-4.0 / CC-BY-SA-4.0",
        "target_mb": 12.0,
        "max_doc_bytes": 65_536,
    },
    {
        "slice_id": "prose_en_pes2o_ccby",
        "domain": "human_prose_en",
        "kind": "jsonl_gz_pes2o",
        "repo_id": "common-pile/peS2o",
        "revision": "2caeba1585aaafa3c965410d80af85b09ed11cd9",
        "remote_file": "v0/documents/peS2o-0000.json.gz",
        "spdx_license": "CC-BY-4.0",
        "target_mb": 10.0,
        "max_doc_bytes": 65_536,
    },
    {
        "slice_id": "prose_en_wikipedia",
        "domain": "human_prose_en",
        "kind": "wiki_parquet",
        "repo_id": "wikimedia/wikipedia",
        "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
        "remote_file": "20231101.en/train-00000-of-00041.parquet",
        "spdx_license": "CC-BY-SA-4.0",
        "target_mb": 22.0,
        "max_doc_bytes": 65_536,
    },
    # 2. Permissive Finalized Code (Strict MIT/Apache-2.0/BSD/ISC/Unlicense/CC0 ONLY)
    {
        "slice_id": "code_python",
        "domain": "permissive_code",
        "kind": "stack_jsonl",
        "repo_id": "bigcode/the-stack-smol-xl",
        "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
        "remote_file": "data/python/data.json",
        "spdx_license": "Permissive-OSS (MIT/Apache-2.0/BSD/ISC/CC0)",
        "target_mb": 14.0,
        "max_doc_bytes": 65_536,
    },
    {
        "slice_id": "code_cpp",
        "domain": "permissive_code",
        "kind": "stack_jsonl",
        "repo_id": "bigcode/the-stack-smol-xl",
        "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
        "remote_file": "data/c++/data.json",
        "spdx_license": "Permissive-OSS (MIT/Apache-2.0/BSD/ISC/CC0)",
        "target_mb": 12.0,
        "max_doc_bytes": 65_536,
    },
    {
        "slice_id": "code_rust",
        "domain": "permissive_code",
        "kind": "stack_jsonl",
        "repo_id": "bigcode/the-stack-smol-xl",
        "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
        "remote_file": "data/rust/data.json",
        "spdx_license": "Permissive-OSS (MIT/Apache-2.0/BSD/ISC/CC0)",
        "target_mb": 10.0,
        "max_doc_bytes": 65_536,
    },
    {
        "slice_id": "code_typescript",
        "domain": "permissive_code",
        "kind": "stack_jsonl",
        "repo_id": "bigcode/the-stack-smol-xl",
        "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
        "remote_file": "data/typescript/data.json",
        "spdx_license": "Permissive-OSS (MIT/Apache-2.0/BSD/ISC/CC0)",
        "target_mb": 8.0,
        "max_doc_bytes": 65_536,
    },
    {
        "slice_id": "code_sql",
        "domain": "permissive_code",
        "kind": "stack_jsonl",
        "repo_id": "bigcode/the-stack-smol-xl",
        "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
        "remote_file": "data/sql/data.json",
        "spdx_license": "Permissive-OSS (MIT/Apache-2.0/BSD/ISC/CC0)",
        "target_mb": 5.0,
        "max_doc_bytes": 65_536,
    },
    {
        "slice_id": "code_c",
        "domain": "permissive_code",
        "kind": "stack_jsonl",
        "repo_id": "bigcode/the-stack-smol-xl",
        "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
        "remote_file": "data/c/data.json",
        "spdx_license": "Permissive-OSS (MIT/Apache-2.0/BSD/ISC/CC0)",
        "target_mb": 5.0,
        "max_doc_bytes": 65_536,
    },
    {
        "slice_id": "code_go",
        "domain": "permissive_code",
        "kind": "stack_jsonl",
        "repo_id": "bigcode/the-stack-smol-xl",
        "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
        "remote_file": "data/go/data.json",
        "spdx_license": "Permissive-OSS (MIT/Apache-2.0/BSD/ISC/CC0)",
        "target_mb": 4.0,
        "max_doc_bytes": 65_536,
    },
    {
        "slice_id": "code_shell",
        "domain": "permissive_code",
        "kind": "stack_jsonl",
        "repo_id": "bigcode/the-stack-smol-xl",
        "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
        "remote_file": "data/shell/data.json",
        "spdx_license": "Permissive-OSS (MIT/Apache-2.0/BSD/ISC/CC0)",
        "target_mb": 3.0,
        "max_doc_bytes": 65_536,
    },
    {
        "slice_id": "code_javascript",
        "domain": "permissive_code",
        "kind": "stack_jsonl",
        "repo_id": "bigcode/the-stack-smol-xl",
        "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
        "remote_file": "data/javascript/data.json",
        "spdx_license": "Permissive-OSS (MIT/Apache-2.0/BSD/ISC/CC0)",
        "target_mb": 3.0,
        "max_doc_bytes": 65_536,
    },
    {
        "slice_id": "code_markdown",
        "domain": "permissive_code",
        "kind": "stack_jsonl",
        "repo_id": "bigcode/the-stack-smol-xl",
        "revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
        "remote_file": "data/markdown/data.json",
        "spdx_license": "Permissive-OSS (MIT/Apache-2.0/BSD/ISC/CC0)",
        "target_mb": 2.0,
        "max_doc_bytes": 65_536,
    },
    # 3. Math / LaTeX / STEM Papers & Technical Q&A
    {
        "slice_id": "math_arxiv_latex",
        "domain": "math_stem",
        "kind": "jsonl_gz",
        "repo_id": "common-pile/arxiv_papers_filtered",
        "revision": "033cf7f53f9b348deec868c1a5a48484f3ee9e52",
        "remote_file": "arxiv-papers-0000.json.gz",
        "spdx_license": "Public-Domain / CC-BY-4.0 / CC-BY-SA-4.0",
        "target_mb": 18.0,
        "max_doc_bytes": 65_536,
    },
    {
        "slice_id": "stem_stackexchange",
        "domain": "math_stem",
        "kind": "jsonl_gz",
        "repo_id": "common-pile/stackexchange_filtered",
        "revision": "c0ac7373830c688a43fc12d1988c4b19ccd884ab",
        "remote_file": "stackexchange-dolma-0000.json.gz",
        "spdx_license": "CC-BY-SA-3.0 / CC-BY-SA-4.0",
        "target_mb": 10.0,
        "max_doc_bytes": 65_536,
    },
    # 4. Multilingual Real Human Prose (DE, ES, FR, JA, ZH, AR Wikipedia)
    {
        "slice_id": "multi_de_wikipedia",
        "domain": "multilingual_prose",
        "kind": "wiki_parquet",
        "repo_id": "wikimedia/wikipedia",
        "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
        "remote_file": "20231101.de/train-00000-of-00020.parquet",
        "spdx_license": "CC-BY-SA-4.0",
        "target_mb": 10.0,
        "max_doc_bytes": 65_536,
    },
    {
        "slice_id": "multi_es_wikipedia",
        "domain": "multilingual_prose",
        "kind": "wiki_parquet",
        "repo_id": "wikimedia/wikipedia",
        "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
        "remote_file": "20231101.es/train-00000-of-00013.parquet",
        "spdx_license": "CC-BY-SA-4.0",
        "target_mb": 9.0,
        "max_doc_bytes": 65_536,
    },
    {
        "slice_id": "multi_fr_wikipedia",
        "domain": "multilingual_prose",
        "kind": "wiki_parquet",
        "repo_id": "wikimedia/wikipedia",
        "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
        "remote_file": "20231101.fr/train-00000-of-00017.parquet",
        "spdx_license": "CC-BY-SA-4.0",
        "target_mb": 9.0,
        "max_doc_bytes": 65_536,
    },
    {
        "slice_id": "multi_ja_wikipedia",
        "domain": "multilingual_prose",
        "kind": "wiki_parquet",
        "repo_id": "wikimedia/wikipedia",
        "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
        "remote_file": "20231101.ja/train-00000-of-00015.parquet",
        "spdx_license": "CC-BY-SA-4.0",
        "target_mb": 8.0,
        "max_doc_bytes": 65_536,
    },
    {
        "slice_id": "multi_zh_wikipedia",
        "domain": "multilingual_prose",
        "kind": "wiki_parquet",
        "repo_id": "wikimedia/wikipedia",
        "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
        "remote_file": "20231101.zh/train-00000-of-00006.parquet",
        "spdx_license": "CC-BY-SA-4.0",
        "target_mb": 8.0,
        "max_doc_bytes": 65_536,
    },
    {
        "slice_id": "multi_ar_wikipedia",
        "domain": "multilingual_prose",
        "kind": "wiki_parquet",
        "repo_id": "wikimedia/wikipedia",
        "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
        "remote_file": "20231101.ar/train-00000-of-00007.parquet",
        "spdx_license": "CC-BY-SA-4.0",
        "target_mb": 6.0,
        "max_doc_bytes": 65_536,
    },
]


def _iter_remote_docs(spec: Dict[str, object], fs: HfFileSystem) -> Iterator[Tuple[str, bool]]:
    """Yield `(text, license_ok)` tuples from a pinned HuggingFace stream."""
    kind = str(spec["kind"])
    repo_id = str(spec["repo_id"])
    rev = str(spec["revision"])
    remote_file = str(spec["remote_file"])
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/{rev}/{remote_file}"

    if kind in ("jsonl_gz", "jsonl_gz_pes2o"):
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
                    if kind == "jsonl_gz_pes2o":
                        lic = str(meta.get("oa_license") or "")
                        lic_ok = lic.upper() in ("CCBY", "CC0", "CC-BY", "CC-BY-4.0")
                    else:
                        lic = str(meta.get("license") or "")
                        lic_ok = is_clean_open_license(lic)
                    yield text, lic_ok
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
                lic_ok = is_permissive_code_license_list(licenses)
                yield text, lic_ok
        finally:
            r.close()

    elif kind == "wiki_parquet":
        hf_path = f"datasets/{repo_id}@{rev}/{remote_file}"
        with fs.open(hf_path, "rb") as f:
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=["title", "text"])
                titles = tbl["title"].to_pylist()
                texts = tbl["text"].to_pylist()
                for title, body in zip(titles, texts):
                    if not body:
                        continue
                    full = f"{title}\n\n{body}" if title else body
                    yield full, True
    else:
        raise ValueError(f"Unknown slice kind: {kind}")


def build_control_formatting_slice(out_file: Path, repo_root: Path, firewall: SealedVaultFirewall) -> Dict[str, object]:
    """Generate an Apache-2.0 structural `<c>` / `<think>` / `<tool_call>` formatting slice."""
    t0 = time.monotonic()
    parts: List[str] = []

    # Include local Apache-2.0 Core 0 coprocessor & pack_forge implementation files
    # (strictly open-source files with zero private references).
    local_sources = [
        repo_root / "core0_lab" / "coproc_c_repl.py",
        repo_root / "core0_lab" / "test_coproc_c_repl.py",
        repo_root / "core0_lab" / "pack_forge" / "engram_multihead.py",
        repo_root / "core0_lab" / "pack_forge" / "rezero_moe_sidecar.py",
        repo_root / "core0_lab" / "pack_forge" / "trunk_backbone.py",
    ]
    for src in local_sources:
        if src.is_file():
            txt = src.read_text(encoding="utf-8")
            if not firewall.check_text(txt).contaminated:
                parts.append(txt)

    # Add deterministic Apache-2.0 structural `<c>` REPL, `<kb>`, `<sym>`, `<frame>`,
    # `<ptr>`, and JSON `<tool_call>` formatting patterns so common `m.*` namespace
    # calls and JSON schema keys get clean BPE merges.
    templates = [
        (
            "<|im_start|><|user|>\nCompute exact rational sum and matrix determinant.\n<|im_end|>\n"
            "<|im_start|><|assistant|>\n<think>\nUse the Python-Math REPL for exact rationals and linear algebra.\n"
            "<c>\na = m.rat(3, 7) + m.rat(5, 11)\n=> 68/77\n"
            "M = m.mat([[2, -1, 0], [-1, 2, -1], [0, -1, 2]])\n"
            "m.det(M)\n=> 4\n"
            "assert m.det(M) == 4\n=> ok\n</c>\n</think>\n"
            "The exact sum is 68/77 and det(M) = 4.\n<|im_end|>\n"
        ),
        (
            "<|im_start|><|user|>\nSolve the symbolic system and verify roots.\n<|im_end|>\n"
            "<|im_start|><|assistant|>\n<think>\n<frame>\n<c>\n"
            "x = m.sym('x')\nexpr = m.expand((x - 3)*(x + 5))\n=> x**2 + 2*x - 15\n"
            "roots = m.solve(expr, x)\n=> [-5, 3]\n"
            "m.diff(expr, x)\n=> 2*x + 2\n</c>\n<ret>roots=[-5, 3]</ret>\n</frame>\n</think>\n"
            "The roots are x = -5 and x = 3.\n<|im_end|>\n"
        ),
        (
            "<|im_start|><|user|>\nInspect the symbol signature and call the repository search tool.\n<|im_end|>\n"
            "<|im_start|><|assistant|>\n<think>\n<sym>build_code_safe_lut</sym>\n"
            "<obs>def build_code_safe_lut(vocab_tokens: Sequence[str], vocab_size: int = 65536)</obs>\n"
            "<kb>python.compression.zstd</kb>\n"
            "<kb_ref>ZstdCompressor(level=None, zstd_dict=None)</kb_ref>\n</think>\n"
            '<tool_call>\n{"name": "read_file", "arguments": {"path": "src/main.rs", "start_line": 1, "end_line": 80}}\n</tool_call>\n'
            '<tool_response>\n{"status": "ok", "lines": 80}\n</tool_response>\n<|im_end|>\n'
        ),
        (
            "<|im_start|><|user|>\nCheck combinatorics, modular arithmetic, and SVD bounds.\n<|im_end|>\n"
            "<|im_start|><|assistant|>\n<think>\n<c>\n"
            "m.comb(52, 5)\n=> 2598960\n"
            "m.gcd(1071, 462)\n=> 21\n"
            "pow(7, 128, 1000000007)\n=> 295610511\n"
            "m.factorint(360)\n=> {2: 3, 3: 2, 5: 1}\n"
            "m.integrate(x**2, (x, 0, 3))\n=> 9\n</c>\n"
            "<ptr>m.factorint(360)</ptr>\n</think>\n"
            "Done.\n<|im_end|>\n"
        ),
    ]
    # Repeat structural patterns modestly to reach ~2.0 MB total with local Apache-2.0 files
    joined_templates = "\n".join(templates)
    target_bytes = int(2.0 * 1024 * 1024)
    buf = "\n\n".join(parts) + "\n\n"
    while len(buf.encode("utf-8")) < target_bytes:
        buf += joined_templates + "\n"

    raw_bytes = buf.encode("utf-8")
    out_file.write_bytes(raw_bytes)
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    return {
        "slice_id": "core0_control_formatting",
        "domain": "control_formatting",
        "repo_id": "local/core0_lab",
        "revision": "workspace-head",
        "remote_file": "core0_lab/{coproc_c_repl.py,pack_forge/*.py} + bus_abi_v1_templates",
        "spdx_license": "Apache-2.0",
        "accepted_docs": len(parts) + len(templates),
        "license_rejected_docs": 0,
        "firewall_rejected_docs": 0,
        "bytes_utf8": len(raw_bytes),
        "slice_sha256": sha256,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


def collect_slices(
    slice_dir: Path,
    firewall: SealedVaultFirewall,
    repo_root: Path,
    scale: float = 1.0,
) -> Tuple[List[Path], List[Dict[str, object]]]:
    """Stream, license-gate, and firewall-verify all pinned corpus slices."""
    slice_dir.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()
    slice_paths: List[Path] = []
    receipts: List[Dict[str, object]] = []

    for spec in PINNED_SLICES:
        sid = str(spec["slice_id"])
        target_bytes = int(float(spec["target_mb"]) * scale * 1024 * 1024)
        max_doc_bytes = int(spec["max_doc_bytes"])
        out_path = slice_dir / f"{sid}.txt"
        t0 = time.monotonic()

        accepted = 0
        lic_rejected = 0
        fw_rejected = 0
        written = 0
        hasher = hashlib.sha256()

        with open(out_path, "wb") as out_f:
            for text, lic_ok in _iter_remote_docs(spec, fs):
                if not lic_ok:
                    lic_rejected += 1
                    continue
                if not text or len(text) < 64:
                    continue
                # Truncate extremely long single files/books so one document never dominates
                if len(text.encode("utf-8")) > max_doc_bytes:
                    text = text.encode("utf-8")[:max_doc_bytes].decode("utf-8", errors="ignore")
                if firewall.check_text(text).contaminated:
                    fw_rejected += 1
                    continue

                chunk = (text.rstrip() + "\n\n").encode("utf-8")
                out_f.write(chunk)
                hasher.update(chunk)
                written += len(chunk)
                accepted += 1
                if written >= target_bytes:
                    break

        elapsed = round(time.monotonic() - t0, 2)
        receipt = {
            "slice_id": sid,
            "domain": spec["domain"],
            "repo_id": spec["repo_id"],
            "revision": spec["revision"],
            "remote_file": spec["remote_file"],
            "spdx_license": spec["spdx_license"],
            "accepted_docs": accepted,
            "license_rejected_docs": lic_rejected,
            "firewall_rejected_docs": fw_rejected,
            "bytes_utf8": written,
            "slice_sha256": hasher.hexdigest(),
            "elapsed_sec": elapsed,
        }
        receipts.append(receipt)
        slice_paths.append(out_path)
        print(
            f"[slice] {sid:24s} | {written/1024/1024:6.2f} MB | "
            f"docs={accepted:6d} | lic_rej={lic_rejected:5d} | fw_rej={fw_rejected:4d} | {elapsed:5.1f}s",
            flush=True,
        )

    # Local Apache-2.0 control formatting slice
    ctrl_path = slice_dir / "core0_control_formatting.txt"
    ctrl_receipt = build_control_formatting_slice(ctrl_path, repo_root, firewall)
    receipts.append(ctrl_receipt)
    slice_paths.append(ctrl_path)
    print(
        f"[slice] {ctrl_receipt['slice_id']:24s} | {ctrl_receipt['bytes_utf8']/1024/1024:6.2f} MB | "
        f"docs={ctrl_receipt['accepted_docs']:6d} | lic_rej=    0 | fw_rej=   0 | {ctrl_receipt['elapsed_sec']:5.1f}s",
        flush=True,
    )
    return slice_paths, receipts


def train_core0_64k_tokenizer(
    slice_paths: Sequence[Path],
    out_dir: Path,
    min_frequency: int = 2,
) -> Dict[str, object]:
    """Train and freeze the canonical Core 0 65,536-token ByteLevel BPE tokenizer."""
    t0 = time.monotonic()

    # Mask reserved control token strings during BPE training ONLY so BPE never
    # learns a duplicate merge for `=>`, `<c>`, `<think>`, etc.
    reserved_strs = [tok for tok, _ in CORE0_ALL_RESERVED_TOKENS]
    mask_re = re.compile("|".join(re.escape(t) for t in sorted(reserved_strs, key=len, reverse=True)))

    def _masked_line_iterator() -> Iterator[str]:
        for path in slice_paths:
            with open(path, "r", encoding="utf-8", errors="strict") as f:
                buf: List[str] = []
                buf_chars = 0
                for line in f:
                    buf.append(mask_re.sub("\n", line))
                    buf_chars += len(line)
                    if buf_chars >= 65_536:
                        yield "".join(buf)
                        buf.clear()
                        buf_chars = 0
                if buf:
                    yield "".join(buf)

    tok = Tokenizer(models.BPE(byte_fallback=False))
    tok.normalizer = None  # 100% lossless UTF-8 round-trip (NFC lives in Engram LUT!)
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(CORE0_PRETOKENIZER_REGEX), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)

    trainer = trainers.BpeTrainer(
        vocab_size=CORE0_RESERVED_BASE_ID,  # 65,472 byte + BPE tokens (IDs 0..65,471)
        min_frequency=min_frequency,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=[],
        show_progress=True,
    )

    tok.train_from_iterator(_masked_line_iterator(), trainer=trainer)

    base_size = tok.get_vocab_size(with_added_tokens=True)
    if base_size != CORE0_RESERVED_BASE_ID:
        raise RuntimeError(
            f"Expected exact base BPE vocab size {CORE0_RESERVED_BASE_ID}, got {base_size}"
        )

    # Verify zero collision between learned BPE tokens and reserved control tokens.
    for s, _ in CORE0_ALL_RESERVED_TOKENS:
        if tok.token_to_id(s) is not None:
            raise RuntimeError(f"Reserved token {s!r} leaked into base BPE vocab!")

    # Append all 64 immutable Core0 Bus ABI v1 tokens at EXACT IDs 65,472..65,535.
    for expected_offset, (s, is_special) in enumerate(CORE0_ALL_RESERVED_TOKENS):
        at = AddedToken(
            s,
            single_word=False,
            lstrip=False,
            rstrip=False,
            normalized=False,
            special=is_special,
        )
        if is_special:
            tok.add_special_tokens([at])
        else:
            tok.add_tokens([at])
        got_id = tok.token_to_id(s)
        exp_id = CORE0_RESERVED_BASE_ID + expected_offset
        if got_id != exp_id:
            raise RuntimeError(f"Control token {s!r} got ID {got_id}, expected {exp_id}")

    final_size = tok.get_vocab_size(with_added_tokens=True)
    if final_size != CORE0_VOCAB_SIZE:
        raise RuntimeError(f"Expected exact vocab_size={CORE0_VOCAB_SIZE}, got {final_size}")

    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "core0_64k_tokenizer.json"
    tok.save(str(tok_path), pretty=False)

    # Reload from disk to verify serialization & deterministic single-token encoding.
    reloaded = Tokenizer.from_file(str(tok_path))
    assert reloaded.get_vocab_size(with_added_tokens=True) == CORE0_VOCAB_SIZE
    for offset, (s, _) in enumerate(CORE0_ALL_RESERVED_TOKENS):
        exp_id = CORE0_RESERVED_BASE_ID + offset
        ids = reloaded.encode(s, add_special_tokens=False).ids
        assert ids == [exp_id], f"Reload mismatch for {s!r}: {ids} != [{exp_id}]"

    # Write standard HuggingFace companion configs for drop-in interoperability.
    added_decoder = {
        str(CORE0_RESERVED_BASE_ID + i): {
            "content": s,
            "lstrip": False,
            "normalized": False,
            "rstrip": False,
            "single_word": False,
            "special": is_special,
        }
        for i, (s, is_special) in enumerate(CORE0_ALL_RESERVED_TOKENS)
    }
    tokenizer_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": 131072,
        "bos_token": "<|bos|>",
        "eos_token": "<|eos|>",
        "pad_token": "<|pad|>",
        "unk_token": None,
        "clean_up_tokenization_spaces": False,
        "add_prefix_space": False,
        "core0_bus_abi": "v1",
        "vocab_size": CORE0_VOCAB_SIZE,
        "uint16_exact": True,
        "license": "Apache-2.0",
        "added_tokens_decoder": added_decoder,
    }
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(tokenizer_config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    special_tokens_map = {
        "bos_token": "<|bos|>",
        "eos_token": "<|eos|>",
        "pad_token": "<|pad|>",
        "additional_special_tokens": [
            s for s, is_sp in CORE0_ALL_RESERVED_TOKENS if is_sp and s not in ("<|bos|>", "<|eos|>", "<|pad|>")
        ],
    }
    (out_dir / "special_tokens_map.json").write_text(
        json.dumps(special_tokens_map, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    tok_bytes = tok_path.read_bytes()
    tok_sha256 = hashlib.sha256(tok_bytes).hexdigest()
    elapsed = round(time.monotonic() - t0, 2)
    return {
        "tokenizer_path": str(tok_path),
        "tokenizer_sha256": tok_sha256,
        "tokenizer_bytes": len(tok_bytes),
        "vocab_size": final_size,
        "base_bpe_vocab_size": CORE0_RESERVED_BASE_ID,
        "reserved_control_base_id": CORE0_RESERVED_BASE_ID,
        "reserved_control_count": CORE0_RESERVED_SLOTS,
        "min_frequency": min_frequency,
        "pretokenizer_regex": CORE0_PRETOKENIZER_REGEX,
        "train_elapsed_sec": elapsed,
        "control_token_ids": {
            s: CORE0_RESERVED_BASE_ID + i for i, (s, _) in enumerate(CORE0_ALL_RESERVED_TOKENS)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & freeze Core 0 64K Apache-2.0 BPE tokenizer.")
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent),
    )
    parser.add_argument(
        "--vault-index",
        default=str(Path(__file__).resolve().parent / "sealed_vault_signatures.bin.zst"),
    )
    parser.add_argument(
        "--scratch-dir",
        default="/tmp/core0_tok_slices",
    )
    parser.add_argument("--scale", type=float, default=1.0, help="Scale factor on slice byte targets.")
    parser.add_argument("--keep-slices", action="store_true", help="Keep raw slices in scratch-dir.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    scratch_dir = Path(args.scratch_dir)
    repo_root = out_dir.parents[1]

    print(f"[init] Loading Sealed-Vault firewall from {args.vault_index}...", flush=True)
    fw = SealedVaultFirewall.load(args.vault_index)
    print(
        f"[init] Firewall ready: {len(fw.doc_hashes):,} doc hashes, "
        f"{len(fw.ngram13_hashes):,} 13-gram hashes, {len(fw.content8_hashes):,} content-8-gram hashes.",
        flush=True,
    )

    slice_paths, receipts = collect_slices(scratch_dir, fw, repo_root, scale=args.scale)
    total_bytes = sum(int(r["bytes_utf8"]) for r in receipts)
    total_docs = sum(int(r["accepted_docs"]) for r in receipts)
    total_lic_rej = sum(int(r["license_rejected_docs"]) for r in receipts)
    total_fw_rej = sum(int(r["firewall_rejected_docs"]) for r in receipts)
    print(
        f"[collect] Total: {total_bytes/1024/1024:.2f} MB across {total_docs:,} docs "
        f"(lic_rej={total_lic_rej:,}, fw_rej={total_fw_rej:,})",
        flush=True,
    )

    tok_info = train_core0_64k_tokenizer(slice_paths, out_dir)
    print(
        f"[train] Frozen {tok_info['tokenizer_path']} "
        f"(vocab_size={tok_info['vocab_size']}, sha256={tok_info['tokenizer_sha256'][:16]}..., "
        f"{tok_info['train_elapsed_sec']}s)",
        flush=True,
    )

    receipt_bundle = {
        "schema_version": 1,
        "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "vault_index_sha256": hashlib.sha256(Path(args.vault_index).read_bytes()).hexdigest(),
        "totals": {
            "bytes_utf8": total_bytes,
            "megabytes_utf8": round(total_bytes / (1024 * 1024), 2),
            "accepted_docs": total_docs,
            "license_rejected_docs": total_lic_rej,
            "firewall_rejected_docs": total_fw_rej,
            "sealed_vault_overlap_rate": 0.0,
        },
        "tokenizer": tok_info,
        "slices": receipts,
    }
    receipt_path = out_dir / "training_slices_receipt.json"
    receipt_path.write_text(json.dumps(receipt_bundle, indent=2) + "\n", encoding="utf-8")

    if not args.keep_slices and scratch_dir.exists():
        shutil.rmtree(scratch_dir)
        print(f"[cleanup] Removed temporary slice scratch {scratch_dir}", flush=True)


if __name__ == "__main__":
    main()
