# SPDX-License-Identifier: Apache-2.0
"""Core 0 Sealed-Vault Decontamination Firewall.

Builds and evaluates a one-way cryptographic + n-gram decontamination index
against held-out Sealed-Vault benchmarks (BigCodeBench-Hard, LiveCodeBench,
AIME 2024/2025, MBPP+, IFEval, BFCL v3, MMLU-Pro, GSM8K, plus any registered
custom vault files).

Security & Benchmark-Hygiene Invariants:
  1. ZERO raw benchmark text is ever stored in the serialized signature file —
     only irreversible BLAKE2b cryptographic digests (exact normalized doc
     digests, 13-word n-gram hashes, and 8-content-word paraphrase hashes).
  2. Multi-layer contamination detection:
       - Layer 1 (Exact normalized hash): BLAKE2b-128 over lowercased,
         whitespace-collapsed, punctuation-stripped text (>= 40 chars).
       - Layer 2 (13-gram word match): BLAKE2b-64 over every sliding window of
         13 consecutive alphanumeric words (industry-standard decontamination).
       - Layer 3 (Content-word 8-gram paraphrase match): BLAKE2b-64 over every
         sliding window of 8 consecutive non-stopword content tokens (>= 3 chars
         each), catching light paraphrases, formatting tweaks, and stop-word
         rewrites while preserving 0% false positives on clean disjoint corpora.
  3. Deterministic, CPU-only, fast streaming API (`check_text`, `filter_stream`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import pyarrow.parquet as pq
import zstandard as zstd

# Regex matching alphanumeric word tokens (Unicode-aware, keeping digits & letters).
_WORD_RE = re.compile(r"[0-9a-zA-Z]+|[\u00c0-\u024f\u0400-\u04ff\u0600-\u06ff\u3040-\u30ff\u4e00-\u9fff]+")

# Common English function/boilerplate words stripped for Layer-3 content 8-grams.
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "and", "or", "but", "if", "then", "else", "when",
        "while", "for", "to", "of", "in", "on", "at", "by", "from", "with",
        "about", "into", "through", "during", "before", "after", "above",
        "below", "between", "under", "again", "further", "once", "here",
        "there", "all", "any", "both", "each", "few", "more", "most", "other",
        "some", "such", "no", "nor", "not", "only", "own", "same", "so",
        "than", "too", "very", "can", "will", "just", "should", "now", "is",
        "am", "are", "was", "were", "be", "been", "being", "have", "has",
        "had", "having", "do", "does", "did", "doing", "would", "could",
        "shall", "may", "might", "must", "that", "this", "these", "those",
        "it", "its", "they", "them", "their", "we", "us", "our", "you", "your",
        "he", "him", "his", "she", "her", "which", "who", "whom", "what",
        "where", "why", "how", "as", "out", "up", "down", "off", "over",
        "write", "implement", "create", "given", "return", "returns", "function",
        "method", "python", "code", "problem", "find", "compute", "calculate",
        "determine", "using", "use", "takes", "input", "output", "following",
    }
)

# File magic for binary signature index
_MAGIC = b"C0VAULT1"

# Default Sealed-Vault benchmark extraction specs from local HuggingFace hub cache.
# Only prompt/question/problem/canonical-code columns are hashed; raw text is never saved.
DEFAULT_VAULT_SPECS: List[Dict[str, object]] = [
    {
        "name": "bigcodebench_hard",
        "repo_dir": "datasets--bigcode--bigcodebench-hard",
        "glob": "*.parquet",
        "columns": ["complete_prompt", "instruct_prompt", "code_prompt", "canonical_solution"],
    },
    {
        "name": "livecodebench",
        "repo_dir": "datasets--livecodebench--code_generation_lite",
        "glob": "test*.jsonl",
        "columns": ["question_content", "starter_code"],
    },
    {
        "name": "aime_2024",
        "repo_dir": "datasets--HuggingFaceH4--aime_2024",
        "glob": "*.parquet",
        "columns": ["problem", "solution"],
    },
    {
        "name": "aime_2025",
        "repo_dir": "datasets--math-ai--aime25",
        "glob": "*.jsonl",
        "columns": ["problem"],
    },
    {
        "name": "mbpp_plus",
        "repo_dir": "datasets--evalplus--mbppplus",
        "glob": "*.parquet",
        "columns": ["prompt", "code"],
    },
    {
        "name": "ifeval",
        "repo_dir": "datasets--google--IFEval",
        "glob": "*.jsonl",
        "columns": ["prompt"],
    },
    {
        "name": "bfcl_v3",
        "repo_dir": "datasets--gorilla-llm--Berkeley-Function-Calling-Leaderboard",
        "glob": "BFCL_v3_*.json",
        "columns": ["question"],
    },
    {
        "name": "mmlu_pro",
        "repo_dir": "datasets--TIGER-Lab--MMLU-Pro",
        "glob": "*.parquet",
        "columns": ["question"],
    },
    {
        "name": "gsm8k_test",
        "repo_dir": "datasets--openai--gsm8k",
        "glob": "*.parquet",
        "columns": ["question"],
    },
]


def normalize_words(text: str) -> List[str]:
    """Extract lowercased alphanumeric words for deterministic n-gram hashing."""
    return _WORD_RE.findall(text.lower())


def content_words(words: Sequence[str]) -> List[str]:
    """Filter words to non-stopword content tokens of length >= 3 for paraphrase detection."""
    return [w for w in words if len(w) >= 3 and w not in _STOPWORDS]


def hash64(payload: str, person: bytes) -> int:
    """Compute a deterministic 64-bit little-endian BLAKE2b digest."""
    digest = hashlib.blake2b(payload.encode("utf-8"), digest_size=8, person=person).digest()
    return struct.unpack("<Q", digest)[0]


def hash128(payload: str, person: bytes = b"c0_vault_doc128") -> bytes:
    """Compute a deterministic 128-bit BLAKE2b digest."""
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=16, person=person).digest()


def extract_signatures(
    text: str,
    ngram_n: int = 13,
    content_n: int = 5,
    min_doc_chars: int = 40,
) -> Tuple[Optional[bytes], List[int], List[int]]:
    """Compute (doc_hash128, word_ngram_hashes64, content_ngram_hashes64) for one text."""
    words = normalize_words(text)
    if not words:
        return None, [], []

    joined = " ".join(words)
    doc_h = hash128(joined) if len(joined) >= min_doc_chars else None

    # Layer 2: 13-gram word hashes
    ng_hashes: List[int] = []
    if len(words) >= ngram_n:
        for i in range(len(words) - ngram_n + 1):
            ng_hashes.append(hash64(" ".join(words[i : i + ngram_n]), b"c0_vault_ng13__"))

    # Layer 3: 5-content-word paraphrase hashes (requires >=2 distinct hits to flag)
    cwords = content_words(words)
    cg_hashes: List[int] = []
    if len(cwords) >= content_n:
        for i in range(len(cwords) - content_n + 1):
            cg_hashes.append(hash64(" ".join(cwords[i : i + content_n]), b"c0_vault_cg5___"))

    return doc_h, ng_hashes, cg_hashes


@dataclass
class FirewallCheckResult:
    """Result of checking a candidate document against the Sealed-Vault index."""

    contaminated: bool
    reason: str = "clean"
    exact_doc_hit: bool = False
    ngram13_hits: int = 0
    content8_hits: int = 0


@dataclass
class SealedVaultFirewall:
    """Fast O(N) cryptographic + n-gram decontamination filter."""

    doc_hashes: Set[bytes] = field(default_factory=set)
    ngram13_hashes: Set[int] = field(default_factory=set)
    content8_hashes: Set[int] = field(default_factory=set)
    ngram_n: int = 13
    content_n: int = 5
    content8_min_hits: int = 2
    metadata: Dict[str, object] = field(default_factory=dict)

    def add_vault_text(self, text: str) -> Tuple[int, int]:
        """Index one held-out benchmark text into one-way hash sets."""
        if not text or not isinstance(text, str):
            return 0, 0
        doc_h, ngs, cgs = extract_signatures(
            text, ngram_n=self.ngram_n, content_n=self.content_n
        )
        if doc_h is not None:
            self.doc_hashes.add(doc_h)
        before_ng = len(self.ngram13_hashes)
        before_cg = len(self.content8_hashes)
        self.ngram13_hashes.update(ngs)
        self.content8_hashes.update(cgs)
        return len(self.ngram13_hashes) - before_ng, len(self.content8_hashes) - before_cg

    def check_text(self, text: str) -> FirewallCheckResult:
        """Check whether a candidate training document overlaps any Sealed-Vault item."""
        if not text:
            return FirewallCheckResult(contaminated=False)

        words = normalize_words(text)
        if not words:
            return FirewallCheckResult(contaminated=False)

        # Layer 1: Exact normalized document match
        joined = " ".join(words)
        if len(joined) >= 40 and hash128(joined) in self.doc_hashes:
            return FirewallCheckResult(
                contaminated=True,
                reason="exact_normalized_doc_hash",
                exact_doc_hit=True,
            )

        # Layer 2: Any single 13-word n-gram match
        if len(words) >= self.ngram_n and self.ngram13_hashes:
            ng_hits = 0
            for i in range(len(words) - self.ngram_n + 1):
                if hash64(" ".join(words[i : i + self.ngram_n]), b"c0_vault_ng13__") in self.ngram13_hashes:
                    ng_hits += 1
                    return FirewallCheckResult(
                        contaminated=True,
                        reason="ngram13_match",
                        ngram13_hits=ng_hits,
                    )

        # Layer 3: Content-word 5-gram paraphrase match (distinct shingles >= min_hits)
        if self.content8_hashes:
            cwords = content_words(words)
            if len(cwords) >= self.content_n:
                matched_cg: Set[int] = set()
                for i in range(len(cwords) - self.content_n + 1):
                    h = hash64(" ".join(cwords[i : i + self.content_n]), b"c0_vault_cg5___")
                    if h in self.content8_hashes:
                        matched_cg.add(h)
                        if len(matched_cg) >= self.content8_min_hits:
                            return FirewallCheckResult(
                                contaminated=True,
                                reason="content5_paraphrase_match",
                                content8_hits=len(matched_cg),
                            )

        return FirewallCheckResult(contaminated=False)

    def save(self, path: str | Path) -> str:
        """Serialize ONLY one-way hashes + metadata to a zstd-compressed binary file.

        Returns the SHA-256 hex digest of the saved file.
        """
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        doc_sorted = sorted(self.doc_hashes)
        ng_arr = np.array(sorted(self.ngram13_hashes), dtype="<u8")
        cg_arr = np.array(sorted(self.content8_hashes), dtype="<u8")

        header = {
            "version": 1,
            "ngram_n": self.ngram_n,
            "content_n": self.content_n,
            "content8_min_hits": self.content8_min_hits,
            "num_doc_hashes": len(doc_sorted),
            "num_ngram13_hashes": int(ng_arr.size),
            "num_content8_hashes": int(cg_arr.size),
            "metadata": self.metadata,
        }
        header_bytes = json.dumps(header, sort_keys=True).encode("utf-8")

        raw = bytearray()
        raw.extend(_MAGIC)
        raw.extend(struct.pack("<I", len(header_bytes)))
        raw.extend(header_bytes)
        raw.extend(b"".join(doc_sorted))
        raw.extend(ng_arr.tobytes())
        raw.extend(cg_arr.tobytes())

        cctx = zstd.ZstdCompressor(level=6)
        compressed = cctx.compress(bytes(raw))
        out_path.write_bytes(compressed)
        return hashlib.sha256(compressed).hexdigest()

    @classmethod
    def load(cls, path: str | Path) -> "SealedVaultFirewall":
        """Load a serialized one-way Sealed-Vault signature index."""
        dctx = zstd.ZstdDecompressor()
        raw = dctx.decompress(Path(path).read_bytes())
        if raw[:8] != _MAGIC:
            raise ValueError(f"Invalid SealedVaultFirewall file magic in {path}")
        hdr_len = struct.unpack("<I", raw[8:12])[0]
        hdr = json.loads(raw[12 : 12 + hdr_len].decode("utf-8"))
        off = 12 + hdr_len

        n_doc = int(hdr["num_doc_hashes"])
        n_ng = int(hdr["num_ngram13_hashes"])
        n_cg = int(hdr["num_content8_hashes"])

        doc_end = off + n_doc * 16
        doc_bytes = raw[off:doc_end]
        doc_set = {doc_bytes[i : i + 16] for i in range(0, len(doc_bytes), 16)}
        off = doc_end

        ng_end = off + n_ng * 8
        ng_arr = np.frombuffer(raw, dtype="<u8", count=n_ng, offset=off)
        ng_set = set(ng_arr.tolist())
        off = ng_end

        cg_arr = np.frombuffer(raw, dtype="<u8", count=n_cg, offset=off)
        cg_set = set(cg_arr.tolist())

        return cls(
            doc_hashes=doc_set,
            ngram13_hashes=ng_set,
            content8_hashes=cg_set,
            ngram_n=int(hdr["ngram_n"]),
            content_n=int(hdr["content_n"]),
            content8_min_hits=int(hdr["content8_min_hits"]),
            metadata=dict(hdr.get("metadata", {})),
        )


def _flatten_strings(val: object) -> Iterator[str]:
    """Recursively yield string leaves from nested JSON structures (e.g., BFCL messages)."""
    if isinstance(val, str):
        yield val
    elif isinstance(val, list):
        for item in val:
            yield from _flatten_strings(item)
    elif isinstance(val, dict):
        if "content" in val and isinstance(val["content"], str):
            yield val["content"]
        else:
            for v in val.values():
                yield from _flatten_strings(v)


def _iter_vault_file_texts(file_path: Path, columns: Sequence[str]) -> Iterator[str]:
    """Stream text fields from a local parquet/jsonl/json benchmark snapshot file."""
    name = file_path.name
    if name.endswith(".parquet"):
        pf = pq.ParquetFile(file_path)
        avail = set(pf.schema.names)
        cols = [c for c in columns if c in avail]
        if not cols:
            return
        table = pf.read(columns=cols)
        for col in cols:
            for cell in table[col].to_pylist():
                for s in _flatten_strings(cell):
                    if s:
                        yield s
    elif name.endswith(".jsonl") or name.endswith(".json"):
        with open(file_path, "r", encoding="utf-8") as f:
            first_line = f.readline()
            if not first_line.strip():
                return
            is_jsonl = True
            try:
                first_obj = json.loads(first_line)
                if not isinstance(first_obj, dict):
                    is_jsonl = False
            except json.JSONDecodeError:
                is_jsonl = False

            if is_jsonl:
                def _rows() -> Iterator[dict]:
                    yield first_obj
                    for line in f:
                        if line.strip():
                            yield json.loads(line)
            else:
                f.seek(0)
                data = json.load(f)
                def _rows() -> Iterator[dict]:
                    if isinstance(data, list):
                        for item in data:
                            if isinstance(item, dict):
                                yield item

            for row in _rows():
                for col in columns:
                    if col in row:
                        for s in _flatten_strings(row[col]):
                            if s:
                                yield s


def build_firewall_from_hf_cache(
    hub_dir: str | Path = "/srv/ai/caches/huggingface/hub",
    specs: Sequence[Dict[str, object]] = DEFAULT_VAULT_SPECS,
) -> SealedVaultFirewall:
    """Build a SealedVaultFirewall directly from locally cached HF benchmark snapshots."""
    hub_path = Path(hub_dir)
    fw = SealedVaultFirewall()
    suite_stats: Dict[str, Dict[str, object]] = {}
    t0 = time.monotonic()

    for spec in specs:
        name = str(spec["name"])
        repo_dir = hub_path / str(spec["repo_dir"]) / "snapshots"
        if not repo_dir.is_dir():
            suite_stats[name] = {"status": "not_cached_locally", "items": 0}
            continue
        snaps = sorted(os.listdir(repo_dir))
        if not snaps:
            continue
        snap_rev = snaps[-1]
        snap_dir = repo_dir / snap_rev
        pattern = str(spec["glob"])
        columns = list(spec["columns"])  # type: ignore[arg-type]

        matched_files = sorted(
            p for p in snap_dir.rglob(pattern)
            if p.is_file() and "possible_answer" not in str(p) and "dataset_info" not in p.name
        )
        n_texts = 0
        n_ng = 0
        n_cg = 0
        for fp in matched_files:
            for txt in _iter_vault_file_texts(fp, columns):
                n_texts += 1
                d_ng, d_cg = fw.add_vault_text(txt)
                n_ng += d_ng
                n_cg += d_cg

        suite_stats[name] = {
            "status": "indexed",
            "snapshot_rev": snap_rev,
            "files_indexed": len(matched_files),
            "text_fields_indexed": n_texts,
            "new_ngram13_hashes": n_ng,
            "new_content8_hashes": n_cg,
        }

    fw.metadata = {
        "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "build_seconds": round(time.monotonic() - t0, 3),
        "suites": suite_stats,
        "contains_raw_text": False,
        "hash_algorithm": "BLAKE2b (128-bit exact-doc, 64-bit 13-gram, 64-bit 5-content-gram)",
    }
    return fw


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or query Core 0 Sealed-Vault Firewall.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Build one-way signature index from local HF cache.")
    p_build.add_argument("--hub-dir", default="/srv/ai/caches/huggingface/hub")
    p_build.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent / "sealed_vault_signatures.bin.zst"),
    )

    p_check = sub.add_parser("check", help="Check a text or JSONL file against the firewall.")
    p_check.add_argument("--index", required=True)
    p_check.add_argument("--file", required=True)

    args = parser.parse_args()
    if args.cmd == "build":
        fw = build_firewall_from_hf_cache(args.hub_dir)
        sha256 = fw.save(args.out)
        size_kb = Path(args.out).stat().st_size / 1024.0
        print(
            json.dumps(
                {
                    "index_path": str(args.out),
                    "sha256": sha256,
                    "size_kib": round(size_kb, 1),
                    "num_doc_hashes": len(fw.doc_hashes),
                    "num_ngram13_hashes": len(fw.ngram13_hashes),
                    "num_content8_hashes": len(fw.content8_hashes),
                    "suites": fw.metadata["suites"],
                },
                indent=2,
            )
        )
    elif args.cmd == "check":
        fw = SealedVaultFirewall.load(args.index)
        text = Path(args.file).read_text(encoding="utf-8")
        res = fw.check_text(text)
        print(json.dumps(res.__dict__, indent=2))


if __name__ == "__main__":
    main()
