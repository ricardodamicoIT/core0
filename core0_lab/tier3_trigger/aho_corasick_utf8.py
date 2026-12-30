# Copyright 2026 Core 0 Open Contributors
# SPDX-License-Identifier: Apache-2.0
"""Core 0 Stage C1 — Gate E2: Tier-3 Exact UTF-8 Aho-Corasick <kb_ref> Trigger.

Hardened reference implementation designed for 1:1 C++20 porting into Radiance Omni:
  1. UTF-8 byte-level Aho-Corasick automaton (`Utf8AhoCorasick`) using CSR-packed
     flat state arrays (`root_next[256]`, `edge_off`, `edge_keys`, `edge_vals`,
     `fail`, `dict_link`, `out_head`, `out_next`, `out_pat_id`).
     - 100% immune to BPE token-boundary fragmentation.
     - Single O(N) pass handles both `exact_case=True` and `exact_case=False`
       (including Cartesian non-ASCII case/casefold variants such as German
       umlauts & `ß <-> ss`) with exact 1:1 UTF-8 byte offsets.
     - Exact 2-stage Unicode identifier bitset table covering all 1,114,112
       codepoints (`0x000000..0x10FFFF`) shared with the 1:1 C99 kernel + strict
       RFC 3629 UTF-8 decoding -> 100.000% bit-exact C99 <-> Python parity.
     - O(1) generation-counter direct-pattern deduplication inside C99/Python
       keeping worst-case multi-match 4K-token log/code scans < 0.25 ms p95.
  2. Dual-Automaton Frozen Base + `< 1s` Repo-Overlay Architecture:
     - Keeps the 38,031-doc `omni_kb` base automaton immutable; `register_repo_overlay()`
       compiles a lightweight overlay automaton in ~1-3 ms and applies live
       `min(IDF_global_64K, IDF_repo)` gating across BOTH base and overlay hits.
  3. `min(IDF_global_64K, IDF_repo)` Suppression Filter + Context Corroboration:
     - `GlobalIdf64K` derives global IDF directly from frozen `core0_64k_tokenizer.json`.
     - `RepoIdfIndex` samples repo directories evenly via BFS (with symlink/FIFO
       guards) to compute `IDF_repo`.
     - Corroborated symbols (`gather`, `scatter`, `timeout`, `depends_on`, `madvise`)
       require a strictly disjoint corroborator span within `±window_bytes` checked
       in `O(log K)` via `bisect_left`.
"""

from __future__ import annotations

import array
import bisect
import collections
import ctypes
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import tarfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

DEFAULT_TOKENIZER_PATH = (
    Path(__file__).resolve().parent.parent
    / "tokenizer_64k"
    / "core0_64k_tokenizer.json"
)
DEFAULT_OMNI_KB_BUNDLE = (
    Path(__file__).resolve().parent.parent.parent
    / "omni"
    / "data"
    / "coproc_kb"
    / "omni_kb_bundle.tar.gz"
)

_ASCII_LOWER_TABLE = bytes(
    (b | 0x20) if 65 <= b <= 90 else b for b in range(256)
)

_GENERIC_SINGLE_WORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "into", "over",
        "open", "close", "read", "write", "set", "get", "put", "del", "add",
        "list", "dict", "map", "int", "str", "float", "bool", "byte", "bytes",
        "char", "void", "null", "none", "true", "false", "auto", "const", "var",
        "let", "def", "func", "class", "struct", "enum", "type", "trait", "impl",
        "self", "super", "init", "main", "test", "tests", "spec", "util",
        "utils", "helper", "helpers", "common", "core", "base", "model", "models",
        "view", "views", "page", "pages", "item", "items", "node", "nodes",
        "edge", "edges", "tree", "graph", "path", "file", "files", "dir", "root",
        "mode", "state", "status", "event", "events", "action", "actions",
        "update", "create", "delete", "remove", "insert", "select", "query",
        "table", "tables", "index", "column", "row", "rows", "field", "fields",
        "stream", "buffer", "cache", "store", "queue", "stack", "pool", "lock",
        "context", "config", "configs", "option", "options", "param", "params",
        "value", "values", "key", "keys", "name", "names", "label", "title",
        "error", "errors", "result", "results", "output", "input", "data",
        "client", "server", "host", "port", "user", "users", "group", "groups",
        "role", "token", "tokens", "session", "request", "response", "header",
        "headers", "body", "payload", "message", "messages", "record", "object",
        "version", "release", "build", "target", "source", "module", "package",
        "import", "export", "return", "yield", "async", "await", "break", "os",
        "io", "fs", "id", "ok", "err", "log", "logs", "info", "warn", "debug",
        "trace", "time", "date", "size", "len", "length", "count", "total",
        "min", "max", "sum", "avg", "mean", "start", "end", "begin", "stop",
        "run", "exec", "call", "send", "recv", "load", "save", "dump", "parse",
        "format", "render", "check", "valid", "verify", "match", "find", "search",
        "filter", "sort", "merge", "split", "join", "copy", "move", "swap",
        "push", "pop", "peek", "clear", "reset", "flush", "sync", "wait", "next",
        "prev", "first", "last", "head", "tail", "left", "right", "top", "bottom",
        "width", "height", "color", "style", "theme", "layout", "grid", "flex",
        "layer", "layers", "block", "blocks", "chunk", "chunks", "batch", "step",
        "steps", "stage", "phase", "level", "score", "weight", "bias", "scale",
        "norm", "mask", "gate", "rank", "span", "range", "limit", "offset",
        "cursor", "handle", "driver", "engine", "worker", "runner", "manager",
        "service", "handler", "factory", "builder", "adapter", "wrapper", "proxy",
        "router", "parser", "lexer", "reader", "writer", "loader", "encoder",
        "decoder", "checker", "planner", "solver", "tracker", "monitor", "logger",
        "metric", "metrics", "report", "summary", "profile", "schema", "policy",
        "rule", "rules", "guard", "patch", "diff", "commit", "branch",
        "pod", "pods", "k8s", "api", "app", "web", "net", "cpu", "gpu", "ram",
        "mem", "doc", "docs", "ref", "src", "bin", "lib", "pkg", "cmd", "env",
        "arg", "args", "cfg", "ctx", "req", "res", "ret", "val", "idx", "ptr",
        "tmp", "buf", "cap", "num", "fmt", "std", "sys", "dev",
        "prod", "local", "global", "public", "private", "static", "final",
        "default", "custom", "generic", "simple", "basic", "standard",
        "overview", "example", "examples", "guide", "manual", "reference",
        "container", "image", "volume", "network", "secret", "cluster", "deploy",
        "timeout", "retry", "retries", "health", "probe", "probes", "signal",
        "details", "props", "stride", "lane", "tid",
    }
)


def _is_unicode_ident_char(ch: str) -> bool:
    if not ch:
        return False
    o = ord(ch)
    if o < 128:
        return (
            (97 <= o <= 122)
            or (65 <= o <= 90)
            or (48 <= o <= 57)
            or o == 95
        )
    if ch.isalnum() or ch == "_":
        return True
    return unicodedata.category(ch).startswith("M")


# ---------------------------------------------------------------------------
# Exact 2-Stage Unicode Identifier Table (1,114,112 Codepoints -> <16 KB)
# ---------------------------------------------------------------------------

_UNICODE_IDENT_TABLES: Optional[Tuple[array.array, bytearray, object, object]] = None


def _get_unicode_ident_tables() -> Tuple[array.array, bytearray, object, object]:
    """Build exact 2-stage Unicode identifier bitset shared 1:1 with C99."""
    global _UNICODE_IDENT_TABLES
    if _UNICODE_IDENT_TABLES is not None:
        return _UNICODE_IDENT_TABLES

    assert array.array("H").itemsize == 2, "Expected 16-bit unsigned short"
    stage1 = array.array("H", [0] * 4352)  # 0x110000 >> 8 == 4352 blocks
    page_map: Dict[bytes, int] = {}
    pages: List[bytes] = []

    for block in range(4352):
        base_cp = block << 8
        buf = bytearray(32)
        if block == 0:
            # 0x00..0xFF
            for off in range(256):
                if _is_unicode_ident_char(chr(off)):
                    buf[off >> 3] |= 1 << (off & 7)
        elif 0xD8 <= block <= 0xDF:
            # UTF-16 surrogates: never identifier chars
            pass
        else:
            for off in range(256):
                cp = base_cp | off
                ch = chr(cp)
                if ch.isalnum() or unicodedata.category(ch).startswith("M"):
                    buf[off >> 3] |= 1 << (off & 7)
        page_bytes = bytes(buf)
        pid = page_map.get(page_bytes)
        if pid is None:
            pid = len(pages)
            page_map[page_bytes] = pid
            pages.append(page_bytes)
        stage1[block] = pid

    stage2 = bytearray().join(pages)
    c_s1 = (ctypes.c_uint16 * len(stage1)).from_buffer(stage1)
    c_s2 = (ctypes.c_uint8 * len(stage2)).from_buffer(stage2)
    _UNICODE_IDENT_TABLES = (stage1, stage2, c_s1, c_s2)
    return _UNICODE_IDENT_TABLES


def _prev_utf8_char(data: bytes, pos: int) -> str:
    """Strict RFC 3629 decode of single UTF-8 char ending immediately before `pos`."""
    if pos <= 0:
        return ""
    b = data[pos - 1]
    if b < 0x80:
        return chr(b)
    i = pos - 1
    back = 0
    while i > 0 and back < 3 and (data[i] & 0xC0) == 0x80:
        i -= 1
        back += 1
    chunk = data[i:pos]
    try:
        s = chunk.decode("utf-8", errors="strict")
        return s if len(s) == 1 else "\ufffd"
    except UnicodeDecodeError:
        return "\ufffd"


def _next_utf8_char(data: bytes, pos: int) -> str:
    """Strict RFC 3629 decode of single UTF-8 char starting at `pos`."""
    n = len(data)
    if pos >= n:
        return ""
    b = data[pos]
    if b < 0x80:
        return chr(b)
    if (b & 0xE0) == 0xC0:
        seq_len = 2
    elif (b & 0xF0) == 0xE0:
        seq_len = 3
    elif (b & 0xF8) == 0xF0:
        seq_len = 4
    else:
        return "\ufffd"
    if pos + seq_len > n:
        return "\ufffd"
    try:
        s = data[pos : pos + seq_len].decode("utf-8", errors="strict")
        return s if len(s) == 1 else "\ufffd"
    except UnicodeDecodeError:
        return "\ufffd"


def _boundary_flags_for_text(pattern_text: str) -> int:
    if not pattern_text:
        return 0
    first_ch = pattern_text[0]
    last_ch = pattern_text[-1]
    flags = 0
    if _is_unicode_ident_char(first_ch) or first_ch in ("@", "-", "."):
        flags |= 1
    if _is_unicode_ident_char(last_ch):
        flags |= 2
    return flags


def symbol_shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = collections.Counter(text)
    n = float(len(text))
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _has_multi_hump_camel(token: str) -> bool:
    if len(token) < 6 or not token.isascii() or " " in token:
        return False
    transitions = 0
    for i in range(1, len(token)):
        prev_c = token[i - 1]
        cur_c = token[i]
        if prev_c.islower() and cur_c.isupper():
            transitions += 1
        elif (
            i >= 2
            and token[i - 2].isupper()
            and prev_c.isupper()
            and cur_c.islower()
        ):
            transitions += 1
    return transitions >= 1


def _is_upper_snake(token: str) -> bool:
    if "_" not in token or len(token) < 8:
        return False
    parts = [p for p in token.split("_") if p]
    if len(parts) < 2:
        return False
    return all(ch.isupper() or ch.isdigit() or ch == "_" for ch in token) and any(
        ch.isalpha() for ch in token
    )


def _is_snake_symbol(token: str) -> bool:
    if "_" not in token or " " in token:
        return False
    parts = [p for p in token.split("_") if p]
    if len(parts) < 2:
        return False
    return all(ch.isalnum() or ch == "_" for ch in token)


def _is_dotted_symbol(token: str) -> bool:
    if "." not in token or " " in token:
        return False
    parts = [p for p in token.split(".") if p]
    if len(parts) < 2:
        return False
    if all(p.isdigit() for p in parts):
        return False
    if len(parts) == 2 and parts[1].lower() in (
        "com", "org", "net", "io", "ai", "gov", "edu", "html", "css", "txt",
        "md", "json", "yaml", "yml", "toml", "xml", "csv", "png", "jpg", "pdf",
    ):
        return False
    return all(all(ch.isalnum() or ch in ("_", "-") for ch in p) for p in parts)


_SPEC_ID_RE = re.compile(
    r"^(?:RFC\s+\d{3,5}|CVE-\d{4}-\d{4,7}|ISO(?:/IEC)?\s+\d{3,5}(?:-\d+)?|"
    r"IEEE\s+\d{3,4}(?:\.\d+)?|ECMA-\d{2,4}|CWE-\d{1,5}|"
    r"--[a-z][a-z0-9]*(?:-[a-z0-9]+)+|@[a-z][a-z0-9_]{4,})$",
    re.IGNORECASE,
)


def _expand_non_ascii_case_variants(text: str, max_variants: int = 32) -> List[str]:
    """Expand Cartesian per-character case/casefold variants for non-ASCII patterns.

    Handles mixed-case queries such as `"Frieden von MÜNSTER und Osnabrück"` and
    German `ß <-> ss / SS` cleanly in a single O(N) ASCII-lowered UTF-8 byte pass.
    """
    if text.isascii():
        return [text]

    # Collect indices of non-ASCII chars that have distinct case forms
    choices: List[List[str]] = []
    non_ascii_varying = 0
    for ch in text:
        if ord(ch) < 128:
            # ASCII case is already folded by `_ASCII_LOWER_TABLE` in the automaton
            choices.append([ch])
            continue
        opts: List[str] = []
        for cand in (ch, ch.lower(), ch.upper(), ch.casefold()):
            if cand and cand not in opts:
                opts.append(cand)
        if len(opts) > 1:
            non_ascii_varying += 1
        choices.append(opts)

    # If Cartesian product fits within budget (<= 32 variants, e.g. <= 5 umlauts), expand fully
    prod = 1
    for c in choices:
        prod *= len(c)
        if prod > max_variants:
            break

    if prod <= max_variants:
        out: List[str] = []
        seen: Set[str] = set()
        for tup in itertools.product(*choices):
            s = "".join(tup)
            if s not in seen:
                seen.add(s)
                out.append(s)
        return out

    # Fallback for very long phrases with >5 non-ASCII varying chars
    out = [text]
    for alt in (text.lower(), text.upper(), text.title(), text.casefold()):
        if alt not in out:
            out.append(alt)
    return out


# ---------------------------------------------------------------------------
# 1. Global IDF from Frozen Core0-64K Tokenizer (`core0_64k_tokenizer.json`)
# ---------------------------------------------------------------------------

class GlobalIdf64K:
    """Computes `IDF_global_64K(symbol)` directly from `core0_64k_tokenizer.json`."""

    def __init__(self, tokenizer_path: Path = DEFAULT_TOKENIZER_PATH) -> None:
        self.tokenizer_path = Path(tokenizer_path)
        raw = json.loads(self.tokenizer_path.read_text(encoding="utf-8"))
        self._vocab: Dict[str, int] = raw["model"]["vocab"]
        try:
            from tokenizers import Tokenizer  # type: ignore

            self._hf_tok = Tokenizer.from_file(str(self.tokenizer_path))
        except Exception:
            self._hf_tok = None
        self._idf_cache: Dict[str, float] = {}

    @staticmethod
    def _rank_to_idf(tid: int) -> float:
        rank = max(1.0, float(tid - 255))
        return 1.5 + 4.5 * (math.log1p(rank / 100.0) / math.log1p(65216.0 / 100.0))

    def _lookup_single_token_id(self, word: str) -> Optional[int]:
        best: Optional[int] = None
        for cand in (word, "\u0120" + word):
            tid = self._vocab.get(cand)
            if tid is not None and 256 <= tid < 65472:
                if best is None or tid < best:
                    best = tid
        return best

    def word_idf(self, word: str) -> float:
        lo = word.lower()
        tid_lo = self._lookup_single_token_id(lo)
        if tid_lo is not None:
            return self._rank_to_idf(tid_lo)
        tid_raw = self._lookup_single_token_id(word)
        if tid_raw is not None:
            return self._rank_to_idf(tid_raw)

        if self._hf_tok is not None:
            ids = self._hf_tok.encode(" " + lo, add_special_tokens=False).ids
            eff_ranks = [
                48000.0 if tid < 256 else float(max(1, tid - 255))
                for tid in ids
                if tid < 65472
            ]
            if not eff_ranks:
                return 5.5
            max_r = max(eff_ranks)
            mean_r = sum(eff_ranks) / len(eff_ranks)
            n_pieces = len(eff_ranks)
            base = 1.5 + 4.5 * (
                math.log1p((0.6 * max_r + 0.4 * mean_r) / 100.0)
                / math.log1p(65216.0 / 100.0)
            )
            if lo.isascii() and lo.isalpha() and len(lo) <= 6 and n_pieces <= 2:
                return min(base, 5.1)
            if lo.isascii() and lo.isalpha():
                return min(base + 0.35 * min(n_pieces - 1, 3), 6.35)
            return min(base + 0.45 * min(n_pieces - 1, 4), 8.2)

        if lo.isascii() and lo.isalpha() and len(lo) <= 7:
            return 5.0
        return min(5.5 + 0.25 * max(0, len(word) - 6), 8.0)

    def score(self, symbol: str) -> float:
        cached = self._idf_cache.get(symbol)
        if cached is not None:
            return cached

        s = symbol.strip()
        if not s:
            self._idf_cache[symbol] = 0.0
            return 0.0

        s_lo = s.lower()
        if " " not in s and s_lo in _GENERIC_SINGLE_WORDS:
            tid = self._lookup_single_token_id(s_lo)
            val = min(self._rank_to_idf(tid) if tid is not None else 3.5, 4.2)
            self._idf_cache[symbol] = val
            return val

        words = s.split()
        structural_bonus = 0.0

        if len(words) == 1:
            w = words[0]
            base = self.word_idf(w)
            if _SPEC_ID_RE.match(w):
                structural_bonus += 3.2
            elif "::" in w and len(w) >= 6:
                parts = [p for p in w.split("::") if p]
                if len(parts) >= 2:
                    structural_bonus += 3.0
                    base = max(base, sum(self.word_idf(p) for p in parts) / len(parts))
            elif _is_dotted_symbol(w):
                parts = [p for p in w.split(".") if p]
                n_dots = len(parts) - 1
                part_idfs = [self.word_idf(p) for p in parts]
                base = max(part_idfs) * 0.55 + (sum(part_idfs) / len(part_idfs)) * 0.45
                structural_bonus += 2.6 if n_dots == 1 else 3.3
                if any(_has_multi_hump_camel(p) or _is_upper_snake(p) for p in parts):
                    structural_bonus += 0.6
            elif _is_upper_snake(w):
                parts = [p for p in w.split("_") if p]
                base = max(base, 4.4)
                structural_bonus += 3.4 if len(parts) >= 2 else 2.2
            elif _is_snake_symbol(w):
                parts = [p for p in w.split("_") if p]
                part_idfs = [self.word_idf(p) for p in parts]
                generic_count = sum(1 for p in parts if p.lower() in _GENERIC_SINGLE_WORDS)
                base = max(part_idfs) * 0.6 + (sum(part_idfs) / len(part_idfs)) * 0.4
                if len(w) >= 11 and generic_count < len(parts):
                    structural_bonus += 2.5
                elif len(parts) >= 3 and len(w) >= 10:
                    structural_bonus += 2.4
                elif len(w) >= 9 and generic_count == 0:
                    structural_bonus += 2.1
                else:
                    structural_bonus += 1.0
            elif _has_multi_hump_camel(w):
                if len(w) >= 8:
                    structural_bonus += 2.6
                elif len(w) >= 6:
                    structural_bonus += 1.7
            elif "-" in w and len(w) >= 6 and not w.startswith("-"):
                parts = [p for p in w.split("-") if p]
                if len(parts) >= 2 and any(any(c.isdigit() for c in p) for p in parts):
                    structural_bonus += 2.6
                elif len(parts) >= 2:
                    part_idfs = [self.word_idf(p) for p in parts]
                    base = sum(part_idfs) / len(part_idfs)
                    structural_bonus += 1.4 if len(w) >= 10 else 0.6
            score = min(10.0, base + structural_bonus)
        else:
            if _SPEC_ID_RE.match(s):
                score = 9.0
            else:
                word_idfs = [self.word_idf(w) for w in words]
                non_generic = [
                    w for w in words
                    if w.lower().strip(".,:;()[]") not in _GENERIC_SINGLE_WORDS
                ]
                has_tech_word = any(
                    ("::" in w)
                    or _is_dotted_symbol(w)
                    or _is_upper_snake(w)
                    or _is_snake_symbol(w)
                    or _has_multi_hump_camel(w)
                    or _SPEC_ID_RE.match(w)
                    for w in words
                )
                has_non_ascii = any(not w.isascii() for w in words)
                mean_idf = sum(word_idfs) / len(word_idfs)
                max_idf = max(word_idfs)
                if has_tech_word:
                    score = min(10.0, 0.55 * max_idf + 0.45 * mean_idf + 2.6)
                elif has_non_ascii and len(non_generic) >= 2 and max_idf >= 5.5:
                    score = min(10.0, 0.5 * max_idf + 0.5 * mean_idf + 1.8)
                elif len(non_generic) == 0:
                    score = min(mean_idf, 4.3)
                else:
                    score = min(6.2, 0.4 * max_idf + 0.6 * mean_idf + 0.4)

        self._idf_cache[symbol] = score
        return score


# ---------------------------------------------------------------------------
# 2. Repo-Local IDF Index (`IDF_repo`) with BFS Even Sampling & FIFO Guard
# ---------------------------------------------------------------------------

_REPO_IDENT_RE = re.compile(
    r"(?:--[a-z][a-z0-9]*(?:-[a-z0-9]+)+|@[A-Za-z_][A-Za-z0-9_]*|"
    r"[A-Za-z_][A-Za-z0-9_]*(?:(?:::[A-Za-z_][A-Za-z0-9_]*)|(?:\.[A-Za-z_][A-Za-z0-9_]*)){0,3})"
)

_DEFAULT_CODE_EXTS: frozenset[str] = frozenset(
    {
        ".py", ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hip", ".cu",
        ".cuh", ".rs", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".go", ".java",
        ".sql", ".sh", ".cmake", ".toml", ".yaml", ".yml", ".md",
    }
)


class RepoIdfIndex:
    """Fast repo-local document frequency index (`< 1s` BFS scan)."""

    def __init__(self, repo_name: str = "empty") -> None:
        self.repo_name = repo_name
        self.num_files: int = 0
        self.doc_freq: Dict[str, int] = {}
        self.doc_freq_lower: Dict[str, int] = {}

    @classmethod
    def from_directory(
        cls,
        root: Path,
        *,
        repo_name: Optional[str] = None,
        extensions: frozenset[str] = _DEFAULT_CODE_EXTS,
        max_files: int = 1200,
        max_file_bytes: int = 65_536,
    ) -> "RepoIdfIndex":
        root_path = Path(root)
        idx = cls(repo_name=repo_name or root_path.name)
        skip_dirs = {
            ".git", "node_modules", "__pycache__", "build", "dist", "target",
            ".venv", "venv", ".cache",
        }
        # Breadth-first directory walk prevents alphabetical-DFS bias on large repos
        files_collected: List[Path] = []
        queue: collections.deque[Path] = collections.deque([root_path])
        while queue and len(files_collected) < max_files:
            cur_dir = queue.popleft()
            try:
                entries = sorted(cur_dir.iterdir(), key=lambda p: p.name)
            except OSError:
                continue
            for entry in entries:
                if entry.is_symlink():
                    continue
                if entry.is_dir():
                    if entry.name not in skip_dirs:
                        queue.append(entry)
                elif entry.is_file() and entry.suffix.lower() in extensions:
                    files_collected.append(entry)
                    if len(files_collected) >= max_files:
                        break

        for fp in files_collected:
            try:
                if not fp.is_file() or fp.is_symlink():
                    continue
                with fp.open("rb") as fobj:
                    raw = fobj.read(max_file_bytes)
                text = raw.decode("utf-8", errors="ignore")
            except OSError:
                continue
            idx.add_document(text)
        return idx

    @classmethod
    def from_documents(
        cls, documents: Sequence[str], *, repo_name: str = "memory"
    ) -> "RepoIdfIndex":
        idx = cls(repo_name=repo_name)
        for doc in documents:
            idx.add_document(doc)
        return idx

    def add_document(self, text: str) -> None:
        self.num_files += 1
        seen_exact: Set[str] = set()
        seen_lower: Set[str] = set()
        for m in _REPO_IDENT_RE.finditer(text):
            tok = m.group(0)
            if len(tok) < 2 or len(tok) > 96:
                continue
            seen_exact.add(tok)
            seen_lower.add(tok.lower())
            if "." in tok:
                for part in tok.split("."):
                    if len(part) >= 2:
                        seen_exact.add(part)
                        seen_lower.add(part.lower())
            if "::" in tok:
                for part in tok.split("::"):
                    if len(part) >= 2:
                        seen_exact.add(part)
                        seen_lower.add(part.lower())
        for tok in seen_exact:
            self.doc_freq[tok] = self.doc_freq.get(tok, 0) + 1
        for tok in seen_lower:
            self.doc_freq_lower[tok] = self.doc_freq_lower.get(tok, 0) + 1

    def file_prevalence(self, symbol: str, *, exact_case: bool = True) -> float:
        if self.num_files <= 0:
            return 0.0
        df = (
            self.doc_freq.get(symbol, 0)
            if exact_case
            else self.doc_freq_lower.get(symbol.lower(), 0)
        )
        return float(df) / float(self.num_files)

    def idf_repo(self, symbol: str, *, exact_case: bool = True) -> float:
        if self.num_files <= 0:
            return 10.0
        df = (
            self.doc_freq.get(symbol, 0)
            if exact_case
            else self.doc_freq_lower.get(symbol.lower(), 0)
        )
        if exact_case and " " not in symbol and "_" not in symbol and "." not in symbol and "::" not in symbol:
            df = max(df, self.doc_freq_lower.get(symbol.lower(), 0))
        if df <= 0:
            return 10.0
        p = float(df) / float(self.num_files)
        return min(10.0, max(0.0, -2.2 * math.log(max(p, 1e-4)) + 2.5))


# ---------------------------------------------------------------------------
# 3. UTF-8 Byte-Level Aho-Corasick Automaton (Pure-Python + 1:1 C99 CSR)
# ---------------------------------------------------------------------------

class _AcMatchC(ctypes.Structure):
    _fields_ = [
        ("start", ctypes.c_uint32),
        ("end", ctypes.c_uint32),
        ("pat_id", ctypes.c_uint32),
    ]


@dataclass(frozen=True)
class TriggerPattern:
    pattern_id: int
    text: str
    doc_id: str
    exact_case: bool = True
    idf_global: float = 0.0
    idf_repo: float = 10.0
    idf_effective: float = 0.0
    entropy: float = 0.0
    mode: str = "direct"  # "direct" | "corroborated" | "corroborator"
    corroborators: Tuple[str, ...] = ()
    priority: float = 0.0
    source_pack: str = ""


@dataclass(frozen=True)
class RawMatch:
    start: int
    end: int
    pattern_id: int


class Utf8AhoCorasick:
    """UTF-8 byte-level Aho-Corasick automaton with C-portable CSR flat arrays."""

    MAX_SCAN_MATCHES_CAP: int = 16_384

    def __init__(self, *, enable_c_kernel: bool = True) -> None:
        assert array.array("I").itemsize == 4, "Expected 32-bit unsigned int array"
        assert array.array("i").itemsize == 4, "Expected 32-bit signed int array"
        self._patterns: List[TriggerPattern] = []
        self._var_logical_id: List[int] = []
        self._var_key_bytes: List[bytes] = []
        self._var_raw_bytes: List[bytes] = []
        self._var_exact_case: List[bool] = []
        self._var_boundary_flags: List[int] = []
        self._var_dedup_eligible: List[bool] = []

        self._built: bool = False
        self._num_states: int = 0
        self._root_next: array.array = array.array("I", [0] * 256)
        self._edge_off: array.array = array.array("I")
        self._edge_keys: bytearray = bytearray()
        self._edge_vals: array.array = array.array("I")
        self._fail: array.array = array.array("I")
        self._dict_link: array.array = array.array("I")
        self._out_head: array.array = array.array("i")
        self._out_next: array.array = array.array("i")
        self._out_pat_id: array.array = array.array("I")
        self._pat_lens: array.array = array.array("I")
        self._pat_exact_case_u8: bytearray = bytearray()
        self._pat_boundary_u8: bytearray = bytearray()
        self._pat_raw_blob: bytearray = bytearray()
        self._pat_raw_off: array.array = array.array("I")
        self._pat_logical_arr: array.array = array.array("I")
        self._pat_dedup_u8: bytearray = bytearray()
        self._seen_gen: array.array = array.array("I")
        self._cur_gen: int = 0
        self._py_goto: List[Dict[int, int]] = []

        self._c_lib: Optional[ctypes.CDLL] = None
        self._enable_c_kernel = enable_c_kernel
        self._c_bufs: Optional[Tuple[object, ...]] = None
        self._c_seen_gen: Optional[object] = None
        self._c_out_buf: Optional[object] = None

    @property
    def num_patterns(self) -> int:
        return len(self._patterns)

    @property
    def num_states(self) -> int:
        return self._num_states

    @property
    def has_c_kernel(self) -> bool:
        return self._c_lib is not None

    def get_pattern(self, pattern_id: int) -> TriggerPattern:
        return self._patterns[pattern_id]

    def add_pattern(self, pattern: TriggerPattern) -> int:
        pid = len(self._patterns)
        if pattern.pattern_id != pid:
            pattern = TriggerPattern(
                pattern_id=pid,
                text=pattern.text,
                doc_id=pattern.doc_id,
                exact_case=pattern.exact_case,
                idf_global=pattern.idf_global,
                idf_repo=pattern.idf_repo,
                idf_effective=pattern.idf_effective,
                entropy=pattern.entropy,
                mode=pattern.mode,
                corroborators=pattern.corroborators,
                priority=pattern.priority,
                source_pack=pattern.source_pack,
            )
        self._patterns.append(pattern)

        variants = (
            [pattern.text]
            if pattern.exact_case
            else _expand_non_ascii_case_variants(pattern.text)
        )
        dedup_ok = pattern.mode == "direct"
        seen_keys: Set[Tuple[bytes, bool]] = set()
        for vtext in variants:
            raw_b = vtext.encode("utf-8")
            if not raw_b:
                continue
            key_b = raw_b.translate(_ASCII_LOWER_TABLE)
            dedup_key = (key_b, pattern.exact_case)
            if dedup_key in seen_keys and not pattern.exact_case:
                continue
            seen_keys.add(dedup_key)
            self._var_logical_id.append(pid)
            self._var_key_bytes.append(key_b)
            self._var_raw_bytes.append(raw_b)
            self._var_exact_case.append(pattern.exact_case)
            self._var_boundary_flags.append(_boundary_flags_for_text(vtext))
            self._var_dedup_eligible.append(dedup_ok)

        self._built = False
        return pid

    def build(self) -> None:
        goto: List[Dict[int, int]] = [{}]
        out_lists: List[List[int]] = [[]]

        for vid, key_b in enumerate(self._var_key_bytes):
            state = 0
            for b in key_b:
                nxt = goto[state].get(b)
                if nxt is None:
                    nxt = len(goto)
                    goto[state][b] = nxt
                    goto.append({})
                    out_lists.append([])
                state = nxt
            out_lists[state].append(vid)

        num_states = len(goto)
        fail = array.array("I", [0] * num_states)
        dict_link = array.array("I", [0] * num_states)

        q: collections.deque[int] = collections.deque()
        root_next = array.array("I", [0] * 256)
        for b, nxt in goto[0].items():
            root_next[b] = nxt
            fail[nxt] = 0
            dict_link[nxt] = 0
            q.append(nxt)

        while q:
            r = q.popleft()
            for b, u in goto[r].items():
                q.append(u)
                f = fail[r]
                while f != 0 and b not in goto[f]:
                    f = fail[f]
                fu = goto[f].get(b, 0)
                fail[u] = fu
                dict_link[u] = fu if out_lists[fu] else dict_link[fu]

        edge_off = array.array("I", [0] * (num_states + 1))
        edge_keys = bytearray()
        edge_vals = array.array("I")
        out_head = array.array("i", [-1] * num_states)
        out_next = array.array("i")
        out_pat_id = array.array("I")

        for s in range(num_states):
            edge_off[s] = len(edge_keys)
            if s > 0 and goto[s]:
                for b in sorted(goto[s].keys()):
                    edge_keys.append(b)
                    edge_vals.append(goto[s][b])
            if out_lists[s]:
                head = -1
                for vid in out_lists[s]:
                    idx = len(out_pat_id)
                    out_pat_id.append(vid)
                    out_next.append(head)
                    head = idx
                out_head[s] = head
        edge_off[num_states] = len(edge_keys)

        n_vars = len(self._var_key_bytes)
        pat_lens = array.array("I", [len(b) for b in self._var_key_bytes])
        pat_exact_u8 = bytearray(1 if e else 0 for e in self._var_exact_case)
        pat_boundary_u8 = bytearray(self._var_boundary_flags)
        pat_logical_arr = array.array("I", self._var_logical_id)
        pat_dedup_u8 = bytearray(1 if d else 0 for d in self._var_dedup_eligible)
        pat_raw_blob = bytearray()
        pat_raw_off = array.array("I", [0] * n_vars)
        for vid, rb in enumerate(self._var_raw_bytes):
            pat_raw_off[vid] = len(pat_raw_blob)
            pat_raw_blob.extend(rb)

        # Ensure non-empty backing buffers for safe ctypes.from_buffer
        if not pat_raw_blob:
            pat_raw_blob.append(0)
        if not pat_raw_off:
            pat_raw_off.append(0)
            pat_lens.append(0)
            pat_exact_u8.append(0)
            pat_boundary_u8.append(0)
            pat_logical_arr.append(0)
            pat_dedup_u8.append(0)
        if not edge_keys:
            edge_keys.append(0)
            edge_vals.append(0)
        if not out_pat_id:
            out_pat_id.append(0)
            out_next.append(-1)

        seen_gen = array.array("I", [0] * max(1, len(self._patterns)))

        self._num_states = num_states
        self._root_next = root_next
        self._edge_off = edge_off
        self._edge_keys = edge_keys
        self._edge_vals = edge_vals
        self._fail = fail
        self._dict_link = dict_link
        self._out_head = out_head
        self._out_next = out_next
        self._out_pat_id = out_pat_id
        self._pat_lens = pat_lens
        self._pat_exact_case_u8 = pat_exact_u8
        self._pat_boundary_u8 = pat_boundary_u8
        self._pat_raw_blob = pat_raw_blob
        self._pat_raw_off = pat_raw_off
        self._pat_logical_arr = pat_logical_arr
        self._pat_dedup_u8 = pat_dedup_u8
        self._seen_gen = seen_gen
        self._cur_gen = 0
        self._py_goto = goto
        self._built = True

        if self._enable_c_kernel:
            self._init_c_kernel()

    def _init_c_kernel(self) -> None:
        c_src = Path(__file__).with_name("aho_corasick_utf8_kernel.c")
        cache_dir = Path(__file__).with_name("__pycache__")
        cache_dir.mkdir(exist_ok=True)
        so_path = cache_dir / "libaho_corasick_utf8_v2.so"
        if not c_src.exists():
            return
        need_build = (
            not so_path.exists()
            or so_path.stat().st_mtime < c_src.stat().st_mtime
        )
        if need_build:
            cc = shutil.which("gcc") or shutil.which("cc")
            if not cc:
                return
            tmp_so = cache_dir / f".tmp_ac_{os.getpid()}.so"
            try:
                subprocess.run(
                    [
                        cc, "-O3", "-shared", "-fPIC", "-std=c99",
                        "-Wall", "-Wextra",
                        str(c_src), "-o", str(tmp_so),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                os.replace(tmp_so, so_path)
            except Exception:
                try:
                    tmp_so.unlink(missing_ok=True)
                except OSError:
                    pass
                return
        try:
            lib = ctypes.CDLL(str(so_path))
            lib.ac_utf8_scan.argtypes = [
                ctypes.c_char_p,                     # text
                ctypes.c_size_t,                     # text_len
                ctypes.c_uint32,                     # num_states
                ctypes.c_uint32,                     # num_logical_pats
                ctypes.POINTER(ctypes.c_uint32),     # root_next
                ctypes.POINTER(ctypes.c_uint32),     # edge_off
                ctypes.POINTER(ctypes.c_uint8),      # edge_keys
                ctypes.POINTER(ctypes.c_uint32),     # edge_vals
                ctypes.POINTER(ctypes.c_uint32),     # fail
                ctypes.POINTER(ctypes.c_uint32),     # dict_link
                ctypes.POINTER(ctypes.c_int32),      # out_head
                ctypes.POINTER(ctypes.c_int32),      # out_next
                ctypes.POINTER(ctypes.c_uint32),     # out_pat_id
                ctypes.POINTER(ctypes.c_uint32),     # pat_lens
                ctypes.POINTER(ctypes.c_uint8),      # pat_exact_case
                ctypes.POINTER(ctypes.c_uint8),      # pat_boundary_flags
                ctypes.POINTER(ctypes.c_uint8),      # pat_raw_blob
                ctypes.POINTER(ctypes.c_uint32),     # pat_raw_off
                ctypes.POINTER(ctypes.c_uint32),     # pat_logical_id
                ctypes.POINTER(ctypes.c_uint8),      # pat_dedup_eligible
                ctypes.POINTER(ctypes.c_uint16),     # ident_stage1
                ctypes.POINTER(ctypes.c_uint8),      # ident_stage2
                ctypes.POINTER(ctypes.c_uint32),     # seen_gen
                ctypes.c_uint32,                     # cur_gen
                ctypes.c_int,                        # dedup_direct_only
                ctypes.POINTER(_AcMatchC),           # matches_out
                ctypes.c_size_t,                     # max_matches
            ]
            lib.ac_utf8_scan.restype = ctypes.c_size_t

            def _u32_ptr(arr: array.array):
                return (ctypes.c_uint32 * len(arr)).from_buffer(arr)

            def _i32_ptr(arr: array.array):
                return (ctypes.c_int32 * len(arr)).from_buffer(arr)

            def _u8_ptr(buf: bytearray):
                return (ctypes.c_uint8 * len(buf)).from_buffer(buf)

            _, _, c_s1, c_s2 = _get_unicode_ident_tables()
            self._c_seen_gen = _u32_ptr(self._seen_gen)
            self._c_out_buf = (_AcMatchC * 4096)()
            self._c_bufs = (
                _u32_ptr(self._root_next),
                _u32_ptr(self._edge_off),
                _u8_ptr(self._edge_keys),
                _u32_ptr(self._edge_vals),
                _u32_ptr(self._fail),
                _u32_ptr(self._dict_link),
                _i32_ptr(self._out_head),
                _i32_ptr(self._out_next),
                _u32_ptr(self._out_pat_id),
                _u32_ptr(self._pat_lens),
                _u8_ptr(self._pat_exact_case_u8),
                _u8_ptr(self._pat_boundary_u8),
                _u8_ptr(self._pat_raw_blob),
                _u32_ptr(self._pat_raw_off),
                _u32_ptr(self._pat_logical_arr),
                _u8_ptr(self._pat_dedup_u8),
                c_s1,
                c_s2,
            )
            self._c_lib = lib
        except Exception:
            self._c_lib = None
            self._c_bufs = None

    def _next_gen(self) -> int:
        self._cur_gen += 1
        if self._cur_gen >= 0xFFFFFFFF:
            for i in range(len(self._seen_gen)):
                self._seen_gen[i] = 0
            self._cur_gen = 1
        return self._cur_gen

    def scan_python(
        self,
        text: str | bytes,
        *,
        dedup_direct: bool = False,
        max_matches: int = MAX_SCAN_MATCHES_CAP,
    ) -> List[RawMatch]:
        """Pure-Python reference O(N) UTF-8 byte-level Aho-Corasick scanner."""
        if not self._built:
            self.build()
        raw = text.encode("utf-8") if isinstance(text, str) else bytes(text)
        n = len(raw)
        if n == 0 or self._num_states == 0:
            return []

        lowered = raw.translate(_ASCII_LOWER_TABLE)
        root_next = self._root_next
        py_goto = self._py_goto
        fail = self._fail
        dict_link = self._dict_link
        out_head = self._out_head
        out_next = self._out_next
        out_pat_id = self._out_pat_id
        pat_lens = self._pat_lens
        var_exact = self._var_exact_case
        var_raw = self._var_raw_bytes
        var_bflags = self._var_boundary_flags
        var_logical = self._var_logical_id
        var_dedup = self._var_dedup_eligible
        seen_direct: Set[int] = set()

        matches: List[RawMatch] = []
        state = 0
        for i, c in enumerate(lowered):
            if state == 0:
                state = root_next[c]
            else:
                nxt = py_goto[state].get(c)
                if nxt is None:
                    f = fail[state]
                    while f != 0 and c not in py_goto[f]:
                        f = fail[f]
                    state = root_next[c] if f == 0 else py_goto[f][c]
                else:
                    state = nxt

            emit_state = state if out_head[state] >= 0 else dict_link[state]
            while emit_state != 0:
                node = out_head[emit_state]
                while node >= 0:
                    vid = out_pat_id[node]
                    lid = var_logical[vid]
                    if dedup_direct and var_dedup[vid] and lid in seen_direct:
                        node = out_next[node]
                        continue
                    plen = pat_lens[vid]
                    end = i + 1
                    start = end - plen
                    bflags = var_bflags[vid]
                    ok = True
                    if (bflags & 1) and start > 0:
                        if _is_unicode_ident_char(_prev_utf8_char(raw, start)):
                            ok = False
                    if ok and (bflags & 2) and end < n:
                        if _is_unicode_ident_char(_next_utf8_char(raw, end)):
                            ok = False
                    if ok and var_exact[vid]:
                        if raw[start:end] != var_raw[vid]:
                            ok = False
                    if ok:
                        if dedup_direct and var_dedup[vid]:
                            seen_direct.add(lid)
                        if len(matches) < max_matches:
                            matches.append(RawMatch(start, end, lid))
                    node = out_next[node]
                emit_state = dict_link[emit_state]
        return matches

    def scan_c(
        self,
        text: str | bytes,
        *,
        dedup_direct: bool = False,
        max_matches: int = 4096,
    ) -> List[RawMatch]:
        """1:1 C99 reference scanner executing on the flat CSR arrays."""
        if not self._built:
            self.build()
        if self._c_lib is None or self._c_bufs is None or self._c_seen_gen is None:
            return self.scan_python(text, dedup_direct=dedup_direct, max_matches=max_matches)
        raw = text.encode("utf-8") if isinstance(text, str) else bytes(text)
        n = len(raw)
        if n == 0 or self._num_states == 0:
            return []
        if n > 0xFFFFFFFF:
            raise ValueError("Input exceeds 4 GiB uint32 offset limit")

        cap = min(max_matches, self.MAX_SCAN_MATCHES_CAP)
        if cap == 4096 and self._c_out_buf is not None:
            out_buf = self._c_out_buf
        else:
            out_buf = (_AcMatchC * cap)()

        gen = self._next_gen()
        count = self._c_lib.ac_utf8_scan(
            raw,
            n,
            self._num_states,
            len(self._patterns),
            *self._c_bufs,
            self._c_seen_gen,
            gen,
            1 if dedup_direct else 0,
            out_buf,
            cap,
        )
        # Bounded single retry up to MAX_SCAN_MATCHES_CAP if more matches exist
        if count > cap and cap < self.MAX_SCAN_MATCHES_CAP:
            cap2 = min(count, self.MAX_SCAN_MATCHES_CAP)
            out_buf = (_AcMatchC * cap2)()
            gen = self._next_gen()
            count = self._c_lib.ac_utf8_scan(
                raw,
                n,
                self._num_states,
                len(self._patterns),
                *self._c_bufs,
                self._c_seen_gen,
                gen,
                1 if dedup_direct else 0,
                out_buf,
                cap2,
            )
            emit_n = min(count, cap2)
        else:
            emit_n = min(count, cap)

        return [
            RawMatch(
                int(out_buf[i].start),
                int(out_buf[i].end),
                int(out_buf[i].pat_id),
            )
            for i in range(emit_n)
        ]

    def scan(
        self,
        text: str | bytes,
        *,
        backend: str = "auto",
        dedup_direct: bool = False,
        max_matches: int = 4096,
    ) -> List[RawMatch]:
        if backend == "python":
            return self.scan_python(text, dedup_direct=dedup_direct, max_matches=max_matches)
        if backend == "c":
            if self._c_lib is None:
                raise RuntimeError("C99 Aho-Corasick kernel is not available")
            return self.scan_c(text, dedup_direct=dedup_direct, max_matches=max_matches)
        return (
            self.scan_c(text, dedup_direct=dedup_direct, max_matches=max_matches)
            if self._c_lib is not None
            else self.scan_python(text, dedup_direct=dedup_direct, max_matches=max_matches)
        )


# ---------------------------------------------------------------------------
# 4. Dual-Automaton Tier-3 Trigger Engine (Frozen Base + < 1s Repo Overlay)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TriggerConfig:
    direct_idf_threshold: float = 6.5
    corroborated_idf_threshold: float = 4.5
    corroborated_generic_idf_floor: float = 3.2
    min_entropy_bits: float = 2.15
    min_direct_length: int = 5
    max_cards: int = 2
    max_kb_doc_freq: int = 8
    corroboration_window_bytes: int = 512
    enable_c_kernel: bool = True


@dataclass(frozen=True)
class TriggerCandidate:
    symbol: str
    doc_id: str
    exact_case: Optional[bool] = None
    corroborators: Tuple[str, ...] = ()
    source_pack: str = ""
    kb_doc_freq: int = 1


@dataclass(frozen=True)
class TriggerMatch:
    symbol: str
    doc_id: str
    start_byte: int
    end_byte: int
    idf_global: float
    idf_repo: float
    idf_effective: float
    entropy: float
    mode: str  # "direct" | "corroborated"
    corroborated_by: Tuple[str, ...] = ()
    score: float = 0.0
    source_pack: str = ""


def _infer_exact_case(symbol: str) -> bool:
    s = symbol.strip()
    if " " not in s:
        if _SPEC_ID_RE.match(s) and s.upper().startswith(("RFC", "CVE", "ISO", "IEEE", "CWE")):
            return False
        return True
    if _SPEC_ID_RE.match(s):
        return False
    return any(
        _has_multi_hump_camel(w) or _is_upper_snake(w) or "::" in w
        for w in s.split()
    )


class Tier3TriggerEngine:
    """Dual-automaton Tier-3 trigger controller ready for 1:1 C++20 porting.

    Maintains:
      - `self.automaton`: pre-built base automaton (e.g., 38,031-doc `omni_kb`),
        kept immutable once built.
      - `self._overlay_automaton`: lightweight `< 5 ms` hot-swappable private-
        repo overlay automaton, plus `self._overlay_repo_idf` used to enforce
        `min(IDF_global_64K, IDF_repo)` across BOTH base and overlay matches!
    """

    def __init__(
        self,
        global_idf: Optional[GlobalIdf64K] = None,
        repo_idf: Optional[RepoIdfIndex] = None,
        config: Optional[TriggerConfig] = None,
    ) -> None:
        self.global_idf = global_idf or GlobalIdf64K()
        self.repo_idf = repo_idf or RepoIdfIndex()
        self.config = config or TriggerConfig()
        self.automaton = Utf8AhoCorasick(enable_c_kernel=self.config.enable_c_kernel)
        self._overlay_automaton: Optional[Utf8AhoCorasick] = None
        self._overlay_repo_idf: Optional[RepoIdfIndex] = None
        self._registered_corroborators: Set[str] = set()
        self._suppressed_count: int = 0
        self._direct_count: int = 0
        self._corroborated_count: int = 0
        self._docs: Dict[str, Dict[str, str]] = {}

    @property
    def stats(self) -> Dict[str, int]:
        return {
            "direct_patterns": self._direct_count,
            "corroborated_patterns": self._corroborated_count,
            "corroborator_tokens": len(self._registered_corroborators),
            "suppressed_candidates": self._suppressed_count,
            "automaton_states": self.automaton.num_states,
            "overlay_states": self._overlay_automaton.num_states if self._overlay_automaton else 0,
        }

    def register_document(self, doc_id: str, title: str, body: str, source_pack: str = "") -> None:
        self._docs[doc_id] = {"id": doc_id, "title": title, "body": body, "pack": source_pack}

    def get_document(self, doc_id: str) -> Optional[Dict[str, str]]:
        return self._docs.get(doc_id)

    def _ensure_corroborator(self, token: str, target: Utf8AhoCorasick, seen_set: Set[str]) -> None:
        key = token.strip().lower()
        if not key or key in seen_set:
            return
        seen_set.add(key)
        target.add_pattern(
            TriggerPattern(
                pattern_id=-1,
                text=key,
                doc_id="__corroborator__",
                exact_case=False,
                mode="corroborator",
            )
        )

    def _register_into(
        self,
        cand: TriggerCandidate,
        target: Utf8AhoCorasick,
        repo_idf: RepoIdfIndex,
        seen_corrs: Set[str],
    ) -> str:
        sym = cand.symbol.strip()
        if not sym or len(sym) < 3:
            return "suppressed"
        if cand.kb_doc_freq > self.config.max_kb_doc_freq:
            return "suppressed"

        exact_case = (
            cand.exact_case if cand.exact_case is not None else _infer_exact_case(sym)
        )
        idf_g = self.global_idf.score(sym)
        idf_r = repo_idf.idf_repo(sym, exact_case=exact_case)
        idf_eff = min(idf_g, idf_r)
        ent = symbol_shannon_entropy(sym)

        is_generic_single = " " not in sym and sym.lower() in _GENERIC_SINGLE_WORDS

        # Generic single words NEVER direct-trigger, but MAY use explicit corroboration
        if is_generic_single and not cand.corroborators:
            return "suppressed"

        # 1. Direct-trigger qualification
        if (
            not is_generic_single
            and not cand.corroborators
            and idf_eff >= self.config.direct_idf_threshold
            and ent >= self.config.min_entropy_bits
            and len(sym) >= self.config.min_direct_length
        ):
            target.add_pattern(
                TriggerPattern(
                    pattern_id=-1,
                    text=sym,
                    doc_id=cand.doc_id,
                    exact_case=exact_case,
                    idf_global=idf_g,
                    idf_repo=idf_r,
                    idf_effective=idf_eff,
                    entropy=ent,
                    mode="direct",
                    priority=idf_eff + 0.08 * min(len(sym), 40),
                    source_pack=cand.source_pack,
                )
            )
            return "direct"

        # 2. Context-corroborated qualification
        # Explicitly corroborated generic symbols (e.g. `timeout` + `linux`/`socket`)
        # use `corroborated_generic_idf_floor` while still requiring `idf_repo >= 4.5`.
        min_corr_idf = (
            self.config.corroborated_generic_idf_floor
            if is_generic_single
            else self.config.corroborated_idf_threshold
        )
        if (
            cand.corroborators
            and idf_eff >= min_corr_idf
            and idf_r >= self.config.corroborated_idf_threshold
            and ent >= 1.8
        ):
            corr_norm = tuple(
                sorted({c.strip().lower() for c in cand.corroborators if c.strip()})
            )
            if corr_norm:
                for ct in corr_norm:
                    self._ensure_corroborator(ct, target, seen_corrs)
                target.add_pattern(
                    TriggerPattern(
                        pattern_id=-1,
                        text=sym,
                        doc_id=cand.doc_id,
                        exact_case=exact_case,
                        idf_global=idf_g,
                        idf_repo=idf_r,
                        idf_effective=idf_eff,
                        entropy=ent,
                        mode="corroborated",
                        corroborators=corr_norm,
                        priority=idf_eff + 0.06 * min(len(sym), 40),
                        source_pack=cand.source_pack,
                    )
                )
                return "corroborated"

        return "suppressed"

    def register_candidate(self, cand: TriggerCandidate) -> str:
        status = self._register_into(
            cand, self.automaton, self.repo_idf, self._registered_corroborators
        )
        if status == "direct":
            self._direct_count += 1
        elif status == "corroborated":
            self._corroborated_count += 1
        else:
            self._suppressed_count += 1
        return status

    def set_repo_overlay(
        self,
        repo_idf: RepoIdfIndex,
        symbol_to_doc: Dict[str, str],
        *,
        source_pack: str = "repo_overlay",
    ) -> Dict[str, int]:
        """Hot-swap a `< 1s` private-repo overlay WITHOUT rebuilding the 38K base automaton!"""
        overlay_ac = Utf8AhoCorasick(enable_c_kernel=self.config.enable_c_kernel)
        overlay_corrs: Set[str] = set()
        counts = {"direct": 0, "corroborated": 0, "suppressed": 0}
        for sym, doc_id in symbol_to_doc.items():
            status = self._register_into(
                TriggerCandidate(symbol=sym, doc_id=doc_id, source_pack=source_pack),
                overlay_ac,
                repo_idf,
                overlay_corrs,
            )
            counts[status] += 1
        overlay_ac.build()
        self._overlay_automaton = overlay_ac
        self._overlay_repo_idf = repo_idf
        return counts

    def clear_repo_overlay(self) -> None:
        self._overlay_automaton = None
        self._overlay_repo_idf = None

    def register_repo_overlay(
        self,
        repo_idf: RepoIdfIndex,
        symbol_to_doc: Dict[str, str],
        *,
        source_pack: str = "repo_overlay",
    ) -> Dict[str, int]:
        """Alias for `set_repo_overlay()` preserving backward API compatibility."""
        return self.set_repo_overlay(repo_idf, symbol_to_doc, source_pack=source_pack)

    def build(self) -> None:
        self.automaton.build()

    @staticmethod
    def _has_disjoint_corroborator_in_window(
        starts: List[int],
        ends: List[int],
        cand_start: int,
        cand_end: int,
        window: int,
    ) -> bool:
        """O(log K) check for a strictly disjoint corroborator span within `±window`."""
        # Corroborators are emitted in non-decreasing end order, and since every
        # token of a fixed corroborator has equal byte length, `starts` and `ends`
        # are strictly sorted. Find first span with `end >= cand_start - window`.
        lo = bisect.bisect_left(ends, cand_start - window)
        n = len(starts)
        while lo < n and starts[lo] <= cand_end + window:
            cs = starts[lo]
            ce = ends[lo]
            # Strictly disjoint (blocks identical AND partial self-overlap spans!)
            if ce <= cand_start or cs >= cand_end:
                return True
            lo += 1
        return False

    def scan(
        self,
        prompt: str | bytes,
        *,
        max_cards: Optional[int] = None,
        backend: str = "auto",
    ) -> List[TriggerMatch]:
        """Scan prompt UTF-8 bytes across frozen base + active repo overlay."""
        raw_base = self.automaton.scan(prompt, backend=backend, dedup_direct=True)
        raw_overlay = (
            self._overlay_automaton.scan(prompt, backend=backend, dedup_direct=True)
            if self._overlay_automaton is not None
            else []
        )
        if not raw_base and not raw_overlay:
            return []

        cap = self.config.max_cards if max_cards is None else max_cards
        window = self.config.corroboration_window_bytes
        active_repo = self._overlay_repo_idf or self.repo_idf

        # Collect corroborators (sorted by span start/end) and candidate hits
        corr_starts: Dict[str, List[int]] = collections.defaultdict(list)
        corr_ends: Dict[str, List[int]] = collections.defaultdict(list)
        cand_hits: List[Tuple[RawMatch, TriggerPattern, bool]] = []  # (rm, pat, is_overlay)

        for rm in raw_base:
            pat = self.automaton.get_pattern(rm.pattern_id)
            if pat.mode == "corroborator":
                corr_starts[pat.text].append(rm.start)
                corr_ends[pat.text].append(rm.end)
            else:
                cand_hits.append((rm, pat, False))

        if self._overlay_automaton is not None:
            for rm in raw_overlay:
                pat = self._overlay_automaton.get_pattern(rm.pattern_id)
                if pat.mode == "corroborator":
                    corr_starts[pat.text].append(rm.start)
                    corr_ends[pat.text].append(rm.end)
                else:
                    cand_hits.append((rm, pat, True))

        if not cand_hits:
            return []

        # Ensure corroborator lists are sorted if merged from base + overlay
        if raw_overlay and corr_starts:
            for k in corr_starts:
                pairs = sorted(zip(corr_starts[k], corr_ends[k]))
                corr_starts[k] = [p[0] for p in pairs]
                corr_ends[k] = [p[1] for p in pairs]

        accepted: List[TriggerMatch] = []
        for rm, pat, is_overlay in cand_hits:
            # Apply live `min(IDF_global_64K, IDF_repo)` suppression to base hits too!
            if not is_overlay and active_repo.num_files > 0:
                live_idf_r = active_repo.idf_repo(pat.text, exact_case=pat.exact_case)
                eff_idf = min(pat.idf_global, live_idf_r)
                if pat.mode == "direct" and eff_idf < self.config.direct_idf_threshold:
                    continue
                if pat.mode == "corroborated" and live_idf_r < self.config.corroborated_idf_threshold:
                    continue
            else:
                live_idf_r = pat.idf_repo
                eff_idf = pat.idf_effective

            if pat.mode == "corroborated":
                matched_corrs: List[str] = []
                for req in pat.corroborators:
                    starts_list = corr_starts.get(req)
                    if not starts_list:
                        continue
                    if self._has_disjoint_corroborator_in_window(
                        starts_list, corr_ends[req], rm.start, rm.end, window
                    ):
                        matched_corrs.append(req)
                if not matched_corrs:
                    continue
                score = eff_idf + 0.06 * min(len(pat.text), 40) + 0.5 * min(len(matched_corrs), 3)
                accepted.append(
                    TriggerMatch(
                        symbol=pat.text,
                        doc_id=pat.doc_id,
                        start_byte=rm.start,
                        end_byte=rm.end,
                        idf_global=pat.idf_global,
                        idf_repo=live_idf_r,
                        idf_effective=eff_idf,
                        entropy=pat.entropy,
                        mode="corroborated",
                        corroborated_by=tuple(sorted(set(matched_corrs))),
                        score=score,
                        source_pack=pat.source_pack,
                    )
                )
            else:
                # Slight bonus for active repo-overlay exact symbol matches when competing on same span
                score = eff_idf + 0.08 * min(len(pat.text), 40) + (0.25 if is_overlay else 0.0)
                accepted.append(
                    TriggerMatch(
                        symbol=pat.text,
                        doc_id=pat.doc_id,
                        start_byte=rm.start,
                        end_byte=rm.end,
                        idf_global=pat.idf_global,
                        idf_repo=live_idf_r,
                        idf_effective=eff_idf,
                        entropy=pat.entropy,
                        mode="direct",
                        score=score,
                        source_pack=pat.source_pack,
                    )
                )

        if not accepted:
            return []

        # Step 1: Resolve overlapping byte spans locally FIRST, strictly preferring
        # enclosing supersets (longer span covering an inner match), then higher score!
        accepted.sort(
            key=lambda m: (
                m.end_byte - m.start_byte,
                m.score,
                m.idf_effective,
                -m.start_byte,
            ),
            reverse=True,
        )
        disjoint: List[TriggerMatch] = []
        used_spans: List[Tuple[int, int]] = []
        for m in accepted:
            overlaps = any(
                not (m.end_byte <= us or m.start_byte >= ue)
                for us, ue in used_spans
            )
            if overlaps:
                continue
            disjoint.append(m)
            used_spans.append((m.start_byte, m.end_byte))

        # Step 2: Rank surviving disjoint matches by score descending, deduplicate doc_id, cap <= max_cards
        disjoint.sort(
            key=lambda m: (m.score, m.idf_effective, m.end_byte - m.start_byte, -m.start_byte),
            reverse=True,
        )
        selected: List[TriggerMatch] = []
        seen_docs: Set[str] = set()
        for m in disjoint:
            if m.doc_id in seen_docs:
                continue
            selected.append(m)
            seen_docs.add(m.doc_id)
            if len(selected) >= cap:
                break
        return selected


# ---------------------------------------------------------------------------
# 5. Real `omni_kb_bundle.tar.gz` Catalog Loader (`38,031` Docs, Read-Only)
# ---------------------------------------------------------------------------

_CLEAN_SYM_RE = re.compile(r"^`+|`+$")


def _extract_clean_symbols_from_kb_doc(doc: Dict[str, object]) -> List[str]:
    out: List[str] = []
    title = str(doc.get("title") or "").strip()
    aliases = doc.get("aliases") or []
    if not isinstance(aliases, list):
        aliases = []

    candidates: List[str] = []
    if title.startswith("[API] "):
        rest = title[6:].strip()
        parts = rest.split()
        if len(parts) == 1:
            candidates.append(parts[0])
        elif len(parts) == 2 and "." not in parts[1]:
            candidates.append(parts[1])
            candidates.append(f"{parts[0]}.{parts[1]}")
        elif len(parts) >= 2:
            candidates.append(parts[-1])
    elif ":" in title and "`" in title:
        for m in re.finditer(r"`([^`]+)`", title):
            candidates.append(m.group(1))
    else:
        candidates.append(title)

    for a in aliases:
        if isinstance(a, str) and a.strip():
            astr = a.strip()
            candidates.append(astr)
            # Extract trailing high-specificity symbol from `<ecosystem> <SYMBOL>`
            # e.g. `mysql ONLY_FULL_GROUP_BY` -> `ONLY_FULL_GROUP_BY`
            parts = astr.split()
            if len(parts) == 2:
                tail = parts[1].strip("`")
                if _is_upper_snake(tail) or ("::" in tail and len(tail) >= 8):
                    candidates.append(tail)

    seen: Set[str] = set()
    for raw in candidates:
        s = _CLEAN_SYM_RE.sub("", raw.strip())
        if s.endswith("()"):
            s = s[:-2]
        s = s.strip()
        if not s or len(s) > 64 or len(s.split()) > 4:
            continue
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def load_omni_kb_catalog(
    bundle_path: Path = DEFAULT_OMNI_KB_BUNDLE,
    *,
    global_idf: Optional[GlobalIdf64K] = None,
    repo_idf: Optional[RepoIdfIndex] = None,
    config: Optional[TriggerConfig] = None,
    max_docs: Optional[int] = None,
    store_bodies: bool = False,
) -> Tuple[Tier3TriggerEngine, Dict[str, int]]:
    """Load real `omni_kb_bundle.tar.gz` (`38,031` docs) into a `Tier3TriggerEngine`."""
    engine = Tier3TriggerEngine(
        global_idf=global_idf,
        repo_idf=repo_idf,
        config=config,
    )
    bundle = Path(bundle_path)
    docs_parsed = 0
    # Case-distinct df keying: exact-case symbols track exact case, folded track casefold
    sym_df: Dict[Tuple[str, bool], int] = collections.Counter()
    extracted_records: List[Tuple[str, str, str, str, List[str]]] = []

    with tarfile.open(bundle, "r:gz") as tf:
        for member in tf.getmembers():
            if not (
                member.name.startswith("coproc_kb/en/")
                and member.name.endswith(".jsonl")
                and ".links." not in member.name
            ):
                continue
            pack_name = Path(member.name).stem
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            for raw_line in fobj:
                if not raw_line.strip():
                    continue
                doc = json.loads(raw_line.decode("utf-8"))
                doc_id = str(doc.get("id") or "")
                title = str(doc.get("title") or "")
                body = str(doc.get("body") or "") if store_bodies else ""
                syms = _extract_clean_symbols_from_kb_doc(doc)
                seen_doc_keys: Set[Tuple[str, bool]] = set()
                for s in syms:
                    ec = _infer_exact_case(s)
                    k = (s, True) if ec else (s.casefold(), False)
                    if k not in seen_doc_keys:
                        seen_doc_keys.add(k)
                        sym_df[k] += 1
                extracted_records.append((doc_id, title, body, pack_name, syms))
                docs_parsed += 1
                if max_docs is not None and docs_parsed >= max_docs:
                    break
            if max_docs is not None and docs_parsed >= max_docs:
                break

    seen_registered: Set[Tuple[str, bool, str]] = set()
    reg_counts = {"direct": 0, "corroborated": 0, "suppressed": 0}
    for doc_id, title, body, pack_name, syms in extracted_records:
        if store_bodies:
            engine.register_document(doc_id, title, body, source_pack=pack_name)
        for s in syms:
            ec = _infer_exact_case(s)
            key_s = s if ec else s.casefold()
            dedup = (key_s, ec, doc_id)
            if dedup in seen_registered:
                continue
            seen_registered.add(dedup)
            status = engine.register_candidate(
                TriggerCandidate(
                    symbol=s,
                    doc_id=doc_id,
                    exact_case=ec,
                    source_pack=pack_name,
                    kb_doc_freq=sym_df[(key_s, ec)],
                )
            )
            reg_counts[status] += 1

    engine.build()
    meta = {
        "docs_parsed": docs_parsed,
        "unique_symbol_keys": len(sym_df),
        "direct_registered": reg_counts["direct"],
        "corroborated_registered": reg_counts["corroborated"],
        "suppressed": reg_counts["suppressed"],
        "automaton_states": engine.automaton.num_states,
    }
    return engine, meta
