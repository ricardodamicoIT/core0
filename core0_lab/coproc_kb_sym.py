#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Core 0 Read-Only `kb.*` and `sym.*` Namespaces for `<c>` Coprocessor REPL.

Provides:
  1. Mandatory `Gate E2` Security Pipe (`sanitize_coproc_text` / `sanitize_coproc_value`)
     backed by `core0_lab/tier3_trigger/delimiter_sanitizer.py` and the unmodified
     `core0_64k_tokenizer.json` control-token gate (`65,472..65,535`).
  2. Read-only `KBNamespace` (`kb.search`, `kb.get`, `kb.links`) backed by either
     the offline 38,031-doc `omni_kb_bundle.tar.gz` (lazy-loaded & cached in RAM)
     or any custom pack KB directory / JSONL file, with deterministic sub-ms BM25.
  3. Read-only `SymNamespace` (`sym.find`, `sym.sig`, `sym.callers`, `sym.imports`)
     for static Python / C++ / Rust / TypeScript codebase indexing with strict
     symlink-escape and path-traversal rejection.
"""
from __future__ import annotations

import ast
import heapq
import json
import math
import os
import re
import sys
import tarfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

# Import Gate E2 delimiter sanitizer cleanly regardless of import root.
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from tier3_trigger import delimiter_sanitizer as _gate_e2  # noqa: E402

SecurityViolationError = _gate_e2.SecurityViolationError
DEFAULT_TOKENIZER_PATH = _gate_e2.DEFAULT_TOKENIZER_PATH

# Default locations searched for the real 38,031-doc offline omni_kb bundle.
DEFAULT_KB_BUNDLE_CANDIDATES: Tuple[Path, ...] = (
    Path("/srv/ai/radiance-omni-github/data/coproc_kb/omni_kb_bundle.tar.gz"),
    _REPO_ROOT / "omni" / "data" / "coproc_kb" / "omni_kb_bundle.tar.gz",
)

KB_HELPER_NAMES: frozenset[str] = frozenset({"search", "get", "links"})
SYM_HELPER_NAMES: frozenset[str] = frozenset({"find", "sig", "callers", "imports"})

DEFAULT_KB_GET_MAX_CHARS = 400
HARD_KB_GET_MAX_CHARS = 2000
MAX_KB_SEARCH_TOP = 20
MAX_KB_SEARCH_LINKS = 8
MAX_SYM_RESULTS = 20
MAX_SYM_SNIPPET_CHARS = 160
MAX_SYM_SIG_CHARS = 300
MAX_SYM_FILE_BYTES = 512 * 1024
MAX_SYM_FILES = 10_000
MAX_SYM_REGEX_LINE_LEN = 1024
MAX_KB_MEMBER_BYTES = 128 * 1024 * 1024
MAX_KB_TOTAL_BYTES = 512 * 1024 * 1024
MAX_KB_LINE_BYTES = 256 * 1024
MAX_KB_BODY_CHARS = 65_536
MAX_KB_DOCS = 200_000
MAX_KB_QUERY_TERMS = 64

_TRAILING_UNCLOSED_DELIM_RE = re.compile(r"(?:<[A-Za-z0-9/_|:-]*|[=|]+)$")


# ---------------------------------------------------------------------------
# Mandatory Gate E2 Security Pipe
# ---------------------------------------------------------------------------

def sanitize_coproc_text(
    text: str,
    *,
    max_chars: Optional[int] = None,
    escape_arrow: bool = True,
    tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
) -> str:
    """Pass untrusted text through Gate E2 (`delimiter_sanitizer.py`) fail-closed.

    Guarantees:
      - Zero unauthorized `Core0 Bus ABI v1` control token IDs (`65,472..65,535`)
        under the unmodified `core0_64k_tokenizer.json` tokenizer.
      - Zero `</c>`, `<c>`, `<tool_call>`, `<kb_ref>`, `<|im_end|>`, or `=>`
        delimiter breakouts (including Unicode homoglyphs, bidi, ZWS, NFD floods).
      - Hard length bound `<= max_chars` when requested, re-verified AFTER truncation
        so truncation can never expose a partial tag or control token.
    """
    if not isinstance(text, str):
        text = str(text)
    if max_chars is not None and max_chars < 0:
        raise ValueError("max_chars must be non-negative")
    if max_chars == 0:
        return ""

    tok = _gate_e2.get_core0_tokenizer(tokenizer_path)

    # First pass through Gate E2 fixpoint sanitizer.
    vis_cap = max_chars * 2 if max_chars is not None else None
    clean, _ = _gate_e2._run_fixpoint_fail_closed(
        text, escape_arrow=escape_arrow, max_visible_chars=vis_cap
    )

    if max_chars is not None and len(clean) > max_chars:
        clean = clean[:max_chars]
        # Re-run fixpoint AFTER truncation so slicing cannot craft a partial tag/arrow.
        clean, _ = _gate_e2._run_fixpoint_fail_closed(clean, escape_arrow=escape_arrow)

    # Cryptographic control-token verification against unmodified 64K tokenizer.
    for _ in range(4):
        ids = tok.encode(clean, add_special_tokens=False).ids
        bad = [
            tid
            for tid in ids
            if _gate_e2.CONTROL_TOKEN_MIN_ID <= tid <= _gate_e2.CONTROL_TOKEN_MAX_ID
        ]
        if not bad:
            break
        clean = _gate_e2._decode_safe_spans_redacting_control(tok, ids)
        clean, _ = _gate_e2._run_fixpoint_fail_closed(clean, escape_arrow=escape_arrow)
    else:
        ids = tok.encode(clean, add_special_tokens=False).ids
        bad = [
            tid
            for tid in ids
            if _gate_e2.CONTROL_TOKEN_MIN_ID <= tid <= _gate_e2.CONTROL_TOKEN_MAX_ID
        ]
        if bad:
            raise SecurityViolationError(
                f"Gate E2 fail-closed: residual control token IDs {bad}"
            )

    # Enforce hard max_chars ceiling if redaction/escaping expanded the string.
    if max_chars is not None and len(clean) > max_chars:
        clean = clean[:max_chars]
        # Strip any trailing partial delimiter fragment created by slicing.
        clean = _TRAILING_UNCLOSED_DELIM_RE.sub("", clean)
        clean, _ = _gate_e2._run_fixpoint_fail_closed(clean, escape_arrow=escape_arrow)
        if len(clean) > max_chars:
            clean = _TRAILING_UNCLOSED_DELIM_RE.sub("", clean[:max_chars]).rstrip("[")
        ids = tok.encode(clean, add_special_tokens=False).ids
        bad = [
            tid
            for tid in ids
            if _gate_e2.CONTROL_TOKEN_MIN_ID <= tid <= _gate_e2.CONTROL_TOKEN_MAX_ID
        ]
        if bad:
            raise SecurityViolationError(
                f"Gate E2 post-truncation control token leak: {bad}"
            )
    else:
        # Also neutralize any trailing partial `<c` / `</` / `=` fragment that could
        # be reassembled across adjacent sanitized strings.
        trimmed = _TRAILING_UNCLOSED_DELIM_RE.sub("", clean)
        if trimmed != clean:
            clean = trimmed

    return clean


def sanitize_coproc_value(
    val: Any,
    *,
    max_str_chars: Optional[int] = None,
    escape_arrow: bool = True,
    tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
) -> Any:
    """Recursively sanitize every string inside returned `kb.*` / `sym.*` objects (fail-closed)."""
    if val is None or isinstance(val, (bool, int, float)):
        return val
    if isinstance(val, str):
        return sanitize_coproc_text(
            val,
            max_chars=max_str_chars,
            escape_arrow=escape_arrow,
            tokenizer_path=tokenizer_path,
        )
    if isinstance(val, (bytes, bytearray)):
        return sanitize_coproc_text(
            bytes(val).decode("utf-8", errors="replace"),
            max_chars=max_str_chars,
            escape_arrow=escape_arrow,
            tokenizer_path=tokenizer_path,
        )
    if isinstance(val, list):
        return [
            sanitize_coproc_value(
                item,
                max_str_chars=max_str_chars,
                escape_arrow=escape_arrow,
                tokenizer_path=tokenizer_path,
            )
            for item in val
        ]
    if isinstance(val, tuple):
        return tuple(
            sanitize_coproc_value(
                item,
                max_str_chars=max_str_chars,
                escape_arrow=escape_arrow,
                tokenizer_path=tokenizer_path,
            )
            for item in val
        )
    if isinstance(val, set):
        return {
            sanitize_coproc_value(
                item,
                max_str_chars=max_str_chars,
                escape_arrow=escape_arrow,
                tokenizer_path=tokenizer_path,
            )
            for item in val
        }
    if isinstance(val, frozenset):
        return frozenset(
            sanitize_coproc_value(
                item,
                max_str_chars=max_str_chars,
                escape_arrow=escape_arrow,
                tokenizer_path=tokenizer_path,
            )
            for item in val
        )
    if isinstance(val, dict):
        return {
            sanitize_coproc_value(
                k,
                max_str_chars=max_str_chars,
                escape_arrow=escape_arrow,
                tokenizer_path=tokenizer_path,
            ): sanitize_coproc_value(
                v,
                max_str_chars=max_str_chars,
                escape_arrow=escape_arrow,
                tokenizer_path=tokenizer_path,
            )
            for k, v in val.items()
        }
    # Fail closed on unknown objects: convert to str and sanitize.
    return sanitize_coproc_text(
        str(val),
        max_chars=max_str_chars,
        escape_arrow=escape_arrow,
        tokenizer_path=tokenizer_path,
    )


# ---------------------------------------------------------------------------
# Fast Read-Only Offline KB Index (BM25 + Multi-Hop Links)
# ---------------------------------------------------------------------------

_KB_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_KB_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "not", "but", "can", "use", "using", "into", "when", "will", "all", "its",
        "has", "have", "had", "you", "your", "one", "two", "more", "than", "also",
    }
)


def _tokenize_kb(text: str) -> List[str]:
    if not text:
        return []
    return _KB_TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class KBDoc:
    doc_id: str
    title: str
    pack: str
    body: str
    links: Tuple[str, ...] = ()
    aliases: Tuple[str, ...] = ()


class KBIndex:
    """Immutable in-memory BM25 + link index over an offline KB bundle or directory."""

    def __init__(self, docs: List[KBDoc], links_map: Dict[str, List[str]]) -> None:
        # Sort docs deterministically by doc_id for stable tie-breaking.
        self.docs: List[KBDoc] = []
        self.id_to_idx: Dict[str, int] = {}
        self.lower_id_to_idx: Dict[str, int] = {}
        self.exact_title_to_indices: Dict[str, List[int]] = {}

        # Merge external links_map with any inline links, preserving deterministic order.
        seen_ids: Set[str] = set()
        raw_docs_dedup: List[KBDoc] = []
        for d in docs:
            if not d.doc_id or d.doc_id in seen_ids:
                continue
            seen_ids.add(d.doc_id)
            merged_links: List[str] = []
            seen_l: Set[str] = set()
            for dst in list(d.links) + list(links_map.get(d.doc_id, [])):
                if dst and dst != d.doc_id and dst not in seen_l:
                    seen_l.add(dst)
                    merged_links.append(dst)
            raw_docs_dedup.append(
                KBDoc(
                    doc_id=d.doc_id,
                    title=d.title,
                    pack=d.pack,
                    body=d.body,
                    links=tuple(merged_links),
                    aliases=d.aliases,
                )
            )

        raw_docs_dedup.sort(key=lambda d: d.doc_id)
        self.docs = raw_docs_dedup

        # Build weighted term frequencies and BM25 postings.
        n_docs = len(self.docs)
        term_postings: Dict[str, List[Tuple[int, float]]] = {}
        doc_lens: List[float] = [0.0] * n_docs
        total_len = 0.0

        for idx, d in enumerate(self.docs):
            self.id_to_idx[d.doc_id] = idx
            lid = d.doc_id.lower()
            self.lower_id_to_idx.setdefault(lid, idx)
            if d.title:
                self.exact_title_to_indices.setdefault(d.title.strip().lower(), []).append(idx)
            for al in d.aliases:
                al_norm = al.strip().lower()
                if al_norm:
                    self.exact_title_to_indices.setdefault(al_norm, []).append(idx)

            tf: Dict[str, float] = {}
            for tok in _tokenize_kb(d.doc_id):
                tf[tok] = tf.get(tok, 0.0) + 4.0
            for tok in _tokenize_kb(d.title):
                tf[tok] = tf.get(tok, 0.0) + 3.0
            for al in d.aliases:
                for tok in _tokenize_kb(al):
                    tf[tok] = tf.get(tok, 0.0) + 2.5
            # Index first 1,600 chars of body so build stays fast & focused.
            body_toks = _tokenize_kb(d.body[:1600])
            for tok in body_toks:
                tf[tok] = tf.get(tok, 0.0) + 1.0

            dl = float(len(body_toks)) + 8.0
            doc_lens[idx] = dl
            total_len += dl
            for tok, weight in tf.items():
                plist = term_postings.get(tok)
                if plist is None:
                    term_postings[tok] = [(idx, weight)]
                else:
                    plist.append((idx, weight))

        avgdl = (total_len / n_docs) if n_docs > 0 else 1.0
        k1 = 1.5
        b = 0.75

        # Precompute exact BM25 term contributions per (term, doc) sorted descending
        # by contribution for sub-millisecond top-K retrieval across 38K+ docs.
        self.postings: Dict[str, List[Tuple[int, float]]] = {}
        for tok, raw_list in term_postings.items():
            df = len(raw_list)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            scored: List[Tuple[int, float]] = []
            for doc_idx, w_tf in raw_list:
                denom = w_tf + k1 * (1.0 - b + b * (doc_lens[doc_idx] / avgdl))
                contrib = idf * (w_tf * (k1 + 1.0)) / denom
                scored.append((doc_idx, contrib))
            # Deterministic descending contribution, ascending doc_idx tie-break.
            scored.sort(key=lambda kv: (-kv[1], kv[0]))
            self.postings[tok] = scored

    @property
    def num_docs(self) -> int:
        return len(self.docs)

    def search(self, query: str, top: int = 3) -> List[KBDoc]:
        if not self.docs:
            return []
        q_raw = query.strip()
        if not q_raw:
            return []
        q_lower = q_raw.lower()
        top = max(1, min(int(top), MAX_KB_SEARCH_TOP))

        raw_tokens = _tokenize_kb(q_lower)
        # Deduplicate preserving order; drop pure stopwords only if non-stop tokens exist.
        non_stop = [t for t in raw_tokens if t not in _KB_STOPWORDS]
        q_tokens = list(dict.fromkeys(non_stop if non_stop else raw_tokens))[:MAX_KB_QUERY_TERMS]

        scores: Dict[int, float] = {}

        # Exact ID / exact title boosts.
        exact_idx = self.id_to_idx.get(q_raw)
        if exact_idx is None:
            exact_idx = self.lower_id_to_idx.get(q_lower)
        if exact_idx is not None:
            scores[exact_idx] = scores.get(exact_idx, 0.0) + 100.0
        for tidx in self.exact_title_to_indices.get(q_lower, ()):
            scores[tidx] = scores.get(tidx, 0.0) + 50.0

        # Order query terms rarest-first so selective terms lead accumulation.
        term_lists: List[List[Tuple[int, float]]] = []
        for tok in q_tokens:
            pl = self.postings.get(tok)
            if pl:
                term_lists.append(pl)
        term_lists.sort(key=len)

        has_rare = bool(term_lists and len(term_lists[0]) <= 2000)
        for pl in term_lists:
            # Cap ultra-broad postings when a rarer query term already narrows candidates.
            limit = 600 if (has_rare and len(pl) > 1500) else 1500
            for doc_idx, contrib in pl[:limit]:
                scores[doc_idx] = scores.get(doc_idx, 0.0) + contrib

        if not scores:
            return []

        # Deterministic ranking: (-score, doc_id) via heapq.nsmallest.
        ranked = heapq.nsmallest(
            top,
            scores.items(),
            key=lambda kv: (-kv[1], self.docs[kv[0]].doc_id),
        )
        return [self.docs[idx] for idx, _ in ranked]

    def get_doc(self, doc_id: str) -> Optional[KBDoc]:
        idx = self.id_to_idx.get(doc_id)
        if idx is None:
            idx = self.lower_id_to_idx.get(doc_id.lower())
        if idx is None:
            return None
        return self.docs[idx]


def _parse_jsonl_doc_obj(obj: Dict[str, Any], default_pack: str) -> Optional[KBDoc]:
    doc_id = str(obj.get("id") or obj.get("doc_id") or "").strip()
    if not doc_id:
        return None
    title = str(obj.get("title") or "").strip()[:512]
    pack = str(obj.get("pack") or obj.get("bundle") or default_pack).strip()[:128]
    body = str(obj.get("body") or obj.get("content") or obj.get("text") or "")[:MAX_KB_BODY_CHARS]
    aliases_raw = obj.get("aliases")
    aliases_tuple: Tuple[str, ...] = ()
    if isinstance(aliases_raw, list) and aliases_raw:
        aliases_tuple = tuple(str(a).strip() for a in aliases_raw[:16] if str(a).strip())
    inline_links: List[str] = []
    raw_links = obj.get("links")
    if isinstance(raw_links, list):
        for item in raw_links:
            if isinstance(item, str) and item.strip():
                inline_links.append(item.strip())
            elif isinstance(item, dict) and item.get("dst"):
                inline_links.append(str(item["dst"]).strip())
    return KBDoc(
        doc_id=doc_id,
        title=title,
        pack=pack,
        body=body,
        links=tuple(inline_links),
        aliases=aliases_tuple,
    )


def _ingest_jsonl_stream(
    lines: Iterable[bytes],
    *,
    is_links: bool,
    default_pack: str,
    docs_out: List[KBDoc],
    links_out: Dict[str, List[str]],
    bytes_budget: Optional[List[int]] = None,
) -> None:
    for raw_line in lines:
        if len(raw_line) > MAX_KB_LINE_BYTES:
            continue
        if bytes_budget is not None:
            bytes_budget[0] += len(raw_line)
            if bytes_budget[0] > MAX_KB_TOTAL_BYTES:
                break
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        if is_links:
            src = str(obj.get("src") or "").strip()
            dst = str(obj.get("dst") or "").strip()
            if src and dst:
                links_out.setdefault(src, []).append(dst)
        else:
            if len(docs_out) >= MAX_KB_DOCS:
                break
            doc = _parse_jsonl_doc_obj(obj, default_pack)
            if doc is not None:
                docs_out.append(doc)


def _load_kb_index_from_path(source_path: Path) -> KBIndex:
    path = Path(source_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"KB path does not exist: {path}")

    docs: List[KBDoc] = []
    links_map: Dict[str, List[str]] = {}
    bytes_budget = [0]

    if path.is_file() and (path.name.endswith(".tar.gz") or path.name.endswith(".tgz")):
        with tarfile.open(path, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile() or member.size > MAX_KB_MEMBER_BYTES:
                    continue
                if bytes_budget[0] > MAX_KB_TOTAL_BYTES or len(docs) >= MAX_KB_DOCS:
                    break
                name = member.name
                if ".." in Path(name).parts or name.startswith("/"):
                    continue
                if name.endswith(".links.jsonl"):
                    f = tf.extractfile(member)
                    if f is not None:
                        _ingest_jsonl_stream(
                            f,
                            is_links=True,
                            default_pack=Path(name).stem,
                            docs_out=docs,
                            links_out=links_map,
                            bytes_budget=bytes_budget,
                        )
                elif name.endswith(".jsonl"):
                    f = tf.extractfile(member)
                    if f is not None:
                        _ingest_jsonl_stream(
                            f,
                            is_links=False,
                            default_pack=Path(name).stem,
                            docs_out=docs,
                            links_out=links_map,
                            bytes_budget=bytes_budget,
                        )
    elif path.is_file() and path.name.endswith(".jsonl"):
        if path.stat().st_size > MAX_KB_MEMBER_BYTES:
            raise ValueError("KB JSONL file exceeds safety size limit")
        with path.open("rb") as f:
            _ingest_jsonl_stream(
                f,
                is_links=False,
                default_pack=path.stem,
                docs_out=docs,
                links_out=links_map,
                bytes_budget=bytes_budget,
            )
        sibling_links = path.with_suffix(".links.jsonl")
        if sibling_links.is_file() and not sibling_links.is_symlink() and sibling_links.stat().st_size <= MAX_KB_MEMBER_BYTES:
            with sibling_links.open("rb") as f:
                _ingest_jsonl_stream(
                    f,
                    is_links=True,
                    default_pack=path.stem,
                    docs_out=docs,
                    links_out=links_map,
                    bytes_budget=bytes_budget,
                )
    elif path.is_dir():
        root_resolved = path
        for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=False):
            dirnames.sort()
            # Filter out symlinks in directories.
            dirnames[:] = [
                d for d in dirnames if not (Path(dirpath) / d).is_symlink()
            ]
            for fname in sorted(filenames):
                if bytes_budget[0] > MAX_KB_TOTAL_BYTES or len(docs) >= MAX_KB_DOCS:
                    break
                fpath = Path(dirpath) / fname
                if fpath.is_symlink():
                    continue
                try:
                    resolved_f = fpath.resolve(strict=True)
                    if not resolved_f.is_relative_to(root_resolved):
                        continue
                    fsize = resolved_f.stat().st_size
                    if fsize > MAX_KB_MEMBER_BYTES:
                        continue
                except OSError:
                    continue
                rel = resolved_f.relative_to(root_resolved).as_posix()
                if fname.endswith(".links.jsonl"):
                    with resolved_f.open("rb") as f:
                        _ingest_jsonl_stream(
                            f,
                            is_links=True,
                            default_pack=root_resolved.name,
                            docs_out=docs,
                            links_out=links_map,
                            bytes_budget=bytes_budget,
                        )
                elif fname.endswith(".jsonl"):
                    with resolved_f.open("rb") as f:
                        _ingest_jsonl_stream(
                            f,
                            is_links=False,
                            default_pack=resolved_f.stem,
                            docs_out=docs,
                            links_out=links_map,
                            bytes_budget=bytes_budget,
                        )
                elif fname.endswith(".json"):
                    try:
                        with resolved_f.open("rb") as f:
                            raw_b = f.read(MAX_KB_MEMBER_BYTES)
                        bytes_budget[0] += len(raw_b)
                        data = json.loads(raw_b.decode("utf-8", errors="replace"))
                    except Exception:
                        continue
                    items = data if isinstance(data, list) else [data]
                    for item in items:
                        if len(docs) >= MAX_KB_DOCS:
                            break
                        if isinstance(item, dict):
                            doc = _parse_jsonl_doc_obj(item, resolved_f.stem)
                            if doc is not None:
                                docs.append(doc)
                elif fname.endswith(".md"):
                    with resolved_f.open("rb") as f:
                        raw_b = f.read(MAX_KB_BODY_CHARS * 4)
                    bytes_budget[0] += len(raw_b)
                    body = raw_b.decode("utf-8", errors="replace")[:MAX_KB_BODY_CHARS]
                    title = resolved_f.stem
                    for ln in body.splitlines():
                        m_h = re.match(r"^\s*#\s+(.+?)\s*$", ln)
                        if m_h:
                            title = m_h.group(1).strip()[:512]
                            break
                    docs.append(
                        KBDoc(
                            doc_id=rel[:-3],
                            title=title,
                            pack=root_resolved.name,
                            body=body,
                        )
                    )
    else:
        raise ValueError(f"Unsupported KB source path: {path}")

    return KBIndex(docs, links_map)


_KB_CACHE_LOCK = threading.Lock()
_KB_INDEX_CACHE: Dict[Tuple[str, int, int], KBIndex] = {}


def resolve_default_kb_path() -> Optional[Path]:
    for cand in DEFAULT_KB_BUNDLE_CANDIDATES:
        if cand.exists():
            return cand
    return None


def load_cached_kb_index(source_path: Union[str, Path]) -> KBIndex:
    path = Path(source_path).resolve()
    st = path.stat()
    key = (str(path), int(st.st_mtime_ns), int(st.st_size))
    with _KB_CACHE_LOCK:
        cached = _KB_INDEX_CACHE.get(key)
        if cached is not None:
            return cached
    idx = _load_kb_index_from_path(path)
    with _KB_CACHE_LOCK:
        _KB_INDEX_CACHE[key] = idx
    return idx


def _extract_section(body: str, section: str) -> str:
    """Extract the best-matching section or paragraph from a markdown/plain body."""
    sec_q = section.strip().lower()
    if not sec_q:
        return body

    # Split into heading-delimited sections.
    sections: List[Tuple[str, str]] = []
    cur_heading = ""
    cur_lines: List[str] = []
    for ln in body.splitlines():
        if re.match(r"^\s*#{1,6}\s+", ln):
            if cur_lines:
                sections.append((cur_heading, "\n".join(cur_lines).strip()))
            cur_heading = re.sub(r"^\s*#{1,6}\s+", "", ln).strip()
            cur_lines = [ln]
        else:
            cur_lines.append(ln)
    if cur_lines:
        sections.append((cur_heading, "\n".join(cur_lines).strip()))

    # 1. Exact/substring heading match.
    for heading, content in sections:
        if heading and sec_q in heading.lower():
            return content

    # 2. Token overlap against headings.
    q_toks = set(_tokenize_kb(sec_q))
    if q_toks:
        best_sec = None
        best_overlap = 0
        for heading, content in sections:
            if not heading:
                continue
            ov = len(q_toks & set(_tokenize_kb(heading)))
            if ov > best_overlap:
                best_overlap = ov
                best_sec = content
        if best_sec is not None:
            return best_sec

    # 3. Substring match inside body paragraphs.
    for para in re.split(r"\n\s*\n", body):
        if sec_q in para.lower():
            return para.strip()

    # 4. Line-level window around first match.
    pos = body.lower().find(sec_q)
    if pos != -1:
        start = max(0, pos - 40)
        return body[start:].strip()

    return body


class KBNamespace:
    """Read-only `kb.*` namespace exposed inside Core 0 `<c>` REPL."""

    def __init__(
        self,
        source_path: Optional[Union[str, Path]] = None,
        *,
        tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
    ) -> None:
        self._source_path: Optional[Path] = (
            Path(source_path).resolve() if source_path is not None else None
        )
        self._tokenizer_path = Path(tokenizer_path)
        self._index: Optional[KBIndex] = None
        self._lock = threading.Lock()
        self._sanitized_meta_cache: Dict[str, Tuple[str, str, str, Tuple[str, ...]]] = {}

    def _ensure_index(self) -> KBIndex:
        if self._index is not None:
            return self._index
        with self._lock:
            if self._index is not None:
                return self._index
            path = self._source_path or resolve_default_kb_path()
            if path is None:
                raise FileNotFoundError(
                    "No offline omni_kb bundle found; pass kb_path=... explicitly."
                )
            self._index = load_cached_kb_index(path)
            return self._index

    @property
    def num_docs(self) -> int:
        return self._ensure_index().num_docs

    def _sanitized_doc_meta(self, doc: KBDoc) -> Dict[str, Any]:
        cached = self._sanitized_meta_cache.get(doc.doc_id)
        if cached is None:
            sid = sanitize_coproc_text(
                doc.doc_id, max_chars=128, tokenizer_path=self._tokenizer_path
            )
            stitle = sanitize_coproc_text(
                doc.title, max_chars=160, tokenizer_path=self._tokenizer_path
            )
            spack = sanitize_coproc_text(
                doc.pack, max_chars=64, tokenizer_path=self._tokenizer_path
            )
            slinks = tuple(
                sanitize_coproc_text(
                    lnk, max_chars=128, tokenizer_path=self._tokenizer_path
                )
                for lnk in doc.links[:MAX_KB_SEARCH_LINKS]
            )
            cached = (sid, stitle, spack, slinks)
            with self._lock:
                self._sanitized_meta_cache[doc.doc_id] = cached
        return {
            "id": cached[0],
            "title": cached[1],
            "pack": cached[2],
            "links": list(cached[3]),
        }

    def search(self, query: str, top: int = 3) -> List[Dict[str, Any]]:
        """Deterministic BM25 search returning compact sanitized `{id, title, pack, links}`."""
        if not isinstance(query, str):
            raise TypeError("kb.search() query must be a str")
        top_i = max(1, min(int(top), MAX_KB_SEARCH_TOP))
        hits = self._ensure_index().search(query, top=top_i)
        return [self._sanitized_doc_meta(doc) for doc in hits]

    def get(
        self,
        doc_id: str,
        section: Optional[str] = None,
        max_chars: int = DEFAULT_KB_GET_MAX_CHARS,
    ) -> str:
        """Return a compact, Gate-E2-sanitized excerpt (`<= 400` chars by default)."""
        if not isinstance(doc_id, str):
            raise TypeError("kb.get() doc_id must be a str")
        if section is not None and not isinstance(section, str):
            raise TypeError("kb.get() section must be a str or None")
        cap = max(1, min(int(max_chars), HARD_KB_GET_MAX_CHARS))
        doc = self._ensure_index().get_doc(doc_id)
        if doc is None:
            safe_id = sanitize_coproc_text(doc_id, max_chars=96, tokenizer_path=self._tokenizer_path)
            raise KeyError(f"KB document not found: {safe_id!r}")
        raw_text = _extract_section(doc.body, section) if section else doc.body
        return sanitize_coproc_text(
            raw_text.strip(), max_chars=cap, tokenizer_path=self._tokenizer_path
        )

    def links(self, doc_id: str) -> List[str]:
        """Return Gate-E2-sanitized list of linked/related doc IDs for multi-hop navigation."""
        if not isinstance(doc_id, str):
            raise TypeError("kb.links() doc_id must be a str")
        doc = self._ensure_index().get_doc(doc_id)
        if doc is None:
            return []
        return [
            sanitize_coproc_text(lnk, max_chars=128, tokenizer_path=self._tokenizer_path)
            for lnk in doc.links
        ]


# ---------------------------------------------------------------------------
# Fast Read-Only Static Codebase Symbol Index (`sym.*`)
# ---------------------------------------------------------------------------

_SYM_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git", ".hg", ".svn", "__pycache__", "node_modules", "target", "build",
        "dist", ".venv", "venv", ".mypy_cache", ".pytest_cache", ".ruff_cache",
        ".tox", ".eggs",
    }
)

_PY_EXTS = frozenset({".py"})
_CPP_EXTS = frozenset({".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".cu", ".hip"})
_RUST_EXTS = frozenset({".rs"})
_TS_EXTS = frozenset({".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"})
_ALL_SYM_EXTS = _PY_EXTS | _CPP_EXTS | _RUST_EXTS | _TS_EXTS

_CALL_KEYWORDS: frozenset[str] = frozenset(
    {
        "if", "elif", "else", "for", "while", "switch", "case", "catch", "return",
        "sizeof", "alignof", "decltype", "static_cast", "dynamic_cast", "reinterpret_cast",
        "const_cast", "typeof", "throw", "new", "delete", "match", "assert", "yield",
        "await", "def", "class", "struct", "enum", "fn", "function", "import", "from",
        "super", "print",
    }
)

_CALL_TOKEN_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")

# Linear-time (ReDoS-safe) regex extractors for C++, Rust, TS/JS definitions & imports.
_CPP_DEF_RE = re.compile(
    r"^[ \t]*(?:template[ \t]*<[^>\n]{1,120}>[ \t]*)?"
    r"(?:(?:inline|static|virtual|constexpr|extern|explicit|friend)[ \t]+)*"
    r"(?:(?P<kind>class|struct|enum(?:[ \t]+class)?|namespace)[ \t]+(?P<tname>[A-Za-z_][A-Za-z0-9_:]*)"
    r"|(?!return\b|throw\b|delete\b|else\b|case\b|goto\b|if\b|for\b|while\b|switch\b)"
    r"(?:[A-Za-z_][A-Za-z0-9_:<>*&]*[ \t]+){1,4}(?P<fname>[A-Za-z_~][A-Za-z0-9_:]*)[ \t]*\([^;()\n]{0,256}\)[ \t]*(?:const[ \t]*)?(?:noexcept[ \t]*)?(?:override[ \t]*)?(?:\{|;))"
)
_CPP_INC_RE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]')

_RUST_DEF_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:const\s+)?"
    r"(?P<kind>fn|struct|enum|trait|type|mod)\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
)
_RUST_IMP_RE = re.compile(r"^\s*(?:pub\s+)?(?:use|mod)\s+([^;{]+)")

_TS_DEF_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:async\s+)?"
    r"(?:(?P<kind>function|class|interface|type|enum)\s+(?P<name>[A-Za-z_$][A-Za-z0-9_$]*)"
    r"|(?:const|let|var)\s+(?P<cname>[A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s*)?\([^)]*\)\s*=>)"
)
_TS_IMP_RE = re.compile(
    r"""^\s*import\s+.*?\s+from\s+['"]([^'"]+)['"]|^\s*import\s+['"]([^'"]+)['"]|\brequire\(\s*['"]([^'"]+)['"]\s*\)"""
)


@dataclass(frozen=True)
class SymEntry:
    name: str
    qualname: str
    kind: str
    file: str
    line: int
    sig: str


@dataclass(frozen=True)
class CallSite:
    callee: str
    file: str
    line: int
    caller: str
    snippet: str


def _parse_python_file(
    rel_path: str, text: str
) -> Tuple[List[SymEntry], List[CallSite], List[str]]:
    lines = text.splitlines()
    entries: List[SymEntry] = []
    calls: List[CallSite] = []
    imports: List[str] = []

    try:
        tree = ast.parse(text, filename=rel_path)
    except SyntaxError:
        # Fallback regex for unparseable Python files.
        for lineno, ln in enumerate(lines, 1):
            m_def = re.match(r"^\s*(?:async\s+)?(def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", ln)
            if m_def:
                entries.append(
                    SymEntry(
                        name=m_def.group(2),
                        qualname=m_def.group(2),
                        kind=m_def.group(1),
                        file=rel_path,
                        line=lineno,
                        sig=ln.strip()[:MAX_SYM_SIG_CHARS],
                    )
                )
        return entries, calls, imports

    # Collect imports.
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            prefix = "." * (node.level or 0) + (node.module or "")
            if prefix:
                imports.append(prefix)
            else:
                for alias in node.names:
                    imports.append(alias.name)

    def _visit(node: ast.AST, scope_stack: List[str]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            qual = ".".join(scope_stack + [node.name]) if scope_stack else node.name
            lineno = node.lineno
            sig_line = lines[lineno - 1].strip() if 1 <= lineno <= len(lines) else f"def {node.name}(...)"
            kind = "method" if scope_stack else "function"
            entries.append(
                SymEntry(
                    name=node.name,
                    qualname=qual,
                    kind=kind,
                    file=rel_path,
                    line=lineno,
                    sig=sig_line[:MAX_SYM_SIG_CHARS],
                )
            )
            new_scope = scope_stack + [node.name]
            for child in ast.iter_child_nodes(node):
                _visit(child, new_scope)
            return
        if isinstance(node, ast.ClassDef):
            qual = ".".join(scope_stack + [node.name]) if scope_stack else node.name
            lineno = node.lineno
            sig_line = lines[lineno - 1].strip() if 1 <= lineno <= len(lines) else f"class {node.name}"
            entries.append(
                SymEntry(
                    name=node.name,
                    qualname=qual,
                    kind="class",
                    file=rel_path,
                    line=lineno,
                    sig=sig_line[:MAX_SYM_SIG_CHARS],
                )
            )
            new_scope = scope_stack + [node.name]
            for child in ast.iter_child_nodes(node):
                _visit(child, new_scope)
            return
        if isinstance(node, ast.Call):
            callee: Optional[str] = None
            if isinstance(node.func, ast.Name):
                callee = node.func.id
            elif isinstance(node.func, ast.Attribute):
                callee = node.func.attr
            if callee and callee not in _CALL_KEYWORDS:
                lineno = getattr(node, "lineno", 1)
                snip = lines[lineno - 1].strip() if 1 <= lineno <= len(lines) else ""
                caller = ".".join(scope_stack) if scope_stack else "<module>"
                calls.append(
                    CallSite(
                        callee=callee,
                        file=rel_path,
                        line=lineno,
                        caller=caller,
                        snippet=snip[:MAX_SYM_SNIPPET_CHARS],
                    )
                )
        for child in ast.iter_child_nodes(node):
            _visit(child, scope_stack)

    _visit(tree, [])
    return entries, calls, list(dict.fromkeys(imports))


def _parse_regex_lang_file(
    rel_path: str, text: str, ext: str
) -> Tuple[List[SymEntry], List[CallSite], List[str]]:
    lines = text.splitlines()
    entries: List[SymEntry] = []
    calls: List[CallSite] = []
    imports: List[str] = []
    def_lines: Set[int] = set()
    cur_scope = "<module>"

    for lineno, ln in enumerate(lines, 1):
        if len(ln) > MAX_SYM_REGEX_LINE_LEN:
            continue
        stripped = ln.strip()
        if not stripped or stripped.startswith(("//", "/*", "*", "#!")):
            continue

        if ext in _CPP_EXTS:
            m_inc = _CPP_INC_RE.match(ln)
            if m_inc:
                imports.append(m_inc.group(1).strip())
                continue
            m_def = _CPP_DEF_RE.match(ln)
            if m_def:
                if m_def.group("tname"):
                    raw_name = m_def.group("tname")
                    short = raw_name.split("::")[-1]
                    kind = m_def.group("kind").split()[0]
                    entries.append(SymEntry(short, raw_name, kind, rel_path, lineno, stripped[:MAX_SYM_SIG_CHARS]))
                    cur_scope = raw_name
                    def_lines.add(lineno)
                elif m_def.group("fname"):
                    raw_name = m_def.group("fname")
                    short = raw_name.split("::")[-1]
                    if short not in _CALL_KEYWORDS:
                        entries.append(SymEntry(short, raw_name, "function", rel_path, lineno, stripped[:MAX_SYM_SIG_CHARS]))
                        cur_scope = raw_name
                        def_lines.add(lineno)
        elif ext in _RUST_EXTS:
            m_imp = _RUST_IMP_RE.match(ln)
            if m_imp:
                imports.append(m_imp.group(1).strip())
            m_def = _RUST_DEF_RE.match(ln)
            if m_def:
                name = m_def.group("name")
                kind = "function" if m_def.group("kind") == "fn" else m_def.group("kind")
                entries.append(SymEntry(name, name, kind, rel_path, lineno, stripped[:MAX_SYM_SIG_CHARS]))
                cur_scope = name
                def_lines.add(lineno)
        elif ext in _TS_EXTS:
            for m_imp in _TS_IMP_RE.finditer(ln):
                imp = m_imp.group(1) or m_imp.group(2) or m_imp.group(3)
                if imp:
                    imports.append(imp.strip())
            m_def = _TS_DEF_RE.match(ln)
            if m_def:
                if m_def.group("name"):
                    name = m_def.group("name")
                    kind = m_def.group("kind")
                    entries.append(SymEntry(name, name, kind, rel_path, lineno, stripped[:MAX_SYM_SIG_CHARS]))
                    cur_scope = name
                    def_lines.add(lineno)
                elif m_def.group("cname"):
                    name = m_def.group("cname")
                    entries.append(SymEntry(name, name, "function", rel_path, lineno, stripped[:MAX_SYM_SIG_CHARS]))
                    cur_scope = name
                    def_lines.add(lineno)

        if lineno not in def_lines:
            for m_call in _CALL_TOKEN_RE.finditer(stripped):
                callee = m_call.group(1)
                if callee not in _CALL_KEYWORDS:
                    calls.append(
                        CallSite(
                            callee=callee,
                            file=rel_path,
                            line=lineno,
                            caller=cur_scope,
                            snippet=stripped[:MAX_SYM_SNIPPET_CHARS],
                        )
                    )

    return entries, calls, list(dict.fromkeys(imports))


class SymIndex:
    """Read-only static symbol index over a contained repo root directory."""

    def __init__(self, repo_root: Path) -> None:
        self.root: Path = Path(repo_root).resolve(strict=True)
        if not self.root.is_dir():
            raise NotADirectoryError(f"sym repo_root is not a directory: {self.root}")

        self.entries: List[SymEntry] = []
        self.by_callee: Dict[str, List[CallSite]] = {}
        self.imports_by_file: Dict[str, List[str]] = {}
        self.indexed_files: Set[str] = set()

        file_count = 0
        for dirpath, dirnames, filenames in os.walk(self.root, followlinks=False):
            dirnames.sort()
            # Never descend into skipped dirs or symlinks.
            kept_dirs: List[str] = []
            for d in dirnames:
                if d in _SYM_SKIP_DIRS:
                    continue
                dp = Path(dirpath) / d
                if dp.is_symlink():
                    continue
                try:
                    if dp.resolve(strict=True).is_relative_to(self.root):
                        kept_dirs.append(d)
                except OSError:
                    continue
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                if file_count >= MAX_SYM_FILES:
                    break
                ext = Path(fname).suffix.lower()
                if ext not in _ALL_SYM_EXTS:
                    continue
                fpath = Path(dirpath) / fname
                if fpath.is_symlink():
                    continue
                try:
                    resolved = fpath.resolve(strict=True)
                    if not resolved.is_relative_to(self.root):
                        continue
                    st = resolved.stat()
                    if st.st_size > MAX_SYM_FILE_BYTES:
                        continue
                    text = resolved.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue

                rel = resolved.relative_to(self.root).as_posix()
                self.indexed_files.add(rel)
                file_count += 1

                if ext in _PY_EXTS:
                    ents, cals, imps = _parse_python_file(rel, text)
                else:
                    ents, cals, imps = _parse_regex_lang_file(rel, text, ext)

                self.entries.extend(ents)
                for cs in cals:
                    self.by_callee.setdefault(cs.callee, []).append(cs)
                self.imports_by_file[rel] = imps

        # Deterministic ordering.
        self.entries.sort(key=lambda e: (e.name, e.file, e.line))
        for k in self.by_callee:
            self.by_callee[k].sort(key=lambda c: (c.file, c.line))

    def validate_contained_relpath(self, user_path: str) -> str:
        """Strictly validate a user-supplied path stays inside `self.root` with zero symlink escape."""
        if not isinstance(user_path, str) or not user_path.strip():
            raise ValueError("sym.imports() path must be a non-empty string")
        raw = user_path.strip().replace("\\", "/")
        p_raw = Path(raw)
        if p_raw.is_absolute():
            raise PermissionError("Absolute path rejected outside repo root")
        if ".." in p_raw.parts:
            raise PermissionError("Path traversal ('..') rejected")

        # Walk every component to detect any symlink segment before resolving.
        cur = self.root
        for part in p_raw.parts:
            if part in ("", "."):
                continue
            cur = cur / part
            if cur.is_symlink():
                raise PermissionError("Symlink escape rejected")

        if not cur.exists():
            raise FileNotFoundError("File not found in repo root")
        resolved = cur.resolve(strict=True)
        if not resolved.is_relative_to(self.root):
            raise PermissionError("Path escapes repo root")
        if not resolved.is_file():
            raise IsADirectoryError("Path is not a file")
        return resolved.relative_to(self.root).as_posix()


class SymNamespace:
    """Read-only `sym.*` codebase symbol namespace exposed inside Core 0 `<c>` REPL."""

    def __init__(
        self,
        repo_root: Optional[Union[str, Path]] = None,
        *,
        tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
    ) -> None:
        self._repo_root: Optional[Path] = (
            Path(repo_root).resolve() if repo_root is not None else None
        )
        self._tokenizer_path = Path(tokenizer_path)
        self._index: Optional[SymIndex] = None
        self._lock = threading.Lock()

    @property
    def is_mounted(self) -> bool:
        return self._repo_root is not None

    def _ensure_index(self) -> SymIndex:
        if self._repo_root is None:
            raise RuntimeError("sym.* namespace is not mounted (pass sym_root=<repo_dir>)")
        if self._index is not None:
            return self._index
        with self._lock:
            if self._index is not None:
                return self._index
            self._index = SymIndex(self._repo_root)
            return self._index

    def _clean(self, s: str, max_chars: Optional[int] = None) -> str:
        return sanitize_coproc_text(s, max_chars=max_chars, tokenizer_path=self._tokenizer_path)

    def find(self, name: str, top: int = 5) -> List[Dict[str, Any]]:
        """Find static symbol definitions matching `name`."""
        if not isinstance(name, str) or not name.strip():
            raise TypeError("sym.find() name must be a non-empty str")
        top_i = max(1, min(int(top), MAX_SYM_RESULTS))
        q = name.strip()
        ql = q.lower()
        idx = self._ensure_index()

        scored: List[Tuple[int, SymEntry]] = []
        for ent in idx.entries:
            nl = ent.name.lower()
            qnl = ent.qualname.lower()
            if ent.name == q or ent.qualname == q:
                rank = 0
            elif nl == ql or qnl == ql:
                rank = 1
            elif nl.startswith(ql) or qnl.endswith("." + ql) or qnl.endswith("::" + ql):
                rank = 2
            elif ql in nl or ql in qnl:
                rank = 3
            else:
                continue
            scored.append((rank, ent))

        scored.sort(key=lambda kv: (kv[0], len(kv[1].name), kv[1].file, kv[1].line))
        out: List[Dict[str, Any]] = []
        for _, ent in scored[:top_i]:
            out.append(
                {
                    "name": self._clean(ent.qualname, max_chars=128),
                    "kind": self._clean(ent.kind, max_chars=32),
                    "file": self._clean(ent.file, max_chars=160),
                    "line": int(ent.line),
                    "sig": self._clean(ent.sig, max_chars=MAX_SYM_SIG_CHARS),
                }
            )
        return out

    def sig(self, name: str) -> str:
        """Return compact Gate-E2-sanitized signature for the best matching symbol."""
        if not isinstance(name, str) or not name.strip():
            raise TypeError("sym.sig() name must be a non-empty str")
        hits = self.find(name, top=1)
        if not hits:
            return ""
        h = hits[0]
        return self._clean(f"{h['file']}:{h['line']}: {h['sig']}", max_chars=MAX_SYM_SIG_CHARS)

    def callers(self, name: str, top: int = 5) -> List[Dict[str, Any]]:
        """Find static call sites invoking `name` across indexed files."""
        if not isinstance(name, str) or not name.strip():
            raise TypeError("sym.callers() name must be a non-empty str")
        top_i = max(1, min(int(top), MAX_SYM_RESULTS))
        q = name.strip().split(".")[-1].split("::")[-1]
        idx = self._ensure_index()

        sites = idx.by_callee.get(q, [])
        if not sites:
            # Case-insensitive fallback.
            ql = q.lower()
            for k, v in idx.by_callee.items():
                if k.lower() == ql:
                    sites = v
                    break

        out: List[Dict[str, Any]] = []
        for cs in sites[:top_i]:
            out.append(
                {
                    "file": self._clean(cs.file, max_chars=160),
                    "line": int(cs.line),
                    "caller": self._clean(cs.caller, max_chars=128),
                    "snippet": self._clean(cs.snippet, max_chars=MAX_SYM_SNIPPET_CHARS),
                }
            )
        return out

    def imports(self, path: str) -> List[str]:
        """Return Gate-E2-sanitized imports/includes for a repo-contained relative file path."""
        idx = self._ensure_index()
        rel = idx.validate_contained_relpath(path)
        imps = idx.imports_by_file.get(rel)
        if imps is None:
            # File exists inside repo root (maybe non-indexed extension or large file); parse directly if safe.
            full = (idx.root / rel).resolve(strict=True)
            if not full.is_relative_to(idx.root):
                raise PermissionError("Path escapes repo root")
            with full.open("rb") as fh:
                raw_bytes = fh.read(MAX_SYM_FILE_BYTES)
            text = raw_bytes.decode("utf-8", errors="replace")
            ext = full.suffix.lower()
            if ext in _PY_EXTS:
                _, _, imps = _parse_python_file(rel, text)
            elif ext in _ALL_SYM_EXTS:
                _, _, imps = _parse_regex_lang_file(rel, text, ext)
            else:
                imps = []
        return [self._clean(imp, max_chars=160) for imp in imps]


# ---------------------------------------------------------------------------
# Host Dispatch Adapter (Used by C++17 `coproc_c_bridge.py` Callback Hook)
# ---------------------------------------------------------------------------

def _sanitized_error_envelope(
    error_type: str,
    error_msg: str,
    *,
    tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
) -> str:
    """Return a Gate-E2-sanitized JSON error envelope (fail-closed)."""
    try:
        safe_type = sanitize_coproc_text(
            str(error_type), max_chars=64, tokenizer_path=tokenizer_path
        ) or "RuntimeError"
        safe_msg = sanitize_coproc_text(
            str(error_msg), max_chars=300, tokenizer_path=tokenizer_path
        )
    except Exception:
        safe_type = "SandboxViolation"
        safe_msg = "Host call failed (sanitization fail-closed)"
    return json.dumps(
        {"ok": False, "error_type": safe_type, "error": safe_msg},
        ensure_ascii=False,
    )


def dispatch_host_call_json(
    ns: str,
    method: str,
    args_json: str,
    *,
    kb: Optional[KBNamespace] = None,
    sym: Optional[SymNamespace] = None,
) -> str:
    """Dispatch a C++17 `<c>` REPL host callback (`kb.*` / `sym.*`) and return Gate-E2 JSON envelope."""
    tok_path = (
        kb._tokenizer_path
        if (ns == "kb" and kb is not None)
        else (sym._tokenizer_path if sym is not None else DEFAULT_TOKENIZER_PATH)
    )
    try:
        payload = json.loads(args_json) if args_json else {}
        if not isinstance(payload, dict):
            return _sanitized_error_envelope(
                "TypeError", "Host call payload must be a JSON object", tokenizer_path=tok_path
            )
        args = list(payload.get("args", []))
        kwargs = dict(payload.get("kwargs", {}))
        if ns == "kb":
            if kb is None:
                return _sanitized_error_envelope(
                    "CoprocError", "kb.* namespace not mounted", tokenizer_path=tok_path
                )
            if method not in KB_HELPER_NAMES:
                return _sanitized_error_envelope(
                    "AttributeError", f"kb has no helper '{method}'", tokenizer_path=tok_path
                )
            fn = getattr(kb, method)
        elif ns == "sym":
            if sym is None or not sym.is_mounted:
                return _sanitized_error_envelope(
                    "CoprocError", "sym.* namespace not mounted", tokenizer_path=tok_path
                )
            if method not in SYM_HELPER_NAMES:
                return _sanitized_error_envelope(
                    "AttributeError", f"sym has no helper '{method}'", tokenizer_path=tok_path
                )
            fn = getattr(sym, method)
        else:
            return _sanitized_error_envelope(
                "SandboxViolation", f"Unknown host namespace: {ns}", tokenizer_path=tok_path
            )

        res = fn(*args, **kwargs)
        # Belt-and-suspenders Gate E2 sanitization on the whole return value.
        res = sanitize_coproc_value(res, tokenizer_path=tok_path)
        return json.dumps({"ok": True, "value": res}, ensure_ascii=False)
    except PermissionError as e:
        return _sanitized_error_envelope("SandboxViolation", str(e), tokenizer_path=tok_path)
    except SecurityViolationError as e:
        return _sanitized_error_envelope("SandboxViolation", str(e), tokenizer_path=tok_path)
    except Exception as e:
        return _sanitized_error_envelope(type(e).__name__, str(e), tokenizer_path=tok_path)
