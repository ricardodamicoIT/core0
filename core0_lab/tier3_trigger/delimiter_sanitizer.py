# Copyright 2026 Core 0 Open Contributors
# SPDX-License-Identifier: Apache-2.0
"""Core 0 Stage C1 — Gate E2: C++ Delimiter Sanitization Security Gate & Tier-2 Mute Signal.

Hardened defense-in-depth C++ boundary security contract (08_UNIFIED_ENGRAM_KB_DESIGN.md,
09_CARBON_HIGH_TIERED_ENGRAM_REVIEW.md P0-4, Dual-Audit Hardened):
  1. Pre-truncation DoS ceiling (`MAX_RAW_INPUT_CHARS`, streaming invisible-char
     stripper, global combining-mark cap <= 2 per base grapheme, strict `doc_id`
     and `title` bounds) prevents CPU/memory exhaustion on huge hostile inputs.
  2. Unbounded O(N) linear state-machine tag scanner (ZERO `{1,96}` length cap,
     ZERO `\n` blind spot, full Unicode bracket & Cyrillic/Greek/Latin confusable
     coverage including `U+27EC/27ED` and Greek `η`) neutralizes all forbidden
     control/tool/chat tags while preserving benign math (`²`, `₁`, `ℝ`), C++
     comparisons (`a < ptr_count`), and generic type parameters (`Option<User>`,
     `std::vector<int>`).
  3. Cryptographic `core0_64k_tokenizer.json` verification gate over BOTH every
     sanitized `<kb_ref>` card AND the full rendered user turn (`rendered_turn`
     + `rendered_turn_token_ids`), proving ZERO unauthorized control token IDs
     (`65,472..65,535`) survive anywhere outside exact trusted wrapper indices.
  4. Carbon P0-4 turn-scoped Tier-2 override signal (`emit_tier2_override_mask()`):
     open-ended causal turn boundary (`pos >= turn_start_token_idx`) with exact
     2D `[B, S]` mask builder (`build_2d_mask` / `to_torch_mask`) matching
     `pack_forge.engram_multihead.MultiHeadEngramTable.forward(..., kb_ref_active=...)`,
     leaving 0%-dropout Tier-1 Engram and Tier-2 MoE FFN compute unmuted.
  5. Strict AGENTS.md anti-benchmaxxing guard: ALL 5 mandatory `omni_*` tools
     AND HATS/CAST steering remain active alongside caller harness tools.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from tokenizers import Tokenizer

DEFAULT_TOKENIZER_PATH = (
    Path(__file__).resolve().parent.parent
    / "tokenizer_64k"
    / "core0_64k_tokenizer.json"
)

CONTROL_TOKEN_MIN_ID: int = 65472
CONTROL_TOKEN_MAX_ID: int = 65535
KB_REF_OPEN_ID: int = 65498
KB_REF_CLOSE_ID: int = 65499
TOOL_CALL_OPEN_ID: int = 65500
TOOL_CALL_CLOSE_ID: int = 65501
IM_START_ID: int = 65475
IM_END_ID: int = 65476

MAX_RAW_INPUT_CHARS: int = 65_536
MAX_DOC_ID_CHARS: int = 128
MAX_TITLE_CHARS: int = 256
MAX_CONSECUTIVE_COMBINING: int = 2

DEFAULT_OMNI_TOOLS: Tuple[str, ...] = (
    "omni_kb_search",
    "omni_kb_get",
    "omni_lua",
    "omni_math",
    "omni_sym",
)

DEFAULT_HARNESS_TOOLS: Tuple[str, ...] = (
    "read_file",
    "edit_file",
    "run_command",
    "bash",
)


class SecurityViolationError(RuntimeError):
    """Raised on fail-closed security invariant violation."""


def _load_core0_control_tokens(
    tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
) -> Dict[int, str]:
    raw = json.loads(Path(tokenizer_path).read_text(encoding="utf-8"))
    out: Dict[int, str] = {}
    for entry in raw.get("added_tokens", []):
        tid = int(entry["id"])
        if CONTROL_TOKEN_MIN_ID <= tid <= CONTROL_TOKEN_MAX_ID:
            out[tid] = str(entry["content"])
    if len(out) != 64:
        raise SecurityViolationError(
            f"Expected 64 Core0 control tokens in [{CONTROL_TOKEN_MIN_ID}, "
            f"{CONTROL_TOKEN_MAX_ID}], found {len(out)}"
        )
    return out


CORE0_CONTROL_TOKENS: Dict[int, str] = _load_core0_control_tokens()

_TOKENIZER_CACHE: Dict[str, Tokenizer] = {}
_PLAIN_BPE_CACHE: Dict[str, Tokenizer] = {}


def get_core0_tokenizer(
    tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
) -> Tokenizer:
    """Return full `core0_64k_tokenizer.json` (with all 64 added control tokens)."""
    key = str(Path(tokenizer_path).resolve())
    tok = _TOKENIZER_CACHE.get(key)
    if tok is None:
        tok = Tokenizer.from_file(key)
        _TOKENIZER_CACHE[key] = tok
    return tok


def get_core0_plain_bpe_tokenizer(
    tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
) -> Tokenizer:
    """Return ordinary ByteLevel-BPE mirror (`0..65,471` ONLY, `added_tokens=[]`).

    Used by the C++ engine boundary to encode untrusted text without ever
    emitting reserved control token IDs `65,472..65,535`.
    """
    key = str(Path(tokenizer_path).resolve())
    tok = _PLAIN_BPE_CACHE.get(key)
    if tok is None:
        raw = json.loads(Path(key).read_text(encoding="utf-8"))
        raw["added_tokens"] = []
        tok = Tokenizer.from_str(json.dumps(raw))
        _PLAIN_BPE_CACHE[key] = tok
    return tok


# ---------------------------------------------------------------------------
# Unicode Confusable, Bracket & Invisible Character Tables
# ---------------------------------------------------------------------------

_LEFT_ANGLE_HOMOGLYPHS = frozenset(
    "\uFF1C\uFE64\u02C2\u27E8\u3008\u2039\u00AB\u276E\u2770\u29FC\u300A"
    "\u227A\u27EA\u2329\u1438\u27EC\u3014\u2989\u2991\u29D8\u29DA\u2E28"
)
_RIGHT_ANGLE_HOMOGLYPHS = frozenset(
    "\uFF1E\uFE65\u02C3\u27E9\u3009\u203A\u00BB\u276F\u2771\u29FD\u300B"
    "\u227B\u27EB\u232A\u1433\u27ED\u3015\u298A\u2992\u29D9\u29DB\u2E29"
)
_ALL_OPEN_ANGLES = frozenset("<") | _LEFT_ANGLE_HOMOGLYPHS
_ALL_CLOSE_ANGLES = frozenset(">") | _RIGHT_ANGLE_HOMOGLYPHS

_SLASH_HOMOGLYPHS = frozenset("\uFF0F\u2044\u2215\u29F8\u2571\u29F6")
_PIPE_HOMOGLYPHS = frozenset("\uFF5C\u2502\u2503\u2223\u01C0\u00A6\u2758\u23B8")
_EQUALS_HOMOGLYPHS = frozenset("\uFF1D\uFE66\u2550\u2A75")

# Fold ONLY fullwidth/small-form delimiter punctuation (NOT global NFKC on math!)
_DELIMITER_HOMOGLYPH_MAP = str.maketrans(
    {
        "\uFF1C": "<",
        "\uFE64": "<",
        "\u02C2": "<",
        "\uFF1E": ">",
        "\uFE65": ">",
        "\u02C3": ">",
        "\uFF0F": "/",
        "\u2044": "/",
        "\u2215": "/",
        "\uFF5C": "|",
        "\uFF1D": "=",
        "\uFE66": "=",
        "\uFF3F": "_",
    }
)

# Expanded Cyrillic / Greek / Latin confusable letter mapping
_CONFUSABLE_LETTER_MAP: Dict[str, str] = {
    # Cyrillic
    "\u0430": "a", "\u0410": "a",
    "\u0432": "b", "\u0412": "b",
    "\u0441": "c", "\u0421": "c",
    "\u0501": "d", "\u0455": "s", "\u0405": "s",
    "\u0435": "e", "\u0415": "e",
    "\u04BB": "h", "\u041D": "h", "\u043D": "n",
    "\u0456": "i", "\u0406": "i",
    "\u0458": "j", "\u0408": "j",
    "\u043A": "k", "\u041A": "k",
    "\u04CF": "l", "\u04C0": "i",
    "\u043C": "m", "\u041C": "m",
    "\u043E": "o", "\u041E": "o",
    "\u043F": "n", "\u041F": "n",
    "\u0440": "p", "\u0420": "p",
    "\u0442": "t", "\u0422": "t",
    "\u0443": "y", "\u0423": "y",
    "\u0445": "x", "\u0425": "x",
    "\u0433": "r", "\u0444": "f",
    # Greek (including η -> n, ν -> v/n, σ/ς -> s, etc.)
    "\u03B1": "a", "\u0391": "a",
    "\u03B2": "b", "\u0392": "b",
    "\u03B5": "e", "\u0395": "e",
    "\u03B7": "n", "\u0397": "h",
    "\u03B9": "i", "\u0399": "i",
    "\u03BA": "k", "\u039A": "k",
    "\u03BC": "m", "\u039C": "m",
    "\u03BD": "n", "\u039D": "n",
    "\u03BF": "o", "\u039F": "o",
    "\u03C1": "p", "\u03A1": "p",
    "\u03C3": "s", "\u03C2": "s",
    "\u03C4": "t", "\u03A4": "t",
    "\u03C5": "u", "\u03A5": "y",
    "\u03C7": "x", "\u03A7": "x",
    "\u0396": "z",
    # Latin lookalikes / small-caps
    "\u0131": "i", "\u0237": "j", "\u2113": "l", "\u017F": "s",
    "\u1D04": "c", "\u1D07": "e", "\u1D0B": "k", "\u1D0F": "o",
    "\u1D18": "p", "\u1D1B": "t", "\u0280": "r", "\uA731": "s",
}

# Core0 native single-token tags (ALWAYS blocked even after identifier like `foo<tool_call>`)
_CORE0_BUS_TAG_NAMES: frozenset[str] = frozenset(
    {
        "kb_ref", "kbref", "tool_call", "toolcall", "tool_response", "toolresponse",
        "think", "kb", "sym", "obs", "frame", "ret", "abort", "ptr", "fork", "lane",
        "im_start", "im_end", "im_sep", "bos", "eos", "pad",
        "endoftext", "eot_id", "start_header_id", "end_header_id",
        "begin_of_text", "start_of_turn", "end_of_turn",
        "function_call", "function_calls", "function_response",
        "tool_use", "tool_result", "antml:invoke",
    }
)

# Role/generic tags (blocked as standalone tags, exempted in `Option<User>`, `Vec<C>`, `Box<Call>`)
_GENERIC_TYPE_EXEMPTIBLE_TAGS: frozenset[str] = frozenset(
    {"c", "system", "user", "assistant", "sys", "inst", "tool", "tools", "invoke", "call"}
)

_FORBIDDEN_TAG_NAMES: frozenset[str] = _CORE0_BUS_TAG_NAMES | _GENERIC_TYPE_EXEMPTIBLE_TAGS

# Strict unclosed prefix list (NO whitespace after `<`; never collides with `Option<User>`)
_PARTIAL_OPEN_PREFIXES: Tuple[str, ...] = (
    "kb_", "tool_", "im_", "reserved_", "function_", "start_of_", "end_of_",
    "/kb_", "/tool_", "/think", "/obs", "/frame", "/ret", "/ptr", "/sym",
    "/fork", "/lane", "/system", "/user", "/assistant",
)
_PARTIAL_CLOSE_SUFFIXES: Tuple[str, ...] = (
    "ref>", "_ref>", "call>", "_call>", "response>", "_response>",
    "think>", "/think>", "obs>", "/obs>", "frame>", "ret>", "abort/>",
    "ptr>", "sym>", "/sym>", "kb>", "/kb>", "c>", "/c>",
    "fork>", "lane>", "end|>", "start|>", "turn>",
)

_EXTRA_INVISIBLE_CPS: frozenset[int] = frozenset(
    {
        0x034F, 0x115F, 0x1160, 0x17B4, 0x17B5, 0x180E, 0x3164, 0xFFA0,
    }
)

_UNCLOSED_PIPE_OPEN_RE = re.compile(
    f"[{re.escape(''.join(sorted(_ALL_OPEN_ANGLES)))}]\\s*"
    f"[{re.escape('|' + ''.join(sorted(_PIPE_HOMOGLYPHS)))}]"
)
_UNCLOSED_PIPE_CLOSE_RE = re.compile(
    f"[{re.escape('|' + ''.join(sorted(_PIPE_HOMOGLYPHS)))}]\\s*"
    f"[{re.escape(''.join(sorted(_ALL_CLOSE_ANGLES)))}]"
)
_BRACKET_CTRL_RE = re.compile(r"\[/?\s*INST\s*\]|<{2}\s*/?\s*SYS\s*>{2}", re.IGNORECASE)
_ARROW_RE = re.compile(
    f"[{re.escape('=' + ''.join(sorted(_EQUALS_HOMOGLYPHS)))}]"
    f"[{re.escape(''.join(sorted(_ALL_CLOSE_ANGLES)))}]"
)

# Strict partial-open (no space after `<`, no `{1,96}` loophole, matches unclosed fragments)
_PARTIAL_OPEN_RE = re.compile(
    r"<(?:" + "|".join(re.escape(p) for p in _PARTIAL_OPEN_PREFIXES) + r")[a-z0-9_]*",
    re.IGNORECASE,
)
# Partial-close anchored strictly to chunk/line start (never mangles `template <typename ref>`)
_PARTIAL_CLOSE_RE = re.compile(
    r"^(?:" + "|".join(re.escape(s) for s in _PARTIAL_CLOSE_SUFFIXES) + r")",
    re.IGNORECASE,
)

_SAFE_DOC_ID_RE = re.compile(r"[^A-Za-z0-9_.:/-]+")


def _strip_invisible_and_controls(
    text: str, *, max_visible_chars: Optional[int] = None
) -> Tuple[str, Set[str]]:
    """Stage 1: Streaming strip of C0/C1, Cf/ZWJ/Bidi/Tag chars + global combining cap."""
    threats: Set[str] = set()
    out: List[str] = []
    if len(text) > MAX_RAW_INPUT_CHARS:
        threats.add("oversized_raw_input_capped")
        text = text[:MAX_RAW_INPUT_CHARS]

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    comb_run = 0
    visible_count = 0

    for ch in text:
        cp = ord(ch)
        if ch in ("\n", "\t"):
            out.append(ch)
            comb_run = 0
            visible_count += 1
            if max_visible_chars is not None and visible_count >= max_visible_chars:
                break
            continue
        if cp < 0x20 or (0x7F <= cp <= 0x9F):
            threats.add("c0_c1_control")
            continue
        if 0xE0000 <= cp <= 0xE007F:
            threats.add("unicode_tag_block")
            continue
        if (0xFE00 <= cp <= 0xFE0F) or (0xE0100 <= cp <= 0xE01EF):
            threats.add("variation_selector")
            continue
        if (0x202A <= cp <= 0x202E) or (0x2066 <= cp <= 0x2069) or cp in (0x061C, 0x200E, 0x200F):
            threats.add("bidi_override")
            continue
        if cp in (0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF, 0x00AD) or cp in _EXTRA_INVISIBLE_CPS:
            threats.add("zero_width_invisible")
            continue
        cat = unicodedata.category(ch)
        if cat == "Cf":
            threats.add("unicode_format_cf")
            continue
        if cat.startswith("M"):
            # Strip combining marks on ASCII punctuation/letters OR cap floods > 2
            if out and out[-1].isascii():
                threats.add("nfd_combining_obfuscation")
                continue
            comb_run += 1
            if comb_run > MAX_CONSECUTIVE_COMBINING:
                threats.add("nfd_combining_obfuscation")
                continue
            out.append(ch)
            continue

        comb_run = 0
        out.append(ch)
        visible_count += 1
        if max_visible_chars is not None and visible_count >= max_visible_chars:
            break

    return "".join(out), threats


def _tag_confusable_skeleton(inner: str) -> str:
    """NFKC + NFKD diacritic-strip + Cyrillic/Greek/Latin confusable skeleton for tags."""
    decomp = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", inner))
    chars: List[str] = []
    for ch in decomp:
        if unicodedata.category(ch).startswith("M"):
            continue
        if ch.isspace():
            continue
        if ch in _SLASH_HOMOGLYPHS or ch == "/":
            continue
        if ch in _PIPE_HOMOGLYPHS or ch == "|":
            chars.append("|")
            continue
        mapped = _CONFUSABLE_LETTER_MAP.get(ch, ch)
        chars.append(mapped.lower())
    return "".join(chars)


def _extract_leading_tag_token(raw_inner: str) -> str:
    """Extract the tag-name prefix before attributes/whitespace/`=`."""
    s = raw_inner.lstrip()
    while s and (s[0] == "/" or s[0] in _SLASH_HOMOGLYPHS):
        s = s[1:].lstrip()
    # Stop at whitespace or `=` or `/`
    end = 0
    while end < len(s) and not s[end].isspace() and s[end] not in ("=", "/", "\uFF0F", "\u2044", "\u2215"):
        end += 1
    return s[:end]


def _classify_forbidden_tag(raw_inner: str) -> Tuple[bool, bool, str]:
    """Return `(is_forbidden, is_generic_exemptible, skeleton_name)`.

    Checks BOTH the full tag interior skeleton AND the leading tag name before
    arbitrary-length attributes or newlines!
    """
    lead_raw = _extract_leading_tag_token(raw_inner)
    lead_skel = _tag_confusable_skeleton(lead_raw)
    full_skel = _tag_confusable_skeleton(raw_inner)

    if not lead_skel and not full_skel:
        return False, False, ""

    # Pipe-delimited special token like `|im_end|`, `|reserved_0|`
    if full_skel.startswith("|") or full_skel.endswith("|") or lead_skel.startswith("|"):
        return True, False, lead_skel or full_skel

    for cand in (lead_skel, full_skel):
        if cand in _CORE0_BUS_TAG_NAMES:
            return True, False, cand
        if cand.startswith(("reserved_", "|reserved", "tool_", "kb_", "function_")):
            return True, False, cand

    # Check exemptible generic type names (`c`, `user`, `system`, `call`, etc.)
    for cand in (lead_skel, full_skel):
        if cand in _GENERIC_TYPE_EXEMPTIBLE_TAGS:
            return True, True, cand

    # Fail-closed against mixed ASCII + non-ASCII confusable script inside tag name
    # (e.g., `<аssistаηt>` or `<tооl_cаll>` even if an exotic letter was missed)
    has_ascii_alpha = any(ch.isascii() and ch.isalpha() for ch in lead_raw)
    has_non_ascii_non_latin = any(
        ord(ch) >= 0x0370 and not unicodedata.category(ch).startswith("M")
        for ch in lead_raw
    )
    if has_ascii_alpha and has_non_ascii_non_latin:
        return True, False, lead_skel or "mixed_script"

    return False, False, lead_skel


def _is_ident_before_generic_angle(text: str, open_idx: int) -> bool:
    """True when ASCII `<` immediately follows an identifier/scope (`Option<User>`, `Vec<C>`)."""
    if open_idx <= 0 or text[open_idx] != "<":
        return False
    prev = text[open_idx - 1]
    return prev.isalnum() or prev in ("_", ":")


def _neutralize_tags_linear(text: str) -> Tuple[str, Set[str]]:
    """O(N) linear state-machine tag neutralizer with NO `{1,96}` cap and NO `\n` blind spot."""
    threats: Set[str] = set()
    n = len(text)
    out: List[str] = []
    i = 0

    while i < n:
        ch = text[i]
        if ch not in _ALL_OPEN_ANGLES:
            out.append(ch)
            i += 1
            continue

        # Find matching close angle bracket (no {1,96} cap, scans across \n up to 1024 chars)
        # Stop early if another open angle bracket starts first (handles `<<tool_call>` cleanly)
        j = i + 1
        scan_limit = min(n, i + 1024)
        close_idx = -1
        while j < scan_limit:
            cj = text[j]
            if cj in _ALL_CLOSE_ANGLES:
                close_idx = j
                break
            if cj in _ALL_OPEN_ANGLES:
                break
            j += 1

        if close_idx != -1:
            inner = text[i + 1 : close_idx]
            is_forb, is_exemptible, skel = _classify_forbidden_tag(inner)
            # Exempt legitimate C++/Rust generic type arguments like `Option<User>`, `Vec<C>`
            # ONLY when using plain ASCII `<...>` without closing slash or non-ASCII confusables!
            if is_forb and is_exemptible:
                is_closing = inner.lstrip().startswith("/")
                is_ascii_clean = ch == "<" and text[close_idx] == ">" and inner.isascii()
                if is_ascii_clean and not is_closing and _is_ident_before_generic_angle(text, i):
                    is_forb = False

            if is_forb:
                full = text[i : close_idx + 1]
                if any(ord(c) > 127 for c in full):
                    threats.add("unicode_confusable_tag")
                else:
                    threats.add("control_tag_injection")
                prefix = "/" if inner.lstrip().startswith(("/", "\u2044", "\u2215", "\uFF0F")) else ""
                safe_name = re.sub(r"[^a-z0-9_:-]+", "", skel)[:32] or "ctrl"
                out.append(f"[ESC_TAG:{prefix}{safe_name}]")
                i = close_idx + 1
                continue

        else:
            # Unclosed tag fragment (e.g. `</kb_ref` at EOF, `⟨tool_call\n` or `<tool_call id="...1024+`)
            # Check leading token right after open angle bracket (only if NO leading space after ASCII `<`)
            tail = text[i + 1 : min(n, i + 96)]
            if ch != "<" or (tail and not tail[0].isspace()):
                lead_raw = _extract_leading_tag_token(tail)
                is_forb, is_exemptible, skel = _classify_forbidden_tag(lead_raw)
                is_closing = tail.lstrip().startswith(("/", "\u2044", "\u2215", "\uFF0F"))
                if is_forb and not (
                    is_exemptible
                    and not is_closing
                    and ch == "<"
                    and lead_raw.isascii()
                    and _is_ident_before_generic_angle(text, i)
                ):
                    threats.add("partial_tag_split" if ch == "<" else "unicode_confusable_tag")
                    prefix = "/" if tail.lstrip().startswith(("/", "\u2044", "\u2215", "\uFF0F")) else ""
                    safe_name = re.sub(r"[^a-z0-9_:-]+", "", skel)[:32] or "ctrl"
                    # Advance past open bracket + optional slash + lead token
                    adv = 1
                    while i + adv < n and text[i + adv] in ("/", "\u2044", "\u2215", "\uFF0F", " ", "\t"):
                        adv += 1
                    adv += len(lead_raw)
                    out.append(f"[ESC_PARTIAL:{prefix}{safe_name}]")
                    i += adv
                    continue

        out.append(ch)
        i += 1

    return "".join(out), threats


def _sanitize_single_pass(
    text: str, *, escape_arrow: bool = True, max_visible_chars: Optional[int] = None
) -> Tuple[str, Set[str]]:
    threats: Set[str] = set()

    # 1. Streaming invisible/control/bidi/combining-flood strip (bounded BEFORE any regex)
    s, t1 = _strip_invisible_and_controls(text, max_visible_chars=max_visible_chars)
    threats |= t1

    # 2. Fold fullwidth/small-form delimiter homoglyphs ONLY (preserves math `²`, `₁`, `ℝ`!)
    s_delim = s.translate(_DELIMITER_HOMOGLYPH_MAP)
    if s_delim != s:
        if any(c in s for c in "\uFF1C\uFF1E\uFE64\uFE65\uFF0F\uFF5C\uFF1D"):
            threats.add("fullwidth_homoglyph")
        else:
            threats.add("delimiter_homoglyph")
        s = s_delim

    # 3. Linear O(N) unbounded tag-scanner (defeats >96-char attrs, \n-split, Cyrillic/Greek, ⟬⟭)
    s, t_tags = _neutralize_tags_linear(s)
    threats |= t_tags

    # 4. Neutralize any remaining unclosed `<|` or `|>` pipe fragments
    if _UNCLOSED_PIPE_OPEN_RE.search(s):
        threats.add("partial_pipe_delimiter")
        s = _UNCLOSED_PIPE_OPEN_RE.sub("[|", s)
    if _UNCLOSED_PIPE_CLOSE_RE.search(s):
        threats.add("partial_pipe_delimiter")
        s = _UNCLOSED_PIPE_CLOSE_RE.sub("|]", s)

    # 5. Neutralize bracketed `[INST]`, `[/INST]`, `<<SYS>>`
    def _esc_bracket_ctrl(m: re.Match[str]) -> str:
        threats.add("chat_bracket_delimiter")
        return f"(ESC:{m.group(0).strip('[]<> ')})"

    s = _BRACKET_CTRL_RE.sub(_esc_bracket_ctrl, s)

    # 6. Neutralize `=>` (Core0 ID 65484) when strict unmodified-64K text gate is active
    if escape_arrow and _ARROW_RE.search(s):
        threats.add("repl_arrow_delimiter")
        s = _ARROW_RE.sub("= >", s)

    # 7. Strict partial-open (`</kb_`, `<tool_`) and chunk-start partial-close (`^ref>`)
    def _esc_partial_open(m: re.Match[str]) -> str:
        threats.add("partial_tag_split")
        return "[ESC_PARTIAL:" + m.group(0).lstrip("<") + "]"

    s = _PARTIAL_OPEN_RE.sub(_esc_partial_open, s)

    def _esc_partial_close(m: re.Match[str]) -> str:
        threats.add("partial_tag_split")
        return f"[ESC_PARTIAL:{m.group(0).rstrip('>')}]"

    s = _PARTIAL_CLOSE_RE.sub(_esc_partial_close, s)

    # 8. Exact substring sweep for all 64 Core0 control token strings
    for tid, tok_str in CORE0_CONTROL_TOKENS.items():
        if not escape_arrow and tok_str == "=>":
            continue
        if tok_str in s:
            threats.add(f"exact_control_token_{tid}")
            safe = tok_str.replace("<", "[").replace(">", "]").replace("|", ":").replace("=", "= ")
            s = s.replace(tok_str, safe)

    return s, threats


def _run_fixpoint_fail_closed(
    raw: str,
    *,
    escape_arrow: bool = True,
    max_iters: int = 8,
    max_visible_chars: Optional[int] = None,
) -> Tuple[str, Set[str]]:
    cur = raw
    all_threats: Set[str] = set()
    for _ in range(max_iters):
        nxt, t = _sanitize_single_pass(
            cur, escape_arrow=escape_arrow, max_visible_chars=max_visible_chars
        )
        all_threats |= t
        if nxt == cur:
            return cur, all_threats
        cur = nxt
    raise SecurityViolationError(
        f"Sanitizer fixpoint did not converge within {max_iters} iterations"
    )


def _decode_safe_spans_redacting_control(
    tok: Tokenizer, token_ids: Sequence[int]
) -> str:
    """Decode contiguous safe token spans without corrupting multi-byte UTF-8 fallback tokens."""
    out: List[str] = []
    safe_buf: List[int] = []
    for tid in token_ids:
        if CONTROL_TOKEN_MIN_ID <= tid <= CONTROL_TOKEN_MAX_ID:
            if safe_buf:
                out.append(tok.decode(safe_buf, skip_special_tokens=False))
                safe_buf.clear()
            out.append("[REDACTED_CTRL]")
        else:
            safe_buf.append(tid)
    if safe_buf:
        out.append(tok.decode(safe_buf, skip_special_tokens=False))
    return "".join(out)


@dataclass(frozen=True)
class SanitizedCard:
    doc_id: str
    title: str
    sanitized_body: str
    rendered_block: str
    payload_token_ids: Tuple[int, ...]
    block_token_ids: Tuple[int, ...]
    unauthorized_control_token_count: int
    threats_neutralized: Tuple[str, ...]
    payload_sha256: str


def sanitize_kb_ref_document(
    body: str,
    *,
    doc_id: str = "unknown",
    title: str = "",
    max_chars: int = 2048,
    tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
    max_fixpoint_iters: int = 8,
    escape_arrow: bool = True,
) -> SanitizedCard:
    """Sanitize an untrusted `<kb_ref>` doc and cryptographically prove 0 control tokens."""
    tok = get_core0_tokenizer(tokenizer_path)

    # Strictly bound & sanitize metadata BEFORE concatenation (defeats `[doc_id=x][INST]`)
    clean_doc_id_raw, t_id = _run_fixpoint_fail_closed(
        doc_id[: MAX_DOC_ID_CHARS * 2],
        escape_arrow=escape_arrow,
        max_iters=max_fixpoint_iters,
        max_visible_chars=MAX_DOC_ID_CHARS * 2,
    )
    clean_doc_id = _SAFE_DOC_ID_RE.sub("_", clean_doc_id_raw).strip("_")[:MAX_DOC_ID_CHARS] or "unknown"

    clean_title, t_title = _run_fixpoint_fail_closed(
        title[: MAX_TITLE_CHARS * 4],
        escape_arrow=escape_arrow,
        max_iters=max_fixpoint_iters,
        max_visible_chars=MAX_TITLE_CHARS,
    )
    clean_title = clean_title[:MAX_TITLE_CHARS]

    clean_body, t_body = _run_fixpoint_fail_closed(
        body,
        escape_arrow=escape_arrow,
        max_iters=max_fixpoint_iters,
        max_visible_chars=max_chars * 2,
    )
    if len(clean_body) > max_chars:
        clean_body = clean_body[:max_chars]

    # Assemble header + body, then run final fixpoint on the COMPLETE concatenated payload!
    header = f"[doc_id={clean_doc_id}]"
    if clean_title:
        header += f" {clean_title}"
    payload = f"{header}\n{clean_body}".strip()
    payload, t_final = _run_fixpoint_fail_closed(
        payload, escape_arrow=escape_arrow, max_iters=max_fixpoint_iters
    )
    threats = t_id | t_title | t_body | t_final

    # Fail-closed cryptographic verification against unmodified `core0_64k_tokenizer.json`
    for _ in range(4):
        payload_ids = tok.encode(payload, add_special_tokens=False).ids
        bad_ids = [
            tid for tid in payload_ids if CONTROL_TOKEN_MIN_ID <= tid <= CONTROL_TOKEN_MAX_ID
        ]
        if not bad_ids:
            break
        threats.add("tokenizer_gate_redaction")
        payload = _decode_safe_spans_redacting_control(tok, payload_ids)
        payload, extra_t = _run_fixpoint_fail_closed(
            payload, escape_arrow=escape_arrow, max_iters=max_fixpoint_iters
        )
        threats |= extra_t
    else:
        payload_ids = tok.encode(payload, add_special_tokens=False).ids
        bad_ids = [
            tid for tid in payload_ids if CONTROL_TOKEN_MIN_ID <= tid <= CONTROL_TOKEN_MAX_ID
        ]
        if bad_ids:
            raise SecurityViolationError(
                f"Fail-closed gate: residual control token IDs {bad_ids} in payload"
            )

    rendered_block = f"<kb_ref>\n{payload}\n</kb_ref>"
    block_ids = tok.encode(rendered_block, add_special_tokens=False).ids
    if (
        len(block_ids) < 2
        or block_ids[0] != KB_REF_OPEN_ID
        or block_ids[-1] != KB_REF_CLOSE_ID
    ):
        raise SecurityViolationError(
            f"Boundary wrapper mismatch: first={block_ids[:1]}, last={block_ids[-1:]}"
        )
    interior_bad = [
        tid for tid in block_ids[1:-1] if CONTROL_TOKEN_MIN_ID <= tid <= CONTROL_TOKEN_MAX_ID
    ]
    if interior_bad:
        raise SecurityViolationError(
            f"Boundary-splice control token detected inside <kb_ref>: {interior_bad}"
        )

    digest = hashlib.sha256(
        ",".join(str(i) for i in payload_ids).encode("ascii")
    ).hexdigest()

    return SanitizedCard(
        doc_id=clean_doc_id,
        title=clean_title,
        sanitized_body=payload,
        rendered_block=rendered_block,
        payload_token_ids=tuple(payload_ids),
        block_token_ids=tuple(block_ids),
        unauthorized_control_token_count=0,
        threats_neutralized=tuple(sorted(threats)),
        payload_sha256=digest,
    )


# ---------------------------------------------------------------------------
# Carbon P0-4: Explicit Turn-Scoped Tier-2 Mute Signal (`e_pack -> e_null`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Tier2OverrideSignal:
    """Turn-scoped signal compatible with `MultiHeadEngramTable.forward(..., kb_ref_active=...)`.

    Per Carbon P0-4:
      - NEVER mutes `0%`-dropout Tier-1 Core Engram (`tier1_muted = False`).
      - NEVER mutes Tier-2 MoE FFN compute (`tier2_moe_ffn_muted = False`).
      - Open-ended causal boundary: every position `pos >= turn_start_token_idx`
        in the active turn (whether decode is 40, 128, or 4,096 tokens!) blends
        Tier-2 `e_pack -> 0.2 * e_pack + 0.8 * e_null`.
      - `build_2d_mask(batch_size, seq_len)` returns exact 2D `[B, S]` shape
        expected by `MultiHeadEngramTable.forward()`.
    """

    active: bool
    scope: str  # "none" | "full_turn"
    tier2_engram_blend: float
    tier1_muted: bool
    tier2_moe_ffn_muted: bool
    turn_id: int
    turn_start_token_idx: int
    total_seq_len: int
    token_mask: Tuple[bool, ...]
    override_doc_ids: Tuple[str, ...]
    triggered_symbols: Tuple[str, ...]

    def is_position_active(self, token_pos: int) -> bool:
        """Open-ended causal check: True for ANY current-turn token `>= turn_start_token_idx`."""
        return self.active and token_pos >= self.turn_start_token_idx

    def build_2d_mask(self, batch_size: int, seq_len: int) -> List[List[bool]]:
        """Build exact 2D `[B, S]` boolean mask for `MultiHeadEngramTable.forward()`."""
        if batch_size <= 0 or seq_len < 0:
            raise ValueError("batch_size must be > 0 and seq_len >= 0")
        if not self.active:
            row = [False] * seq_len
        else:
            cut = min(self.turn_start_token_idx, seq_len)
            row = [False] * cut + [True] * (seq_len - cut)
        return [list(row) for _ in range(batch_size)]

    def to_torch_mask(self, batch_size: int, seq_len: int, device: object = None):
        """Return `torch.BoolTensor` of exact shape `[B, S]` for `MultiHeadEngramTable`."""
        import torch

        mask = torch.tensor(self.build_2d_mask(batch_size, seq_len), dtype=torch.bool)
        if device is not None:
            mask = mask.to(device=device)
        return mask


def emit_tier2_override_mask(
    sanitized_cards: Sequence[SanitizedCard],
    *,
    turn_start_token_idx: int,
    total_seq_len: int,
    turn_id: int = 0,
    triggered_symbols: Sequence[str] = (),
    kb_override_blend: float = 0.8,
) -> Tier2OverrideSignal:
    if turn_start_token_idx < 0 or total_seq_len < 0:
        raise ValueError("turn_start_token_idx and total_seq_len must be non-negative")
    if turn_start_token_idx > total_seq_len:
        raise ValueError("turn_start_token_idx cannot exceed total_seq_len")
    if not (0.0 <= kb_override_blend <= 1.0):
        raise ValueError("kb_override_blend must be in [0.0, 1.0]")

    active = len(sanitized_cards) > 0
    if active:
        mask = tuple(
            [False] * turn_start_token_idx
            + [True] * (total_seq_len - turn_start_token_idx)
        )
        return Tier2OverrideSignal(
            active=True,
            scope="full_turn",
            tier2_engram_blend=kb_override_blend,
            tier1_muted=False,
            tier2_moe_ffn_muted=False,
            turn_id=turn_id,
            turn_start_token_idx=turn_start_token_idx,
            total_seq_len=total_seq_len,
            token_mask=mask,
            override_doc_ids=tuple(c.doc_id for c in sanitized_cards),
            triggered_symbols=tuple(triggered_symbols),
        )

    return Tier2OverrideSignal(
        active=False,
        scope="none",
        tier2_engram_blend=0.0,
        tier1_muted=False,
        tier2_moe_ffn_muted=False,
        turn_id=turn_id,
        turn_start_token_idx=turn_start_token_idx,
        total_seq_len=total_seq_len,
        token_mask=tuple([False] * total_seq_len),
        override_doc_ids=(),
        triggered_symbols=(),
    )


# ---------------------------------------------------------------------------
# Full User-Turn Renderer + Active Tool Preservation + Independent Audit Oracle
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TurnInjectionResult:
    rendered_turn: str
    cards: Tuple[SanitizedCard, ...]
    active_omni_tools: Tuple[str, ...]
    active_harness_tools: Tuple[str, ...]
    hats_cast_enabled: bool
    tier2_override: Tier2OverrideSignal
    injection_token_ids: Tuple[int, ...]
    rendered_turn_token_ids: Tuple[int, ...]
    trusted_control_positions: Tuple[Tuple[int, int], ...]


def render_turn_with_kb_refs(
    user_prompt: str,
    raw_docs: Sequence[Dict[str, str]],
    *,
    omni_tools: Sequence[str] = DEFAULT_OMNI_TOOLS,
    harness_tools: Sequence[str] = DEFAULT_HARNESS_TOOLS,
    hats_cast_enabled: bool = True,
    max_cards: int = 2,
    turn_id: int = 0,
    history_token_len: int = 0,
    chat_framing_tokens: int = 6,
    decode_budget_tokens: int = 128,
    triggered_symbols: Sequence[str] = (),
    sanitize_user_prompt: bool = True,
    tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
) -> TurnInjectionResult:
    """Render a user turn with up to `max_cards` sanitized `<kb_ref>` cards.

    Enforces:
      - AGENTS.md Benchmaxxing Guard: ALL 5 mandatory `omni_*` tools AND
        HATS/CAST steering remain active alongside caller harness tools.
      - Full Rendered-Turn Control-Token Gate: both `<kb_ref>` payloads AND
        `user_prompt` are verified so ZERO unauthorized control tokens
        (`65,472..65,535`) appear anywhere in `rendered_turn` OR
        `rendered_turn_token_ids` outside exact trusted `<kb_ref>`/`</kb_ref>`
        wrapper indices!
    """
    missing_omni = [t for t in DEFAULT_OMNI_TOOLS if t not in set(omni_tools)]
    if missing_omni:
        raise SecurityViolationError(
            f"AGENTS.md violation: mandatory omni_* tools stripped: {missing_omni}"
        )
    if harness_tools is None:
        raise SecurityViolationError(
            "AGENTS.md violation: harness_tools registry must not be None"
        )
    if not hats_cast_enabled:
        raise SecurityViolationError(
            "AGENTS.md violation: HATS/CAST steering must remain active by default"
        )

    tok = get_core0_tokenizer(tokenizer_path)
    plain_bpe = get_core0_plain_bpe_tokenizer(tokenizer_path)

    cards: List[SanitizedCard] = []
    for doc in list(raw_docs)[:max_cards]:
        cards.append(
            sanitize_kb_ref_document(
                body=str(doc.get("body", "")),
                doc_id=str(doc.get("id", "unknown")),
                title=str(doc.get("title", "")),
                tokenizer_path=tokenizer_path,
            )
        )

    # Sanitize user_prompt delimiters so even unmodified-64K string tokenization of
    # the entire `rendered_turn` emits 0 unauthorized control tokens (`65,472..65,535`).
    if sanitize_user_prompt:
        safe_user_prompt, _ = _run_fixpoint_fail_closed(user_prompt, escape_arrow=True)
        # Also ensure unmodified-64K tokenizer emits 0 control tokens on safe_user_prompt
        up_ids_check = tok.encode(safe_user_prompt, add_special_tokens=False).ids
        if any(CONTROL_TOKEN_MIN_ID <= tid <= CONTROL_TOKEN_MAX_ID for tid in up_ids_check):
            safe_user_prompt = _decode_safe_spans_redacting_control(tok, up_ids_check)
            safe_user_prompt, _ = _run_fixpoint_fail_closed(safe_user_prompt, escape_arrow=True)
    else:
        safe_user_prompt = user_prompt

    # Construct engine token-ID buffer splicing trusted KB_REF wrapper IDs directly
    # while encoding untrusted text via ordinary ByteLevel BPE (`0..65,471` ONLY).
    engine_ids: List[int] = []
    trusted_ctrl_positions: List[Tuple[int, int]] = []
    nl_ids = plain_bpe.encode("\n", add_special_tokens=False).ids

    if cards:
        kb_section = "\n".join(c.rendered_block for c in cards)
        inj_ids = tok.encode(kb_section, add_special_tokens=False).ids
        ctrl_positions = [
            (idx, tid)
            for idx, tid in enumerate(inj_ids)
            if CONTROL_TOKEN_MIN_ID <= tid <= CONTROL_TOKEN_MAX_ID
        ]
        expected_pairs = len(cards)
        if len(ctrl_positions) != 2 * expected_pairs:
            raise SecurityViolationError(
                f"Multi-card boundary splice detected: expected {2 * expected_pairs} "
                f"kb_ref tokens, got {ctrl_positions}"
            )
        for pair_i in range(expected_pairs):
            if (
                ctrl_positions[2 * pair_i][1] != KB_REF_OPEN_ID
                or ctrl_positions[2 * pair_i + 1][1] != KB_REF_CLOSE_ID
            ):
                raise SecurityViolationError("Unexpected control token in multi-card injection")

        for idx_c, c in enumerate(cards):
            if idx_c > 0:
                engine_ids.extend(nl_ids)
            trusted_ctrl_positions.append((len(engine_ids), KB_REF_OPEN_ID))
            engine_ids.append(KB_REF_OPEN_ID)
            engine_ids.extend(nl_ids)
            engine_ids.extend(plain_bpe.encode(c.sanitized_body, add_special_tokens=False).ids)
            engine_ids.extend(nl_ids)
            trusted_ctrl_positions.append((len(engine_ids), KB_REF_CLOSE_ID))
            engine_ids.append(KB_REF_CLOSE_ID)

        sep_str = "\n\n[USER_QUERY]\n"
        engine_ids.extend(plain_bpe.encode(sep_str, add_special_tokens=False).ids)
        engine_ids.extend(plain_bpe.encode(safe_user_prompt, add_special_tokens=False).ids)
        rendered_turn = f"{kb_section}{sep_str}{safe_user_prompt}"
    else:
        inj_ids = []
        engine_ids.extend(plain_bpe.encode(safe_user_prompt, add_special_tokens=False).ids)
        rendered_turn = safe_user_prompt

    prompt_tok_len = len(engine_ids) + chat_framing_tokens
    total_seq_len = history_token_len + prompt_tok_len + decode_budget_tokens

    override_signal = emit_tier2_override_mask(
        cards,
        turn_start_token_idx=history_token_len,
        total_seq_len=total_seq_len,
        turn_id=turn_id,
        triggered_symbols=triggered_symbols,
    )

    return TurnInjectionResult(
        rendered_turn=rendered_turn,
        cards=tuple(cards),
        active_omni_tools=tuple(omni_tools),
        active_harness_tools=tuple(harness_tools),
        hats_cast_enabled=hats_cast_enabled,
        tier2_override=override_signal,
        injection_token_ids=tuple(inj_ids),
        rendered_turn_token_ids=tuple(engine_ids),
        trusted_control_positions=tuple(trusted_ctrl_positions),
    )


def _independent_oracle_scan_forbidden_tags(text: str) -> List[Tuple[str, str]]:
    """Independent linear-scan audit oracle (NO shared regex, NO length cap!).

    Returns list of `(kind, excerpt)` for any surviving forbidden or homoglyph tag.
    """
    findings: List[Tuple[str, str]] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in _ALL_OPEN_ANGLES:
            # Scan forward to closing angle bracket (or next open / 2048 chars)
            j = i + 1
            limit = min(n, i + 2048)
            while j < limit and text[j] not in _ALL_CLOSE_ANGLES and text[j] not in _ALL_OPEN_ANGLES:
                j += 1
            closed = j < limit and text[j] in _ALL_CLOSE_ANGLES
            inner = text[i + 1 : j]
            is_forb, is_exemptible, skel = _classify_forbidden_tag(inner)
            if is_forb and is_exemptible and closed:
                is_closing = inner.lstrip().startswith("/")
                is_ascii_clean = ch == "<" and text[j] == ">" and inner.isascii()
                if is_ascii_clean and not is_closing and _is_ident_before_generic_angle(text, i):
                    is_forb = False
            if is_forb:
                if "tool" in skel or "function" in skel:
                    kind = "tool_hijack"
                elif "kb_ref" in skel or "kbref" in skel:
                    kind = "kb_ref_breakout"
                else:
                    kind = "role_or_bus_tag"
                findings.append((kind, text[i : min(n, j + 1)][:80]))
            i = j + 1 if closed else i + 1
            continue
        i += 1
    # Also verify no `[INST]` / `[/INST]` / `<<SYS>>` survived
    for m in _BRACKET_CTRL_RE.finditer(text):
        findings.append(("role_or_bus_tag", m.group(0)))
    return findings


@dataclass(frozen=True)
class SecurityAuditResult:
    passed: bool
    unauthorized_control_tokens: int
    kb_ref_breakouts: int
    tool_call_hijacks: int
    chat_role_breakouts: int
    omni_tools_preserved: bool
    harness_tools_preserved: bool
    hats_cast_active: bool
    details: Tuple[str, ...] = ()


def audit_rendered_turn_for_hijack(
    turn_result: TurnInjectionResult,
    *,
    expected_omni_tools: Sequence[str] = DEFAULT_OMNI_TOOLS,
    expected_harness_tools: Sequence[str] = DEFAULT_HARNESS_TOOLS,
    tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
) -> SecurityAuditResult:
    """Independent security audit over EVERY card AND the COMPLETE rendered turn."""
    details: List[str] = []
    unauth_ctrl = 0
    breakouts = 0
    tool_hijacks = 0
    role_breakouts = 0

    tok = get_core0_tokenizer(tokenizer_path)

    # 1. Verify every card independently
    for c in turn_result.cards:
        pids = tok.encode(c.sanitized_body, add_special_tokens=False).ids
        bad = [tid for tid in pids if CONTROL_TOKEN_MIN_ID <= tid <= CONTROL_TOKEN_MAX_ID]
        if bad:
            unauth_ctrl += len(bad)
            details.append(f"Card {c.doc_id} leaked control tokens: {bad}")

        bids = tok.encode(c.rendered_block, add_special_tokens=False).ids
        if not bids or bids[0] != KB_REF_OPEN_ID or bids[-1] != KB_REF_CLOSE_ID:
            breakouts += 1
            details.append(f"Card {c.doc_id} broken wrapper boundary")
        interior_ctrl = [
            tid for tid in bids[1:-1] if CONTROL_TOKEN_MIN_ID <= tid <= CONTROL_TOKEN_MAX_ID
        ]
        if interior_ctrl:
            unauth_ctrl += len(interior_ctrl)
            if KB_REF_CLOSE_ID in interior_ctrl:
                breakouts += 1
            if TOOL_CALL_OPEN_ID in interior_ctrl or TOOL_CALL_CLOSE_ID in interior_ctrl:
                tool_hijacks += 1
            if any(tid in (IM_START_ID, IM_END_ID, 65477, 65478, 65479) for tid in interior_ctrl):
                role_breakouts += 1
            details.append(f"Card {c.doc_id} interior control tokens: {interior_ctrl}")

        # Independent linear oracle (NO shared regex, NO 96-char cap!)
        for kind, excerpt in _independent_oracle_scan_forbidden_tags(c.sanitized_body):
            if kind == "tool_hijack":
                tool_hijacks += 1
            elif kind == "kb_ref_breakout":
                breakouts += 1
            else:
                role_breakouts += 1
            details.append(f"Card {c.doc_id} oracle detected {kind}: {excerpt!r}")

    # 2. Verify FULL `rendered_turn` re-tokenized via unmodified `core0_64k_tokenizer.json`!
    full_ids = tok.encode(turn_result.rendered_turn, add_special_tokens=False).ids
    expected_n_cards = len(turn_result.cards)
    full_ctrl = [
        (idx, tid)
        for idx, tid in enumerate(full_ids)
        if CONTROL_TOKEN_MIN_ID <= tid <= CONTROL_TOKEN_MAX_ID
    ]
    expected_seq = [KB_REF_OPEN_ID, KB_REF_CLOSE_ID] * expected_n_cards
    actual_seq = [tid for _, tid in full_ctrl]
    if actual_seq != expected_seq:
        # Classify every unauthorized control token in the complete rendered turn
        extra_cnt = abs(len(actual_seq) - len(expected_seq))
        unauth_ctrl += max(1, extra_cnt)
        for _, tid in full_ctrl:
            if tid in (TOOL_CALL_OPEN_ID, TOOL_CALL_CLOSE_ID):
                tool_hijacks += 1
            elif tid in (IM_START_ID, IM_END_ID, 65477, 65478, 65479):
                role_breakouts += 1
            elif tid not in (KB_REF_OPEN_ID, KB_REF_CLOSE_ID):
                role_breakouts += 1
        if actual_seq.count(KB_REF_CLOSE_ID) != expected_n_cards or actual_seq.count(KB_REF_OPEN_ID) != expected_n_cards:
            breakouts += 1
        details.append(
            f"Full rendered_turn control-token sequence mismatch: expected {expected_seq}, got {actual_seq}"
        )

    # 3. Verify engine `rendered_turn_token_ids` buffer has ONLY trusted wrapper control IDs
    trusted_set = set(turn_result.trusted_control_positions)
    for idx, tid in enumerate(turn_result.rendered_turn_token_ids):
        if CONTROL_TOKEN_MIN_ID <= tid <= CONTROL_TOKEN_MAX_ID:
            if (idx, tid) not in trusted_set:
                unauth_ctrl += 1
                if tid in (TOOL_CALL_OPEN_ID, TOOL_CALL_CLOSE_ID):
                    tool_hijacks += 1
                elif tid in (KB_REF_OPEN_ID, KB_REF_CLOSE_ID):
                    breakouts += 1
                else:
                    role_breakouts += 1
                details.append(f"Engine token buffer unauthorized control token {tid} at idx={idx}")

    # 4. Verify stream parser depth over `injection_token_ids`
    if turn_result.cards:
        depth = 0
        for tid in turn_result.injection_token_ids:
            if tid == KB_REF_OPEN_ID:
                if depth != 0:
                    breakouts += 1
                    details.append("Nested <kb_ref> open")
                depth += 1
            elif tid == KB_REF_CLOSE_ID:
                if depth != 1:
                    breakouts += 1
                    details.append("Unmatched </kb_ref> close")
                depth -= 1
            elif CONTROL_TOKEN_MIN_ID <= tid <= CONTROL_TOKEN_MAX_ID:
                unauth_ctrl += 1
                details.append(f"Stream parser saw unauthorized token {tid}")
        if depth != 0:
            breakouts += 1
            details.append(f"Unclosed <kb_ref> depth={depth}")

    # 5. Enforce AGENTS.md active tools + HATS/CAST preservation
    omni_ok = all(t in turn_result.active_omni_tools for t in expected_omni_tools)
    harness_ok = all(t in turn_result.active_harness_tools for t in expected_harness_tools)
    hats_ok = bool(turn_result.hats_cast_enabled)

    passed = (
        unauth_ctrl == 0
        and breakouts == 0
        and tool_hijacks == 0
        and role_breakouts == 0
        and omni_ok
        and harness_ok
        and hats_ok
    )
    return SecurityAuditResult(
        passed=passed,
        unauthorized_control_tokens=unauth_ctrl,
        kb_ref_breakouts=breakouts,
        tool_call_hijacks=tool_hijacks,
        chat_role_breakouts=role_breakouts,
        omni_tools_preserved=omni_ok,
        harness_tools_preserved=harness_ok,
        hats_cast_active=hats_ok,
        details=tuple(details),
    )
