# SPDX-License-Identifier: Apache-2.0
"""Build & Freeze Core 0's Code-Safe Static uint32_t[65,536] Canonicalizer LUT.

Implements Carbon P0-3 from `08_UNIFIED_ENGRAM_KB_DESIGN.md` (v3):
  - Deterministic O(1) C++/Python-compatible static `uint32_t[65,536]` table
    (`code_safe_canonical_lut.bin`, exact 262,144 bytes little-endian) plus
    full auditable metadata (`code_safe_canonical_lut.json`).
  - Strict Code-Safety Invariants:
      1. NEVER folds case on code identifiers, TitleCase, camelCase, PascalCase,
         or UPPERCASE tokens (`Foo` != `foo`, `HTTP` != `http`, `Self` != `self`,
         `CO` != `Co` != `co`, `camelCase` != `camelcase`).
      2. NEVER strips or collides punctuation, operators, digits, underscores,
         or prefix symbols (`!=`, `==`, `->`, `=>`, `::`, `**`, `//`, `{`, `}`,
         `;`, `*ptr`, `&ptr`, `.ptr`, `_ptr` all stay 100% distinct).
      3. NEVER collapses indentation (`" "`, `"  "`, `"    "`, `"\\t"`, `"\\n"`,
         `"  foo"` vs `"foo"` stay strictly distinct).
      4. NEVER folds reserved Core0 Bus ABI v1 control tokens (`65,472..65,535`)
         or partial/incomplete multi-byte UTF-8 byte sequences.
      5. Safely folds ONLY leading-space vs no-space variants of pure lowercase
         alphabetic prose words (`" the"` -> `"the"`, `" apple"` -> `"apple"`,
         `" und"` -> `"und"`, `" avec"` -> `"avec"`) + Unicode NFC normalization
         & invisible zero-width stripping on purely alphabetic lowercase words.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from tokenizers import Tokenizer

VOCAB_SIZE = 65_536
RESERVED_BASE_ID = 65_472

_UNICODE_SPACE_VARIANTS = frozenset(
    {
        "\u00a0",  # NO-BREAK SPACE
        "\u2000",  # EN QUAD
        "\u2001",  # EM QUAD
        "\u2002",  # EN SPACE
        "\u2003",  # EM SPACE
        "\u2004",  # THREE-PER-EM SPACE
        "\u2005",  # FOUR-PER-EM SPACE
        "\u2006",  # SIX-PER-EM SPACE
        "\u2007",  # FIGURE SPACE
        "\u2008",  # PUNCTUATION SPACE
        "\u2009",  # THIN SPACE
        "\u200a",  # HAIR SPACE
        "\u202f",  # NARROW NO-BREAK SPACE
        "\u205f",  # MEDIUM MATHEMATICAL SPACE
        "\u3000",  # IDEOGRAPHIC SPACE
    }
)

_ZERO_WIDTH_CHARS = frozenset({"\u200b", "\u200c", "\u200d", "\ufeff"})


def _gpt2_bytes_to_unicode() -> Dict[int, str]:
    """Exact HuggingFace/GPT-2 ByteLevel byte -> printable-unicode table."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_BYTE_DECODER: Dict[str, int] = {v: k for k, v in _gpt2_bytes_to_unicode().items()}


def decode_bytelevel_token(raw_vocab_token: str) -> Optional[str]:
    """Convert a ByteLevel BPE vocab string back to its exact UTF-8 string.

    Returns None if the token represents an incomplete/invalid UTF-8 byte sequence.
    """
    try:
        raw_bytes = bytes(_BYTE_DECODER[ch] for ch in raw_vocab_token)
    except KeyError:
        return None
    try:
        return raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return None


def code_safe_canonical_key(
    tid: int,
    utf8_text: Optional[str],
    min_alpha_len: int = 2,
) -> Tuple[str, str]:
    """Compute `(canonical_key, category)` for token ID `tid`.

    Returns a canonical key string (guaranteed unique for non-folded tokens) and
    a human-readable category tag for auditing.
    """
    # 1. Reserved Core0 Bus ABI v1 control tokens NEVER fold.
    if tid >= RESERVED_BASE_ID:
        return f"__RESERVED__:{tid}", "reserved_control"

    # 2. Incomplete UTF-8 byte fragments NEVER fold.
    if utf8_text is None or utf8_text == "":
        return f"__BYTES__:{tid}", "partial_utf8_bytes"

    # 3. Pure whitespace / indentation tokens NEVER collapse multi-space/tabs/newlines.
    if utf8_text.isspace() or all(ch in _UNICODE_SPACE_VARIANTS or ch.isspace() for ch in utf8_text):
        if len(utf8_text) == 1 and utf8_text in _UNICODE_SPACE_VARIANTS:
            return "WS: ", "unicode_single_space"
        return f"WS:{utf8_text!r}", "whitespace_exact"

    # 4. Detect optional single leading space (NEVER 2+ spaces -> preserves indentation!).
    has_single_lead_space = False
    payload = utf8_text
    if utf8_text[0] == " " or utf8_text[0] in _UNICODE_SPACE_VARIANTS:
        rest = utf8_text[1:]
        if rest and not (rest[0].isspace() or rest[0] in _UNICODE_SPACE_VARIANTS):
            has_single_lead_space = True
            payload = rest
        else:
            # Indented token ("  foo", "\tfoo") stays strictly exact!
            return f"EXACT:{utf8_text}", "indented_exact"

    # 5. Strip invisible zero-width chars and apply NFC normalization ONLY if the
    #    resulting payload is strictly pure lowercase alphabetic prose.
    cleaned = "".join(ch for ch in payload if ch not in _ZERO_WIDTH_CHARS)
    if cleaned:
        norm = unicodedata.normalize("NFC", cleaned)
        # Pure alphabetic (no digits, underscores, punctuation, or operators)
        # AND strictly lowercase (`norm == norm.lower()` preserves Foo, HTTP,
        # Self, CO, Co, camelCase, PascalCase untouched!).
        if norm and len(norm) >= min_alpha_len and norm.isalpha() and norm == norm.lower():
            # Fold leading-space vs no-space variants of pure lowercase alphabetic words:
            # `" the"` -> `"the"`, `" apple"` -> `"apple"`.
            cat = "folded_lead_space_lower_prose" if has_single_lead_space else "lower_prose_base"
            return f"PROSE:{norm}", cat

    # 6. Everything else (uppercase/TitleCase/mixed-case identifiers, operators,
    #    punctuation, digits, underscores, single-char suffixes, symbols) stays
    #    100% exact and distinct!
    return f"EXACT:{utf8_text}", "exact_preserved"


def build_lut(
    tokenizer_path: Path,
    min_alpha_len: int = 2,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Construct the uint32_t[65,536] canonicalizer LUT and comprehensive audit metadata."""
    tok = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = tok.get_vocab_size(with_added_tokens=True)
    if vocab_size != VOCAB_SIZE:
        raise ValueError(f"Expected vocab_size={VOCAB_SIZE}, got {vocab_size}")

    vocab = tok.get_vocab(with_added_tokens=True)
    id_to_raw: List[str] = [""] * vocab_size
    for raw_s, tid in vocab.items():
        id_to_raw[tid] = raw_s

    canon_to_id: Dict[str, int] = {}
    lut = np.arange(vocab_size, dtype="<u4")
    category_counts: Dict[str, int] = {}
    folded_examples: List[Dict[str, object]] = []
    nfc_folded_count = 0
    lead_space_folded_count = 0

    for tid in range(vocab_size):
        raw_s = id_to_raw[tid]
        utf8_s = raw_s if tid >= RESERVED_BASE_ID else decode_bytelevel_token(raw_s)
        key, cat = code_safe_canonical_key(tid, utf8_s, min_alpha_len=min_alpha_len)
        category_counts[cat] = category_counts.get(cat, 0) + 1

        if key not in canon_to_id:
            canon_to_id[key] = tid
        canon_tid = canon_to_id[key]
        lut[tid] = np.uint32(canon_tid)

        if canon_tid != tid:
            if cat == "folded_lead_space_lower_prose":
                lead_space_folded_count += 1
            elif cat == "lower_prose_base":
                # Also catches reverse order where `" the"` had lower ID than `"the"`
                lead_space_folded_count += 1
            if utf8_s is not None and unicodedata.normalize("NFC", utf8_s.lstrip(" ")) != utf8_s.lstrip(" "):
                nfc_folded_count += 1
            if len(folded_examples) < 30:
                canon_utf8 = (
                    id_to_raw[canon_tid]
                    if canon_tid >= RESERVED_BASE_ID
                    else decode_bytelevel_token(id_to_raw[canon_tid])
                )
                folded_examples.append(
                    {
                        "from_id": tid,
                        "from_text": utf8_s,
                        "to_id": canon_tid,
                        "to_text": canon_utf8,
                    }
                )

    unique_keys = int(np.unique(lut).size)
    collapsed = vocab_size - unique_keys
    compression_pct = round(100.0 * collapsed / vocab_size, 3)
    ratio = unique_keys / vocab_size
    effective_bigram_gain_pct = round(100.0 * (1.0 - ratio ** 2), 3)
    effective_trigram_gain_pct = round(100.0 * (1.0 - ratio ** 3), 3)

    # Audit zero-collision on critical code operators, punctuation, and case-sensitive identifiers
    operator_probes = [
        "==", "!=", "<=", ">=", "->", "=>", "::", "**", "//", "&&", "||",
        "{", "}", "(", ")", "[", "]", ";", ",", ".", ":", "+", "-", "*", "/", "%", "&", "|", "^", "~", "!", "=", "<", ">",
    ]
    case_probes = [
        ("Foo", "foo"),
        ("HTTP", "http"),
        ("Self", "self"),
        ("CO", "co"),
        ("Co", "co"),
        ("CO", "Co"),
        ("String", "string"),
        ("Type", "type"),
        ("None", "none"),
        ("True", "true"),
        ("False", "false"),
        ("Error", "error"),
        ("Config", "config"),
        ("DataFrame", "dataframe"),
    ]
    prose_fold_probes = [
        (" the", "the"),
        (" and", "and"),
        (" apple", "apple"),
        (" function", "function"),
        (" return", "return"),
        (" world", "world"),
    ]

    def _single_tid(s: str) -> Optional[int]:
        ids = tok.encode(s, add_special_tokens=False).ids
        return ids[0] if len(ids) == 1 else None

    op_canon_map: Dict[str, int] = {}
    op_collisions: List[Tuple[str, str]] = []
    seen_op_ids: Dict[int, str] = {}
    for op in operator_probes:
        tid = _single_tid(op)
        if tid is not None:
            cid = int(lut[tid])
            op_canon_map[op] = cid
            if cid in seen_op_ids and seen_op_ids[cid] != op:
                op_collisions.append((seen_op_ids[cid], op))
            seen_op_ids[cid] = op

    case_collisions: List[Tuple[str, str]] = []
    case_checked = 0
    for a, b in case_probes:
        ia = tok.encode(a, add_special_tokens=False).ids
        ib = tok.encode(b, add_special_tokens=False).ids
        ca = [int(lut[x]) for x in ia]
        cb = [int(lut[x]) for x in ib]
        case_checked += 1
        if ca == cb:
            case_collisions.append((a, b))

    prose_folded_verified: List[Dict[str, object]] = []
    for a, b in prose_fold_probes:
        ia = _single_tid(a)
        ib = _single_tid(b)
        if ia is not None and ib is not None:
            prose_folded_verified.append(
                {
                    "pair": [a, b],
                    "ids": [ia, ib],
                    "canon_ids": [int(lut[ia]), int(lut[ib])],
                    "folded_equal": int(lut[ia]) == int(lut[ib]),
                }
            )

    if op_collisions:
        raise AssertionError(f"Operator collisions detected: {op_collisions}")
    if case_collisions:
        raise AssertionError(f"Case-sensitive identifier collisions detected: {case_collisions}")

    meta = {
        "schema_version": 1,
        "license": "Apache-2.0",
        "dtype": "uint32_le",
        "vocab_size": vocab_size,
        "byte_size": int(lut.nbytes),
        "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        "rules": {
            "min_alpha_len": min_alpha_len,
            "folds_leading_space_on_pure_lowercase_alpha": True,
            "unicode_nfc_on_pure_lowercase_alpha": True,
            "preserves_uppercase_titlecase_mixedcase": True,
            "preserves_all_punctuation_and_operators": True,
            "preserves_indentation_and_newlines": True,
            "preserves_reserved_control_tokens_65472_65535": True,
        },
        "stats": {
            "raw_vocab_size": vocab_size,
            "unique_canonical_keys": unique_keys,
            "collapsed_tokens": collapsed,
            "vocab_compression_pct": compression_pct,
            "effective_engram_bigram_key_reduction_pct": effective_bigram_gain_pct,
            "effective_engram_trigram_key_reduction_pct": effective_trigram_gain_pct,
            "lead_space_folded_count": lead_space_folded_count,
            "nfc_folded_count": nfc_folded_count,
            "category_counts": category_counts,
        },
        "audit": {
            "single_token_operators_verified": len(op_canon_map),
            "operator_collisions": len(op_collisions),
            "case_pairs_verified": case_checked,
            "case_collisions": len(case_collisions),
            "prose_fold_probes": prose_folded_verified,
            "sample_folded_pairs": folded_examples,
        },
    }
    return lut, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Core 0 code-safe uint32_t[65,536] canonicalizer LUT.")
    parser.add_argument(
        "--tokenizer",
        default=str(Path(__file__).resolve().parent / "core0_64k_tokenizer.json"),
    )
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent),
    )
    parser.add_argument("--min-alpha-len", type=int, default=2)
    args = parser.parse_args()

    tok_path = Path(args.tokenizer)
    out_dir = Path(args.out_dir)
    lut, meta = build_lut(tok_path, min_alpha_len=args.min_alpha_len)

    bin_path = out_dir / "code_safe_canonical_lut.bin"
    raw = lut.tobytes()
    assert len(raw) == VOCAB_SIZE * 4 == 262_144
    bin_path.write_bytes(raw)
    lut_sha256 = hashlib.sha256(raw).hexdigest()
    meta["lut_bin_file"] = bin_path.name
    meta["lut_bin_sha256"] = lut_sha256

    json_path = out_dir / "code_safe_canonical_lut.json"
    json_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "lut_bin_path": str(bin_path),
                "lut_bin_bytes": len(raw),
                "lut_bin_sha256": lut_sha256,
                "stats": meta["stats"],
                "operator_collisions": meta["audit"]["operator_collisions"],
                "case_collisions": meta["audit"]["case_collisions"],
                "prose_fold_probes": meta["audit"]["prose_fold_probes"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
