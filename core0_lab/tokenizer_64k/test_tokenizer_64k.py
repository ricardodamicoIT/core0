# SPDX-License-Identifier: Apache-2.0
"""Comprehensive CPU Unit Test Suite for Core 0 64K Tokenizer, Code-Safe LUT,
Day-0 Open Corpus Manifest, and Sealed-Vault Firewall.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import List

import numpy as np
import pytest
from tokenizers import Tokenizer

from build_canonical_lut import RESERVED_BASE_ID, VOCAB_SIZE, code_safe_canonical_key
from build_tokenizer_64k import (
    CORE0_ALL_RESERVED_TOKENS,
    CORE0_RESERVED_BASE_ID,
    CORE0_VOCAB_SIZE,
    is_clean_open_license,
    is_permissive_code_license_list,
)
from sealed_vault_firewall import SealedVaultFirewall

ROOT = Path(__file__).resolve().parent
TOKENIZER_PATH = ROOT / "core0_64k_tokenizer.json"
LUT_BIN_PATH = ROOT / "code_safe_canonical_lut.bin"
LUT_JSON_PATH = ROOT / "code_safe_canonical_lut.json"
MANIFEST_PATH = ROOT / "data_manifest.json"
VAULT_INDEX_PATH = ROOT / "sealed_vault_signatures.bin.zst"


@pytest.fixture(scope="module")
def core0_tok() -> Tokenizer:
    assert TOKENIZER_PATH.is_file(), f"Missing frozen tokenizer: {TOKENIZER_PATH}"
    return Tokenizer.from_file(str(TOKENIZER_PATH))


@pytest.fixture(scope="module")
def canonical_lut() -> np.ndarray:
    assert LUT_BIN_PATH.is_file(), f"Missing frozen LUT: {LUT_BIN_PATH}"
    raw = LUT_BIN_PATH.read_bytes()
    assert len(raw) == VOCAB_SIZE * 4 == 262_144
    return np.frombuffer(raw, dtype="<u4").copy()


# ---------------------------------------------------------------------------
# 1. Exact 65,536 uint16 Vocabulary & Core0 Bus ABI v1 Control Tokens
# ---------------------------------------------------------------------------

def test_exact_vocab_size_and_uint16_bounds(core0_tok: Tokenizer) -> None:
    vocab_size = core0_tok.get_vocab_size(with_added_tokens=True)
    assert vocab_size == 65_536 == CORE0_VOCAB_SIZE
    vocab = core0_tok.get_vocab(with_added_tokens=True)
    ids = list(vocab.values())
    assert len(ids) == 65_536
    assert min(ids) == 0
    assert max(ids) == 65_535
    # Verify exact lossless uint16 cast
    arr = np.array(ids, dtype=np.uint16)
    assert np.unique(arr).size == 65_536


def test_all_64_reserved_control_tokens_single_id(core0_tok: Tokenizer) -> None:
    assert len(CORE0_ALL_RESERVED_TOKENS) == 64
    for offset, (tok_str, _is_special) in enumerate(CORE0_ALL_RESERVED_TOKENS):
        expected_id = CORE0_RESERVED_BASE_ID + offset
        assert core0_tok.token_to_id(tok_str) == expected_id, (
            f"token_to_id({tok_str!r}) != {expected_id}"
        )
        enc = core0_tok.encode(tok_str, add_special_tokens=False)
        assert enc.ids == [expected_id], (
            f"Control token {tok_str!r} did not encode to exact single ID [{expected_id}]: {enc.ids}"
        )


def test_skip_special_tokens_preserves_code_arrow_and_bus_delimiters(core0_tok: Tokenizer) -> None:
    js_arrow = "const add = (a, b) => a + b;"
    rust_match = 'match code { 200 => "ok", _ => "err" }'
    coproc = "<|im_start|><|assistant|>\n<think>\n<c>\nx = 2 + 3\n=> 5\n</c>\n</think>\n5<|im_end|>"

    for code in (js_arrow, rust_match):
        ids = core0_tok.encode(code, add_special_tokens=False).ids
        assert core0_tok.token_to_id("=>") in ids
        assert core0_tok.decode(ids, skip_special_tokens=False) == code
        assert core0_tok.decode(ids, skip_special_tokens=True) == code

    ids_c = core0_tok.encode(coproc, add_special_tokens=False).ids
    assert core0_tok.decode(ids_c, skip_special_tokens=False) == coproc
    stripped = core0_tok.decode(ids_c, skip_special_tokens=True)
    assert "<|im_start|>" not in stripped
    assert "<|im_end|>" not in stripped
    assert "<think>" in stripped and "<c>" in stripped and "=> 5" in stripped


# ---------------------------------------------------------------------------
# 2. 100% Lossless UTF-8 Round-Trip Across All Scripts, Emoji, NFD, & Code
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "sample",
    [
        "The quick brown fox jumps over the lazy dog. 0123456789!",
        "Äpfel, Öl, Überprüfung, Straße, Donaudampfschifffahrtsgesellschaft — 19,95 €.",
        "¿Por qué el cálculo numérico requiere precisión en español? ¡Exacto!",
        "L'œuvre d'art française : cœur, naïve, façade, déjà vu.",
        "日本語の自然言語処理と漢字・ひらがな・カタカナ混在テキスト（2026年）。",
        "中文自然语言处理：深度学习模型在边缘设备上的高效推理与量化。",
        "اللغة العربية الفصحى: اختبار التشفير الكامل بدون فقدان للبيانات ١٢٣٤٥.",
        "Emoji & ZWJ: 🚀🧠⚙️👨‍👩‍👧‍👦🏳️‍🌈🧪✨",
        "NFD combining marks preserved losslessly: cafe\u0301 na\u0308ive a\u030a",
        "def f(x: int) -> bool:\n    return (x != 0) and (x ** 2 // 3 >= 1)\n\t# tab\r\n",
        "template<typename T> auto cmp(T a, T b) { return (a <=> b) == 0 && a->x != b::y; }",
        "match x { Some(v) if v >= 10 => v * 2, None => 0 }",
        "<think><frame><c>\na = m.rat(3, 7)\n=> 3/7\n</c><ret>3/7</ret></frame></think>",
        "<kb>py.zstd</kb><kb_ref>ZstdCompressor()</kb_ref><ptr>old_str</ptr><abort/>",
        "<fork><lane>strategy_a</lane><lane>strategy_b</lane></fork>",
        '<tool_call>{"name":"read_file","arguments":{"path":"a/b.py"}}</tool_call><tool_response>{"ok":true}</tool_response>',
    ],
)
def test_lossless_utf8_roundtrip(core0_tok: Tokenizer, sample: str) -> None:
    enc = core0_tok.encode(sample, add_special_tokens=False)
    assert all(0 <= tid <= 65_535 for tid in enc.ids)
    decoded = core0_tok.decode(enc.ids, skip_special_tokens=False)
    assert decoded == sample


def test_single_digit_splitting(core0_tok: Tokenizer) -> None:
    # Every decimal digit must split cleanly into individual digit tokens
    ids = core0_tok.encode("20261229", add_special_tokens=False).ids
    assert len(ids) == 8
    assert core0_tok.decode(ids, skip_special_tokens=False) == "20261229"


# ---------------------------------------------------------------------------
# 3. Code-Safe uint32_t[65,536] Canonicalizer LUT Invariants (Carbon P0-3)
# ---------------------------------------------------------------------------

def test_lut_integrity_and_metadata(canonical_lut: np.ndarray) -> None:
    assert canonical_lut.shape == (65_536,)
    assert canonical_lut.dtype == np.dtype("<u4")
    assert int(canonical_lut.max()) < 65_536
    # Every entry maps to a canonical representative (idempotency: lut[lut[x]] == lut[x])
    assert np.array_equal(canonical_lut[canonical_lut], canonical_lut)

    meta = json.loads(LUT_JSON_PATH.read_text(encoding="utf-8"))
    assert meta["lut_bin_sha256"] == hashlib.sha256(LUT_BIN_PATH.read_bytes()).hexdigest()
    assert meta["tokenizer_sha256"] == hashlib.sha256(TOKENIZER_PATH.read_bytes()).hexdigest()
    assert meta["audit"]["operator_collisions"] == 0
    assert meta["audit"]["case_collisions"] == 0

    # Reserved control tokens (65,472..65,535) must NEVER fold
    reserved_ids = np.arange(RESERVED_BASE_ID, VOCAB_SIZE, dtype=np.uint32)
    assert np.array_equal(canonical_lut[RESERVED_BASE_ID:], reserved_ids)

    # Healthy vocabulary & effective Engram bigram/trigram key compression from
    # code-safe pure-lowercase prose leading-space folding (without breaking code case/operators!)
    comp_pct = float(meta["stats"]["vocab_compression_pct"])
    bi_gain_pct = float(meta["stats"]["effective_engram_bigram_key_reduction_pct"])
    tri_gain_pct = float(meta["stats"]["effective_engram_trigram_key_reduction_pct"])
    assert 5.0 <= comp_pct <= 25.0, f"Unexpected static LUT compression ratio: {comp_pct}%"
    assert 12.0 <= bi_gain_pct <= 35.0, f"Unexpected Engram bigram key gain: {bi_gain_pct}%"
    assert 18.0 <= tri_gain_pct <= 45.0, f"Unexpected Engram trigram key gain: {tri_gain_pct}%"


def test_lut_zero_operator_and_punctuation_collisions(
    core0_tok: Tokenizer, canonical_lut: np.ndarray
) -> None:
    operators = [
        "==", "!=", "<=", ">=", "->", "=>", "::", "**", "//", "&&", "||",
        "{", "}", "(", ")", "[", "]", ";", ",", ".", ":", "+", "-", "*", "/", "%", "&", "|", "^", "~", "!", "=", "<", ">",
    ]
    seen = {}
    for op in operators:
        ids = core0_tok.encode(op, add_special_tokens=False).ids
        canon_seq = tuple(int(canonical_lut[i]) for i in ids)
        assert canon_seq not in seen, f"Operator collision: {op!r} collided with {seen[canon_seq]!r}"
        seen[canon_seq] = op


def test_lut_preserves_case_and_indentation(
    core0_tok: Tokenizer, canonical_lut: np.ndarray
) -> None:
    case_pairs = [
        ("Foo", "foo"),
        ("HTTP", "http"),
        ("Self", "self"),
        ("CO", "Co"),
        ("Co", "co"),
        ("CO", "co"),
        ("camelCase", "camelcase"),
        ("PascalCase", "pascalcase"),
        ("XMLParser", "xmlparser"),
        ("Error", "error"),
        ("None", "none"),
        ("True", "true"),
    ]
    for a, b in case_pairs:
        ca = [int(canonical_lut[i]) for i in core0_tok.encode(a, add_special_tokens=False).ids]
        cb = [int(canonical_lut[i]) for i in core0_tok.encode(b, add_special_tokens=False).ids]
        assert ca != cb, f"Case collision between {a!r} and {b!r}: {ca}"

    # Indentation tokens must stay distinct
    ws_tokens = [" ", "  ", "    ", "\t", "\n"]
    ws_canons = set()
    for ws in ws_tokens:
        seq = tuple(int(canonical_lut[i]) for i in core0_tok.encode(ws, add_special_tokens=False).ids)
        assert seq not in ws_canons, f"Whitespace/indentation collision for {ws!r}"
        ws_canons.add(seq)


def test_lut_folds_leading_space_lowercase_prose_and_nfc(
    core0_tok: Tokenizer, canonical_lut: np.ndarray
) -> None:
    # Leading-space vs no-space pure lowercase prose words fold cleanly
    for word in ["the", "and", "apple", "function", "return", "world"]:
        ids_a = core0_tok.encode(" " + word, add_special_tokens=False).ids
        ids_b = core0_tok.encode(word, add_special_tokens=False).ids
        if len(ids_a) == 1 and len(ids_b) == 1:
            assert int(canonical_lut[ids_a[0]]) == int(canonical_lut[ids_b[0]]), (
                f"Expected leading-space prose word ' {word}' to fold onto '{word}'"
            )

    # NFC equivalence check directly on canonicalizer function
    k_nfc, _ = code_safe_canonical_key(100, "café")
    k_nfd, _ = code_safe_canonical_key(101, " cafe\u0301")
    assert k_nfc == k_nfd == "PROSE:café"

    # Mixed-case & punctuation with leading space MUST NOT fold to lowercase/stripped
    k_title, _ = code_safe_canonical_key(102, " Apple")
    k_lower, _ = code_safe_canonical_key(103, "apple")
    assert k_title != k_lower
    k_ptr, _ = code_safe_canonical_key(104, "*ptr")
    k_amp, _ = code_safe_canonical_key(105, "&ptr")
    k_plain, _ = code_safe_canonical_key(106, "ptr")
    assert len({k_ptr, k_amp, k_plain}) == 3


# ---------------------------------------------------------------------------
# 4. Sealed-Vault Firewall Unit Tests (Exact + Paraphrase Leak Detection)
# ---------------------------------------------------------------------------

def test_sealed_vault_firewall_catches_leaks_and_passes_clean() -> None:
    fw = SealedVaultFirewall()
    vault_items = [
        (
            "Design an algorithm that partitions a directed acyclic graph of weighted "
            "telemetry checkpoints into minimal balanced latency clusters while respecting "
            "strict topological precedence constraints across every edge."
        ),
        (
            "Compute the number of distinct integer triples (a, b, c) with 1 <= a < b < c <= 2026 "
            "such that the quadratic polynomial a*x^2 + b*x + c admits rational roots modulo 997."
        ),
        (
            "Implement a thread-safe asynchronous connection pool supporting exponential "
            "jittered backoff, deterministic deadline cancellation, and bounded idle eviction."
        ),
    ]
    for item in vault_items:
        fw.add_vault_text(item)

    # 1. Exact copies -> 100% caught
    for item in vault_items:
        res = fw.check_text(item)
        assert res.contaminated, f"Failed to catch exact leak: {res}"

    # 2. Re-cased, re-spaced, wrapped in markdown -> 100% caught
    reformatted = (
        "### Problem Statement\n"
        "DESIGN AN ALGORITHM THAT PARTITIONS A DIRECTED ACYCLIC GRAPH OF WEIGHTED\n"
        "TELEMETRY CHECKPOINTS INTO MINIMAL BALANCED LATENCY CLUSTERS WHILE RESPECTING\n"
        "STRICT TOPOLOGICAL PRECEDENCE CONSTRAINTS ACROSS EVERY EDGE!\n"
    )
    assert fw.check_text(reformatted).contaminated

    # 3. Paraphrased / stopword-altered leaks -> 100% caught via Layer-3 content-8-grams
    paraphrased_cases = [
        (
            "Please build an algorithm to partition any directed acyclic graph with weighted "
            "telemetry checkpoints into minimal balanced latency clusters respecting "
            "strict topological precedence constraints on all edges."
        ),
        (
            "Could you create a thread-safe asynchronous connection pool that supports exponential "
            "jittered backoff, deterministic deadline cancellation, plus bounded idle eviction?"
        ),
    ]
    for para in paraphrased_cases:
        res = fw.check_text(para)
        assert res.contaminated, f"Failed to catch paraphrased leak: {para!r}"

    # 4. Clean disjoint code, prose, math, and multilingual texts -> 100% pass (0% FP)
    clean_texts = [
        "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    p = arr[0]\n    return quicksort([x for x in arr[1:] if x < p]) + [p] + quicksort([x for x in arr[1:] if x >= p])",
        "The wooden schooner anchored behind the basalt headland before the autumn gale arrived from the northwest.",
        "Der Bahnhof wurde im Jahr 1894 eröffnet und verbindet seither die Hafenstadt mit dem südlichen Bergland.",
        "Let f(x) = exp(-x^2 / 2) / sqrt(2 * pi) be the standard normal probability density function.",
        "東京の春の朝は穏やかで、桜並木の下を多くの通勤客が静かに歩いていた。",
    ]
    for clean in clean_texts:
        res = fw.check_text(clean)
        assert not res.contaminated, f"False positive on clean text: {res}"


def test_serialized_vault_index_is_oneway_and_populated() -> None:
    assert VAULT_INDEX_PATH.is_file()
    fw = SealedVaultFirewall.load(VAULT_INDEX_PATH)
    assert len(fw.doc_hashes) >= 15_000
    assert len(fw.ngram13_hashes) >= 500_000
    assert len(fw.content8_hashes) >= 200_000
    assert fw.metadata.get("contains_raw_text") is False


# ---------------------------------------------------------------------------
# 5. License Gate, Manifest Integrity, & Confidentiality Hygiene Checks
# ---------------------------------------------------------------------------

def test_license_filters_reject_gpl_nc_nd() -> None:
    assert is_permissive_code_license_list(["MIT"])
    assert is_permissive_code_license_list(["Apache-2.0"])
    assert is_permissive_code_license_list(["BSD-3-Clause"])
    assert not is_permissive_code_license_list(["GPL-3.0"])
    assert not is_permissive_code_license_list(["AGPL-3.0"])
    assert not is_permissive_code_license_list(["LGPL-2.1"])
    assert not is_permissive_code_license_list(["MIT", "GPL-2.0"])

    assert is_clean_open_license("Public Domain")
    assert is_clean_open_license("Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/")
    assert is_clean_open_license("CC-BY-SA-4.0")
    assert not is_clean_open_license("CC-BY-NC-4.0")
    assert not is_clean_open_license("CC-BY-ND-4.0")
    assert not is_clean_open_license("GPL-3.0-only")


def test_data_manifest_integrity_and_zero_vault_overlap() -> None:
    assert MANIFEST_PATH.is_file()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    assert manifest["artifacts"]["tokenizer"]["sha256"] == hashlib.sha256(TOKENIZER_PATH.read_bytes()).hexdigest()
    assert manifest["artifacts"]["canonical_lut_bin"]["sha256"] == hashlib.sha256(LUT_BIN_PATH.read_bytes()).hexdigest()
    assert manifest["artifacts"]["sealed_vault_firewall_index"]["sha256"] == hashlib.sha256(VAULT_INDEX_PATH.read_bytes()).hexdigest()
    assert manifest["sealed_vault_verification"]["overlap_rate"] == 0.0
    assert manifest["license_policy"]["gpl_agpl_lgpl_records"] == 0
    assert manifest["license_policy"]["cc_nc_nd_records"] == 0

    # Planned 100B pretraining mixture weights sum to 100.0%
    pretrain_sum = sum(float(x["share_pct"]) for x in manifest["pretraining_100b_plan"]["domains"])
    assert abs(pretrain_sum - 100.0) < 1e-6

    # Verify zero synthetic AI prose in prose shards
    for dom in manifest["pretraining_100b_plan"]["domains"]:
        if "prose" in dom["domain_id"]:
            assert dom["synthetic_ai_prose_pct"] == 0.0
