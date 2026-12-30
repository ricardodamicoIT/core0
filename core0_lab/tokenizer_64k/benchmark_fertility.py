# SPDX-License-Identifier: Apache-2.0
"""Domain Fertility Benchmark for Core 0's 64K BPE Tokenizer vs Flagship Baselines.

Measures bytes/token (higher = better compression) and tokens/100-bytes across
8 disjoint original test domains (ZERO Sealed-Vault text):
  - Python code
  - C++20 systems code
  - Rust code (including `=>` match arms)
  - English human prose
  - German human prose
  - Multilingual prose (ES, FR, JA, ZH, AR)
  - Math / LaTeX / numeric equations
  - Core 0 `<think>` + `<c> ... => ... </c>` + `<tool_call>` blocks
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

from tokenizers import Tokenizer

# Disjoint original benchmark texts (Apache-2.0, zero Sealed-Vault overlap).
BENCHMARK_SAMPLES: Dict[str, str] = {
    "python_code": '''"""Deterministic ring buffer with monotonic sequence validation."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Generic, Optional, TypeVar

T = TypeVar("T")

@dataclass
class FrameHeader:
    sequence_id: int
    checksum: int
    payload_bytes: int

class BoundedRing(Generic[T]):
    def __init__(self, capacity: int) -> None:
        if capacity <= 0 or (capacity & (capacity - 1)) != 0:
            raise ValueError("capacity must be a positive power of two")
        self._buf: list[Optional[T]] = [None] * capacity
        self._mask = capacity - 1
        self._head = 0
        self._tail = 0

    def push(self, item: T) -> bool:
        if (self._tail - self._head) > self._mask:
            return False
        self._buf[self._tail & self._mask] = item
        self._tail += 1
        return True

    def pop(self) -> Optional[T]:
        if self._head == self._tail:
            return None
        val = self._buf[self._head & self._mask]
        self._buf[self._head & self._mask] = None
        self._head += 1
        return val
''',
    "cpp_code": '''#include <cstdint>
#include <array>
#include <span>
#include <stdexcept>

namespace core0::engram {

struct alignas(16) PackedInt4Row {
    std::array<uint8_t, 16> nibbles;
};

template <size_t KHeads>
inline uint64_t mix_ngram_key(uint32_t a, uint32_t b, uint32_t c, uint64_t seed) noexcept {
    uint64_t h = seed ^ (static_cast<uint64_t>(a) << 32) ^ b;
    h ^= (static_cast<uint64_t>(c) * 0x9E3779B97F4A7C15ULL);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    return h ^ (h >> 31);
}

void lookup_canonical(std::span<const uint16_t> token_ids,
                      const uint32_t* lut_64k,
                      std::span<uint32_t> out_canon) {
    if (token_ids.size() != out_canon.size()) {
        throw std::invalid_argument("span length mismatch");
    }
    for (size_t i = 0; i < token_ids.size(); ++i) {
        out_canon[i] = lut_64k[token_ids[i]];
    }
}

} // namespace core0::engram
''',
    "rust_code": '''use std::collections::HashMap;
use std::io::{self, Read};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseToken {
    Ident(String),
    Number(i64),
    Arrow,
    DoubleColon,
    NotEqual,
    Eof,
}

pub fn classify_operator(op: &str) -> Option<ParseToken> {
    match op {
        "=>" => Some(ParseToken::Arrow),
        "::" => Some(ParseToken::DoubleColon),
        "!=" => Some(ParseToken::NotEqual),
        _ => None,
    }
}

pub fn count_byte_frequencies<R: Read>(mut reader: R) -> io::Result<HashMap<u8, usize>> {
    let mut buf = [0u8; 4096];
    let mut counts: HashMap<u8, usize> = HashMap::with_capacity(256);
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        for &byte in &buf[..n] {
            *counts.entry(byte).or_insert(0) += 1;
        }
    }
    Ok(counts)
}
''',
    "english_prose": (
        "Long before dawn reached the valley floor, the surveyors packed their brass "
        "theodolites into oiled cedar crates and checked the barometer hanging beside "
        "the timber door. Rain had fallen steadily through November, turning the red "
        "clay cart tracks into deep ruts that swallowed wagon wheels to the axle. "
        "Yet the ridge above the creek drained quickly through fractured limestone, "
        "leaving clear sightlines from the northern cairn to the river bend six miles "
        "downstream. Every measurement recorded in their leather notebooks carried "
        "both the observed bearing and the air temperature, because thermal expansion "
        "along a hundred-foot steel chain could shift a boundary marker by half an inch."
    ),
    "german_prose": (
        "Bevor die erste Morgensonne über den Bergkamm stieg, überprüften die Ingenieure "
        "sämtliche Messgeräte in der kleinen Wetterstation am Pass. In der vergangenen "
        "Nacht hatte starker Südwestwind feuchten Schnee gegen die hölzernen Fensterläden "
        "getrieben, sodass sich entlang der Außenmauer eine schmale Kruste aus Raureif "
        "gebildet hatte. Die Aufzeichnungen der letzten Jahrzehnte zeigen deutlich, wie "
        "empfindlich hochalpine Ökosysteme auf geringfügige Temperaturschwankungen und "
        "veränderte Niederschlagsmuster reagieren. Gerade deshalb dokumentieren die "
        "Forschungsteams jede Messreihe sorgfältig und vergleichen sie regelmäßig mit "
        "historischen Beobachtungen aus den benachbarten Tälern."
    ),
    "multilingual_prose": (
        "ES: La biblioteca municipal conservaba manuscritos astronómicos del siglo XVIII "
        "junto con mapas marítimos cuidadosamente restaurados.\n"
        "FR: Les chercheurs ont analysé les variations saisonnières des courants côtiers "
        "afin d'améliorer la précision des modèles climatiques régionaux.\n"
        "JA: 観測所では毎朝六時に気温と気圧を記録し、過去五十年の気象データと詳細に比較している。\n"
        "ZH: 工程师们通过优化内存布局和异步预取策略，显著降低了边缘设备上的随机读取延迟。\n"
        "AR: أظهرت القياسات الحديثة في المرصد الجبلي تحسناً ملحوظاً في دقة رصد التغيرات المناخية الموسمية."
    ),
    "math_latex": (
        r"Let $A \in \mathbb{R}^{n \times n}$ be a symmetric positive-definite matrix with "
        r"eigenvalues $0 < \lambda_1 \le \lambda_2 \le \dots \le \lambda_n$. "
        r"For any vector $x \in \mathbb{R}^n \setminus \{0\}$, the Rayleigh quotient satisfies "
        r"$\lambda_1 \le \frac{x^\top A x}{x^\top x} \le \lambda_n$. "
        r"Consider the integral $I(k) = \int_0^{\pi/2} \sin^{2k}(\theta)\,d\theta = "
        r"\frac{\pi}{2} \cdot \frac{(2k)!}{4^k (k!)^2}$. "
        r"Evaluating numerically for $k = 12$ yields $I(12) \approx 0.25281492578125$, "
        r"while $\sum_{j=1}^{100} j^3 = 25502500 = 5050^2$."
    ),
    "core0_control_c_block": (
        "<|im_start|><|user|>\nFind the determinant and exact inverse of M = [[3, 1], [5, 2]].\n<|im_end|>\n"
        "<|im_start|><|assistant|>\n<think>\nCompute determinant and inverse directly in the <c> REPL.\n"
        "<c>\nM = m.mat([[3, 1], [5, 2]])\n"
        "d = m.det(M)\n=> 1\n"
        "inv = m.inv(M)\n=> [[2, -1], [-5, 3]]\n"
        "assert M @ inv == m.eye(2)\n=> ok\n</c>\n"
        "<frame><sym>mat_inv</sym><obs>exact rational inverse</obs><ret>verified</ret></frame>\n"
        "</think>\n"
        '<tool_call>\n{"name": "omni_kb_get", "arguments": {"topic": "linalg.inv"}}\n</tool_call>\n'
        "The determinant is 1 and the exact inverse is [[2, -1], [-5, 3]].\n<|im_end|>\n"
    ),
}

DEFAULT_BASELINES: List[Tuple[str, str]] = [
    ("Qwen3.8-27B (248K)", "/srv/ai/caches/huggingface/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/c3a462cc3d38cf351f3b26cbd763469eeb74ef81/tokenizer.json"),
    ("Qwen4-35B (248K)", "/srv/ai/models/hf/Qwen_Qwen4-35B-A3B/tokenizer-compat/tokenizer.json"),
    ("Gemma-4 (262K)", "/srv/ai/models/hf/google_gemma-4-12B-it/tokenizer.json"),
    ("Inkling-2-Mini", "/srv/ai/models/source/Inkling-2-Mini-ed40e7da625f/tokenizer.json"),
]


def evaluate_tokenizer(tok: Tokenizer, samples: Dict[str, str]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    tot_bytes = 0
    tot_tokens = 0
    for domain, text in samples.items():
        n_bytes = len(text.encode("utf-8"))
        n_chars = len(text)
        ids = tok.encode(text, add_special_tokens=False).ids
        n_toks = len(ids)
        tot_bytes += n_bytes
        tot_tokens += n_toks
        out[domain] = {
            "bytes": n_bytes,
            "chars": n_chars,
            "tokens": n_toks,
            "bytes_per_token": round(n_bytes / max(1, n_toks), 3),
            "chars_per_token": round(n_chars / max(1, n_toks), 3),
        }
    out["_overall"] = {
        "bytes": tot_bytes,
        "tokens": tot_tokens,
        "bytes_per_token": round(tot_bytes / max(1, tot_tokens), 3),
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Core 0 64K tokenizer fertility vs baselines.")
    parser.add_argument(
        "--core0",
        default=str(Path(__file__).resolve().parent / "core0_64k_tokenizer.json"),
    )
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent / "fertility_benchmark.json"),
    )
    args = parser.parse_args()

    results: Dict[str, object] = {}
    core0_tok = Tokenizer.from_file(args.core0)
    results["Core0-64K (65,536)"] = {
        "vocab_size": core0_tok.get_vocab_size(with_added_tokens=True),
        "domains": evaluate_tokenizer(core0_tok, BENCHMARK_SAMPLES),
    }

    for label, path_str in DEFAULT_BASELINES:
        p = Path(path_str)
        if not p.is_file():
            continue
        try:
            btok = Tokenizer.from_file(str(p))
            vsz = btok.get_vocab_size(with_added_tokens=True)
            results[label] = {
                "vocab_size": vsz,
                "path": str(p),
                "domains": evaluate_tokenizer(btok, BENCHMARK_SAMPLES),
            }
        except Exception as e:
            results[label] = {"error": f"{type(e).__name__}: {e}"}

    Path(args.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Pretty console table
    models_ok = [k for k, v in results.items() if isinstance(v, dict) and "domains" in v]
    domains = list(BENCHMARK_SAMPLES.keys()) + ["_overall"]
    header = f"{'Domain':24s} | " + " | ".join(f"{m[:18]:>18s}" for m in models_ok)
    print(header)
    print("-" * len(header))
    for d in domains:
        row = f"{d:24s} | " + " | ".join(
            f"{results[m]['domains'][d]['bytes_per_token']:6.2f} B/t ({results[m]['domains'][d]['tokens']:3d})"
            for m in models_ok
        )
        print(row)


if __name__ == "__main__":
    main()
