# Core 0 Canonical Open `64K` (`65,536`, `uint16`) BPE Tokenizer, Code-Safe Canonicalizer LUT & Day-0 Open Corpus Manifest Report

**Date:** `2026-12-29`  
**License:** `Apache-2.0` (all code, tokenizer, canonical LUT, firewall, manifests; upstream corpus shards preserve their exact per-shard SPDX licenses — `0` GPL/AGPL/LGPL/NC/ND)  
**Hardware Used:** CPU-only (`AMD Ryzen Threadripper PRO 3955WX`, `0` GPU touch)  
**Status:** **FROZEN & VERIFIED (`28/28` unit tests passing in `0.70s`)**

---

## 1. Frozen Artifacts & Cryptographic Fingerprints

All deliverables live under [core0_lab/tokenizer_64k/](.):

| Artifact | Purpose | Exact Size | SHA-256 |
| :--- | :--- | ---: | :--- |
| [core0_64k_tokenizer.json](core0_64k_tokenizer.json) | Canonical `65,536` (`uint16`) ByteLevel BPE tokenizer (`Core0 Bus ABI v1`) | `2,128,317 B` (`2.03 MiB`) | `1650bcd16d8ecf9c1705373b1e569c8c4d008b0ba06c3b8940175535fac1db6c` |
| [code_safe_canonical_lut.bin](code_safe_canonical_lut.bin) | Static `uint32_t[65,536]` little-endian Engram canonicalizer LUT (Carbon `P0-3`) | `262,144 B` (`256.0 KiB`) | `68535e258e28fb6f2824c737bddcc171e7ae8f67f0be23f8e4fe7103df02c3f8` |
| [code_safe_canonical_lut.json](code_safe_canonical_lut.json) | Auditable LUT specification, compression metrics & zero-collision proof | `6.1 KiB` | Paired to `code_safe_canonical_lut.bin` |
| [sealed_vault_signatures.bin.zst](sealed_vault_signatures.bin.zst) | One-way BLAKE2b decontamination index (9 Sealed-Vault suites, **0 raw text**) | `9,492,900 B` (`9.05 MiB`) | `b0ffb88904cfb1c342c266566a8ae817b8d368cfcbb54477984548bda6e34ece` |
| [data_manifest.json](data_manifest.json) | Day-0 reproducible `100B`-token open corpus manifest & slice provenance | `25,513 B` | Cryptographically pins tokenizer, LUT & firewall |
| [tokenizer_config.json](tokenizer_config.json) & [special_tokens_map.json](special_tokens_map.json) | Drop-in HuggingFace `PreTrainedTokenizerFast` companion configs | `5.8 KiB` | Matches `Core0 Bus ABI v1` |
| Scripts & Tests | [build_tokenizer_64k.py](build_tokenizer_64k.py), [build_canonical_lut.py](build_canonical_lut.py), [sealed_vault_firewall.py](sealed_vault_firewall.py), [build_data_manifest.py](build_data_manifest.py), [benchmark_fertility.py](benchmark_fertility.py), [test_tokenizer_64k.py](test_tokenizer_64k.py) | `~55 KiB` | `Apache-2.0` |

---

## 2. `Core0 Bus ABI v1` Vocabulary Layout (Exact `uint16`: `0..65,535`)

- **Base Byte + BPE Vocabulary (`0 .. 65,471`, `65,472` tokens):**
  - **Normalizer:** `None` — preserves **100.0% bit-exact UTF-8 round-trip** across NFD combining sequences, emoji ZWJ clusters, tabs/CRLF, multilingual scripts, and source code (Unicode NFC normalization is applied exclusively inside the Engram canonicalizer LUT).
  - **Pre-Tokenizer:** Qwen/Llama-class Unicode regex with **single-digit splitting (`\p{N}`)** (clean numeric alignment for Core 0's Causal Fourier-Log-Mantissa numeric channel and `<c>` REPL, avoiding multi-digit vocabulary bloat), operator grouping, and multi-space indentation preservation, followed by `ByteLevel(add_prefix_space=False)`.
- **Immutable Reserved Single-Token Control Block (`65,472 .. 65,535`, `64` tokens):**
  - Every control token is masked out during BPE merge training so zero duplicate merges occur, then registered natively with exact deterministic IDs:
    - **Chat / Sequence (`special=True`):** `<|bos|>` (`65472`), `<|eos|>` (`65473`), `<|pad|>` (`65474`), `<|im_start|>` (`65475`), `<|im_end|>` (`65476`), `<|system|>` (`65477`), `<|user|>` (`65478`), `<|assistant|>` (`65479`)
    - **Reasoning & Coprocessor Bus (`special=False` — preserved by `decode(skip_special_tokens=True)` so JS/Rust `=>` and parsers never lose tokens!):**
      - `<think>` (`65480`), `</think>` (`65481`)
      - `<c>` (`65482`), `</c>` (`65483`), `=>` (`65484`)
      - `<kb>` (`65485`), `</kb>` (`65486`), `<sym>` (`65487`), `</sym>` (`65488`), `<obs>` (`65489`), `</obs>` (`65490`)
      - `<frame>` (`65491`), `</frame>` (`65492`), `<ret>` (`65493`), `</ret>` (`65494`), `<abort/>` (`65495`)
      - `<ptr>` (`65496`), `</ptr>` (`65497`), `<kb_ref>` (`65498`), `</kb_ref>` (`65499`)
      - `<tool_call>` (`65500`), `</tool_call>` (`65501`), `<tool_response>` (`65502`), `</tool_response>` (`65503`)
      - **Phase-2 Forward-Compatible Slots:** `<fork>` (`65504`), `</fork>` (`65505`), `<lane>` (`65506`), `</lane>` (`65507`)
    - **Future Reserved Expansion (`special=True`):** `<|reserved_0|>` (`65508`) .. `<|reserved_27|>` (`65535`)

---

## 3. Balanced, License-Verified, Firewall-Filtered Training Corpus (`218.55 MB`)

Every document was streamed from pinned HuggingFace commit revisions, gated by a strict per-record SPDX allowlist (`0` GPL/AGPL/LGPL/NC/ND), and screened live through `SealedVaultFirewall` (`0.0%` Sealed-Vault overlap):

| Domain | Accepted MB | Share | Accepted Docs | License Rejected | Firewall Rejected | Upstream Sources (Pinned Commits) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Real Human Prose (EN)** (`0%` AI prose) | `72.14 MB` | `33.01%` | `2,883` | `9` | `8` | `common-pile/project_gutenberg_filtered`, `libretexts_filtered`, `peS2o` (`CC-BY` only), `wikimedia/wikipedia` (`en`) |
| **Permissive Finalized Code** (`10` languages) | `66.18 MB` | `30.28%` | `10,015` | `331` | `52` | `bigcode/the-stack-smol-xl` (`Python`, `C++`, `Rust`, `TS`, `SQL`, `C`, `Go`, `Shell`, `JS`, `MD` — strict `MIT/Apache-2.0/BSD/ISC/CC0` gate) |
| **Math / LaTeX / STEM Q&A** | `28.04 MB` | `12.83%` | `3,852` | `0` | `42` | `common-pile/arxiv_papers_filtered`, `common-pile/stackexchange_filtered` |
| **Multilingual Human Prose** (`DE/ES/FR/JA/ZH/AR`) | `50.19 MB` | `22.97%` | `2,693` | `0` | `1` | `wikimedia/wikipedia` (`20231101.{de,es,fr,ja,zh,ar}`, `CC-BY-SA-4.0`) |
| **`<c>` / `<think>` / `<tool_call>` Formatting** | `2.00 MB` | `0.92%` | `9` | `0` | `0` | Local `Apache-2.0` `core0_lab` modules & `Core0 Bus ABI v1` structural templates |
| **TOTAL** | **`218.55 MB`** | **`100.0%`** | **`19,452`** | **`340`** | **`103`** | **Exact per-slice SHA-256 hashes recorded in `data_manifest.json`** |

---

## 4. Fertility Benchmark (`bytes / token` — Higher Is Better) vs. `4×` Larger Flagships

Evaluated on 8 disjoint original samples (`6,107` total UTF-8 bytes, `0%` Sealed-Vault overlap) using [benchmark_fertility.py](benchmark_fertility.py):

| Domain | **Core0-64K (`65,536`)** | Qwen3.8-27B (`248,077`) | Qwen4-35B (`248,077`) | Gemma-4 (`262,144`) | Inkling-2-Mini (`200,058`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Python Code** | **`3.67 B/t` (`297t`)** | `3.64 B/t` (`300t`) | `3.64 B/t` (`300t`) | `3.54 B/t` (`308t`) | `3.06 B/t` (`357t`) |
| **C++20 Systems Code** | **`2.68 B/t` (`358t`)** | `2.55 B/t` (`376t`) | `2.55 B/t` (`376t`) | `2.29 B/t` (`418t`) | `2.36 B/t` (`406t`) |
| **Rust Code (`=>`, `::`, `!=`)** | **`3.34 B/t` (`255t`)** | `3.10 B/t` (`275t`) | `3.10 B/t` (`275t`) | `2.91 B/t` (`293t`) | `2.63 B/t` (`324t`) |
| **Math / LaTeX** | **`2.46 B/t` (`219t`)** | `2.28 B/t` (`236t`) | `2.28 B/t` (`236t`) | `2.42 B/t` (`223t`) | `2.22 B/t` (`243t`) |
| **Core 0 `<think>` + `<c>` Block** | **`3.23 B/t` (`177t`)** | `2.83 B/t` (`202t`) | `2.83 B/t` (`202t`) | `2.35 B/t` (`243t`) | `2.04 B/t` (`281t`) |
| **English Human Prose** | `5.07 B/t` (`135t`) | `5.52 B/t` (`124t`) | `5.52 B/t` (`124t`) | `5.65 B/t` (`121t`) | `4.78 B/t` (`143t`) |
| **German Human Prose** | `4.03 B/t` (`173t`) | `4.65 B/t` (`150t`) | `4.65 B/t` (`150t`) | `4.44 B/t` (`157t`) | `4.65 B/t` (`150t`) |
| **Multilingual (`ES/FR/JA/ZH/AR`)** | `4.35 B/t` (`164t`) | `4.86 B/t` (`147t`) | `4.86 B/t` (`147t`) | `4.73 B/t` (`151t`) | `4.10 B/t` (`174t`) |
| **OVERALL (`6,107` B)** | **`3.44 B/t` (`1,778t`)** | `3.37 B/t` (`1,810t`) | `3.37 B/t` (`1,810t`) | `3.19 B/t` (`1,914t`) | `2.94 B/t` (`2,078t`) |

**Key Takeaway:** Despite having a **`3.8×–4.0×` smaller vocabulary** (cutting `lm_head` FLOPs & embedding footprint by `3.8×` and fitting natively in `2 B/tok` `uint16`), `Core0-64K` **beats every `200K–262K` baseline overall (`3.44 B/t`)** and takes **#1 across Python, C++, Rust, Math/LaTeX, and `<c>` blocks**, with zero pathological fertility on German (`4.03 B/t`) or `ES/FR/JA/ZH/AR` (`4.35 B/t`).

---

## 5. Code-Safe `uint32_t[65,536]` Canonicalizer LUT (Carbon `P0-3` Audit)

Built by [build_canonical_lut.py](build_canonical_lut.py) into `code_safe_canonical_lut.bin` (exact `262,144` bytes little-endian, directly loadable via C++ `fread`/`mmap` and Python `np.fromfile(..., dtype="<u4")`):

- **Canonicalization Policy:**
  - Folds **only** single leading-space vs no-space variants of **pure lowercase alphabetic prose words** (`len >= 2`, Unicode NFC normalized, e.g., `" the"` [`269`] & `"the"` [`734`] → `269`, `" apple"` [`25001`] & `"apple"` [`36269`] → `25001`, `" function"` [`1301`] & `"function"` [`3365`] → `1301`, `" return"` [`699`] & `"return"` [`1282`] → `699`).
  - **Preserves 100% of case** (`Foo` ≠ `foo`, `HTTP` ≠ `http`, `Self` ≠ `self`, `CO` ≠ `Co` ≠ `co`, `camelCase` ≠ `camelcase`, AND keeps `" Foo"` ≠ `"Foo"` so `get`+`Foo` camelCase suffixes never collide with standalone `class Foo`!).
  - **Preserves 100% of punctuation, operators, prefixes & indentation** (`==`, `!=`, `<=`, `>=`, `->`, `=>`, `::`, `**`, `//`, `{`, `}`, `;`, `*ptr`, `&ptr`, `_ptr`, `" "`, `"  "`, `"    "`, `"\t"`, `"\n"`).
  - **Preserves all `64` reserved control tokens (`65,472..65,535`)** and partial UTF-8 byte fragments untouched.
- **Measured Compression & Safety Audit:**
  - Static unigram vocab keys: `65,536 → 60,610` (`4,926` collapsed tokens, **`7.52%`** static unigram reduction)
  - **Effective Engram Bigram Key-Space Reduction (`1 - r²`):** **`14.47%`**
  - **Effective Engram Trigram Key-Space Reduction (`1 - r³`):** **`20.90%`**
  - **Operator / Punctuation Collisions:** **`0`** (across `34` Python/C++/Rust operators & delimiters)
  - **Case-Sensitive Identifier Collisions:** **`0`** (across `14` mixed/upper/title vs lower probe pairs)
  - **Idempotency Verified:** `lut[lut[i]] == lut[i]` for all `65,536` entries.

---

## 6. Sealed-Vault Firewall (`0.0%` Contamination) & Day-0 `100B` Open Corpus Manifest

- **One-Way Cryptographic Firewall ([sealed_vault_firewall.py](sealed_vault_firewall.py)):**
  - Indexes **9 Sealed-Vault suites** (`BigCodeBench-Hard`, `LiveCodeBench v1–v6`, `AIME 2024`, `AIME 2025`, `MBPP+`, `IFEval`, `BFCL v3`, `MMLU-Pro`, `GSM8K`) into `sealed_vault_signatures.bin.zst` (`9.05 MiB`, **0 raw text stored**): `16,928` BLAKE2b-128 exact normalized document hashes + `811,780` BLAKE2b-64 13-word n-gram hashes + `359,390` BLAKE2b-64 5-content-word paraphrase hashes (`>= 2` distinct hits).
  - Actively intercepted **`103`** overlapping documents during tokenizer corpus collection (`0.0%` final overlap) and passes `100%` catch on synthetic exact, reformatted, and paraphrased leaks with `0%` false positives on clean disjoint samples.
- **Day-0 `100B`-Token `Core0-500M` Pretraining + SFT Plan ([data_manifest.json](data_manifest.json)):**
  - `25.0%` (`25B`) Real Human English Prose (`0.0%` synthetic AI prose)
  - `35.0%` (`35B`) Permissive OSS Code (`75%` finalized CI-tested `HEAD` + `25%` real bug/PR → final diffs; `0` GPL/AGPL/LGPL)
  - `18.0%` (`18B`) STEM, Math, LaTeX & Technical Q&A (`0` CC-BY-NC/ND)
  - `14.0%` (`14B`) Real Human Multilingual Prose (`DE/ES/FR/JA/ZH/AR`, `0.0%` synthetic AI prose)
  - `8.0%` (`8B`) Execution-Verified Compact `<think>` + `<c> v2` Traces (`F→M_c2→G` flagship & `Q→M_c2→G` bulk + `15–20%` no-coprocessor fallback + `3–5%` `<kb_ref>` override curriculum; `Apache-2.0`)
  - Final `12.5%` Radiance-native 4-bit QAT cooldown (`uint16` shards = `~200 GB` uncompressed total for `100B` tokens).

---

## 7. Verification Summary

```bash
CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" \
  /srv/ai/venvs/core0-tokenizer/bin/python -m pytest -v core0_lab/tokenizer_64k/test_tokenizer_64k.py
# 28 passed in 0.70s
```
