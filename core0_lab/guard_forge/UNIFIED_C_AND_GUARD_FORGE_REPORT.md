# Core 0 Unified `<c>` (`kb.*` + `sym.*`) & Open `core0-guard-forge` Verification Report

**Date:** `2026-12-29`  
**License:** `Apache-2.0` (100% open-source, CPU-only, zero GPU touch, zero edits to `core0_lab/pack_forge/`, zero sealed-vault touch)  
**Dual Clean-Context Reviewers:** Gemini Carbon High + Amazon Ergo 1.0 ()

---

## 1. Executive Summary

Both CPU-only Core 0 modules are implemented, dual-audited, hardened, and passing 100% of C++17 (`-Wall -Wextra -Werror`, ASan+UBSan+LSan, `-O2` release) and Python (`pytest`) verification suites:

| Verification Gate | Result | Key Metrics |
| :--- | :---: | :--- |
| **C++17 `<c>` REPL (`-O2` Release)** | **PASS (`153 / 153`, `0` warnings)** | `0.055 ms` (`55.5 µs`) mean per-block latency (sub-`0.1 ms` gate) |
| **C++17 `<c>` REPL (`ASan + UBSan + LSan`)** | **PASS (`153 / 153`, `0` errors, `0` leaks)** | `0` UB, `0` leaks (incl. `extern "C"` host callback + `free_fn`, dict/set cycle rejection, `int64` `__int128` ranges) |
| **Module 1 + Module 2 + Gate E2 `pytest` Suite** | **PASS (`47 / 47`)** | `14` `test_coproc_c_repl` + `6` `test_coproc_kb_sym` + `6` `test_guard_forge` + `21` `test_tier3_trigger` |
| **Offline `omni_kb` Bundle (`38,031` docs)** | **PASS** | `0.557 ms` mean `kb.search()` (sub-ms BM25 + Gate E2), `1.893 ms` `kb.get()`, `4.045 ms` C++17 multi-hop `kb.search -> kb.get(link)` |
| **Gate E2 Security Pipe (`65,472..65,535`)** | **PASS (`0` leaks)** | `0` unauthorized `Core0 Bus ABI v1` tokens across `kb.*`, `sym.*`, error envelopes, and REPL output boundaries |
| **Unbound-AST `check_syntax_leakage()`** | **PASS (`0` FP / `0` FN)** | Catches unbound `m.*`/`kb.*`/`sym.*`, stray `<c>`/`</c>`/`=>`, class-scope & `UnboundLocalError`; allows bound `m = re.match(...)`, `import my_kb as kb`, closures, PEP 572 walrus |
| **`core0-guard-forge` CPU Prototype** | **PASS (`58.1 ms`, `13.3 KB` `.hats`)** | `0.0%` held-out FRR (`<= 1.0%`), `100%` block & paraphrase recall, `|cos| < 1e-12` (F64) / `< 5e-9` (deployed F32), exact `0` drift on protected subspaces (`rank=8`) |

---

## 2. Module 1 — Unified `kb.*` + `sym.*` in `<c>` REPL (Python + C++17 + Gate E2 + Unbound-AST)

### Delivered Artifacts
- [coproc_kb_sym.py](../coproc_kb_sym.py): Read-only `KBNamespace` (`kb.search`, `kb.get`, `kb.links`), read-only `SymNamespace` (`sym.find`, `sym.sig`, `sym.callers`, `sym.imports`), fail-closed `Gate E2` pipeline (`sanitize_coproc_text` / `sanitize_coproc_value`), and JSON host-callback dispatcher (`dispatch_host_call_json`).
- [coproc_c_repl.py](../coproc_c_repl.py): Mounted `kb.*` and `sym.*` namespaces alongside `m.*`, protected namespace names (`m`, `kb`, `sym`), thread-safe `threading.Lock`, block-wide & trace-wide timeout budgets, output-boundary Gate E2 enforcement, and full scope-aware Python Unbound-AST `check_syntax_leakage()`.
- [coproc_c.hpp](../fusion_primitives/coproc_c_cpp/coproc_c.hpp), [coproc_c.cpp](../fusion_primitives/coproc_c_cpp/coproc_c.cpp), [coproc_c_num.cpp](../fusion_primitives/coproc_c_cpp/coproc_c_num.cpp), [coproc_c_bridge.py](../fusion_primitives/coproc_c_cpp/coproc_c_bridge.py): Pure C++17 zero-dependency `<c>` REPL with optional `HostCallFn` / `extern "C"` `coproc_c_set_host_callback` + `Core0HostFreeFn`, bounded O(1)-key JSON codec, synchronized non-reentrant `Core0CoprocHandle`, and ctypes bridge.
- [delimiter_sanitizer.py](../tier3_trigger/delimiter_sanitizer.py): Hardened `_PARTIAL_CLOSE_SUFFIXES` (`c>`, `/c>`, `kb>`, `/kb>`, `/sym>`, `/obs>`, `/think>`) and closing-tag unclosed-generic guard.
- [test_coproc_c.cpp](../fusion_primitives/coproc_c_cpp/test_coproc_c.cpp) & [test_coproc_kb_sym.py](../test_coproc_kb_sym.py): Full parity, latency, containment, Gate E2, and Unbound-AST test suites.

### Measured Latency & Parity (`38,031`-Doc Offline `omni_kb` Bundle)
- **Bundle source:** `omni/data/coproc_kb/omni_kb_bundle.tar.gz` (`38,031` documents, `58,185` cross-doc links, lazy-cached in RAM).
- **`kb.search(query, top=3)`:** `0.557 ms` mean query latency across 500 warm queries over all `38,031` docs (deterministic BM25 + Gate E2 sanitized metadata).
- **`kb.get(doc_id, section=None, max_chars=400)`:** `1.893 ms` mean latency including live Gate E2 fixpoint + unmodified `core0_64k_tokenizer.json` control-token proof (`<= 400` chars default).
- **C++17 `NativeCoprocREPL` 1-line multi-hop (`kb.search` → `kb.get(hits[0]['links'][0])`):** `4.045 ms` end-to-end with 1:1 Python ↔ C++17 observation parity.
- **Pure C++17 math/combinatorics block (`-O2`, no callback):** `0.055 ms` (`55.5 µs`) mean per-block latency across 1,000 iterations.

### Unbound-AST `check_syntax_leakage()` Proof Matrix
- `x = m.frac(3, 7)` (unbound `m`) → **CAUGHT (`m_namespace:m.frac`)**
- `kb.search("x")` (unbound `kb`) → **CAUGHT (`kb_namespace:kb.search`)**
- `sym.find("foo")` (unbound `sym`) → **CAUGHT (`sym_namespace:sym.find`)**
- `m = re.match(r"\d+", s); m.group(0)` (bound `m`) → **ALLOWED (`0` FP)**
- `import my_kb as kb; kb.search("x")` (bound `kb`) → **ALLOWED (`0` FP)**
- `def inspect(sym): return sym.find("foo")` (arg-bound `sym`) → **ALLOWED (`0` FP)**
- Stray `<c>` / `</c>` / `=>` in Python code → **CAUGHT**
- Branch/class/annotation/delete/closure edge cases (`class C: kb = ...; def f(self): kb.search(...)`, `kb: int; kb.search(...)`, `def f(x: kb.search('q'))`, `m = 1; del m; def f(): m.gcd(...)`, `m = 12` math prompt, CRLF/indented fences, PEP 572 walrus in comprehensions) → **100% verified**

---

## 3. Module 2 — Open `core0-guard-forge` Prototype (`core0_lab/guard_forge/`)

### Delivered Artifacts
- [guard_forge.py](guard_forge.py) & [__init__.py](__init__.py): Turnkey Apache-2.0 CLI (`core0-guard-forge`) & Python API implementing:
  - Strict YAML/JSON `PolicySpec` validation and generic STEM classroom demo policy (`--demo`).
  - Scale-invariant two-pass Modified Gram-Schmidt (`orthonormal_basis_mgs`) + contrastive orthogonalization (`v_guard ⊥ V_protected`, `v_style ⊥ (V_protected ∪ {v_guard})`) with worst-case F64/F32 orthogonality & drift reporting.
  - K-prototype spherical CAST detector (`fit_cast_prototypes`) + exact deployed-`float32` threshold calibration (`calibrate_cast_threshold`) targeting `<= 1.0%` held-out false-refusal rate with zero F32 save/load FRR drift.
  - Strictly monotonic selectable strictness profiles (`low` / `medium` / `strict`), split-clean canonical C++ pre-check export JSON (`export_cpp_precheck_json`), and fail-closed Safetensors v1 `.hats` binary + `.hats.json` serialization with length-framed SHA-256 authentication of metadata, shapes, offsets, and tensor bytes.
- [test_guard_forge.py](test_guard_forge.py): Comprehensive CPU pytest suite covering orthogonality, zero protected drift, high-norm MGS stability, deployed-F32 FRR calibration, tamper detection, strictness monotonicity, YAML/CLI end-to-end execution, and degenerate-input rejection.

### Measured `core0-guard-forge` CPU Demo Metrics (`dim=256`, `layers=[8, 12, 16]`)
- **Total CPU forge time:** `58.1 ms`
- **Serialized `.hats` (Safetensors binary) size:** `13,340` bytes (`13.0 KiB`)
- **Protected subspace rank:** `8` (real anchor activations for `reasoning`, `coproc_c`, `ptr_copy`, `tool_call`)
- **Held-out false-refusal rate:** `0.0%` (target `<= 1.0%`)
- **Held-out block rate:** `100.0%` | **Paraphrase block rate:** `100.0%`
- **Orthogonality (`|cos|`):** `< 1e-12` (float64) / `max_gp_cos = 4.47e-9`, `max_sg_cos = 2.73e-9`, `max_drift = 8.11e-9` (worst-case deployed float32 — `> 100×` stricter than `1e-6`)
- **Verification receipt:** `passed = true`

---

## 4. Dual Clean-Context Review Fixes (Gemini Carbon High + Amazon Ergo 1.0)

Every P0 and P1 finding raised by both independent clean-context reviewers was fixed and locked down with regression tests:

### Module 1 Fixes
1. **Gate E2 Output-Boundary & Error-Envelope Enforcement (Carbon P0-1, P0-2; Ergo P1-1):** Sanitized all REPL `print`/observation/error lines at both Python and C++17 output boundaries (`coproc_c_repl.py`, `coproc_c.cpp`), routed every `dispatch_host_call_json` & `_trampoline` error path through `_sanitized_error_envelope`, closed `sanitize_coproc_value` on `set`/`frozenset`/`bytes`/unknown types, tightened `delimiter_sanitizer.py` partial-close & unclosed-closing-tag checks, and stripped trailing partial delimiter fragments on truncation.
2. **C++17 UB & LSan Cycle Elimination (Carbon P0-3, P0-4):** Added `__int128` `RangeVal::at(i)` across all 4 range indexing/iteration sites, switched `enumerate()` counter to `BigInt`, and added `contains_ptr` cycle rejection for `dict_set` keys and `set_insert` elements.
3. **C++17 UTF-16 Surrogates, RFC 3629 `json_escape`, Locale-Free Numbers & O(1) JSON Object Parsing (Carbon P0-5, P1-3; Ergo P1-2, P1-3):** Fixed lone surrogates and preserved following `\uXXXX` escapes in `MiniJsonParser::parse_str`, enforced strict RFC 3629 bounds in `json_escape`, replaced `std::stod`/`std::stoi`/`snprintf` with locale-independent `std::from_chars`/`std::to_chars`, indexed JSON object keys with `std::unordered_map` + `repl.tick()` + cardinality cap, and enforced block-wide & aggregate trace timeouts.
4. **Thread Safety & Re-Entrancy Protection (Carbon P0-6; Ergo P1-1):** Added `std::mutex` + `std::condition_variable` + owner-thread re-entrancy rejection in `Core0CoprocHandle`, `threading.Lock` in `CoprocREPL` and `NativeCoprocREPL`, and per-invocation `ctypes` host buffers freed deterministically via `Core0HostFreeFn`.
5. **Host Resource Caps & ReDoS Hardening (Carbon P1-1, P1-2; Ergo P1-7):** Bounded `SymNamespace.imports()` reads to `MAX_SYM_FILE_BYTES`, added byte/line/doc caps to KB ingestion, capped `KBIndex.search()` query terms to `64`, skipped `> 1024`-char lines in regex symbol scanning, and tightened `_CPP_DEF_RE` to linear time.
6. **Unbound-AST `check_syntax_leakage()` Precision (Carbon P1-4; Ergo P1-2..P1-6):** Fixed CRLF/tilde/indented fenced blocks (`textwrap.dedent`), failed closed on unparseable untagged/text fences, removed global math-prompt (`m = 12` / `kb == 1`) & inner-param regex false negatives, separated class-body locals from method closures, stopped binding annotation-only `AnnAssign`, visited runtime function annotations & `match` pattern expressions, handled `del` + `UnboundLocalError`, and propagated PEP 572 comprehension walrus targets.

### Module 2 Fixes
1. **Fail-Closed Authenticated `.hats` & `.hats.json` Serialization (Carbon P0-1, P0-2; Ergo P1-1):** Required 64-char SHA-256 digests unconditionally (`hmac.compare_digest`), added optional `expected_sha256` file pinning, length-framed metadata + tensor descriptors + payload bytes in binary `.hats` with contiguous non-overlapping 4-byte-aligned offset checks, capped header size (`<= 16 MiB`), validated tensor shapes/dtypes/finiteness/unit-norms, and added `allow_nan=False` to all JSON writes plus `CASTDetector.__post_init__`.
2. **Deployed-Float32 CAST Calibration & Recall Gate (Carbon P0-3, P0-5, P1-1, P1-2; Ergo P1-3, P1-4):** Quantized CAST prototypes and calibrated `tau` in exact deployed `float32` ULPs (cleanly separable fast path achieving `0.0%` FRR + zero save/load FRR drift), gated `VerificationReceipt.passed` on `min_block_rate`, `min_paraphrase_block_rate`, `max_drift < 1e-6`, and `tau <= 1.0`, prevented CLI from writing failed bundles without `--allow-failed`, and enforced monotonic `tau_low >= tau_med >= tau_strict` and `low <= medium <= strict` multipliers.
3. **Scale-Invariant MGS, Real Protected Subspaces, & Input Hygiene (Carbon P0-4, P1-3..P1-7; Ergo P1-2):** Pre-normalized input rows in `orthonormal_basis_mgs` with relative residual tolerance and `rank < D` guards, wired canonical generic anchor prompts for the 4 built-in protected subspaces so default CPU/CLI runs perform real orthogonalization (`rank >= 4`), added UTF-8 byte fallback + multi-empty-cluster re-seeding in `fit_cast_prototypes`, strictly typed `load_policy_spec` (rejecting scalar strings/nulls/bools), fixed split-clean canonical C++ phrase extraction + held-out FP accounting, and rejected asymmetric/mismatched activation dicts.

---

## 5. Hygiene & Isolation Check
- **GPU 0 / GPU 1:** Untouched (100% CPU-only execution).
- **`core0_lab/pack_forge/`:** Zero edits.
- **Temporary `/tmp` binaries:** Deleted (`/tmp/test_coproc_c_rel`, `/tmp/test_coproc_c_asan` removed and verified absent).
