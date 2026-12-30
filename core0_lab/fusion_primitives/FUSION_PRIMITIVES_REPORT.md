# Core 0 Stage `C2` (`M1` Phase-1 Code-Weights Fusion Primitives & Native C++17 `<c>` REPL) Report

**Date:** `2026-12-29`  
**License:** `Apache-2.0` (100% open-source,, zero Sealed-Vault touch,)  
**Hardware Used:** **100% CPU-ONLY** (`g++ 15.2.0` host + CPU-only `vllm-rocm-qwen4:gfx1201-fla` with `HIP_VISIBLE_DEVICES=""`, `CUDA_VISIBLE_DEVICES=""`, `ROCR_VISIBLE_DEVICES=""`, `--ulimit core=0:0`; `0` GPU touch; `0` edits to `core0_lab/pack_forge/`)  
**Status:** **BUILT, UNIT-TESTED, ASAN/UBSAN/LSAN-CLEAN & DUAL-AUDITED (`Gemini Carbon High` + `Amazon Ergo 1.0`)**

---

## 1. Deliverables & File Inventory

All code lives strictly under [core0_lab/fusion_primitives/](.):

| Deliverable | Files | Summary |
| :--- | :--- | :--- |
| **Bus ABI Constants** | [bus_tokens.py](bus_tokens.py), [__init__.py](__init__.py) | Canonical `Core0 Bus ABI v1` `64K` (`uint16`, `65,472..65,535`) control tokens verified 1:1 against frozen [core0_64k_tokenizer.json](../tokenizer_64k/core0_64k_tokenizer.json) |
| **1. Native C++17 `<c>` REPL** | [coproc_c.hpp](coproc_c_cpp/coproc_c.hpp), [coproc_c_internal.hpp](coproc_c_cpp/coproc_c_internal.hpp), [coproc_c_num.cpp](coproc_c_cpp/coproc_c_num.cpp), [coproc_c.cpp](coproc_c_cpp/coproc_c.cpp), [test_coproc_c.cpp](coproc_c_cpp/test_coproc_c.cpp), [coproc_c_bridge.py](coproc_c_cpp/coproc_c_bridge.py) | Zero-dependency C++17 sandboxed Python-subset `m.*` REPL with base-$2^{32}$ `BigInt` (`16,384`-bit cap), exact reduced `BigRat`, exact multivariate `Poly`, exact rational/float linear algebra, number theory/combinatorics, `print(...)` capture, `>80`-char assignment echo suppression, persistent `<c>` block splicing, flat `extern "C"` ABI, and ctypes Python bridge |
| **2. C++-Controlled Anytime Loop Halting** | [anytime_loop.py](anytime_loop.py) | Deterministic hidden-state relative convergence ($\|h_r - h_{r-1}\|_2 / (\|h_r\|_2 + \varepsilon)$), Top-2 logit margin & Shannon entropy check, parser-state overrides (`PTR_COPY`/`TOOL_CALL_KEY`/`BOILERPLATE` forced `R=1`; `THINK`/`COPROC_EXPR`/`HARD_CODE` `R=2..8`), zero-retraining `reasoning_effort`, and `0 / A / B` FLOP-matched harness over `Core0LoopedTrunk` |
| **3. Call-Stack KV Frames** | [kv_frames.py](kv_frames.py) | Exact `<frame>`/`</frame>`/`<ret>`/`</ret>`/`<abort/>` block-sparse causal attention mask + RoPE position-ID stack rewind (`max_depth=8` with `overflow_depth` guard), `expand_for_exact_reprefill_training` loss-masked re-prefill expansion, and physical `FrameKVStack` simulator with bit-exact train/infer parity |
| **4. Zero-Hallucination Context `memcpy`** | [ptr_copy.py](ptr_copy.py), [ptr_relexer.hpp](ptr_relexer.hpp), [ptr_relexer.cpp](ptr_relexer.cpp) | `128d` RoPE-free `PointerCopyHead` (`K_ptr`, `Q_start`, `Q_end`, `32d` bilinear compat, padding-invariant recency bias, hole-aware `predict_span`) + sub-microsecond C++17 byte-boundary BPE re-lexer (`core0_64k_tokenizer.json`, flat open-addressed merge hash table + cached pair-rank updates) |
| **5a. Freeze-Masked `R=1 -> K` Self-Spec** | [self_spec.py](self_spec.py) | `freeze_masked_core_forward` Monotone Token-Freeze invariant (both `use_shared_kv=True` and `False`), `SelfSpeculativeDecoder` with `R=K`-frozen verified prefix drafting, adaptive margin governor, bit-exact greedy parity, and exact subnormal-safe speculative rejection sampling |
| **5b. Layer-0 Shadow Lexer `S_t` + Numeric Channel** | [shadow_lexer.hpp](shadow_lexer.hpp), [shadow_lexer.cpp](shadow_lexer.cpp), [shadow_lexer_num.py](shadow_lexer_num.py) | `32 B` incremental O(1)/token C++17 Shadow Lexer (brackets, `underflow_error`, indent/col, single/double/triple/backtick strings, comments, code-fences+lang, Bus ABI parser modes, JSON object vs array state) + strictly-causal numeric prefix automaton + `64d` Fourier-Log-Mantissa encoder + zero-init `Layer0StructuralNumericInjector` |
| **6. Test Suites** | [test_fusion_primitives.py](test_fusion_primitives.py), [test_cpp_primitives.cpp](test_cpp_primitives.cpp) | End-to-end C++17 ASan/UBSan/LSan fuzz suites + 9-group CPU PyTorch & Python-parity pytest suite |

---

## 2. Live Measured Benchmarks & Verification Results

| Metric / Verification Gate | Target | Measured Result | Status |
| :--- | :--- | :--- | :---: |
| **C++17 `<c>` REPL ASan + UBSan + LSan (`test_coproc_c.cpp`)** | `0` UB, `0` leaks, `0` warnings | **`123/123` passed**, `0` warnings (`-Wall -Wextra`), `0` ASan/UBSan/LSan errors (incl. 200 randomized fuzz + 55 hostile cases) | **PASS** |
| **C++17 `<c>` REPL Numeric & Output Parity vs `coproc_c_repl.py`** | `100%` exact parity | **`100.0%` exact match** across all rational/number-theory/linalg/stats/bits/print/echo-suppression/try-except/comprehension/splice/sandbox blocks | **PASS** |
| **C++17 `<c>` REPL Per-Block Latency (5-stmt math+det+verify)** | `< 0.1 ms` | **`0.0537 ms` (`53.7 µs`)** host GCC 15 `-O2` · **`0.0700 ms` (`70.0 µs`)** container GCC 11 `-O2` | **PASS** |
| **C++17 `ptr_relexer` + `shadow_lexer` ASan + UBSan + LSan** | `0` UB, `0` leaks, `0` warnings | **PASS** (`0` warnings, `0` leaks across 200 raw-byte + 100 random-token fuzz runs) | **PASS** |
| **C++17 `<ptr>` Byte-Boundary BPE Re-Lexer Latency & Fidelity** | `< 1 µs`, `>= 20` byte-exact cases | **`0.785 µs`/call** host GCC 15 `-O3` (`0.947 µs` container GCC 11 `-O3`) · **`26/26` torture cases 100% byte-exact** (Python/C++/Rust/JSON/UTF-8/emoji/NFD/CRLF/mid-token splits/seam merges) | **PASS** |
| **C++17 Incremental Shadow Lexer `S_t` Latency & Causality** | `< 200 ns/tok`, `0.0` future leak | **`30.5 ns/tok`** (`6.5×` faster than budget) · **Strict causality `0.0` diff** · **Step-0 identity `0.0` max abs diff** + non-zero Step-1 grads | **PASS** |
| **Call-Stack KV Frames (`kv_frames.py`) Depth-4 & `<abort/>`** | Bit-exact train/infer parity | **Depth-4 nested `<ret>` + `<abort/>` max abs diff `< 1e-5`**, exact active KV token list & RoPE cursor match (`final_rope_pos == 9`) | **PASS** |
| **Anytime Loop Halting (`anytime_loop.py`) `0/A/B` Parity** | Exact FLOP match + Coda parity | **`exact_flop_match_a_vs_b == True`**, **`0.0` max abs diff** between controller & explicit-depth runs (both `use_shared_kv=True` & `False`), `PTR_COPY`/`TOOL_CALL_KEY`/`BOILERPLATE` strictly `R=1.0` | **PASS** |
| **Self-Speculative Decoding (`self_spec.py`) Parity** | Bit-exact greedy + exact rejection | **`100%` bit-exact greedy parity** (`torch.equal == True`, fixed & adaptive `gamma`, `tiny_test` & `L0-Proxy` CPU dry-run) + **`< 1e-14` FP64 analytical rejection-sampling identity** | **PASS** |
| **Full CPU PyTorch + C++ Parity `pytest` Suite** | All tests pass | **`9/9` passed in `16.82s`** (CPU-only Docker, `torch.cuda.is_available() == False`) | **PASS** |

*Note on Untrained `L0-Proxy` CPU Dry-Run (`self_spec.py`):* On freshly initialized random weights (`128d`, `2+4+2` topology), `R=1` vs `R=4` top-1 agreement is naturally random (`alpha = 0.052`, `1.18 tok/verify`, `0.48×` when forcing `gamma=4`), demonstrating why the adaptive margin governor drops `gamma -> 0` on uncertain tokens and why co-trained anytime weights (`alpha ≈ 0.75–0.88`) are required before unlocking positive speculative speedup (`~1.6×–3.1×` under memory-bandwidth scaling).

---

## 3. Dual Clean-Context Audit Summary (`Gemini Carbon High` + `Amazon Ergo 1.0`)

Both independent clean-context reviewers audited the full C++17 and PyTorch codebase. Every real P0, P1, and P2 defect found by either auditor was fixed and locked down with automated regression tests:

### Key P0/P1 Findings Fixed in Native C++17 `<c>` REPL (`coproc_c_cpp/`)
1. **Uncaught control-flow signals across `extern "C"` (`Carbon P0`):** Added `loop_depth_`/`func_depth_` validation in `Parser` rejecting misplaced `return`/`break`/`continue` with `SyntaxError`, plus exhaustive `catch` handlers in `eval_block` and every `extern "C"` entrypoint.
2. **0-arg OOB `args[0]` reads & ragged `@` matmul derefs (`Carbon P0` + `Ergo P0`):** Added strict arity guards across all builtins & `m.*` helpers (`all`, `any`, `hex`, `bin`, `oct`, `chr`, `m.sqrt`, `m.bits`, etc.) and rectangular dimension/type/`tick()` validation (`<= 64`) in `@`.
3. **`format_inner(Set)` moved-from null deref on throwing `std::sort` (`Carbon P0`):** Replaced in-place `Value` sort with index-vector sorting (`std::vector<size_t>`).
4. **Heap UAF in `list.sort(key=...)` & `dict.update(d)` (`Carbon P0`):** Snapshotted source containers prior to iteration.
5. **Signed `int64_t` overflow UB, `"" * 10**18` hang, `INT64_MIN` & FP→int UB (`Carbon P0` + `Ergo P0`):** Used `__int128` for `RangeVal::length()`, slice stepping, and `in`; checked `cnt > kMaxContainerRep / sz` and empty-sequence fast-path in `*`; guarded `BigRat::from_string` exponent before `to_int64()` (eliminating `std::abs(INT64_MIN)`); used range-checked `BigRat` conversion for `m.floor`/`m.ceil`/`round`.
6. **Shared-DAG OOM & C++ call-stack overflow (`Carbon P0` + `Ergo P0`):** Added source (`64 KiB`), token (`16,384`), AST node (`8,192`), `Poly` length (`4,096`), unary/not depth guards, non-recursive `=` splitting, `format_inner` byte cap, and `val_equal`/`val_compare` op budgets.
7. **`try ... finally` sandbox leak & `shared_ptr` cycles (`Carbon P1` + `Ergo P0`):** Caught `CoprocInternalError` before `catch (...)` in `StmtKind::Try`; rejected unhashable dict keys / set elements; extended `contains_ptr` through `BoundMethod::obj` and `UserFunc::captured_locals` / `defaults`.
8. **UTF-8 JSON safety, per-UID build cache & math parity (`Carbon P1` + `Ergo P1`):** UTF-8 codepoint-safe truncation + `\xNN` UTF-8 encoding + invalid-byte JSON escaping; per-UID `0o700` `.so` build dir + `threading.get_ident()`; GCD cross-cancellation in `BigRat` ops; `std::to_chars` shortest round-trip in `BigRat::from_double_str` (`m.frac(0.1) == 1/10`); scaled `BigRat::to_double()`; CPython `fmod`-based float `%`/`//`; scale-relative float linalg pivot tolerance; extraneous-variable rejection in `m.solve`; composite verification in `factor_bigint`; semicolon statement support.

### Key P0/P1 Findings Fixed in Phase-1 Primitives (`fusion_primitives/`)
1. **`anytime_loop.py` Coda readout parity & `use_shared_kv=False` KV freeze (`Carbon P0` + `Ergo P0`):** Unified final-Coda readout across both `run_trunk_with_anytime_controller` and `run_trunk_with_explicit_depths` (`0.0` diff for identical `halt_depths`), added per-block KV freezing for `use_shared_kv=False`, validated `depths.min() >= 1`, fixed unary-minus `.clamp(min=0.0)` precedence in `compute_logit_confidence`, and reported both `total_core_iters` (logical) and `dense_core_iters`.
2. **`shadow_lexer.cpp` prose/code/numeric accuracy & C ABI bounds (`Carbon P0` + `Ergo P0/P1`):** Gated quotes/comments on code/JSON context (so prose `"Let's"`, `#42`, `https://`, and Python `//` never blind the lexer); implemented real triple-quote (`"""`/`'''`) and JS backtick states; added persistent `in_ident_` (blocking false numbers on `sha256`, `float32`, `é2`); added `num_pending_dot_` (`.5`, `-.5`); gated JSON `, -> kJsonExpectKey` on `open_delim_top == 3` (`{`, not array `[`); popped both `kModeRet`+`kModeFrame` on `</ret>` with optional `</frame>` absorption; validated null pointers & monotonic offsets in all `extern "C"` functions.
3. **`kv_frames.py` `max_depth` overflow & train/infer fidelity (`Carbon P0` + `Ergo P1`):** Added `overflow_depth` tracking across all three implementations, propagated inner `<ret>`/`<abort/>` commits into enclosing `<ret>` spans, re-anchored untombstoned rollback states, pinned `FrameAwareAttention.inv_freq` to FP32 across `.to(bfloat16)`, and added committed tokens to `post_frame_map`.
4. **`ptr_copy.py` & `ptr_relexer.cpp` FFI safety & normalized span scoring (`Carbon P0/P1` + `Ergo P1`):** Guarded unloaded `token_bytes`/`decode_bytes`, fixed `size_t` trim wraparound, validated UTF-16 low surrogates & UTF-8 continuation bytes & JSON skip depth `<= 64`, wrapped `extern "C"` in `try/catch`; anchored `PointerCopyHead` recency bias to each row's last valid index, switched `predict_span` to normalized joint log-probability + contiguous hole truncation + `(-1, -1, -inf)` on empty mask, and masked out-of-window targets in `compute_loss`.
5. **`self_spec.py` prefix-frozen drafting, subnormal rejection & cost accounting (`Carbon P0/P2` + `Ergo P2`):** Drafted with verified prefix frozen at `R=K` via `freeze_masked_core_forward`, removed subnormal probability bias in rejection sampling, skipped redundant `R=1` probes when `remaining <= 1` or `max_gamma == 0`, and counted all `r1_calls` in `theoretical_speedup_bw_model`.
6. **`shadow_lexer_num.py` bounds clamping & inverted dropout (`Carbon P2` + `Ergo P1/P2`):** Added per-field clamping to `STRUCT_FIELD_CARDS`, inverted `1 / (1 - p)` dropout scaling, exact `(0, 14)` / `(0, 64)` empty shapes, `uint16` ID range checks, and clamped `vec[18]` / `0.0` quadrant features.
