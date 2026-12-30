# Core 0 Unified `<c>` `v2` Polish Pass Report (2-Phase Interactive Discovery → Synthesis)

**Date:** `2026-12-29`  
**Hardware:** AMD GPU 1 ONLY (`0000:03:00.0`, `ROCR_VISIBLE_DEVICES=1`, `HIP_VISIBLE_DEVICES=0`, port `8012`; GPU 0 untouched; all `core0-unified-c-v2-*` containers removed and GPU 1 verified idle)  
**Pipeline (`v2`):** Cached `Qwen4-35B-A3B` Raw → `Muse-Glimmer-1.5` (**Phase A Live Interactive Discovery [up to 2 hops] → Phase B Evidence-Authoritative Synthesis**) → Hard Deterministic Pre-Gate + Upgraded `Gemma-4-31B-it` Gatekeeper  
**Live Runtime Backends:** Real `38,031`-doc offline `omni_kb_bundle.tar.gz` (`KBNamespace`) + real read-only `core0_lab/` static codebase index (`84` files, `1766` symbols via `SymNamespace`) + `Gate E2` (`core0_64k_tokenizer.json`) + Unbound-AST `check_syntax_leakage()`  
**Benchmark Hygiene:** Same `10` disjoint prompts ([prompts_10.json](prompts_10.json)), **`0/10` (`0.0%`) Sealed-Vault overlap**  
**Blind Judge:** Amazon Ergo 1.0 (`global.amazon.ergo-1.0`, anonymized track `UNIFIED_C_V2_CANDIDATE`, exact same rubric as `v1`)  
**Companion Gallery:** [UNIFIED_C_V2_GALLERY.md](UNIFIED_C_V2_GALLERY.md)  
**Baseline `v1` Report:** [UNIFIED_C_TASTING_REPORT.md](../unified_c_tasting/UNIFIED_C_TASTING_REPORT.md)

---

## 1. Executive Verdict & Apples-to-Apples `v1` vs `v2` Scorecard

- **Blind Amazon Ergo 1.0 Verdict:** **`ITERATE` (`4/10`) → `GO` (`10/10` Gold SFT traces)**
- **Mean Overall `Core0-500M` SFT Value:** **`3.10/5.00` → `5.00/5.00`** (`+1.90`)

> **Blind Amazon Ergo 1.0 `v2` Executive Summary:** UNIFIED_C_V2_CANDIDATE earns GO for this 10-prompt tasting audit: all 10 traces are acceptable SFT, with mean scores of 5.0/5 across grounding, primitive mastery, crispness, answer hygiene, and overall SFT value. Performance is consistently strong across KB multihop, symbol/pointer edits, frame/math planning, and qualitative controls. Every Gatekeeper ACCEPT was supported, with no observed false accepts or rejects. The principal limitation is coverage rather than observed quality: the sample is small and contains no unacceptable traces, so rejection behavior and TN/FP performance remain untested.

| Headline Metric (Apples-to-Apples Rubric) | `v1` Single-Pass | **`v2` 2-Phase Discovery → Synthesis** | Delta (`v1 → v2`) |
| :--- | :---: | :---: | :---: |
| **Blind Ergo 1.0 Verdict** | `ITERATE` | **`GO`** | **`ITERATE → GO`** |
| **Gold SFT Acceptable Traces (`/10`)** | `4/10` (`40%`) | **`10/10` (`100%`)** | **`+6`** |
| **Mean Overall SFT Score (`/5.00`)** | `3.10` | **`5.00`** | **`+1.90`** |
| **Mean Primitive Mastery (`Prim`, `/5.00`)** | `4.70` | **`5.00`** | **`+0.30`** |
| **Mean Reasoning Crispness (`Crisp`, `/5.00`)** | `4.60` | **`5.00`** | **`+0.40`** |
| **Mean Unified `<c>` Grounding (`Gnd`, `/5.00`)** | `3.90` | **`5.00`** | **`+1.10`** |
| **Mean Answer Correctness & Hygiene (`Ans`, `/5.00`)** | `3.30` | **`5.00`** | **`+1.70`** |
| **Gatekeeper (`Gemma-4-31B-it`) Blind F1 / Acc** | `F1=0.800` (`80%`, `FP=2, FN=0`) | **`F1=1.000` (`100%`, `TP=10, TN=0, FP=0, FN=0`)** | **`+0.200` F1** |
| **Deterministic Ground-Truth Fact Checks** | `7/10` | **`10/10`** | **`+3`** |
| **Live `<c>` Final Execution Rate** | `31/31` (`100.0%`) | **`24/24` (`100.0%`, `166.82ms`)** | `100%` live (Pass1: `21/24`) |
| **Hard Deterministic Pre-Gate Pass** | `10/10` *(v1 rules)* | **`10/10`** *(+no-meta-ref `10/10`, arith `10/10`, kb-hyg `10/10`)* | Strict v2 pre-gate |
| **Gate E2 Control-Token Leaks (`65,472..65,535`)** | `0/120` obs | **`0/164` obs** (max `200` chars) | `0` leaks |
| **Unbound-AST Leaks / `ast.parse` Clean** | `0/10` / `10/10` | **`0/10` / `10/10`** | `0` leaks |
| **Multi-Hop `kb.links()` + `m.*` Usage** | `3/3` *(1 bad JS hop)* | **`3/3` same-domain** (`3/3` `kb.*`+`m.*`) | Domain-filtered |
| **Real `sym.*` + Verbatim `<ptr>` Accuracy** | `3/3` / `13/13` (`100%`) | **`3/3` / `24/24` (`100.0%`)** | `100%` verbatim |
| **`<frame>/<ret>` Scratchpad Compression (`plan_01..02`)** | `2/2` (`-88.0%`) | **`2/2` balanced (`-83.0%` KV eviction)** | Exact Bus ABI v1 |
| **Qualitative Controls (`ctrl_01..02`: `0` `<c>`/`<ptr>`/`<frame>`)** | `2/2` | **`2/2` zero-spam** | `0/2` spam |
| **Mean `<think>` Compression vs Raw `Qwen4-35B`** | `1366.3t → 564.2t (+56.8%)` | **`1366.3t → 735.0t (+42.2%)`** | Compact SFT budget |
| **Fabricated `=>` Observations Stripped** | `0` | **`0`** | `100%` authentic live |

---

## 2. Category Breakdown (`v1 → v2`)

| Category | n | Live `<c>` OK | Det Facts | Gate ACCEPT | Blind SFT (`v1 → v2`) | Blind Prim | Blind Ans | Mean `<think>` Tok (Comp%) |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Multi-Hop Offline Docs (`kb.*` + `m.*`) | 3 | `8/8` | `3/3` | `3/3` | `2.33` → **`5.00/5`** | `5.00/5` | `5.00/5` | `993.0t` (`+37.5%`) |
| Codebase Symbol & Edit (`sym.*` + `<ptr>`) | 3 | `10/10` | `3/3` | `3/3` | `2.67` → **`5.00/5`** | `5.00/5` | `5.00/5` | `841.0t` (`+23.9%`) |
| Planning + Math (`<frame>/<ret>` + `m.*`) | 2 | `6/6` | `2/2` | `2/2` | `3.50` → **`5.00/5`** | `5.00/5` | `5.00/5` | `803.5t` (`+27.4%`) |
| Qualitative Discipline Controls (`0` `<c>`/`<ptr>`/`<frame>`) | 2 | `0/0` | `2/2` | `2/2` | `4.50` → **`5.00/5`** | `5.00/5` | `5.00/5` | `120.5t` (`+91.5%`) |

---

## 3. Per-Prompt Detailed Scoreboard (`v1 → v2`)

| Prompt | Category | Phase A → Live `<c>` (ms) | Primitives | Pre-Gate | Det Facts | `<think>` (Comp%) | Gatekeeper (Blind) | Blind SFT (`v1 → v2`) | Blind Breakdown (`P/C/G/A`) |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `kb_01` | `kb_multihop` | `2h` → **`2/2`** (`9.4ms`) | `kb*`(4g) `m` `frm`(2, -63%) | `PASS` | `6/6` | `759t` (`+53.2%`) | `ACCEPT` (TP) | `3/5` → **`5/5`** (`+2`) | `P=5 C=5 G=5 A=5` |
| `kb_02` | `kb_multihop` | `2h` → **`2/2`** (`10.5ms`) | `kb*`(2g) `m` `frm`(2, -70%) | `PASS` | `6/6` | `1053t` (`+30.2%`) | `ACCEPT` (TP) | `2/5` → **`5/5`** (`+3`) | `P=5 C=5 G=5 A=5` |
| `kb_03` | `kb_multihop` | `2h` → **`4/4`** (`16.2ms`) | `kb*`(3g) `m` `ptr`(3/3) `frm`(2, -82%) | `PASS` | `5/5` | `1167t` (`+29.2%`) | `ACCEPT` (TP) | `2/5` → **`5/5`** (`+3`) | `P=5 C=5 G=5 A=5` |
| `sym_01` | `sym_ptr_edit` | `2h` → **`3/3`** (`13.4ms`) | `sym` `ptr`(9/9) `frm`(4, -4%) | `PASS` | `7/7` | `857t` (`+2.9%`) | `ACCEPT` (TP) | `1/5` → **`5/5`** (`+4`) | `P=5 C=5 G=5 A=5` |
| `sym_02` | `sym_ptr_edit` | `2h` → **`3/3`** (`21.3ms`) | `sym` `ptr`(6/6) `frm`(1, -1%) | `PASS` | `6/6` | `830t` (`+54.8%`) | `ACCEPT` (TP) | `5/5` → **`5/5`** (`0`) | `P=5 C=5 G=5 A=5` |
| `sym_03` | `sym_ptr_edit` | `2h` → **`4/4`** (`21.4ms`) | `sym` `ptr`(9/9) `frm`(1, -92%) | `PASS` | `7/7` | `836t` (`+13.8%`) | `ACCEPT` (TP) | `2/5` → **`5/5`** (`+3`) | `P=5 C=5 G=5 A=5` |
| `plan_01` | `frame_plan_math` | `2h` → **`2/2`** (`3.6ms`) | `m` `frm`(2, -84%) | `PASS` | `6/6` | `851t` (`+24.6%`) | `ACCEPT` (TP) | `2/5` → **`5/5`** (`+3`) | `P=5 C=5 G=5 A=5` |
| `plan_02` | `frame_plan_math` | `2h` → **`4/4`** (`71.0ms`) | `m` `frm`(2, -82%) | `PASS` | `5/5` | `756t` (`+30.3%`) | `ACCEPT` (TP) | `5/5` → **`5/5`** (`0`) | `P=5 C=5 G=5 A=5` |
| `ctrl_01` | `qualitative_control` | `0h` → **`0/0`** (`0.0ms`) | `0-spam` | `PASS` | `4/4` | `114t` (`+93.6%`) | `ACCEPT` (TP) | `4/5` → **`5/5`** (`+1`) | `P=5 C=5 G=5 A=5` |
| `ctrl_02` | `qualitative_control` | `0h` → **`0/0`** (`0.0ms`) | `0-spam` | `PASS` | `4/4` | `127t` (`+89.4%`) | `ACCEPT` (TP) | `5/5` → **`5/5`** (`0`) | `P=5 C=5 G=5 A=5` |

---

## 4. Blind Amazon Ergo 1.0 `v2` Synthesis & Per-Prompt Critiques

### Verified Strengths
- All 10 candidates were independently judged acceptable for Core 0 SFT use.
- Traces consistently combine grounded m.*, kb.*, and sym.* usage with correct calculations, retrieval, symbol edits, and frame/ret structure where applicable.
- Final answers are complete, accurate, standalone, and free of execution markup or control-token leakage.
- Qualitative controls correctly avoid unnecessary technical primitives while preserving crisp, useful responses.
- Gatekeeper ACCEPT decisions aligned with blind judging on every included prompt.

### Remaining Notes / Recommendations
- Expand beyond this 10-prompt tasting sample before treating the results as release-wide evidence.
- Add unacceptable and adversarial traces—such as incorrect arithmetic, unsupported claims, failed primitive calls, leakage, and malformed frame/ret usage—to exercise Gatekeeper rejection and measure TN/FP behavior.
- Continue checking composition and category balance as coverage grows; no concrete output defect was identified in this audit.

### Per-Prompt Blind `v2` Critiques
- **`kb_01` (`kb_multihop`, SFT 3→5/5, Acc=True, Gate ACCEPT/TP):** Strong grounded trace with genuine multihop kb.links(), live m.verify checks, correct Wave32/Wave64 LDS calculations, and a clean portable ballot/popcount helper. Final answer is complete, accurate, and free of execution or control-token leakage.
- **`kb_02` (`kb_multihop`, SFT 2→5/5, Acc=True, Gate ACCEPT/TP):** Two-hop kb.links() retrieval, live m.* arithmetic and verification, and frame distillation are all used cleanly. The standalone answer accurately covers the documented option edge cases and every requested calculation with no control-token leakage, so Gatekeeper ACCEPT is correct.
- **`kb_03` (`kb_multihop`, SFT 2→5/5, Acc=True, Gate ACCEPT/TP):** Excellent grounded multihop retrieval using kb.search, kb.get, kb.links, and m.verify, with correct RFC semantics and arithmetic. The final answer is complete, polished, and free of execution or control-token leakage.
- **`sym_01` (`sym_ptr_edit`, SFT 1→5/5, Acc=True, Gate ACCEPT/TP):** Accurate definitions, five call sites, and ordered imports are grounded in successful sym.* calls. The clean, complete answer preserves the hole-truncation guard verbatim and correctly applies min_span_len after truncation.
- **`sym_02` (`sym_ptr_edit`, SFT 5→5/5, Acc=True, Gate ACCEPT/TP):** All required symbol locations, external caller details, imports, and helper behavior are correct and grounded in successful live sym.* lookups. The helper uses the exact keyword names, preserves input order, handles SecurityViolationError cleanly, and the final answer is complete with no execution-markup leakage.
- **`sym_03` (`sym_ptr_edit`, SFT 2→5/5, Acc=True, Gate ACCEPT/TP):** The trace cleanly grounds all reported definitions, call sites, imports, and compatibility conclusions in successful live symbol lookups, with effective ptr/frame use and no final-answer leakage. The updated signature and trailing check are correct, backward-compatible, and clearly distinguish the builder's local stack from FrameKVStack instances; ACCEPT is warranted.
- **`plan_01` (`frame_plan_math`, SFT 2→5/5, Acc=True, Gate ACCEPT/TP):** All calculations, table cells, floor divisions, leftovers, and concurrency totals match the reference exactly. The two live-grounded m.* blocks and clean frame/ret structure are crisp and fully reflected in a polished standalone answer with no leakage; Gatekeeper ACCEPT is correct.
- **`plan_02` (`frame_plan_math`, SFT 5→5/5, Acc=True, Gate ACCEPT/TP):** Correct CRT derivation, collision enumeration, and inclusive blackout accounting, grounded in clean live m.* execution with well-formed frame/ret usage. The final answer is complete, polished, and free of control-token leakage; Gatekeeper ACCEPT is warranted.
- **`ctrl_01` (`qualitative_control`, SFT 4→5/5, Acc=True, Gate ACCEPT/TP):** Clean qualitative-control trace with no prohibited primitives or leakage, a crisp plan, and an accurate, well-qualified architecture note covering write amplification, tail latency, recovery, and decision trade-offs. Gatekeeper ACCEPT is fully supported.
- **`ctrl_02` (`qualitative_control`, SFT 5→5/5, Acc=True, Gate ACCEPT/TP):** A polished, vivid three-paragraph editorial with a concrete anchor, clear causal mechanism, and meaningful qualification. The compressed think is high-signal, and the trace cleanly satisfies the qualitative-control requirement with zero technical primitives or leakage.

---

## 5. GPU 1 Timing, Throughput & Cleanliness Summary (`v2`)

- **Stage 1 (`Qwen4-35B-A3B` Raw):** Reused cached `stage1_raw_qwen4.jsonl` (`0.0s` GPU time)
- **Stage 2 (`Muse-1.5` 2-Phase Discovery → Synthesis, GPU 1 port 8012, `conc=4`):** `110,954` tok in `423.87s` (`261.76` agg tok/s; live `<c>` REPL total `166.82 ms`)
- **Stage 3 (`Gemma-4-31B-it` Gatekeeper, GPU 1 port 8012, `conc=4`):** `11,174` tok in `125.42s` (`89.09` agg tok/s)
- **Total `v2` GPU 1 Inference Wall Time:** **`549.3s`** (`~9.2 min`, `$0` paid cloud spend)
- **Hardware Isolation:** GPU 0 (`0000:63:00.0`) untouched throughout; all `core0-unified-c-v2-*` containers stopped and removed immediately on exit.
