# Core 0 — Open Neuro-Symbolic Code-Weights Model Family

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![HuggingFace: rkcth/Core0-500M-dev](https://img.shields.io/badge/HuggingFace-rkcth%2FCore0--500M--dev-yellow.svg)](https://huggingface.co/rkcth/Core0-500M-dev)
[![CI](https://github.com/rkcth/core0/actions/workflows/ci.yml/badge.svg)](https://github.com/rkcth/core0/actions/workflows/ci.yml)

> **New here? Read the 3-Minute Visual Guide -> [`docs/HOW_CORE0_WORKS.md`](docs/HOW_CORE0_WORKS.md)** — a plain-English walkthrough of how the `~275 MB` Q4 trunk, `54 µs` C++17 coprocessor, zero-VRAM Engrams, and plug-in domain packs work together with a concrete worked example trace.

![Core 0 — Fusion of C++ Code & Neural Weights](docs/images/01_big_picture.jpg)

**Core 0** is a 100% open-source (`Apache-2.0`) neuro-symbolic model family built on a simple thesis: **stop burning billions of neural parameters on memorization, exact arithmetic, verbatim copying, and lookup tables.**

Instead of scaling a monolithic dense transformer to memorize everything in its weights, Core 0 fuses a compact **`~468M`-parameter (`~275 MB` Q4) looped `2+4+2` (`H=2304`) reasoning trunk** directly with deterministic native C++17 primitives and hot-swappable domain modules over an immutable **`Core0 Bus ABI v1`** (`uint16`, `65,536`-token vocabulary):

- **`54 µs` Native C++17 `<c>` Coprocessor REPL (`m.*` / `kb.*` / `sym.*`):** Sandboxed exact rational/BigInt/symbolic math, sub-millisecond offline BM25 knowledge lookup, and static codebase symbol navigation with inline `=>` observations.
- **Zero-VRAM INT4 Engrams (`Arm F3`):** Post-Prelude Layer-2 multi-head context-gated n-gram memory (`4×8d` + offline cross-doc `df >= 3` Bloom admission) that exports bit-exact packed INT4 (`16 B / 32d`, `0.00e+00` quantization error) and saves **`> 25%`** pretraining tokens at `+3.72%` step overhead.
- **Byte-Exact `<ptr>` Context `memcpy` (`0.79–1.29 µs`):** Copies verbatim spans out of the context window via a QK-Normalized pointer head + C++17 `ptr_relexer` with `100%` lossless seam round-trip.
- **Call-Stack KV Frames (`<frame>/<ret>/<abort/>`):** Structured scratchpad eviction delivering **`20.11×` active KV-cache reduction** with **`0.00e+00` BF16 train-vs-infer parity**.
- **Freeze-Masked `R=1 → 4` Self-Speculative Decoding:** **`1.399×` real GPU wall-clock speedup** (`8/8` bit-exact FP32 greedy parity) at **`0` bytes** of extra VRAM.
- **Hot-Swappable `Core0 Bus ABI v1` Modular Domain Packs:** Tandem Sidecar WSD + Ephemeral FOMAML training (`Arm C-v2`) with causal turn-level CAST routing so external domain packs — including our flagship **`1.5B-A100M` Coding Sidecar (`~870 MB` Q4)** — plug into a frozen trunk cleanly and improve the unplugged trunk itself.
- **Open `core0-guard-forge`:** `~58 ms` CPU contrastive guardrail vector forge (`v_style ⊥ v_guard ⊥ V_protected`, `|cos| < 5e-9`, `0.0%` held-out FRR / `100%` block recall, `13.3 KB` authenticated `.hats` bundle).

> **Open-Science Status (Live Pretraining In Progress):** `Core0-500M` (`M3`) is actively pretraining on local **`2× AMD Radeon AI PRO R9700 (gfx1201)`** hardware at **`$0` cloud spend** (`Phase 1: 0 → 5B` foundation on `4.977B` SPDX-verified open tokens → `Phase 2: 5B → 20B` Tandem Sidecar WSD). Live daily receipts are published in [`docs/`](docs/) and on HuggingFace at [`rkcth/Core0-500M-dev`](https://huggingface.co/rkcth/Core0-500M-dev).

---

## Architecture Overview (`Core0-500M` + `Core0 Bus ABI v1`)

![Inside Core0 Bus ABI v1 — How the Pieces Fit Together](docs/images/02_bus_architecture.jpg)

```mermaid
flowchart TB
    IN["Input Tokens (uint16, 65,536 vocab: 0..65,471 BPE + 65,472..65,535 Bus ABI v1)"]
    IN --> PRE["Prelude: 2 Pure Transformer Layers (H=2304, 16Q:4KVx128)<br/>Prelude Purity Law: Zero Auxiliary Injection at L0/L1"]
    PRE --> ENGRAM["Post-Prelude Layer-2 Tier-1 Engram (Arm F3)<br/>20-Head Context Gate + 4x8d + Offline Cross-Doc df>=3 Bloom<br/>Bit-Exact Packed INT4 Export (16 B / 32d, 0 VRAM during CPU offload)"]
    ENGRAM --> CORE["Looped Reasoning Core: 4 Shared Layers x R Loops (R=2 train, R=1..4 Anytime / Self-Spec)"]
    BUS["Core0 Bus ABI v1 — 4-Socket Modular Sidecar Bus<br/>ReZero Sparse MoE Sidecars + Tier-2 Engram + Causal Turn CAST Router + BusRMSClamp"] <--> CORE
    CORE --> CODA["Coda: 2 Output Layers + QK-Norm Pointer Head (<ptr>) + 64K LM Head"]
    CODA --> RT["Deterministic C++17 Runtime Engine"]
    RT --> C1["<c> Coprocessor REPL (54 us)<br/>m.* exact math | kb.* BM25 | sym.* AST"]
    RT --> C2["<ptr> Re-Lexer (0.8-1.3 us)<br/>Byte-exact context memcpy"]
    RT --> C3["<frame>/<ret> KV Stack<br/>20.11x active KV eviction"]
    RT --> C4["Tier-3 UTF-8 Aho-Corasick + Gate E2<br/>0.12-0.20 ms scan | 0% control-token hijack"]
```

```text
+------------------------------------------------------------------------------+
|                  Core0-500M (~468M Trunk, H=2304, D_ff=6144)                 |
|  [uint16 64K Tok] -> [Prelude: 2 Pure Layers] -> [L2 Arm F3 Tier-1 Engram]   |
|                           |                                                  |
|                           v                                                  |
|           [Looped Core: 4 Layers x R] <=====> [Core0 Bus ABI v1 Sidecars]    |
|              (Shared Loop-1 KV,               (3 Starter + 1 Ephemeral /     |
|               R=1->4 Self-Spec)                Hot-Swapped Domain Pack +     |
|                           |                    Tier-2 Engram + CAST Router)  |
|                           v                                                  |
|         [Coda: 2 Layers] ---> [64K LM Head + QK-Norm <ptr> Copy Head]        |
+------------------------------------------------------------------------------+
|                     Native C++17 / C99 Runtime Primitives                    |
|  * <c> REPL (54 us): BigInt/Rational/Sym math + kb.* + sym.* (ASan clean)   |
|  * <ptr> Re-Lexer (0.8-1.3 us): 100% lossless seam byte-exact copy          |
|  * <frame>/<ret> KV Call Stack: exact RoPE rewind, 20.11x KV reduction      |
|  * Tier-3 C99 UTF-8 Aho-Corasick + Gate E2 Sanitizer: 0.12-0.20 ms / 4K tok |
+------------------------------------------------------------------------------+
```

---

## Modular Domain Packs & Tandem WSD (`Core0 Bus ABI v1`)

![Plug-and-Play Domain Packs — Trained to Welcome Unseen Sidecars](docs/images/03_modular_packs.jpg)

During Phase 2 (`5B → 20B` tokens), **Tandem Sidecar WSD + Ephemeral FOMAML (`Arm C-v2`)** co-trains the trunk alongside 3 starter packs (Human Prose, Coding, STEM) plus 2 rotating ephemeral "sparring" packs. The result is a frozen `~275 MB` Q4 trunk whose 4 fixed `Core0 Bus ABI v1` sockets (`core_l2`, `core_l3`, `core_l4`, `coda_final`) are proven KV-swap safe (`0.00153` 4-turn drift) and welcome completely unseen domains (`-0.01473` nats on `0%`-overlap `bio_med`, `p < 0.001`).

- **Flagship Coding Sidecar (`1.5B-A100M` Sparse MoE):** `64` routed experts (`top-4` active, **`~100M` active params**), **`~870 MB` Q4** + Code Engram → **`~1.15 GB` total VRAM** alongside the frozen `Core0-500M` trunk!
- **STEM & Human Prose Packs:** Compact **`228M-A28M` MoE** packs (`~125 MB` Q4 each, `0%` synthetic prose slop) + optional **`13.3 KB`** `core0-guard-forge` orthogonal style/guardrail vectors.
- **Drop-In Forward Compatibility:** The fixed `H = 2,304` `Core0 Bus ABI v1` bus scales directly from `Core0-500M` to future depth-upcycled **`Core0-1.0B`** trunks with zero pack retraining. See [`docs/HOW_CORE0_WORKS.md`](docs/HOW_CORE0_WORKS.md) for the full visual walkthrough and nightly community compute workflow.

---

## Real Silicon Gate Scorecard (`AMD Radeon AI PRO R9700`, `gfx1201`, `$0` Cloud Spend)

Every architectural decision in Core 0 was earned through falsifiable, isolated ablations on real local silicon — including negative results that saved us from silent regressions (such as discovering the **Prelude Purity Law** in Gate `M1a` and dropping dense Layer-0 lexer injection).

| Gate / Module | Scope | Headline Measured Result | Report & Receipt |
| :--- | :--- | :--- | :--- |
| **`Tokenizer 64K`** | `65,536` (`uint16`) ByteLevel BPE + Code-Safe Canonical LUT | **`3.44 B/t`** overall fertility (beats `200K–262K` baselines on Python, C++, Rust, Math/LaTeX, `<c>`), **`20.90%`** trigram key compression, **`0`** operator/case collisions, **`0.0%`** Sealed-Vault overlap | [`TOKENIZER_64K_REPORT.md`](core0_lab/tokenizer_64k/TOKENIZER_64K_REPORT.md) |
| **`Gate E1` (`50M` Scale Lock)** | `Arm 0` vs `Arm F1` vs **`Arm F3`** (`50.00M` tok, `262K` rows/head) | **`Arm F3` LOCKED:** **`3.9410` (`51.47` PPL)** vs Baseline `4.0421` (`56.95` PPL) — **`-0.1011` nats**, **`> 25%` token savings**, **`+3.72%`** step overhead, **`0.00e+00`** bit-exact packed INT4 (`16 B/32d`) export, `0` alloc retries | [`GATE_E1_50M_SCALE_REPORT.md`](core0_lab/gate_e1_scale/GATE_E1_50M_SCALE_REPORT.md) |
| **`Gate E2` (Tier-3 Trigger & Security)** | `38,031`-doc offline KB + 5 real OSS repos + 130 adversarial payloads | **`0.00%` FPR (`0/300`)**, **`100.00%` Precision / Recall / F1** (`TP=43, FP=0, FN=0`), **`0.12–0.20 ms`** C99 scan over 4K tokens, **`0.00%` (`0/130`)** unauthorized control-token & `<tool_call>` hijacks | [`GATE_E2_REPORT.md`](core0_lab/tier3_trigger/GATE_E2_REPORT.md) |
| **`Gate M1a` (Code-Weights Fusion)** | All 5 Phase-1 C++ / Neural Fusion Primitives on `1× R9700` | **Prelude Purity Law** discovered; **`1.399×`** real GPU speedup (`8/8` bit-exact FP32 parity) via `R=1→4` freeze-masked self-speculation at `0 B` extra VRAM; **`20.11×`** active KV reduction (`0.00e+00` BF16 parity) via `<frame>/<ret>`; **`53.7–55.5 µs`** C++17 `<c>` REPL (`153/153` ASan+UBSan+LSan PASS); **`0.79–1.29 µs`** byte-exact `<ptr>` re-lexer | [`GATE_M1A_FUSION_SILICON_REPORT.md`](core0_lab/fusion_primitives/silicon_gate_m1a/GATE_M1A_FUSION_SILICON_REPORT.md) |
| **`Gate E3-v3` (`Arm C-v2`)** | Tandem Sidecar WSD + Ephemeral FOMAML vs Iso-Token Post-Hoc | **Statistically significant `-0.00459` nat Unplugged Trunk WIN** (`95% CI [-0.0076, -0.0014]`), **`94.93%`** Core-Only share, **`0.00153`** 4-turn KV-swap drift (`4.1×` tighter than post-hoc), **doubled `-0.01473` (`p < 0.001`)** win on `0%`-overlap Quarantined Stranger `bio_med`, **`100%` `<tool_call>` / `90.74%` `<frame>`** attached control-token preservation | [`GATE_E3_V3_ARM_CV2_REPORT.md`](core0_lab/tandem_wsd/GATE_E3_V3_ARM_CV2_REPORT.md) |
| **`Unified <c> v2` Trace Synthesis** | 2-Phase Interactive Discovery → Synthesis (Blind Amazon Ergo 1.0 audit) | **`10/10` (`5.00/5.00`) unanimous `GO`**: `24/24` live `<c>` exec, `24/24` byte-exact `<ptr>`, `-83.0%` `<frame>` KV eviction, `0/164` Gate E2 leaks, `0/10` Unbound-AST leaks | [`UNIFIED_C_V2_REPORT.md`](core0_lab/unified_c_tasting_v2/UNIFIED_C_V2_REPORT.md) |
| **`core0-guard-forge`** | Open CPU contrastive guardrail vector forge (`dim=256`, 3 layers) | **`58.1 ms`** CPU forge, **`13.3 KB`** authenticated Safetensors `.hats`, `v_style ⊥ v_guard ⊥ V_protected` (`\|cos\| < 5e-9` deployed F32), **`0.0%` held-out FRR / `100%` block & paraphrase recall** | [`UNIFIED_C_AND_GUARD_FORGE_REPORT.md`](core0_lab/guard_forge/UNIFIED_C_AND_GUARD_FORGE_REPORT.md) |

---

## Live Open-Science Roadmap & Training Log (`Core0-500M` `M3` — IN PROGRESS)

![Core 0 Open-Science Roadmap & Real-Silicon Scorecard](docs/images/04_roadmap_and_scorecard.png)

`Core0-500M` is currently training live on local **`2× AMD Radeon AI PRO R9700 (32 GiB each)`** hardware with strict `ROCm gfx1201` memory hygiene (`num_alloc_retries == 0`, `peak_reserved <= 30.2 GiB`) and an open SPDX-verified corpus (`4.977B` Phase-1 tokens across `52` document-indexed `uint16` shards; `0.000%` Sealed-Vault benchmark or Stranger-eval overlap; `0` GPL/AGPL/LGPL/NC/ND records).

- **Training Plan:** `Phase 1 (0 → 5B tokens)` standalone `Core0-500M` + locked `Arm F3` Tier-1 Engram → zero-copy **`Phase 2 (5B → 20B tokens)`** `Arm C-v2` Tandem Sidecar WSD (`3` starter sidecars + `2×` staggered ephemeral FOMAML slots + live CAST router).
- **Open Milestone Weights:** Full checkpoint weights will be published on [`rkcth/Core0-500M-dev`](https://huggingface.co/rkcth/Core0-500M-dev) at the **`5B`**, **`10B`**, and **`20B`** token milestones; daily `dev_locked` evaluation receipts are logged continuously.
- **Community Nightly Compute:** Zero-loss overnight shifts (`7–8 hrs/night`) plug straight into the detached `--until-hhmm` Docker harness (`core0_lab/m3_train/run_m3_2gpu_driver.sh`) with atomic checkpoint resume and full public attribution — see [`docs/HOW_CORE0_WORKS.md`](docs/HOW_CORE0_WORKS.md#5-community-nightly-compute--plug-in-without-losing-your-daytime-machine).

### Day 1 (`Night 1` — `2026-12-30`) Live Receipt ([`docs/day_001_eval.json`](docs/day_001_eval.json))

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Step / Tokens Seen** | **`3,965` steps / `519.70M` tokens (`0.520B`)** | `~2.6%` of 20B run (`Phase 1` foundation) |
| **Train CE Loss** | **`11.13 → 2.7623`** | Smooth convergence, `0` NaNs |
| **Throughput (`2× R9700`)** | **`18,782 tok/s`** | DDP + ZeRO-1 + `torch.compile`, `B=8, S=2048, GA=4` |
| **Memory & Stability** | **`23.60 GiB` peak reserved / `0` alloc retries** | Well below `30.2 GiB` ceiling |
| **`dev_locked` Overall NLL / PPL** | **`2.9530` / `19.16`** | Token-weighted across `1,043,591` scored tokens (`macro: 2.9529 / 19.16`) |
| **`dev_locked` Programming** | **`2.1568` / `8.64` PPL** | `260,888` scored tokens |
| **`dev_locked` STEM** | **`2.7369` / `15.44` PPL** | `260,924` scored tokens |
| **`dev_locked` Universal Core** | **`3.1033` / `22.27` PPL** | `260,822` scored tokens |
| **`dev_locked` Prose** | **`3.8148` / `45.37` PPL** | `260,957` scored tokens (100% real human prose) |
| **`dev_locked` Rare/Entity** | **`5.0206` / `151.51` PPL** | `149,146` rare-vocab tokens |
| **`dev_locked` `<c>`-Masked** | **`2.9599` / `19.30` PPL** | `228,324` scored / `21,532` masked observation tokens |

**Honest Day-1 Tasting Highlights (`0.52B` tokens, standalone trunk, `0` non-finite generations):** At just 520M tokens (~10% of Phase 1), the model already emits valid Python docstrings, `for`/`if`/`raise ValueError` blocks, coherent English sentence structure, and well-formed `<think><c>56+56=>112</c>...</think>` bus syntax — while still exhibiting expected early-pretraining repetition loops (`docs/day_001_eval.json`).

---

## Quickstart & Reproducibility (CPU-Only)

### 1. Build & Run the Native C++17 `<c>` Coprocessor REPL (`153/153` Tests)

```bash
# Release build (-O2, zero external dependencies)
g++ -std=c++17 -O2 -Wall -Wextra -Werror \
  core0_lab/fusion_primitives/coproc_c_cpp/coproc_c.cpp \
  core0_lab/fusion_primitives/coproc_c_cpp/coproc_c_num.cpp \
  core0_lab/fusion_primitives/coproc_c_cpp/test_coproc_c.cpp \
  -o /tmp/test_coproc_c && /tmp/test_coproc_c && rm -f /tmp/test_coproc_c

# Sanitized build (ASan + UBSan + LSan)
g++ -std=c++17 -O1 -g -Wall -Wextra -Werror \
  -fsanitize=address,undefined,leak -fno-omit-frame-pointer \
  core0_lab/fusion_primitives/coproc_c_cpp/coproc_c.cpp \
  core0_lab/fusion_primitives/coproc_c_cpp/coproc_c_num.cpp \
  core0_lab/fusion_primitives/coproc_c_cpp/test_coproc_c.cpp \
  -o /tmp/test_coproc_c_asan && /tmp/test_coproc_c_asan && rm -f /tmp/test_coproc_c_asan
```

### 2. Run the Python Unit Suites (`<c>` REPL, `core0-guard-forge`, Tier-3 Trigger)

```bash
pip install pytest numpy pyyaml "tokenizers>=0.20,<1.0"
pytest -v \
  core0_lab/test_coproc_c_repl.py \
  core0_lab/guard_forge/test_guard_forge.py \
  core0_lab/tier3_trigger/test_tier3_trigger.py
```

### 3. Run the `core0-guard-forge` CPU Demo (`~58 ms`)

```bash
python3 core0_lab/guard_forge/guard_forge.py --demo --out-dir /tmp/guard_demo
```

### 4. Load the Frozen `64K` (`uint16`) Tokenizer & Inspect the Open Corpus Manifest

```python
from tokenizers import Tokenizer
import json, numpy as np

tok = Tokenizer.from_file("core0_lab/tokenizer_64k/core0_64k_tokenizer.json")
assert tok.get_vocab_size() == 65536

ids = tok.encode("<think><c>37*24+19=>907</c></think>").ids
print("Encoded IDs:", ids)

# Load the 256 KiB code-safe Engram canonicalizer LUT (uint32[65536])
lut = np.fromfile("core0_lab/tokenizer_64k/code_safe_canonical_lut.bin", dtype="<u4")
print("Unique canonical keys:", len(np.unique(lut)))

manifest = json.load(open("core0_lab/tokenizer_64k/data_manifest.json"))
print("Protected Sealed-Vault suites:", manifest["sealed_vault_verification"]["protected_vault_suites"])
```

---

## Repository Layout

```text
core0/
├── LICENSE                                  # Apache-2.0
├── README.md                                # Project overview, architecture & live training log
├── docs/
│   ├── HOW_CORE0_WORKS.md                   # 3-minute plain-English visual guide & worked trace
│   ├── day_001_eval.json                    # Live Day-1 (0.520B tok) eval receipt & snapshot metadata
│   └── images/                              # 16:9 architecture, bus, domain pack & roadmap visuals
├── .github/workflows/ci.yml                 # C++17 ASan+UBSan+LSan & Python pytest CI
└── core0_lab/
    ├── tokenizer_64k/                       # Frozen 64K uint16 BPE tokenizer, canonical LUT & manifest
    ├── pack_forge/                          # Core0-500M looped trunk, Arm F3 INT4 Engram, ReZero MoE sidecar
    ├── fusion_primitives/                   # C++17 <c> REPL, ShadowLexer, <ptr> re-lexer, <frame>, Self-Spec
    ├── tier3_trigger/                       # C99/Python UTF-8 Aho-Corasick & Gate E2 delimiter sanitizer
    ├── guard_forge/                         # Open CPU contrastive guardrail vector forge (.hats)
    ├── tandem_wsd/                          # Core0 Bus ABI v1, Causal CAST Router, Arm C-v2 Tandem WSD
    ├── gate_e1_scale/                       # 50M-token Gate E1 scale confirmation harness & receipts
    ├── m3_data/                             # Open uint16 shard pipeline & C++17 cross-doc df>=3 Bloom
    ├── m3_train/                            # 2x R9700 DDP/ZeRO-1 trainer, immutable snapshots & morning eval
    ├── unified_c_tasting_v2/                # Blind-audited Unified <c> v2 SFT trace gallery & report
    └── coproc_c_repl.py / coproc_kb_sym.py  # Python reference <c> REPL + kb.* / sym.* runtime
```

---

## Links & License

- **GitHub:** [`https://github.com/rkcth/core0`](https://github.com/rkcth/core0)
- **3-Minute Visual Guide:** [`docs/HOW_CORE0_WORKS.md`](docs/HOW_CORE0_WORKS.md)
- **HuggingFace (Tokenizer, Manifests & Milestone Weights):** [`https://huggingface.co/rkcth/Core0-500M-dev`](https://huggingface.co/rkcth/Core0-500M-dev)
- **License:** All Core 0 code, tokenizer artifacts, canonical LUT, guardrail forge, documentation, and trained weights are released under the **[Apache License 2.0](LICENSE)**. Upstream pretraining datasets retain their respective permissive SPDX licenses (zero GPL/AGPL/LGPL/NC/ND records; full provenance in [`data_manifest.json`](core0_lab/tokenizer_64k/data_manifest.json)).
