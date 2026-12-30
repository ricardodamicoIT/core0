# Core 0 — Technical Whitepaper, Silicon Scorecards & Quickstart

> Looking for the 60-second overview? See the [**Main Landing Page**](../README.md) or the plain-English [**3-Minute Visual Guide**](HOW_CORE0_WORKS.md).

**Core 0** is the first 100% open-source (`Apache-2.0`) implementation of a **Modular Bus Model (MBM)** — an AI architecture organized like a **computer motherboard** around a **standardized internal bus** instead of forcing one monolithic block of weights to memorize facts, guess arithmetic, juggle long context, and hold every specialty at once:

1. **A Compact Reasoning Core** — small, fast neural weights devoted almost entirely to thinking, planning, and synthesis.
2. **A Deterministic Code Bus** — compiled native code (C++) runs inline in microseconds for exact math, lookups, memory eviction, and verbatim copying instead of making neural weights guess.
3. **A Zero-VRAM Memory Bus** — massive external factual lookup tables streamed directly from host RAM with zero GPU VRAM cost.
4. **Plug-In Expansion Sockets** — standardized hidden-state sockets where hot-swappable specialist modules (Coding, STEM, Prose, custom domains) and safety/style controllers snap in and out without ever retraining the base core.

![Core 0 — Fusion of C++ Code & Neural Weights](images/01_big_picture.jpg)

Realizing this MBM blueprint, **Core 0** fuses a compact **`~468M`-parameter (`~275 MB` Q4) looped `2+4+2` (`H=2304`) reasoning core** directly with deterministic native C++17 primitives, zero-VRAM host-RAM memory tables, and hot-swappable domain modules over an immutable **`Core0 Bus ABI v1`** (`uint16`, `65,536`-token vocabulary):

- **`54 µs` Native C++17 `<c>` Coprocessor REPL (`m.*` / `kb.*` / `sym.*`):** Sandboxed exact rational/BigInt/symbolic math, sub-millisecond offline BM25 knowledge lookup, and static codebase symbol navigation with inline `=>` observations.
- **Zero-VRAM INT4 Engrams (`Arm F3`):** Post-Prelude Layer-2 multi-head context-gated n-gram memory (`4×8d` + offline cross-doc `df >= 3` Bloom admission) that exports bit-exact packed INT4 (`16 B / 32d`, `0.00e+00` quantization error) and saves **`> 25%`** pretraining tokens at `+3.72%` step overhead.
- **Byte-Exact `<ptr>` Context `memcpy` (`0.79–1.29 µs`):** Copies verbatim spans out of the context window via a QK-Normalized pointer head + C++17 `ptr_relexer` with `100%` lossless seam round-trip.
- **Call-Stack KV Frames (`<frame>/<ret>/<abort/>`):** Structured scratchpad eviction delivering **`20.11×` active KV-cache reduction** with **`0.00e+00` BF16 train-vs-infer parity**.
- **Freeze-Masked `R=1 → 4` Self-Speculative Decoding:** **`1.399×` real GPU wall-clock speedup** (`8/8` bit-exact FP32 greedy parity) at **`0` bytes** of extra VRAM.
- **Hot-Swappable `Core0 Bus ABI v1` Modular Domain Packs:** Tandem Sidecar WSD + Ephemeral FOMAML training (`Arm C-v2`) with causal turn-level CAST routing so external domain packs — including our flagship **`1.5B-A100M` Coding Sidecar (`~870 MB` Q4)** — plug into a frozen trunk cleanly and improve the unplugged trunk itself.
- **Open `core0-guard-forge`:** `~58 ms` CPU contrastive guardrail vector forge (`v_style ⊥ v_guard ⊥ V_protected`, `|cos| < 5e-9`, `0.0%` held-out FRR / `100%` block recall, `13.3 KB` authenticated `.hats` bundle).

---

## 1. Architecture Specification (`Core0-500M` + `Core0 Bus ABI v1`)

![Inside Core0 Bus ABI v1 — How the Pieces Fit Together](images/02_bus_architecture.jpg)

| Component | Specification |
| :--- | :--- |
| **Trunk Geometry** | `2` Pure Prelude Layers + `4` Looped Core Layers (`R=2` pretrain, `R=1..4` Anytime / Self-Spec) + `2` Coda Layers (`~468M` params, `~275 MB` Q4) |
| **Dimensions** | `H = 2304`, `D_ff = 6144`, `16` Q heads : `4` KV heads (`D_head = 128`, shared Loop-1 KV), `d_emb = 384` |
| **Vocabulary (`Core0 Bus ABI v1`)** | Exact `uint16` **`65,536`** tokens (`0..65,471` ByteLevel BPE + `65,472..65,535` immutable control/coprocessor bus tokens) |
| **Prelude Purity Law** | Zero auxiliary signal injection at `L0`/`L1`; protects early induction heads (discovered via Gate `M1a` silicon ablation) |
| **Tier-1 Engram (`Arm F3`, Locked)** | Post-Prelude Layer 2, `20`-Head Context Gate, `4×8d` (`524,288` rows/head), offline cross-doc `df >= 3` static Bloom filter, bit-exact packed INT4 (`16 B / 32d`, `0 B` GPU VRAM when CPU-offloaded) |
| **Native C++17 / C99 Primitives** | `54 µs` `<c>` REPL (`m.*`/`kb.*`/`sym.*`), `0.79–1.29 µs` byte-exact `<ptr>` re-lexer, `<frame>/<ret>` KV call stack (`20.11×` KV eviction, exact RoPE rewind), `0.12–0.20 ms` C99 Tier-3 UTF-8 Aho-Corasick + Gate E2 delimiter sanitizer |
| **4 Fixed Sidecar Sockets** | `core_l2`, `core_l3`, `core_l4`, `coda_final` (`H = 2304`, ReZero Sparse MoE + Tier-2 Engram + Causal Turn CAST Router + `BusRMSClamp`) |

---

## 2. Modular Domain Packs & Tandem Sidecar WSD (`Arm C-v2`)

![Plug-and-Play Domain Packs — Trained to Welcome Unseen Sidecars](images/03_modular_packs.jpg)

During Phase 2 (`5B → 20B` tokens), **Tandem Sidecar WSD + Ephemeral FOMAML (`Arm C-v2`)** co-trains the trunk alongside 3 starter packs (Human Prose, Coding, STEM) plus 2 rotating ephemeral "sparring" packs. The frozen `~275 MB` Q4 trunk retains clean, KV-swap-safe (`0.00153` 4-turn drift) `Core0 Bus ABI v1` sockets that welcome completely unseen domains (`-0.01473` nats on `0%`-overlap `bio_med`, `p < 0.001`).

| Module | Geometry | Q4 Size | Active Params | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Frozen `Core0-500M` Trunk** | `2 + 4×R + 2`, `H = 2,304` | **`~275 MB`** | `~468M` | Always resident; `92%` pure reasoning & planning |
| **Coding Sidecar *(Flagship)*** | **`1.5B-A100M` Sparse MoE** (`64E top-4`) + Code Engram | **`~870 MB`** | **`~100M`** | **`~1.15 GB` total VRAM with trunk** |
| **STEM & Math Pack** | `228M-A28M` MoE + Formula Engram | `~125 MB` | `~28M` | Pairs with `<c> m.*` exact & symbolic math |
| **Human Prose Pack** | `228M-A28M` MoE (`0%` synthetic slop) | `~125 MB` | `~28M` | 100% real human prose across EN + multilingual |
| **`core0-guard-forge` Vector** | Orthogonal `.hats` style & guardrail bundle | **`13.3 KB`** | `0` extra layers | Forged on CPU in `58.1 ms` (`\|cos\| < 5e-9`) |

Because `Core0 Bus ABI v1` fixes `H = 2,304` and the 4 socket interfaces, all domain packs scale drop-in from `Core0-500M` to future depth-upcycled **`Core0-1.0B`** trunks with zero pack retraining.

---

## 3. Real Silicon Gate Scorecard (`AMD Radeon AI PRO R9700`, `gfx1201`, `$0` Cloud Spend)

Every architectural decision in Core 0 was earned through falsifiable, isolated ablations on real local silicon — including negative results that saved us from silent regressions (such as discovering the **Prelude Purity Law** in Gate `M1a` and dropping dense Layer-0 lexer injection).

| Gate / Module | Scope | Headline Measured Result | Report & Receipt |
| :--- | :--- | :--- | :--- |
| **`Tokenizer 64K`** | `65,536` (`uint16`) ByteLevel BPE + Code-Safe Canonical LUT | **`3.44 B/t`** overall fertility (beats `200K–262K` baselines on Python, C++, Rust, Math/LaTeX, `<c>`), **`20.90%`** trigram key compression, **`0`** operator/case collisions, **`0.0%`** Sealed-Vault overlap | [`TOKENIZER_64K_REPORT.md`](../core0_lab/tokenizer_64k/TOKENIZER_64K_REPORT.md) |
| **`Gate E1` (`50M` Scale Lock)** | `Arm 0` vs `Arm F1` vs **`Arm F3`** (`50.00M` tok, `262K` rows/head) | **`Arm F3` LOCKED:** **`3.9410` (`51.47` PPL)** vs Baseline `4.0421` (`56.95` PPL) — **`-0.1011` nats**, **`> 25%` token savings**, **`+3.72%`** step overhead, **`0.00e+00`** bit-exact packed INT4 (`16 B/32d`) export, `0` alloc retries | [`GATE_E1_50M_SCALE_REPORT.md`](../core0_lab/gate_e1_scale/GATE_E1_50M_SCALE_REPORT.md) |
| **`Gate E2` (Tier-3 Trigger & Security)** | `38,031`-doc offline KB + 5 real OSS repos + 130 adversarial payloads | **`0.00%` FPR (`0/300`)**, **`100.00%` Precision / Recall / F1** (`TP=43, FP=0, FN=0`), **`0.12–0.20 ms`** C99 scan over 4K tokens, **`0.00%` (`0/130`)** unauthorized control-token & `<tool_call>` hijacks | [`GATE_E2_REPORT.md`](../core0_lab/tier3_trigger/GATE_E2_REPORT.md) |
| **`Gate M1a` (Code-Weights Fusion)** | All 5 Phase-1 C++ / Neural Fusion Primitives on `1× R9700` | **Prelude Purity Law** discovered; **`1.399×`** real GPU speedup (`8/8` bit-exact FP32 parity) via `R=1→4` freeze-masked self-speculation at `0 B` extra VRAM; **`20.11×`** active KV reduction (`0.00e+00` BF16 parity) via `<frame>/<ret>`; **`53.7–55.5 µs`** C++17 `<c>` REPL (`153/153` ASan+UBSan+LSan PASS); **`0.79–1.29 µs`** byte-exact `<ptr>` re-lexer | [`GATE_M1A_FUSION_SILICON_REPORT.md`](../core0_lab/fusion_primitives/silicon_gate_m1a/GATE_M1A_FUSION_SILICON_REPORT.md) |
| **`Gate E3-v3` (`Arm C-v2`)** | Tandem Sidecar WSD + Ephemeral FOMAML vs Iso-Token Post-Hoc | **Statistically significant `-0.00459` nat Unplugged Trunk WIN** (`95% CI [-0.0076, -0.0014]`), **`94.93%`** Core-Only share, **`0.00153`** 4-turn KV-swap drift (`4.1×` tighter than post-hoc), **doubled `-0.01473` (`p < 0.001`)** win on `0%`-overlap Quarantined Stranger `bio_med`, **`100%` `<tool_call>` / `90.74%` `<frame>`** attached control-token preservation | [`GATE_E3_V3_ARM_CV2_REPORT.md`](../core0_lab/tandem_wsd/GATE_E3_V3_ARM_CV2_REPORT.md) |
| **`Unified <c> v2` Trace Synthesis** | 2-Phase Interactive Discovery → Synthesis (Blind Amazon Ergo 1.0 audit) | **`10/10` (`5.00/5.00`) unanimous `GO`**: `24/24` live `<c>` exec, `24/24` byte-exact `<ptr>`, `-83.0%` `<frame>` KV eviction, `0/164` Gate E2 leaks, `0/10` Unbound-AST leaks | [`UNIFIED_C_V2_REPORT.md`](../core0_lab/unified_c_tasting_v2/UNIFIED_C_V2_REPORT.md) |
| **`core0-guard-forge`** | Open CPU contrastive guardrail vector forge (`dim=256`, 3 layers) | **`58.1 ms`** CPU forge, **`13.3 KB`** authenticated Safetensors `.hats`, `v_style ⊥ v_guard ⊥ V_protected` (`\|cos\| < 5e-9` deployed F32), **`0.0%` held-out FRR / `100%` block & paraphrase recall** | [`UNIFIED_C_AND_GUARD_FORGE_REPORT.md`](../core0_lab/guard_forge/UNIFIED_C_AND_GUARD_FORGE_REPORT.md) |

---

## 4. Live Open-Science Roadmap & Training Log (`Core0-500M` `M3`)

![Core 0 Open-Science Roadmap & Real-Silicon Scorecard](images/04_roadmap_and_scorecard.png)

`Core0-500M` is actively pretraining on local **`2× AMD Radeon AI PRO R9700 (32 GiB each)`** hardware with strict `ROCm gfx1201` memory hygiene (`num_alloc_retries == 0`, `peak_reserved <= 30.2 GiB`) and an open SPDX-verified corpus (`4.977B` Phase-1 tokens across `52` document-indexed `uint16` shards; `0.000%` Sealed-Vault benchmark or Stranger-eval overlap; `0` GPL/AGPL/LGPL/NC/ND records).

- **Training Plan:** `Phase 1 (0 → 5B tokens)` standalone `Core0-500M` + locked `Arm F3` Tier-1 Engram → zero-copy **`Phase 2 (5B → 20B tokens)`** `Arm C-v2` Tandem Sidecar WSD (`3` starter sidecars + `2×` staggered ephemeral FOMAML slots + live CAST router).
- **Open Milestone Weights:** Full checkpoint weights will be published on [`rkcth/Core0-500M-dev`](https://huggingface.co/rkcth/Core0-500M-dev) at the **`5B`**, **`10B`**, and **`20B`** token milestones; daily `dev_locked` evaluation receipts are logged continuously.
- **Community Nightly Compute:** Zero-loss overnight shifts (`7–8 hrs/night`) plug straight into the detached `--until-hhmm` Docker harness (`core0_lab/m3_train/run_m3_2gpu_driver.sh`) with atomic snapshot resume and full public attribution — see [`HOW_CORE0_WORKS.md`](HOW_CORE0_WORKS.md#5-community-nightly-compute--plug-in-without-losing-your-daytime-machine).

### Day 1 (`Night 1` — `2026-12-30`) Live Receipt ([`docs/day_001_eval.json`](day_001_eval.json))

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

**Honest Day-1 Tasting Highlights (`0.52B` tokens, standalone trunk, `0` non-finite generations):** At just 520M tokens (~10% of Phase 1), the model already emits valid Python docstrings, `for`/`if`/`raise ValueError` blocks, coherent English sentence structure, and well-formed `<think><c>56+56=>112</c>...</think>` bus syntax — while still exhibiting expected early-pretraining repetition loops ([`docs/day_001_eval.json`](day_001_eval.json)).

---

## 5. Quickstart & Reproducibility (CPU-Only)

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

## 6. Repository Layout

| Path | Description |
| :--- | :--- |
| [`LICENSE`](../LICENSE) | Apache License 2.0 |
| [`README.md`](../README.md) | 1,000-ft visual overview & live status |
| [`docs/HOW_CORE0_WORKS.md`](HOW_CORE0_WORKS.md) | 3-minute plain-English visual guide & worked trace |
| [`docs/WHITEPAPER.md`](WHITEPAPER.md) | Full technical whitepaper, silicon scorecards & Quickstart (this document) |
| [`docs/day_001_eval.json`](day_001_eval.json) | Live Day-1 (`0.520B` tok) evaluation receipt & snapshot metadata |
| [`docs/images/`](images/) | 16:9 dark-slate architecture, bus, domain pack & roadmap graphics |
| [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) | C++17 ASan+UBSan+LSan & Python pytest CI |
| `core0_lab/tokenizer_64k/` | Frozen 64K `uint16` BPE tokenizer, canonical LUT & corpus manifest |
| `core0_lab/pack_forge/` | `Core0-500M` looped trunk, `Arm F3` INT4 Engram, ReZero MoE sidecar |
| `core0_lab/fusion_primitives/` | C++17 `<c>` REPL, `ShadowLexer`, `<ptr>` re-lexer, `<frame>`, Self-Spec |
| `core0_lab/tier3_trigger/` | C99/Python UTF-8 Aho-Corasick & Gate E2 delimiter sanitizer |
| `core0_lab/guard_forge/` | Open CPU contrastive guardrail vector forge (`.hats`) |
| `core0_lab/tandem_wsd/` | `Core0 Bus ABI v1`, Causal CAST Router, `Arm C-v2` Tandem WSD |
| `core0_lab/gate_e1_scale/` | 50M-token Gate E1 scale confirmation harness & receipts |
| `core0_lab/m3_data/` | Open `uint16` shard pipeline & C++17 cross-doc `df>=3` Bloom |
| `core0_lab/m3_train/` | `2× R9700` DDP/ZeRO-1 trainer, immutable snapshots & morning eval |
| `core0_lab/unified_c_tasting_v2/` | Blind-audited `Unified <c> v2` SFT trace gallery & report |
| `core0_lab/coproc_c_repl.py` | Python reference `<c>` REPL + `kb.*` / `sym.*` runtime (`coproc_kb_sym.py`) |

---

## 7. Links & License

- **GitHub:** [`https://github.com/rkcth/core0`](https://github.com/rkcth/core0)
- **HuggingFace (Tokenizer, Manifests & Milestone Weights):** [`https://huggingface.co/rkcth/Core0-500M-dev`](https://huggingface.co/rkcth/Core0-500M-dev)
- **License:** All Core 0 code, tokenizer artifacts, canonical LUT, guardrail forge, documentation, and trained weights are released under the **[Apache License 2.0](../LICENSE)**. Upstream pretraining datasets retain their respective permissive SPDX licenses (zero GPL/AGPL/LGPL/NC/ND records; full provenance in [`data_manifest.json`](../core0_lab/tokenizer_64k/data_manifest.json)).
