# Modular Bus Models & Core 0 Explained in 3 Minutes

> **TL;DR:** A **Modular Bus Model (MBM)** replaces monolithic "one giant block of weights" LLMs with a motherboard-style architecture built around a standardized internal bus: a compact reasoning core, a deterministic native code bus, a zero-VRAM host-RAM memory bus, and plug-in expansion sockets. **Core 0** (`Core0-500M` + `Core0 Bus ABI v1`) is the first open-source implementation — pairing a **`~275 MB` Q4 looped reasoning core** with **`54 µs` C++17 primitives**, **zero-VRAM INT4 Engram tables**, and **hot-swappable domain packs**.

---

## 1. What is a Modular Bus Model (MBM)? — And How Core 0 Builds It

Monolithic LLMs (30B–70B+ parameters) force one giant block of weights to memorize facts, guess arithmetic, juggle long context, and hold every domain specialty at once:

- **Memorizing facts and API syntax inside floating-point weights**, where every new skill requires retraining or fine-tuning the whole monolith.
- **Guessing arithmetic and symbolic math token by token**, burning hundreds of reasoning tokens on calculations a CPU finishes in microseconds.
- **Re-generating long code blocks and quotes from memory**, risking silent typos and wasting attention bandwidth.

A **Modular Bus Model (MBM)** flips that design by working like a **computer motherboard** built around a **standardized internal bus**:

1. **A Compact Reasoning Core** — small, fast neural weights devoted almost entirely to thinking, planning, and synthesis.
2. **A Deterministic Code Bus** — compiled native code (C++) runs inline in microseconds for exact math, offline lookups, memory eviction, and verbatim copying instead of making neural weights guess.
3. **A Zero-VRAM Memory Bus** — massive external factual lookup tables streamed directly from host RAM with zero GPU VRAM cost.
4. **Plug-In Expansion Sockets** — standardized hidden-state sockets where hot-swappable specialist modules (Coding, STEM, Prose, custom domains) and safety/style controllers snap in and out **without ever retraining the base core**.

### Our Open Implementation: Core 0 (`Core0-500M` + `Core0 Bus ABI v1`)

![Core 0 — Fusion of C++ Code & Neural Weights](images/01_big_picture.jpg)

In **Core 0**, roughly **92%** of `Core0-500M`'s `~468M` parameters (`~275 MB` at Q4) are dedicated purely to **reasoning, planning, and synthesis**. Everything deterministic, table-shaped, or domain-specific attaches cleanly over **`Core0 Bus ABI v1`**:

1. **Real-Time `<c>` C++17 Code Bus (`54 µs`):** Runs sandboxed exact math (`m.*`), offline BM25 docs (`kb.*`), codebase symbol navigation (`sym.*`), byte-exact context copying (`<ptr>`), and call-stack KV eviction (`<frame>/<ret>`).
2. **Zero-VRAM INT4 Engram Memory Bus (`Arm F3`):** Streams `576 MB` core + `1–4 GB` domain n-gram tables directly from host RAM (`0 B` GPU VRAM during CPU offload), saving **`> 25%`** pretraining tokens at `0.00e+00` INT4 quantization error.
3. **Plug-In Domain MoE Expansion Sockets (`Core0 Bus ABI v1`):** Hot-swappable `228M–1.5B` sparse MoE specialists (`~28M–100M` active parameters) and `13 KB` style/guardrail vectors that snap into 4 fixed sockets on the frozen core without retraining it.

---

## 2. Inside `Core0 Bus ABI v1` — How One Token Flows Through the Stack

![Inside Core0 Bus ABI v1 — How the Pieces Fit Together](images/02_bus_architecture.jpg)

Every Core 0 model shares the same immutable **`65,536`-token (`uint16`) vocabulary** (`0..65,471` ByteLevel BPE + `65,472..65,535` reserved bus control tokens) and a clean `2 + 4 + 2` looped trunk (`H = 2,304`):

1. **Prelude (`L0–L1`, 2 Pure Layers):** Processes raw token embeddings with **zero** auxiliary injections. During Gate `M1a` silicon ablations, we discovered the **Prelude Purity Law**: injecting external signals at Layer 0 disrupts early induction heads, so all memory and sidecar taps wait until after Layer 1.
2. **L2 Tier-1 Engram (`Arm F3`):** Right after the Prelude, a `20`-head context gate queries `4×8d` n-gram tables gated by an offline cross-document (`df >= 3`) static Bloom filter. It exports bit-exact packed INT4 (`16 B / 32d`) and sits in system RAM when offloaded (`0 B` GPU VRAM).
3. **Looped Core (`L2–L5`, 4 Shared Layers × `R` Loops):** The same 4 layers run `R = 2` loops during pretraining and `R = 1..4` at inference time. Because Loop 1 shares its KV cache with deeper loops, **Freeze-Masked `R=1 → 4` Self-Speculation** drafts cheaply at `R=1` and verifies in parallel at `R=4` for a **`1.399×` real GPU speedup** at **`0 B`** extra VRAM (`8/8` bit-exact FP32 greedy parity). Three of the four **ReZero sidecar sockets** (`core_l2`, `core_l3`, `core_l4`) sit right here.
4. **Coda (`L6–L7`, 2 Output Layers):** Houses the 4th late socket (`coda_final`), the unified `64K` LM head, and a QK-Normalized `<ptr>` pointer head.
5. **Deterministic C++17 Runtime Layer (Zero Extra Model Weights):** Intercepts bus control tokens inline during generation:
   - **`<c>` REPL (`54 µs`):** Executes exact BigInt/Rational/Symbolic math (`m.*`), offline BM25 docs (`kb.*`), and codebase symbols (`sym.*`), injecting the exact result after `=>` (`153/153` ASan+UBSan+LSan clean).
   - **`<frame>/<ret>` KV Stack (`20.11×` smaller):** Pops temporary scratchpad tokens right out of the KV cache with exact RoPE rewind and `0.00e+00` BF16 train-vs-infer parity.
   - **`<ptr>` Context `memcpy` (`0.79–1.29 µs`):** Copies verbatim spans straight from the prompt or prior context with `100%` lossless seam re-lexing.
   - **Tier-3 C99 UTF-8 Aho-Corasick + Gate E2 Sanitizer (`0.12–0.20 ms` / 4K tok):** Triggers offline lookups with `0.00%` false-positive rate and blocks `100%` (`0/130`) of unauthorized control-token or `<tool_call>` hijack attempts.

### Concrete Worked Example Trace

Watch how all four primitives collaborate on a single coding-and-math turn without burning extra weights or KV memory:

```text
User: Check the checksum modulus in src/hash.cpp, compute (2^31 - 1) mod 9973,
      and return the exact signature line from src/hash.cpp.

Model stream (inline C++17 runtime observations shown after =>):
<think>
  <frame>                                          # Open temporary scratchpad KV frame
    <c>sym.find("checksum_mod", "src/hash.cpp")    # 54 µs C++17 symbol lookup
      => line 42: uint32_t checksum_mod(const uint8_t* data, size_t len);
    </c>
    <c>m.mod(m.pow(2, 31) - 1, 9973)               # Exact BigInt math — zero guessing
      => 5112
    </c>
    <ret>line 42; mod=5112</ret>                   # Compact summary kept; scratchpad KV evicted (20.1× smaller)
  </frame>
</think>
The exact signature on line 42 of `src/hash.cpp` is:
`<ptr>uint32_t checksum_mod(const uint8_t* data, size_t len);</ptr>`
and `(2^31 - 1) mod 9973 = 5112`.
```

1. `<frame> ... </frame>` lets the model think and call tools freely, then **evicts the entire scratchpad from GPU KV memory** upon `<ret>`, keeping only the compact summary.
2. `<c>sym.find(...)` and `<c>m.mod(...)` execute natively in C++17 in **~54 microseconds** and stamp the exact `=>` result straight into the stream (those observed tokens are masked out of the next-token training loss so the trunk learns *how to ask*, never to hallucinate results).
3. `<ptr>...</ptr>` copies the function signature **byte-for-byte** from the context in **`~1 µs`**, making typo-free verbatim quoting trivial even for a 500M model.

---

## 3. Plug-and-Play Domain Packs — Trained to Welcome Unseen Sidecars

![Plug-and-Play Domain Packs — Trained to Welcome Unseen Sidecars](images/03_modular_packs.jpg)

A common trap with modular adapters is **co-adaptation**: if you only train adapters after freezing a model, the trunk's hidden states were never shaped to communicate cleanly over sidecar sockets — or if you train them naively, the trunk breaks when you unplug the adapter.

Core 0 solves this in three stages using **Tandem Sidecar WSD + Ephemeral FOMAML (`Arm C-v2`)**:

1. **Phase 1 (`0 → 5B` Tokens):** Pretrain the universal `Core0-500M` foundation trunk + locked `Arm F3` Tier-1 Engram on SPDX-verified open data (prose, code, STEM, and universal core).
2. **Phase 2 (`5B → 20B` Tandem WSD):** Keep training the trunk *jointly* with **3 Starter Packs** (Human Prose, Coding, STEM) **plus 2 rotating Ephemeral "sparring" packs** that are periodically reset and swapped. Because the trunk sees fresh, short-lived sidecars on its 4 `Core0 Bus ABI v1` sockets, it learns to maintain clean, general-purpose socket interfaces — while staying strong even with **zero** sidecars attached.
3. **Frozen Trunk Lock:** Once Phase 2 finishes, the trunk freezes. In our `Gate E3-v3` silicon ablation (`Arm C-v2` vs iso-token post-hoc adapters), Tandem WSD delivered:
   - **`-0.00459` nat Unplugged Trunk WIN** (`95% CI [-0.0076, -0.0014]`) — training with sidecars made the *standalone* trunk better, not dependent!
   - **`0.00153` 4-turn KV-swap drift** (`4.1×` tighter than post-hoc), meaning you can hot-swap domain packs between turns via causal turn-level **CAST routing** without recomputing the prompt KV cache.
   - **Doubled `-0.01473` nat (`p < 0.001`) win on a `0%`-overlap Quarantined Stranger domain (`bio_med`)** that the trunk had *never* seen during pretraining.

### Flagship `1.5B-A100M` Coding Sidecar & `Core0-1.0B` Forward Compatibility

Because `Core0 Bus ABI v1` pins the hidden width (`H = 2,304`) and the 4 socket attachment points, a specialist pack can scale much wider in total capacity while keeping active compute tiny:

| Module | Geometry | Footprint (Q4) | Active Params | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Frozen `Core0-500M` Trunk** | `2 + 4×R + 2`, `H = 2,304` | **`~275 MB`** | `~468M` | Always resident; `92%` pure reasoning & planning |
| **Coding Pack *(Flagship)*** | **`1.5B-A100M` Sparse MoE** (`64E top-4`) + Code Engram | **`~870 MB`** | **`~100M`** | **`~1.15 GB` total VRAM with trunk!** |
| **STEM & Math Pack** | `228M-A28M` MoE + Formula Engram | `~125 MB` | `~28M` | Pairs with `<c> m.*` exact & symbolic math |
| **Human Prose Pack** | `228M-A28M` MoE (`0%` synthetic slop) | `~125 MB` | `~28M` | 100% real human prose across EN + multilingual |
| **`core0-guard-forge` Vector** | Orthogonal `.hats` style & guardrail bundle | **`13.3 KB`** | `0` extra layers | Forged on CPU in `58 ms` (`\|cos\| < 5e-9`) |

> **Forward Compatibility (`Core0-1.0B`):** The exact same `H = 2,304` `Core0 Bus ABI v1` sockets scale drop-in from `Core0-500M` to a future depth-upcycled **`Core0-1.0B`** trunk — so community domain packs forged with the open Apache-2.0 **Pack-Forge SDK** stay compatible across trunk upgrades.

---

## 4. Open-Science Roadmap & Real-Silicon Scorecard

![Core 0 Open-Science Roadmap & Real-Silicon Scorecard](images/04_roadmap_and_scorecard.png)

Every piece of Core 0 was falsified in isolation on local **`AMD Radeon AI PRO R9700`** hardware at **`$0` cloud spend** before starting the full `M3` pretraining run:

- **Stage C0 (`DONE`):** Frozen `64K uint16` open tokenizer (`3.44 B/t` fertility, `0%` Sealed-Vault overlap, `0%` synthetic prose) and blind-audited `Unified <c> v2` synthesis (`10/10`, `5.00/5.00`).
- **Stage C1 (`DONE`):** Locked `Arm F3` Tier-1 Engram (`>25%` token savings, `0.00e+00` bit-exact INT4 export) and C99 Tier-3 + Gate E2 sanitizer (`0.00%` FPR, `0.00%` hijack across 130 adversarial payloads).
- **Stage C2 (`DONE`):** `54 µs` C++17 `<c>` REPL (`153/153` ASan+UBSan+LSan PASS), `1.40×` `R=1→4` self-speculation speedup, `20.1×` `<frame>` KV compression, and `Gate E3-v3` Tandem WSD GO.
- **Stage C3 (`LIVE NOW`):** `Core0-500M` `M3` is actively pretraining on `2× R9700` (`18,782 tok/s`, Day 1: `0.520B` tokens, Train CE `11.13 → 2.7623`, `0` NaNs, `0` alloc retries) with daily `dev_locked` receipts and upcoming public **`5B` / `10B` / `20B`** milestone weights on [`rkcth/Core0-500M-dev`](https://huggingface.co/rkcth/Core0-500M-dev).
- **Stage C4 (`UP NEXT`):** Flagship **`1.5B-A100M` Coding Sidecar** (`~870 MB` Q4), STEM & Human Prose packs, and the public Apache-2.0 **Pack-Forge SDK** milestone releases.

---

## 5. Community Nightly Compute — Plug In Without Losing Your Daytime Machine

Core 0 is designed so independent contributors and community labs can run **repeatable, zero-loss overnight training or sidecar-forge shifts** on normal workstations (`7–8 hrs/night`) without dedicating a full-time cluster:

- **Zero-Loss Curfew Scheduling (`--until-hhmm`):** The detached Docker driver (`core0_lab/m3_train/run_m3_2gpu_driver.sh`) accepts a wall-clock curfew such as `--until-hhmm 08:00` (with DST-safe UTC arithmetic and a built-in 4-minute safety margin). Before the curfew hits, it sends a clean worker `SIGTERM`, finishes the current optimizer step, writes an atomic immutable snapshot (`model + optimizer + shard cursor + RNG state`), and exits cleanly so your GPUs are 100% free by morning.
- **Hardened & Reproducible Container:** Runs read-only against `/workspace:ro`, enforces `--ulimit core=0:0` and `< 85%` disk guards, supports `--gpus 1` or `--gpus 2`, and logs deterministic JSON evaluation receipts (`docs/day_001_eval.json`) after every shift.
- **Full Public Attribution:** Because every milestone trunk, tokenizer, shard manifest, and future Pack-Forge sidecar is **100% Apache-2.0**, contributors who donate nightly compute shifts (for foundation checkpoints, evaluation sweeps, or open domain packs) receive verifiable receipt credit and public attribution in the repository and HuggingFace model cards.

```bash
# Example: zero-loss 2-GPU overnight shift stopping cleanly before 08:00
./core0_lab/m3_train/run_m3_2gpu_driver.sh start --until-hhmm 08:00 --gpus 2 --compile

# Or single-GPU evening shift with automatic grad-accum parity
./core0_lab/m3_train/run_m3_2gpu_driver.sh start --until-hhmm 21:55 --gpus 1 --compile
```

---

## Where to Go Next

- **1,000-ft Overview:** [`README.md`](../README.md)
- **Full Technical Details, Silicon Gate Scorecards & CPU Quickstart:** [`docs/WHITEPAPER.md`](WHITEPAPER.md)
- **Live Day-1 Evaluation Receipt:** [`docs/day_001_eval.json`](day_001_eval.json)
- **HuggingFace Tokenizer, Manifests & Milestone Weights:** [`rkcth/Core0-500M-dev`](https://huggingface.co/rkcth/Core0-500M-dev)
