<div align="center">

# Core 0

**Open-Source Neuro-Symbolic AI — Fusing a Tiny Reasoning Trunk with Native C++17 & Plug-in Domain Packs**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![CI](https://github.com/rkcth/core0/actions/workflows/ci.yml/badge.svg)](https://github.com/rkcth/core0/actions/workflows/ci.yml)
[![HuggingFace: rkcth/Core0-500M-dev](https://img.shields.io/badge/HuggingFace-Core0--500M--dev-yellow.svg)](https://huggingface.co/rkcth/Core0-500M-dev)
[![Live Training](https://img.shields.io/badge/Live%20Training-Day%201%20%C2%B7%200.52B%20tok-0ea5e9.svg)](docs/day_001_eval.json)

[**3-Minute Visual Guide**](docs/HOW_CORE0_WORKS.md) · [**Technical Whitepaper & Quickstart**](docs/WHITEPAPER.md) · [**HuggingFace Weights & Tokenizer**](https://huggingface.co/rkcth/Core0-500M-dev)

<br>

![Core 0 — Fusion of C++ Code & Neural Weights](docs/images/01_big_picture.jpg)

</div>

---

## Why Core 0?

- **Stop burning GPU weights on C++'s job.** Monolithic 30B–70B models waste most of their parameters memorizing facts, guessing arithmetic, and re-typing code from memory. Core 0 keeps **92% of its `~275 MB` Q4 trunk** focused purely on reasoning and planning.
- **Deterministic speed where accuracy matters.** Exact math, offline docs, codebase symbol lookup, verbatim copying, and scratchpad memory cleanup run natively in **C++17 in microseconds** — zero guessing, zero extra model weights.
- **Upgrade skills without retraining the brain.** Swap in compact domain packs over one immutable open bus (**`Core0 Bus ABI v1`**) instead of retraining a giant model from scratch.

---

## How the Stack Fits Together

![Inside Core0 Bus ABI v1 — How the Pieces Fit Together](docs/images/02_bus_architecture.jpg)

`Core0-500M` pairs a looped `2+4+2` reasoning trunk with three deterministic companions: a **`54 µs` C++17 `<c>` coprocessor** for exact math, offline search, and symbols; **zero-VRAM INT4 Engram tables** streamed from system RAM (`>25%` token savings); and **call-stack KV frames + byte-exact `<ptr>` copying** (`20.1×` smaller scratchpad memory). Because the core loops reuse Layer-1 KV cache, built-in self-speculation runs **`1.40×` faster** at zero extra VRAM.

---

## Plug-and-Play Domain Packs

![Plug-and-Play Domain Packs — Trained to Welcome Unseen Sidecars](docs/images/03_modular_packs.jpg)

Core 0's four bus sockets are co-trained alongside rotating "sparring" sidecars so the frozen `~275 MB` trunk welcomes brand-new unseen specialists cleanly — without losing standalone quality or breaking prompt KV caches between turns. Our upcoming flagship **`1.5B-A100M` Coding Sidecar** fits in **`~870 MB` Q4** (`~1.15 GB` total VRAM with the trunk), pairs with **`13 KB` CPU-forged `core0-guard-forge`** style/guardrail vectors, and stays 100% compatible with future **`Core0-1.0B`** trunks.

---

## Open-Science Roadmap & Live Progress

![Core 0 Open-Science Roadmap & Real-Silicon Scorecard](docs/images/04_roadmap_and_scorecard.png)

- **Live Pretraining Now (`Stage C3`):** `Core0-500M` is training openly on local **`2× AMD Radeon AI PRO R9700`** hardware at **`$0` cloud spend** (`18.8K tok/s`, **Day 1: `0.52B` tokens**, Train CE `11.13 → 2.76`, `0` NaNs) with daily public receipts in [`docs/day_001_eval.json`](docs/day_001_eval.json).
- **Public Milestone Releases:** Open **`Apache-2.0`** weights ship at **`5B`**, **`10B`**, and **`20B`** tokens on [`rkcth/Core0-500M-dev`](https://huggingface.co/rkcth/Core0-500M-dev), followed by our flagship Coding, STEM, and Human Prose packs.
- **Community Nightly Compute:** Spare workstation GPUs can plug into repeatable **`7–8 hrs/night`** zero-loss shifts via our detached `--until-hhmm` Docker runner with atomic resume and full public attribution.

---

## Go Deeper

| Resource | What's Inside |
| :--- | :--- |
| [**3-Minute Visual Guide (`docs/HOW_CORE0_WORKS.md`)**](docs/HOW_CORE0_WORKS.md) | Plain-English walkthrough of every component, a concrete worked `<c>/<frame>/<ptr>` example trace, and the nightly compute guide |
| [**Full Technical Details & Whitepaper (`docs/WHITEPAPER.md`)**](docs/WHITEPAPER.md) | Complete R9700 silicon gate scorecards, Day-1 evaluation breakdowns, architecture specs, and CPU-only Quickstart & build commands |
| [**HuggingFace Hub (`rkcth/Core0-500M-dev`)**](https://huggingface.co/rkcth/Core0-500M-dev) | Frozen `64K` (`uint16`) tokenizer, code-safe Engram LUT, SPDX corpus manifest, daily eval receipts, and upcoming milestone weights |

<div align="center">

<sub>100% Open-Source under the <a href="LICENSE">Apache License 2.0</a> · Built openly on local silicon at $0 cloud spend</sub>

</div>
