# Core 0 Stage `C3` `M3` Open `uint16` Pretraining Shard Pipeline, Phase-1 `5.0B`-Token Foundation Corpus & Offline Cross-Doc `df >= 3` (`Arm F3`) Bloom Filter Report

**Date:** `2026-12-29` (`22:06–23:40 EST`, completed cleanly `20 min` ahead of `00:00 EST` midnight M3 launch)  
**License:** `Apache-2.0` (all pipeline code, C++17 Bloom accelerator, loader, manifests, and tests; upstream corpus shards preserve their exact per-shard permissive SPDX licenses — `0` GPL/AGPL/LGPL/NC/ND/Proprietary)  
**Hardware Used:** **CPU-ONLY (`0` GPU touch)** (`AMD Ryzen Threadripper PRO 3955WX`, capped at `16` workers / `12` Bloom threads at `nice +10`, zero interference with GPU 0 `:8002` or GPU 1 `Gate E3-v3 Arm C-v2`; `$0` cloud spend)  
**Status:** **READY FOR `Core0-500M` `M3` PRETRAINING (`58/58` shards & `2,320/2,320` decoded-doc audit PASSED, `3/3` unit tests PASSED)**

---

## 1. Executive Summary & Deliverables

1. **Full Phase-1 `4.977B`-Token (`~5.0B`) Open `uint16` Foundation Corpus (`/srv/ai/core0_m3_shards/train/`):**
   - Built strictly on CPU in `5,563.15s` (`92.7 min`) across **`52` exact document-boundary-indexed shards** (`4,417,283` intact documents; every `.u16` paired with `.doc_offsets.u64` + SHA-256 `.meta.json`):
     - **Pillar 1 (`prose`, `29.67%`):** **`1,476,590,805` tokens** (`15` shards, `835,969` docs) — **100% real human prose & multilingual** (`EN/DE/ES/FR/JA/ZH/AR`, **`0.0%` synthetic AI prose**).
     - **Pillar 2 (`programming`, `25.12%`):** **`1,250,000,524` tokens** (`13` shards, `1,180,372` docs) — permissive OSS code across Python, C++, Rust, TypeScript, JavaScript, Go, C, Shell, SQL (`MIT/Apache-2.0/BSD/ISC/CC0/Unlicense/0BSD/Zlib/BSL-1.0` ONLY; `0` Verilog/VHDL).
     - **Pillar 3 (`stem`, `20.09%`):** **`1,000,000,586` tokens** (`11` shards, `648,834` docs) — ArXiv LaTeX, StackExchange Math/STEM, FineMath-4plus (`0` Bio/Med, `0` RTL/Verilog).
     - **Pillar 4 (`universal_core`, `25.12%`):** **`1,250,000,543` tokens** (`13` shards, `1,752,108` docs) — StackOverflow/SuperUser/Unix/General Q&A, disjoint Wikipedia, OER Commons, Ubuntu IRC, locally verified `Apache-2.0` Unified `<c> v2` traces, and structured `Core0 Bus ABI v1` (`<tool_call>`, `<kb_ref>`, `<frame>`, `<c> =>`) turns.
2. **4 Rotating Ephemeral Mini-Domain Pools (`/srv/ai/core0_m3_shards/ephemeral/`):**
   - **`200,009,502` train tokens** (`4 × 50.0M` tokens: `legal_finance`, `history`, `sql_data`, `game_rules`) + `2.25M` held-out eval tokens — disjoint from all Starter Pillars and `0.00%` `bio_med` / `hardware_rtl_verilog`.
3. **Immutable `dev_locked/` Validation Suite (`/srv/ai/core0_m3_shards/dev_locked/`):**
   - Full `1%` deterministic document-level validation streams (`SHA-256 mod 100 == 0`): **`57,731,206` tokens** across all 4 pillars (`val_prose 14.41M`, `val_programming 14.72M`, `val_stem 12.97M`, `val_universal_core 15.62M`).
   - Canonical immutable balanced validation set (`dev_balanced_2m.u16`): **`1,998,369` tokens** (`499,464` prose / `499,505` programming / `499,706` stem / `499,694` universal_core) + `pillar_ids.u8` + `doc_offsets.u64`.
   - Rare/entity evaluation mask (`rare_entity_mask.npy`): computed strictly from `train/` frequencies (`rare_cutoff = 84,929`, `46,158` rare vocab IDs, `14.38%` of balanced val tokens).
   - Immutable `<c>`-masked validation split (`dev_c_masked.u16` + `dev_c_masked.loss_mask.u8`): **`250,062` tokens** (`262` docs, `21,533` masked observation/prefix tokens = `8.61%`).
4. **Strictly Quarantined Stranger Eval Shards (`/srv/ai/core0_m3_shards/stranger_eval/`):**
   - `bio_med` (`common-pile/pubmed_filtered`): **`10,005,460`** `train_probe` + **`1,610,634`** `eval` tokens.
   - `hardware_rtl_verilog` (`bigcode/the-stack-smol-xl` permissive Verilog/SystemVerilog/VHDL): **`10,000,541`** `train_probe` + **`1,180,469`** `eval` tokens.
5. **Offline Cross-Document `df >= 3` (`Arm F3`) Static Bloom Filter (`/srv/ai/core0_m3_shards/arm_f3_crossdoc_bloom.bin`):**
   - Built strictly on CPU in **`216.33s` (`3.6 min`)** across all **`52` `train/` shards (`4,976,592,458` tokens, `4,417,283` distinct documents)** using exact `doc_offsets.u64` within-document deduplication (`<= 1` increment per doc) and frozen `code_safe_canonical_lut.bin`.
   - **Empirical FPR `0.0010%–0.0050%`** (`20×–100×` better than the `< 0.1%` gate!), **`100.000%` admitted recall**, **`1,152.00 MiB` (`1.125 GiB`)** total binary size, bit-exact `SplitMix64` parity with `engram_multihead.BloomAdmissionFilter` (including `to_2bit_packed_counters()`).
6. **Lean Disk Footprint:** **`10.96 GiB` (`11,771,190,772` bytes = `11G`)** total under `/srv/ai/core0_m3_shards/` (well under the `<= 20 GiB` ceiling); `/srv/ai` at `71%` (`1.1 TiB` free); all staging and temporary HF cache dirs deleted.

---

## 2. Pipeline Code & Frozen Cryptographic Provenance

All code lives under [core0_lab/m3_data/](.) (`Apache-2.0`):
- [build_m3_shards.py](build_m3_shards.py) — Resumable, multi-process, CPU-only shard builder (SPDX gate, P0-6 Stranger Quarantine, `SealedVaultFirewall`, deterministic `SHA-256 mod 100 == 0` doc split, intact-document `uint16` + `doc_offsets.u64` packer, `dev_locked` builder).
- [arm_f3_bloom_accel.cpp](arm_f3_bloom_accel.cpp) & [build_arm_f3_bloom.py](build_arm_f3_bloom.py) — Multi-threaded C++17 striped exact cross-document `df >= 3` counter & static Bloom builder + `ArmF3StaticBloom` Python loader (1-bit native & 2-bit `BloomAdmissionFilter` adapter).
- [verify_m3_artifacts.py](verify_m3_artifacts.py) — Independent post-build integrity, decoded-text firewall/quarantine, and Bloom FPR/parity auditor.
- [test_m3_pipeline.py](test_m3_pipeline.py) — Unit tests (`3/3` passing in `1.18s`).

### Pinned Upstream Tooling Fingerprints
| Artifact | SHA-256 |
| :--- | :--- |
| [core0_64k_tokenizer.json](../tokenizer_64k/core0_64k_tokenizer.json) | `1650bcd16d8ecf9c1705373b1e569c8c4d008b0ba06c3b8940175535fac1db6c` |
| [code_safe_canonical_lut.bin](../tokenizer_64k/code_safe_canonical_lut.bin) | `68535e258e28fb6f2824c737bddcc171e7ae8f67f0be23f8e4fe7103df02c3f8` |
| [sealed_vault_signatures.bin.zst](../tokenizer_64k/sealed_vault_signatures.bin.zst) | `b0ffb88904cfb1c342c266566a8ae817b8d368cfcbb54477984548bda6e34ece` |
| `/srv/ai/core0_m3_shards/arm_f3_crossdoc_bloom.bin` | `1830ea7e358faf2d8a53cfa17103d1a6da3aded02764983ad3b0291fc8bed257` |
| `/srv/ai/core0_m3_shards/dev_locked/dev_balanced_2m.u16` | `526e287d2ee4b505015e2e5d33cfd44ed5241fc775806fa93357ab08f8c50ba8` |
| `/srv/ai/core0_m3_shards/dev_locked/dev_c_masked.u16` | `99f109cc24f766d995e5154e68fe78e885687b7da06256094d9541bbed1b439c` |
| `/srv/ai/core0_m3_shards/dev_locked/rare_entity_mask.npy` | `74e496bbe1eae52ed7f87d92d7ed4399d661ab0e036d2e638cc9eb28a01b6df3` |

---

## 3. Per-Pillar, Ephemeral & Quarantined Stranger Corpus Breakdown

| Group / Domain | Train / Probe Tokens | Share / Target | Shards | Intact Docs | Val / Eval Tokens | SPDX Licenses (Per-Shard Preserved) | SPDX Rejected | Sealed-Vault Rejected | `bio_med` Quarantined | `rtl_verilog` Quarantined |
| :--- | ---: | :---: | :---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| **Train / `prose`** *(0% AI prose)* | `1,476,590,805` | `29.67%` (`30%`) | `15` | `835,969` | `14,413,482` | `Public-Domain`, `CC0-1.0`, `CC-BY-4.0`, `CC-BY-SA-4.0` | `937` | `2,740` | `108,930` | `1,083` |
| **Train / `programming`** | `1,250,000,524` | `25.12%` (`25%`) | `13` | `1,180,372` | `14,718,233` | `Permissive-OSS` (`MIT/Apache-2.0/BSD/ISC/CC0`) | `13,485` | `29,691` | `2,161` | `1,730` |
| **Train / `stem`** | `1,000,000,586` | `20.09%` (`20%`) | `11` | `648,834` | `12,974,579` | `Public-Domain`, `CC-BY-4.0`, `CC-BY-SA-3.0/4.0`, `ODC-By-1.0` | `0` | `84,818` | `5,450` | `1,285` |
| **Train / `universal_core`** | `1,250,000,543` | `25.12%` (`25%`) | `13` | `1,752,108` | `15,624,912` | `Apache-2.0`, `CC-BY-4.0`, `CC-BY-SA-3.0/4.0`, `CC0-1.0`, `Public-Domain` | `0` | `3,701` | `8,906` | `3,136` |
| **SUBTOTAL — Phase-1 `train/`** | **`4,976,592,458`** | **`100.00%`** | **`52`** | **`4,417,283`** | **`57,731,206`** | **`0` GPL/AGPL/LGPL/NC/ND** | **`14,422`** | **`120,950`** | **`125,447`** | **`7,234`** |
| Ephemeral / `legal_finance` | `50,001,005` | `50.0M` | `1` | `13,013` | `553,252` | `Public-Domain/CC0-1.0` | `0` | `320` | `277` | `6` |
| Ephemeral / `history` | `50,007,436` | `50.0M` | `1` | `4,876` | `630,468` | `Public-Domain`, `CC-BY-SA-3.0` | `0` | `70` | `270` | `6` |
| Ephemeral / `sql_data` | `50,000,844` | `50.0M` | `1` | `49,335` | `460,237` | `Permissive-OSS`, `CC-BY-SA-3.0/4.0` | `717` | `182` | `53` | `116` |
| Ephemeral / `game_rules` | `50,000,217` | `50.0M` | `1` | `141,086` | `606,072` | `CC-BY-3.0`, `CC-BY-SA-3.0/4.0` | `0` | `578` | `220` | `5` |
| **SUBTOTAL — `ephemeral/`** | **`200,009,502`** | **`200.0M`** | **`4`** | **`208,310`** | **`2,250,029`** | **`0` GPL/AGPL/LGPL/NC/ND** | **`717`** | **`1,150`** | **`820`** | **`133`** |
| Stranger / `bio_med` *(Quarantined)* | `10,005,460` | `10.0M` | `1` | `1,498` | `1,610,634` | `CC-BY-4.0/Public-Domain` | `0` | `12` | *(Target)* | `0` |
| Stranger / `hardware_rtl_verilog` *(Quarantined)* | `10,000,541` | `10.0M` | `1` | `3,673` | `1,180,469` | `Permissive-OSS` | `189` | `3` | `0` | *(Target)* |
| **GRAND TOTAL** | **`5,196,607,961`** | — | **`58`** | **`4,630,764`** | **`62,772,338`** | **100% Open Permissive SPDX** | **`15,328`** | **`122,115`** | **`126,267`** | **`7,367`** |

---

## 4. Offline Cross-Document `df >= 3` (`Arm F3`) Static Bloom Verification

Built across all `52` Phase-1 `train/` shards (`4,976,592,458` tokens, `4,417,283` distinct documents) with strict within-document deduplication (`<= 1` df increment per document, zero cross-document boundary n-grams) and `code_safe_canonical_lut.bin`:

| Order | Total `(doc, key)` Pairs | Unique Keys | Admitted `df >= 3` Keys (`%`) | Bloom Slots (`1`-bit Size, `×` Keys, `k`) | **1M-Key Build FPR** | **200K Independent Reload FPR** | Admitted Recall | Train / Val Admission (`P / Code / STEM / UC`) | Build Time |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **`bigram`** | `2,892,910,510` | `96,947,503` | `36,469,577` (`37.62%`) | `1,024M` (`128 MiB`, `29.4×`, `k=7`) | **`0.00270%`** | **`0.00100%`** | **`100.000%`** | `96.5%` / `96.7 / 95.5 / 98.2 / 97.9%` | `45.8s` |
| **`skip_bigram_1`** | `3,321,395,443` | `192,416,520` | `68,286,303` (`35.49%`) | `2,048M` (`256 MiB`, `31.4×`, `k=7`) | **`0.00100%`** | **`0.00150%`** | **`100.000%`** | `94.7%` / `92.6 / 93.3 / 96.9 / 96.1%` | `51.6s` |
| **`skip_bigram_2`** | `3,546,654,662` | `243,039,145` | `84,058,389` (`34.59%`) | `2,048M` (`256 MiB`, `25.6×`, `k=7`) | **`0.00500%`** | **`0.00450%`** | **`100.000%`** | `94.2%` / `90.5 / 92.7 / 96.3 / 95.5%` | `54.4s` |
| **`trigram`** | `3,616,026,030` | `819,454,476` | `136,546,852` (`16.66%`) | `4,096M` (`512 MiB`, `31.4×`, `k=7`) | **`0.00170%`** | **`0.00050%`** | **`100.000%`** | `74.3%` / `73.9 / 70.8 / 83.7 / 80.0%` | `63.3s` |
| **TOTAL** | **`13.38B`** | **`1.352B`** | **`325.36M`** | **`1,152.00 MiB` (`1.125 GiB`)** | **`<= 0.005%` (PASS `< 0.1%`)** | **`<= 0.0045%` (PASS `< 0.1%`)** | **`100.000%`** | Balanced across all 4 pillars | **`216.3s`** |

**Key Insight:** Filtering to exact cross-document `df >= 3` removes **`83.34%` of unique trigrams (`682.9M` hapax & `df=2` keys)** while preserving **`70.8%–83.7%` token-level held-out validation coverage** — directly matching the `Gate E1` 50M-token scale confirmation lock!

---

## 5. Independent Post-Build Verification Audit & Disk Hygiene

Executed [verify_m3_artifacts.py](verify_m3_artifacts.py) (receipt saved at `/srv/ai/core0_m3_shards/verification_audit.json`, elapsed `17.57s`):
- **All `58/58` Shards Verified:** Exact `uint16` byte alignment, strictly monotonic `doc_offsets.u64`, `doc_offsets[-1] == n_tokens`, and exact `TOK_BOS`/`TOK_EOS` document framing.
- **Decoded-Document Stratified Audit (`2,320` full documents decoded across all `52` `train/` shards, `4` `ephemeral/` shards, and `dev_balanced_2m.u16`):**
  - **Sealed-Vault Overlap Leaks:** **`0 / 2,320` (`0.000%`)**
  - **P0-6 `bio_med` Quarantine Leaks:** **`0 / 2,320` (`0.000%`)**
  - **P0-6 `hardware_rtl_verilog` Quarantine Leaks:** **`0 / 2,320` (`0.000%`)**
- **Quarantined Stranger Eval Verification (`200` eval docs):**
  - `stranger_eval/bio_med`: `0` Sealed-Vault leaks, `72.0%` strong biomedical regex signature.
  - `stranger_eval/hardware_rtl_verilog`: `0` Sealed-Vault leaks, `89.0%` strong RTL/Verilog/VHDL regex signature.
- **Bloom Query Parity:** `cpp_vs_numpy_query_parity == True` across all 4 orders on independent reload.
- **Unit Tests:** `pytest -v core0_lab/m3_data/test_m3_pipeline.py` → **`3 passed in 1.18s`**.

### Disk Breakdown & Mount Health
| Path | Size | Role |
| :--- | ---: | :--- |
| `/srv/ai/core0_m3_shards/train` | `9.4 GiB` | `52` Phase-1 foundation `uint16` shards (`4.977B` tok) + `doc_offsets.u64` |
| `/srv/ai/core0_m3_shards/arm_f3_crossdoc_bloom.bin` | `1.2 GiB` | Static 1-bit `Arm F3` offline cross-doc `df >= 3` Bloom (`4` orders) |
| `/srv/ai/core0_m3_shards/ephemeral` | `388 MiB` | `4` rotating ephemeral mini-domains (`200M` tok) + eval splits |
| `/srv/ai/core0_m3_shards/dev_locked` | `118 MiB` | Full `1%` val streams (`57.7M`), balanced `2.0M`, `rare_entity_mask.npy`, `<c>`-masked split |
| `/srv/ai/core0_m3_shards/stranger_eval` | `44 MiB` | Quarantined `bio_med` & `hardware_rtl_verilog` probe + eval shards |
| **TOTAL `/srv/ai/core0_m3_shards/`** | **`10.96 GiB` (`11G`)** | **Well under `<= 20 GiB` budget; `0` temp HF caches left on disk** |

```text
Filesystem      Size  Used Avail Use% Mounted on
/dev/nvme1n1p2  915G  638G  231G  74% /
tmpfs            93G  8.7G   84G  10% /tmp
/dev/nvme0n1p1  3.6T  2.6T  1.1T  71% /srv/ai
```
