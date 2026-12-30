# SPDX-License-Identifier: Apache-2.0
"""Core 0 Stage C3 M3 Open uint16 Pretraining Shard Builder (CPU-Only, Resumable).

Builds the Phase-1 open foundation pretraining corpus, rotating ephemeral
mini-domain pools, immutable dev_locked validation suite, and strictly
quarantined Stranger Eval shards under `/srv/ai/core0_m3_shards/`.

Hard Guarantees:
  1. CPU-ONLY (0 GPU touch): forces CUDA/HIP/ROCR_VISIBLE_DEVICES="" and never
     imports torch/CUDA/ROCm.
  2. 100% Open Permissive SPDX Provenance: strictly MIT/Apache-2.0/BSD/ISC/CC0/
     Unlicense/0BSD/Zlib/BSL-1.0 for code and Public-Domain/CC0/CC-BY/CC-BY-SA/
     ODC-By/Apache-2.0 for prose/STEM; 0 GPL/AGPL/LGPL/NC/ND/Proprietary.
  3. 0.0% Sealed-Vault Overlap: screens EVERY document through frozen
     `sealed_vault_firewall.py` (`sealed_vault_signatures.bin.zst`, 9 suites).
  4. Strict P0-6 Stranger-Domain Quarantine: 0.00% `bio_med` and 0.00%
     `hardware_rtl_verilog` tokens in all `train/`, `ephemeral/`, and
     non-stranger `dev_locked/` shards; held-out `bio_med` and
     `hardware_rtl_verilog` are isolated strictly under `stranger_eval/`.
  5. Exact Document Boundaries: every `.u16` shard is paired with an exact
     `.doc_offsets.u64` (`uint64[n_docs + 1]`) so offline cross-document
     `df >= 3` Bloom building NEVER crosses doc boundaries or double-counts
     within-document repeats.
  6. Deterministic Document-Level Split: `SHA-256(doc_utf8) mod 100 == 0` ->
     1% immutable validation stream, 99% training shards.
  7. Shard-by-Shard & Source-by-Source Resumability with atomic writes and
     immediate staging cleanup to keep disk footprint lean (<= 20 GiB).
"""

from __future__ import annotations

import os

# Enforce strict CPU-only execution and prevent thread oversubscription BEFORE imports.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import concurrent.futures
import gzip
import hashlib
import io
import json
import re
import resource
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq

_THIS_DIR = Path(__file__).resolve().parent
_CORE0_LAB_DIR = _THIS_DIR.parent
_REPO_ROOT = _CORE0_LAB_DIR.parent
_TOKENIZER_DIR = _CORE0_LAB_DIR / "tokenizer_64k"

for _p in (str(_REPO_ROOT), str(_TOKENIZER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sealed_vault_firewall import SealedVaultFirewall

# ---------------------------------------------------------------------------
# 1. Core0 Bus ABI v1 Exact Control Token IDs (uint16: 65,472 .. 65,535)
# ---------------------------------------------------------------------------

TOK_BOS = 65472
TOK_EOS = 65473
TOK_PAD = 65474
TOK_IM_START = 65475
TOK_IM_END = 65476
TOK_SYSTEM = 65477
TOK_USER = 65478
TOK_ASSISTANT = 65479
TOK_THINK_OPEN = 65480
TOK_THINK_CLOSE = 65481
TOK_C_OPEN = 65482
TOK_C_CLOSE = 65483
TOK_ARROW = 65484
TOK_KB_OPEN = 65485
TOK_KB_CLOSE = 65486
TOK_SYM_OPEN = 65487
TOK_SYM_CLOSE = 65488
TOK_OBS_OPEN = 65489
TOK_OBS_CLOSE = 65490
TOK_FRAME_OPEN = 65491
TOK_FRAME_CLOSE = 65492
TOK_RET_OPEN = 65493
TOK_RET_CLOSE = 65494
TOK_ABORT = 65495
TOK_PTR_OPEN = 65496
TOK_PTR_CLOSE = 65497
TOK_KB_REF_OPEN = 65498
TOK_KB_REF_CLOSE = 65499
TOK_TOOL_CALL_OPEN = 65500
TOK_TOOL_CALL_CLOSE = 65501
TOK_TOOL_RESP_OPEN = 65502
TOK_TOOL_RESP_CLOSE = 65503

DEFAULT_TOKENIZER_PATH = _TOKENIZER_DIR / "core0_64k_tokenizer.json"
DEFAULT_VAULT_SIG_PATH = _TOKENIZER_DIR / "sealed_vault_signatures.bin.zst"
DEFAULT_OUT_DIR = Path("/srv/ai/core0_m3_shards")

# ---------------------------------------------------------------------------
# 2. Strict SPDX License Gates (0 GPL/AGPL/LGPL/NC/ND/Proprietary)
# ---------------------------------------------------------------------------

PERMISSIVE_CODE_LICENSES = frozenset(
    {
        "mit",
        "mit-0",
        "apache-2.0",
        "bsd-3-clause",
        "bsd-2-clause",
        "bsd-3-clause-clear",
        "bsd-1-clause",
        "isc",
        "unlicense",
        "cc0-1.0",
        "0bsd",
        "zlib",
        "bsl-1.0",
        "wtfpL".lower(),
    }
)

DISALLOWED_LICENSE_SUBSTRINGS = (
    "gpl",
    "agpl",
    "lgpl",
    "by-nc",
    "noncommercial",
    "non-commercial",
    "by-nd",
    "noderivs",
    "no-deriv",
    "all rights reserved",
    "proprietary",
    "cc-nc",
    "cc-nd",
    "gfdl",
    "sspl",
    "bsl-1.1",
    "elastic-2.0",
)

ALLOWED_PROSE_LICENSE_SUBSTRINGS = (
    "public domain",
    "public-domain",
    "cc0",
    "cc-by",
    "ccby",
    "creativecommons.org/licenses/by/",
    "creativecommons.org/licenses/by-sa/",
    "creativecommons.org/publicdomain",
    "creative commons - attribution",
    "attribution",
    "apache-2.0",
    "mit",
    "bsd",
    "odc-by",
)


def is_clean_prose_license(lic: Any) -> bool:
    """Verify prose/STEM license is strictly permissive open (0 GPL/NC/ND)."""
    if not lic or not isinstance(lic, str):
        return False
    low = lic.lower().strip()
    if any(bad in low for bad in DISALLOWED_LICENSE_SUBSTRINGS):
        return False
    return any(ok in low for ok in ALLOWED_PROSE_LICENSE_SUBSTRINGS)


def is_permissive_code_license(licenses: Any) -> bool:
    """Verify code license list has >= 1 permissive SPDX license and 0 GPL/NC/ND."""
    if not licenses:
        return False
    if isinstance(licenses, str):
        licenses = [licenses]
    if not isinstance(licenses, list):
        return False
    normed = [str(x).lower().strip() for x in licenses if x]
    if not normed:
        return False
    if any(any(bad in x for bad in DISALLOWED_LICENSE_SUBSTRINGS) for x in normed):
        return False
    return any(x in PERMISSIVE_CODE_LICENSES for x in normed)


# ---------------------------------------------------------------------------
# 3. Strict P0-6 Stranger-Domain Quarantine (0.00% bio_med & rtl_verilog)
# ---------------------------------------------------------------------------

STRANGER_RTL_RE = re.compile(
    r"(?:"
    r"\bendmodule\b"
    r"|\bmodule\s+[A-Za-z_]\w*\s*(?:#\s*\(|\()"
    r"|always\s*@\s*\(\s*(?:posedge|negedge|\*)"
    r"|always_ff\s*@"
    r"|\balways_comb\b"
    r"|\bwire\s*\[\s*\d+\s*:\s*\d+\s*\]"
    r"|\breg\s*\[\s*\d+\s*:\s*\d+\s*\]"
    r"|\blogic\s*\[\s*\d+\s*:\s*\d+\s*\]"
    r"|\bverilog\b"
    r"|\bsystemverilog\b"
    r"|\bvhdl\b"
    r"|\bstd_logic(?:_vector)?\b"
    r"|\bentity\s+[A-Za-z_]\w*\s+is\b"
    r"|\barchitecture\s+[A-Za-z_]\w*\s+of\b"
    r"|\biverilog\b|\bverilator\b|\bvivado\b|\bquartus\b|\bsynopsys\b"
    r"|\bfpga\b.{0,80}\brtl\b|\brtl\b.{0,80}\bfpga\b"
    r")",
    re.IGNORECASE,
)

STRANGER_BIOMED_RE = re.compile(
    r"(?:"
    r"\bPMID\s*:|\bPMC\d{5,}\b|\bclinicaltrials\.gov\b|\bpubmed\b|\bmedline\b"
    r"|randomized\s+controlled\s+trial|\bplacebo-controlled\b|\bdouble-blind\b"
    r"|\bpatients?\s+(?:were|with|undergoing|diagnosed|treated|enrolled|recruited)\b"
    r"|\bclinical\s+trial\b|\bclinical\s+study\b|\bcohort\s+study\b"
    r"|\bcarcinoma\b|\bmelanoma\b|\bleukemia\b|\blymphoma\b|\bsarcoma\b|\bmetastat(?:ic|sis)\b"
    r"|\bpathogenesis\b|\bhistopatholog|\bimmunohistochem|\bpharmacokinet|\bpharmacodynam"
    r"|\bmyocardial\s+infarction\b|\bchemotherapy\b|\bradiotherapy\b|\bimmunotherapy\b"
    r"|\bhepatocellular\b|\bcardiomyopathy\b|\bhypertension\b|\bdiabetes\s+mellitus\b"
    r"|\bcytokine\b|\binterleukin\b|\bapoptosis\b|\bribosom|\bmitochondri|\bendoplasmic\s+reticulum\b"
    r"|\btranscription\s+factor\b|\bgenomic\s+sequencing\b|\brna-seq\b|\bcrispr\b|\ballele\b|\bchromosome\b"
    r"|\bintravenous\b|\bsubcutaneous\b|\bmg/kg\b|\bdiagnosis\s+of\b|\bbiopsy\b|\bpathology\b"
    r"|\bmedical\s+school\b|\bhospitalized\b|\bclinical\s+outcomes?\b|\bepidemiolog|\bvirology\b|\bimmunology\b"
    r"|\bq-bio\b"
    r")",
    re.IGNORECASE,
)

BIOMED_META_FIELDS = frozenset(
    {
        "medicine",
        "biology",
        "biochemistry",
        "genetics",
        "neuroscience",
        "pharmacology",
        "nursing",
        "veterinary",
        "immunology",
        "microbiology",
        "dentistry",
        "public health",
        "agricultural and food sciences",
    }
)

BIOMED_SE_SITE_SUBSTRINGS = (
    "biology",
    "medicalsciences",
    "health",
    "bioinformatics",
    "biochemistry",
    "dentistry",
    "veterinary",
    "nursing",
    "fitness",
    "nutrition",
    "psychology",
    "cogsci",
)

RTL_CODE_LANGUAGES = frozenset(
    {"verilog", "systemverilog", "vhdl", "bluespec", "chisel", "hdl"}
)
RTL_CODE_EXTENSIONS = frozenset({".v", ".sv", ".svh", ".vh", ".vhd", ".vhdl"})

SQL_FILTER_RE = re.compile(
    r"(?:\bSELECT\b.{0,80}\bFROM\b|\bCREATE\s+TABLE\b|\bALTER\s+TABLE\b|\bINNER\s+JOIN\b|\bLEFT\s+JOIN\b|\bGROUP\s+BY\b|\bPostgreSQL\b|\bMySQL\b|\bSQLite\b|\bPL/pgSQL\b)",
    re.IGNORECASE,
)


def check_quarantine(text: str, meta: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """Return quarantine reason ('bio_med' or 'hardware_rtl_verilog') or None if clean."""
    if meta:
        # peS2o fields of study
        for k in ("s2fieldsofstudy", "extfieldsofstudy"):
            vals = meta.get(k)
            if isinstance(vals, list):
                for v in vals:
                    if str(v).lower().strip() in BIOMED_META_FIELDS:
                        return "bio_med"
        # StackExchange site
        site = str(meta.get("site", "")).lower()
        if site and any(sub in site for sub in BIOMED_SE_SITE_SUBSTRINGS):
            return "bio_med"
        # URL checks (libretexts bio/med, pubmed, arxiv q-bio)
        url = str(meta.get("url", "")).lower()
        if url and any(
            sub in url
            for sub in (
                "bio.libretexts.org",
                "med.libretexts.org",
                "ncbi.nlm.nih.gov",
                "pubmed",
                "q-bio",
            )
        ):
            return "bio_med"
        # Code language / extension checks
        lang = str(meta.get("language", "")).lower().strip()
        if lang in RTL_CODE_LANGUAGES:
            return "hardware_rtl_verilog"
        ext = str(meta.get("extension", "")).lower().strip()
        if ext and not ext.startswith("."):
            ext = "." + ext
        if ext in RTL_CODE_EXTENSIONS:
            return "hardware_rtl_verilog"
        fpath = str(meta.get("path", "")).lower()
        if fpath and (
            any(fpath.endswith(e) for e in RTL_CODE_EXTENSIONS)
            or "/verilog/" in fpath
            or "/vhdl/" in fpath
            or "/rtl/" in fpath
        ):
            return "hardware_rtl_verilog"

    if STRANGER_RTL_RE.search(text):
        return "hardware_rtl_verilog"
    if STRANGER_BIOMED_RE.search(text):
        return "bio_med"
    return None


# ---------------------------------------------------------------------------
# 4. Pinned Source Specifications for Phase-1 (5.0B) + Ephemeral + Stranger
# ---------------------------------------------------------------------------

# Target token budgets for full 5.0B Phase-1 (can be scaled via --scale or --target-tokens-b)
PILLAR_TRAIN_TARGETS_5B: Dict[str, int] = {
    "prose": 1_500_000_000,          # 30.0%
    "programming": 1_250_000_000,    # 25.0%
    "stem": 1_000_000_000,           # 20.0%
    "universal_core": 1_250_000_000, # 25.0%
}

EPHEMERAL_TRAIN_TARGETS: Dict[str, int] = {
    "legal_finance": 50_000_000,
    "history": 50_000_000,
    "sql_data": 50_000_000,
    "game_rules": 50_000_000,
}

STRANGER_TARGETS: Dict[str, Tuple[int, int]] = {
    # (train_probe_tokens, eval_tokens)
    "bio_med": (10_000_000, 1_500_000),
    "hardware_rtl_verilog": (10_000_000, 1_000_000),
}


@dataclass
class SourceTask:
    task_id: str
    group: str          # "train" | "ephemeral" | "stranger_eval"
    domain: str         # pillar / mini-domain / stranger name
    kind: str           # "jsonl_gz" | "jsonl_gz_pes2o" | "stackv2_gz" | "stack_jsonl" | "wiki_parquet" | "finemath_parquet" | "local_c2_traces"
    repo_id: str
    revision: str
    remote_file: str
    spdx_license: str
    target_train_tokens: int
    max_doc_bytes: int = 65_536
    hash_mod: Optional[Tuple[int, int]] = None  # (mod, rem) for disjoint partitioning
    sql_only: bool = False
    wrap_bus_rate: float = 0.0  # fraction of docs wrapped in Core0 Bus ABI v1 control turns
    is_stranger: bool = False


def build_source_tasks(scale: float = 1.0) -> List[SourceTask]:
    """Construct exact pinned, non-overlapping source tasks for Phase-1 + Ephemeral + Stranger."""
    def sc(toks: int) -> int:
        return max(500_000, int(round(toks * scale)))

    tasks: List[SourceTask] = []

    # =========================================================================
    # PILLAR 1: PROSE (30% = 1.50B train tokens; 0.0% synthetic AI prose!)
    # =========================================================================
    for idx in range(4):
        tasks.append(SourceTask(
            task_id=f"prose_gutenberg_{idx:04d}",
            group="train", domain="prose", kind="jsonl_gz",
            repo_id="common-pile/project_gutenberg_filtered",
            revision="3cdf6879c807f4e4e063f2ceb23bc268d8c29ab7",
            remote_file=f"project_gutenberg-dolma-{idx:04d}.json.gz",
            spdx_license="Public-Domain",
            target_train_tokens=sc(125_000_000),
        ))
    tasks.append(SourceTask(
        task_id="prose_libretexts_0000",
        group="train", domain="prose", kind="jsonl_gz",
        repo_id="common-pile/libretexts_filtered",
        revision="70388bca52b4a93515e14b1d56618fd7944988fd",
        remote_file="libretexts-0000.json.gz",
        spdx_license="CC-BY-4.0/CC-BY-SA-4.0",
        target_train_tokens=sc(80_000_000),
    ))
    for idx in range(4):
        tasks.append(SourceTask(
            task_id=f"prose_pes2o_{idx:04d}",
            group="train", domain="prose", kind="jsonl_gz_pes2o",
            repo_id="common-pile/peS2o",
            revision="2caeba1585aaafa3c965410d80af85b09ed11cd9",
            remote_file=f"v0/documents/peS2o-{idx:04d}.json.gz",
            spdx_license="CC-BY-4.0/CC0-1.0",
            target_train_tokens=sc(75_000_000),
        ))
    # English Wikipedia (files 00000..00006; strictly disjoint from Pillar 4's 00020..00024!)
    for idx in range(7):
        tasks.append(SourceTask(
            task_id=f"prose_wiki_en_{idx:05d}",
            group="train", domain="prose", kind="wiki_parquet",
            repo_id="wikimedia/wikipedia",
            revision="b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
            remote_file=f"20231101.en/train-{idx:05d}-of-00041.parquet",
            spdx_license="CC-BY-SA-4.0",
            target_train_tokens=sc(70_000_000),
        ))
    # Multilingual Wikipedia (DE, ES, FR, JA, ZH, AR — 100% real human prose!)
    wiki_multi = [
        ("de", 20, [0, 1], 60_000_000),
        ("es", 13, [0, 1], 45_000_000),
        ("fr", 17, [0, 1], 45_000_000),
        ("ja", 15, [0, 1], 38_000_000),
        ("zh", 6, [0], 45_000_000),
        ("ar", 7, [0], 45_000_000),
    ]
    for lang, total_n, idxs, per_tok in wiki_multi:
        for idx in idxs:
            tasks.append(SourceTask(
                task_id=f"prose_wiki_{lang}_{idx:05d}",
                group="train", domain="prose", kind="wiki_parquet",
                repo_id="wikimedia/wikipedia",
                revision="b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
                remote_file=f"20231101.{lang}/train-{idx:05d}-of-{total_n:05d}.parquet",
                spdx_license="CC-BY-SA-4.0",
                target_train_tokens=sc(per_tok),
            ))

    # =========================================================================
    # PILLAR 2: PROGRAMMING (25% = 1.25B train tokens; Permissive OSS ONLY!)
    # =========================================================================
    stackv2_slices = [
        ("python", 73, 200_000_000),
        ("python", 74, 200_000_000),
        ("cpp", 20, 135_000_000),
        ("cpp", 21, 135_000_000),
        ("rust", 86, 150_000_000),
        ("typescript", 91, 90_000_000),
        ("typescript", 92, 90_000_000),
        ("javascript", 50, 120_000_000),
        ("go", 34, 115_000_000),
        ("c", 18, 100_000_000),
        ("shell", 87, 70_000_000),
    ]
    for lang, idx, per_tok in stackv2_slices:
        tasks.append(SourceTask(
            task_id=f"prog_stackv2_{lang}_{idx:04d}",
            group="train", domain="programming", kind="stackv2_gz",
            repo_id="common-pile/stackv2_edu_filtered",
            revision="c354dbe88469a1153e97c6a63ac50591849654de",
            remote_file=f"stack-edu-{idx:04d}.json.gz",
            spdx_license="Permissive-OSS (MIT/Apache-2.0/BSD/ISC/CC0)",
            target_train_tokens=sc(per_tok),
        ))
    # Plus SQL (even hash_mod partition — odd goes to ephemeral/sql_data!) & extra Rust
    tasks.append(SourceTask(
        task_id="prog_smol_sql_even",
        group="train", domain="programming", kind="stack_jsonl",
        repo_id="bigcode/the-stack-smol-xl",
        revision="e782ebf35c7e4cafccb08ca680b0a76706533067",
        remote_file="data/sql/data.json",
        spdx_license="Permissive-OSS (MIT/Apache-2.0/BSD/ISC/CC0)",
        target_train_tokens=sc(40_000_000),
        hash_mod=(2, 0),
    ))
    tasks.append(SourceTask(
        task_id="prog_smol_rust",
        group="train", domain="programming", kind="stack_jsonl",
        repo_id="bigcode/the-stack-smol-xl",
        revision="e782ebf35c7e4cafccb08ca680b0a76706533067",
        remote_file="data/rust/data.json",
        spdx_license="Permissive-OSS (MIT/Apache-2.0/BSD/ISC/CC0)",
        target_train_tokens=sc(40_000_000),
    ))

    # =========================================================================
    # PILLAR 3: STEM (20% = 1.00B train tokens; 0 Bio/Med, 0 RTL/Verilog!)
    # =========================================================================
    for idx in range(4):
        tasks.append(SourceTask(
            task_id=f"stem_arxiv_{idx:04d}",
            group="train", domain="stem", kind="jsonl_gz",
            repo_id="common-pile/arxiv_papers_filtered",
            revision="033cf7f53f9b348deec868c1a5a48484f3ee9e52",
            remote_file=f"arxiv-papers-{idx:04d}.json.gz",
            spdx_license="Public-Domain/CC-BY-4.0/CC-BY-SA-4.0",
            target_train_tokens=sc(120_000_000),
        ))
    # StackExchange STEM shards 0005..0006 (math.stackexchange + STEM; disjoint from Pillar 4!)
    for idx in (5, 6):
        tasks.append(SourceTask(
            task_id=f"stem_stackexchange_{idx:04d}",
            group="train", domain="stem", kind="jsonl_gz",
            repo_id="common-pile/stackexchange_filtered",
            revision="c0ac7373830c688a43fc12d1988c4b19ccd884ab",
            remote_file=f"stackexchange-dolma-{idx:04d}.json.gz",
            spdx_license="CC-BY-SA-3.0/CC-BY-SA-4.0",
            target_train_tokens=sc(145_000_000),
        ))
    # HuggingFaceTB/finemath (finemath-4plus, ODC-By-1.0)
    for idx in range(8):
        tasks.append(SourceTask(
            task_id=f"stem_finemath4p_{idx:05d}",
            group="train", domain="stem", kind="finemath_parquet",
            repo_id="HuggingFaceTB/finemath",
            revision="e92b25a616738fe95dc186b64dfb19f9c8525594",
            remote_file=f"finemath-4plus/train-{idx:05d}-of-00064.parquet",
            spdx_license="ODC-By-1.0",
            target_train_tokens=sc(65_000_000),
        ))

    # =========================================================================
    # PILLAR 4: UNIVERSAL CORE (25% = 1.25B train tokens; Q&A + Bus ABI v1 + <c> v2)
    # =========================================================================
    # StackOverflow + SuperUser + Unix + General SE (disjoint from Pillar 3 & Ephemeral!)
    uc_se_slices = [
        (11, 165_000_000, 0.20),
        (12, 165_000_000, 0.20),
        (13, 165_000_000, 0.15),
        (14, 165_000_000, 0.15),
        (42, 130_000_000, 0.20),
        (43, 130_000_000, 0.20),
        (1, 80_000_000, 0.15),
        (2, 80_000_000, 0.15),
    ]
    for idx, per_tok, wrap_r in uc_se_slices:
        tasks.append(SourceTask(
            task_id=f"uc_stackexchange_{idx:04d}",
            group="train", domain="universal_core", kind="jsonl_gz",
            repo_id="common-pile/stackexchange_filtered",
            revision="c0ac7373830c688a43fc12d1988c4b19ccd884ab",
            remote_file=f"stackexchange-dolma-{idx:04d}.json.gz",
            spdx_license="CC-BY-SA-3.0/CC-BY-SA-4.0",
            target_train_tokens=sc(per_tok),
            wrap_bus_rate=wrap_r,
        ))
    # Disjoint EN Wikipedia (files 00020..00024) with 25% <kb_ref>/<tool_call>/<frame> grounding
    for idx in range(20, 25):
        tasks.append(SourceTask(
            task_id=f"uc_wiki_en_{idx:05d}",
            group="train", domain="universal_core", kind="wiki_parquet",
            repo_id="wikimedia/wikipedia",
            revision="b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
            remote_file=f"20231101.en/train-{idx:05d}-of-00041.parquet",
            spdx_license="CC-BY-SA-4.0",
            target_train_tokens=sc(75_000_000),
            wrap_bus_rate=0.25,
        ))
    tasks.append(SourceTask(
        task_id="uc_oercommons_0000",
        group="train", domain="universal_core", kind="jsonl_gz",
        repo_id="common-pile/oercommons_filtered",
        revision="506b6159dadcbc0dc67611cea024eedb04232fb2",
        remote_file="oercommons-0000.json.gz",
        spdx_license="CC-BY-4.0/CC-BY-SA-4.0/CC0-1.0",
        target_train_tokens=sc(20_000_000),
        wrap_bus_rate=0.25,
    ))
    tasks.append(SourceTask(
        task_id="uc_ubuntu_irc_0000",
        group="train", domain="universal_core", kind="jsonl_gz",
        repo_id="common-pile/ubuntu_irc_filtered",
        revision="84f88c986584f11d672befab542fa4d5123f3e8f",
        remote_file="ubuntu-chat-dolma-0000.json.gz",
        spdx_license="CC-BY-SA-4.0/Public-Domain",
        target_train_tokens=sc(100_000_000),
        wrap_bus_rate=0.10,
    ))
    # Local Apache-2.0 verified Unified <c> v2 traces
    tasks.append(SourceTask(
        task_id="uc_local_unified_c_v2",
        group="train", domain="universal_core", kind="local_c2_traces",
        repo_id="local/core0_lab",
        revision="workspace-head",
        remote_file="core0_lab/{unified_c_tasting_v2,coproc_c_tasting_v2,trace_bakeoff}",
        spdx_license="Apache-2.0",
        target_train_tokens=5_000_000,
    ))

    # =========================================================================
    # EPHEMERAL MINI-DOMAIN POOLS (4 domains x 50M tokens; 0% Starter / 0% Stranger)
    # =========================================================================
    tasks.append(SourceTask(
        task_id="eph_legal_caselaw_0000",
        group="ephemeral", domain="legal_finance", kind="jsonl_gz",
        repo_id="common-pile/caselaw_access_project_filtered",
        revision="50e1961a5ed8fdddcee64c9e66e1338de8953b63",
        remote_file="CAP-Dolma-0000.json.gz",
        spdx_license="Public-Domain/CC0-1.0",
        target_train_tokens=sc(55_000_000),
    ))
    tasks.append(SourceTask(
        task_id="eph_history_pdr_0000",
        group="ephemeral", domain="history", kind="jsonl_gz",
        repo_id="common-pile/public_domain_review_filtered",
        revision="efc7f21259d069a27d6ca3655f74fda969f82b01",
        remote_file="public-domain-review-0000.json.gz",
        spdx_license="CC-BY-SA-3.0/Public-Domain",
        target_train_tokens=sc(5_000_000),
    ))
    tasks.append(SourceTask(
        task_id="eph_history_pre1929_0000",
        group="ephemeral", domain="history", kind="jsonl_gz",
        repo_id="common-pile/pre_1929_books_filtered",
        revision="23f9d96dbb1db3324bbc9fbfe1f8299cc799c4d1",
        remote_file="public_library_1929_dolma-0000.json.gz",
        spdx_license="Public-Domain",
        target_train_tokens=sc(55_000_000),
    ))
    tasks.append(SourceTask(
        task_id="eph_sql_smol_odd",
        group="ephemeral", domain="sql_data", kind="stack_jsonl",
        repo_id="bigcode/the-stack-smol-xl",
        revision="e782ebf35c7e4cafccb08ca680b0a76706533067",
        remote_file="data/sql/data.json",
        spdx_license="Permissive-OSS (MIT/Apache-2.0/BSD/ISC/CC0)",
        target_train_tokens=sc(25_000_000),
        hash_mod=(2, 1),
    ))
    tasks.append(SourceTask(
        task_id="eph_sql_se_0016",
        group="ephemeral", domain="sql_data", kind="jsonl_gz",
        repo_id="common-pile/stackexchange_filtered",
        revision="c0ac7373830c688a43fc12d1988c4b19ccd884ab",
        remote_file="stackexchange-dolma-0016.json.gz",
        spdx_license="CC-BY-SA-3.0/CC-BY-SA-4.0",
        target_train_tokens=sc(45_000_000),
        sql_only=True,
    ))
    tasks.append(SourceTask(
        task_id="eph_game_foodista_0000",
        group="ephemeral", domain="game_rules", kind="jsonl_gz",
        repo_id="common-pile/foodista_filtered",
        revision="bf2c7aaa2d32be1e7d4d4779a6017407236831de",
        remote_file="foodista-dolma-0000.json.gz",
        spdx_license="CC-BY-3.0",
        target_train_tokens=sc(20_000_000),
    ))
    tasks.append(SourceTask(
        task_id="eph_game_wikiteam_0000",
        group="ephemeral", domain="game_rules", kind="jsonl_gz",
        repo_id="common-pile/wikiteam_filtered",
        revision="f4ed055b57763a8f12238824140914b9eb098cab",
        remote_file="wikiteam-0000.json.gz",
        spdx_license="CC-BY-SA-3.0/CC-BY-SA-4.0",
        target_train_tokens=sc(45_000_000),
    ))

    # =========================================================================
    # QUARANTINED STRANGER EVAL SHARDS (0.00% in train/ or ephemeral/!)
    # =========================================================================
    tasks.append(SourceTask(
        task_id="stranger_bio_med_pubmed_0000",
        group="stranger_eval", domain="bio_med", kind="jsonl_gz",
        repo_id="common-pile/pubmed_filtered",
        revision="c156f0569a92d8f2edc33cebe1f72f7d3e1cae84",
        remote_file="licensed_pubmed-0000.json.gz",
        spdx_license="CC-BY-4.0/Public-Domain",
        target_train_tokens=12_000_000,
        is_stranger=True,
    ))
    for rtl_lang, per_tok in (("verilog", 4_500_000), ("systemverilog", 5_500_000), ("vhdl", 3_500_000)):
        tasks.append(SourceTask(
            task_id=f"stranger_rtl_{rtl_lang}",
            group="stranger_eval", domain="hardware_rtl_verilog", kind="stack_jsonl",
            repo_id="bigcode/the-stack-smol-xl",
            revision="e782ebf35c7e4cafccb08ca680b0a76706533067",
            remote_file=f"data/{rtl_lang}/data.json",
            spdx_license="Permissive-OSS (MIT/Apache-2.0/BSD/ISC/CC0)",
            target_train_tokens=per_tok,
            is_stranger=True,
        ))

    return tasks


# ---------------------------------------------------------------------------
# 5. Remote Document Streaming & Local Apache-2.0 Unified <c> v2 Loader
# ---------------------------------------------------------------------------


def _iter_local_c2_traces() -> Iterator[Tuple[str, bool, Dict[str, Any]]]:
    """Yield verified local Apache-2.0 Unified <c> v2 traces formatted in Core0 Bus ABI v1."""
    # Map prompt_id -> prompt text from prompts JSONs
    prompt_map: Dict[str, str] = {}
    for pjson in (
        _CORE0_LAB_DIR / "unified_c_tasting_v2" / "prompts_10.json",
        _CORE0_LAB_DIR / "trace_bakeoff" / "prompts_12.json",
    ):
        if pjson.is_file():
            try:
                data = json.loads(pjson.read_text(encoding="utf-8"))
                items = data if isinstance(data, list) else data.get("prompts", [])
                for it in items:
                    if isinstance(it, dict):
                        pid = str(it.get("prompt_id") or it.get("id") or "")
                        ptxt = str(it.get("prompt") or it.get("user_prompt") or it.get("question") or "")
                        if pid and ptxt:
                            prompt_map[pid] = ptxt
            except Exception:
                pass

    trace_files = (
        _CORE0_LAB_DIR / "unified_c_tasting_v2" / "stage2_v2_edits.jsonl",
        _CORE0_LAB_DIR / "coproc_c_tasting_v2" / "stage2_coproc_v2_edits.jsonl",
        _CORE0_LAB_DIR / "trace_bakeoff" / "stage2_edits.jsonl",
    )
    for tf in trace_files:
        if not tf.is_file():
            continue
        with open(tf, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not row.get("parse_ok", True):
                    continue
                pid = str(row.get("prompt_id", ""))
                think = str(row.get("edited_think") or "").strip()
                ans = str(row.get("edited_answer") or "").strip()
                if not think or not ans:
                    continue
                prompt_txt = prompt_map.get(pid, f"Solve task {pid} cleanly with verification.")
                doc = (
                    "<|im_start|><|system|>You are Core 0, a concise neuro-symbolic assistant.<|im_end|>"
                    f"<|im_start|><|user|>{prompt_txt}<|im_end|>"
                    f"<|im_start|><|assistant|><think>{think}</think>\n{ans}<|im_end|>"
                )
                yield doc, True, {"source": tf.parent.name, "prompt_id": pid, "license": "Apache-2.0"}


def iter_task_documents(task: SourceTask, fs) -> Iterator[Tuple[str, bool, Dict[str, Any]]]:
    """Stream `(text, license_ok, metadata)` from a pinned HuggingFace or local source."""
    if task.kind == "local_c2_traces":
        yield from _iter_local_c2_traces()
        return

    path = f"datasets/{task.repo_id}@{task.revision}/{task.remote_file}"

    if task.kind in ("jsonl_gz", "jsonl_gz_pes2o", "stackv2_gz"):
        with fs.open(path, "rb") as raw_f:
            with gzip.GzipFile(fileobj=raw_f) as gz:
                for raw_line in gz:
                    if not raw_line:
                        continue
                    try:
                        obj = json.loads(raw_line.decode("utf-8"))
                    except Exception:
                        continue
                    text = obj.get("text") or ""
                    meta = obj.get("metadata") or {}
                    if not isinstance(meta, dict):
                        meta = {}
                    if task.kind == "jsonl_gz_pes2o":
                        lic = str(meta.get("oa_license", ""))
                        lic_ok = is_clean_prose_license(lic)
                    elif task.kind == "stackv2_gz":
                        lic_list = meta.get("detected_licenses")
                        if not lic_list and meta.get("license"):
                            lic_list = [meta.get("license")]
                        lic_ok = is_permissive_code_license(lic_list)
                    else:
                        lic = meta.get("license")
                        if lic is None or str(lic).strip() == "":
                            # Repo-level verified license (e.g. Gutenberg Public Domain, Foodista CC-BY-3.0)
                            lic_ok = is_clean_prose_license(task.spdx_license)
                        else:
                            lic_ok = is_clean_prose_license(str(lic))
                    yield text, lic_ok, meta

    elif task.kind == "stack_jsonl":
        with fs.open(path, "rb") as raw_f:
            for raw_line in raw_f:
                if not raw_line:
                    continue
                try:
                    obj = json.loads(raw_line.decode("utf-8"))
                except Exception:
                    continue
                text = obj.get("content") or obj.get("text") or ""
                lics = obj.get("max_stars_repo_licenses") or obj.get("licenses")
                lic_ok = is_permissive_code_license(lics)
                meta = {
                    "language": obj.get("lang", ""),
                    "path": obj.get("max_stars_repo_path", ""),
                    "extension": obj.get("ext", ""),
                }
                yield text, lic_ok, meta

    elif task.kind in ("wiki_parquet", "finemath_parquet"):
        with fs.open(path, "rb") as raw_f:
            pf = pq.ParquetFile(raw_f)
            avail = set(pf.schema.names)
            cols = [c for c in ("title", "text", "url") if c in avail]
            for batch in pf.iter_batches(batch_size=512, columns=cols):
                bdict = batch.to_pydict()
                texts = bdict.get("text", [])
                titles = bdict.get("title")
                urls = bdict.get("url")
                for i, txt in enumerate(texts):
                    if not txt:
                        continue
                    if titles is not None and titles[i]:
                        full_txt = f"{titles[i]}\n\n{txt}"
                    else:
                        full_txt = txt
                    meta = {"url": urls[i]} if (urls is not None and urls[i]) else {}
                    yield full_txt, True, meta
    else:
        raise ValueError(f"Unknown task.kind: {task.kind}")


# ---------------------------------------------------------------------------
# 6. Core0 Bus ABI v1 Structural Wrapping for Universal Core & <c>-Masked Eval
# ---------------------------------------------------------------------------


def _wrap_bus_turn(ids: List[int], doc_idx: int, tokenizer) -> List[int]:
    """Wrap a universal_core document in authentic Core0 Bus ABI v1 control tokens."""
    if len(ids) < 64:
        return [TOK_BOS] + ids + [TOK_EOS]

    q_len = min(56, max(16, len(ids) // 5))
    mid_len = min(56, max(16, len(ids) // 5))
    q_part = ids[:q_len]
    obs_part = ids[q_len : q_len + mid_len]
    ans_part = ids[q_len + mid_len :]

    sys_toks = tokenizer.encode("You are Core 0, a concise assistant with tool, frame, and <c> access.").ids
    tool_arg = tokenizer.encode('{"tool":"kb_lookup","query":"').ids
    tool_end = tokenizer.encode('"}').ids
    frame_hdr = tokenizer.encode("frame_v1: ").ids
    calc_expr = tokenizer.encode(f"{len(q_part)}+{len(obs_part)}").ids
    calc_res = tokenizer.encode(str(len(q_part) + len(obs_part))).ids

    mode = doc_idx % 3
    if mode == 0:
        return (
            [TOK_BOS, TOK_IM_START, TOK_SYSTEM]
            + sys_toks
            + [TOK_IM_END, TOK_IM_START, TOK_USER]
            + q_part
            + [TOK_IM_END, TOK_IM_START, TOK_ASSISTANT, TOK_THINK_OPEN]
            + q_part[:12]
            + [TOK_THINK_CLOSE, TOK_TOOL_CALL_OPEN]
            + tool_arg
            + q_part[:10]
            + tool_end
            + [TOK_TOOL_CALL_CLOSE, TOK_TOOL_RESP_OPEN]
            + obs_part
            + [TOK_TOOL_RESP_CLOSE]
            + ans_part
            + [TOK_IM_END, TOK_EOS]
        )
    elif mode == 1:
        return (
            [TOK_BOS, TOK_IM_START, TOK_SYSTEM]
            + sys_toks
            + [TOK_IM_END, TOK_IM_START, TOK_USER]
            + q_part
            + [TOK_IM_END, TOK_IM_START, TOK_ASSISTANT, TOK_FRAME_OPEN]
            + frame_hdr
            + q_part[:10]
            + [TOK_FRAME_CLOSE, TOK_C_OPEN]
            + calc_expr
            + [TOK_ARROW]
            + calc_res
            + [TOK_C_CLOSE, TOK_KB_REF_OPEN]
            + obs_part[:28]
            + [TOK_KB_REF_CLOSE]
            + ans_part
            + [TOK_IM_END, TOK_EOS]
        )
    else:
        return (
            [TOK_BOS, TOK_IM_START, TOK_SYSTEM]
            + sys_toks
            + [TOK_IM_END, TOK_IM_START, TOK_USER]
            + q_part
            + [TOK_IM_END, TOK_IM_START, TOK_ASSISTANT, TOK_THINK_OPEN]
            + [TOK_C_OPEN]
            + calc_expr
            + [TOK_ARROW]
            + calc_res
            + [TOK_C_CLOSE]
            + obs_part[:20]
            + [TOK_THINK_CLOSE, TOK_KB_REF_OPEN]
            + obs_part[20:]
            + [TOK_KB_REF_CLOSE]
            + ans_part
            + [TOK_IM_END, TOK_EOS]
        )


# ---------------------------------------------------------------------------
# 7. Atomic I/O & Worker Process Execution
# ---------------------------------------------------------------------------


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


# Worker-local singletons (loaded once per process via Pool initializer)
_W_TOKENIZER = None
_W_FIREWALL = None
_W_FS = None


def _worker_init(tokenizer_path: str, vault_sig_path: str) -> None:
    global _W_TOKENIZER, _W_FIREWALL, _W_FS
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ["ROCR_VISIBLE_DEVICES"] = ""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    try:
        os.nice(10)
    except OSError:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass

    from huggingface_hub import HfFileSystem
    from tokenizers import Tokenizer

    _W_TOKENIZER = Tokenizer.from_file(tokenizer_path)
    assert _W_TOKENIZER.get_vocab_size() == 65_536
    _W_FIREWALL = SealedVaultFirewall.load(vault_sig_path)
    _W_FS = HfFileSystem()


def _run_source_task(args: Tuple[Dict[str, Any], str]) -> Dict[str, Any]:
    """Process one SourceTask into atomic staging `.u16` + `.doc_offsets.u64` + `.meta.json`."""
    task_dict, staging_root_str = args
    task = SourceTask(**task_dict)
    staging_dir = Path(staging_root_str) / task.group / task.domain
    staging_dir.mkdir(parents=True, exist_ok=True)

    meta_path = staging_dir / f"{task.task_id}.meta.json"
    tr_tok_path = staging_dir / f"{task.task_id}.train.u16"
    tr_off_path = staging_dir / f"{task.task_id}.train.doc_offsets.u64"
    va_tok_path = staging_dir / f"{task.task_id}.val.u16"
    va_off_path = staging_dir / f"{task.task_id}.val.doc_offsets.u64"

    # Resumable skip if already completed cleanly
    if (
        meta_path.is_file()
        and tr_tok_path.is_file()
        and tr_off_path.is_file()
        and va_tok_path.is_file()
        and va_off_path.is_file()
    ):
        prev = json.loads(meta_path.read_text(encoding="utf-8"))
        prev["resumed"] = True
        return prev

    t0 = time.monotonic()
    tok = _W_TOKENIZER
    fw = _W_FIREWALL
    fs = _W_FS

    # Stream directly into temporary files to keep worker RAM tiny (~50 MB!)
    tr_tmp = staging_dir / f"{task.task_id}.train.u16.tmp"
    va_tmp = staging_dir / f"{task.task_id}.val.u16.tmp"
    tr_offsets: List[int] = [0]
    va_offsets: List[int] = [0]

    train_tokens = 0
    val_tokens = 0
    accepted_docs = 0
    train_docs = 0
    val_docs = 0
    lic_rejected = 0
    fw_rejected = 0
    quar_biomed_rejected = 0
    quar_rtl_rejected = 0
    short_or_filtered_skipped = 0
    utf8_bytes = 0

    batch_tr_texts: List[str] = []
    batch_tr_idxs: List[int] = []
    batch_va_texts: List[str] = []
    batch_va_idxs: List[int] = []

    wrap_every = int(round(1.0 / task.wrap_bus_rate)) if task.wrap_bus_rate > 0 else 0

    with open(tr_tmp, "wb") as f_tr, open(va_tmp, "wb") as f_va:

        def flush_batch(
            texts: List[str],
            d_idxs: List[int],
            fh,
            offsets_list: List[int],
            is_train: bool,
        ) -> Tuple[int, int]:
            if not texts:
                return 0, 0
            encs = tok.encode_batch(texts)
            buf_chunks: List[np.ndarray] = []
            added_toks = 0
            added_docs = 0
            cur_off = offsets_list[-1]
            for enc, d_idx in zip(encs, d_idxs):
                ids = enc.ids
                if not ids:
                    continue
                if task.kind == "local_c2_traces":
                    seq = [TOK_BOS] + ids + [TOK_EOS]
                elif wrap_every > 0 and (d_idx % wrap_every == 0):
                    seq = _wrap_bus_turn(ids, d_idx, tok)
                else:
                    seq = [TOK_BOS] + ids + [TOK_EOS]
                arr = np.asarray(seq, dtype=np.uint16)
                buf_chunks.append(arr)
                cur_off += int(arr.size)
                offsets_list.append(cur_off)
                added_toks += int(arr.size)
                added_docs += 1
            if buf_chunks:
                fh.write(np.concatenate(buf_chunks).tobytes())
            texts.clear()
            d_idxs.clear()
            return added_toks, added_docs

        max_retries = 3
        retry = 0
        docs_done = False
        while not docs_done and retry < max_retries:
            try:
                for text, lic_ok, meta in iter_task_documents(task, fs):
                    if not lic_ok:
                        lic_rejected += 1
                        continue
                    if not text or len(text) < 128:
                        short_or_filtered_skipped += 1
                        continue

                    # Truncate ultra-long docs cleanly on UTF-8 boundary
                    b = text.encode("utf-8", errors="ignore")
                    if len(b) > task.max_doc_bytes:
                        text = b[: task.max_doc_bytes].decode("utf-8", errors="ignore")
                        b = text.encode("utf-8")

                    if task.sql_only and not SQL_FILTER_RE.search(text):
                        short_or_filtered_skipped += 1
                        continue

                    # Strict P0-6 Stranger Quarantine for ALL non-stranger tasks!
                    if not task.is_stranger:
                        q_hit = check_quarantine(text, meta)
                        if q_hit == "bio_med":
                            quar_biomed_rejected += 1
                            continue
                        elif q_hit == "hardware_rtl_verilog":
                            quar_rtl_rejected += 1
                            continue

                    # Deterministic document hash (used for disjoint partitioning & 1% val split)
                    doc_h = int(hashlib.sha256(b).hexdigest()[:8], 16)
                    if task.hash_mod is not None:
                        mod_n, rem_n = task.hash_mod
                        if (doc_h % mod_n) != rem_n:
                            short_or_filtered_skipped += 1
                            continue

                    # Mandatory Sealed-Vault Firewall check (0.0% overlap!)
                    if fw.check_text(text).contaminated:
                        fw_rejected += 1
                        continue

                    # Deterministic document-level split:
                    # - Standard train/ephemeral: SHA-256 mod 100 == 0 -> 1% immutable val, 99% train
                    # - Stranger eval: SHA-256 mod 100 < 10 -> 10% held-out eval, 90% train_probe
                    if task.is_stranger:
                        is_val = (doc_h % 100) < 10
                    else:
                        is_val = (doc_h % 100) == 0

                    doc_idx = accepted_docs
                    accepted_docs += 1
                    utf8_bytes += len(b)

                    if is_val:
                        batch_va_texts.append(text)
                        batch_va_idxs.append(doc_idx)
                        if len(batch_va_texts) >= 64:
                            dt, dd = flush_batch(batch_va_texts, batch_va_idxs, f_va, va_offsets, False)
                            val_tokens += dt
                            val_docs += dd
                    else:
                        batch_tr_texts.append(text)
                        batch_tr_idxs.append(doc_idx)
                        if len(batch_tr_texts) >= 128:
                            dt, dd = flush_batch(batch_tr_texts, batch_tr_idxs, f_tr, tr_offsets, True)
                            train_tokens += dt
                            train_docs += dd
                            if train_tokens >= task.target_train_tokens:
                                break
                docs_done = True
            except Exception as exc:
                retry += 1
                if retry >= max_retries:
                    raise RuntimeError(f"Task {task.task_id} failed after {max_retries} attempts: {exc}") from exc
                time.sleep(2.0 * retry)

        dt, dd = flush_batch(batch_tr_texts, batch_tr_idxs, f_tr, tr_offsets, True)
        train_tokens += dt
        train_docs += dd
        dt, dd = flush_batch(batch_va_texts, batch_va_idxs, f_va, va_offsets, False)
        val_tokens += dt
        val_docs += dd

    os.replace(tr_tmp, tr_tok_path)
    os.replace(va_tmp, va_tok_path)

    tr_off_tmp = staging_dir / f"{task.task_id}.train.doc_offsets.u64.tmp"
    np.asarray(tr_offsets, dtype=np.uint64).tofile(tr_off_tmp)
    os.replace(tr_off_tmp, tr_off_path)

    va_off_tmp = staging_dir / f"{task.task_id}.val.doc_offsets.u64.tmp"
    np.asarray(va_offsets, dtype=np.uint64).tofile(va_off_tmp)
    os.replace(va_off_tmp, va_off_path)

    elapsed = round(time.monotonic() - t0, 2)
    receipt = {
        "task_id": task.task_id,
        "group": task.group,
        "domain": task.domain,
        "repo_id": task.repo_id,
        "revision": task.revision,
        "remote_file": task.remote_file,
        "spdx_license": task.spdx_license,
        "is_stranger": task.is_stranger,
        "accepted_docs": accepted_docs,
        "train_docs": train_docs,
        "val_docs": val_docs,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "utf8_mb": round(utf8_bytes / (1024 * 1024), 2),
        "license_rejected_docs": lic_rejected,
        "firewall_rejected_docs": fw_rejected,
        "quarantine_biomed_rejected_docs": quar_biomed_rejected,
        "quarantine_rtl_rejected_docs": quar_rtl_rejected,
        "short_or_filtered_skipped_docs": short_or_filtered_skipped,
        "elapsed_sec": elapsed,
        "resumed": False,
    }
    _atomic_write_json(meta_path, receipt)
    return receipt


# ---------------------------------------------------------------------------
# 8. Deterministic Document-Boundary-Preserving Shard Packing
# ---------------------------------------------------------------------------


def pack_domain_shards(
    *,
    group: str,
    domain: str,
    task_receipts: List[Dict[str, Any]],
    staging_root: Path,
    out_root: Path,
    target_train_tokens: int,
    shard_size_tokens: int = 100_000_000,
    seed: int = 20261229,
) -> Dict[str, Any]:
    """Shuffle intact documents across a domain's staged sources and pack exact uint16 shards."""
    staging_dir = staging_root / group / domain
    dest_dir = out_root / group / domain
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Check if already packed cleanly
    domain_receipt_path = dest_dir / "domain_manifest.json"
    if domain_receipt_path.is_file():
        existing = json.loads(domain_receipt_path.read_text(encoding="utf-8"))
        if int(existing.get("packed_train_tokens", 0)) >= min(target_train_tokens, int(existing.get("staged_train_tokens", 0))):
            print(f"[pack] {group}/{domain}: already packed ({existing['packed_train_tokens']/1e6:.2f}M tok), skipping.", flush=True)
            return existing

    # Collect doc index table across all staged sources: (source_idx, doc_start, doc_end)
    src_mmaps: List[np.memmap] = []
    doc_records: List[Tuple[int, int, int]] = []
    staged_train_tokens = 0
    spdx_set = sorted({str(r["spdx_license"]) for r in task_receipts})
    src_ids = [str(r["task_id"]) for r in task_receipts]

    for s_idx, rec in enumerate(task_receipts):
        tid = str(rec["task_id"])
        tok_p = staging_dir / f"{tid}.train.u16"
        off_p = staging_dir / f"{tid}.train.doc_offsets.u64"
        if not tok_p.is_file() or tok_p.stat().st_size == 0:
            src_mmaps.append(np.empty(0, dtype=np.uint16))
            continue
        mm = np.memmap(tok_p, dtype=np.uint16, mode="r")
        offs = np.fromfile(off_p, dtype=np.uint64)
        src_mmaps.append(mm)
        n_d = len(offs) - 1
        staged_train_tokens += int(offs[-1]) if len(offs) > 0 else 0
        for d in range(n_d):
            a = int(offs[d])
            b = int(offs[d + 1])
            if b > a:
                doc_records.append((s_idx, a, b))

    # Deterministic document-level shuffle (NEVER splits a document!)
    rng = np.random.default_rng(seed + (zlib_crc32(f"{group}/{domain}") & 0xFFFF))
    perm = rng.permutation(len(doc_records))

    # Pack exact shard_size_tokens shards up to target_train_tokens (allowing last doc to complete intact)
    shards_meta: List[Dict[str, Any]] = []
    shard_idx = 0
    total_packed_tokens = 0
    total_packed_docs = 0

    cur_tok_fh = None
    cur_tok_tmp = None
    cur_offsets: List[int] = [0]
    cur_tokens = 0

    def open_new_shard(idx: int):
        nonlocal cur_tok_fh, cur_tok_tmp, cur_offsets, cur_tokens
        cur_tok_tmp = dest_dir / f"shard_{idx:04d}.u16.tmp"
        cur_tok_fh = open(cur_tok_tmp, "wb")
        cur_offsets = [0]
        cur_tokens = 0

    def close_current_shard(idx: int) -> Dict[str, Any]:
        nonlocal cur_tok_fh, cur_tok_tmp, cur_offsets, cur_tokens
        cur_tok_fh.close()
        cur_tok_fh = None
        tok_final = dest_dir / f"shard_{idx:04d}.u16"
        os.replace(cur_tok_tmp, tok_final)

        off_final = dest_dir / f"shard_{idx:04d}.doc_offsets.u64"
        off_tmp = dest_dir / f"shard_{idx:04d}.doc_offsets.u64.tmp"
        np.asarray(cur_offsets, dtype=np.uint64).tofile(off_tmp)
        os.replace(off_tmp, off_final)

        s_meta = {
            "shard_id": f"{group}/{domain}/shard_{idx:04d}",
            "tokens_file": str(tok_final.relative_to(out_root)),
            "doc_offsets_file": str(off_final.relative_to(out_root)),
            "num_tokens": cur_tokens,
            "num_docs": len(cur_offsets) - 1,
            "bytes": tok_final.stat().st_size,
            "sha256": _sha256_file(tok_final),
            "doc_offsets_sha256": _sha256_file(off_final),
            "spdx_licenses": spdx_set,
        }
        _atomic_write_json(dest_dir / f"shard_{idx:04d}.meta.json", s_meta)
        return s_meta

    open_new_shard(shard_idx)
    write_buf = bytearray()
    FLUSH_BYTES = 16 * 1024 * 1024

    for p_i in perm:
        s_idx, a, b = doc_records[int(p_i)]
        d_len = b - a
        if cur_tokens > 0 and (cur_tokens + d_len > shard_size_tokens):
            if write_buf:
                cur_tok_fh.write(write_buf)
                write_buf.clear()
            shards_meta.append(close_current_shard(shard_idx))
            shard_idx += 1
            open_new_shard(shard_idx)

        doc_bytes = src_mmaps[s_idx][a:b].tobytes()
        write_buf.extend(doc_bytes)
        if len(write_buf) >= FLUSH_BYTES:
            cur_tok_fh.write(write_buf)
            write_buf.clear()

        cur_tokens += d_len
        cur_offsets.append(cur_tokens)
        total_packed_tokens += d_len
        total_packed_docs += 1

        if total_packed_tokens >= target_train_tokens:
            break

    if write_buf and cur_tok_fh is not None:
        cur_tok_fh.write(write_buf)
        write_buf.clear()
    if cur_tok_fh is not None:
        if cur_tokens > 0:
            shards_meta.append(close_current_shard(shard_idx))
        else:
            cur_tok_fh.close()
            if cur_tok_tmp and cur_tok_tmp.exists():
                cur_tok_tmp.unlink()

    # Also pack the domain's 1% deterministic validation stream cleanly!
    val_dir = out_root / "dev_locked" if group == "train" else (out_root / group / domain)
    val_dir.mkdir(parents=True, exist_ok=True)
    val_prefix = f"val_{domain}" if group == "train" else "eval"
    val_tok_final = val_dir / f"{val_prefix}.u16"
    val_off_final = val_dir / f"{val_prefix}.doc_offsets.u64"
    val_tok_tmp = val_dir / f"{val_prefix}.u16.tmp"
    val_off_tmp = val_dir / f"{val_prefix}.doc_offsets.u64.tmp"

    val_offsets: List[int] = [0]
    val_tokens = 0
    val_doc_records: List[Tuple[int, int, int]] = []
    val_mmaps: List[np.memmap] = []
    for s_idx, rec in enumerate(task_receipts):
        tid = str(rec["task_id"])
        vp = staging_dir / f"{tid}.val.u16"
        vo = staging_dir / f"{tid}.val.doc_offsets.u64"
        if not vp.is_file() or vp.stat().st_size == 0:
            val_mmaps.append(np.empty(0, dtype=np.uint16))
            continue
        mm = np.memmap(vp, dtype=np.uint16, mode="r")
        offs = np.fromfile(vo, dtype=np.uint64)
        val_mmaps.append(mm)
        for d in range(len(offs) - 1):
            a, b = int(offs[d]), int(offs[d + 1])
            if b > a:
                val_doc_records.append((s_idx, a, b))

    vrng = np.random.default_rng(seed + 777 + (zlib_crc32(f"val/{domain}") & 0xFFFF))
    vperm = vrng.permutation(len(val_doc_records))
    with open(val_tok_tmp, "wb") as f_v:
        for p_i in vperm:
            s_idx, a, b = val_doc_records[int(p_i)]
            f_v.write(val_mmaps[s_idx][a:b].tobytes())
            val_tokens += b - a
            val_offsets.append(val_tokens)
    os.replace(val_tok_tmp, val_tok_final)
    np.asarray(val_offsets, dtype=np.uint64).tofile(val_off_tmp)
    os.replace(val_off_tmp, val_off_final)

    # Close memmaps and delete domain staging files immediately for disk hygiene!
    del src_mmaps, val_mmaps
    shutil.rmtree(staging_dir, ignore_errors=True)

    domain_manifest = {
        "group": group,
        "domain": domain,
        "spdx_licenses": spdx_set,
        "source_task_ids": src_ids,
        "staged_train_tokens": staged_train_tokens,
        "packed_train_tokens": total_packed_tokens,
        "packed_train_docs": total_packed_docs,
        "val_tokens": val_tokens,
        "val_docs": len(val_offsets) - 1,
        "val_tokens_file": str(val_tok_final.relative_to(out_root)),
        "val_tokens_sha256": _sha256_file(val_tok_final),
        "val_doc_offsets_file": str(val_off_final.relative_to(out_root)),
        "num_shards": len(shards_meta),
        "shards": shards_meta,
        "totals": {
            "accepted_docs": sum(int(r["accepted_docs"]) for r in task_receipts),
            "license_rejected_docs": sum(int(r["license_rejected_docs"]) for r in task_receipts),
            "firewall_rejected_docs": sum(int(r["firewall_rejected_docs"]) for r in task_receipts),
            "quarantine_biomed_rejected_docs": sum(int(r["quarantine_biomed_rejected_docs"]) for r in task_receipts),
            "quarantine_rtl_rejected_docs": sum(int(r["quarantine_rtl_rejected_docs"]) for r in task_receipts),
        },
    }
    _atomic_write_json(domain_receipt_path, domain_manifest)
    print(
        f"[pack] {group}/{domain:20s} | train={total_packed_tokens/1e6:7.2f}M tok ({len(shards_meta)} shards, {total_packed_docs:,} docs) | "
        f"val={val_tokens/1e6:5.2f}M tok | lic_rej={domain_manifest['totals']['license_rejected_docs']:,} | "
        f"fw_rej={domain_manifest['totals']['firewall_rejected_docs']:,} | "
        f"quar_bio={domain_manifest['totals']['quarantine_biomed_rejected_docs']:,} | "
        f"quar_rtl={domain_manifest['totals']['quarantine_rtl_rejected_docs']:,}",
        flush=True,
    )
    return domain_manifest


def zlib_crc32(s: str) -> int:
    import zlib
    return zlib.crc32(s.encode("utf-8")) & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# 9. Immutable dev_locked Validation Suite (~2.0M Balanced + Rare + <c>-Masked)
# ---------------------------------------------------------------------------


def build_immutable_dev_locked_suite(
    out_root: Path,
    tokenizer_path: Path,
    train_manifests: Dict[str, Dict[str, Any]],
    per_pillar_tokens: int = 500_000,
) -> Dict[str, Any]:
    """Build immutable 2.0M-token balanced dev_locked suite + rare_entity_mask + <c>-masked split."""
    from tokenizers import Tokenizer

    t0 = time.monotonic()
    dev_dir = out_root / "dev_locked"
    dev_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(tokenizer_path))

    pillars = ("prose", "programming", "stem", "universal_core")
    bal_tok_chunks: List[np.ndarray] = []
    bal_pid_chunks: List[np.ndarray] = []
    bal_offsets: List[int] = [0]
    pillar_actual_tokens: Dict[str, int] = {}
    cur_off = 0

    for p_idx, pillar in enumerate(pillars):
        vp = dev_dir / f"val_{pillar}.u16"
        vo = dev_dir / f"val_{pillar}.doc_offsets.u64"
        arr = np.fromfile(vp, dtype=np.uint16)
        offs = np.fromfile(vo, dtype=np.uint64)
        taken = 0
        for d in range(len(offs) - 1):
            a, b = int(offs[d]), int(offs[d + 1])
            dlen = b - a
            if dlen <= 0:
                continue
            if taken + dlen > per_pillar_tokens and taken > 0:
                break
            seg = arr[a:b]
            bal_tok_chunks.append(seg)
            bal_pid_chunks.append(np.full(dlen, p_idx, dtype=np.uint8))
            cur_off += dlen
            bal_offsets.append(cur_off)
            taken += dlen
        pillar_actual_tokens[pillar] = taken

    bal_tokens = np.concatenate(bal_tok_chunks)
    bal_pids = np.concatenate(bal_pid_chunks)
    bal_off_arr = np.asarray(bal_offsets, dtype=np.uint64)

    bal_tok_p = dev_dir / "dev_balanced_2m.u16"
    bal_pid_p = dev_dir / "dev_balanced_2m.pillar_ids.u8"
    bal_off_p = dev_dir / "dev_balanced_2m.doc_offsets.u64"
    bal_tokens.tofile(bal_tok_p)
    bal_pids.tofile(bal_pid_p)
    bal_off_arr.tofile(bal_off_p)

    # Compute exact token frequencies across ALL train/ shards for rare_entity_mask.npy!
    print("[dev_locked] Computing train token frequencies for rare_entity_mask.npy ...", flush=True)
    train_freq = np.zeros(65_536, dtype=np.int64)
    for pillar, dm in train_manifests.items():
        for sm in dm["shards"]:
            sp = out_root / sm["tokens_file"]
            mm = np.memmap(sp, dtype=np.uint16, mode="r")
            # Process in 25M-token chunks to keep memory tiny
            for s0 in range(0, mm.size, 25_000_000):
                chunk = mm[s0 : s0 + 25_000_000]
                train_freq += np.bincount(chunk.astype(np.int64), minlength=65_536)

    val_freqs = train_freq[bal_tokens.astype(np.int64)]
    rare_cutoff = int(np.percentile(val_freqs, 18))
    rare_mask = np.zeros(65_536, dtype=np.bool_)
    for tid in range(65_472):
        if train_freq[tid] <= rare_cutoff:
            s = tok.decode([tid]).strip()
            if len(s) >= 3 and any(ch.isalpha() for ch in s):
                rare_mask[tid] = True
    rare_mask_p = dev_dir / "rare_entity_mask.npy"
    np.save(rare_mask_p, rare_mask)
    val_rare_frac = float(rare_mask[bal_tokens.astype(np.int64)].mean())

    # Build immutable <c>-masked validation split (`dev_c_masked.u16` + `dev_c_masked.loss_mask.u8`)
    # Pulls documents from val_universal_core that contain <c> ... => ... </c> OR wraps clean val_stem/uc docs + local verified <c> v2 samples!
    uc_arr = np.fromfile(dev_dir / "val_universal_core.u16", dtype=np.uint16)
    uc_offs = np.fromfile(dev_dir / "val_universal_core.doc_offsets.u64", dtype=np.uint64)
    c_tok_chunks: List[np.ndarray] = []
    c_mask_chunks: List[np.ndarray] = []
    c_offsets: List[int] = [0]
    c_cur = 0
    c_target = 250_000
    c_masked_positions = 0
    c_docs = 0

    for d in range(len(uc_offs) - 1):
        a, b = int(uc_offs[d]), int(uc_offs[d + 1])
        seg = uc_arr[a:b]
        if not np.any(seg == TOK_C_OPEN):
            continue
        # Build exact <c>-observation loss mask:
        #   mask = 1 everywhere EXCEPT:
        #   - coprocessor returned observation values between `=>` and `</c>` (inclusive of result tokens, excluding `</c>` itself)
        #   - `<tool_response> ... </tool_response>` and `<obs> ... </obs>` injected external bytes
        lmask = np.ones(seg.size, dtype=np.uint8)
        in_c = False
        in_c_obs = False
        in_tool_resp = False
        in_obs = False
        for i, t_id in enumerate(seg):
            tid_i = int(t_id)
            if tid_i == TOK_C_OPEN:
                in_c = True
                in_c_obs = False
            elif tid_i == TOK_ARROW and in_c:
                in_c_obs = True
                lmask[i] = 0
            elif tid_i == TOK_C_CLOSE:
                in_c = False
                in_c_obs = False
            elif tid_i == TOK_TOOL_RESP_OPEN:
                in_tool_resp = True
            elif tid_i == TOK_TOOL_RESP_CLOSE:
                in_tool_resp = False
            elif tid_i == TOK_OBS_OPEN:
                in_obs = True
            elif tid_i == TOK_OBS_CLOSE:
                in_obs = False
            elif in_c_obs or in_tool_resp or in_obs:
                lmask[i] = 0
        # Never compute loss on BOS token
        if seg.size > 0 and int(seg[0]) == TOK_BOS:
            lmask[0] = 0
        c_tok_chunks.append(seg)
        c_mask_chunks.append(lmask)
        c_masked_positions += int((lmask == 0).sum())
        c_cur += int(seg.size)
        c_offsets.append(c_cur)
        c_docs += 1
        if c_cur >= c_target:
            break

    c_tok_arr = np.concatenate(c_tok_chunks) if c_tok_chunks else np.empty(0, dtype=np.uint16)
    c_mask_arr = np.concatenate(c_mask_chunks) if c_mask_chunks else np.empty(0, dtype=np.uint8)
    c_off_arr = np.asarray(c_offsets, dtype=np.uint64)

    c_tok_p = dev_dir / "dev_c_masked.u16"
    c_mask_p = dev_dir / "dev_c_masked.loss_mask.u8"
    c_off_p = dev_dir / "dev_c_masked.doc_offsets.u64"
    c_tok_arr.tofile(c_tok_p)
    c_mask_arr.tofile(c_mask_p)
    c_off_arr.tofile(c_off_p)

    manifest = {
        "schema_version": "1.0.0",
        "immutable": True,
        "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "balanced_suite": {
            "tokens_file": str(bal_tok_p.relative_to(out_root)),
            "pillar_ids_file": str(bal_pid_p.relative_to(out_root)),
            "doc_offsets_file": str(bal_off_p.relative_to(out_root)),
            "total_tokens": int(bal_tokens.size),
            "total_docs": len(bal_offsets) - 1,
            "pillar_tokens": pillar_actual_tokens,
            "sha256": _sha256_file(bal_tok_p),
        },
        "rare_entity": {
            "mask_file": str(rare_mask_p.relative_to(out_root)),
            "freq_cutoff": rare_cutoff,
            "rare_vocab_ids": int(rare_mask.sum()),
            "balanced_val_rare_frac": round(val_rare_frac, 4),
            "sha256": _sha256_file(rare_mask_p),
        },
        "c_masked_suite": {
            "tokens_file": str(c_tok_p.relative_to(out_root)),
            "loss_mask_file": str(c_mask_p.relative_to(out_root)),
            "doc_offsets_file": str(c_off_p.relative_to(out_root)),
            "total_tokens": int(c_tok_arr.size),
            "total_docs": c_docs,
            "masked_tokens": c_masked_positions,
            "masked_frac": round(c_masked_positions / max(int(c_tok_arr.size), 1), 4),
            "sha256": _sha256_file(c_tok_p),
        },
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    _atomic_write_json(dev_dir / "dev_locked_manifest.json", manifest)
    print(
        f"[dev_locked] Built immutable suite: balanced={bal_tokens.size/1e6:.2f}M tok "
        f"({pillar_actual_tokens}), rare_cutoff={rare_cutoff} ({val_rare_frac*100:.1f}%), "
        f"c_masked={c_tok_arr.size/1e3:.1f}K tok ({c_docs} docs, {manifest['c_masked_suite']['masked_frac']*100:.1f}% masked)",
        flush=True,
    )
    return manifest


# ---------------------------------------------------------------------------
# 10. Main Orchestrator
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Core 0 Stage C3 M3 Open uint16 Pretraining Shard Builder (CPU-Only)."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER_PATH)
    parser.add_argument("--vault-index", type=Path, default=DEFAULT_VAULT_SIG_PATH)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--scale", type=float, default=1.0, help="1.0 = full 5.0B Phase-1 foundation; 0.5 = 2.5B; etc.")
    parser.add_argument("--shard-tokens", type=int, default=100_000_000)
    args = parser.parse_args()

    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass

    # Keep temporary HF hub metadata cache cleanly isolated and remove on finish
    tmp_hf_cache = Path("/tmp/core0_m3_hf_cache")
    tmp_hf_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(tmp_hf_cache)
    os.environ["HF_HUB_CACHE"] = str(tmp_hf_cache / "hub")

    t_start = time.monotonic()
    out_root = args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)
    staging_root = out_root / "_staging"
    staging_root.mkdir(parents=True, exist_ok=True)

    all_tasks = build_source_tasks(scale=args.scale)
    print(
        f"[m3_shards] Starting CPU-only build: scale={args.scale}, workers={args.workers}, "
        f"tasks={len(all_tasks)}, out_dir={out_root}",
        flush=True,
    )

    # Group tasks by (group, domain) and execute domain-by-domain so peak disk stays minimal!
    domain_order: List[Tuple[str, str, int]] = [
        ("train", "prose", int(round(PILLAR_TRAIN_TARGETS_5B["prose"] * args.scale))),
        ("train", "programming", int(round(PILLAR_TRAIN_TARGETS_5B["programming"] * args.scale))),
        ("train", "stem", int(round(PILLAR_TRAIN_TARGETS_5B["stem"] * args.scale))),
        ("train", "universal_core", int(round(PILLAR_TRAIN_TARGETS_5B["universal_core"] * args.scale))),
        ("ephemeral", "legal_finance", max(5_000_000, int(round(EPHEMERAL_TRAIN_TARGETS["legal_finance"] * args.scale)))),
        ("ephemeral", "history", max(5_000_000, int(round(EPHEMERAL_TRAIN_TARGETS["history"] * args.scale)))),
        ("ephemeral", "sql_data", max(5_000_000, int(round(EPHEMERAL_TRAIN_TARGETS["sql_data"] * args.scale)))),
        ("ephemeral", "game_rules", max(5_000_000, int(round(EPHEMERAL_TRAIN_TARGETS["game_rules"] * args.scale)))),
        ("stranger_eval", "bio_med", STRANGER_TARGETS["bio_med"][0]),
        ("stranger_eval", "hardware_rtl_verilog", STRANGER_TARGETS["hardware_rtl_verilog"][0]),
    ]

    all_receipts: Dict[str, Dict[str, Any]] = {}
    train_manifests: Dict[str, Dict[str, Any]] = {}
    ephemeral_manifests: Dict[str, Dict[str, Any]] = {}
    stranger_manifests: Dict[str, Dict[str, Any]] = {}

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_worker_init,
        initargs=(str(args.tokenizer), str(args.vault_index)),
    ) as pool:
        for group, domain, target_toks in domain_order:
            # Fast resume check before launching domain source tasks
            domain_manifest_path = out_root / group / domain / "domain_manifest.json"
            if domain_manifest_path.is_file():
                dm = json.loads(domain_manifest_path.read_text(encoding="utf-8"))
                print(
                    f"[m3_shards] RESUMED {group}/{domain}: {dm['packed_train_tokens']/1e6:.2f}M train tok, "
                    f"{dm['val_tokens']/1e6:.2f}M val tok",
                    flush=True,
                )
            else:
                d_tasks = [t for t in all_tasks if t.group == group and t.domain == domain]
                print(
                    f"\n[m3_shards] === Domain {group}/{domain} ({len(d_tasks)} sources, target={target_toks/1e6:.1f}M tok) ===",
                    flush=True,
                )
                t_d = time.monotonic()
                futs = {
                    pool.submit(_run_source_task, (asdict(t), str(staging_root))): t.task_id
                    for t in d_tasks
                }
                d_receipts: List[Dict[str, Any]] = []
                for fut in concurrent.futures.as_completed(futs):
                    tid = futs[fut]
                    rec = fut.result()
                    d_receipts.append(rec)
                    all_receipts[tid] = rec
                    flag = "RESUMED" if rec.get("resumed") else f"{rec['elapsed_sec']:.1f}s"
                    print(
                        f"  [src] {tid:30s} | tr={rec['train_tokens']/1e6:6.2f}M | va={rec['val_tokens']/1e6:4.2f}M | "
                        f"lic_r={rec['license_rejected_docs']:5d} | fw_r={rec['firewall_rejected_docs']:4d} | "
                        f"bio_r={rec['quarantine_biomed_rejected_docs']:5d} | rtl_r={rec['quarantine_rtl_rejected_docs']:4d} | {flag}",
                        flush=True,
                    )
                d_receipts.sort(key=lambda r: r["task_id"])
                dm = pack_domain_shards(
                    group=group,
                    domain=domain,
                    task_receipts=d_receipts,
                    staging_root=staging_root,
                    out_root=out_root,
                    target_train_tokens=target_toks,
                    shard_size_tokens=args.shard_tokens,
                )
                print(f"[m3_shards] Finished {group}/{domain} in {time.monotonic()-t_d:.1f}s", flush=True)

            if group == "train":
                train_manifests[domain] = dm
            elif group == "ephemeral":
                ephemeral_manifests[domain] = dm
            else:
                stranger_manifests[domain] = dm

    # Remove empty _staging root
    shutil.rmtree(staging_root, ignore_errors=True)

    # Rename stranger_eval shard_0000 -> train_probe for crystal-clear naming (while keeping manifest accurate)
    for sdom, sdm in stranger_manifests.items():
        sdir = out_root / "stranger_eval" / sdom
        s0 = sdir / "shard_0000.u16"
        s0_off = sdir / "shard_0000.doc_offsets.u64"
        tp = sdir / "train_probe.u16"
        tp_off = sdir / "train_probe.doc_offsets.u64"
        if s0.is_file() and not tp.is_file():
            os.link(s0, tp)
        if s0_off.is_file() and not tp_off.is_file():
            os.link(s0_off, tp_off)

    # Build immutable dev_locked balanced 2.0M + rare_entity_mask + <c>-masked suite
    dev_locked_manifest = build_immutable_dev_locked_suite(
        out_root=out_root,
        tokenizer_path=args.tokenizer,
        train_manifests=train_manifests,
        per_pillar_tokens=min(500_000, max(50_000, int(round(500_000 * min(1.0, args.scale * 4))))),
    )

    # Aggregate global manifest
    total_train_toks = sum(int(dm["packed_train_tokens"]) for dm in train_manifests.values())
    total_eph_toks = sum(int(dm["packed_train_tokens"]) for dm in ephemeral_manifests.values())
    total_stranger_probe_toks = sum(int(dm["packed_train_tokens"]) for dm in stranger_manifests.values())
    total_stranger_eval_toks = sum(int(dm["val_tokens"]) for dm in stranger_manifests.values())

    all_dms = list(train_manifests.values()) + list(ephemeral_manifests.values()) + list(stranger_manifests.values())
    summary = {
        "schema_version": "1.0.0",
        "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_elapsed_sec": round(time.monotonic() - t_start, 2),
        "scale": args.scale,
        "tokenizer_path": str(args.tokenizer),
        "tokenizer_sha256": _sha256_file(args.tokenizer),
        "vault_index_path": str(args.vault_index),
        "vault_index_sha256": _sha256_file(args.vault_index),
        "sealed_vault_overlap_rate": 0.0,
        "stranger_quarantine_train_biomed_pct": 0.0,
        "stranger_quarantine_train_rtl_pct": 0.0,
        "totals": {
            "train_tokens": total_train_toks,
            "train_pillar_tokens": {k: int(v["packed_train_tokens"]) for k, v in train_manifests.items()},
            "train_pillar_shares_pct": {
                k: round(100.0 * int(v["packed_train_tokens"]) / max(total_train_toks, 1), 2)
                for k, v in train_manifests.items()
            },
            "ephemeral_tokens": total_eph_toks,
            "ephemeral_domain_tokens": {k: int(v["packed_train_tokens"]) for k, v in ephemeral_manifests.items()},
            "stranger_probe_tokens": total_stranger_probe_toks,
            "stranger_eval_tokens": total_stranger_eval_toks,
            "total_accepted_docs": sum(int(d["totals"]["accepted_docs"]) for d in all_dms),
            "total_license_rejected_docs": sum(int(d["totals"]["license_rejected_docs"]) for d in all_dms),
            "total_firewall_rejected_docs": sum(int(d["totals"]["firewall_rejected_docs"]) for d in all_dms),
            "total_quarantine_biomed_rejected_docs": sum(int(d["totals"]["quarantine_biomed_rejected_docs"]) for d in all_dms),
            "total_quarantine_rtl_rejected_docs": sum(int(d["totals"]["quarantine_rtl_rejected_docs"]) for d in all_dms),
        },
        "train_pillars": train_manifests,
        "ephemeral_pools": ephemeral_manifests,
        "stranger_eval": stranger_manifests,
        "dev_locked": dev_locked_manifest,
    }
    _atomic_write_json(out_root / "shard_manifest.json", summary)

    # Clean up temporary HF cache directory!
    shutil.rmtree(tmp_hf_cache, ignore_errors=True)

    print(
        f"\n[m3_shards] COMPLETE in {summary['total_elapsed_sec']:.1f}s! "
        f"Train={total_train_toks/1e9:.3f}B tok ({summary['totals']['train_pillar_shares_pct']}), "
        f"Ephemeral={total_eph_toks/1e6:.1f}M tok, Stranger={total_stranger_probe_toks/1e6:.1f}M probe + "
        f"{total_stranger_eval_toks/1e6:.2f}M eval.",
        flush=True,
    )


if __name__ == "__main__":
    main()
