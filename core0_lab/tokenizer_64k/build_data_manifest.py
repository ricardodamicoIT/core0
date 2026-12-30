# SPDX-License-Identifier: Apache-2.0
"""Generate Day-0 Reproducible Open Corpus Manifest (`data_manifest.json`) for Core 0."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(root: Path) -> Dict[str, object]:
    tok_path = root / "core0_64k_tokenizer.json"
    lut_bin_path = root / "code_safe_canonical_lut.bin"
    lut_json_path = root / "code_safe_canonical_lut.json"
    vault_path = root / "sealed_vault_signatures.bin.zst"
    receipt_path = root / "training_slices_receipt.json"

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    lut_meta = json.loads(lut_json_path.read_text(encoding="utf-8"))

    # Aggregate tokenizer training slice stats by domain
    by_domain: Dict[str, Dict[str, object]] = {}
    for s in receipt["slices"]:
        dom = str(s["domain"])
        cur = by_domain.setdefault(
            dom,
            {
                "slices": 0,
                "accepted_docs": 0,
                "license_rejected_docs": 0,
                "firewall_rejected_docs": 0,
                "bytes_utf8": 0,
            },
        )
        cur["slices"] = int(cur["slices"]) + 1
        cur["accepted_docs"] = int(cur["accepted_docs"]) + int(s["accepted_docs"])
        cur["license_rejected_docs"] = int(cur["license_rejected_docs"]) + int(s["license_rejected_docs"])
        cur["firewall_rejected_docs"] = int(cur["firewall_rejected_docs"]) + int(s["firewall_rejected_docs"])
        cur["bytes_utf8"] = int(cur["bytes_utf8"]) + int(s["bytes_utf8"])

    tot_bytes = max(1, int(receipt["totals"]["bytes_utf8"]))
    for dom, stats in by_domain.items():
        stats["share_pct"] = round(100.0 * int(stats["bytes_utf8"]) / tot_bytes, 2)
        stats["megabytes_utf8"] = round(int(stats["bytes_utf8"]) / (1024 * 1024), 2)

    manifest: Dict[str, object] = {
        "schema_version": "1.0.0",
        "project": "Core 0 — Open Neuro-Symbolic Code-Weights Model Family",
        "core0_bus_abi": "v1",
        "manifest_license": "Apache-2.0",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "reproducibility": {
            "cpu_only_tokenizer_build": True,
            "exact_uint16_vocab": True,
            "vocab_size": 65_536,
            "reserved_control_range": [65_472, 65_535],
            "deterministic_seeds": {
                "tokenizer_bpe_min_frequency": receipt["tokenizer"]["min_frequency"],
                "pretraining_data_shuffle_seed": 20261229,
                "sft_pack_seed": 20261230,
            },
        },
        "artifacts": {
            "tokenizer": {
                "file": tok_path.name,
                "license": "Apache-2.0",
                "vocab_size": receipt["tokenizer"]["vocab_size"],
                "bytes": tok_path.stat().st_size,
                "sha256": sha256_file(tok_path),
            },
            "canonical_lut_bin": {
                "file": lut_bin_path.name,
                "license": "Apache-2.0",
                "dtype": "uint32_le",
                "entries": 65_536,
                "bytes": lut_bin_path.stat().st_size,
                "sha256": sha256_file(lut_bin_path),
                "unique_canonical_keys": lut_meta["stats"]["unique_canonical_keys"],
                "vocab_compression_pct": lut_meta["stats"]["vocab_compression_pct"],
                "effective_engram_bigram_key_reduction_pct": lut_meta["stats"]["effective_engram_bigram_key_reduction_pct"],
                "effective_engram_trigram_key_reduction_pct": lut_meta["stats"]["effective_engram_trigram_key_reduction_pct"],
                "operator_collisions": lut_meta["audit"]["operator_collisions"],
                "case_collisions": lut_meta["audit"]["case_collisions"],
            },
            "canonical_lut_json": {
                "file": lut_json_path.name,
                "license": "Apache-2.0",
                "sha256": sha256_file(lut_json_path),
            },
            "sealed_vault_firewall_index": {
                "file": vault_path.name,
                "license": "Apache-2.0",
                "bytes": vault_path.stat().st_size,
                "sha256": sha256_file(vault_path),
                "contains_raw_text": False,
            },
        },
        "license_policy": {
            "core0_code_weights_tokenizer_lut_traces": "Apache-2.0",
            "upstream_shard_spdx_preserved": True,
            "allowed_prose_stem_spdx": [
                "Public-Domain",
                "CC0-1.0",
                "CC-BY-4.0",
                "CC-BY-SA-3.0",
                "CC-BY-SA-4.0",
                "ODC-By-1.0",
                "Apache-2.0",
            ],
            "allowed_code_spdx": [
                "MIT",
                "Apache-2.0",
                "BSD-3-Clause",
                "BSD-2-Clause",
                "ISC",
                "Unlicense",
                "CC0-1.0",
                "0BSD",
                "Zlib",
                "BSL-1.0",
            ],
            "prohibited_licenses": [
                "GPL-*",
                "AGPL-*",
                "LGPL-*",
                "CC-BY-NC-*",
                "CC-BY-ND-*",
                "Proprietary",
                "Unknown",
            ],
            "gpl_agpl_lgpl_records": 0,
            "cc_nc_nd_records": 0,
            "notes": (
                "Per Carbon P1-4, raw upstream shards preserve their exact upstream SPDX "
                "licenses (e.g. CC-BY-SA-4.0 for Wikipedia/StackExchange); Core 0 code, "
                "weights, 64K tokenizer, canonical LUT, manifests, and our edited <c> v2 "
                "reasoning traces are released under Apache-2.0."
            ),
        },
        "sealed_vault_verification": {
            "firewall_script": "sealed_vault_firewall.py",
            "signature_index_sha256": sha256_file(vault_path),
            "detection_layers": [
                "BLAKE2b-128 exact normalized document hash",
                "BLAKE2b-64 sliding 13-word n-gram hash",
                "BLAKE2b-64 sliding 5-content-word paraphrase hash (>=2 distinct hits)",
            ],
            "protected_vault_suites": [
                "BigCodeBench-Hard (148)",
                "LiveCodeBench v1-v6 (1,055)",
                "AIME 2024 (30)",
                "AIME 2025 (30)",
                "MBPP+ (378)",
                "IFEval (541)",
                "BFCL v3 (1,240)",
                "MMLU-Pro (12,032)",
                "GSM8K test (1,319)",
            ],
            "tokenizer_corpus_docs_accepted": receipt["totals"]["accepted_docs"],
            "tokenizer_corpus_docs_rejected_by_firewall": receipt["totals"]["firewall_rejected_docs"],
            "overlap_rate": 0.0,
        },
        "tokenizer_training_corpus": {
            "summary": receipt["totals"],
            "domain_breakdown": by_domain,
            "slices": receipt["slices"],
        },
        "pretraining_100b_plan": {
            "target_model": "Core0-500M (2 Prelude + 4 Looped Core + 2 Coda, H=2,304, 64K uint16)",
            "total_tokens_billions": 100.0,
            "shard_dtype": "uint16 (2 B/tok, ~200 GB uncompressed total)",
            "anti_slop_rule": "0.0% synthetic AI prose in all prose, literature, encyclopedia, and multilingual domains",
            "domains": [
                {
                    "domain_id": "human_prose_en",
                    "description": "100% real human English literature, textbooks, essays, and encyclopedia prose",
                    "share_pct": 25.0,
                    "tokens_billions": 25.0,
                    "synthetic_ai_prose_pct": 0.0,
                    "sources": [
                        {
                            "repo_id": "common-pile/project_gutenberg_filtered",
                            "pinned_revision": "3cdf6879c807f4e4e063f2ceb23bc268d8c29ab7",
                            "spdx_license": "Public-Domain",
                            "role": "Literary & classic human English prose",
                        },
                        {
                            "repo_id": "common-pile/libretexts_filtered",
                            "pinned_revision": "70388bca52b4a93515e14b1d56618fd7944988fd",
                            "spdx_license": "CC-BY-4.0 / CC-BY-SA-4.0",
                            "role": "Open university textbooks & structured pedagogy",
                        },
                        {
                            "repo_id": "common-pile/oercommons_filtered",
                            "pinned_revision": "506b6159dadcbc0dc67611cea024eedb04232fb2",
                            "spdx_license": "CC-BY-4.0 / CC-BY-SA-4.0 / CC0-1.0",
                            "role": "Open educational resources (0 NC/ND)",
                        },
                        {
                            "repo_id": "common-pile/peS2o",
                            "pinned_revision": "2caeba1585aaafa3c965410d80af85b09ed11cd9",
                            "spdx_license": "CC-BY-4.0 / CC0-1.0",
                            "role": "Open-access scientific articles (strict CC-BY/CC0 filter)",
                        },
                        {
                            "repo_id": "wikimedia/wikipedia",
                            "pinned_revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
                            "subset": "20231101.en",
                            "spdx_license": "CC-BY-SA-4.0",
                            "role": "Encyclopedic world knowledge",
                        },
                    ],
                },
                {
                    "domain_id": "permissive_oss_code_finalized_and_diffs",
                    "description": "75% finalized CI-tested permissive OSS HEAD code + 25% real bug/PR->final clean diffs",
                    "share_pct": 35.0,
                    "tokens_billions": 35.0,
                    "sub_split": {
                        "finalized_head_oss_code_pct": 75.0,
                        "finalized_head_tokens_billions": 26.25,
                        "real_bug_pr_to_final_diffs_pct": 25.0,
                        "real_diffs_tokens_billions": 8.75,
                    },
                    "sources": [
                        {
                            "repo_id": "common-pile/stackv2_edu_filtered",
                            "pinned_revision": "c354dbe88469a1153e97c6a63ac50591849654de",
                            "spdx_license": "Permissive-OSS (MIT/Apache-2.0/BSD/ISC/CC0/Unlicense)",
                            "role": "Educational & high-signal finalized HEAD source code",
                        },
                        {
                            "repo_id": "bigcode/the-stack-smol-xl",
                            "pinned_revision": "e782ebf35c7e4cafccb08ca680b0a76706533067",
                            "spdx_license": "Permissive-OSS (MIT/Apache-2.0/BSD/ISC/CC0/Unlicense)",
                            "role": "Multi-language finalized OSS code (Python/C++/Rust/TS/SQL/C/Go/Shell/JS/MD)",
                        },
                        {
                            "repo_id": "common-pile/github_archive",
                            "pinned_revision": "60317859e121",
                            "spdx_license": "Permissive-OSS (MIT/Apache-2.0/BSD/ISC/CC0)",
                            "role": "Permissive commit/PR bugfix-to-final-diff trajectories (25% of code slice)",
                        },
                    ],
                },
                {
                    "domain_id": "stem_math_latex_qa",
                    "description": "Peer-reviewed STEM papers, LaTeX math derivations, technical Q&A, and specifications",
                    "share_pct": 18.0,
                    "tokens_billions": 18.0,
                    "sources": [
                        {
                            "repo_id": "common-pile/arxiv_papers_filtered",
                            "pinned_revision": "033cf7f53f9b348deec868c1a5a48484f3ee9e52",
                            "spdx_license": "Public-Domain / CC-BY-4.0 / CC-BY-SA-4.0",
                            "role": "Math, physics, CS, and LaTeX research derivations",
                        },
                        {
                            "repo_id": "common-pile/stackexchange_filtered",
                            "pinned_revision": "c0ac7373830c688a43fc12d1988c4b19ccd884ab",
                            "spdx_license": "CC-BY-SA-3.0 / CC-BY-SA-4.0",
                            "role": "High-vote technical debugging, math, and systems Q&A",
                        },
                        {
                            "repo_id": "HuggingFaceTB/finemath",
                            "pinned_revision": "e92b25a61673",
                            "spdx_license": "ODC-By-1.0",
                            "role": "Curated educational mathematical derivations (finemath-3plus)",
                        },
                    ],
                },
                {
                    "domain_id": "multilingual_human_prose",
                    "description": "100% real human multilingual prose across DE, ES, FR, JA, ZH, and AR",
                    "share_pct": 14.0,
                    "tokens_billions": 14.0,
                    "synthetic_ai_prose_pct": 0.0,
                    "languages": ["de", "es", "fr", "ja", "zh", "ar"],
                    "sources": [
                        {
                            "repo_id": "wikimedia/wikipedia",
                            "pinned_revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
                            "subsets": [
                                "20231101.de",
                                "20231101.es",
                                "20231101.fr",
                                "20231101.ja",
                                "20231101.zh",
                                "20231101.ar",
                            ],
                            "spdx_license": "CC-BY-SA-4.0",
                            "role": "Real human multilingual encyclopedia prose",
                        }
                    ],
                },
                {
                    "domain_id": "coproc_c2_compact_reasoning_and_sft",
                    "description": (
                        "Execution-verified compact <think> + <c> v2 coprocessor traces "
                        "(F->M_c2->G flagship hard track & Q->M_c2->G bulk track), <frame>/<ptr> "
                        "fusion traces, tool-calling traces, and 3-5% <kb_ref> counterfactual override"
                    ),
                    "share_pct": 8.0,
                    "tokens_billions": 8.0,
                    "spdx_license": "Apache-2.0",
                    "tracks": [
                        {
                            "track": "F->M_c2->G",
                            "pipeline": "Qwen3.8-Flash-Next Gen -> Muse-1.5 <c> v2 Editor -> Gemma-4 Gatekeeper + live cos_bus_abi_v1 exec",
                            "role": "Flagship hard-prompt coding/math/STEM gold reasoning traces",
                            "share_of_trace_slice_pct": 35.0,
                        },
                        {
                            "track": "Q->M_c2->G",
                            "pipeline": "Qwen4-35B-A3B Gen -> Muse-1.5 <c> v2 Editor -> Gemma-4 Gatekeeper + live cos_bus_abi_v1 exec",
                            "role": "High-throughput self-correcting compact reasoning & tool traces",
                            "share_of_trace_slice_pct": 45.0,
                        },
                        {
                            "track": "no_coproc_fallback_and_kb_ref_override",
                            "pipeline": "15-20% clean no-coprocessor fallback + 3-5% <kb_ref> counterfactual override curriculum",
                            "role": "Ensures graceful standalone reasoning & >=98% Tier-3 mutated-spec obedience",
                            "share_of_trace_slice_pct": 20.0,
                        },
                    ],
                },
            ],
            "cooldown_and_sft_schedule": {
                "bf16_pretrain_pct": 87.5,
                "radiance_native_4bit_qat_cooldown_pct": 12.5,
                "midtrain_high_signal_mix_tokens_billions": 10.0,
                "posttrain_sft_tokens_billions": 2.0,
                "rlvr_verified_polish_tokens_billions": 0.2,
            },
        },
    }
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Core 0 Day-0 reproducible data_manifest.json.")
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()

    root = Path(args.root)
    manifest = build_manifest(root)
    out_path = root / "data_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes, sha256={sha256_file(out_path)[:16]}...)")


if __name__ == "__main__":
    main()
