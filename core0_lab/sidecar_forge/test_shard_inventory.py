# SPDX-License-Identifier: Apache-2.0
"""Run with python -m unittest core0_lab.sidecar_forge.test_shard_inventory."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from core0_lab.sidecar_forge import pack_sidecar_shards as pack


class ShardInventoryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = {
            "domain": "coding", "domain_kind": "coding",
            "tokenizer_sha256": pack.EXPECTED_TOKENIZER_SHA256,
            "vault_signatures_sha256": pack.EXPECTED_VAULT_SHA256,
            "sealed_vault_overlap_rate": 0.0, "spdx_licenses_seen": {"MIT": 2},
            "bos_token_id": pack.TOK_BOS, "eos_token_id": pack.TOK_EOS,
            "counts": {},
        }
        for split, prefix in (("train", "shard"), ("val", "val")):
            writer = pack.AtomicShardWriter(
                out_root=self.root, subdir=split, prefix=prefix, shard_tokens=128,
            )
            writer.add_doc_tokens([pack.TOK_BOS, 12, 34, pack.TOK_EOS])
            self.manifest[split + "_shards"] = writer.finalize()
            self.manifest["counts"][split + "_tokens"] = 4
            self.manifest["counts"][split + "_docs"] = 1
        self.shard = self.root / self.manifest["train_shards"][0]["file"]

    def verify(self):
        (self.root / "shard_manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")
        return pack.verify_sidecar_shards(self.root)

    def assert_rejected(self):
        receipt = self.verify()
        self.assertFalse(receipt["verified"], receipt)
        self.assertFalse(receipt["sidecar_token_stream_ok"])
        self.assertIn("Shard inventory mismatch", str(receipt["errors"]))

    def test_clean_output(self):
        receipt = self.verify()
        self.assertTrue(receipt["verified"], receipt)

    def two_shards(self, split):
        writer = pack.AtomicShardWriter(
            out_root=self.root, subdir=split,
            prefix="shard" if split == "train" else "val", shard_tokens=4,
        )
        for token in (11, 22):
            writer.add_doc_tokens([pack.TOK_BOS, token, 34, pack.TOK_EOS])
        entries = writer.finalize()
        self.assertEqual(len(entries), 2)
        self.manifest[split + "_shards"] = entries
        self.manifest["counts"][split + "_tokens"] = 8
        self.manifest["counts"][split + "_docs"] = 2
        self.manifest["spdx_licenses_seen"]["MIT"] += 1
        return entries

    def test_ordered_pairs_with_legacy_bin_and_no_index(self):
        entries = self.two_shards("train")
        for entry in entries:
            path = self.root / entry["file"]
            renamed = path.rename(path.with_suffix(".bin"))
            entry["file"] = str(renamed.relative_to(self.root))
            entry.pop("shard_index")
        receipt = self.verify()
        self.assertTrue(receipt["verified"], receipt)

    def test_reversed_manifest_even_when_renumbered(self):
        entries = self.two_shards("train")
        entries.reverse()
        for idx, entry in enumerate(entries):
            entry["shard_index"] = idx
        self.assert_rejected()

    def test_equal_offsets_do_not_allow_crossed_pairs(self):
        first, second = self.two_shards("val")
        self.assertEqual(first["doc_offsets_sha256"], second["doc_offsets_sha256"])
        key = "doc_offsets_file"
        first[key], second[key] = second[key], first[key]
        self.assert_rejected()

    def test_invalid_declared_index(self):
        for value in (False, 0.0, "0", None, -1, 1):
            with self.subTest(value=value):
                self.manifest["train_shards"][0]["shard_index"] = value
                self.assert_rejected()

    def test_unlisted_files(self):
        for rel in ("train/z.bin", "train/stale.u16", "val/unused.u16", "train/tokens.tmp"):
            with self.subTest(rel=rel):
                extra = self.root / rel
                extra.write_bytes(self.shard.read_bytes())
                try:
                    self.assert_rejected()
                finally:
                    extra.unlink()

    def test_nested_shard(self):
        nested = self.root / "train" / "old"
        nested.mkdir()
        (nested / "extra.bin").write_bytes(self.shard.read_bytes())
        self.assert_rejected()

    def test_linked_shard(self):
        target = self.shard.rename(self.root / "other.u16")
        self.shard.symlink_to(target)
        self.assert_rejected()

    def test_hard_link(self):
        os.link(self.shard, self.root / "alias")
        self.assert_rejected()

    def test_duplicate(self):
        self.manifest["train_shards"] *= 2
        self.assert_rejected()

    def test_wrong_split(self):
        self.manifest["val_shards"] = self.manifest["train_shards"]
        self.assert_rejected()

    def test_missing_offsets(self):
        (self.root / self.manifest["train_shards"][0]["doc_offsets_file"]).unlink()
        self.assert_rejected()
