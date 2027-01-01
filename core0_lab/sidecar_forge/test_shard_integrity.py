"""Exercise shard integrity checks before decoding offsets or mapping token files."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core0_lab.sidecar_forge import pack_sidecar_shards as pack


class ShardIntegrityTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        writer = pack.AtomicShardWriter(
            out_root=self.root, subdir="train", prefix="shard", shard_tokens=128
        )
        writer.add_doc_tokens([pack.TOK_BOS, 12, 34, pack.TOK_EOS])
        self.entry = writer.finalize()[0]
        self.tokens = self.root / self.entry["file"]
        self.offsets = self.root / self.entry["doc_offsets_file"]
        self.manifest = {
            "domain": "coding",
            "domain_kind": "coding",
            "tokenizer_sha256": pack.EXPECTED_TOKENIZER_SHA256,
            "vault_signatures_sha256": pack.EXPECTED_VAULT_SHA256,
            "sealed_vault_overlap_rate": 0.0,
            "spdx_licenses_seen": {"MIT": 1},
            "bos_token_id": pack.TOK_BOS,
            "eos_token_id": pack.TOK_EOS,
            "counts": {"train_tokens": 4, "train_docs": 1, "val_docs": 0, "val_tokens": 0},
            "train_shards": [self.entry],
            "val_shards": [],
        }

    def verify(self):
        (self.root / "shard_manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")
        return pack.verify_sidecar_shards(self.root)

    def assert_rejected_before_decode(self, reason):
        with patch.object(pack.np, "fromfile", side_effect=AssertionError("decoded offsets")), \
             patch.object(pack.np, "memmap", side_effect=AssertionError("mapped tokens")):
            result = self.verify()
        self.assertFalse(result["verified"])
        self.assertFalse(result["sidecar_token_stream_ok"])
        self.assertTrue(any(reason in e for e in result["errors"]), result)
        self.assertEqual(result["train_tokens"], 0)

    def test_valid_pair(self):
        result = self.verify()
        self.assertTrue(result["verified"], result)
        self.assertTrue(result["sidecar_token_stream_ok"])
        self.assertEqual(result["train_tokens"], 4)

    def test_empty_and_truncated_tokens(self):
        original = self.tokens.read_bytes()
        for length in (0, 3, 6):
            with self.subTest(length=length):
                self.tokens.write_bytes(original[:length])
                self.assert_rejected_before_decode("byte length")

    def test_truncated_offsets(self):
        self.offsets.write_bytes(self.offsets.read_bytes()[:-1])
        self.assert_rejected_before_decode("byte length")

    def test_same_size_corruption(self):
        for path in (self.tokens, self.offsets):
            with self.subTest(path=path.name):
                original = path.read_bytes()
                path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
                self.assert_rejected_before_decode("SHA-256 mismatch")
                path.write_bytes(original)

    def test_missing_digest(self):
        for key in ("sha256", "doc_offsets_sha256"):
            with self.subTest(key=key), patch.dict(self.entry):
                del self.entry[key]
                self.assert_rejected_before_decode("SHA-256 mismatch")

    def test_invalid_counts_and_sizes(self):
        for key in ("num_tokens", "num_docs", "bytes", "doc_offsets_bytes"):
            for bad in (-1, True, 1.5, "4", None):
                with self.subTest(key=key, bad=bad), patch.dict(self.entry, {key: bad}):
                    self.assert_rejected_before_decode("non-negative integer")

    def test_out_of_range_interior_offset_with_matching_hash(self):
        self.offsets.write_bytes(pack.np.array([0, 2**63, 4], dtype="<u8").tobytes())
        self.entry.update(num_docs=2, doc_offsets_bytes=24,
                          doc_offsets_sha256=pack.sha256_file(self.offsets))
        self.manifest["counts"]["train_docs"] = 2
        with patch.object(pack.np, "memmap", side_effect=AssertionError("mapped tokens")):
            result = self.verify()
        self.assertFalse(result["verified"])
        self.assertTrue(any("offset outside" in e for e in result["errors"]), result)


if __name__ == "__main__":
    unittest.main()
