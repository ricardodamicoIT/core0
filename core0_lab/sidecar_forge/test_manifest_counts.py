"""CPU regression tests for manifest accounting, independent of tokenizer files."""

import json
import struct
import tempfile
import unittest
from pathlib import Path

from core0_lab.sidecar_forge import pack_sidecar_shards as packer


class ManifestCountsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.counts = dict(train_docs=1, val_docs=1, accepted_docs=2,
                           train_tokens=8, val_tokens=4, total_tokens=12)
        self.manifest = dict(
            schema_version=packer.MANIFEST_SCHEMA_VERSION,
            domain="coding", domain_kind="coding",
            tokenizer_sha256=packer.EXPECTED_TOKENIZER_SHA256,
            vault_signatures_sha256=packer.EXPECTED_VAULT_SHA256,
            sealed_vault_overlap_rate=0.0,
            bos_token_id=packer.TOK_BOS, eos_token_id=packer.TOK_EOS,
            spdx_licenses_seen={"MIT": 2},
            train_shards=[self.shard("train", 8)],
            val_shards=[self.shard("val", 4)],
        )

    def shard(self, split, size):
        directory = self.root / split
        directory.mkdir()
        data = directory / "shard_0000.u16"
        offsets = directory / "shard_0000.doc_offsets.u64"
        tokens = [packer.TOK_BOS, *range(10, 10 + size - 2), packer.TOK_EOS]
        data.write_bytes(struct.pack(f"<{size}H", *tokens))
        offsets.write_bytes(struct.pack("<QQ", 0, size))
        return dict(
            file=data.relative_to(self.root).as_posix(),
            doc_offsets_file=offsets.relative_to(self.root).as_posix(),
            num_tokens=size, num_docs=1, bytes=size * 2, doc_offsets_bytes=16,
            sha256=packer.sha256_file(data),
            doc_offsets_sha256=packer.sha256_file(offsets),
        )

    def verify(self, counts):
        path = self.root / "shard_manifest.json"
        path.write_text(json.dumps(dict(self.manifest, counts=counts)), encoding="utf-8")
        return packer.verify_sidecar_shards(self.root)

    def test_numeric_zero_overlap(self):
        for zero in (0, 0.0):
            with self.subTest(zero=zero):
                self.manifest["sealed_vault_overlap_rate"] = zero
                receipt = self.verify(self.counts)
                self.assertTrue(receipt["verified"], receipt["errors"])

    def test_invalid_audit_fields(self):
        invalid = {"sealed_vault_overlap_rate": (False, "0", 0.01, -1, None, [], {})}
        for key, token in (("bos_token_id", packer.TOK_BOS), ("eos_token_id", packer.TOK_EOS)):
            invalid[key] = (str(token), float(token), token + 0.5, token + 1, None, [], {})
        for key, values in invalid.items():
            original = self.manifest[key]
            for value in values:
                with self.subTest(key=key, value=value):
                    self.manifest[key] = value
                    receipt = self.verify(self.counts)
                    self.assertFalse(receipt["verified"])
                    self.assertFalse(receipt["sidecar_token_stream_ok"])
                    self.assertIn(key, " ".join(receipt["errors"]))
            self.manifest[key] = original

    def test_license_occurrences(self):
        for histogram in ({"MIT": 1, "Apache-2.0": 1}, {"MIT": 2, "Apache-2.0": 1}, {"MIT": 3}):
            with self.subTest(histogram=histogram):
                self.manifest["spdx_licenses_seen"] = histogram
                receipt = self.verify(self.counts)
                self.assertTrue(receipt["verified"], receipt["errors"])

    def test_invalid_license_occurrences(self):
        for value in (True, False, 0, -1, None, "2", 2.0, 2.5, [], {}):
            with self.subTest(value=value):
                self.manifest["spdx_licenses_seen"] = {"MIT": 3, "Apache-2.0": value}
                receipt = self.verify(self.counts)
                self.assertFalse(receipt["verified"])
                self.assertFalse(receipt["sidecar_token_stream_ok"])
                self.assertIn("spdx_licenses_seen", " ".join(receipt["errors"]))

    def test_too_few_license_occurrences(self):
        self.manifest["spdx_licenses_seen"] = {"MIT": 1}
        receipt = self.verify(self.counts)
        self.assertFalse(receipt["verified"])
        self.assertFalse(receipt["sidecar_token_stream_ok"])
        self.assertIn("spdx_licenses_seen", " ".join(receipt["errors"]))

    def test_valid_totals(self):
        receipt = self.verify(self.counts)
        self.assertTrue(receipt["verified"], receipt["errors"])
        self.assertTrue(receipt["sidecar_token_stream_ok"])

    def test_invalid_counts_object(self):
        for counts in (None, [1], "invalid", True):
            with self.subTest(counts=counts):
                receipt = self.verify(counts)
                self.assertFalse(receipt["verified"])
                self.assertIn("Manifest counts", " ".join(receipt["errors"]))

    def test_invalid_field(self):
        for key, n in self.counts.items():
            for value in (True, None, str(n), float(n), n + 0.5, n + 1, -1, [], {}):
                with self.subTest(key=key, value=value):
                    receipt = self.verify({**self.counts, key: value})
                    self.assertFalse(receipt["verified"])
                    self.assertFalse(receipt["sidecar_token_stream_ok"])
                    self.assertIn(f"counts.{key}", " ".join(receipt["errors"]))

    def test_missing_field(self):
        for key in self.counts:
            with self.subTest(key=key):
                receipt = self.verify({k: v for k, v in self.counts.items() if k != key})
                self.assertFalse(receipt["verified"])
                self.assertIn(f"counts.{key}", " ".join(receipt["errors"]))
