# SPDX-License-Identifier: Apache-2.0
"""Inventory-only tests. No replay shards or checkpoint data are needed."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from core0_lab.m3_train.verify_pilot_anchor import (
    MANIFEST, PREFIX, check_inventory, parse_manifest, verify,
)


class AnchorInventoryTest(unittest.TestCase):
    def setUp(self):
        self.name = "universal_core_shard_0000.u16"
        self.off = "universal_core_shard_0000.doc_offsets.u64"
        self.observed = {
            MANIFEST: {"bytes": 512, "sha256": "a" * 64},
            self.name: {"bytes": 20, "sha256": "b" * 64},
            self.off: {"bytes": 16, "sha256": "c" * 64},
        }
        self.files = {PREFIX + name: dict(record) for name, record in self.observed.items()}
        self.bundle = {"files": self.files, "neg_anchor_tokens": 10}
        self.row = dict(self.observed[self.name], file=self.name, tokens=10,
                        doc_offsets_file=self.off)
        self.anchor = {"target_max_tokens": 8, "actual_tokens": 10,
                       "num_shards": 1, "shards": [self.row]}

    def check(self):
        return check_inventory(self.bundle, self.anchor, self.observed)

    def test_whole_shard_overshoot_and_separate_holdout(self):
        self.files["dev_locked_eval/prose.u16"] = {}
        self.assertEqual(self.check(), {"tokens": 10, "shards": 1})

    def test_optional_offsets(self):
        self.row["doc_offsets_file"] = None
        del self.files[PREFIX + self.off], self.observed[self.off]
        self.assertEqual(self.check()["tokens"], 10)

    def test_extra_even_when_outer_manifest_lists_it(self):
        self.observed["extra.bin"] = dict(self.observed[self.name])
        self.files[PREFIX + "extra.bin"] = dict(self.observed[self.name])
        with self.assertRaisesRegex(ValueError, "unreferenced"):
            self.check()

    def test_missing_offset(self):
        del self.observed[self.off]
        with self.assertRaisesRegex(ValueError, "file set"):
            self.check()

    def test_substituted_same_size_file(self):
        self.observed[self.name]["sha256"] = "d" * 64
        with self.assertRaisesRegex(ValueError, "digest"):
            self.check()

    def test_repeated_shard(self):
        self.anchor.update(shards=[self.row, self.row], num_shards=2, actual_tokens=20)
        self.bundle["neg_anchor_tokens"] = 20
        with self.assertRaisesRegex(ValueError, "repeated"):
            self.check()

    def test_invalid_counts(self):
        for obj, key, value in ((self.row, "tokens", 9), (self.row, "bytes", 19),
                                (self.anchor, "num_shards", True),
                                (self.anchor, "actual_tokens", 8),
                                (self.bundle, "neg_anchor_tokens", 12)):
            with self.subTest(key=key):
                original = obj[key]
                obj[key] = value
                with self.assertRaises(ValueError):
                    self.check()
                obj[key] = original

    def test_duplicate_json_key(self):
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            parse_manifest(b'{"schema_version":"a","schema_version":"b"}', "b")

    def test_reject_symlink_before_reading_anchor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outer = json.dumps({"schema_version": "core0_hf_pilot_bundle_v1"}).encode()
            (root / "bundle_sha256.json").write_bytes(outer)
            (root / PREFIX).symlink_to(root, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "untrusted bundle digest"):
                verify(root, "0" * 64)
            with self.assertRaisesRegex(ValueError, "invalid anchor directory"):
                verify(root, hashlib.sha256(outer).hexdigest())


if __name__ == "__main__":
    unittest.main()
