"""CPU-only fixtures for audit_packed_overlap. Run with unittest discovery."""

import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .audit_packed_overlap import audit
else:
    from audit_packed_overlap import audit


class PackedOverlapTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "shard_manifest.json"
        self.m = {"counts": {}, "bos_token_id": 65472, "eos_token_id": 65473}
        for split in ("train", "val"):
            (self.root / split).mkdir()
        self.write("train", [[1, 2], [1, 3]], [[4]])
        self.write("val", [[2], [3]])

    def write(self, split, *shards):
        entries = self.m[split + "_shards"] = []
        prefix = "shard" if split == "train" else "val"
        for i, docs in enumerate(shards):
            stem = f"{split}/{prefix}_{i:04d}"
            tokens, offsets = bytearray(), [0]
            for doc in docs:
                tokens.extend(struct.pack("<H", 65472))
                for token in doc:
                    tokens.extend(struct.pack("<H", token))
                tokens.extend(struct.pack("<H", 65473))
                offsets.append(len(tokens) // 2)
            index = struct.pack(f"<{len(offsets)}Q", *offsets)
            (self.root / (stem + ".u16")).write_bytes(tokens)
            (self.root / (stem + ".doc_offsets.u64")).write_bytes(index)
            entries.append(dict(file=stem + ".u16", doc_offsets_file=stem + ".doc_offsets.u64",
                                num_tokens=offsets[-1], num_docs=len(docs),
                                sha256=hashlib.sha256(tokens).hexdigest(),
                                doc_offsets_sha256=hashlib.sha256(index).hexdigest()))
        for unit in ("docs", "tokens"):
            self.m["counts"][split + "_" + unit] = sum(x["num_" + unit] for x in entries)
        self.save()

    def save(self):
        self.path.write_text(json.dumps(self.m), encoding="utf-8")

    def test_distinct_and_partial_matches(self):
        r = audit(self.root)
        self.assertTrue(r["clean"])
        self.assertEqual((r["train_docs"], r["val_docs"]), (3, 2))
        self.assertEqual(r["manifest_sha256"], hashlib.sha256(self.path.read_bytes()).hexdigest())

    def test_shared_count_is_unique_not_cartesian(self):
        self.write("train", [[9], [9], [8]], [[9], [8], [7]])
        self.write("val", [[9], [8], [6]], [[9], [9]])
        r = audit(self.root)
        self.assertFalse(r["clean"])
        self.assertEqual(r["shared_unique_docs"], 2)
        self.assertEqual(r["train_duplicate_occurrences"], 3)
        self.assertEqual(r["val_duplicate_occurrences"], 2)

    def test_within_split_only(self):
        self.write("val", [[99]], [[99]])
        r = audit(self.root)
        self.assertEqual(r["shared_unique_docs"], 0)
        self.assertFalse(r["clean"])

    def test_multi_block_document(self):
        self.write("val", [[42] * 524288])
        self.assertTrue(audit(self.root)["clean"])

    def test_reject_extra_file_even_when_unlisted(self):
        (self.root / "train/extra.bin").write_bytes(b"xx")
        with self.assertRaisesRegex(ValueError, "inventory"):
            audit(self.root)

    def test_reject_orphan_from_previous_pack(self):
        # Both newly listed files have valid hashes. An old second pair is
        # still visible to readers that enumerate the directory.
        self.write("train", [[9]])
        with self.assertRaisesRegex(ValueError, "inventory"):
            audit(self.root)

    def test_reject_aliased_file(self):
        path = self.root / "val/val_0000.u16"
        target = self.root / "elsewhere"
        path.rename(target)
        path.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "regular files"):
            audit(self.root)

    def test_reject_wrong_split_and_order(self):
        self.m["train_shards"].reverse()
        self.save()
        with self.assertRaisesRegex(ValueError, "order"):
            audit(self.root)
        self.m["train_shards"].reverse()
        self.m["val_shards"][0]["file"] = "train/shard_0000.u16"
        self.save()
        with self.assertRaisesRegex(ValueError, "unexpected file"):
            audit(self.root)

    def test_reject_empty_validation(self):
        self.m["val_shards"] = []
        self.save()
        with self.assertRaisesRegex(ValueError, "nonempty"):
            audit(self.root)

    def test_reject_stale_totals(self):
        self.m["counts"]["val_docs"] += 1
        self.save()
        with self.assertRaisesRegex(ValueError, "totals"):
            audit(self.root)

    def test_reject_rehashed_offset_and_framing_errors(self):
        entry = self.m["train_shards"][0]
        path = self.root / entry["doc_offsets_file"]
        for middle in (1, 3, 99, 2**64 - 1):
            with self.subTest(middle=middle):
                raw = struct.pack("<QQQ", 0, middle, 8)
                path.write_bytes(raw)
                entry["doc_offsets_sha256"] = hashlib.sha256(raw).hexdigest()
                self.save()
                with self.assertRaisesRegex(ValueError, "boundary|EOS"):
                    audit(self.root)

    def test_reject_wrong_offset_hash(self):
        self.m["val_shards"][0]["doc_offsets_sha256"] = "0" * 64
        self.save()
        with self.assertRaisesRegex(ValueError, "digest"):
            audit(self.root)

    def test_cli_status_and_fail_closed_after_overlap(self):
        def check(status):
            script = Path(__file__).with_name("audit_packed_overlap.py")
            p = subprocess.run([sys.executable, script, self.root], capture_output=True)
            self.assertEqual(p.returncode, status, p.stderr)
            self.assertEqual(json.loads(p.stdout)["clean"], status == 0)

        check(0)
        self.write("val", [[4]])
        check(1)
        self.m["val_shards"][0]["sha256"] = "1" * 64
        self.save()
        check(2)


if __name__ == "__main__":
    unittest.main()
