"""Verify the recorded P0-6 policy separately from shard integrity."""

import io
import json
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from core0_lab.sidecar_forge import pack_sidecar_shards as packer


class QuarantineReceiptTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        train = self.root / "train"
        train.mkdir()
        tok = train / "shard_0000.u16"
        off = train / "shard_0000.doc_offsets.u64"
        tok.write_bytes(struct.pack("<3H", packer.TOK_BOS, 42, packer.TOK_EOS))
        off.write_bytes(struct.pack("<2Q", 0, 3))
        self.manifest = {
            "domain": "coding", "domain_kind": "coding",
            "tokenizer_sha256": packer.EXPECTED_TOKENIZER_SHA256,
            "vault_signatures_sha256": packer.EXPECTED_VAULT_SHA256,
            "sealed_vault_overlap_rate": 0.0,
            "bos_token_id": packer.TOK_BOS, "eos_token_id": packer.TOK_EOS,
            "spdx_licenses_seen": {"MIT": 1},
            "train_shards": [{
                "file": "train/" + tok.name, "doc_offsets_file": "train/" + off.name,
                "num_tokens": 3, "num_docs": 1, "bytes": 6, "doc_offsets_bytes": 16,
                "sha256": packer.sha256_file(tok), "doc_offsets_sha256": packer.sha256_file(off),
            }],
            "val_shards": [],
            "counts": {"train_tokens": 3, "train_docs": 1, "val_tokens": 0, "val_docs": 0},
        }
        # Exercise the actual file checks. Isolate the final stream read.
        self.stream = Mock()
        self.stream.return_value.next_batch.return_value = {"token_ids": SimpleNamespace(shape=(1, 2))}
        modules = patch.dict(sys.modules, {
            "core0_lab.sidecar_forge.train_sidecar_pack": SimpleNamespace(SidecarTokenStream=self.stream),
        })
        modules.start()
        self.addCleanup(modules.stop)

    def verify(self, *flags):
        return self.verify_json(json.dumps(self.manifest), *flags)

    def verify_json(self, raw, *flags):
        (self.root / "shard_manifest.json").write_text(raw, encoding="utf-8")
        out = io.StringIO()
        with redirect_stdout(out):
            rc = packer.main(["--verify-only", str(self.root), *flags])
        return rc, json.loads(out.getvalue())

    def test_strict_accepts_explicit_false(self):
        self.manifest["allow_stranger_domain"] = False
        rc, result = self.verify("--require-quarantine")
        self.assertEqual(rc, 0, result)
        self.assertIs(result["quarantine_declared_enabled"], True)
        self.assertTrue(result["quarantine_required"])
        self.stream.assert_called_once()

    def test_strict_rejects_missing_or_ambiguous_declarations_before_stream(self):
        for fields in [{}] + [
            {"allow_stranger_domain": x} for x in (True, None, 0, 1, "false", [], {})
        ]:
            with self.subTest(fields=fields):
                self.manifest.pop("allow_stranger_domain", None)
                self.manifest.update(fields)
                rc, result = self.verify("--require-quarantine")
                self.assertEqual(rc, 1)
                self.assertFalse(result["verified"])
                self.assertIn("allow_stranger_domain", result["errors"][0])
        self.stream.assert_not_called()

    def test_default_reports_unknown_and_disabled_without_changing_policy(self):
        rc, result = self.verify()
        self.assertEqual(rc, 0)
        self.assertIsNone(result["quarantine_declared_enabled"])
        self.manifest["allow_stranger_domain"] = True
        rc, result = self.verify()
        self.assertEqual(rc, 0)
        self.assertIs(result["quarantine_declared_enabled"], False)

    def test_strict_does_not_override_other_checks(self):
        self.manifest.update(allow_stranger_domain=False, sealed_vault_overlap_rate=0.01)
        rc, result = self.verify("--require-quarantine")
        self.assertEqual(rc, 1)
        self.assertIn("sealed_vault_overlap_rate", result["errors"][0])
        self.stream.assert_not_called()

    def test_overlap_requires_a_numeric_zero(self):
        for value in (False, True, "0", "0.0", None, [], {}, 1e-30):
            with self.subTest(value=value):
                self.manifest["sealed_vault_overlap_rate"] = value
                rc, result = self.verify()
                self.assertEqual(rc, 1)
                self.assertFalse(result["verified"])
                self.assertIn("sealed_vault_overlap_rate", result["errors"][0])
        self.stream.assert_not_called()

    def test_invalid_overlap_literals_fail_before_stream(self):
        self.manifest["allow_stranger_domain"] = False
        key = '"sealed_vault_overlap_rate": '
        raw = json.dumps(self.manifest)
        self.assertIn(key + "0.0", raw)
        for literal in ("1e-500", "-1e-500", "1e500", "NaN", "Infinity", "-Infinity"):
            with self.subTest(literal=literal):
                rc, result = self.verify_json(
                    raw.replace(key + "0.0", key + literal), "--require-quarantine"
                )
                self.assertEqual(rc, 1)
                self.assertFalse(result["verified"])
                json.dumps(result, allow_nan=False)
        self.stream.assert_not_called()

    def test_numeric_zero_remains_valid(self):
        for value in (0, 0.0, -0.0):
            with self.subTest(value=value):
                self.manifest["sealed_vault_overlap_rate"] = value
                rc, result = self.verify()
                self.assertEqual(rc, 0, result)
                self.assertTrue(result["sidecar_token_stream_ok"])

    def test_malformed_manifest_is_reported(self):
        self.manifest = []
        rc, result = self.verify("--require-quarantine")
        self.assertEqual(rc, 1)
        self.assertIn("JSON object", result["errors"][0])
        self.stream.assert_not_called()

    def test_duplicate_keys_cannot_hide_policy_or_shard_conflicts(self):
        self.manifest["allow_stranger_domain"] = False
        raw = json.dumps(self.manifest)
        for name, prefix in [
            ("allow_stranger_domain", '"allow_stranger_domain": true'),
            ("sealed_vault_overlap_rate", '"sealed_vault_overlap_rate": 0.5'),
            ("num_tokens", '"num_tokens": 999'),
            ("sha256", r'"sha\u003256": "other"'),
            ("MIT", '"MIT": 1'),
        ]:
            # The last value is valid in each case. A last-key-wins reader would pass.
            key = json.dumps(name) + ":"
            self.assertEqual(raw.count(key), 1)
            ambiguous = raw.replace(key, prefix + ", " + key)
            for flags in ((), ("--require-quarantine",)):
                with self.subTest(key=name, flags=flags):
                    rc, result = self.verify_json(ambiguous, *flags)
                    self.assertEqual(rc, 1)
                    self.assertFalse(result["verified"])
                    self.assertIn(f"Duplicate manifest key: {name!r}", result["errors"][0])
        self.stream.assert_not_called()

    def test_conflicting_options(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            self.verify("--require-quarantine", "--allow-stranger-domain")
        self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
