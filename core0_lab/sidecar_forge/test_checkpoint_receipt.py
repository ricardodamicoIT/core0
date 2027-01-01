# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the trusted local sidecar checkpoint pair."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from core0_lab.sidecar_forge import train_sidecar_pack as trainer


class CheckpointReceiptTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.state = self.root / "trainer_state.pt"
        self.metadata = self.root / "metadata.json"
        fields = dict(schema_version="sidecar_forge_ckpt_v1", pack_name="test",
                      optimizer_kind="adamw", world_size=1, global_step=7,
                      total_tokens=64, qat_active=False)
        trainer.save_atomic_checkpoint(self.state, dict(fields, sample=torch.arange(3)))
        self.meta = dict(fields, trainer_state_file=self.state.name,
                         trainer_state_bytes=self.state.stat().st_size,
                         trainer_state_sha256=hashlib.sha256(self.state.read_bytes()).hexdigest())
        self.write_meta()

    def write_meta(self, **changes):
        self.metadata.write_text(json.dumps({**self.meta, **changes}), encoding="utf-8")

    def assert_blocked(self):
        with patch.object(trainer, "load_atomic_checkpoint") as loader:
            with self.assertRaises(ValueError):
                trainer.load_sidecar_atomic_checkpoint(
                    self.root, sidecar=Mock(), optimizer=Mock(), optimizer_kind="adamw",
                    pack_name="test", pack_cfg=Mock(), tier2_engram=None,
                    domain_stream=Mock(), neg_stream=Mock(), reg_generator=torch.Generator(),
                    device=torch.device("cpu"), rank=0, world_size=1,
                )
            loader.assert_not_called()

    def test_valid_pair(self):
        state = trainer._load_verified_sidecar_state(self.root)
        self.assertEqual(state["sample"].tolist(), [0, 1, 2])

    def test_truncated_state(self):
        self.state.write_bytes(self.state.read_bytes()[:-1])
        self.assert_blocked()

    def test_same_size_corruption(self):
        data = bytearray(self.state.read_bytes())
        data[len(data) // 2] ^= 1
        self.state.write_bytes(data)
        self.assert_blocked()

    def test_missing_or_invalid_metadata(self):
        self.metadata.unlink()
        self.assert_blocked()
        self.metadata.write_text("{", encoding="utf-8")
        self.assert_blocked()
        for key, value in (("trainer_state_file", "other.pt"), ("trainer_state_sha256", None),
                           ("trainer_state_bytes", -1), ("schema_version", "unknown")):
            with self.subTest(key=key):
                self.write_meta(**{key: value})
                self.assert_blocked()

    def test_missing_state(self):
        self.state.unlink()
        self.assert_blocked()

    def test_stale_step(self):
        self.write_meta(global_step=6)
        with self.assertRaisesRegex(ValueError, "global_step"):
            trainer._load_verified_sidecar_state(self.root)

    def test_replacement_after_hash_does_not_switch_files(self):
        original = trainer.load_atomic_checkpoint

        def replace_then_load(source, **kwargs):
            self.state.rename(self.root / "previous.pt")
            self.state.write_bytes(b"incomplete")
            return original(source, **kwargs)

        with patch.object(trainer, "load_atomic_checkpoint", side_effect=replace_then_load):
            self.test_valid_pair()
