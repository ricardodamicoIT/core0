# SPDX-License-Identifier: Apache-2.0
"""Run with python -m unittest core0_lab.sidecar_forge.test_shard_resume."""

import hashlib
import shutil
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core0_lab.sidecar_forge import train_sidecar_pack as trainer


class ShardResumeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "tokens"
        self.root.mkdir()
        self.first = self.root / "a.u16"
        self.second = self.root / "b.bin"
        self.first.write_bytes(struct.pack("<9H", *range(9)))
        self.second.write_bytes(struct.pack("<9H", *range(10, 19)))

    def stream(self):
        return trainer.SidecarTokenStream(
            "tokens", shard_dir=self.root, vocab_size=65536, seq_len=4,
        )

    def test_relocated_input_continues_at_same_window(self):
        original = self.stream()
        original.next_batch(2)
        state = original.state_dict()
        expected = original.next_batch(1)["token_ids"].tolist()
        self.root = Path(shutil.copytree(self.root, self.root.parent / "copy"))
        restored = self.stream()
        restored.load_state_dict(state)
        self.assertEqual(restored.next_batch(1)["token_ids"].tolist(), expected)

    def test_same_length_replacement_rejected_before_cursor_change(self):
        stream = self.stream()
        stream.next_batch(1)
        state = stream.state_dict()
        self.second.write_bytes(self.first.read_bytes())
        restored = self.stream()
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            restored.load_state_dict(state)
        self.assertEqual(restored.global_window_cursor, 0)

    def test_nested_move_with_identical_basename(self):
        state = self.stream().state_dict()
        nested = self.root / "z"
        nested.mkdir()
        self.second.rename(nested / self.second.name)
        with self.assertRaisesRegex(ValueError, "relative path"):
            self.stream().load_state_dict(state)

    def test_legacy_file_cursor_rejected(self):
        state = self.stream().state_dict()
        state.pop("shard_sha256", None)
        with self.assertRaisesRegex(ValueError, "Missing shard_sha256"):
            self.stream().load_state_dict(state)

    def test_checkpoint_does_not_rehash_or_expose_cached_dict(self):
        with patch.object(trainer, "_sha256_file", wraps=trainer._sha256_file) as digest:
            stream = self.stream()
            stream.next_batch(1)
            self.assertEqual(digest.call_count, 2)
            stream.state_dict()["shard_sha256"].clear()
            state = stream.state_dict()
            self.assertEqual(state["shard_sha256"]["a.u16"], hashlib.sha256(self.first.read_bytes()).hexdigest())
            self.assertEqual(digest.call_count, 2)
            stream.load_state_dict(state)
            self.assertEqual(digest.call_count, 4)

    def test_restore_on_existing_stream_reads_disk_again(self):
        stream = self.stream()
        state = stream.state_dict()
        self.first.write_bytes(self.second.read_bytes())
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            stream.load_state_dict(state)

    def test_matching_hashes_cannot_restore_a_stale_window_map(self):
        original = self.stream()
        original.next_batch(1)
        state = original.state_dict()
        expected = original.next_batch(1)["token_ids"].tolist()
        # Build another reader while a.u16 contains one window instead of two.
        data = self.first.read_bytes()
        short = self.root / "short.tmp"
        short.write_bytes(data[:10])
        short.replace(self.first)
        stale = self.stream()
        self.first.write_bytes(data)
        # The files now match the checkpoint exactly. The cached map would
        # silently route the next window to b.bin instead of a.u16.
        with self.assertRaisesRegex(ValueError, "size changed"):
            stale.load_state_dict(state)
        self.assertEqual(stale.global_window_cursor, 0)
        fresh = self.stream()
        fresh.load_state_dict(state)
        self.assertEqual(fresh.next_batch(1)["token_ids"].tolist(), expected)

    def test_first_snapshot_rejects_changed_inventory(self):
        stream = self.stream()
        (self.root / "extra.bin").write_bytes(self.first.read_bytes())
        with self.assertRaisesRegex(ValueError, "inventory"):
            stream.next_batch(1)
        self.assertEqual(stream.global_window_cursor, 0)

    def test_first_snapshot_rejects_growth_even_with_same_window_count(self):
        stream = self.stream()
        with self.first.open("ab") as f:
            f.write(bytes(2))
        with self.assertRaisesRegex(ValueError, "size changed"):
            stream.state_dict()

    def test_partial_uint16_rejected_before_mapping(self):
        with self.second.open("ab") as f:
            f.write(bytes(1))
        with self.assertRaisesRegex(ValueError, "odd byte"):
            self.stream()

    def test_new_file_after_construction(self):
        stream = self.stream()
        state = stream.state_dict()
        (self.root / "c.bin").write_bytes(self.first.read_bytes())
        with self.assertRaisesRegex(ValueError, "inventory"):
            stream.load_state_dict(state)
