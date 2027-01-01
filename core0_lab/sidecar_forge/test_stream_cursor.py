# SPDX-License-Identifier: Apache-2.0
"""Run with python -m unittest core0_lab.sidecar_forge.test_stream_cursor."""

import struct
import tempfile
import unittest
from pathlib import Path

from core0_lab.sidecar_forge.train_sidecar_pack import SidecarTokenStream


class StreamCursorTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        # Four length-4 windows per shard, with one extra target token.
        for i in range(2):
            values = range(20 * i, 20 * i + 17)
            (self.root / f"{i}.u16").write_bytes(struct.pack("<17H", *values))

    def stream(self, rank=2):
        return SidecarTokenStream(
            "coding", shard_dir=self.root, vocab_size=65536,
            seq_len=4, rank=rank, world_size=4,
        )

    def test_exact_resume_for_all_ranks_across_shards_and_wrap(self):
        for rank in range(4):
            original = self.stream(rank)
            for batch_size in (1, 2, 3, 1):
                restored = self.stream(rank)
                restored.load_state_dict(original.state_dict())
                self.assertEqual(
                    restored.next_batch(batch_size)["token_ids"].tolist(),
                    original.next_batch(batch_size)["token_ids"].tolist(),
                )
                self.assertEqual(restored.state_dict(), original.state_dict())

    def test_legacy_cursor_without_geometry(self):
        reader = self.stream()
        reader.next_batch(2)
        state = reader.state_dict()
        for key in ("rank", "world_size", "seq_len"):
            state.pop(key, None)
        restored = self.stream()
        restored.load_state_dict(state)
        self.assertEqual(restored.state_dict(), reader.state_dict())

    def test_reject_corrupt_state_before_mutating_a_live_reader(self):
        source = self.stream()
        source.next_batch(2)
        state = source.state_dict()
        target = self.stream()
        target.next_batch(1)
        before = target.state_dict()
        for key, bad in (
            ("global_window_cursor", -2), ("global_window_cursor", 8),
            ("global_window_cursor", 14), ("global_window_cursor", 10.0),
            ("global_window_cursor", "10"), ("global_window_cursor", None),
            ("file_idx", 3), ("file_idx", True), ("window_idx", 3),
            ("batches_served", 0), ("batches_served", 3),
            ("batches_served", "invalid"), ("rank", 0), ("world_size", 2),
            ("seq_len", 8), ("num_files", 1), ("name", "different"),
        ):
            with self.subTest(key=key, bad=bad):
                with self.assertRaises(ValueError):
                    target.load_state_dict({**state, key: bad})
                self.assertEqual(target.state_dict(), before)

    def test_legacy_wrong_rank_is_detected(self):
        source = self.stream(rank=0)
        source.next_batch(2)
        state = source.state_dict()
        state.pop("rank", None)
        with self.assertRaises(ValueError):
            self.stream(rank=2).load_state_dict(state)
