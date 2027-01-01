# SPDX-License-Identifier: Apache-2.0
"""Run with python -m unittest core0_lab.sidecar_forge.test_single_pass_domain."""

import tempfile
import unittest
from pathlib import Path

from core0_lab.sidecar_forge import train_sidecar_pack as trainer


class SinglePassDomainTest(unittest.TestCase):
    def test_opt_in(self):
        parser = trainer.build_arg_parser()
        args = ["--output-dir", "unused"]
        self.assertFalse(parser.parse_args(args).single_pass_domain)
        self.assertTrue(parser.parse_args(args + ["--single-pass-domain"]).single_pass_domain)

    def test_matches_stepwise_replay_schedule(self):
        for ratio in (0.0, 0.125, 0.30, 0.99, 1.0):
            for accumulation in (1, 3, 8, 25):
                reads = 0
                for step in range(201):
                    self.assertEqual(trainer._domain_microbatches(step, accumulation, ratio), reads)
                    for mb in range(accumulation):
                        index = step * accumulation + mb
                        if (index * 37) % 100 >= round(ratio * 100):
                            reads += 1

    def test_exact_fit_and_resume(self):
        # Step 1 needs 40 domain windows and step 2 needs 48 more.
        # Use the real file reader with a short sequence for a small fixture.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.u16").write_bytes(bytes(2 * (44 * 4 + 1)))
            (root / "b.bin").write_bytes(bytes(2 * (44 * 4 + 1)))
            for rank in range(4):
                stream = trainer.SidecarTokenStream(
                    "coding", shard_dir=root, vocab_size=65536,
                    seq_len=4, rank=rank, world_size=4,
                )
                trainer._check_domain_budget(stream, 0, 2, 2, 8, 0.30)
                for _ in range(5):
                    stream.next_batch(2)
                saved = stream.state_dict()
                trainer._check_domain_budget(stream, 1, 2, 2, 8, 0.30)
                with self.assertRaisesRegex(ValueError, "without reuse"):
                    trainer._check_domain_budget(stream, 1, 3, 2, 8, 0.30)
                self.assertEqual(stream.state_dict(), saved)
                for _ in range(6):
                    stream.next_batch(2)
                trainer._check_domain_budget(stream, 2, 2, 2, 8, 0.30)
                self.assertEqual(stream.global_window_cursor, 88 + rank)

    def test_indivisible_tail_and_invalid_cursor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tail.u16").write_bytes(bytes(2 * (87 * 4 + 1)))
            stream = trainer.SidecarTokenStream(
                "coding", shard_dir=root, vocab_size=65536,
                seq_len=4, rank=2, world_size=4,
            )
            with self.assertRaisesRegex(ValueError, "88 domain windows"):
                trainer._check_domain_budget(stream, 0, 2, 2, 8, 0.30)
            for _ in range(5):
                stream.next_batch(2)
            stream.global_window_cursor = 40
            with self.assertRaisesRegex(ValueError, "cursor mismatch"):
                trainer._check_domain_budget(stream, 1, 1, 2, 8, 0.30)
            stream.global_window_cursor = 42
            stream.batches_served = 0
            with self.assertRaisesRegex(ValueError, "cursor mismatch"):
                trainer._check_domain_budget(stream, 1, 1, 2, 8, 0.30)
