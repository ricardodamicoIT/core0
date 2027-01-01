# SPDX-License-Identifier: Apache-2.0
"""Donor split checks using --dry-run only. No container runtime is required."""

import subprocess
import tempfile
import unittest
from pathlib import Path


class DonorSplitTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "domain pack"
        self.train = self.root / "train"
        self.val = self.root / "val"
        for path in (self.train, self.val):
            path.mkdir(parents=True)
            (path / "tokens.u16").touch()
        (self.root / "shard_manifest.json").write_text("{}", encoding="utf-8")

    def dry_run(self, path, *extra):
        script = Path(__file__).with_name("core0_donor_run.sh")
        return subprocess.run(
            ["bash", str(script), "start", "--dry-run", "--backend", "cuda",
             "--box", "coding-1.5b", "--shard-dir", str(path), *extra],
            capture_output=True, text=True, timeout=10,
        )

    def rejected(self, path, *extra):
        result = self.dry_run(path, *extra)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("training shards only", result.stderr)
        self.assertNotIn("docker run", result.stdout)

    def test_pack_root_and_validation_split(self):
        for path in (self.root, self.val, self.root.parent):
            with self.subTest(path=path):
                self.rejected(path)

    def test_validation_alias_and_token_link(self):
        alias = self.root / "alias"
        alias.symlink_to(self.val, target_is_directory=True)
        self.rejected(alias)
        (self.train / "extra.bin").symlink_to(self.val / "tokens.u16")
        self.rejected(self.train)

    def test_overlapping_replay_paths(self):
        nested = self.train / "replay"
        nested.mkdir()
        for path in (self.train, nested, self.root):
            with self.subTest(path=path):
                self.rejected(self.train, "--neg-anchor-dir", str(path))

    def test_training_and_separate_replay(self):
        replay = self.root / "train-neutral"
        replay.mkdir()
        result = self.dry_run(self.train, "--neg-anchor-dir", str(replay))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("/train:/data/shards:ro", result.stdout)
        self.assertIn("/train-neutral:/data/neg_anchor:ro", result.stdout)

    def test_nested_training_only_layout(self):
        nested = self.train / "python"
        nested.mkdir()
        (nested / "part.bin").touch()
        result = self.dry_run(self.train)
        self.assertEqual(result.returncode, 0, result.stderr)
