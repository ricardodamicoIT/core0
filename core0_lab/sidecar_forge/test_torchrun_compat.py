# SPDX-License-Identifier: Apache-2.0
"""Exercise the donor's in-container torchrun adapter without Docker or GPUs."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
ADAPTER = HERE / "torchrun_compat.sh"
FAKE = r"""#!/usr/bin/env bash
set -eu
if [[ "$#" == 1 && "$1" == --help ]]; then
    printf '%s\n' "$USAGE"
    exit "$PROBE_RC"
fi
printf '%s\0' "$@" >> "$RECORD"
exit "$TRAIN_RC"
"""


class TorchrunCompatTests(unittest.TestCase):
    def check_launch(self, usage, option=None, *, probe_rc=0, train_rc=0):
        args = ["--standalone", "--nproc_per_node=4", "train.py",
                "--pack-name", "literal $input *", "--output-dir", "run 1", ""]
        with tempfile.TemporaryDirectory() as tmp:
            runner = Path(tmp) / "torchrun"
            runner.write_text(FAKE, encoding="utf-8")
            runner.chmod(0o700)
            record = Path(tmp) / "arguments"
            env = dict(PATH=tmp + os.pathsep + os.defpath, USAGE=usage,
                       RECORD=str(record), PROBE_RC=str(probe_rc),
                       TRAIN_RC=str(train_rc))
            result = subprocess.run(["bash", str(ADAPTER), *args], env=env,
                                    capture_output=True, timeout=10)
            if probe_rc:
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(record.exists())
                return
            self.assertEqual(result.returncode, train_rc, result.stderr)
            expected = ([option, "300"] if option else []) + args
            self.assertEqual(record.read_bytes(), b"".join(
                os.fsencode(arg) + b"\0" for arg in expected
            ))

    def test_legacy(self):
        self.check_launch("usage: torchrun [--standalone] [--nnodes NNODES]")

    def test_timeout_supported(self):
        self.check_launch("usage: torchrun [--shutdown-timeout SECONDS]",
                          "--shutdown-timeout")

    def test_underscore_alias_only(self):
        self.check_launch("  --shutdown_timeout=TIMEOUT", "--shutdown_timeout")

    def test_prefer_hyphen_when_both_exist(self):
        self.check_launch("  --shutdown_timeout T, --shutdown-timeout T",
                          "--shutdown-timeout")

    def test_longer_option_is_not_a_match(self):
        self.check_launch("  --shutdown-timeout-ms MS")

    def test_help_failure_prevents_launch(self):
        self.check_launch("  --shutdown-timeout SEC", probe_rc=2)

    def test_training_failure_never_retries(self):
        self.check_launch("  --shutdown-timeout SEC", "--shutdown-timeout",
                          train_rc=42)


if __name__ == "__main__":
    unittest.main()
