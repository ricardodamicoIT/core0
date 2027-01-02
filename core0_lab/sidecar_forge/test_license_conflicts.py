"""Run with python -m unittest core0_lab.sidecar_forge.test_license_conflicts."""

import hashlib
import io
import itertools
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from core0_lab.sidecar_forge.audit_license_conflicts import audit, main


def record(label, text="a\nb"):
    return json.dumps({"text": text, "license": label})


class LicenseConflictTests(unittest.TestCase):
    def test_different_valid_labels_hold_both_orders(self):
        rows = [record("MIT"), record("Apache-2.0", " a\r\nb "), record("MIT", "a\rb")]
        for order in itertools.permutations(rows):
            self.assertEqual(audit(iter(order)), dict(
                rows=3, unique_documents=1, incomplete_documents=0,
                conflicting_documents=1, held_documents=1, held_rows=3))

    def test_missing_and_conflicting_count_once(self):
        group = [record(None), record("MIT"), record("Apache-2.0")]
        for order in itertools.permutations(group):
            counts = audit([*order, record("MIT", "a b")])
            self.assertEqual(counts, dict(
                rows=4, unique_documents=2, incomplete_documents=1,
                conflicting_documents=1, held_documents=1, held_rows=3))

    def test_equivalent_sets_and_distinct_text(self):
        counts = audit([record(["MIT", "ISC", "MIT"]), record([" ISC ", "MIT"]),
                        record("MIT", "A\nb"), record(["MIT"], "A\nb")])
        self.assertEqual(counts["unique_documents"], 2)
        self.assertEqual(counts["held_rows"], 0)

    def test_incomplete_labels(self):
        for bad in (None, "", "unknown", "NOASSERTION", "NONE", [], 3, {},
                    ["MIT", None], ["MIT", " "], ["MIT", 1]):
            with self.subTest(bad=bad):
                self.assertEqual(audit([record(bad), record("MIT")])["held_rows"], 2)
        self.assertEqual(audit(['{"text":"abc"}'])["held_documents"], 1)

    def test_no_partial_receipt_or_payload_on_error(self):
        for invalid in ("", "{}", "[]", record("MIT", "  "), b"\xff",
                        '{"text":"private","license":"MIT","license":"ISC"}'):
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                self.assertEqual(main([record("MIT", "private"), invalid]), 2)
            self.assertEqual(out.getvalue(), "")
            self.assertNotIn("private", err.getvalue())
        with self.assertRaises(ValueError):
            audit([])

    def test_snapshot_checks_withhold_valid_prefix_and_substitutions(self):
        first = (record("MIT", "private") + "\n").encode()
        second = (record("ISC", "private") + "\n").encode()
        stream = first + second
        pin = hashlib.sha256(stream).hexdigest()
        for raw, args in (
            (first, ["--expect-rows", "2"]),
            (stream, ["--expect-rows", "1"]),
            (stream, ["--expect-rows", "0"]),
            (first + first, ["--expect-sha256", pin]),
            (second + first, ["--expect-sha256", pin]),
            (stream.rstrip(), ["--expect-sha256", pin]),
            (stream, ["--expect-sha256", "a" * 63]),
            (stream, ["--expect-rows", "2", "--expect-sha256", "0" * 64]),
        ):
            out, err = io.StringIO(), io.StringIO()
            with self.subTest(args=args), redirect_stdout(out), redirect_stderr(err):
                self.assertEqual(main(io.BytesIO(raw), args), 2)
                self.assertEqual(out.getvalue(), "")
                self.assertNotIn("private", err.getvalue())

    def test_snapshot_checks_count_rows_before_deduplication(self):
        for label, status in (("MIT", 0), ("ISC", 1)):
            raw = (record("MIT") + "\r\n" + record(label)).encode()
            pin = hashlib.sha256(raw).hexdigest().upper()
            args = ["--expect-rows", "2", "--expect-sha256", pin]
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main(io.BytesIO(raw), args), status)
            counts = json.loads(out.getvalue())
            self.assertEqual(counts["rows"], 2)
            self.assertEqual(counts["unique_documents"], 1)
            self.assertNotIn(pin.lower(), out.getvalue().lower())

    def test_exit_status_and_aggregate_only_output(self):
        for label, status in (("MIT", 0), ("ISC", 1), (None, 1)):
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(main([record("MIT", "private"), record(label, "private")]), status)
            self.assertEqual(json.loads(out.getvalue())["held_rows"], 2 * status)
            self.assertNotIn("private", out.getvalue())
            self.assertNotIn("MIT", out.getvalue())


if __name__ == "__main__":
    unittest.main()
