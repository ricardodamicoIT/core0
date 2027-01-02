"""Run with python -m unittest core0_lab.sidecar_forge.test_tournament_drift."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from core0_lab.sidecar_forge.audit_tournament_drift import check, main


class DriftTest(unittest.TestCase):
    def run_cli(self, text, roster=("a", "b")):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            status = main(io.StringIO(text), roster)
        return status, out.getvalue()

    def test_pair_only_regression_hidden_by_mean(self):
        status, out = self.run_cli('{"solo":{"a":0,"b":0},"pair":{"a":0,"b":0.007}}')
        self.assertEqual(status, 1)
        report = json.loads(out)
        self.assertFalse(report["drift_pass"])
        self.assertEqual(report["modes"]["pair"]["vetoed_suites"], ["b"])
        self.assertEqual(report["modes"]["solo"]["vetoed_suites"], [])

    def test_strict_cutoff_in_either_mode(self):
        for mode in ("solo", "pair"):
            for value, status in (("0.0059999999999999999999", 0),
                                  ("6e-3", 1), ("0.0060000000000000000001", 1)):
                text = '{"solo":{"a":0},"pair":{"a":0}}'
                text = text.replace('"' + mode + '":{"a":0', '"' + mode + '":{"a":' + value)
                self.assertEqual(self.run_cli(text, ["a"])[0], status)

    def test_ties_report_all_worst_suites(self):
        raw = '{"pair":{"b":0.009,"a":0.009},"solo":{"a":0.003,"b":0.001}}'
        pair = check(io.StringIO(raw), ["b", "a"])["modes"]["pair"]
        self.assertEqual(pair["worst_suites"], ["a", "b"])
        self.assertEqual(pair["vetoed_suites"], ["a", "b"])

    def test_fail_closed_on_incomplete_or_ambiguous_coverage(self):
        valid = '{"solo":{"a":0},"pair":{"a":0}}'
        for roster in ([], ["a", "a"], ["a", "b"], [" a"]):
            self.assertEqual(self.run_cli(valid, roster), (2, ""))
        for raw in ('{"solo":{"a":0}}', '{"pair":{"a":0}}',
                    '{"solo":{"a":0},"pair":{"b":0}}',
                    '{"solo":{"a":0},"pair":{"a":0,"b":0}}',
                    '{"solo":{"a":0.01,"a":0},"pair":{"a":0}}',
                    '{"solo":{"a":0.01},"solo":{"a":0},"pair":{"a":0}}'):
            self.assertEqual(self.run_cli(raw, ["a"]), (2, ""))

    def test_bad_values_emit_no_partial_report(self):
        for value in ("null", "true", "NaN", "Infinity", "-0.001", '"0.003"', "[]"):
            data = '{"solo":{"a":0},"pair":{"a":' + value + '}}'
            self.assertEqual(self.run_cli(data, ["a"]), (2, ""))


if __name__ == "__main__":
    unittest.main()
