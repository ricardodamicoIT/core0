"""Run with python -m unittest core0_lab.m3_train.test_sidecar_pair_gate."""

import math
import unittest

import torch

from core0_lab.sidecar_forge.sidecar_force_multipliers import (
    _pair_suite_passes,
    evaluate_sidecar_pair_worst_suite_drift,
)


class TestPairThresholds(unittest.TestCase):
    def check_gate(self, a=0.001, b=0.002, pair=0.003, dnll=-0.001, sat=0.01,
                   kl_limit=0.006, sat_limit=0.015):
        return _pair_suite_passes(
            a, b, pair, dnll, sat,
            max_worst_drift_nats=kl_limit, max_clamp_sat_frac=sat_limit,
        )

    def test_strict_boundaries_before_display_rounding(self):
        for field, limit in (("a", 0.006), ("b", 0.006), ("pair", 0.006), ("sat", 0.015)):
            with self.subTest(field=field):
                self.assertTrue(self.check_gate(**{field: math.nextafter(limit, 0.0)}))
                self.assertFalse(self.check_gate(**{field: limit}))
                self.assertFalse(self.check_gate(**{field: math.nextafter(limit, 1.0)}))

    def test_nonfinite_measurements_and_limits(self):
        for field in ("a", "b", "pair", "dnll", "sat", "kl_limit", "sat_limit"):
            for value in (math.inf, -math.inf, math.nan):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    self.check_gate(**{field: value})

    def test_custom_limits(self):
        self.assertTrue(self.check_gate(pair=0.007, kl_limit=0.008))
        self.assertFalse(self.check_gate(sat_limit=0.01))
        for kwargs in ({"sat": -0.01}, {"sat": 1.1}, {"sat_limit": 0}, {"kl_limit": 0}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                self.check_gate(**kwargs)


class TestEmptyPairEvaluation(unittest.TestCase):
    def test_missing_evidence_and_mode_restoration(self):
        trunk = torch.nn.Identity()
        a, b = torch.nn.Identity().eval(), torch.nn.Identity()
        x = torch.zeros((1, 4), dtype=torch.long)
        ignored = torch.full_like(x, -100)
        for suites in ({}, {"empty": []}, {"masked": [(x, ignored)]}):
            with self.subTest(suites=list(suites)):
                with self.assertRaisesRegex(ValueError, "at least one|no scored tokens"):
                    evaluate_sidecar_pair_worst_suite_drift(trunk, a, b, suites)
                self.assertEqual((trunk.training, a.training, b.training), (True, False, True))


if __name__ == "__main__":
    unittest.main()
