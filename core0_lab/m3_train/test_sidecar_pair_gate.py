"""Run with python -m unittest core0_lab.m3_train.test_sidecar_pair_gate."""

import math
import unittest
from unittest.mock import patch

import torch

from core0_lab.sidecar_forge.sidecar_force_multipliers import (
    Core0FourBlockGraft,
    _mean_per_scored_token,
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


class TestPairTokenWeighting(unittest.TestCase):
    def test_short_tail_cannot_hide_drift_or_veto_a_good_suite(self):
        counts = [9, 1]
        for means, expected, passed in (
            ([0.009, 0.001], 0.0082, False),
            ([0.001, 0.013], 0.0022, True),
        ):
            value = _mean_per_scored_token(means, counts)
            self.assertAlmostEqual(value, expected)
            for index in range(3):
                metrics = [0.0, 0.0, 0.0]
                metrics[index] = value
                self.assertEqual(_pair_suite_passes(
                    *metrics, 0.0, 0.0, max_worst_drift_nats=0.006,
                    max_clamp_sat_frac=0.015,
                ), passed)

    def test_partition_invariance_and_signed_nll(self):
        merged = _mean_per_scored_token([0.004, -0.008], [6, 2])
        split = _mean_per_scored_token([0.004, 0.004, -0.008], [1, 5, 2])
        self.assertAlmostEqual(merged, 0.001)
        self.assertAlmostEqual(split, merged)
        self.assertEqual(_mean_per_scored_token([0.006, 0.006], [7, 3]), 0.006)

    def test_invalid_denominators_and_nonfinite_values(self):
        for means, counts in (([], []), ([0.1], [1, 2]), ([0.1], [0]),
                              ([0.1], [-1]), ([math.nan], [1]), ([math.inf], [1])):
            with self.subTest(counts=counts, means=means), self.assertRaises(ValueError):
                _mean_per_scored_token(means, counts)


class TestSignedPairDrift(unittest.TestCase):
    def test_worst_nll_is_an_observed_suite_even_when_every_suite_improves(self):
        from core0_lab.m3_train.test_force_multiplier_cpu import _make_tiny_trunk_and_engram

        with torch.random.fork_rng(devices=[]):
            trunk, _ = _make_tiny_trunk_and_engram(seed=81)
            trunk.freeze_for_sidecar()
            a = Core0FourBlockGraft.create_zero_init_control(trunk, seed=91)
            b = Core0FourBlockGraft.create_zero_init_control(trunk, seed=92)
        x = torch.arange(120, 136).reshape(1, 16)
        suites = {"first": [(x, x + 1)], "second": [(x, x + 2)]}
        for deltas in ((-0.008, -0.003), (-0.003, -0.008), (-0.008, 0.002), (-0.008, 0.0)):
            # Control only the two CE readings per suite. Keep the actual pair and KL paths.
            losses = [torch.tensor(value, dtype=torch.float64)
                      for delta in deltas for value in (2.0, 2.0 + delta)]
            with self.subTest(deltas=deltas), patch(
                "core0_lab.sidecar_forge.sidecar_force_multipliers.chunked_factorized_ce_loss",
                side_effect=losses,
            ):
                result = evaluate_sidecar_pair_worst_suite_drift(trunk, a, b, suites)
                observed = [result["suites"][name]["pair_nll_drift_nats"] for name in suites]
                self.assertEqual(observed, list(deltas))
                self.assertEqual(result["worst_pair_nll_drift_nats"], max(observed))
                self.assertTrue(result["passed_multi_sidecar_gate"])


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
