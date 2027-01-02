# SPDX-License-Identifier: Apache-2.0
"""Standard library tests. No model, training data or accelerator required."""

import json
import unittest

if __package__:
    from .audit_sidecar_replay import PilotPlan, audit
else:
    from audit_sidecar_replay import PilotPlan, audit


GEOMETRY = dict(world_size=2, micro_batch_size=1, seq_len=64, grad_accum_steps=8)
PLAN = dict(**GEOMETRY, neg_anchor_ratio=0.25)


def metric(step, neg, cumulative):
    return dict(
        **GEOMETRY, step=step, domain_tokens=(8 - neg) * 128,
        neg_anchor_tokens=neg * 128, total_tokens=step * 1024,
        total_domain_tokens=(step * 8 - cumulative) * 128,
        total_neg_anchor_tokens=cumulative * 128,
        replay_ratio=round(neg / 8, 6),
        cumulative_replay_ratio=round(cumulative / (step * 8), 6),
    )


def lines(*rows):
    return (json.dumps(row) + "\n" for row in rows)


def metadata():
    return dict(schema_version="sidecar_forge_ckpt_v1", global_step=2,
                world_size=2, total_tokens=2048, telemetry=metric(2, 2, 5))


class ReplayAuditTests(unittest.TestCase):
    def test_transient_ratios_and_earlier_checkpoint(self):
        rows = [metric(1, 3, 3), metric(2, 2, 5), metric(3, 2, 7), metric(4, 1, 8)]
        result = audit(lines(*rows), **PLAN, checkpoint=metadata())
        self.assertEqual(result["total_neg_anchor_tokens"], 1024)
        self.assertEqual(result["checkpoint_step"], 2)
        self.assertEqual(result["last_step"], 4)

    def test_same_prefix_then_divergence(self):
        rows = [metric(1, 3, 3), metric(2, 2, 5), metric(3, 3, 8)]
        audit(lines(*rows), **dict(PLAN, neg_anchor_ratio=0.30))
        with self.assertRaisesRegex(ValueError, "metric line 3"):
            audit(lines(*rows), **PLAN)

    def test_resume_does_not_reset_phase(self):
        audit(lines(metric(3, 2, 7)), **PLAN)
        with self.assertRaisesRegex(ValueError, "total_domain_tokens"):
            audit(lines(metric(3, 2, 2)), **PLAN)

    def test_cycle_boundaries_against_direct_enumeration(self):
        for ratio in (0, 0.125, 0.25, 0.375, 0.99, 1):
            flags = [(37 * i) % 100 < round(100 * ratio) for i in range(800)]
            rows = [metric(i // 8, sum(flags[i-8:i]), sum(flags[:i]))
                    for i in range(8, 801, 8)]
            audit(lines(*rows), neg_anchor_ratio=ratio, **GEOMETRY)

    def test_duplicate_gap_and_changed_geometry(self):
        for other in (metric(1, 3, 3), metric(3, 2, 7),
                      dict(metric(2, 2, 5), world_size=1, micro_batch_size=2)):
            with self.assertRaises(ValueError):
                audit(lines(metric(1, 3, 3), other), **PLAN)

    def test_malformed_records(self):
        for bad in ([], ['{"step":1'], ["null"], ['{"step":1,"step":1}'],
                    lines(dict(metric(1, 3, 3), step=True)),
                    lines(dict(metric(1, 3, 3), total_tokens=1024.0)),
                    lines(dict(metric(1, 3, 3), replay_ratio=float("nan")))):
            with self.assertRaises(ValueError):
                audit(bad, **PLAN)

    def test_receipt_drift(self):
        for bad in (dict(metadata(), total_tokens=9), dict(metadata(), world_size=3),
                    dict(metadata(), telemetry=metric(2, 2, 4)),
                    dict(metadata(), global_step=3), dict(metadata(), telemetry=None)):
            with self.assertRaises(ValueError):
                audit(lines(metric(2, 2, 5)), checkpoint=bad, **PLAN)

    def test_invalid_contract(self):
        for key, val in (("neg_anchor_ratio", float("nan")), ("world_size", 0),
                         ("seq_len", True), ("neg_anchor_ratio", 1.01)):
            with self.assertRaises(ValueError):
                audit(lines(metric(1, 3, 3)), **{**PLAN, key: val})


def pilot_metric(step, lr):
    flags = [(i * 37) % 100 < 25 for i in range(step * 8)]
    return dict(metric(step, sum(flags[-8:]), sum(flags)), lr=lr,
                dom_loss=1.5, neg_kl=0.002, qat_active=False)


class PilotPlanTests(unittest.TestCase):
    plan = PilotPlan(15259, 3e-4, 50, 0.1, stop_at_step=1000)

    def test_pause_is_not_cosine_horizon(self):
        row = pilot_metric(1000, 0.0002974090721002314)
        result = audit(lines(row), **PLAN, pilot=self.plan)
        self.assertTrue(result["post_warmup_observed"])
        self.assertFalse(result["pause_checked"])
        with self.assertRaisesRegex(ValueError, "lr at step 1000"):
            audit(lines(dict(row, lr=3e-5)), **PLAN, pilot=self.plan)

    def test_warmup_boundary_and_resumed_step(self):
        rows = [pilot_metric(49, 0.000294), pilot_metric(50, 0.0003)]
        result = audit(lines(*rows), **PLAN, pilot=self.plan)
        self.assertFalse(result["post_warmup_observed"])
        audit(lines(*rows, pilot_metric(51, 0.00029999999711993557)),
              **PLAN, pilot=self.plan)
        with self.assertRaisesRegex(ValueError, "lr at step 51"):
            audit(lines(pilot_metric(51, 0.0003)), **PLAN, pilot=self.plan)

    def test_limit_and_no_warmup(self):
        plan = PilotPlan(2, 1.0, 0, 0.1)
        audit(lines(pilot_metric(1, 0.55), pilot_metric(2, 0.1)), **PLAN, pilot=plan)
        for step, contract in [(3, plan), (1001, self.plan)]:
            with self.assertRaisesRegex(ValueError, "exceeds"):
                audit(lines(pilot_metric(step, 0.1)), **PLAN, pilot=contract)

    def test_pause_needs_matching_metadata_and_final_step(self):
        plan = PilotPlan(4, 1.0, 2, 0.1, stop_at_step=2, require_paused=True)
        rows = [pilot_metric(1, 0.5), pilot_metric(2, 1.0)]
        ck = dict(metadata(), qat_active=False)
        result = audit(lines(*rows), **PLAN, checkpoint=ck, pilot=plan)
        self.assertTrue(result["pause_checked"])
        early = dict(ck, global_step=1, total_tokens=1024, telemetry=rows[0])
        for trace, checkpoint in [(rows, None), (rows, early), (rows[:1], early),
                                  (rows, dict(ck, qat_active=True)), (rows, metadata())]:
            with self.assertRaises(ValueError):
                audit(lines(*trace), **PLAN, checkpoint=checkpoint, pilot=plan)

    def test_nonfinite_losses_missing_or_ambiguous_qat(self):
        good = pilot_metric(1, 6e-6)
        for key in ("dom_loss", "neg_kl", "lr", "qat_active"):
            for value in (None, True, float("nan"), float("inf"), "0"):
                with self.assertRaises(ValueError):
                    audit(lines(dict(good, **{key: value})), **PLAN, pilot=self.plan)
            bad = good.copy()
            del bad[key]
            with self.assertRaises(ValueError):
                audit(lines(bad), **PLAN, pilot=self.plan)
        with self.assertRaises(ValueError):
            audit(lines(dict(good, qat_active=0)), **PLAN, pilot=self.plan)

    def test_plan_validation(self):
        for args in [(0, 1, 0, 0), (1, float("inf"), 0, 0), (2, 1, -1, 0),
                     (2, 1, 0, 1.1), (2, 1, 0, 0, 3), (2, 1, 0, 0, 0, True)]:
            with self.assertRaises(ValueError):
                PilotPlan(*args)


if __name__ == "__main__":
    unittest.main()
