# SPDX-License-Identifier: Apache-2.0
"""Standard library tests. No model, training data or accelerator required."""

import json
import unittest

if __package__:
    from .audit_sidecar_replay import audit
else:
    from audit_sidecar_replay import audit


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


if __name__ == "__main__":
    unittest.main()
