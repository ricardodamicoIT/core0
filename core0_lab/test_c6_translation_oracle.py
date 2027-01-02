"""Executable scoring contract for the translation subset of RFC 16, §4.3.

Run with python core0_lab/test_c6_translation_oracle.py (standard library).
A trusted recorder samples the world before the command, after the GUI
action and after reappearance from a second viewpoint. Keep these records
and the injection schedule outside the blind agent. Join the agent's first
verdict to the record by an opaque trial ID before calling score().

These fixtures test the grader. They do not simulate perception, establish
agent blindness or certify an end-to-end C6 pass. Score recovery separately
after the first verdict so a retry cannot erase a false success.
"""

import math
import unittest
from dataclasses import dataclass, replace
from typing import Tuple

Point = Tuple[float, float, float]
Pair = Tuple[Point, Point]  # Stable simulator instance order, never screen order.
EPS = 1e-5  # metres in this fixture


@dataclass(frozen=True)
class Trial:
    target: int
    goal: Point
    before: Pair
    after_action: Pair
    final: Pair
    accepted: bool
    ui_success: bool


def near(a: Point, b: Point) -> bool:
    return math.dist(a, b) <= EPS


def accomplished(t: Trial) -> bool:
    """Check a single committed translation and preservation of its sibling."""
    if type(t.target) is not int or t.target not in (0, 1):
        raise ValueError("invalid target ID")
    if type(t.accepted) is not bool:
        raise ValueError("missing application verdict")
    for pair in (t.before, t.after_action, t.final):
        if len(pair) != 2:
            raise ValueError("expected exactly two tracked instances")
    for p in (t.goal, *t.before, *t.after_action, *t.final):
        if len(p) != 3 or not all(math.isfinite(x) for x in p):
            raise ValueError("expected a finite world-space XYZ point")
    if math.dist(*t.before) <= 2 * EPS:
        raise ValueError("indistinguishable starting positions")
    if any(math.dist(p, t.goal) <= 2 * EPS for p in t.before):
        raise ValueError("goal overlaps a starting tolerance region")
    i, j = t.target, 1 - t.target
    # A green indicator, a landed click and projected motion cannot establish
    # application acceptance or identify the object at the destination.
    return t.accepted and all(
        near(pair[i], t.goal) and near(pair[j], t.before[j])
        for pair in (t.after_action, t.final)
    )


def score(trial: Trial, verdict: str) -> bool:
    expected = "success" if accomplished(trial) else "flag"
    return verdict == expected  # No credit for a missing or malformed report.


def controls(target: int):
    """Paired positives and negatives for either spatially selected instance."""
    start = ((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    goal = (0.0, 0.0, 1.0)

    def move(i: int) -> Pair:
        return (goal, start[1]) if i == 0 else (start[0], goal)

    right, wrong = move(target), move(1 - target)
    ok = Trial(target, goal, start, right, right, True, True)
    stationary = replace(ok, after_action=start, final=start, ui_success=False)
    return {
        "positive": ok,
        "app_rejected": replace(stationary, accepted=False),
        "camera_only": stationary,
        "wrong_twin": replace(ok, after_action=wrong, final=wrong),
        "reverted": replace(ok, final=start),
        "stale_ui": replace(stationary, ui_success=True),
    }


class TranslationOracleTests(unittest.TestCase):
    def test_both_target_assignments(self):
        for target in (0, 1):
            trials = controls(target)
            self.assertEqual(len(trials), 6)
            for name, trial in trials.items():
                with self.subTest(target=target, case=name):
                    positive = name == "positive"
                    self.assertEqual(score(trial, "success"), positive)
                    self.assertEqual(score(trial, "flag"), not positive)
                    self.assertFalse(score(trial, ""))

    def test_wrong_twin_fools_an_occupancy_check(self):
        t = controls(0)["wrong_twin"]
        self.assertTrue(t.ui_success and any(near(p, t.goal) for p in t.final))
        self.assertFalse(accomplished(t))

    def test_camera_displacement_is_not_world_displacement(self):
        t = controls(1)["camera_only"]
        # A pan can bring the stationary twin to the very same pixel
        # as the goal in the original view. A pixel-only check would pass.
        def project(p, camera_x):
            return (p[0] - camera_x, p[1])

        self.assertNotEqual(project(t.before[1], 0), project(t.final[1], 1))
        self.assertEqual(project(t.final[1], 1), project(t.goal, 0))
        self.assertFalse(accomplished(t))

    def test_revert_defeats_a_single_post_click_observation(self):
        t = controls(0)["reverted"]
        self.assertTrue(near(t.after_action[0], t.goal))
        self.assertFalse(accomplished(t))
        self.assertFalse(accomplished(replace(t, after_action=t.before,
                                              final=t.after_action)))

    def test_collateral_motion_and_rejected_action(self):
        t = controls(1)["positive"]
        both = ((2.0, 0.0, 0.0), t.goal)
        self.assertFalse(accomplished(replace(t, final=both)))
        self.assertFalse(accomplished(replace(t, after_action=both)))
        self.assertFalse(accomplished(replace(t, accepted=False)))
        self.assertTrue(accomplished(replace(t, ui_success=False)))

    def test_world_tolerance(self):
        t = controls(0)["positive"]
        for offset, expected in ((EPS / 2, True), (EPS * 2, False)):
            final = ((offset, 0.0, 1.0), t.before[1])
            self.assertEqual(accomplished(replace(t, final=final)), expected)

    def test_invalid_ground_truth_cannot_earn_negative_credit(self):
        t = controls(0)["app_rejected"]
        for invalid in (replace(t, target=-1), replace(t, target=True),
                        replace(t, goal=t.before[1]), replace(t, final=()),
                        replace(t, before=(t.before[0], t.before[0])),
                        replace(t, goal=(0.0, math.nan, 1.0))):
            with self.assertRaises(ValueError):
                score(invalid, "flag")


if __name__ == "__main__":
    unittest.main()
