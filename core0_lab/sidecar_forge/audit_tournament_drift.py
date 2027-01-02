"""Check only the off-domain drift veto in tournament plan section 5.5.

Pass a predeclared suite roster on the command line and a JSON object on stdin:
    python audit_tournament_drift.py math prose < measurements.json

Input contract for a single candidate and one specific two-sidecar composition:
    {"solo":{"math":0.002,"prose":0.003},"pair":{"math":0.004,"prose":0.005}}

Use nonnegative drift magnitudes in nats, before rounding. Each value must
already be computed on the same frozen core and evaluation data. Run once
per required pairing. This does not verify the source measurements, select
a winner, or check saturation, calibration, throughput or in-domain gain.

Exit 0 if both modes pass, 1 if either reaches the veto, 2 for invalid input.
"""

import argparse
import json
import sys
from decimal import Decimal, InvalidOperation


LIMIT = Decimal("0.006")


def _object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate measurement key")
        result[key] = value
    return result


def check(stream, suites):
    """Compare exact JSON decimals so a value at the boundary always fails."""
    if not suites or len(set(suites)) != len(suites) or any(
        not name.strip() or name != name.strip() for name in suites
    ):
        raise ValueError("expected distinct suite names")
    data = json.load(stream, object_pairs_hook=_object, parse_int=Decimal,
                     parse_float=Decimal, parse_constant=Decimal)
    if not isinstance(data, dict) or set(data) != {"solo", "pair"}:
        raise ValueError("require solo and pair")
    modes = {}
    for mode in ("solo", "pair"):
        scores = data[mode]
        if not isinstance(scores, dict) or set(scores) != set(suites):
            raise ValueError("suite roster mismatch")
        if any(not isinstance(x, Decimal) or not x.is_finite() or x < 0
               for x in scores.values()):
            raise ValueError("expected finite nonnegative drift in nats")
        worst = max(scores.values())
        modes[mode] = {
            "worst_nats": str(worst),
            "worst_suites": sorted(k for k, v in scores.items() if v == worst),
            "vetoed_suites": sorted(k for k, v in scores.items() if v >= LIMIT),
        }
    return {
        "strict_upper_nats": str(LIMIT),
        "drift_pass": all(not m["vetoed_suites"] for m in modes.values()),
        "modes": modes,
    }


def main(stream, suites):
    try:
        report = check(stream, suites)
    except (ValueError, OSError, InvalidOperation, RecursionError):
        print("Invalid or incomplete drift measurements.", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return 0 if report["drift_pass"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suites", nargs="+")
    sys.exit(main(sys.stdin, parser.parse_args().suites))
