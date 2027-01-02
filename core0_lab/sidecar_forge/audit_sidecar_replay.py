# SPDX-License-Identifier: Apache-2.0
"""Audit train_sidecar_pack.py replay accounting without loading any model state.

Run on a stable copy of train_metrics.jsonl. Pass the intended geometry and
ratio independently of the log. A resumed excerpt may start at any positive
step, but must contain every subsequent step through its last complete line.
Optional metadata.json must correspond to a step in that excerpt.

This checks token accounting only. A short prefix can match several schedules.
It cannot establish which examples were read or whether a checkpoint restores.
"""

import argparse
import json
from pathlib import Path


def _require_int(record, key, expected):
    if type(record.get(key)) is not int or record[key] != expected:
        raise ValueError(f"{key}: expected {expected}, got {record.get(key)!r}")


def _pairs(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate key {key!r}")
        obj[key] = value
    return obj


def _decode(line):
    obj = json.loads(line, object_pairs_hook=_pairs)
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object")
    return obj


def audit(lines, *, world_size, micro_batch_size, seq_len, grad_accum_steps,
          neg_anchor_ratio, checkpoint=None):
    geometry = dict(world_size=world_size, micro_batch_size=micro_batch_size,
                    seq_len=seq_len, grad_accum_steps=grad_accum_steps)
    if any(type(v) is not int or v <= 0 for v in geometry.values()):
        raise ValueError("geometry must consist of positive integers")
    if type(neg_anchor_ratio) not in (int, float) or not 0 <= neg_anchor_ratio <= 1:
        raise ValueError("neg_anchor_ratio must be between 0 and 1")

    # The trainer visits each residue exactly once per 100 microbatches.
    threshold = int(round(float(neg_anchor_ratio) * 100.0))
    prefix = [0]
    for index in range(100):
        prefix.append(prefix[-1] + ((37 * index) % 100 < threshold))
    unit = world_size * micro_batch_size * seq_len

    def replay(n):
        cycles, tail = divmod(n, 100)
        return cycles * threshold + prefix[tail]

    target = None
    if checkpoint is not None:
        if not isinstance(checkpoint, dict) or checkpoint.get("schema_version") != "sidecar_forge_ckpt_v1":
            raise ValueError("unexpected checkpoint schema")
        target = checkpoint.get("global_step")
        if type(target) is not int or target < 1:
            raise ValueError("checkpoint must contain a completed global_step")
        _require_int(checkpoint, "world_size", world_size)
        if not isinstance(checkpoint.get("telemetry"), dict):
            raise ValueError("missing checkpoint telemetry")

    first = previous = None
    for line_no, line in enumerate(lines, 1):
        try:
            row = _decode(line)
            step = row.get("step")
            if type(step) is not int or step < 1:
                raise ValueError("expected a positive integer step")
            if previous is None:
                first = step
            else:
                _require_int(row, "step", previous + 1)
            for key, expected in geometry.items():
                _require_int(row, key, expected)

            n = step * grad_accum_steps
            cumulative = replay(n)
            current = cumulative - replay(n - grad_accum_steps)
            counts = dict(
                domain_tokens=(grad_accum_steps - current) * unit,
                neg_anchor_tokens=current * unit,
                total_domain_tokens=(n - cumulative) * unit,
                total_neg_anchor_tokens=cumulative * unit,
            )
            _require_int(row, "total_tokens", n * unit)
            records = [row]
            if step == target:
                _require_int(checkpoint, "total_tokens", n * unit)
                records.append(checkpoint["telemetry"])
            for rec in records:
                for key, expected in counts.items():
                    _require_int(rec, key, expected)
                for key, value in (("replay_ratio", current / grad_accum_steps),
                                   ("cumulative_replay_ratio", cumulative / n)):
                    actual = rec.get(key)
                    if type(actual) not in (int, float) or actual != round(value, 6):
                        raise ValueError(f"{key}: expected {value:.6f}, got {actual!r}")
            previous = step
        except ValueError as exc:
            raise ValueError(f"metric line {line_no}: {exc}") from exc

    if previous is None:
        raise ValueError("empty metrics")
    if target is not None and not first <= target <= previous:
        raise ValueError("checkpoint step is outside the supplied metrics")
    return dict(first_step=first, last_step=previous, checkpoint_step=target,
                threshold_percent=threshold, total_tokens=n * unit, **counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--metadata", type=Path)
    for key in ("world-size", "micro-batch-size", "seq-len", "grad-accum-steps"):
        parser.add_argument("--" + key, type=int, required=True)
    parser.add_argument("--neg-anchor-ratio", type=float, required=True)
    args = vars(parser.parse_args())
    path = args.pop("metrics")
    meta = args.pop("metadata")
    try:
        checkpoint = _decode(meta.read_text(encoding="utf-8")) if meta else None
        with path.open(encoding="utf-8") as lines:
            result = audit(lines, checkpoint=checkpoint, **args)
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
