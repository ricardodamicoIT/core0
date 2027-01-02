# SPDX-License-Identifier: Apache-2.0
"""Audit train_sidecar_pack.py replay accounting without loading any model state.

Run on a stable copy of train_metrics.jsonl. Pass the intended geometry and
ratio independently of the log. A resumed excerpt may start at any positive
step, but must contain every subsequent step through its last complete line.
Optional metadata.json must correspond to a step in that excerpt.

For a pre-QAT pilot, pass --max-steps, --lr, --warmup-steps and --min-lr-ratio
to also check the logged main LR, finite losses and inactive QAT. Use the full
cosine horizon even with --stop-at-step. The stop is an upper bound unless
--require-paused is set, which requires matching final checkpoint metadata.
Warmup alone cannot distinguish horizons. Logs cannot establish the actual
compute dtype, which examples were read, process exit or checkpoint recovery.
"""

import argparse
from dataclasses import dataclass
import json
import math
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


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class PilotPlan:
    max_steps: int
    lr: float
    warmup_steps: int
    min_lr_ratio: float
    stop_at_step: int = 0
    require_paused: bool = False

    def __post_init__(self):
        if type(self.max_steps) is not int or self.max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        if type(self.warmup_steps) is not int or self.warmup_steps < 0:
            raise ValueError("warmup_steps must be a nonnegative integer")
        if not _finite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be positive and finite")
        if not _finite(self.min_lr_ratio) or not 0 <= self.min_lr_ratio <= 1:
            raise ValueError("min_lr_ratio must be in [0, 1]")
        if type(self.stop_at_step) is not int or not 0 <= self.stop_at_step <= self.max_steps:
            raise ValueError("stop_at_step must be in [0, max_steps]")
        if self.require_paused and not self.stop_at_step:
            raise ValueError("require_paused needs a positive stop_at_step")

    def check(self, row, step):
        if step > (self.stop_at_step or self.max_steps):
            raise ValueError(f"step {step} exceeds the pilot limit")
        if row.get("qat_active") is not False:
            raise ValueError("expected qat_active=false")
        for key in ("dom_loss", "neg_kl", "lr"):
            if not _finite(row.get(key)):
                raise ValueError(f"missing or non-finite {key}")
        if step <= self.warmup_steps:
            multiplier = max(1e-4, step / self.warmup_steps)
        else:
            phase = (step - self.warmup_steps) / (self.max_steps - self.warmup_steps)
            cosine = (1.0 + math.cos(math.pi * phase)) / 2.0
            multiplier = self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine
        expected = self.lr * multiplier
        if not math.isclose(row["lr"], expected, rel_tol=1e-12):
            raise ValueError(f"lr at step {step}: expected {expected}, got {row['lr']}")


def audit(lines, *, world_size, micro_batch_size, seq_len, grad_accum_steps,
          neg_anchor_ratio, checkpoint=None, pilot=None):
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
        if pilot and checkpoint.get("qat_active") is not False:
            raise ValueError("expected checkpoint qat_active=false")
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
            if pilot:
                pilot.check(row, step)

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
    result = dict(first_step=first, last_step=previous, checkpoint_step=target,
                  threshold_percent=threshold, total_tokens=n * unit, **counts)
    if pilot:
        if pilot.require_paused and not (target == previous == pilot.stop_at_step):
            raise ValueError("final metric and checkpoint must both match stop_at_step")
        result.update(max_steps=pilot.max_steps, stop_at_step=pilot.stop_at_step,
                      last_lr=row["lr"], post_warmup_observed=previous > pilot.warmup_steps,
                      pause_checked=pilot.require_paused)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--metadata", type=Path)
    for key in ("world-size", "micro-batch-size", "seq-len", "grad-accum-steps"):
        parser.add_argument("--" + key, type=int, required=True)
    parser.add_argument("--neg-anchor-ratio", type=float, required=True)
    group = parser.add_argument_group("optional pre-QAT pilot checks",
                                      argument_default=argparse.SUPPRESS)
    group.add_argument("--max-steps", type=int)
    group.add_argument("--lr", type=float)
    group.add_argument("--warmup-steps", type=int)
    group.add_argument("--min-lr-ratio", type=float)
    group.add_argument("--stop-at-step", type=int)
    group.add_argument("--require-paused", action="store_true")
    args = vars(parser.parse_args())
    path = args.pop("metrics")
    meta = args.pop("metadata")
    options = {k: args.pop(k) for k in PilotPlan.__annotations__ if k in args}
    if options and not {"max_steps", "lr", "warmup_steps", "min_lr_ratio"} <= options.keys():
        parser.error("pilot checks require --max-steps --lr --warmup-steps --min-lr-ratio")
    try:
        pilot = PilotPlan(**options) if options else None
        checkpoint = _decode(meta.read_text(encoding="utf-8")) if meta else None
        with path.open(encoding="utf-8") as lines:
            result = audit(lines, checkpoint=checkpoint, pilot=pilot, **args)
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
