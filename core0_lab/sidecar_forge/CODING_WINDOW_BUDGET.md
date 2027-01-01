# Sizing a single pass over Coding shards

A verified CPU pack with **158,228,228 training tokens** supports **1,724 full optimizer steps** before the Coding reader wraps, under the exact settings below. Step 1,725 would reuse 22 windows. This is a capacity calculation from measured shard sizes. No training throughput or model quality is inferred.

Reference revision [0a02ae4](https://github.com/rkcth/core0/commit/0a02ae45865276e376a4c422c938e96d818d74c4). See the [reader](train_sidecar_pack.py#L337-L365), [replay selector](train_sidecar_pack.py#L1645-L1649) and [donor wrapper](core0_donor_run.sh#L513-L559).

## Measured CPU pack

The packer produced two training shards and one validation shard. The global verification and stream read passed, with zero sealed-vault overlap. Packing took 1,411.996 seconds, or 112,060 training tokens/s and 113,275 tokens/s including validation. Use the training-only rate to project a training-token target. These rates exclude upstream collection and the separate verification pass.

| Split | Tokens | Complete Coding windows at length 2,048 |
| --- | ---: | ---: |
| Train 0 | 99,995,516 | 48,825 |
| Train 1 | 58,232,712 | 28,433 |
| Validation | 1,716,306 | Excluded |
| Training total | 158,228,228 | 77,258 |

Each window needs a next-token target. Subtract one token and round down **per shard** because the loader never joins tails across files. Mount only the verified training split as the domain input. The reader recursively discovers files and uses modulo indexing when the cursor reaches capacity.

## Reproduce the boundary

The example uses four ranks, two sequences per rank per microbatch, eight microbatches per step and 30% neutral replay. The selector runs once per global microbatch. Individual steps can consume different numbers of Coding windows. A fixed 70% multiplier misses that variation.

```python
# Replace the lengths with num_tokens from verified train_shards only.
lengths = [99_995_516, 58_232_712]
seq_len, ranks, micro_batch, accumulation = 2048, 4, 2, 8
capacity = sum(max(0, (n - 1) // seq_len) for n in lengths)
width = ranks * micro_batch

def consumed(steps):
    # The selector repeats every 100 microbatches.
    cycles, tail = divmod(steps * accumulation, 100)
    neutral = 30 * cycles + sum((i * 37) % 100 < 30 for i in range(tail))
    return (steps * accumulation - neutral) * width, neutral * width

lo, hi = 0, 1
while consumed(hi)[0] <= capacity:
    lo, hi = hi, 2 * hi
while hi - lo > 1:
    mid = (lo + hi) // 2
    if consumed(mid)[0] <= capacity:
        lo = mid
    else:
        hi = mid
for step in (lo, hi):
    coding, neutral = consumed(step)
    print(step, coding, neutral, capacity - coding)
```

| Completed steps | Coding windows | Neutral training windows | Coding windows left |
| ---: | ---: | ---: | ---: |
| 1,000 | 44,800 | 19,200 | 32,458 |
| 1,724 | 77,240 | 33,096 | 18 |
| 1,725 | 77,280 | 33,120 | −22 |

## A measured 5B boundary across four ranks

A separate CPU pack contained **5,000,000,005 training tokens in 51 shards**. Its single validation shard (50,317,798 tokens) is excluded. With the same recipe, the last complete step before Coding wraps is **54,495**. This is a data ceiling, independent of GPU speed or time available.

| Completed steps | Coding windows | Neutral training windows | Coding windows left |
| ---: | ---: | ---: | ---: |
| 54,494 | 2,441,328 | 1,046,288 | 51 |
| 54,495 | 2,441,376 | 1,046,304 | 3 |
| 54,496 | 2,441,424 | 1,046,320 | −45 |

Treating the shards as one continuous file gives 2,441,406 windows, **27 too many**. After step 54,495 the next absolute cursors are 2,441,376 through 2,441,379. Rank 3 is already at capacity. If another Coding microbatch starts, rank 3’s first read wraps to window zero while the other ranks still have one fresh window each. Check the entire next step across all ranks before reading.

This independent check walks the selector one microbatch at a time. To regenerate the histogram from a verified manifest, count the frequencies of `max(0, (s["num_tokens"] - 1) // 2048)` for each `s` in `train_shards`.

```python
# Histogram of usable windows per training shard. No token files required.
histogram = {
    57: 1, 48820: 1, 48821: 1, 48822: 1, 48823: 1,
    48824: 1, 48825: 3, 48826: 7, 48827: 25, 48828: 10,
}
capacity = sum(w * count for w, count in histogram.items())
assert sum(histogram.values()) == 51 and capacity == 2_441_379
ranks, batch, accum = 4, 2, 8
coding = neutral = 0
for step in range(1, 54_497):
    for mb in range((step - 1) * accum, step * accum):
        if (mb * 37) % 100 < 30:
            neutral += ranks * batch
        else:
            coding += ranks * batch
    if step == 54_495:
        assert (coding, neutral) == (2_441_376, 1_046_304)
        assert neutral + ranks + 1 == 1_046_309  # Include rank zero's export probe.
        before = coding

assert coding - before == 48
reused = [
    sum(i >= capacity for i in range(before + r, coding, ranks))
    for r in range(ranks)
]
assert reused == [11, 11, 11, 12]
```

At the boundary, training consumes 4,999,938,048 Coding tokens and 2,142,830,592 neutral tokens. A combined counter of 7,142,768,640 tokens is therefore consistent with a single Coding pass. For a single final export without neutral reuse, the official neutral input must provide at least **1,046,309 complete windows** including the probe described below. Recompute the limit if either input or any recipe parameter changes.

## Check the cursor before loading it

For a training checkpoint, the expected cursor is absolute. Applying modulo before validation hides both negative values and previous passes. Under the example settings, the following checks apply to each domain cursor before any stream state is changed. Validate the checkpoint step and recipe independently.

```python
def check_coding_cursor(state, rank, completed_steps):
    if type(completed_steps) is not int or not 0 <= completed_steps <= lo:
        raise ValueError("Invalid completed step count")
    if type(rank) is not int or not 0 <= rank < ranks:
        raise ValueError("Invalid rank")
    coding, _ = consumed(completed_steps)
    expected = {
        "global_window_cursor": rank + coding,
        "batches_served": coding // width,
    }
    for key, value in expected.items():
        if type(state.get(key)) is not int or state[key] != value:
            raise ValueError(f"Unexpected {key} for rank {rank}")
```

At step 1,000 the domain stream on rank 2 must have served 5,600 microbatches and point to 44,802. With the same shard names and hashes, cursor 44,800 would duplicate rank zero's batch. A cursor of −2 would silently select window 77,256 in a modulo-based reader. Checking the full next step before issuing reads also prevents some ranks consuming a partial batch at the boundary.

## Launch and resume checks

- Verify the ordered input inventory and content hashes before launch and restore. Keep inputs immutable. Check the actual sequence length, rank count, microbatch size, accumulation and replay ratio against the saved recipe.
- At a complete step boundary, rank `r` should have `global_window_cursor` equal to `r + coding` for the domain stream and `r + neutral` for the replay stream, using the cumulative counts above. For instance, rank 3 at step 1,000 should resume at 44,803 and 19,203 respectively. Reject mismatches before consuming a batch. The trainer's total token counter includes both streams.
- Set the planned **absolute** step target before starting. The wrapper forwards trainer arguments after `--`. With a target of 1,724 from the outset, a checkpoint at 1,000 leaves at most 724 more steps. Keep the same target on resume because it also drives the learning-rate and quantization schedules.
- Budget official neutral shards separately. The table covers training only. At this sequence length the [export probe](train_sidecar_pack.py#L1858-L1865) also reads two neutral windows on rank zero, at offsets 0 and 4 from its next cursor. A strict single-pass export after step 1,724 therefore needs at least 33,101 neutral windows. The final training checkpoint precedes the probe. Exporting at intermediate stops can therefore repeat probe windows on resume. A time limit or smaller neutral budget may shorten the run.
