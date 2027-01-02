"""Measure Parquet round-robin read-ahead using only generated test rows.

Run on Linux with Python 3.10+ and PyArrow:
    python bench_parquet_interleave.py --repeats 3

Each case gets a fresh process. Every row must match an independent
reference traversal before the parent prints results. No pack is built.
"""

import argparse
import json
import multiprocessing as mp
import platform
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


COLUMNS = ["text", "license", "language"]
WIDTH = 4096
BATCHES = (1024, 256, 64)


def length(source):
    # Early exhaustion, partial batches, and more than one row group.
    return 37 if source == 0 else 1100 + 11 * source


def reference(source, row):
    prefix = f"file={source},row={row}:"
    return (prefix.ljust(WIDTH, chr(65 + source % 26)),
            "MIT" if row % 2 else "ISC", "en" if source % 2 else "pt")


def fixture(root, sources):
    paths = []
    for source in range(sources):
        rows = [reference(source, i) for i in range(length(source))]
        table = pa.table(dict(zip(COLUMNS, zip(*rows))))
        path = root / f"{source:03d}.parquet"
        pq.write_table(table, path, row_group_size=1057, compression="snappy",
                       use_dictionary=False)
        paths.append(path)
    return paths


def rows_from(path, size):
    # Like iter_input_rows, retain the Arrow batch and its Python columns
    # while this iterator is suspended between round-robin selections.
    reader = pq.ParquetFile(path)
    try:
        for batch in reader.iter_batches(batch_size=size, columns=COLUMNS):
            data = batch.to_pydict()
            for i in range(batch.num_rows):
                yield tuple(data[name][i] for name in COLUMNS)
    finally:
        reader.close()


def interleave(paths, size):
    active = deque(rows_from(path, size) for path in paths)
    try:
        while active:
            reader = active.popleft()
            row = next(reader, None)
            if row is not None:
                active.append(reader)
                yield row
    finally:
        for reader in active:
            reader.close()


def expected(sources):
    lengths = [length(i) for i in range(sources)]
    for i in range(max(lengths)):
        for source, n in enumerate(lengths):
            if i < n:
                yield reference(source, i)


def measure(case):
    import resource

    paths, size = case
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    start = time.perf_counter()
    count = 0
    # strict catches truncated output even when every emitted row matches.
    for actual, wanted in zip(interleave(paths, size), expected(len(paths)), strict=True):
        if actual != wanted:
            raise ValueError(f"row order or content mismatch at index {count}")
        count += 1
    elapsed = time.perf_counter() - start
    return dict(batch=size, rows=count, seconds=round(elapsed, 4),
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", type=int, choices=range(2, 65), default=16)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if not sys.platform.startswith("linux") or args.repeats < 1:
        parser.error("requires Linux RSS units and positive repeats")
    results = []
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        paths = fixture(Path(tmp), args.files)
        for trial in range(args.repeats):
            # Rotate the first case to spread page-cache warmup effects.
            i = trial % len(BATCHES)
            for size in BATCHES[i:] + BATCHES[:i]:
                with ctx.Pool(processes=1) as pool:
                    measurement = pool.apply(measure, ((paths, size),))
                    results.append(dict(trial=trial + 1, **measurement))
    print(json.dumps(dict(python=platform.python_version(), pyarrow=pa.__version__,
                          allocator=pa.default_memory_pool().backend_name,
                          files=args.files, text_bytes=WIDTH, runs=results), indent=2))


if __name__ == "__main__":
    main()
