# Memory cost of interleaved Parquet readers

In a controlled 32-file run, reducing the Arrow read batch from 1,024 to 256
rows lowered median peak resident memory from 468.1 to 289.6 MiB (38.1%).
All 39,593 rows matched the reference traversal in content and order.

## Why measure the batch size?

At [the reference revision](https://github.com/rkcth/core0/blob/35763d6eea6f7e4f496f8067b6882319ff61ee6f/core0_lab/sidecar_forge/pack_sidecar_shards.py#L487-L513),
each suspended file iterator retains both its Arrow batch and the Python
columns returned by `to_pydict()`. Round-robin reading keeps many iterators
alive. The retained row count can approach the number of active files
multiplied by the batch size, even before the shuffle reservoir fills.
A row bound cannot guarantee a byte bound for variable-length text.

## Reproduce

Run from the directory containing [the benchmark](bench_parquet_interleave.py)
on Linux with Python 3.10+ and PyArrow with Snappy support.

```sh
OPENBLAS_NUM_THREADS=1 python3 bench_parquet_interleave.py --files 16 --repeats 3
OPENBLAS_NUM_THREADS=1 python3 bench_parquet_interleave.py --files 32 --repeats 3
```

The harness writes generated test rows into a temporary directory. Each row
contains a distinct 4,096-byte ASCII string, a scalar license label and a
language field. The first file ends after 37 rows. The others span multiple
1,057-row groups. Dictionary encoding is disabled. A separate row-major
loop reconstructs the expected tuples. Strict pairing checks for missing
and extra records as well as changed values and order.

Each trial starts a fresh reader process per batch size. The first case
rotates across trials. Peak RSS includes the Python and Arrow runtime.
Elapsed time includes reading, conversion and reference checks. It excludes
fixture generation and process startup.

## Measurements

Linux, CPython 3.12.16, PyArrow 25.0.1, mimalloc, two Arrow CPU threads and
two Arrow I/O threads. Values are medians of three runs per case.

| Files | Rows checked per run | Batch rows | Peak RSS (MiB) | Seconds |
|---:|---:|---:|---:|---:|
| 16 | 17,857 | 1,024 | 262.1 | 0.3825 |
| 16 | 17,857 | 256 | 173.8 | 0.1499 |
| 16 | 17,857 | 64 | 157.3 | 0.2229 |
| 32 | 39,593 | 1,024 | 468.1 | 0.5394 |
| 32 | 39,593 | 256 | 289.6 | 0.3910 |
| 32 | 39,593 | 64 | 242.5 | 0.3486 |

All 18 runs matched. Timing on these short fixtures is sensitive to page
cache and scheduler noise. This benchmark isolates the reader pattern.
It omits tokenization, filtering, shuffling and packing. Resident memory
and virtual address space are different metrics.

For a memory-constrained reader, test 256 rows first while keeping the
shuffle reservoir, seed and input order fixed. Before adopting a change,
compare both splits' token and offset hashes in full pack runs with the
same inputs. This benchmark leaves the packer defaults unchanged.
