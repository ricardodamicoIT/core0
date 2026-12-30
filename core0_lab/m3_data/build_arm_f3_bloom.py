# SPDX-License-Identifier: Apache-2.0
"""Core 0 Arm F3 Offline Cross-Document df >= 3 Static Bloom Filter Builder & Loader.

CPU-only (0 GPU touch). Scans all built `train/` shards using exact
`doc_offsets.u64` document boundaries and `code_safe_canonical_lut.bin`
(`uint32_t[65,536]`) across all 4 Engram n-gram orders:
  - bigram        (t[i-1], t[i])
  - skip_bigram_1 (t[i-2], t[i])
  - skip_bigram_2 (t[i-3], t[i])
  - trigram       (t[i-2], t[i-1], t[i])

Guarantees:
  - Exact cross-document df >= 3 (<= 1 increment per distinct document; zero
    cross-document boundary n-grams; zero within-document repeat inflation).
  - Auto-sized static 1-bit Bloom tables (>= 16x admitted keys, power-of-2
    bitmask slots, optimal hash count k -> empirical FPR strictly < 0.1%).
  - Bit-exact SplitMix64 hashing & Bloom seed compatibility with
    `core0_lab/pack_forge/engram_multihead.py` (`BloomAdmissionFilter`),
    including zero-loss 1-bit -> 2-bit packed counter expansion.
  - Serializes `/srv/ai/core0_m3_shards/arm_f3_crossdoc_bloom.bin` (magic
    `C0F3BLM1` + JSON metadata header + raw per-order 1-bit bitsets) and
    `/srv/ai/core0_m3_shards/arm_f3_crossdoc_bloom.json`.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

import argparse
import ctypes
import hashlib
import json
import resource
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_CORE0_LAB_DIR = _THIS_DIR.parent
_TOKENIZER_DIR = _CORE0_LAB_DIR / "tokenizer_64k"

DEFAULT_SHARD_DIR = Path("/srv/ai/core0_m3_shards")
DEFAULT_LUT_PATH = _TOKENIZER_DIR / "code_safe_canonical_lut.bin"
BLOOM_MAGIC = b"C0F3BLM1"

ORDER_NAMES: Tuple[str, ...] = ("bigram", "skip_bigram_1", "skip_bigram_2", "trigram")
ORDER_SALTS: Tuple[int, ...] = (
    0x1A2B_3C4D_5E6F_0001,
    0x1A2B_3C4D_5E6F_0002,
    0x1A2B_3C4D_5E6F_0003,
    0x1A2B_3C4D_5E6F_0004,
)
BLOOM_SEED_BASES: Tuple[int, ...] = tuple(
    0x41B0_0001 + o_idx * 0x1000_1003 for o_idx in range(4)
)


# ---------------------------------------------------------------------------
# 1. Bit-Exact NumPy Reference Helpers & 1-bit -> 2-bit LUT Expander
# ---------------------------------------------------------------------------


def splitmix64_np_u64(x: np.ndarray) -> np.ndarray:
    """Bit-exact NumPy uint64 mirror of engram_multihead._splitmix64_mix."""
    mul1 = np.uint64(0x9E3779B97F4A7C15)
    mul2 = np.uint64(0xBF58476D1CE4E5B9)
    mul3 = np.uint64(0x94D049BB133111EB)
    with np.errstate(over="ignore"):
        z = x.astype(np.uint64, copy=False) + mul1
        z = (z ^ (z >> np.uint64(30))) * mul2
        z = (z ^ (z >> np.uint64(27))) * mul3
        z = z ^ (z >> np.uint64(31))
    return z


def hash_ngram_keys_np_u64(tokens_tuple: Sequence[np.ndarray], order_salt: int) -> np.ndarray:
    """Bit-exact NumPy uint64 mirror of engram_multihead.hash_ngram_keys."""
    h = np.full(tokens_tuple[0].shape, np.uint64(order_salt & 0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    with np.errstate(over="ignore"):
        for pos, tok in enumerate(tokens_tuple):
            pos_salt = np.uint64(((pos + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
            h = splitmix64_np_u64(h ^ (tok.astype(np.uint64) + pos_salt))
    return h


def _build_expand_1b_to_2b_lut() -> np.ndarray:
    """LUT mapping 1 byte of 1-bit Bloom flags -> 2 bytes of 2-bit BloomAdmissionFilter (0->00, 1->11)."""
    lut = np.zeros((256, 2), dtype=np.uint8)
    for b in range(256):
        lo = 0
        hi = 0
        for bit in range(4):
            if (b >> bit) & 1:
                lo |= 0x03 << (bit * 2)
        for bit in range(4):
            if (b >> (bit + 4)) & 1:
                hi |= 0x03 << (bit * 2)
        lut[b, 0] = lo
        lut[b, 1] = hi
    return lut


_EXPAND_1B_TO_2B_LUT = _build_expand_1b_to_2b_lut()


# ---------------------------------------------------------------------------
# 2. Native C++17 Accelerator Compilation & ctypes Binding
# ---------------------------------------------------------------------------


class _OrderBuildResult(ctypes.Structure):
    _fields_ = [
        ("total_docs", ctypes.c_uint64),
        ("total_doc_ngram_pairs", ctypes.c_uint64),
        ("total_unique_keys", ctypes.c_uint64),
        ("admitted_keys", ctypes.c_uint64),
        ("num_slots", ctypes.c_uint64),
        ("num_hashes", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("empirical_fpr", ctypes.c_double),
        ("admitted_recall", ctypes.c_double),
    ]


_CACHED_LIB: Optional[ctypes.CDLL] = None
_CACHED_SO_PATH: Optional[Path] = None


def load_native_accel() -> ctypes.CDLL:
    """Compile (if needed) and load arm_f3_bloom_accel.cpp via g++ -O3 -pthread."""
    global _CACHED_LIB, _CACHED_SO_PATH
    if _CACHED_LIB is not None:
        return _CACHED_LIB

    cpp_path = _THIS_DIR / "arm_f3_bloom_accel.cpp"
    so_path = Path(tempfile.gettempdir()) / f"libcore0_arm_f3_bloom_{os.getuid()}.so"

    need_build = True
    if so_path.is_file() and so_path.stat().st_mtime >= cpp_path.stat().st_mtime:
        need_build = False

    if need_build:
        tmp_so = so_path.with_suffix(".so.tmp")
        cmd = [
            "g++",
            "-O3",
            "-std=c++17",
            "-march=native",
            "-pthread",
            "-shared",
            "-fPIC",
            str(cpp_path),
            "-o",
            str(tmp_so),
        ]
        subprocess.run(cmd, check=True)
        os.replace(tmp_so, so_path)

    lib = ctypes.CDLL(str(so_path))
    lib.c0_hash_order_array.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.c0_hash_order_array.restype = None

    lib.c0_bloom1_query.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.c0_bloom1_query.restype = None

    lib.c0_build_order_df_bloom.argtypes = [
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.POINTER(_OrderBuildResult),
    ]
    lib.c0_build_order_df_bloom.restype = ctypes.c_int

    _CACHED_LIB = lib
    _CACHED_SO_PATH = so_path
    return lib


# ---------------------------------------------------------------------------
# 3. Clean Static Bloom Loader & Query API (1-bit Native + 2-bit Adapter)
# ---------------------------------------------------------------------------


@dataclass
class ArmF3OrderBloom:
    name: str
    order_idx: int
    num_slots: int
    num_hashes: int
    seed_base: int
    seeds: Tuple[int, ...]
    bits: np.ndarray  # uint8[num_slots // 8]

    def is_admitted_keys(self, keys_u64: np.ndarray) -> np.ndarray:
        """Query uint64/int64 n-gram keys -> bool array."""
        k_u64 = np.ascontiguousarray(keys_u64.view(np.uint64).reshape(-1))
        out = np.empty(k_u64.size, dtype=np.uint8)
        if k_u64.size == 0:
            return out.astype(np.bool_).reshape(keys_u64.shape)
        lib = load_native_accel()
        seeds_arr = np.asarray(self.seeds, dtype=np.uint64)
        lib.c0_bloom1_query(
            self.bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_uint64(self.num_slots),
            seeds_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.c_uint32(self.num_hashes),
            k_u64.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.c_uint64(k_u64.size),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        return out.astype(np.bool_).reshape(keys_u64.shape)

    def to_2bit_packed_counters(self) -> np.ndarray:
        """Expand 1-bit static Bloom -> exact 2-bit BloomAdmissionFilter.packed_counters (0->00, 1->11)."""
        return _EXPAND_1B_TO_2B_LUT[self.bits].reshape(-1).copy()


class ArmF3StaticBloom:
    """Container for all 4 orders of Core 0 Arm F3 offline cross-doc df >= 3 Bloom."""

    def __init__(self, header: Dict[str, object], orders: Dict[str, ArmF3OrderBloom]) -> None:
        self.header = header
        self.orders = orders

    @classmethod
    def load(cls, path: str | Path) -> "ArmF3StaticBloom":
        p = Path(path)
        with open(p, "rb") as f:
            magic = f.read(8)
            if magic != BLOOM_MAGIC:
                raise ValueError(f"Invalid ArmF3StaticBloom magic {magic!r} in {p}")
            hdr_len = struct.unpack("<I", f.read(4))[0]
            header = json.loads(f.read(hdr_len).decode("utf-8"))
            orders: Dict[str, ArmF3OrderBloom] = {}
            for o_idx, name in enumerate(ORDER_NAMES):
                spec = header["orders"][name]
                n_bytes = int(spec["bytes"])
                raw = np.frombuffer(f.read(n_bytes), dtype=np.uint8).copy()
                assert raw.size == n_bytes, f"Truncated Bloom payload for {name}"
                num_hashes = int(spec["num_hashes"])
                seed_base = int(spec["seed_base"])
                seeds = tuple(seed_base + i * 0x9E37_79B9 for i in range(num_hashes))
                orders[name] = ArmF3OrderBloom(
                    name=name,
                    order_idx=o_idx,
                    num_slots=int(spec["num_slots"]),
                    num_hashes=num_hashes,
                    seed_base=seed_base,
                    seeds=seeds,
                    bits=raw,
                )
        return cls(header=header, orders=orders)


# ---------------------------------------------------------------------------
# 4. End-to-End Builder
# ---------------------------------------------------------------------------


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def discover_train_shards(shard_dir: Path) -> List[Tuple[Path, Path]]:
    """Return sorted (tokens.u16, doc_offsets.u64) pairs strictly under `train/`."""
    train_root = shard_dir / "train"
    pairs: List[Tuple[Path, Path]] = []
    for tok_p in sorted(train_root.rglob("shard_*.u16")):
        off_p = tok_p.with_suffix(".doc_offsets.u64")
        if not off_p.is_file():
            raise FileNotFoundError(f"Missing doc_offsets file for {tok_p}: {off_p}")
        pairs.append((tok_p, off_p))
    if not pairs:
        raise FileNotFoundError(f"No train shards found under {train_root}")
    return pairs


def _measure_sample_admission(
    order_bloom: ArmF3OrderBloom,
    tokens_u16: np.ndarray,
    canon_lut: np.ndarray,
    max_tokens: int = 500_000,
) -> float:
    """Measure honest token-level n-gram admission rate on a token sample."""
    arr = tokens_u16[:max_tokens]
    if arr.size < 4:
        return 0.0
    c = canon_lut[arr.astype(np.int64)]
    salt = ORDER_SALTS[order_bloom.order_idx]
    if order_bloom.order_idx == 0:
        keys = hash_ngram_keys_np_u64((c[:-1], c[1:]), salt)
    elif order_bloom.order_idx == 1:
        keys = hash_ngram_keys_np_u64((c[:-2], c[2:]), salt)
    elif order_bloom.order_idx == 2:
        keys = hash_ngram_keys_np_u64((c[:-3], c[3:]), salt)
    else:
        keys = hash_ngram_keys_np_u64((c[:-2], c[1:-1], c[2:]), salt)
    return float(order_bloom.is_admitted_keys(keys).mean())


def build_arm_f3_bloom(
    shard_dir: Path,
    lut_path: Path,
    out_bin_path: Path,
    out_json_path: Path,
    *,
    min_df: int = 3,
    min_num_slots: int = (1 << 28),   # >= 256M bits = 32 MB/order minimum
    min_slots_per_key: int = 16,      # >= 16x admitted keys -> FPR < 0.1%
    num_stripes: int = 4,             # 4 stripes -> lean <= 8 GB RAM even at 5B tokens
    threads: int = 16,
) -> Dict[str, object]:
    t0 = time.monotonic()
    lib = load_native_accel()

    lut = np.fromfile(lut_path, dtype="<u4")
    if lut.size != 65_536:
        raise ValueError(f"Expected 65,536 uint32 entries in {lut_path}, got {lut.size}")
    lut = np.ascontiguousarray(lut, dtype=np.uint32)

    # Bit-parity sanity check between C++ accelerator and NumPy reference
    probe = lut[:64].copy()
    for o_idx, name in enumerate(ORDER_NAMES):
        n_out = len(probe) - (1 if o_idx == 0 else (3 if o_idx == 2 else 2))
        c_out = np.empty(n_out, dtype=np.uint64)
        lib.c0_hash_order_array(
            probe.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.c_uint64(len(probe)),
            ctypes.c_int(o_idx),
            c_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        salt = ORDER_SALTS[o_idx]
        if o_idx == 0:
            py_out = hash_ngram_keys_np_u64((probe[:-1], probe[1:]), salt)
        elif o_idx == 1:
            py_out = hash_ngram_keys_np_u64((probe[:-2], probe[2:]), salt)
        elif o_idx == 2:
            py_out = hash_ngram_keys_np_u64((probe[:-3], probe[3:]), salt)
        else:
            py_out = hash_ngram_keys_np_u64((probe[:-2], probe[1:-1], probe[2:]), salt)
        if not np.array_equal(c_out, py_out):
            raise RuntimeError(f"C++ vs NumPy hash parity mismatch on {name}!")

    shard_pairs = discover_train_shards(shard_dir)
    total_train_tokens = sum(p.stat().st_size // 2 for p, _ in shard_pairs)
    print(
        f"[arm_f3_bloom] Scanning {len(shard_pairs)} train shards ({total_train_tokens/1e9:.3f}B tok), "
        f"min_df={min_df}, stripes={num_stripes}, threads={threads} ...",
        flush=True,
    )

    c_tok_paths = (ctypes.c_char_p * len(shard_pairs))(*[str(p).encode("utf-8") for p, _ in shard_pairs])
    c_off_paths = (ctypes.c_char_p * len(shard_pairs))(*[str(o).encode("utf-8") for _, o in shard_pairs])

    # Load validation & train samples for honest admission rate telemetry
    val_samples: Dict[str, np.ndarray] = {}
    dev_dir = shard_dir / "dev_locked"
    for pillar in ("prose", "programming", "stem", "universal_core"):
        vp = dev_dir / f"val_{pillar}.u16"
        if vp.is_file():
            val_samples[pillar] = np.fromfile(vp, dtype=np.uint16, count=500_000)
    train_sample = np.fromfile(shard_pairs[0][0], dtype=np.uint16, count=500_000)

    tmp_dir = Path(tempfile.mkdtemp(prefix="core0_f3_bloom_"))
    order_tmp_files: Dict[str, Path] = {}
    order_specs: Dict[str, Dict[str, object]] = {}

    try:
        for o_idx, name in enumerate(ORDER_NAMES):
            t_o = time.monotonic()
            out_raw = tmp_dir / f"{name}.1bit.bin"
            res = _OrderBuildResult()
            rc = lib.c0_build_order_df_bloom(
                c_tok_paths,
                c_off_paths,
                ctypes.c_int(len(shard_pairs)),
                lut.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                ctypes.c_int(o_idx),
                ctypes.c_int(min_df),
                ctypes.c_int(num_stripes),
                ctypes.c_uint64(min_num_slots),
                ctypes.c_uint64(min_slots_per_key),
                ctypes.c_uint64(BLOOM_SEED_BASES[o_idx]),
                ctypes.c_int(threads),
                str(out_raw).encode("utf-8"),
                ctypes.byref(res),
            )
            if rc != 0:
                raise RuntimeError(f"c0_build_order_df_bloom failed on {name} with rc={rc}")

            if res.empirical_fpr >= 0.001:
                raise RuntimeError(
                    f"Order {name} empirical FPR {res.empirical_fpr*100:.4f}% >= 0.1% ceiling!"
                )
            if res.admitted_recall < 1.0:
                raise RuntimeError(
                    f"Order {name} admitted recall {res.admitted_recall:.6f} != 1.0!"
                )

            bits = np.fromfile(out_raw, dtype=np.uint8)
            seeds = tuple(BLOOM_SEED_BASES[o_idx] + h * 0x9E37_79B9 for h in range(int(res.num_hashes)))
            ob = ArmF3OrderBloom(
                name=name,
                order_idx=o_idx,
                num_slots=int(res.num_slots),
                num_hashes=int(res.num_hashes),
                seed_base=BLOOM_SEED_BASES[o_idx],
                seeds=seeds,
                bits=bits,
            )

            adm_rates = {
                "train_sample_pct": round(100.0 * _measure_sample_admission(ob, train_sample, lut), 2),
            }
            for pillar, arr in val_samples.items():
                adm_rates[f"val_{pillar}_pct"] = round(
                    100.0 * _measure_sample_admission(ob, arr, lut), 2
                )

            elapsed_o = round(time.monotonic() - t_o, 2)
            slots_per_key = round(float(res.num_slots) / max(float(res.admitted_keys), 1.0), 2)
            order_specs[name] = {
                "order_idx": o_idx,
                "order_salt_hex": hex(ORDER_SALTS[o_idx]),
                "seed_base": BLOOM_SEED_BASES[o_idx],
                "seed_base_hex": hex(BLOOM_SEED_BASES[o_idx]),
                "bits_per_slot": 1,
                "num_slots": int(res.num_slots),
                "num_hashes": int(res.num_hashes),
                "bytes": int(bits.size),
                "megabytes": round(bits.size / (1024 * 1024), 2),
                "total_docs": int(res.total_docs),
                "total_doc_ngram_pairs": int(res.total_doc_ngram_pairs),
                "total_unique_keys": int(res.total_unique_keys),
                "admitted_df_ge_min_keys": int(res.admitted_keys),
                "admitted_key_frac_pct": round(
                    100.0 * float(res.admitted_keys) / max(float(res.total_unique_keys), 1.0), 3
                ),
                "slots_per_admitted_key": slots_per_key,
                "empirical_fpr": res.empirical_fpr,
                "empirical_fpr_pct": round(res.empirical_fpr * 100.0, 5),
                "admitted_recall": res.admitted_recall,
                "admission_rates": adm_rates,
                "elapsed_sec": elapsed_o,
            }
            order_tmp_files[name] = out_raw
            print(
                f"[arm_f3_bloom] {name:14s} | uniq={res.total_unique_keys:11,d} | "
                f"df>={min_df}: {res.admitted_keys:10,d} ({order_specs[name]['admitted_key_frac_pct']:5.2f}%) | "
                f"slots={res.num_slots>>20}M ({bits.size>>20} MB, {slots_per_key:.1f}x, k={res.num_hashes}) | "
                f"FPR={res.empirical_fpr*100:.5f}% | recall=100% | {adm_rates} | {elapsed_o:.1f}s",
                flush=True,
            )

        # Pack single self-describing binary file: MAGIC (8B) + hdr_len (4B LE) + JSON hdr + raw bitsets
        header = {
            "schema_version": "1.0.0",
            "format": "core0_arm_f3_static_1bit_bloom",
            "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "min_df": min_df,
            "bits_per_slot": 1,
            "compat_bloom_admission_filter_2bit": True,
            "canonical_lut_path": str(lut_path),
            "canonical_lut_sha256": _sha256_file(lut_path),
            "train_shards_indexed": len(shard_pairs),
            "train_tokens_indexed": total_train_tokens,
            "orders": order_specs,
        }
        hdr_bytes = json.dumps(header, sort_keys=True).encode("utf-8")

        out_bin_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_bin = out_bin_path.with_suffix(".bin.tmp")
        with open(tmp_bin, "wb") as f_out:
            f_out.write(BLOOM_MAGIC)
            f_out.write(struct.pack("<I", len(hdr_bytes)))
            f_out.write(hdr_bytes)
            for name in ORDER_NAMES:
                with open(order_tmp_files[name], "rb") as f_in:
                    while True:
                        chunk = f_in.read(16 * 1024 * 1024)
                        if not chunk:
                            break
                        f_out.write(chunk)
        os.replace(tmp_bin, out_bin_path)

        bin_sha256 = _sha256_file(out_bin_path)
        bin_bytes = out_bin_path.stat().st_size
        receipt = dict(header)
        receipt["bloom_bin_path"] = str(out_bin_path)
        receipt["bloom_bin_bytes"] = bin_bytes
        receipt["bloom_bin_mib"] = round(bin_bytes / (1024 * 1024), 2)
        receipt["bloom_bin_sha256"] = bin_sha256
        receipt["total_elapsed_sec"] = round(time.monotonic() - t0, 2)

        tmp_js = out_json_path.with_suffix(".json.tmp")
        tmp_js.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        os.replace(tmp_js, out_json_path)

        print(
            f"[arm_f3_bloom] SAVED {out_bin_path} ({receipt['bloom_bin_mib']:.2f} MiB, "
            f"sha256={bin_sha256[:16]}...) in {receipt['total_elapsed_sec']:.1f}s",
            flush=True,
        )
        return receipt
    finally:
        for p in order_tmp_files.values():
            try:
                p.unlink()
            except OSError:
                pass
        try:
            tmp_dir.rmdir()
        except OSError:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Core 0 Arm F3 Offline Cross-Document df >= 3 Static Bloom Filter (CPU-Only)."
    )
    parser.add_argument("--shard-dir", type=Path, default=DEFAULT_SHARD_DIR)
    parser.add_argument("--lut", type=Path, default=DEFAULT_LUT_PATH)
    parser.add_argument("--out-bin", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--min-df", type=int, default=3)
    parser.add_argument("--min-slots", type=int, default=(1 << 28))
    parser.add_argument("--min-slots-per-key", type=int, default=16)
    parser.add_argument("--stripes", type=int, default=4)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()

    try:
        os.nice(10)
    except OSError:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass

    out_bin = args.out_bin or (args.shard_dir / "arm_f3_crossdoc_bloom.bin")
    out_json = args.out_json or (args.shard_dir / "arm_f3_crossdoc_bloom.json")

    build_arm_f3_bloom(
        shard_dir=args.shard_dir,
        lut_path=args.lut,
        out_bin_path=out_bin,
        out_json_path=out_json,
        min_df=args.min_df,
        min_num_slots=args.min_slots,
        min_slots_per_key=args.min_slots_per_key,
        num_stripes=args.stripes,
        threads=args.threads,
    )


if __name__ == "__main__":
    main()
