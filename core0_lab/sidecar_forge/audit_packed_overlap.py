"""Audit exact document reuse in completed Core 0 sidecar packs.

After pack_sidecar_shards.py --verify-only, mount the completed pack read-only
and run python audit_packed_overlap.py PACK_ROOT. Use TMPDIR on a volume with
room for a SQLite index of one SHA-256 digest and two counters per unique
token sequence. No tokenizer, corpus text or GPU is needed.

Exit 0 for clean splits, 1 for repeated documents, 2 for invalid input or I/O
failure. Equality is over entire framed uint16 documents, including boundaries.
Requires nonempty train/val splits and the standard flat .u16 layout.
This complements source-text deduplication and Vault checks. It cannot detect
partial matches, near duplicates or two encodings of the same document.
"""

import argparse
import hashlib
import json
import sqlite3
import struct
import tempfile
from contextlib import closing
from pathlib import Path

BOS, EOS = 65472, 65473
OFFSET = struct.Struct("<Q")
BOS_BYTES = struct.pack("<H", BOS)
EOS_BYTES = struct.pack("<H", EOS)


def _positive(n):
    if type(n) is not int or n <= 0:
        raise ValueError("expected a positive integer count")
    return n


def _digests(folder, stem, entry):
    """Read the bytes used for each digest and the file hash in one pass."""
    tokens = folder / (stem + ".u16")
    offsets = folder / (stem + ".doc_offsets.u64")
    size = _positive(entry["num_tokens"])
    docs = _positive(entry["num_docs"])
    if tokens.stat().st_size != 2 * size or offsets.stat().st_size != 8 * (docs + 1):
        raise ValueError(f"{stem}: size mismatch")

    checksum = hashlib.sha256()
    index_hash = hashlib.sha256()
    with tokens.open("rb") as data, offsets.open("rb") as index:
        def read_offset():
            raw = index.read(OFFSET.size)
            index_hash.update(raw)
            return OFFSET.unpack(raw)[0]

        start = read_offset()
        if start != 0:
            raise ValueError(f"{stem}: initial offset must be zero")
        for _ in range(docs):
            end = read_offset()
            if not start + 2 <= end <= size:
                raise ValueError(f"{stem}: invalid document boundary")
            # Bound memory even if one document spans an entire shard.
            length = remaining = 2 * (end - start)
            digest = hashlib.sha256()
            while remaining:
                chunk = min(remaining, 1 << 20)
                block = data.read(chunk)
                if len(block) != chunk:
                    raise ValueError(f"{stem}: truncated document")
                if remaining == length and not block.startswith(BOS_BYTES):
                    raise ValueError(f"{stem}: missing BOS")
                checksum.update(block)
                digest.update(block)
                remaining -= len(block)
            if not block.endswith(EOS_BYTES):
                raise ValueError(f"{stem}: missing EOS")
            yield digest.digest()
            start = end
        if start != size or data.read(1) or index.read(1):
            raise ValueError(f"{stem}: trailing data")
    if (checksum.hexdigest() != entry["sha256"] or
            index_hash.hexdigest() != entry["doc_offsets_sha256"]):
        raise ValueError(f"{stem}: digest mismatch")


def _split(db, root, manifest, split, prefix):
    folder = root / split
    entries = manifest[split + "_shards"]
    if not isinstance(entries, list) or not entries or folder.is_symlink():
        raise ValueError(f"{split}: expected a nonempty split directory")
    expected = set()
    for i, entry in enumerate(entries):
        stem = f"{prefix}_{i:04d}"
        for key, suffix in (("file", ".u16"), ("doc_offsets_file", ".doc_offsets.u64")):
            name = stem + suffix
            if entry[key] != f"{split}/{name}":
                raise ValueError(f"{split}: unexpected file or shard order")
            expected.add(name)
    actual = set()
    for path in folder.iterdir():
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"{split}: expected flat regular files")
        actual.add(path.name)
    if actual != expected:
        raise ValueError(f"{split}: inventory mismatch")

    docs = tokens = 0
    for i, entry in enumerate(entries):
        rows = _digests(folder, f"{prefix}_{i:04d}", entry)
        # split is one of two internal constants, never a manifest field.
        db.executemany(
            f"INSERT INTO seen (digest, {split}) VALUES (?, 1) "
            f"ON CONFLICT(digest) DO UPDATE SET {split} = {split} + 1",
            ((digest,) for digest in rows),
        )
        docs += entry["num_docs"]
        tokens += entry["num_tokens"]
    counts = manifest["counts"]
    if (docs != _positive(counts[split + "_docs"]) or
            tokens != _positive(counts[split + "_tokens"])):
        raise ValueError(f"{split}: manifest totals disagree")
    return docs


def audit(root):
    root = Path(root)
    path = root / "shard_manifest.json"
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected a regular manifest")
    raw = path.read_bytes()
    manifest = json.loads(raw)
    if (manifest["bos_token_id"], manifest["eos_token_id"]) != (BOS, EOS):
        raise ValueError("unexpected boundary token IDs")

    with tempfile.TemporaryDirectory() as tmp, closing(sqlite3.connect(Path(tmp) / "audit.db")) as db:
        db.execute("PRAGMA cache_size = -32768")
        db.execute("CREATE TABLE seen (digest BLOB PRIMARY KEY, train INTEGER DEFAULT 0, "
                   "val INTEGER DEFAULT 0) WITHOUT ROWID")
        train = _split(db, root, manifest, "train", "shard")
        val = _split(db, root, manifest, "val", "val")
        unique_train, unique_val, shared = db.execute(
            "SELECT sum(train > 0), sum(val > 0), sum(train > 0 AND val > 0) FROM seen"
        ).fetchone()

    if path.read_bytes() != raw:
        raise ValueError("manifest changed during audit")
    return {
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "train_docs": train,
        "val_docs": val,
        "train_duplicate_occurrences": train - unique_train,
        "val_duplicate_occurrences": val - unique_val,
        "shared_unique_docs": shared,
        "clean": train == unique_train and val == unique_val and shared == 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    try:
        result = audit(args.root)
    except (OSError, sqlite3.Error, struct.error, KeyError, TypeError, ValueError) as exc:
        print(json.dumps({"clean": False, "error": str(exc)}))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0 if result["clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
