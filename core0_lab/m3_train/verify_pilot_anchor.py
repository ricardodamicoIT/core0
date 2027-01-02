# SPDX-License-Identifier: Apache-2.0
"""Check a read-only neg_anchor_1b directory before opening the replay stream.

Run on an immutable, isolated copy of the official pilot bundle with a trusted
outer manifest digest. Only the anchor subset is checked. This never loads a
checkpoint, creates replay data, or establishes model compatibility.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import stat

PREFIX = "neg_anchor_1b/"
MANIFEST = "neg_anchor_manifest.json"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def parse_manifest(data, schema):
    doc = json.loads(data, object_pairs_hook=unique_keys)
    require(isinstance(doc, dict) and doc.get("schema_version") == schema, "wrong schema")
    return doc


def count(value):
    require(type(value) is int and value > 0, "expected positive integer")
    return value


def check_inventory(bundle, anchor, observed):
    """Compare both manifests with a flat inventory keyed by physical basename."""
    files = bundle.get("files")
    require(isinstance(files, dict), "missing bundle inventory")
    listed = {k[len(PREFIX):]: v for k, v in files.items() if k.startswith(PREFIX)}
    require(listed.keys() == observed.keys() and MANIFEST in listed, "anchor file set mismatch")
    for name, receipt in observed.items():
        require(isinstance(listed[name], dict), "missing file receipt")
        require(count(listed[name].get("bytes")) == receipt["bytes"], "size mismatch")
        require(listed[name].get("sha256") == receipt["sha256"]
                and re.fullmatch("[0-9a-f]{64}", receipt["sha256"]), "digest mismatch")

    shards = anchor.get("shards")
    require(isinstance(shards, list) and len(shards) == count(anchor.get("num_shards")),
            "shard count mismatch")
    used = {MANIFEST}
    total = 0
    for row in shards:
        require(isinstance(row, dict), "invalid shard entry")
        name = row.get("file")
        require(isinstance(name, str) and name.endswith(".u16") and "/" not in name
                and "\\" not in name and "offsets" not in name, "invalid replay filename")
        require(name in observed and name not in used, "missing or repeated shard")
        used.add(name)
        tokens = count(row.get("tokens"))
        require(tokens * 2 == count(row.get("bytes")) == observed[name]["bytes"],
                "u16 count mismatch")
        require(row.get("sha256") == observed[name]["sha256"], "shard digest mismatch")
        offsets = row.get("doc_offsets_file")
        if offsets is not None:
            require(offsets == name[:-4] + ".doc_offsets.u64" and offsets in observed
                    and offsets not in used, "missing or mismatched offsets")
            require(observed[offsets]["bytes"] % 8 == 0, "partial u64 offset")
            used.add(offsets)
        total += tokens

    require(used == observed.keys(), "unreferenced anchor files")
    # The exporter appends whole shards, so target_max_tokens is not the actual count.
    require(total == count(anchor.get("actual_tokens")) == count(bundle.get("neg_anchor_tokens")),
            "anchor token total mismatch")
    return {"shards": len(shards), "tokens": total}


def read_manifest(path):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_size <= 64 * 1024**2, "invalid manifest")
    return path.read_bytes()


def verify(root, expected_sha256):
    require(stat.S_ISDIR(root.lstat().st_mode), "invalid bundle directory")
    outer = read_manifest(root / "bundle_sha256.json")
    require(hashlib.sha256(outer).hexdigest() == expected_sha256, "untrusted bundle digest")
    bundle = parse_manifest(outer, "core0_hf_pilot_bundle_v1")
    directory = root / PREFIX
    require(stat.S_ISDIR(directory.lstat().st_mode), "invalid anchor directory")
    data = read_manifest(directory / MANIFEST)
    anchor = parse_manifest(data, "core0_neg_anchor_subset_v1")
    files = bundle.get("files")
    require(isinstance(files, dict), "missing bundle inventory")
    expected = {key[len(PREFIX):] for key in files if key.startswith(PREFIX)}
    paths = list(directory.iterdir())
    require({p.name for p in paths} == expected, "anchor file set mismatch")
    observed = {}
    seen = set()
    for path in paths:
        info = path.lstat()
        identity = (info.st_dev, info.st_ino)
        require(stat.S_ISREG(info.st_mode) and identity not in seen, "non-file or alias")
        entry = files[PREFIX + path.name]
        require(isinstance(entry, dict) and count(entry.get("bytes")) == info.st_size,
                "size mismatch")
        seen.add(identity)
        digest = hashlib.sha256()
        if path.name == MANIFEST:
            digest.update(data)
        else:
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
        observed[path.name] = {"bytes": info.st_size, "sha256": digest.hexdigest()}
    return check_inventory(bundle, anchor, observed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--bundle-sha256", required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.bundle, args.bundle_sha256), sort_keys=True))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
