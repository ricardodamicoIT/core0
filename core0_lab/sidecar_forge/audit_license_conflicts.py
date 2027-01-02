"""Find conflicting license declarations before the packer's first-seen dedup.

Run on the full, unshuffled staging stream, including rejected source rows:
    python -m core0_lab.sidecar_forge.audit_license_conflicts < staged.jsonl

For a signed-off staging snapshot, supply --expect-rows N and
--expect-sha256 HEX from the upstream staging receipt. These optional checks
cover the full projected JSONL stream, including line endings, before any
normalization. A valid prefix can otherwise hide a conflicting last row.

Project each source to {"text": ..., "license": ...} first. Keep the original
attribution ledger. A label may be a string or an unordered list of labels.
Map verified aliases upstream. This check compares declarations literally and
does not validate rights, replace the packer's allowlist, or modify any input.

Exit 0 means consistent declarations, 1 means hold, 2 means invalid input.
Only aggregate counts go to stdout. Use a private TMPDIR with disk space
proportional to the number of unique documents.
"""

import argparse
import hashlib
import json
import re
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path


def _unique_keys(pairs):
    row = {}
    for key, value in pairs:
        if key in row:
            raise ValueError("ambiguous JSON object")
        row[key] = value
    return row


def _declaration(value):
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not value:
        return None
    if not all(isinstance(x, str) and x.strip() for x in value):
        return None
    labels = sorted({x.strip() for x in value})
    if any(x.casefold() in {"unknown", "none", "noassertion"} for x in labels):
        return None
    return json.dumps(labels, ensure_ascii=False).encode("utf-8")


def _records(lines):
    for line in lines:
        row = json.loads(line, object_pairs_hook=_unique_keys)
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            raise ValueError("expected a document")
        # Match pack_sidecar_shards.py before hashing. Reject broken Unicode.
        text = row["text"].replace("\r\n", "\n").replace("\r", "\n").strip()
        if not text:
            raise ValueError("empty document")
        yield hashlib.sha256(text.encode("utf-8")).digest(), _declaration(row.get("license"))


def audit(lines):
    """Consume one pass. An incomplete declaration taints every matching row."""
    with tempfile.TemporaryDirectory() as tmp, closing(
        sqlite3.connect(Path(tmp) / "index.sqlite")
    ) as db:
        db.execute("""
            CREATE TABLE docs (
                digest BLOB PRIMARY KEY, label BLOB, copies INTEGER,
                incomplete INTEGER, conflict INTEGER
            ) WITHOUT ROWID
        """)
        # Keep the first complete label for comparison, even if a missing
        # declaration arrived first. Once a conflict appears it stays set.
        db.executemany("""
            INSERT INTO docs (digest, label, copies, incomplete, conflict)
            VALUES (?1, ?2, 1, ?2 IS NULL, 0)
            ON CONFLICT(digest) DO UPDATE SET
                copies = copies + 1,
                incomplete = incomplete OR excluded.incomplete,
                conflict = conflict OR COALESCE(label != excluded.label, 0),
                label = COALESCE(label, excluded.label)
        """, _records(lines))
        rows, unique, incomplete, conflicts, held, affected = db.execute("""
            SELECT SUM(copies), COUNT(*), SUM(incomplete), SUM(conflict),
                   SUM(incomplete OR conflict),
                   SUM(CASE WHEN incomplete OR conflict THEN copies ELSE 0 END)
            FROM docs
        """).fetchone()
        if not unique:
            raise ValueError("empty stream")
        return dict(rows=rows, unique_documents=unique,
                    incomplete_documents=incomplete, conflicting_documents=conflicts,
                    held_documents=held, held_rows=affected)


def _checked_stream(lines, expected_rows, expected_sha256):
    """Raise at EOF inside the database load, before any report is issued."""
    digest = None
    if expected_sha256 is not None:
        if not re.fullmatch(r"[a-fA-F0-9]{64}", expected_sha256):
            raise ValueError("invalid SHA-256")
        digest = hashlib.sha256()
    if expected_rows is not None and expected_rows <= 0:
        raise ValueError("invalid expected row count")
    count = 0
    for line in lines:
        count += 1
        if expected_rows is not None and count > expected_rows:
            raise ValueError("unexpected extra input")
        if digest is not None:
            if not isinstance(line, bytes):
                raise ValueError("byte verification requires binary input")
            digest.update(line)
        yield line
    if expected_rows is not None and count != expected_rows:
        raise ValueError("truncated input")
    if digest is not None and digest.hexdigest() != expected_sha256.lower():
        raise ValueError("input digest mismatch")


def main(lines, argv=()):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-rows", type=int, help="total projected JSONL rows")
    parser.add_argument("--expect-sha256", help="SHA-256 of exact projected stdin bytes")
    args = parser.parse_args(argv)
    try:
        counts = audit(_checked_stream(lines, args.expect_rows, args.expect_sha256))
    except (ValueError, RecursionError, OSError, sqlite3.Error):
        print("Audit incomplete. Check the input and temporary storage.", file=sys.stderr)
        return 2
    print(json.dumps(counts, sort_keys=True))
    return int(counts["held_documents"] > 0)


if __name__ == "__main__":
    sys.exit(main(sys.stdin.buffer, sys.argv[1:]))
