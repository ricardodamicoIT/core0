# SPDX-License-Identifier: Apache-2.0
"""Core 0 Stage C3 (M3) Daily Rollback Snapshot Archive & HuggingFace Offload Manager.

Dual-Audit Hardened Commands:
  - ``save-snapshot``: Atomically creates an immutable (0o444 read-only!) self-contained
    rollback snapshot under ``/srv/ai/core0_m3_checkpoints/daily_snapshots/<tag>/`` with
    ``snapshot_manifest.json``, recursive ``.tmp`` rejection, and torn-checkpoint
    ``metadata.json["trainer_state_sha256"]`` cross-verification.
  - ``verify-snapshot``: Strict manifest schema + path-traversal/symlink rejection,
    byte-size & SHA-256 verification of every file, torn-metadata cross-check, and
    untracked/``.tmp`` file detection.
  - ``restore-snapshot``: Verifies the snapshot first, then atomically restores fresh
    writable (0o644) copies into ``--target <latest>`` without ever mutating the
    immutable snapshot.
  - ``list-snapshots``: Lists available snapshots with step, token, and size summary.
  - ``archive-to-hf``: Mutually exclusive ``--dry-run`` (default) vs ``--execute``
    HuggingFace Hub archival helper that verifies remote SHA-256 digests pinned to the
    exact upload ``commit_oid`` before allowing ``--prune-local-after-verify``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_SNAPSHOTS_DIR = Path("/srv/ai/core0_m3_checkpoints/daily_snapshots")
DEFAULT_LATEST_DIR = Path("/srv/ai/core0_m3_checkpoints/latest")
TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def validate_tag(tag: str) -> str:
    if not isinstance(tag, str) or not TAG_RE.match(tag) or ".." in tag:
        raise ValueError(
            f"Invalid snapshot tag {tag!r}: must match {TAG_RE.pattern!r} and contain no '..'"
        )
    return tag


def _validate_manifest_relpath(rel: Any, root: Path) -> Path:
    """Strictly validate a manifest relative path and enforce containment beneath ``root``."""
    if not isinstance(rel, str) or not rel or rel.strip() != rel:
        raise ValueError(f"Invalid manifest path {rel!r}")
    if "\\" in rel or rel.startswith("/") or rel.startswith("~"):
        raise ValueError(f"Absolute or non-POSIX manifest path rejected: {rel!r}")
    p_rel = Path(rel)
    if p_rel.is_absolute() or any(part in ("", ".", "..") for part in p_rel.parts):
        raise ValueError(f"Path traversal manifest key rejected: {rel!r}")
    if p_rel.as_posix() != rel:
        raise ValueError(f"Non-canonical manifest path rejected: {rel!r}")

    root_res = root.resolve()
    # Walk every path component beneath root to reject intermediate symlinks too!
    cur = root
    for part in p_rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Symlink component rejected in manifest path: {rel!r}")

    target_res = cur.resolve()
    if not target_res.is_relative_to(root_res) or target_res == root_res:
        raise ValueError(f"Manifest path escapes root directory: {rel!r}")
    return cur


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _fsync_dir(path: Path) -> None:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _copy_or_hardlink_file(src: Path, dst: Path, copy_mode: str) -> str:
    """Copy or hardlink ``src`` -> ``dst``, returning actual mode used ('hardlink' or 'copy')."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if copy_mode == "hardlink":
        os.link(src, dst)
        return "hardlink"
    if copy_mode == "auto":
        try:
            if src.stat().st_dev == dst.parent.stat().st_dev:
                os.link(src, dst)
                return "hardlink"
        except OSError:
            pass
    with open(src, "rb") as f_in, open(dst, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out, length=8 * 1024 * 1024)
        f_out.flush()
        os.fsync(f_out.fileno())
    return "copy"


def _rmtree_readonly_safe(path: Path) -> None:
    """Remove a directory tree cleanly even when snapshot files are read-only (0o444)."""
    if not path.exists():
        return
    for p in path.rglob("*"):
        try:
            if p.is_dir():
                os.chmod(p, 0o755)
            elif p.is_file():
                os.chmod(p, 0o644)
        except OSError:
            pass
    shutil.rmtree(path, ignore_errors=False)


def _iter_regular_files(root: Path) -> List[Path]:
    out: List[Path] = []
    for p in sorted(root.rglob("*")):
        if p.is_symlink():
            raise ValueError(f"Refusing to include symlink in snapshot: {p}")
        if p.is_file():
            out.append(p)
    return out


def _check_torn_checkpoint_metadata(root: Path, file_entries: Dict[str, Dict[str, Any]]) -> Optional[str]:
    """Cross-check ``metadata.json['trainer_state_sha256']`` & bytes against ``trainer_state.pt``."""
    meta_path = root / "metadata.json"
    if not meta_path.is_file() or "trainer_state.pt" not in file_entries:
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return f"Corrupt metadata.json: {exc}"
    if not isinstance(meta, dict):
        return "metadata.json must be a JSON object"
    exp_sha = meta.get("trainer_state_sha256")
    exp_bytes = meta.get("trainer_state_bytes")
    actual = file_entries["trainer_state.pt"]
    if exp_bytes is not None and int(exp_bytes) != int(actual["bytes"]):
        return (
            f"Torn checkpoint metadata: metadata.json trainer_state_bytes={exp_bytes} "
            f"!= trainer_state.pt actual bytes={actual['bytes']}"
        )
    if exp_sha is not None and str(exp_sha).lower() != str(actual["sha256"]).lower():
        return (
            f"Torn checkpoint metadata: metadata.json trainer_state_sha256={str(exp_sha)[:16]}... "
            f"!= trainer_state.pt actual sha256={str(actual['sha256'])[:16]}..."
        )
    return None


def save_snapshot(
    *,
    ckpt_dir: Path,
    snapshots_dir: Path,
    tag: str,
    copy_mode: str = "auto",
    force: bool = False,
) -> Dict[str, Any]:
    """Atomically create an immutable (0o444) self-contained rollback snapshot."""
    validate_tag(tag)
    ckpt_dir = Path(ckpt_dir)
    snapshots_dir = Path(snapshots_dir)
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")
    if copy_mode not in ("auto", "copy", "hardlink"):
        raise ValueError(f"Invalid copy_mode {copy_mode!r}; expected auto|copy|hardlink")

    # Recursive check for any in-flight .tmp files!
    tmp_leftovers = [p.relative_to(ckpt_dir).as_posix() for p in ckpt_dir.rglob("*") if ".tmp" in p.name]
    if tmp_leftovers:
        raise RuntimeError(
            f"Refusing to snapshot {ckpt_dir}: contains in-flight .tmp files {tmp_leftovers}"
        )

    files = _iter_regular_files(ckpt_dir)
    if not files:
        raise ValueError(f"Checkpoint directory {ckpt_dir} contains no files")

    snapshots_dir.mkdir(parents=True, exist_ok=True)
    final_dir = snapshots_dir / tag
    if final_dir.exists() and not force:
        raise FileExistsError(f"Snapshot {final_dir} already exists (pass --force to replace)")

    staging_dir = snapshots_dir / f".{tag}.tmp.{os.getpid()}"
    if staging_dir.exists():
        _rmtree_readonly_safe(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=False)

    try:
        file_entries: Dict[str, Dict[str, Any]] = {}
        total_bytes = 0
        modes_used: set[str] = set()

        for src in files:
            rel = src.relative_to(ckpt_dir).as_posix()
            if rel == "snapshot_manifest.json":
                continue
            dst = staging_dir / rel
            # Copy small metadata JSONs independently; honor copy_mode for large .pt blobs
            eff_mode = "copy" if (copy_mode == "auto" and src.suffix == ".json") else copy_mode
            used = _copy_or_hardlink_file(src, dst, copy_mode=eff_mode)
            modes_used.add(used)
            digest = sha256_file(dst)
            sz = int(dst.stat().st_size)
            total_bytes += sz
            file_entries[rel] = {
                "bytes": sz,
                "sha256": digest,
                "copy_mode": used,
            }

        # Refuse to snapshot a torn generation where metadata.json != trainer_state.pt!
        torn_err = _check_torn_checkpoint_metadata(staging_dir, file_entries)
        if torn_err is not None:
            raise RuntimeError(f"Refusing to snapshot {ckpt_dir}: {torn_err}")

        ckpt_metadata: Dict[str, Any] = {}
        meta_file = staging_dir / "metadata.json"
        if meta_file.is_file():
            ckpt_metadata = json.loads(meta_file.read_text(encoding="utf-8"))

        manifest: Dict[str, Any] = {
            "schema_version": "1.0.0",
            "tag": tag,
            "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source_ckpt_dir": str(ckpt_dir.resolve()),
            "copy_mode_requested": copy_mode,
            "copy_modes_used": sorted(modes_used),
            "step": ckpt_metadata.get("step"),
            "total_tokens": ckpt_metadata.get("total_tokens"),
            "phase_mode": ckpt_metadata.get("phase_mode"),
            "run_telemetry": ckpt_metadata.get("run_telemetry", {}),
            "total_bytes": int(total_bytes),
            "num_files": len(file_entries),
            "files": file_entries,
        }

        manifest_path = staging_dir / "snapshot_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())

        # Carbon B P1-6: enforce true read-only immutability (0o444) on EVERY snapshot file!
        # (Atomic os.replace in latest/ only requires directory write perms, while accidental
        # in-place open('wb') on a hardlinked inode immediately fails with PermissionError!)
        for rel in list(file_entries.keys()) + ["snapshot_manifest.json"]:
            os.chmod(staging_dir / rel, 0o444)

        _fsync_dir(staging_dir)

        if final_dir.exists() and force:
            old_dir = snapshots_dir / f".{tag}.old.{os.getpid()}"
            os.replace(final_dir, old_dir)
            try:
                os.replace(staging_dir, final_dir)
            except Exception:
                os.replace(old_dir, final_dir)
                raise
            _rmtree_readonly_safe(old_dir)
        else:
            os.replace(staging_dir, final_dir)
        _fsync_dir(snapshots_dir)
        return manifest
    except Exception:
        _rmtree_readonly_safe(staging_dir)
        raise


def verify_snapshot(snapshot_dir: Path) -> Dict[str, Any]:
    """Verify manifest schema, path safety, file sizes, SHA-256 digests, and torn-metadata parity."""
    snapshot_dir = Path(snapshot_dir)
    errors: List[str] = []
    if not snapshot_dir.is_dir():
        return {"valid": False, "snapshot_dir": str(snapshot_dir), "errors": ["Snapshot directory not found"]}

    manifest_path = snapshot_dir / "snapshot_manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        return {"valid": False, "snapshot_dir": str(snapshot_dir), "errors": ["Missing or symlinked snapshot_manifest.json"]}

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"valid": False, "snapshot_dir": str(snapshot_dir), "errors": [f"Corrupt manifest JSON: {exc}"]}

    if not isinstance(manifest, dict):
        return {"valid": False, "snapshot_dir": str(snapshot_dir), "errors": ["Manifest root must be a JSON object"]}

    expected_files = manifest.get("files")
    if not isinstance(expected_files, dict) or not expected_files:
        return {
            "valid": False,
            "tag": manifest.get("tag"),
            "snapshot_dir": str(snapshot_dir),
            "verified_files": 0,
            "expected_files": 0,
            "errors": ["Manifest has empty or non-object 'files' map"],
        }

    verified_count = 0
    verified_entries: Dict[str, Dict[str, Any]] = {}
    safe_keys: set[str] = set()

    for rel, spec in expected_files.items():
        if not isinstance(spec, dict) or not isinstance(spec.get("bytes"), int) or not isinstance(spec.get("sha256"), str):
            errors.append(f"Malformed manifest entry for {rel!r}")
            continue
        try:
            fpath = _validate_manifest_relpath(rel, snapshot_dir)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        safe_keys.add(rel)
        if not fpath.is_file():
            errors.append(f"Missing file: {rel}")
            continue
        actual_sz = int(fpath.stat().st_size)
        exp_sz = int(spec["bytes"])
        if actual_sz != exp_sz:
            errors.append(f"Size mismatch on {rel}: expected {exp_sz}, got {actual_sz}")
            continue
        actual_sha = sha256_file(fpath)
        exp_sha = str(spec["sha256"])
        if actual_sha.lower() != exp_sha.lower():
            errors.append(
                f"SHA-256 mismatch on {rel}: expected {exp_sha[:16]}..., got {actual_sha[:16]}..."
            )
            continue
        verified_count += 1
        verified_entries[rel] = {"bytes": actual_sz, "sha256": actual_sha}

    # Torn-metadata cross-check
    if not errors:
        torn_err = _check_torn_checkpoint_metadata(snapshot_dir, verified_entries)
        if torn_err is not None:
            errors.append(torn_err)

    # Check for unexpected / untracked / symlink / .tmp files
    actual_rel_set: set[str] = set()
    for p in sorted(snapshot_dir.rglob("*")):
        if p.is_symlink():
            errors.append(f"Unexpected symlink: {p.relative_to(snapshot_dir).as_posix()}")
            continue
        if p.is_file():
            rel = p.relative_to(snapshot_dir).as_posix()
            if ".tmp" in p.name:
                errors.append(f"Unexpected .tmp file: {rel}")
            if rel != "snapshot_manifest.json":
                actual_rel_set.add(rel)

    extra = sorted(actual_rel_set - safe_keys)
    for rel in extra:
        errors.append(f"Untracked extra file in snapshot: {rel}")

    return {
        "valid": len(errors) == 0,
        "tag": manifest.get("tag"),
        "snapshot_dir": str(snapshot_dir),
        "verified_files": verified_count,
        "expected_files": len(expected_files),
        "step": manifest.get("step"),
        "total_tokens": manifest.get("total_tokens"),
        "errors": errors,
    }


def restore_snapshot(
    *,
    snapshots_dir: Path,
    tag: str,
    target_dir: Path,
) -> Dict[str, Any]:
    """Verify snapshot integrity, then atomically restore fresh writable (0o644) copies."""
    validate_tag(tag)
    snap_dir = Path(snapshots_dir) / tag
    ver = verify_snapshot(snap_dir)
    if not ver["valid"]:
        raise RuntimeError(f"Refusing to restore corrupted snapshot {tag!r}: {ver['errors']}")

    manifest = json.loads((snap_dir / "snapshot_manifest.json").read_text(encoding="utf-8"))
    target_dir = Path(target_dir)
    target_dir.parent.mkdir(parents=True, exist_ok=True)

    stage_dir = target_dir.parent / f".{target_dir.name}.restore.tmp.{os.getpid()}"
    if stage_dir.exists():
        _rmtree_readonly_safe(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=False)

    try:
        for rel, spec in manifest["files"].items():
            src = _validate_manifest_relpath(rel, snap_dir)
            dst = _validate_manifest_relpath(rel, stage_dir)
            # ALWAYS copy (never hardlink) when restoring so immutable snapshot stays isolated!
            _copy_or_hardlink_file(src, dst, copy_mode="copy")
            os.chmod(dst, 0o644)
            if sha256_file(dst).lower() != str(spec["sha256"]).lower():
                raise RuntimeError(f"Post-copy SHA-256 mismatch while restoring {rel}")
        _fsync_dir(stage_dir)

        backup_dir: Optional[Path] = None
        if target_dir.exists():
            backup_dir = target_dir.parent / f".{target_dir.name}.pre_restore.{os.getpid()}"
            if backup_dir.exists():
                _rmtree_readonly_safe(backup_dir)
            os.replace(target_dir, backup_dir)

        try:
            os.replace(stage_dir, target_dir)
        except Exception:
            if backup_dir is not None and backup_dir.exists():
                os.replace(backup_dir, target_dir)
            raise

        _fsync_dir(target_dir.parent)
        if backup_dir is not None and backup_dir.exists():
            _rmtree_readonly_safe(backup_dir)

        leftovers = [p.relative_to(target_dir).as_posix() for p in target_dir.rglob("*") if ".tmp" in p.name]
        if leftovers:
            raise RuntimeError(f"Unexpected .tmp files after restore: {leftovers}")

        return {
            "restored": True,
            "tag": tag,
            "target_dir": str(target_dir),
            "step": manifest.get("step"),
            "total_tokens": manifest.get("total_tokens"),
            "restored_files": len(manifest["files"]),
        }
    except Exception:
        _rmtree_readonly_safe(stage_dir)
        raise


def list_snapshots(snapshots_dir: Path) -> List[Dict[str, Any]]:
    snapshots_dir = Path(snapshots_dir)
    if not snapshots_dir.is_dir():
        return []
    out: List[Dict[str, Any]] = []
    for child in sorted(snapshots_dir.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        mp = child / "snapshot_manifest.json"
        if mp.is_file():
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
                out.append(
                    {
                        "tag": m.get("tag", child.name),
                        "step": m.get("step"),
                        "total_tokens": m.get("total_tokens"),
                        "phase_mode": m.get("phase_mode"),
                        "total_bytes": m.get("total_bytes"),
                        "num_files": m.get("num_files"),
                        "created_at_utc": m.get("created_at_utc"),
                    }
                )
            except Exception:
                out.append({"tag": child.name, "error": "corrupt_manifest"})
    return out


def archive_to_hf(
    *,
    snapshots_dir: Path,
    tag: str,
    repo_id: str,
    repo_type: str = "model",
    path_in_repo: Optional[str] = None,
    execute: bool = False,
    prune_local_after_verify: bool = False,
    hf_api: Optional[Any] = None,
) -> Dict[str, Any]:
    """Archive a verified local snapshot to HuggingFace Hub (strictly opt-in; defaults to dry-run)."""
    validate_tag(tag)
    if not repo_id or "/" not in repo_id:
        raise ValueError(f"Expected HuggingFace repo_id 'owner/repo', got {repo_id!r}")

    snap_dir = Path(snapshots_dir) / tag
    ver = verify_snapshot(snap_dir)
    if not ver["valid"]:
        raise RuntimeError(f"Refusing to archive corrupted snapshot {tag!r}: {ver['errors']}")

    manifest = json.loads((snap_dir / "snapshot_manifest.json").read_text(encoding="utf-8"))
    remote_prefix = (path_in_repo or f"daily_snapshots/{tag}").strip("/")

    upload_files = dict(manifest["files"])
    manifest_sha = sha256_file(snap_dir / "snapshot_manifest.json")
    manifest_sz = int((snap_dir / "snapshot_manifest.json").stat().st_size)
    upload_files["snapshot_manifest.json"] = {
        "bytes": manifest_sz,
        "sha256": manifest_sha,
    }

    plan: Dict[str, Any] = {
        "mode": "execute" if execute else "dry_run",
        "tag": tag,
        "repo_id": repo_id,
        "repo_type": repo_type,
        "path_in_repo": remote_prefix,
        "local_snapshot_dir": str(snap_dir),
        "total_bytes": int(sum(int(v["bytes"]) for v in upload_files.values())),
        "files": {
            f"{remote_prefix}/{rel}": {
                "local_rel": rel,
                "bytes": int(spec["bytes"]),
                "sha256": str(spec["sha256"]),
            }
            for rel, spec in upload_files.items()
        },
        "prune_local_after_verify": bool(prune_local_after_verify),
        "uploaded": False,
        "remote_verified": False,
        "pruned_local": False,
    }

    if not execute:
        return plan

    if hf_api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    else:
        api = hf_api

    commit_info = api.upload_folder(
        folder_path=str(snap_dir),
        repo_id=repo_id,
        repo_type=repo_type,
        path_in_repo=remote_prefix,
        commit_message=f"Archive Core0 M3 rollback snapshot {tag} (step={manifest.get('step')})",
    )
    commit_oid = getattr(commit_info, "oid", None)
    if not commit_oid or not isinstance(commit_oid, str):
        raise RuntimeError(
            "HF upload_folder returned missing commit oid; refusing to mark remote verified or prune local snapshot!"
        )
    plan["uploaded"] = True
    plan["commit_oid"] = commit_oid
    plan["commit_url"] = getattr(commit_info, "commit_url", None)

    # Pin remote verification strictly to the uploaded commit_oid!
    remote_paths = list(plan["files"].keys())
    path_infos = api.get_paths_info(
        repo_id=repo_id,
        paths=remote_paths,
        repo_type=repo_type,
        revision=commit_oid,
    )
    info_by_path = {getattr(pi, "path", ""): pi for pi in path_infos}
    verify_errors: List[str] = []
    for rpath, fspec in plan["files"].items():
        pi = info_by_path.get(rpath)
        if pi is None:
            verify_errors.append(f"Remote file missing after upload: {rpath}")
            continue
        remote_sz = getattr(pi, "size", None)
        if remote_sz is None:
            verify_errors.append(f"Remote size missing for {rpath}")
        elif int(remote_sz) != int(fspec["bytes"]):
            verify_errors.append(f"Remote size mismatch on {rpath}: {remote_sz} != {fspec['bytes']}")

        lfs = getattr(pi, "lfs", None)
        remote_sha = None
        if isinstance(lfs, dict):
            remote_sha = lfs.get("sha256")
        elif lfs is not None:
            remote_sha = getattr(lfs, "sha256", None)

        if remote_sha is not None:
            if str(remote_sha).lower() != str(fspec["sha256"]).lower():
                verify_errors.append(
                    f"Remote LFS SHA-256 mismatch on {rpath}: {remote_sha} != {fspec['sha256']}"
                )
        else:
            downloaded = api.hf_hub_download(
                repo_id=repo_id,
                filename=rpath,
                repo_type=repo_type,
                revision=commit_oid,
                force_download=True,
            )
            dl_sha = sha256_file(Path(downloaded))
            if dl_sha.lower() != str(fspec["sha256"]).lower():
                verify_errors.append(
                    f"Remote non-LFS SHA-256 mismatch on {rpath}: {dl_sha} != {fspec['sha256']}"
                )

    if verify_errors:
        plan["remote_verify_errors"] = verify_errors
        raise RuntimeError(f"Remote HF verification failed (local copy preserved!): {verify_errors}")

    plan["remote_verified"] = True

    if prune_local_after_verify:
        _rmtree_readonly_safe(snap_dir)
        plan["pruned_local"] = True
        tombstone_path = Path(snapshots_dir) / f"{tag}.archived.json"
        plan["tombstone_path"] = str(tombstone_path)
        tmp_tomb = tombstone_path.with_name(f"{tombstone_path.name}.tmp.{os.getpid()}")
        with open(tmp_tomb, "w", encoding="utf-8") as f:
            json.dump(plan, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_tomb, tombstone_path)
        _fsync_dir(Path(snapshots_dir))

    return plan


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Core 0 Stage C3 (M3) Rollback Snapshot Archive & Opt-In HF Offload Manager."
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_save = sub.add_parser("save-snapshot", help="Create immutable atomic rollback snapshot.")
    p_save.add_argument("--ckpt-dir", type=Path, default=DEFAULT_LATEST_DIR)
    p_save.add_argument("--snapshots-dir", type=Path, default=DEFAULT_SNAPSHOTS_DIR)
    p_save.add_argument("--tag", type=str, required=True)
    p_save.add_argument("--copy-mode", choices=("auto", "copy", "hardlink"), default="auto")
    p_save.add_argument("--force", action="store_true", default=False)

    p_ver = sub.add_parser("verify-snapshot", help="Verify SHA-256 checksums of a snapshot.")
    p_ver.add_argument("--snapshots-dir", type=Path, default=DEFAULT_SNAPSHOTS_DIR)
    p_ver.add_argument("--tag", type=str, default=None)
    p_ver.add_argument("--snapshot-path", type=Path, default=None)

    p_rest = sub.add_parser("restore-snapshot", help="Verify and atomically restore a snapshot.")
    p_rest.add_argument("--snapshots-dir", type=Path, default=DEFAULT_SNAPSHOTS_DIR)
    p_rest.add_argument("--tag", type=str, required=True)
    p_rest.add_argument("--target", type=Path, default=DEFAULT_LATEST_DIR)

    p_list = sub.add_parser("list-snapshots", help="List available rollback snapshots.")
    p_list.add_argument("--snapshots-dir", type=Path, default=DEFAULT_SNAPSHOTS_DIR)

    p_hf = sub.add_parser("archive-to-hf", help="Opt-in HuggingFace archive helper (defaults to --dry-run).")
    p_hf.add_argument("--snapshots-dir", type=Path, default=DEFAULT_SNAPSHOTS_DIR)
    p_hf.add_argument("--tag", type=str, required=True)
    p_hf.add_argument("--repo", type=str, required=True)
    p_hf.add_argument("--repo-type", type=str, default="model")
    p_hf.add_argument("--path-in-repo", type=str, default=None)
    mode_grp = p_hf.add_mutually_exclusive_group()
    mode_grp.add_argument("--dry-run", dest="execute", action="store_false", help="Plan only (default; 0 network calls).")
    mode_grp.add_argument("--execute", dest="execute", action="store_true", help="Actually upload to HuggingFace Hub.")
    p_hf.set_defaults(execute=False)
    p_hf.add_argument("--prune-local-after-verify", action="store_true", default=False)

    return p


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "save-snapshot":
        res = save_snapshot(
            ckpt_dir=args.ckpt_dir,
            snapshots_dir=args.snapshots_dir,
            tag=args.tag,
            copy_mode=args.copy_mode,
            force=args.force,
        )
        print(json.dumps(res, indent=2))
    elif args.command == "verify-snapshot":
        if args.snapshot_path is not None:
            sdir = args.snapshot_path
        elif args.tag is not None:
            validate_tag(args.tag)
            sdir = args.snapshots_dir / args.tag
        else:
            parser.error("verify-snapshot requires either --tag or --snapshot-path")
        res = verify_snapshot(sdir)
        print(json.dumps(res, indent=2))
        if not res["valid"]:
            sys.exit(1)
    elif args.command == "restore-snapshot":
        res = restore_snapshot(
            snapshots_dir=args.snapshots_dir,
            tag=args.tag,
            target_dir=args.target,
        )
        print(json.dumps(res, indent=2))
    elif args.command == "list-snapshots":
        res = list_snapshots(args.snapshots_dir)
        print(json.dumps(res, indent=2))
    elif args.command == "archive-to-hf":
        res = archive_to_hf(
            snapshots_dir=args.snapshots_dir,
            tag=args.tag,
            repo_id=args.repo,
            repo_type=args.repo_type,
            path_in_repo=args.path_in_repo,
            execute=bool(args.execute),
            prune_local_after_verify=bool(args.prune_local_after_verify),
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
