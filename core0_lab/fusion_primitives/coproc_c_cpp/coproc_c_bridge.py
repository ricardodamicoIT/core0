# SPDX-License-Identifier: Apache-2.0
"""Python ctypes bridge and parity harness for the Native C++17 `<c>` REPL."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

_CPP_DIR = Path(__file__).resolve().parent
_CORE0_LAB_DIR = _CPP_DIR.parent.parent
if str(_CORE0_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE0_LAB_DIR))

try:
    import coproc_kb_sym as _kb_sym_mod
except Exception:
    _kb_sym_mod = None  # type: ignore[assignment]

_LIB_CACHE: Dict[str, ctypes.CDLL] = {}

_HOST_CALL_CFUNCTYPE = ctypes.CFUNCTYPE(
    ctypes.c_void_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_void_p,
)
_HOST_FREE_CFUNCTYPE = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)


def _secure_build_dir(build_dir: Optional[Path] = None) -> Path:
    if build_dir is not None:
        d = Path(build_dir)
        d.mkdir(parents=True, exist_ok=True)
        return d
    uid = os.getuid() if hasattr(os, "getuid") else 0
    d = Path(tempfile.gettempdir()) / f"core0_fusion_build_{uid}"
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    if hasattr(os, "getuid") and d.stat().st_uid != uid:
        raise PermissionError(f"Unsafe build directory owner on {d}")
    return d


def _abi_tag() -> str:
    libc = "_".join(platform.libc_ver())
    src_hash = hashlib.sha256()
    for fname in ("coproc_c.hpp", "coproc_c_internal.hpp", "coproc_c_num.cpp", "coproc_c.cpp"):
        src_hash.update((_CPP_DIR / fname).read_bytes())
    return f"{platform.machine()}_{libc}_{src_hash.hexdigest()[:12]}"


def build_shared_library(build_dir: Optional[Path] = None, force: bool = False) -> Path:
    """Compile `libcore0_coproc_c.so` with g++ -O2 -std=c++17 -fPIC -shared."""
    target_dir = _secure_build_dir(build_dir)
    so_path = target_dir / f"libcore0_coproc_c_{_abi_tag()}.so"
    if so_path.exists() and not force:
        return so_path

    tmp_so = target_dir / f".tmp_{os.getpid()}_{threading.get_ident()}_{so_path.name}"
    cmd = [
        "g++",
        "-std=c++17",
        "-O2",
        "-fPIC",
        "-shared",
        "-Wall",
        "-Wextra",
        str(_CPP_DIR / "coproc_c_num.cpp"),
        str(_CPP_DIR / "coproc_c.cpp"),
        "-o",
        str(tmp_so),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    os.replace(tmp_so, so_path)
    return so_path


def _load_lib(so_path: Optional[Path] = None) -> ctypes.CDLL:
    path = so_path or build_shared_library()
    key = str(path)
    if key in _LIB_CACHE:
        return _LIB_CACHE[key]
    lib = ctypes.CDLL(key)
    lib.coproc_c_create.argtypes = [ctypes.c_double, ctypes.c_int64]
    lib.coproc_c_create.restype = ctypes.c_void_p
    lib.coproc_c_destroy.argtypes = [ctypes.c_void_p]
    lib.coproc_c_destroy.restype = None
    lib.coproc_c_reset.argtypes = [ctypes.c_void_p]
    lib.coproc_c_reset.restype = None
    lib.coproc_c_set_host_callback.argtypes = [
        ctypes.c_void_p,
        _HOST_CALL_CFUNCTYPE,
        _HOST_FREE_CFUNCTYPE,
        ctypes.c_void_p,
    ]
    lib.coproc_c_set_host_callback.restype = None
    lib.coproc_c_eval_block_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.coproc_c_eval_block_json.restype = ctypes.c_void_p
    lib.coproc_c_splice_think_json.argtypes = [ctypes.c_char_p, ctypes.c_double, ctypes.c_int64]
    lib.coproc_c_splice_think_json.restype = ctypes.c_void_p
    lib.coproc_c_splice_think_with_handle_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.coproc_c_splice_think_with_handle_json.restype = ctypes.c_void_p
    lib.coproc_c_free_str.argtypes = [ctypes.c_void_p]
    lib.coproc_c_free_str.restype = None
    _LIB_CACHE[key] = lib
    return lib


@dataclass
class CppBlockExecResult:
    ok: bool
    rendered: str
    statements: int
    elapsed_ms: float
    observations: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


class NativeCoprocREPL:
    """Persistent Native C++17 `<c>` REPL session bridged via ctypes (`m.*`, `kb.*`, `sym.*`)."""

    def __init__(
        self,
        timeout_s: float = 1.0,
        max_steps: int = 250_000,
        so_path: Optional[Path] = None,
        kb: Optional[Any] = None,
        sym: Optional[Any] = None,
        kb_path: Optional[Union[str, Path]] = None,
        sym_root: Optional[Union[str, Path]] = None,
        host_callback: Optional[Callable[[str, str, str], str]] = None,
    ) -> None:
        self._lib = _load_lib(so_path)
        self._handle = self._lib.coproc_c_create(float(timeout_s) * 1000.0, int(max_steps))
        if not self._handle:
            raise RuntimeError("Failed to create NativeCoprocREPL handle")
        self._lock = threading.Lock()
        self._in_call_tid: Optional[int] = None
        self._cb_ref: Optional[Any] = None
        self._cb_free_ref: Optional[Any] = None
        self._cb_inflight: Dict[int, Any] = {}
        self._cb_inflight_lock = threading.Lock()
        self._kb = kb
        self._sym = sym

        if self._kb is None and kb_path is not None and _kb_sym_mod is not None:
            self._kb = _kb_sym_mod.KBNamespace(source_path=kb_path)
        if self._sym is None and sym_root is not None and _kb_sym_mod is not None:
            self._sym = _kb_sym_mod.SymNamespace(repo_root=sym_root)

        if host_callback is not None:
            self.set_host_callback(host_callback)
        elif self._kb is not None or self._sym is not None:
            self._install_kb_sym_callback()

    def _install_kb_sym_callback(self) -> None:
        if _kb_sym_mod is None:
            raise RuntimeError("coproc_kb_sym module unavailable for host callback bridge")
        kb_obj = self._kb
        sym_obj = self._sym

        def _dispatch(ns: str, method: str, args_json: str) -> str:
            return _kb_sym_mod.dispatch_host_call_json(
                ns, method, args_json, kb=kb_obj, sym=sym_obj
            )

        self.set_host_callback(_dispatch)

    def _acquire_non_reentrant(self) -> None:
        tid = threading.get_ident()
        if self._in_call_tid == tid:
            raise RuntimeError("Re-entrant call into NativeCoprocREPL is forbidden")
        self._lock.acquire()
        self._in_call_tid = tid

    def _release_non_reentrant(self) -> None:
        self._in_call_tid = None
        self._lock.release()

    def set_host_callback(self, callback: Optional[Callable[[str, str, str], str]]) -> None:
        self._acquire_non_reentrant()
        try:
            if not self._handle:
                raise RuntimeError("NativeCoprocREPL handle closed")
            if callback is None:
                self._lib.coproc_c_set_host_callback(
                    self._handle,
                    ctypes.cast(0, _HOST_CALL_CFUNCTYPE),
                    ctypes.cast(0, _HOST_FREE_CFUNCTYPE),
                    None,
                )
                self._cb_ref = None
                self._cb_free_ref = None
                with self._cb_inflight_lock:
                    self._cb_inflight.clear()
                return

            def _trampoline(
                ns_b: Optional[bytes],
                method_b: Optional[bytes],
                args_b: Optional[bytes],
                _user_data: Any,
            ) -> int:
                try:
                    ns_s = ns_b.decode("utf-8") if ns_b else ""
                    method_s = method_b.decode("utf-8") if method_b else ""
                    args_s = args_b.decode("utf-8") if args_b else "{}"
                    out_s = callback(ns_s, method_s, args_s)
                    buf = out_s.encode("utf-8")
                except Exception as exc:
                    err_txt = str(exc)
                    if _kb_sym_mod is not None:
                        try:
                            err_txt = _kb_sym_mod.sanitize_coproc_text(err_txt, max_chars=300)
                        except Exception:
                            err_txt = "Host callback error"
                    buf = json.dumps(
                        {"ok": False, "error_type": type(exc).__name__, "error": err_txt}
                    ).encode("utf-8")
                # Allocate a dedicated per-invocation NUL-terminated buffer freed by `_free_trampoline`.
                c_buf = ctypes.create_string_buffer(buf)
                addr = ctypes.addressof(c_buf)
                with self._cb_inflight_lock:
                    self._cb_inflight[addr] = c_buf
                return addr

            def _free_trampoline(ptr: Optional[int], _user_data: Any) -> None:
                if ptr:
                    with self._cb_inflight_lock:
                        self._cb_inflight.pop(int(ptr), None)

            self._cb_ref = _HOST_CALL_CFUNCTYPE(_trampoline)
            self._cb_free_ref = _HOST_FREE_CFUNCTYPE(_free_trampoline)
            self._lib.coproc_c_set_host_callback(
                self._handle,
                self._cb_ref,
                self._cb_free_ref,
                None,
            )
        finally:
            self._release_non_reentrant()

    def splice_think(self, think_text: str) -> Dict[str, Any]:
        self._acquire_non_reentrant()
        try:
            if not self._handle:
                raise RuntimeError("NativeCoprocREPL handle closed")
            ptr = self._lib.coproc_c_splice_think_with_handle_json(
                self._handle, think_text.encode("utf-8")
            )
            if not ptr:
                raise RuntimeError("coproc_c_splice_think_with_handle_json returned NULL (OOM)")
            try:
                raw = ctypes.cast(ptr, ctypes.c_char_p).value
                if raw is None:
                    raise RuntimeError("coproc_c_splice_think_with_handle_json returned empty string")
                payload = raw.decode("utf-8")
            finally:
                self._lib.coproc_c_free_str(ptr)
            return json.loads(payload)
        finally:
            self._release_non_reentrant()

    def reset(self) -> None:
        self._acquire_non_reentrant()
        try:
            if self._handle:
                self._lib.coproc_c_reset(self._handle)
        finally:
            self._release_non_reentrant()

    def eval_block(self, raw_block: str) -> CppBlockExecResult:
        self._acquire_non_reentrant()
        try:
            if not self._handle:
                raise RuntimeError("NativeCoprocREPL handle closed")
            ptr = self._lib.coproc_c_eval_block_json(self._handle, raw_block.encode("utf-8"))
            if not ptr:
                raise RuntimeError("coproc_c_eval_block_json returned NULL (OOM)")
            try:
                raw = ctypes.cast(ptr, ctypes.c_char_p).value
                if raw is None:
                    raise RuntimeError("coproc_c_eval_block_json returned empty string")
                payload = raw.decode("utf-8")
            finally:
                self._lib.coproc_c_free_str(ptr)
            data = json.loads(payload)
            return CppBlockExecResult(
                ok=bool(data["ok"]),
                rendered=str(data.get("rendered", "")),
                statements=int(data.get("statements", 0)),
                elapsed_ms=float(data.get("elapsed_ms", 0.0)),
                observations=list(data.get("observations", [])),
                errors=list(data.get("errors", [])),
            )
        finally:
            self._release_non_reentrant()

    def close(self) -> None:
        if not hasattr(self, "_lock"):
            return
        if self._in_call_tid == threading.get_ident():
            raise RuntimeError("Cannot close NativeCoprocREPL re-entrantly from host callback")
        with self._lock:
            if getattr(self, "_handle", None):
                self._lib.coproc_c_destroy(self._handle)
                self._handle = None
            self._cb_ref = None
            self._cb_free_ref = None
            with self._cb_inflight_lock:
                self._cb_inflight.clear()

    def __enter__(self) -> "NativeCoprocREPL":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def native_execute_and_splice_think(
    think_text: str,
    timeout_s: float = 1.0,
    max_steps: int = 250_000,
    so_path: Optional[Path] = None,
    kb: Optional[Any] = None,
    sym: Optional[Any] = None,
    kb_path: Optional[Union[str, Path]] = None,
    sym_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    if kb is not None or sym is not None or kb_path is not None or sym_root is not None:
        with NativeCoprocREPL(
            timeout_s=timeout_s,
            max_steps=max_steps,
            so_path=so_path,
            kb=kb,
            sym=sym,
            kb_path=kb_path,
            sym_root=sym_root,
        ) as repl:
            return repl.splice_think(think_text)
    lib = _load_lib(so_path)
    ptr = lib.coproc_c_splice_think_json(
        think_text.encode("utf-8"), float(timeout_s) * 1000.0, int(max_steps)
    )
    if not ptr:
        raise RuntimeError("coproc_c_splice_think_json returned NULL (OOM)")
    try:
        raw = ctypes.cast(ptr, ctypes.c_char_p).value
        if raw is None:
            raise RuntimeError("coproc_c_splice_think_json returned empty string")
        payload = raw.decode("utf-8")
    finally:
        lib.coproc_c_free_str(ptr)
    return json.loads(payload)
