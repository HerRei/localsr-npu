# Copyright (c) 2026 Hermes Reisner
# SPDX-License-Identifier: AGPL-3.0-only
# Licensed under GNU AGPL v3 only; see LICENSE and LICENSE-EXCEPTIONS.

"""Crash notes, preflight subprocesses and isolated NPU compiles for ONNX Runtime devices.

A native fault inside a graphics or NPU driver ends the process before Python handlers run.
Two guards protect callers:
- ``CrashNotes`` records active driver calls and remembers native faults across calls,
  invalidating records automatically when the package version or driver changes.
- Before the first session on a DirectML or OpenVINO GPU, ``run`` probes a single
  convolution in a child process (``python -m localsr_npu._child --gpu-preflight``).
  Similarly, ``compile_npu`` runs the first OpenVINO NPU graph compile in a child process
  (``--npu-compile``) so a hung compiler can be killed cleanly without taking down the
  caller's process.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from . import _child, _preparation

logger = logging.getLogger(__name__)

GATE_CACHE_ENV = "LOCALSR_ONNX_GATE_CACHE"
CRASHED_ENGINE_ENV = "LOCALSR_CRASHED_ENGINE"
HUNG_ENGINE_ENV = "LOCALSR_HUNG_ENGINE"
PREFLIGHT_ARGUMENT = "--gpu-preflight"
COMPILE_ARGUMENT = "--npu-compile"
CHILD_ENV = "LOCALSR_GPU_PREFLIGHT_CHILD"
TIMEOUT_SECONDS = 300.0
STALE_NOTE_SECONDS = 3600.0
UNTESTED = 2

_NPU_COMPILER_MISSING_FRAGMENTS = (
    "ze_result_error_unsupported_feature",
    "0x78000003",
)
_IGNORABLE_STDERR_LINE = "(null): No such file or directory"

_STATE_LOCK = threading.Lock()
_CRASHED: dict[str, str] = {}
_CRASHED_RECORDS: dict[str, dict] = {}
_PREFLIGHT_TRIED: set[str] = set()
_PREFLIGHT_TIMEOUTS: set[str] = set()
COMPILE_TIMEOUTS: set[str] = set()


def _filter_stderr_lines(lines: list[str]) -> list[str]:
    return [line for line in lines if line.strip() != _IGNORABLE_STDERR_LINE]


def current_package_version() -> str:
    try:
        from ._version import __version__

        return str(__version__)
    except Exception:  # noqa: BLE001
        return "unknown"


def gate_cache_directory(cache_dir: str | os.PathLike[str] | None = None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    override = os.environ.get(GATE_CACHE_ENV)
    if override:
        return Path(override).expanduser()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "localsr-npu" / "onnx"
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "localsr-npu" / "onnx"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "localsr-npu" / "onnx"


def native_fault(returncode: int | None) -> bool:
    """Whether a process died of a fault in native code (SIGSEGV/SIGABRT/NTSTATUS crash)."""
    if returncode is None:
        return False
    if os.name == "nt":
        return returncode == 3 or (returncode & 0xFFFFFFFF) >= 0xC0000000
    faults = {signal.SIGSEGV, signal.SIGBUS, signal.SIGILL, signal.SIGFPE, signal.SIGABRT}
    return returncode < 0 and -returncode in faults


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}-{threading.get_ident()}.tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


class CrashNotes:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._local = threading.local()

    def _depths(self) -> dict[str, int]:
        depths = getattr(self._local, "depth", None)
        if depths is None:
            depths = {}
            self._local.depth = depths
        return depths

    @staticmethod
    def _digest(key: str) -> str:
        return hashlib.sha256(key.encode()).hexdigest()[:16]

    def _note(self, key: str) -> Path:
        return (
            self.directory
            / f"running-{self._digest(key)}-{os.getpid()}-{threading.get_ident()}.json"
        )

    def _record(self, key: str) -> Path:
        return self.directory / f"crash-{self._digest(key)}.json"

    def crashed(self, key: str) -> str | None:
        with _STATE_LOCK:
            if key in _CRASHED:
                return _CRASHED[key]
        entry = _read_json(self._record(key))
        return str(entry.get("cause", "engine")) if entry.get("key") == key else None

    def mark(
        self,
        key: str,
        cause: str,
        *,
        device_id: str | None = None,
        device_name: str | None = None,
        family: str | None = None,
        driver: str | None = None,
        app_version: str | None = None,
    ) -> bool:
        record: dict[str, object] = {
            "key": key,
            "cause": cause,
            "recorded": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        if device_id:
            record["device_id"] = device_id
        if device_name:
            record["device_name"] = device_name
        if family:
            record["family"] = family
        if driver:
            record["driver"] = driver
        if app_version:
            record["app_version"] = app_version
        with _STATE_LOCK:
            _CRASHED[key] = cause
            _CRASHED_RECORDS[key] = record
        try:
            _write_json(self._record(key), record)
        except OSError:
            logger.warning("Could not store the GPU crash record", exc_info=True)
            return False
        return True

    def running(self) -> list[dict]:
        notes = []
        try:
            paths = list(self.directory.glob("running-*.json"))
        except OSError:
            paths = []
        for path in paths:
            notes.append({**_read_json(path), "path": path})
        return notes

    @contextmanager
    def watch(
        self,
        key: str,
        *,
        device_id: str | None = None,
        device_name: str | None = None,
        family: str | None = None,
        driver: str | None = None,
        app_version: str | None = None,
    ):
        depths = self._depths()
        if depths.get(key):
            depths[key] += 1
            try:
                yield
            finally:
                depths[key] -= 1
            return
        depths[key] = 1
        note = self._note(key)
        payload: dict[str, object] = {"key": key, "pid": os.getpid()}
        if device_id:
            payload["device_id"] = device_id
        if device_name:
            payload["device_name"] = device_name
        if family:
            payload["family"] = family
        if driver:
            payload["driver"] = driver
        if app_version:
            payload["app_version"] = app_version
        try:
            _write_json(note, payload)
        except OSError:
            logger.warning("Could not note a GPU call", exc_info=True)
        try:
            yield
        finally:
            depths[key] = 0
            self._remove(note)

    def _remove(self, note: Path) -> None:
        try:
            note.unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not remove a GPU call note", exc_info=True)
            try:
                _write_json(note, {"pid": 0})
            except OSError:
                pass


def _bind_to_this_process(process: subprocess.Popen):
    """Windows: place the child in a Job Object that terminates it if this process exits."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    win_dll = getattr(ctypes, "WinDLL", None)
    if win_dll is None:
        return None

    class Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class Extended(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", Basic),
            ("IoInfo", ctypes.c_uint64 * 6),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel32 = win_dll("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    kernel32.SetInformationJobObject.argtypes = (
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    )
    kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return None
    info = Extended()
    info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    handle = int(getattr(process, "_handle", 0))
    if not (
        handle
        and kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
        and kernel32.AssignProcessToJobObject(job, handle)
    ):
        logger.warning("Could not tie the preflight to the engine: %s", ctypes.get_last_error())
        kernel32.CloseHandle(job)
        return None
    return job


def _release_binding(job) -> None:
    if job is not None and os.name == "nt":
        import ctypes

        win_dll = getattr(ctypes, "WinDLL", None)
        if win_dll is not None:
            win_dll("kernel32").CloseHandle(ctypes.c_void_p(job))


def compile_npu(
    device: str,
    graph: bytes,
    architecture: str,
    stop: threading.Event,
    *,
    cache_dir: Path | None = None,
) -> str:
    """Compile an OpenVINO NPU graph in a child process, filling the shared NPU cache."""
    if not _child.can_spawn_child():
        try:
            from ._onnx import compile_into_cache, resolve_onnx_route

            route = resolve_onnx_route(device)
            if route is None:
                return "failed"
            compile_into_cache(route, graph, architecture, cache_dir=cache_dir)
            return "done"
        except Exception as error:  # noqa: BLE001
            lowered = str(error).lower()
            if any(fragment in lowered for fragment in _NPU_COMPILER_MISSING_FRAGMENTS):
                return "compiler-missing"
            logger.warning("In-process NPU compile failed: %s", error)
            return "failed"

    with tempfile.TemporaryDirectory(
        prefix="localsr-npu-compile-", ignore_cleanup_errors=True
    ) as directory:
        graph_path = Path(directory) / "graph.onnx"
        graph_path.write_bytes(graph)
        log_path = Path(directory) / "child.log"
        extra_env = {CHILD_ENV: "1"}
        if cache_dir is not None:
            extra_env[GATE_CACHE_ENV] = str(cache_dir)
        env = _child.child_environment(extra_env)
        env.pop(CRASHED_ENGINE_ENV, None)
        with log_path.open("wb") as log:
            process = _child.start_child(
                _child.child_command(COMPILE_ARGUMENT, device, str(graph_path), architecture),
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
            )
            job = _bind_to_this_process(process)
            try:
                while process.poll() is None:
                    if stop.wait(0.1):
                        _child.stop_child(process)
                        return "stopped"
            finally:
                _child.stop_child(process)
                _release_binding(job)
        code = process.returncode
        if code == 0:
            return "done"
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        tail = _filter_stderr_lines(log_text.splitlines())[-12:]
        logger.warning("The NPU compile ended with exit code %s:\n%s", code, "\n".join(tail))
        if native_fault(code):
            return "crashed"
        lowered = log_text.lower()
        if any(fragment in lowered for fragment in _NPU_COMPILER_MISSING_FRAGMENTS):
            return "compiler-missing"
        return "failed"


def run(
    device: str,
    cancel_event: threading.Event | None = None,
    status: Callable[[int, int], None] | None = None,
) -> str:
    """Run a 1-convolution GPU preflight in a child process: 'passed', 'crashed', 'timeout' or 'unknown'."""

    def check_cancelled() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Cancelled")

    check_cancelled()
    if not _child.can_spawn_child():
        return "unknown"

    with tempfile.TemporaryDirectory(
        prefix="localsr-gpu-preflight-", ignore_cleanup_errors=True
    ) as directory:
        env = _child.child_environment({CHILD_ENV: "1", GATE_CACHE_ENV: directory})
        env.pop(CRASHED_ENGINE_ENV, None)
        log_path = Path(directory) / "child.log"
        with log_path.open("wb") as log:
            try:
                process = _child.start_child(
                    _child.child_command(PREFLIGHT_ARGUMENT, device),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                )
            except OSError:
                logger.warning("Could not start the GPU preflight", exc_info=True)
                return "unknown"
            job = _bind_to_this_process(process)
            try:
                started = time.monotonic()
                deadline = started + TIMEOUT_SECONDS
                next_status = started
                while process.poll() is None:
                    if status is not None and time.monotonic() >= next_status:
                        next_status = time.monotonic() + _preparation.STATUS_INTERVAL_SECONDS
                        status(
                            round(time.monotonic() - started),
                            max(0, round(deadline - time.monotonic())),
                        )
                    if cancel_event is not None and cancel_event.is_set():
                        _child.stop_child(process)
                        raise InterruptedError("Cancelled")
                    if time.monotonic() > deadline:
                        _child.stop_child(process)
                        logger.warning("The GPU preflight on %s did not finish in time", device)
                        return "timeout"
                    time.sleep(0.1)
            finally:
                _child.stop_child(process)
                _release_binding(job)
        check_cancelled()
        code = process.returncode
        if code == 0:
            return "passed"
        during_gpu_call = bool(CrashNotes(Path(directory)).running())
        tail = _filter_stderr_lines(
            log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        )[-12:]
        logger.warning(
            "The GPU preflight on %s ended with exit code %s%s:\n%s",
            device,
            code,
            " during a GPU call" if during_gpu_call else "",
            "\n".join(tail),
        )
        return "crashed" if during_gpu_call and native_fault(code) else "unknown"


class Passed:
    """GPUs whose preflight finished, by the same key as the crash records."""

    def __init__(self, directory: Path) -> None:
        self.path = directory / "preflight.json"

    def __contains__(self, key: str) -> bool:
        return key in _read_json(self.path)

    def add(self, key: str) -> None:
        entries = _read_json(self.path)
        entries[key] = datetime.now(UTC).isoformat(timespec="seconds")
        try:
            _write_json(self.path, entries)
        except OSError:
            logger.warning("Could not store the GPU preflight result", exc_info=True)
