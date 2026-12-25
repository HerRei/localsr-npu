# Copyright (c) 2026 Hermes Reisner
# SPDX-License-Identifier: AGPL-3.0-only
# Licensed under GNU AGPL v3 only; see LICENSE and LICENSE-EXCEPTIONS.

"""Isolated child-process helpers for background Core ML conversion and NPU driver checks.

Converting a Core ML program in-process holds the Python GIL and slows concurrent PyTorch
tiles, and compiling an OpenVINO NPU graph or probing a DirectML/OpenVINO driver can crash
or hang in native C++ code that Python cannot interrupt. When ``localsr_npu`` runs under a
normal Python interpreter, those steps run in a short-lived ``python -m localsr_npu._child``
subprocess with ``stdin=DEVNULL``. When embedded inside a frozen third-party application
(``sys.frozen`` is True), ``sys.executable`` is the host program rather than Python, so
callers fall back to in-process execution inside ``bounded_preparation``.
"""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import os
import signal
import subprocess
import sys
import threading
import time
import weakref

_lock = threading.Lock()
_running: weakref.WeakKeyDictionary[subprocess.Popen, _ChildEntry] = weakref.WeakKeyDictionary()


def _is_windows() -> bool:
    return os.name == "nt"


# Windows DWORDs are 32 bits even on 64-bit hosts. Keep these layouts testable
# on POSIX, where ctypes.c_ulong can be 64 bits.
class _BasicLimits(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", ctypes.c_uint32),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_uint32),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_uint32),
        ("SchedulingClass", ctypes.c_uint32),
    ]


class _IOCounters(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimits),
        ("IoInfo", _IOCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _BasicAccounting(ctypes.Structure):
    _fields_ = [
        ("TotalUserTime", ctypes.c_int64),
        ("TotalKernelTime", ctypes.c_int64),
        ("ThisPeriodTotalUserTime", ctypes.c_int64),
        ("ThisPeriodTotalKernelTime", ctypes.c_int64),
        ("TotalPageFaultCount", ctypes.c_uint32),
        ("TotalProcesses", ctypes.c_uint32),
        ("ActiveProcesses", ctypes.c_uint32),
        ("TotalTerminatedProcesses", ctypes.c_uint32),
    ]


_SYNCHRONIZE = 0x00100000
_ERROR_MORE_DATA = 234
_WAIT_OBJECT_0 = 0


def _process_id_list(capacity: int):
    class _ProcessIdList(ctypes.Structure):
        _fields_ = [
            ("NumberOfAssignedProcesses", ctypes.c_uint32),
            ("NumberOfProcessIdsInList", ctypes.c_uint32),
            ("ProcessIdList", ctypes.c_size_t * capacity),
        ]

    return _ProcessIdList()


def _windows_kernel32():
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = (
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    )
    kernel.SetInformationJobObject.restype = wintypes.BOOL
    kernel.QueryInformationJobObject.argtypes = (
        *kernel.SetInformationJobObject.argtypes,
        ctypes.POINTER(wintypes.DWORD),
    )
    kernel.QueryInformationJobObject.restype = wintypes.BOOL
    kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    kernel.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
    kernel.TerminateJobObject.restype = wintypes.BOOL
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.CloseHandle.restype = wintypes.BOOL
    return kernel


def _process_handle(process: subprocess.Popen) -> int | None:
    raw_handle = getattr(process, "_handle", None)
    if raw_handle is None:
        return None
    try:
        return int(raw_handle)
    except (TypeError, ValueError):
        return None


class _WindowsJob:
    def __init__(self, kernel, handle):
        self.kernel = kernel
        self.handle = handle
        self.close = weakref.finalize(self, kernel.CloseHandle, handle)

    @classmethod
    def attach(cls, process: subprocess.Popen) -> _WindowsJob | None:
        proc_handle = _process_handle(process)
        if proc_handle is None:
            return None
        kernel = _windows_kernel32()
        handle = kernel.CreateJobObjectW(None, None)
        if not handle:
            return None
        job = cls(kernel, handle)
        limits = _ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        try:
            if kernel.SetInformationJobObject(
                handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)
            ) and kernel.AssignProcessToJobObject(handle, proc_handle):
                return job
        except OSError:
            job.close()
            raise
        job.close()
        return None

    def _active(self) -> int:
        info = _BasicAccounting()
        if not self.kernel.QueryInformationJobObject(
            self.handle, 1, ctypes.byref(info), ctypes.sizeof(info), None
        ):
            raise OSError("Could not query job accounting")
        return info.ActiveProcesses

    def _member_pids(self) -> list[int]:
        set_err = getattr(ctypes, "set_last_error", None)
        get_err = getattr(ctypes, "get_last_error", None)
        capacity = 16
        for attempt in range(8):
            buf = _process_id_list(capacity)
            if set_err is not None:
                set_err(0)
            ok = self.kernel.QueryInformationJobObject(
                self.handle, 3, ctypes.byref(buf), ctypes.sizeof(buf), None
            )
            assigned = buf.NumberOfAssignedProcesses
            count = buf.NumberOfProcessIdsInList
            if ok:
                if isinstance(assigned, int) and assigned > capacity and attempt < 7:
                    capacity = max(capacity * 2, assigned + 4)
                    continue
                if not isinstance(count, int) or count <= 0:
                    return []
                return [
                    int(buf.ProcessIdList[i])
                    for i in range(min(count, capacity))
                    if int(buf.ProcessIdList[i]) > 0
                ]
            if get_err is not None and get_err() == _ERROR_MORE_DATA:
                capacity = max(
                    capacity * 2,
                    assigned + 4
                    if isinstance(assigned, int) and assigned > capacity
                    else capacity * 2,
                )
                continue
            return []
        return []

    def stop(self, grace: float) -> bool:
        """Wait for the last member to release its files, even if the shim has exited."""
        if not self._active():
            return True
        # ActiveProcesses drops to 0 before ObKillProcess finishes closing open file
        # handles; waiting on SYNCHRONIZE process handles waits until handles are closed.
        handles: list[int] = []
        for pid in self._member_pids():
            proc_handle = self.kernel.OpenProcess(_SYNCHRONIZE, False, pid)
            if proc_handle:
                handles.append(proc_handle)
        try:
            if not self.kernel.TerminateJobObject(self.handle, 1):
                return False
            deadline = time.monotonic() + max(grace, 5.0)
            for proc_handle in handles:
                remaining_ms = max(0, int((deadline - time.monotonic()) * 1000))
                if self.kernel.WaitForSingleObject(proc_handle, remaining_ms) != _WAIT_OBJECT_0:
                    return False
            while self._active():
                if time.monotonic() >= deadline:
                    return False
                time.sleep(0.01)
            return True
        finally:
            for proc_handle in handles:
                self.kernel.CloseHandle(proc_handle)


class _ChildEntry:
    def __init__(self, process: subprocess.Popen):
        self.lock = threading.Lock()
        self.stopped = False
        self.job: _WindowsJob | None = None
        self.assignment_failed = False
        if _is_windows() and process.poll() is None and _process_handle(process) is not None:
            # A host job can forbid nested jobs; keep the process usable in that case.
            with contextlib.suppress(OSError):
                self.job = _WindowsJob.attach(process)
            self.assignment_failed = self.job is None


def track_child(process: subprocess.Popen) -> subprocess.Popen:
    """Attach process-tree tracking (Windows Job Object on NT) to a spawned child."""
    with _lock:
        if process not in _running:
            _running[process] = _ChildEntry(process)
    return process


def _taskkill(pid: int) -> None:
    with contextlib.suppress(OSError, subprocess.TimeoutExpired):
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=0x0800_0000,  # CREATE_NO_WINDOW
            timeout=5,
            check=False,
        )


def can_spawn_child() -> bool:
    """True when ``sys.executable -m localsr_npu._child`` launches Python cleanly."""
    if getattr(sys, "frozen", False):
        return False
    return bool(sys.executable) and os.path.isfile(sys.executable)


def child_command(*arguments: str) -> list[str]:
    """Command line to invoke this module in a clean Python child process."""
    return [sys.executable, "-m", "localsr_npu._child", *arguments]


def child_environment(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for a child process, preserving ``PYTHONPATH`` so uninstalled checkouts work."""
    env = dict(os.environ)
    package_src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    existing = env.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p]
    if package_src not in parts:
        env["PYTHONPATH"] = os.pathsep.join([package_src, *parts])
    if extra:
        env.update(extra)
    return env


def start_child(
    command: list[str],
    *,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    env: dict[str, str] | None = None,
) -> subprocess.Popen:
    """Launch a child process with ``stdin=DEVNULL`` (prevents Windows console stdin hangs)
    and process-group / Windows Job Object isolation so it can be terminated cleanly."""
    kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": stdout,
        "stderr": stderr,
        "env": child_environment(env),
    }
    if _is_windows():
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
            subprocess, "CREATE_NO_WINDOW", 0
        )
        kwargs["creationflags"] = flags
    else:
        kwargs["start_new_session"] = True
    process = subprocess.Popen(command, **kwargs)
    return track_child(process)


def _terminate_process_group(
    process: subprocess.Popen, *, grace: float, assignment_failed: bool
) -> None:
    if process.poll() is not None:
        return
    if _is_windows() and assignment_failed and _process_handle(process) is not None:
        _taskkill(process.pid)
    try:
        if not _is_windows():
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGTERM)
        process.terminate()
    except OSError:
        return
    try:
        process.wait(timeout=grace)
        return
    except subprocess.TimeoutExpired:
        pass
    with contextlib.suppress(OSError):
        if not _is_windows():
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)
        process.kill()
    with contextlib.suppress(subprocess.TimeoutExpired, OSError):
        process.wait(timeout=1.0)


def stop_child(process: subprocess.Popen, *, grace: float = 2.0) -> None:
    """Ensure ``process`` and any Windows Job Object members have exited and closed files."""
    with _lock:
        entry = _running.pop(process, None)
    if entry is None:
        _terminate_process_group(process, grace=grace, assignment_failed=False)
        return
    with entry.lock:
        if entry.stopped:
            return
        if entry.job is not None:
            try:
                if entry.job.stop(grace):
                    with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                        process.wait(timeout=2.0)
                    entry.stopped = True
                    return
            except OSError:
                pass
            finally:
                entry.job.close()
                entry.job = None
            entry.assignment_failed = True
        _terminate_process_group(process, grace=grace, assignment_failed=entry.assignment_failed)
        entry.stopped = True


@atexit.register
def _cleanup_children() -> None:
    with _lock:
        active = list(_running)
    for process in active:
        stop_child(process, grace=0.5)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        return 2
    mode, rest = args[0], args[1:]
    if mode == "--coreml-convert":
        from ._coreml import convert_main

        return convert_main(rest)
    if mode == "--gpu-preflight":
        from ._onnx import preflight_child_main

        return preflight_child_main(rest)
    if mode == "--npu-compile":
        from ._onnx import compile_child_main

        return compile_child_main(rest)
    print(f"Unknown localsr_npu._child mode: {mode}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
