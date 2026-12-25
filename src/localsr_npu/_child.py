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
import os
import signal
import subprocess
import sys
import threading

_lock = threading.Lock()
_children: set[subprocess.Popen] = set()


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
    and its own process group so it can be terminated cleanly."""
    kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": stdout,
        "stderr": stderr,
        "env": child_environment(env),
    }
    if sys.platform == "win32":
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
            subprocess, "CREATE_NO_WINDOW", 0
        )
        kwargs["creationflags"] = flags
    else:
        kwargs["start_new_session"] = True
    process = subprocess.Popen(command, **kwargs)
    with _lock:
        _children.add(process)
    return process


def stop_child(process: subprocess.Popen, *, grace: float = 2.0) -> None:
    """Ensure ``process`` has exited, escalating to kill after ``grace`` seconds."""
    with _lock:
        _children.discard(process)
    if process.poll() is not None:
        return
    try:
        if sys.platform != "win32":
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
        if sys.platform != "win32":
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)
        process.kill()
    with contextlib.suppress(subprocess.TimeoutExpired, OSError):
        process.wait(timeout=1.0)


@atexit.register
def _cleanup_children() -> None:
    with _lock:
        active = list(_children)
        _children.clear()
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
