# Copyright (c) 2026 Hermes Reisner
# SPDX-License-Identifier: AGPL-3.0-only
# Licensed under GNU AGPL v3 only; see LICENSE and LICENSE-EXCEPTIONS.

"""Intel NPUs and GPUs through ONNX Runtime's OpenVINO plugin (onnxruntime-ep-openvino).

The plugin carries its own OpenVINO runtime. On Linux, ONNX Runtime 1.28+ enumerates Intel
Core Ultra NPUs through ``/sys/class/accel``; on Windows it finds them through DXCore. When
the plugin or driver is not installed, enumeration simply returns an empty list.
"""

from __future__ import annotations

import functools
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

EP_NAME = "OpenVINOExecutionProvider"
REGISTRATION_NAME = "localsr_npu_openvino"
registration_error = ""


def discovery_key() -> str:
    from ._version import __version__

    return f"openvino-discovery|{__version__}"


def _crash_notes():
    from ._gpu_guard import CrashNotes, gate_cache_directory

    return CrashNotes(gate_cache_directory())


@functools.cache
def plugin_registered() -> bool:
    global registration_error
    notes = _crash_notes()
    if notes.crashed(discovery_key()):
        registration_error = "OpenVINO crashed while listing its devices before"
        return False
    try:
        import onnxruntime as ort
        import onnxruntime_ep_openvino as plugin
    except ImportError:
        return False
    try:
        with notes.watch(discovery_key()):
            ort.disable_telemetry_events()
            ort.register_execution_provider_library(REGISTRATION_NAME, plugin.get_library_path())
    except Exception as error:  # noqa: BLE001
        if "already registered" in str(error).lower():
            return True
        registration_error = f"{type(error).__name__}: {error}"[:500]
        logger.info("OpenVINO plugin could not be registered: %s", error)
        return False
    return True


def _windows_driver(luid: str) -> str | None:
    try:
        raw = bytes.fromhex(luid)
        low, high = int.from_bytes(raw[:4], "little"), int.from_bytes(raw[4:8], "little")
        from ._windows_adapters import directml_adapters

        wanted = f"{high:08x}{low:08x}"
        return next(
            (
                a.get("driver_version")
                for a in directml_adapters(probe=False)
                if a.get("luid") == wanted
            ),
            None,
        )
    except (ValueError, OSError, RuntimeError, AttributeError):
        return None


_LINUX_LIBRARY_DIRECTORIES = (
    "/usr/lib64",
    "/usr/lib64/intel-opencl",
    "/usr/lib/x86_64-linux-gnu",
    "/usr/lib/x86_64-linux-gnu/intel-opencl",
    "/usr/lib",
    "/usr/local/lib",
)
_OPENCL_VENDORS = Path("/etc/OpenCL/vendors")


def _fingerprint(path: Path) -> str:
    resolved = path.resolve()
    info = resolved.stat()
    return f"{resolved.name}:{info.st_size}:{int(info.st_mtime)}"


def _linux_library(name: str, directories) -> Path | None:
    for directory in directories:
        candidate = Path(directory) / name
        if candidate.exists():
            return candidate
    return None


def _intel_gpu_runtimes() -> set[Path]:
    runtimes: set[Path] = set()
    for icd in sorted(_OPENCL_VENDORS.glob("*.icd")):
        try:
            library = icd.read_text(encoding="utf-8").strip().splitlines()[0].strip()
        except (OSError, IndexError):
            continue
        if not Path(library).name.startswith("libigdrcl"):
            continue
        path = (
            Path(library)
            if library.startswith("/")
            else _linux_library(library, _LINUX_LIBRARY_DIRECTORIES)
        )
        if path is not None and path.exists():
            runtimes.add(path.resolve())
    return runtimes


def intel_gpu_runtime_installed() -> bool:
    try:
        return bool(_intel_gpu_runtimes())
    except OSError:
        return False


def _linux_driver() -> str | None:
    runtimes = _intel_gpu_runtimes()
    if len(runtimes) != 1:
        return None
    runtime = runtimes.pop()
    directories = (str(runtime.parent), *_LINUX_LIBRARY_DIRECTORIES)
    parts = [_fingerprint(runtime)]
    for prefix in ("libigc.so", "libigdfcl.so"):
        found = {match.resolve() for d in directories for match in Path(d).glob(f"{prefix}*")}
        if len(found) != 1:
            return None
        parts.append(_fingerprint(found.pop()))
    return "|".join(parts)


def _driver(luid: str) -> str | None:
    try:
        if sys.platform == "win32":
            return _windows_driver(luid)
        if sys.platform == "linux":
            return _linux_driver()
    except OSError:
        return None
    return None


def _number(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _npu_driver(metadata: dict) -> str | None:
    driver = metadata.get("NPU_DRIVER_VERSION")
    if not driver:
        return None
    return f"npu-driver:{driver}|npu-compiler:{metadata.get('NPU_COMPILER_VERSION', '')}"


def _devices(kind: str) -> list[dict]:
    """The plugin's devices of one kind ("GPU" or "NPU"), each with its ONNX Runtime handle."""
    if not plugin_registered():
        return []
    import onnxruntime as ort

    try:
        with _crash_notes().watch(discovery_key()):
            ep_devices = ort.get_ep_devices()
    except Exception as error:  # noqa: BLE001
        logger.info("OpenVINO device enumeration failed: %s", error)
        return []
    found: dict[str, dict] = {}
    for ep_device in ep_devices:
        if ep_device.ep_name != EP_NAME or kind not in str(ep_device.device.type):
            continue
        metadata = dict(ep_device.ep_metadata)
        key = (metadata.get("DEVICE_UUID") or metadata.get("DEVICE_LUID") or "").lower()
        if not key or key in found:
            continue
        found[key] = {
            "key": key,
            "kind": kind,
            "name": metadata.get("FULL_DEVICE_NAME") or f"Intel {kind}",
            "integrated": kind == "NPU" or metadata.get("DEVICE_TYPE") == "integrated",
            "total_memory": _number(metadata.get("GPU_DEVICE_TOTAL_MEM_SIZE")),
            "max_allocation": _number(metadata.get("GPU_DEVICE_MAX_ALLOC_MEM_SIZE")),
            "luid": metadata.get("DEVICE_LUID", ""),
            "device_id": metadata.get("GPU_DEVICE_ID", ""),
            "architecture": metadata.get("DEVICE_ARCHITECTURE", ""),
            "plugin_version": metadata.get("version", ""),
            "driver": (
                _npu_driver(metadata) if kind == "NPU" else _driver(metadata.get("DEVICE_LUID", ""))
            ),
            # Without its compiler (Fedora's driver package has none) an NPU compiles nothing.
            "compiler": metadata.get("NPU_COMPILER_VERSION", "") if kind == "NPU" else "",
            "ep_device": ep_device,
        }
    return [found[key] for key in sorted(found)]


def gpu_devices() -> list[dict]:
    """Intel GPUs visible through OpenVINO."""
    return _devices("GPU")


def npu_devices() -> list[dict]:
    """Intel NPUs (Core Ultra AI Boost), whether or not their compiler is installed."""
    return _devices("NPU")


def npu_compiler_present(device: dict) -> bool:
    return str(device.get("compiler") or "") not in ("", "0")


def intel_npu_available() -> bool:
    """True when at least one Intel NPU with a working compiler is ready through OpenVINO."""
    return any(npu_compiler_present(device) for device in npu_devices())


def device_for(key: str, *, kind: str | None = None) -> dict | None:
    wanted = key.lower()
    pool: tuple[dict, ...]
    if kind == "NPU":
        pool = tuple(npu_devices())
    elif kind == "GPU":
        pool = tuple(gpu_devices())
    else:
        pool = (*npu_devices(), *gpu_devices())
    if not wanted:
        if kind == "NPU":
            return next((d for d in pool if npu_compiler_present(d)), None) or (
                pool[0] if pool else None
            )
        return pool[0] if pool else None
    return next((device for device in pool if device["key"] == wanted), None)
