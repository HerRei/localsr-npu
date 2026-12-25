# Copyright (c) 2026 Hermes Reisner
# SPDX-License-Identifier: AGPL-3.0-only
# Licensed under GNU AGPL v3 only; see LICENSE and LICENSE-EXCEPTIONS.

"""Core ML execution on Apple silicon: the Neural Engine first, then the GPU.

A PyTorch checkpoint is converted on first use into an fp16 Core ML program for
one input shape, compiled, and cached on disk. Every tile is padded to that
shape because the Neural Engine only runs static shapes, and each new shape
costs a conversion and a compile. The first real tile is a gate: Core ML must
reproduce the PyTorch result on the same pixels and must not be meaningfully
slower than the PyTorch MPS path. The verdict is stored per Mac, macOS version
and toolchain, so later jobs skip the gate. Anything that fails keeps PyTorch.

Adapted from LocalSR's ``src/localsr/core/coreml_runtime.py`` (0.8.0 RC2) for
standalone use without a model catalog: RealPLKSR's 17x17 partial convolutions
are split into exact 9x9 blocks so they run on the Neural Engine, PULSE whole
frames (including Live x2 at 720p) and scoped RealESRGAN Compact sustained video
routes are supported by SHA-256 and shape, background conversion runs in a
``localsr_npu._child`` subprocess so it does not hold the Python GIL, and the
PyTorch fallback runs LocalSR's tuned Metal/CPU kernels.
"""

from __future__ import annotations

import contextlib
import copy
import ctypes
import errno
import functools
import hashlib
import importlib.util
import inspect
import json
import logging
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import _child
from ._plksr_ane import prepare_for_neural_engine
from ._preparation import (
    PreparationTimeout,
    bounded_preparation,
    busy_slot,
    start_in_background,
    wait_for_background,
)
from ._torch_path import optimize_torch_module
from ._version import __version__ as PACKAGE_VERSION

logger = logging.getLogger(__name__)

NEURAL_ENGINE = "CPU_AND_NE"
CORE_ML_GPU = "CPU_AND_GPU"

GATE_ARCH_ALIASES = {
    "RealESRGAN": "ESRGAN",
    "RealPLKSR": "PLKSR",
    "SRVGGNetCompact": "RealESRGAN Compact",
}

# SPAN, RRDBNet, FBCNN, PULSE and RealPLKSR map to the Neural Engine. RealPLKSR's
# 17x17 partial convolutions are rewritten at export time into exact 9x9 blocks over
# shifted channels (_plksr_ane.py) so every operation runs on the Neural Engine.
# 1x RealPLKSR denoisers with GroupNorm share statistics across tiles and stay on PyTorch.
COMPUTE_UNITS = {
    "SPAN": (NEURAL_ENGINE, CORE_ML_GPU),
    "ESRGAN": (NEURAL_ENGINE, CORE_ML_GPU),
    "FBCNN": (NEURAL_ENGINE, CORE_ML_GPU),
    "PULSE": (NEURAL_ENGINE, CORE_ML_GPU),
    "PLKSR": (NEURAL_ENGINE, CORE_ML_GPU),
}
# LocalSR's own 1x face NAFNet checkpoint verified clean in FP16 on the Neural Engine.
FACES_X1_SHA256 = "bd27f3bc34bd04a9b8b15435e4530947aa201ac8481cd131f0696ec71b689527"
PHOTO_S_SHA256 = "73e4b540753cbe8ba2897cef2c6c3e8e51436835fa6c67217a997c3e1b13ea17"
LIVE_X2_SHA256 = "bfc55174cc2719d86e15407c6f2e0eef1d4fe3fc6fc172e96972c86083ad9227"

COMPUTE_UNITS_BY_SHA256: dict[str, tuple[str, ...]] = {
    FACES_X1_SHA256: (NEURAL_ENGINE, CORE_ML_GPU),
}

# The Neural Engine uses far less energy than the GPU, so keep it unless the
# PyTorch path is clearly faster on this Mac (newer GPUs can be).
NEURAL_ENGINE_SPEED_MARGIN = 1.3
MINIMUM_PSNR = 45.0
MINIMUM_GATE_DETAIL = 4 / 255
MAXIMUM_PIXELS = 576 * 576
MAXIMUM_PIXELS_BY_ARCHITECTURE = {"ESRGAN": 544 * 544, "SPAN": 2_400_000}
WHOLE_FRAME_ARCHITECTURES = {"SPAN"}
COMPILE_BYTES_PER_PIXEL = 1600
COMPILE_FREE_HEADROOM = 3 * 1024**3
SIDE_ALIGNMENT = 16
SMALL_TRACE_ARCHITECTURES = frozenset({"ESRGAN", "RealESRGAN", "SPAN"})
SMALL_TRACE_SIDE = 16
PREPARE_BUDGET_SECONDS = 120.0
BACKGROUND_WAIT_SECONDS = 60.0
CONVERTER_NICE = 10
BACKGROUND_CONVERSION_SECONDS = 600.0
CONVERT_ARGUMENT = "--coreml-convert"
CONVERT_ERROR_PREFIX = "LOCALSR-COREML-CONVERSION-ERROR: "
CONVERT_RESOURCE_EXIT = 3
BACKGROUND_NOTE = (
    "Running this frame on PyTorch while the Neural Engine program prepares in the background."
)
TIMEOUT_RETRY_SECONDS = 7 * 86400
SPEED_REJECTION_RETRY_SECONDS = 7 * 86400
SPEED_REJECTION_MAX_USES = 20
SPEED_REJECTION_REASON = "slower than PyTorch"
CACHED_LOAD_SECONDS = 15.0
COREML_SLOT = "coreml"
RECIPE_VERSION = 1
RECIPE_VERSION_BY_ARCHITECTURE = {"PLKSR": 2}
GATE_VERSION = 2
CACHE_ENV = "LOCALSR_COREML_CACHE"
DISABLE_ENV = "LOCALSR_DISABLE_COREML"
FORCE_ENV = "LOCALSR_FORCE_COREML"
EXPORT_ENV = "LOCALSR_COREML_EXPORT"
CACHE_FOLDER = ("Library", "Caches", "localsr-npu", "coreml")

COMPACT_AUTO_SCALE = 4
COMPACT_AUTO_TILE_SIZE = 256
COMPACT_AUTO_HALO = 32
COMPACT_AUTO_MIN_PIXELS = 1920 * 1080
COMPACT_AUTO_MIN_FRAMES = 60

UNIT_LABELS = {NEURAL_ENGINE: "the Neural Engine", CORE_ML_GPU: "the GPU (Core ML)"}


@dataclass(frozen=True)
class MeasuredWholeFrame:
    """A PULSE checkpoint digest and program shape whose whole-frame Neural Engine route passed."""

    sha256: str
    shape: tuple[int, int]
    chip: str | None
    minimum_total_gb: int
    minimum_available_gb: int
    cold_frames: int
    maximum_pixels: int


MEASURED_PULSE_WHOLE_FRAMES: tuple[MeasuredWholeFrame, ...] = (
    MeasuredWholeFrame(PHOTO_S_SHA256, (432, 704), "Apple M1 Pro", 16, 4, 100, MAXIMUM_PIXELS),
    MeasuredWholeFrame(LIVE_X2_SHA256, (720, 1280), None, 8, 2, 1, 1_100_000),
    MeasuredWholeFrame(LIVE_X2_SHA256, (1280, 720), None, 8, 2, 1, 1_100_000),
)


def measured_whole_frame(identity: str, shape: tuple[int, int]) -> MeasuredWholeFrame | None:
    """The measured whole-frame rule for this checkpoint digest and program shape, if any."""
    target = tuple(shape)
    for rule in MEASURED_PULSE_WHOLE_FRAMES:
        if rule.shape == target and rule.sha256 == identity:
            return rule
    return None


def _engine_architecture(architecture: str) -> str:
    return GATE_ARCH_ALIASES.get(architecture, architecture)


@functools.cache
def coreml_available() -> bool:
    """Whether this process can convert and run Core ML programs."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False
    spec = importlib.util.find_spec("coremltools")
    locations = spec.submodule_search_locations if spec is not None else None
    return any(any(Path(location).glob("libcoremlpython*.so")) for location in (locations or ()))


@functools.cache
def neural_engine_present() -> bool:
    """Whether macOS exposes a physical Apple Neural Engine to this process.

    Apple silicon virtual machines (such as GitHub Actions ``macos-15`` runners) can run
    Core ML on the virtual CPU, yet ``MLModel.availableComputeDevices`` omits
    ``MLNeuralEngineComputeDevice``.
    """
    if not coreml_available():
        return False
    try:
        import CoreML

        devices = CoreML.MLModel.availableComputeDevices()
        return any("NeuralEngine" in type(device).__name__ for device in devices)
    except ImportError:
        return True
    except (AttributeError, OSError, RuntimeError):
        return False


def _coreml_disabled() -> bool:
    return os.environ.get(DISABLE_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def _coreml_forced() -> bool:
    return not _coreml_disabled() and os.environ.get(FORCE_ENV, "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _sysctl_uint64(name: bytes) -> int | None:
    if sys.platform != "darwin":
        return None
    try:
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        value = ctypes.c_uint64(0)
        size = ctypes.c_size_t(ctypes.sizeof(value))
        if libc.sysctlbyname(name, ctypes.byref(value), ctypes.byref(size), None, 0) == 0:
            return int(value.value)
    except OSError:
        return None
    return None


class _MachVmStatistics64(ctypes.Structure):
    _fields_ = [
        ("free_count", ctypes.c_uint32),
        ("active_count", ctypes.c_uint32),
        ("inactive_count", ctypes.c_uint32),
        ("wire_count", ctypes.c_uint32),
        ("zero_fill_count", ctypes.c_uint64),
        ("reactivations", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("pageouts", ctypes.c_uint64),
        ("faults", ctypes.c_uint64),
        ("cow_faults", ctypes.c_uint64),
        ("lookups", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("purges", ctypes.c_uint64),
        ("purgeable_count", ctypes.c_uint32),
        ("speculative_count", ctypes.c_uint32),
        ("decompressions", ctypes.c_uint64),
        ("compressions", ctypes.c_uint64),
        ("swapins", ctypes.c_uint64),
        ("swapouts", ctypes.c_uint64),
        ("compressor_page_count", ctypes.c_uint32),
        ("throttled_count", ctypes.c_uint32),
        ("external_page_count", ctypes.c_uint32),
        ("internal_page_count", ctypes.c_uint32),
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
    ]


@functools.cache
def _mach_host_port() -> tuple[ctypes.CDLL, int]:
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    libc.mach_host_self.restype = ctypes.c_uint32
    return libc, int(libc.mach_host_self())


def _system_memory_bytes() -> tuple[int, int]:
    """(total_bytes, available_bytes) matching psutil without requiring an external dependency."""
    if sys.platform == "darwin":
        total = _sysctl_uint64(b"hw.memsize")
        if not total:
            try:
                total = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
            except (ValueError, OSError, AttributeError):
                total = 16 * 1024**3
        page_size = _sysctl_uint64(b"hw.pagesize") or 16384
        try:
            libc, host_port = _mach_host_port()
            stats = _MachVmStatistics64()
            count = ctypes.c_uint32(ctypes.sizeof(stats) // ctypes.sizeof(ctypes.c_int32))
            if (
                libc.host_statistics64(
                    ctypes.c_uint32(host_port), 4, ctypes.byref(stats), ctypes.byref(count)
                )
                == 0
            ):
                available = min(total, int(stats.free_count + stats.inactive_count) * page_size)
                return total, available
        except OSError:
            pass
        return total, total // 2
    if sys.platform == "linux":
        try:
            info = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    info[parts[0][:-1]] = int(parts[1]) * 1024
            total = info.get("MemTotal", 16 * 1024**3)
            available = info.get("MemAvailable", info.get("MemFree", total // 2))
            return total, available
        except (OSError, ValueError):
            return 16 * 1024**3, 8 * 1024**3
    return 16 * 1024**3, 8 * 1024**3


_RUNTIME_PATCH_MARKERS = (
    "_lsr_orig_forward",
    "_lsr_rrdb_wrapped",
    "_fused_from",
    "_localsr_accel",
)
_RUNTIME_PATCH_ATTRS = (
    "forward",
    "calculate_mask",
    "_lsr_orig_forward",
    "_lsr_orig_calc_mask",
    "_lsr_rrdb_wrapped",
    "_lsr_rrdb_scratch",
    "_lsr_fft_cache",
    "_lsr_rpb_cache",
    "_lsr_mask_cache",
    "_lsr_cat_weights",
    "_fused_from",
    "_localsr_accel",
)


def _optimize_torch_fallback(module: torch.nn.Module, architecture: str) -> None:
    """Apply LocalSR's inference-only PyTorch optimizations to the Core ML fallback."""
    optimize_torch_module(module, _engine_architecture(architecture))


@contextlib.contextmanager
def _without_runtime_patches(root: torch.nn.Module):
    """Temporarily strip instance-level runtime forward patches before deepcopy/tracing."""
    saved: list[tuple[torch.nn.Module, dict[str, object]]] = []
    saved_inplace: list[torch.nn.Module] = []
    for module in root.modules():
        if isinstance(module, torch.nn.Mish) and module.inplace:
            saved_inplace.append(module)
            module.inplace = False
        if not any(marker in module.__dict__ for marker in _RUNTIME_PATCH_MARKERS):
            continue
        stashed: dict[str, object] = {}
        for attr in _RUNTIME_PATCH_ATTRS:
            if attr in module.__dict__:
                stashed[attr] = module.__dict__.pop(attr)
        if stashed:
            saved.append((module, stashed))
    try:
        yield
    finally:
        for module, stashed in saved:
            module.__dict__.update(stashed)
        for module in saved_inplace:
            module.inplace = True


def _has_group_norm(module: torch.nn.Module | None) -> bool:
    if module is None:
        return False
    return any(isinstance(child, torch.nn.GroupNorm) for child in module.modules())


def coreml_units_for(
    architecture: str,
    *,
    identity: str | None = None,
    scale: int | None = None,
    model: torch.nn.Module | None = None,
) -> tuple[str, ...]:
    """Return the Core ML compute units to try for an architecture or checkpoint, if any."""
    if _coreml_disabled() or not coreml_available():
        return ()
    canonical = _engine_architecture(architecture)
    # 1x RealPLKSR denoisers with GroupNorm share whole-image statistics across tiles.
    if canonical == "PLKSR" and scale == 1 and _has_group_norm(model):
        return ()
    if identity and COREML_UNITS_OVERRIDE is None and identity in COMPUTE_UNITS_BY_SHA256:
        return COMPUTE_UNITS_BY_SHA256[identity]
    if (
        COREML_UNITS_OVERRIDE is None
        and canonical == "RealESRGAN Compact"
        and os.environ.get("LOCALSR_COREML_COMPACT", "").strip() == "1"
    ):
        return (NEURAL_ENGINE, CORE_ML_GPU)
    units = COREML_UNITS_OVERRIDE if COREML_UNITS_OVERRIDE is not None else COMPUTE_UNITS
    return units.get(canonical, ())


def compact_sustained_auto_load_eligible(architecture: str, scale: int) -> bool:
    """Whether RealESRGAN Compact may wrap in Core ML for scoped sustained-video ANE auto."""
    canonical = _engine_architecture(architecture)
    if (
        _coreml_disabled()
        or COREML_UNITS_OVERRIDE is not None
        or canonical != "RealESRGAN Compact"
        or scale != COMPACT_AUTO_SCALE
        or os.environ.get("LOCALSR_COREML_COMPACT", "auto").strip().lower() != "auto"
        or not coreml_available()
        or _chip_name() != "Apple M1 Pro"
    ):
        return False
    total, _ = _system_memory_bytes()
    return total >= 16 * 1024**3


# Tests replace the policy without patching the module's constant.
COREML_UNITS_OVERRIDE: dict[str, tuple[str, ...]] | None = None


def default_cache_directory() -> Path:
    """``~/Library/Caches/localsr-npu/coreml`` unless ``LOCALSR_COREML_CACHE`` is set."""
    override = os.environ.get(CACHE_ENV, "").strip()
    if override:
        return Path(override)
    return Path.home().joinpath(*CACHE_FOLDER)


def _existing_parent(path: Path) -> Path:
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


@functools.lru_cache(maxsize=64)
def _cached_file_sha256(resolved: str, size: int, mtime_ns: int) -> str:
    del size, mtime_ns
    digest = hashlib.sha256()
    with open(resolved, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_identity(path: str | os.PathLike[str]) -> str:
    """Identify a checkpoint by content: the SHA-256 of the file (cached per path/size/mtime)."""
    resolved = str(Path(path).resolve())
    info = os.stat(resolved)
    return _cached_file_sha256(resolved, info.st_size, info.st_mtime_ns)


def _free_bytes(path: Path) -> int:
    return int(shutil.disk_usage(path).free)


@functools.cache
def _chip_name() -> str:
    try:
        return subprocess.run(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return platform.processor() or "unknown"


def _psnr(first: np.ndarray, second: np.ndarray) -> float:
    first_flat = first.reshape(-1)
    second_flat = second.reshape(-1)
    total = first_flat.size
    if total == 0:
        return math.inf
    chunk = 1 << 20
    sse = 0.0
    for start in range(0, total, chunk):
        a = np.clip(first_flat[start : start + chunk].astype(np.float32, copy=False), 0.0, 1.0)
        b = np.clip(second_flat[start : start + chunk].astype(np.float32, copy=False), 0.0, 1.0)
        diff = a - b
        sse += float(np.dot(diff, diff))
    error = sse / total
    return math.inf if error == 0 else 10 * math.log10(1 / error)


def _align(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


def _move_tensor_attributes(module: torch.nn.Module, device: torch.device) -> None:
    """Move plain tensor attributes that .to() does not see."""
    for child in module.modules():
        for name, value in list(vars(child).items()):
            if isinstance(value, torch.Tensor) and value.device != device:
                setattr(child, name, value.to(device))


_UNIT_CODES = {"CPU_ONLY": 0, "CPU_AND_GPU": 1, "ALL": 2, "CPU_AND_NE": 3}
_ARRAY_TYPES = {65552: np.float16, 65568: np.float32}


class _NativeRunner:
    """Predict through Core ML's Objective-C API (PyObjC), releasing the GIL."""

    def __init__(self, path: Path, unit: str):
        import CoreML
        import Foundation

        configuration = CoreML.MLModelConfiguration.alloc().init()
        configuration.setComputeUnits_(_UNIT_CODES[unit])
        model, error = CoreML.MLModel.modelWithContentsOfURL_configuration_error_(
            Foundation.NSURL.fileURLWithPath_(str(path)), configuration, None
        )
        if model is None:
            raise RuntimeError(str(error))
        constraint = model.modelDescription().inputDescriptionsByName()["image"]
        shape = [int(value) for value in constraint.multiArrayConstraint().shape()]
        array, error = CoreML.MLMultiArray.alloc().initWithShape_dataType_error_(
            shape, CoreML.MLMultiArrayDataTypeFloat32, None
        )
        if array is None:
            raise RuntimeError(str(error))
        features, error = CoreML.MLDictionaryFeatureProvider.alloc().initWithDictionary_error_(
            {"image": array}, None
        )
        if features is None:
            raise RuntimeError(str(error))
        self.unit = unit
        self.model, self.array, self.features = model, array, features
        self.input = self._view(array, np.float32)

    @staticmethod
    def _view(array, dtype) -> np.ndarray:
        shape = [int(value) for value in array.shape()]
        strides = [int(value) for value in array.strides()]
        item = np.dtype(dtype).itemsize
        span = (
            1 + sum((dim - 1) * stride for dim, stride in zip(shape, strides, strict=True))
            if shape and all(dim > 0 for dim in shape)
            else 0
        )
        elements = max(strides[0] * shape[0] if shape else 0, span)
        raw = np.frombuffer(array.dataPointer().as_buffer(elements * item), dtype)
        return np.lib.stride_tricks.as_strided(
            raw, shape=shape, strides=[stride * item for stride in strides]
        )

    def predict(self, inputs: dict) -> dict:
        import objc

        np.copyto(self.input, inputs["image"])
        with objc.autorelease_pool():
            output, error = self.model.predictionFromFeatures_error_(self.features, None)
            if output is None:
                raise RuntimeError(str(error))
            result = output.featureValueForName_("restored").multiArrayValue()
            view = self._view(result, _ARRAY_TYPES[int(result.dataType())])
            restored = torch.from_numpy(view).clone()
            del view, result, output
        return {"restored": restored}


_RESOURCE_FAILURE = re.compile(
    r"out of memory|out of disk|not enough memory|no space left|cannot allocate memory"
    r"|did not finish compiling|timed out|was killed|killed by signal|terminated by signal"
    r"|signal 9|\bsigkill\b",
    re.IGNORECASE,
)


def _is_resource_failure(error: BaseException | str) -> bool:
    if isinstance(error, MemoryError | TimeoutError):
        return True
    if isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.ENOMEM):
        return True
    return bool(_RESOURCE_FAILURE.search(str(error)))


def _now() -> datetime:
    return datetime.now(UTC)


class _ConversionOverran(TimeoutError):
    """A background conversion that was stopped after ``seconds``."""

    def __init__(self, seconds: float):
        super().__init__(f"The Core ML conversion did not finish in {seconds:.0f} s")
        self.seconds = seconds


def _run_converter(traced: Path, staging: Path, shape: tuple[int, int], channels: int) -> None:
    """Convert the traced graph in ``traced`` into ``staging/model.mlmodelc`` in a child
    process (``convert_main``), at low priority, waiting without the GIL."""
    arguments = [
        CONVERT_ARGUMENT,
        str(traced),
        str(staging),
        str(shape[0]),
        str(shape[1]),
        str(channels),
    ]
    log_path = staging / "converter.log"
    with log_path.open("wb") as log:
        process = _child.start_child(
            _child.child_command(*arguments), stdout=log, stderr=subprocess.STDOUT
        )
    try:
        with contextlib.suppress(AttributeError, OSError):
            os.setpriority(os.PRIO_PROCESS, process.pid, CONVERTER_NICE)
        try:
            process.wait(timeout=BACKGROUND_CONVERSION_SECONDS)
        except subprocess.TimeoutExpired:
            raise _ConversionOverran(BACKGROUND_CONVERSION_SECONDS) from None
    finally:
        _child.stop_child(process, grace=2.0)
    code = process.returncode
    if code == 0 and (staging / "model.mlmodelc" / "coremldata.bin").exists():
        return
    text = log_path.read_text(encoding="utf-8", errors="replace")
    reasons = [
        line[len(CONVERT_ERROR_PREFIX) :]
        for line in text.splitlines()
        if line.startswith(CONVERT_ERROR_PREFIX)
    ]
    if code is not None and code < 0:
        raise RuntimeError(f"The Core ML converter was killed by signal {-code}")
    reason = reasons[-1] if reasons else f"the converter ended with exit code {code}"
    if code == CONVERT_RESOURCE_EXIT:
        raise MemoryError(reason)
    logger.debug("Core ML converter output:\n%s", text[-4000:])
    raise RuntimeError(reason)


def _use_torch_export() -> bool:
    """Use ``torch.export`` on PyTorch 2.16+ (where ``torch.jit.trace`` was removed),
    or when ``LOCALSR_COREML_EXPORT=export`` is set."""
    mode = os.environ.get(EXPORT_ENV, "auto").strip().lower()
    if mode == "export":
        return True
    if mode == "jit":
        return False
    return not callable(getattr(torch.jit, "trace", None))


_COREML_OPS_REGISTERED = False


def _register_coreml_torch_ops() -> None:
    """Teach coremltools 9.0 about no-op ATen ``alias`` nodes from ``run_decompositions({})``."""
    global _COREML_OPS_REGISTERED
    if _COREML_OPS_REGISTERED:
        return
    with contextlib.suppress(ImportError, AttributeError):
        from coremltools.converters.mil.frontend.torch import register_torch_op

        @register_torch_op(override=True)
        def alias(context, node):
            context.add(context[node.inputs[0]], torch_name=node.name)

        _COREML_OPS_REGISTERED = True


def _export_program(
    source: torch.nn.Module,
    example: torch.Tensor,
    target_shape: tuple[int, int] | None,
):
    """Capture ``source`` with ``torch.export.export``, keeping spatial axes symbolic when
    tracing at a small proxy shape for a larger ``target_shape``."""
    trace_h, trace_w = int(example.shape[-2]), int(example.shape[-1])
    dynamic_axes: dict[int, object] = {}
    if target_shape is not None and (trace_h, trace_w) != target_shape:
        target_h, target_w = int(target_shape[0]), int(target_shape[1])
        # Keep unit >= 2 so PyTorch's 0/1 symbolic specialization never freezes trace_h == stride.
        even = all(s % 2 == 0 for s in (trace_h, trace_w, target_h, target_w))
        stride = 2 if even and min(trace_h, trace_w, target_h, target_w) >= 4 else 1
        if trace_h != target_h:
            h_unit = torch.export.Dim(
                "height_unit",
                min=min(trace_h, target_h) // stride,
                max=max(trace_h, target_h) // stride,
            )
            dynamic_axes[2] = stride * h_unit if stride > 1 else h_unit
        if trace_w != target_w:
            w_unit = torch.export.Dim(
                "width_unit",
                min=min(trace_w, target_w) // stride,
                max=max(trace_w, target_w) // stride,
            )
            dynamic_axes[3] = stride * w_unit if stride > 1 else w_unit
    dynamic_shapes = (dynamic_axes,) if dynamic_axes else None
    exported = torch.export.export(source, (example,), dynamic_shapes=dynamic_shapes)
    return exported.run_decompositions({})


def _convert_traced(traced, input_channels: int, shape: tuple[int, int], staging: Path) -> None:
    """Convert a traced or exported graph into the compiled program ``staging/model.mlmodelc``."""
    import coremltools as ct
    import tqdm

    _register_coreml_torch_ops()
    tqdm.tqdm.set_lock(threading.RLock())
    program = ct.convert(
        traced,
        inputs=[ct.TensorType(name="image", shape=(1, input_channels, *shape))],
        outputs=[ct.TensorType(name="restored")],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS14,
        skip_model_load=True,
    )
    package = staging / "model.mlpackage"
    program.save(str(package))
    del program
    compiled = Path(ct.models.utils.compile_model(str(package)))
    shutil.move(str(compiled), staging / "model.mlmodelc")
    shutil.rmtree(package, ignore_errors=True)


def convert_main(argv: list[str]) -> int:
    """The converter child (``--coreml-convert``)."""
    traced_path, staging, height, width, channels = argv
    try:
        if str(traced_path).endswith(".pt2"):
            traced = torch.export.load(traced_path)
        else:
            traced = torch.jit.load(traced_path)
        _convert_traced(traced, int(channels), (int(height), int(width)), Path(staging))
    except Exception as error:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        reason = " ".join(str(error).split()) or type(error).__name__
        print(CONVERT_ERROR_PREFIX + reason, file=sys.stderr, flush=True)
        return CONVERT_RESOURCE_EXIT if _is_resource_failure(error) else 1
    return 0


def timeout_verdict(seconds: float, now: datetime | None = None) -> dict:
    """The stored verdict for a program that did not finish preparing in time."""
    now = now or _now()
    return {
        "accepted": False,
        "timed_out": True,
        "reason": f"Core ML had not finished preparing this program after {seconds:.0f} s",
        "retry_after": (now + timedelta(seconds=TIMEOUT_RETRY_SECONDS)).isoformat(
            timespec="seconds"
        ),
        "version": PACKAGE_VERSION,
    }


def _timeout_holds(value: dict) -> bool:
    try:
        retry_after = datetime.fromisoformat(str(value["retry_after"]))
    except (KeyError, ValueError):
        return False
    return value.get("version") == PACKAGE_VERSION and _now() < retry_after


def _is_speed_rejection(value: dict) -> bool:
    return not value.get("accepted") and value.get("reason") == SPEED_REJECTION_REASON


def _speed_rejection_holds(value: dict) -> bool:
    uses = value.get("uses", 0)
    if not isinstance(uses, int) or isinstance(uses, bool) or uses >= SPEED_REJECTION_MAX_USES:
        return False
    try:
        recorded = datetime.fromisoformat(str(value["recorded"]))
    except (KeyError, ValueError):
        return False
    return _now() < recorded + timedelta(seconds=SPEED_REJECTION_RETRY_SECONDS)


_slot_lock = threading.Lock()
_slot_program: tuple[str, tuple[int, int]] | None = None
_slot_since = 0.0


def _for_program(key: tuple[str, tuple[int, int]], work):
    def run():
        global _slot_program, _slot_since
        with _slot_lock:
            _slot_program, _slot_since = key, time.monotonic()
        try:
            return work()
        finally:
            with _slot_lock:
                if _slot_program == key:
                    _slot_program = None

    return run


def _slot_busy_for(key: tuple[str, tuple[int, int]]) -> float | None:
    with _slot_lock:
        if _slot_program != key:
            return None
        since = _slot_since
    return time.monotonic() - since if busy_slot(COREML_SLOT) else None


def wait_for_background_compile(cancel_event: threading.Event | None = None) -> None:
    """Wait briefly for an active background Core ML conversion to complete."""
    wait_for_background(COREML_SLOT, BACKGROUND_WAIT_SECONDS, cancel_event=cancel_event)


def _may_try(verdict: dict | None) -> bool:
    return (
        verdict is None
        or bool(verdict.get("accepted"))
        or (_coreml_forced() and _is_speed_rejection(verdict))
    )


def _load_compiled(path: Path, unit: str):
    """Load a compiled program; the Neural Engine compiles it on first load."""
    try:
        try:
            return _NativeRunner(path, unit)
        except ImportError:
            import coremltools as ct

            return ct.models.CompiledMLModel(str(path), compute_units=getattr(ct.ComputeUnit, unit))
    except Exception as error:  # noqa: BLE001
        raise RuntimeError(f"Core ML could not load the program: {error}") from error


class _Program:
    """One converted shape of one checkpoint, with its stored verdicts."""

    def __init__(self, root: Path, architecture: str, identity: str, shape: tuple[int, int]):
        import coremltools as ct

        canonical = _engine_architecture(architecture)
        self.architecture = canonical
        self.shape = shape
        self.chip = _chip_name()
        self.macos = platform.mac_ver()[0]
        self.prefix = f"{canonical}-{identity[:16]}-{shape[0]}x{shape[1]}-"
        recipe = RECIPE_VERSION_BY_ARCHITECTURE.get(canonical, RECIPE_VERSION)
        ct_parts = str(ct.__version__).split(".")
        ct_minor = ".".join(ct_parts[:2]) if len(ct_parts) >= 2 else str(ct.__version__)
        self.directory = root / f"{self.prefix}r{recipe}-ct{ct_minor}"
        self.compiled = self.directory / "model.mlmodelc"
        self.verdicts_path = self.directory / "verdicts.json"
        self.trace_shape: tuple[int, int] | None = None
        self.torch_tag: str = ""

    def _trace_shape(self) -> tuple[int, int]:
        if self.architecture not in SMALL_TRACE_ARCHITECTURES:
            return self.shape
        candidate = self.trace_shape or (SMALL_TRACE_SIDE, SMALL_TRACE_SIDE)
        if candidate[0] <= self.shape[0] and candidate[1] <= self.shape[1]:
            return candidate
        return self.shape

    def _verdict_key(self, unit: str) -> str:
        key = f"{unit}|{self.chip}|{self.macos}"
        if self.torch_tag:
            key = f"{key}|{self.torch_tag}"
        if _coreml_forced():
            key = f"{key}|forced"
        return key

    def verdict(self, unit: str) -> dict | None:
        try:
            verdicts = json.loads(self.verdicts_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        value = verdicts.get(self._verdict_key(unit))
        if not isinstance(value, dict) or value.get("gate_version") != GATE_VERSION:
            return None
        if value.get("timed_out"):
            return value if _timeout_holds(value) else None
        if not value.get("accepted") and _is_resource_failure(str(value.get("reason", ""))):
            return None
        if _is_speed_rejection(value):
            return value if _speed_rejection_holds(value) else None
        return value

    def _tmp_verdicts_path(self) -> Path:
        return self.verdicts_path.with_suffix(f".{os.getpid()}-{threading.get_ident()}.tmp")

    def store_verdict(self, unit: str, verdict: dict) -> None:
        try:
            verdicts = json.loads(self.verdicts_path.read_text(encoding="utf-8"))
            if not isinstance(verdicts, dict):
                verdicts = {}
        except (OSError, ValueError):
            verdicts = {}
        entry = {
            **verdict,
            "gate_version": GATE_VERSION,
            "unit": unit,
            "shape": list(self.shape),
            "chip": self.chip,
            "macos": self.macos,
            "recorded": _now().isoformat(timespec="seconds"),
        }
        if _is_speed_rejection(entry):
            entry.setdefault("uses", 0)
        verdicts[self._verdict_key(unit)] = entry
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            temporary = self._tmp_verdicts_path()
            temporary.write_text(json.dumps(verdicts, indent=2), encoding="utf-8")
            os.replace(temporary, self.verdicts_path)
        except OSError:
            logger.warning("Could not store the Core ML verdict", exc_info=True)

    def record_verdict_use(self, unit: str) -> int | None:
        try:
            verdicts = json.loads(self.verdicts_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(verdicts, dict):
            return None
        value = verdicts.get(self._verdict_key(unit))
        if (
            not isinstance(value, dict)
            or value.get("gate_version") != GATE_VERSION
            or not _is_speed_rejection(value)
        ):
            return None
        uses = value.get("uses", 0)
        if not isinstance(uses, int) or isinstance(uses, bool):
            uses = 0
        uses += 1
        value["uses"] = uses
        try:
            temporary = self._tmp_verdicts_path()
            temporary.write_text(json.dumps(verdicts, indent=2), encoding="utf-8")
            os.replace(temporary, self.verdicts_path)
        except OSError:
            logger.warning("Could not update the Core ML verdict use count", exc_info=True)
        return uses

    def clear_timeouts(self, units) -> None:
        try:
            verdicts = json.loads(self.verdicts_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(verdicts, dict):
            return
        kept = {
            key: value
            for key, value in verdicts.items()
            if not (
                isinstance(value, dict)
                and value.get("timed_out")
                and any(key.startswith(f"{unit}|") for unit in units)
            )
        }
        if kept != verdicts:
            temporary = self._tmp_verdicts_path()
            try:
                temporary.write_text(json.dumps(kept, indent=2), encoding="utf-8")
                os.replace(temporary, self.verdicts_path)
            except OSError:
                logger.warning("Could not update the Core ML verdicts", exc_info=True)

    def _prune(self) -> None:
        cutoff = time.time() - 86400
        for entry in self.directory.parent.iterdir():
            stale_program = entry.name.startswith(self.prefix) and entry != self.directory
            abandoned = entry.name.startswith(".staging-") and entry.stat().st_mtime < cutoff
            if entry.is_dir() and (stale_program or abandoned):
                shutil.rmtree(entry, ignore_errors=True)

    @contextlib.contextmanager
    def _static_shuffle(self, source: torch.nn.Module, trace_shape: tuple[int, int]):
        patched = []
        if self.architecture in SMALL_TRACE_ARCHITECTURES and self.shape is not None:
            for part in source.modules():
                factor = getattr(part, "shuffle_factor", None)
                body = getattr(part, "model", None)
                aligned = isinstance(factor, int) and factor > 0
                aligned = aligned and all(
                    side % factor == 0 for shape in (trace_shape, self.shape) for side in shape
                )
                if aligned and isinstance(body, torch.nn.Module):

                    def forward(image, _factor=factor, _body=body):
                        return _body(torch.pixel_unshuffle(image, downscale_factor=_factor))

                    part.forward = forward
                    patched.append(part)
        try:
            yield
        finally:
            for part in patched:
                del part.forward

    def _traced(self, source: torch.nn.Module, input_channels: int):
        _move_tensor_attributes(source, torch.device("cpu"))
        with torch.inference_mode(False), torch.no_grad():
            trace_shape = self._trace_shape()
            example = torch.rand(1, input_channels, *trace_shape)
            with self._static_shuffle(source, trace_shape):
                if _use_torch_export():
                    return _export_program(source, example, self.shape)
                return torch.jit.trace(source, example, check_trace=False)

    def _install(self, staging: Path) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        if (self.compiled / "coremldata.bin").exists():
            return
        staged_bundle = staging / "model.mlmodelc"
        target_tmp = self.directory / f".model-{os.getpid()}-{threading.get_ident()}.mlmodelc"
        shutil.rmtree(target_tmp, ignore_errors=True)
        shutil.move(str(staged_bundle), str(target_tmp))
        try:
            if self.compiled.exists() and not (self.compiled / "coremldata.bin").exists():
                shutil.rmtree(self.compiled, ignore_errors=True)
            if not (self.compiled / "coremldata.bin").exists():
                os.replace(target_tmp, self.compiled)
        except OSError:
            if not (self.compiled / "coremldata.bin").exists():
                raise
        finally:
            shutil.rmtree(target_tmp, ignore_errors=True)

    def ensure_compiled(self, source: torch.nn.Module, input_channels: int) -> None:
        if (self.compiled / "coremldata.bin").exists():
            return
        self.directory.parent.mkdir(parents=True, exist_ok=True)
        self._prune()
        staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=self.directory.parent))
        try:
            started = time.perf_counter()
            traced = self._traced(source, input_channels)
            _convert_traced(traced, input_channels, self.shape, staging)
            del traced
            self._install(staging)
            logger.info(
                "Converted %s for Core ML at %sx%s px in %.1f s",
                self.architecture,
                *self.shape,
                time.perf_counter() - started,
            )
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    def compile_in_child(self, source: torch.nn.Module, input_channels: int) -> None:
        """Trace here and run ``coremltools.convert`` in a low-priority child process."""
        if (self.compiled / "coremldata.bin").exists():
            return
        if not _child.can_spawn_child():
            self.ensure_compiled(source, input_channels)
            return
        self.directory.parent.mkdir(parents=True, exist_ok=True)
        self._prune()
        staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=self.directory.parent))
        try:
            started = time.perf_counter()
            traced = self._traced(source, input_channels)
            exported_pt2 = hasattr(torch, "export") and isinstance(
                traced, torch.export.ExportedProgram
            )
            traced_path = staging / ("traced.pt2" if exported_pt2 else "traced.pt")
            if exported_pt2:
                torch.export.save(traced, str(traced_path))
            else:
                torch.jit.save(traced, str(traced_path))
            del traced
            _run_converter(traced_path, staging, self.shape, input_channels)
            for name in ("traced.pt", "traced.pt2", "converter.log"):
                (staging / name).unlink(missing_ok=True)
            self._install(staging)
            logger.info(
                "Converted %s for Core ML at %sx%s px in a child process in %.1f s",
                self.architecture,
                *self.shape,
                time.perf_counter() - started,
            )
        finally:
            shutil.rmtree(staging, ignore_errors=True)


class _CoreMLImage(torch.nn.Module):
    """Run a Spandrel model through Core ML at one fixed, padded input shape."""

    def __init__(
        self,
        descriptor,
        units: tuple[str, ...],
        identity: str,
        *,
        cache_dir: Path | None = None,
        fallback_fast_dtype: torch.dtype | None = None,
        scoped_compact_auto: bool = False,
    ):
        super().__init__()
        resolved_cache_dir = default_cache_directory() if cache_dir is None else Path(cache_dir)
        self.fallback = descriptor.model
        self.fallback_call = descriptor._call_fn
        reference = next(descriptor.model.parameters())
        self.fallback_device, self.fallback_dtype = reference.device, reference.dtype
        self.fallback_fast_dtype = (
            fallback_fast_dtype if fallback_fast_dtype is not None else self.fallback_dtype
        )
        self._fallback_parked = False
        self._fast_fallback: torch.nn.Module | None = None
        self.architecture = _engine_architecture(descriptor.architecture.name)
        _optimize_torch_fallback(self.fallback, self.architecture)
        factor = getattr(descriptor.model, "shuffle_factor", None)
        self.window_phase = factor if isinstance(factor, int) and factor > 0 else 1
        self.scale = descriptor.scale
        self.input_channels = descriptor.input_channels
        requirements = descriptor.size_requirements
        self.minimum = int(getattr(requirements, "minimum", 0) or 0)
        multiple = int(getattr(requirements, "multiple_of", 1) or 1)
        self.alignment = math.lcm(SIDE_ALIGNMENT, multiple)
        self.maximum_pixels = MAXIMUM_PIXELS_BY_ARCHITECTURE.get(self.architecture, MAXIMUM_PIXELS)
        self.units = units
        self.identity = identity
        self.cache_dir = resolved_cache_dir
        self.source_descriptor = descriptor
        self.scoped_compact_auto = scoped_compact_auto
        self._scoped_active = not scoped_compact_auto
        self._chip = _chip_name()
        self.shape: tuple[int, int] | None = None
        self.cancel_event: threading.Event | None = None
        self.status_callback: Callable[[str], None] | None = None
        self.note_callback: Callable[[str], None] | None = None
        self.deadline: float | None = None
        self.prepare_began: float = 0.0
        self.clock: Callable[[], float] = time.monotonic
        self.states: OrderedDict[tuple[int, int], dict] = OrderedDict()
        self.batch_shape: tuple[int, int] | None = None
        self.batch_runners: dict[str, list] = {}
        self.active_unit: str | None = None
        self.unit_message: str | None = None

    def _shape_for(self, height: int, width: int) -> tuple[int, int]:
        return (
            _align(max(height, self.minimum, 1), self.alignment),
            _align(max(width, self.minimum, 1), self.alignment),
        )

    def prepare(self, tile_size: int, halo: int, frame: tuple[int, int] | None = None) -> None:
        """Choose the input shape: a square tile, or a whole (height, width) frame."""
        if self.architecture == "PULSE":
            rule = (
                measured_whole_frame(
                    self.identity, self._shape_for(frame[0] + 2 * halo, frame[1] + 2 * halo)
                )
                if frame is not None
                else None
            )
            self.maximum_pixels = (
                1_100_000
                if frame is not None and os.environ.get("LOCALSR_COREML_PULSE_WHOLE") == "1"
                else rule.maximum_pixels
                if rule is not None
                and os.environ.get("LOCALSR_COREML_PULSE_WHOLE", "auto") == "auto"
                else MAXIMUM_PIXELS_BY_ARCHITECTURE.get(self.architecture, MAXIMUM_PIXELS)
            )
        if frame is not None:
            shape = self._shape_for(frame[0] + 2 * halo, frame[1] + 2 * halo)
        else:
            side = tile_size + 2 * halo
            shape = self._shape_for(side, side)
        self.deadline = None
        for state in self.states.values():
            if state.pop("retry", False) and state["runner"] is None:
                state["remaining"] = list(self.units)
                skipped = state.get("skipped_speed_units")
                if isinstance(skipped, list):
                    skipped.clear()
        current = self.shape
        if (
            current is None
            or not self._usable(current)
            or shape[0] > current[0]
            or shape[1] > current[1]
            or current[0] * current[1] > 1.5 * shape[0] * shape[1]
        ):
            self.shape = shape
        active = self.states.get(self.shape) if self.shape is not None else None
        if self._scoped_active and active is not None and active["runner"] is not None:
            skipped = active.get("skipped_speed_units")
            program: _Program | None = active["program"]
            if skipped and program is not None:
                expired = False
                for unit in list(skipped):
                    verdict = program.verdict(unit)
                    if verdict is None:
                        expired = True
                        break
                    if _is_speed_rejection(verdict):
                        record_use = getattr(program, "record_verdict_use", None)
                        if callable(record_use):
                            record_use(unit)
                if expired:
                    active["runner"] = None
                    active["unit"] = None
                    active["pending"] = False
                    active["remaining"] = list(self.units)
                    skipped.clear()

    def prepare_whole_frame(self) -> bool:
        self._check_cancelled()
        if not self._scoped_active:
            return False
        shape = self.shape
        if shape is None or shape[0] * shape[1] > self.maximum_pixels:
            return False
        state = self._state(shape)
        if state["runner"] is None and state["remaining"]:
            self._next_runner(state)
        return state["runner"] is not None

    def defer_compile(self) -> bool:
        """Run the current frame on PyTorch when the Core ML program is not yet converted,
        recording ``compile_after`` so ``compile_deferred`` builds it in the background."""
        if not self._scoped_active:
            return False
        shape = self.shape
        if shape is None or shape[0] * shape[1] > self.maximum_pixels:
            return False
        state = self._state(shape)
        program = state["program"]
        if program is None or state["runner"] is not None or not state["remaining"]:
            return False
        if (program.compiled / "coremldata.bin").exists():
            return False
        candidates = [unit for unit in state["remaining"] if _may_try(program.verdict(unit))]
        if not candidates:
            return False
        running = _slot_busy_for((self.identity, shape))
        if running is not None:
            if running >= PREPARE_BUDGET_SECONDS:
                for unit in candidates:
                    program.store_verdict(unit, timeout_verdict(running))
                return False
        elif busy_slot(COREML_SLOT):
            return False
        else:
            state["compile_after"] = candidates
        state["remaining"].clear()
        state["retry"] = True
        self._note(BACKGROUND_NOTE)
        return True

    def compile_deferred(self) -> None:
        """Start any background conversions deferred by ``defer_compile``."""
        for shape, state in list(self.states.items()):
            units = state.pop("compile_after", None)
            if units and state["program"] is not None:
                self._compile_aside(state["program"], shape, units)

    def _export_module(self) -> torch.nn.Module:
        with _without_runtime_patches(self.source_descriptor.model):
            raw = _RawImage(self.source_descriptor).eval()
        if self.architecture == "PLKSR":
            prepare_for_neural_engine(raw.model)
        return raw

    def _compile_aside(self, program: _Program, shape: tuple[int, int], units) -> bool:
        candidates = [unit for unit in units if _may_try(program.verdict(unit))]
        if (
            not candidates
            or (program.compiled / "coremldata.bin").exists()
            or busy_slot(COREML_SLOT)
        ):
            return False
        key = (self.identity, shape)
        raw = self._export_module()
        architecture, channels, all_units = self.architecture, self.input_channels, self.units

        def work() -> None:
            try:
                program.compile_in_child(raw, channels)
            except _ConversionOverran as error:
                logger.warning("Core ML conversion of %s stopped: %s", architecture, error)
                for unit in candidates:
                    program.store_verdict(unit, timeout_verdict(error.seconds))
                raise
            except Exception as error:
                logger.warning("Core ML conversion of %s failed: %s", architecture, error)
                if not _is_resource_failure(error):
                    for unit in candidates:
                        program.store_verdict(
                            unit, {"accepted": False, "reason": f"conversion: {error}"[:500]}
                        )
                raise
            program.clear_timeouts(all_units)
            started = time.perf_counter()
            try:
                runner = _load_compiled(program.compiled, candidates[0])
                del runner
            except Exception:  # noqa: BLE001
                logger.debug("Core ML background load failed", exc_info=True)
                return
            logger.info(
                "Loaded %s on %s in the background in %.1f s",
                architecture,
                candidates[0],
                time.perf_counter() - started,
            )

        return start_in_background(COREML_SLOT, _for_program(key, work))

    def whole_frame_shape(
        self, height: int, width: int, halo: int, *, expected_frames: int | None = None
    ) -> tuple[int, int] | None:
        """The program shape for one whole frame, if this model can run it."""
        if not self._scoped_active:
            return None
        shape = self._shape_for(height + 2 * halo, width + 2 * halo)
        if self.architecture == "PULSE":
            setting = os.environ.get("LOCALSR_COREML_PULSE_WHOLE", "auto")
            if setting not in ("1", "auto"):
                return None
            total_ram, available_ram = _system_memory_bytes()
            if setting == "1":
                if available_ram < 4 * 1024**3:
                    return None
                return (
                    shape
                    if self._usable(shape, 1_100_000) and self._room_to_compile(shape)
                    else None
                )
            rule = measured_whole_frame(self.identity, shape)
            if (
                rule is None
                or (rule.chip is not None and self._chip != rule.chip)
                or total_ram < rule.minimum_total_gb * 1024**3
                or available_ram < rule.minimum_available_gb * 1024**3
                or self.fallback_device.type != "mps"
                or NEURAL_ENGINE not in self.units
            ):
                return None
            state = self._state(shape)
            program = state["program"]
            if program is None or state["unit"] not in (None, NEURAL_ENGINE):
                return None
            minimum = (
                1 if state["runner"] is not None and not state["pending"] else rule.cold_frames
            )
            frames = 1 if (expected_frames is None and rule.cold_frames == 1) else expected_frames
            if frames is None or frames < minimum:
                return None
            if state.pop("retry", False) and state["runner"] is None:
                state["remaining"] = [NEURAL_ENGINE]
            else:
                state["remaining"] = [unit for unit in state["remaining"] if unit == NEURAL_ENGINE]
            return (
                shape
                if self._usable(shape, max(self.maximum_pixels, rule.maximum_pixels))
                and self._room_to_compile(shape)
                else None
            )
        if self.architecture not in WHOLE_FRAME_ARCHITECTURES:
            return None
        state = self._state(shape)
        if state.pop("retry", False) and state["runner"] is None:
            state["remaining"] = list(self.units)
        return shape if self._usable(shape) and self._room_to_compile(shape) else None

    def configure_video_scope(
        self,
        *,
        height: int,
        width: int,
        tile_size: int,
        halo: int,
        expected_frames: int | None,
    ) -> bool:
        """Enable or disable a scoped-auto Core ML wrapper for the current job/frame."""
        if not self.scoped_compact_auto:
            return True
        setting = os.environ.get("LOCALSR_COREML_COMPACT", "auto").strip().lower()
        if (
            _coreml_disabled()
            or setting not in ("auto", "1")
            or self.scale != COMPACT_AUTO_SCALE
            or self._chip != "Apple M1 Pro"
            or self.fallback_device.type != "mps"
            or NEURAL_ENGINE not in self.units
            or tile_size != COMPACT_AUTO_TILE_SIZE
            or halo != COMPACT_AUTO_HALO
            or height * width < COMPACT_AUTO_MIN_PIXELS
        ):
            self._scoped_active = False
            return False
        total_ram, available_ram = _system_memory_bytes()
        if total_ram < 16 * 1024**3 or available_ram < 4 * 1024**3:
            self._scoped_active = False
            return False
        side = tile_size + 2 * halo
        shape = self._shape_for(side, side)
        state = self._state(shape)
        if state["program"] is None or state["unit"] not in (None, NEURAL_ENGINE):
            self._scoped_active = False
            return False
        resident = state["runner"] is not None and not state["pending"]
        minimum = 1 if resident else COMPACT_AUTO_MIN_FRAMES
        eligible = expected_frames is not None and expected_frames >= minimum
        self._scoped_active = eligible
        return eligible

    def _room_to_compile(self, shape: tuple[int, int]) -> bool:
        state = self._state(shape)
        program: _Program = state["program"]
        if (program.compiled / "coremldata.bin").exists():
            return True
        needed = COMPILE_BYTES_PER_PIXEL * shape[0] * shape[1] + COMPILE_FREE_HEADROOM
        free = min(
            _free_bytes(path)
            for path in (_existing_parent(self.cache_dir), Path(tempfile.gettempdir()))
        )
        if free >= needed:
            return True
        if not state.get("low_space"):
            state["low_space"] = True
            self._status(
                f"Not enough free disk space to prepare {self.architecture} for "
                f"{shape[1]}x{shape[0]} px frames ({needed / 1024**3:.1f} GB needed, "
                f"{free / 1024**3:.1f} GB free). Using smaller tiles instead."
            )
        return False

    def _usable(self, shape: tuple[int, int], maximum_pixels: int | None = None) -> bool:
        if shape[0] * shape[1] > (
            self.maximum_pixels if maximum_pixels is None else maximum_pixels
        ):
            return False
        state = self._state(shape)
        if state["program"] is None:
            return False
        if state["runner"] is not None:
            return True
        program: _Program = state["program"]
        return any(
            (verdict := program.verdict(unit)) is None or verdict.get("accepted")
            for unit in state["remaining"]
        )

    def fixed_shape(self) -> tuple[int, int] | None:
        if not self._scoped_active:
            return None
        shape = self.shape
        return shape if shape is not None and self._usable(shape) else None

    def _status(self, message: str) -> None:
        logger.info(message)
        if self.status_callback is not None:
            try:
                self.status_callback(message)
            except Exception:  # noqa: BLE001
                logger.debug("Core ML status callback failed", exc_info=True)

    def _note(self, message: str, *, status: bool = True) -> None:
        if status:
            self._status(message)
        if self.note_callback is not None:
            try:
                self.note_callback(message)
            except Exception:  # noqa: BLE001
                logger.debug("Core ML note callback failed", exc_info=True)

    def _fallback_label(self) -> str:
        return "the Apple GPU" if self.fallback_device.type == "mps" else "the CPU"

    def _check_cancelled(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise InterruptedError("Cancelled")

    def _run_fallback(self, image: torch.Tensor) -> torch.Tensor:
        self._unpark_fallback()
        image = image.to(self.fallback_device, self.fallback_dtype)
        return self.fallback_call(self.fallback, image)

    def _run_fast_fallback(self, image: torch.Tensor) -> torch.Tensor:
        if self.fallback_fast_dtype == self.fallback_dtype or self.fallback_device.type == "cpu":
            return self._run_fallback(image)
        if self._fast_fallback is None:
            self._unpark_fallback()
            with _without_runtime_patches(self.fallback):
                fast_model = copy.deepcopy(self.fallback)
            self._fast_fallback = fast_model.to(
                self.fallback_device, self.fallback_fast_dtype
            ).eval()
            _optimize_torch_fallback(self._fast_fallback, self.architecture)
            self._park_fallback()
        image = image.to(self.fallback_device, self.fallback_fast_dtype)
        return self.fallback_call(self._fast_fallback, image)

    def _run_fallback_tiled(
        self,
        image: torch.Tensor,
        runner: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        run_tile = self._run_fallback if runner is None else runner
        _, _, height, width = image.shape
        max_side = max(int(math.isqrt(MAXIMUM_PIXELS)), 1)
        halo = min(32, max_side // 4)
        tile = max(min(256, max_side - 2 * halo), 1)
        requirements = self.source_descriptor.size_requirements
        multiple = int(getattr(requirements, "multiple_of", 1) or 1)
        scale = self.scale
        output: torch.Tensor | None = None
        with torch.no_grad():
            for cy in range(0, height, tile):
                ch = min(tile, height - cy)
                y0, y1 = max(0, cy - halo), min(height, cy + ch + halo)
                for cx in range(0, width, tile):
                    self._check_cancelled()
                    cw = min(tile, width - cx)
                    x0, x1 = max(0, cx - halo), min(width, cx + cw + halo)
                    chunk = image[:, :, y0:y1, x0:x1]
                    ch_in, cw_in = chunk.shape[-2:]
                    pad_h = _align(max(ch_in, self.minimum), multiple) - ch_in
                    pad_w = _align(max(cw_in, self.minimum), multiple) - cw_in
                    if pad_h > 0 or pad_w > 0:
                        chunk = F.pad(chunk, (0, pad_w, 0, pad_h), mode="replicate")
                    piece = run_tile(chunk).detach().to("cpu", torch.float32)
                    if output is None:
                        output = torch.empty(
                            (1, piece.shape[1], height * scale, width * scale),
                            dtype=torch.float32,
                        )
                    output[:, :, cy * scale : (cy + ch) * scale, cx * scale : (cx + cw) * scale] = (
                        piece[
                            :,
                            :,
                            (cy - y0) * scale : (cy - y0 + ch) * scale,
                            (cx - x0) * scale : (cx - x0 + cw) * scale,
                        ]
                    )
                    del chunk, piece
        if self.fallback_device.type == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        assert output is not None
        return output

    def _drop_fast_fallback(self) -> None:
        if self._fast_fallback is not None:
            self._fast_fallback = None
            if self.fallback_device.type == "mps" and torch.backends.mps.is_available():
                torch.mps.empty_cache()
            elif self.fallback_device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    def set_fallback_fast_dtype(self, dtype: torch.dtype) -> None:
        if self.fallback_fast_dtype != dtype:
            self.fallback_fast_dtype = dtype
            self._drop_fast_fallback()
            self.states.clear()
            self.batch_runners.clear()
            self.batch_shape = None
            self.active_unit = None
            self.unit_message = None

    def close(self) -> None:
        self._drop_fast_fallback()
        self.batch_runners.clear()
        self.batch_shape = None
        self.states.clear()

    def _torch_tag(self) -> str:
        tags: list[str] = []
        if self.fallback_fast_dtype != torch.float32:
            tags.append(str(self.fallback_fast_dtype).removeprefix("torch."))
        return "-".join(tags)

    def _park_fallback(self) -> None:
        if self._fallback_parked or self.fallback_device.type == "cpu":
            return
        self.fallback.to("cpu")
        self._fallback_parked = True
        if self.fallback_device.type == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif self.fallback_device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _unpark_fallback(self) -> None:
        if self._fallback_parked:
            self.fallback.to(self.fallback_device)
            self._fallback_parked = False

    def _predict(self, runner, image: torch.Tensor) -> torch.Tensor:
        array = image.detach().to("cpu", torch.float32).contiguous().numpy()
        output = runner.predict({"image": array})["restored"]
        if isinstance(output, torch.Tensor):
            return output
        return torch.from_numpy(np.asarray(output, dtype=np.float32))

    def _pad(self, image: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
        height, width = image.shape[-2:]
        if (height, width) == shape:
            return image
        return F.pad(image, (0, shape[1] - width, 0, shape[0] - height), mode="replicate")

    def _state(self, shape: tuple[int, int]) -> dict:
        state = self.states.get(shape)
        if state is not None:
            self.states.move_to_end(shape)
            return state
        try:
            program = _Program(self.cache_dir, self.architecture, self.identity, shape)
            program.torch_tag = self._torch_tag()
            if self.architecture in SMALL_TRACE_ARCHITECTURES:
                program.trace_shape = self._shape_for(SMALL_TRACE_SIDE, SMALL_TRACE_SIDE)
        except Exception:  # noqa: BLE001
            logger.warning("Core ML is unavailable; using PyTorch", exc_info=True)
            program = None
        state = {
            "program": program,
            "runner": None,
            "unit": None,
            "pending": False,
            "remaining": list(self.units) if program is not None else [],
        }
        self.states[shape] = state
        while len(self.states) > 2:
            self.states.popitem(last=False)
        return state

    def _bounded(self, unit: str, work, on_late=None):
        if self.deadline is None:
            self.prepare_began = self.clock()
            self.deadline = self.prepare_began + PREPARE_BUDGET_SECONDS
        allowed = self.deadline - self.clock()
        if unit == NEURAL_ENGINE:
            name = "Preparing the Neural Engine (once per model and tile size)"
            fallback = f"continues on {self._fallback_label()}"
        else:
            name = "Preparing the faster path (once per model and tile size)"
            fallback = "starts on the standard path"
        if allowed <= 0:
            error = PreparationTimeout(name, PREPARE_BUDGET_SECONDS)
            error.allowed = 0.0
            raise error
        try:
            return bounded_preparation(
                name,
                PREPARE_BUDGET_SECONDS,
                work,
                fallback=fallback,
                slot=COREML_SLOT,
                cancel_event=self.cancel_event,
                status=self._status,
                deadline=self.deadline,
                since=self.prepare_began,
                on_late=on_late,
                clock=self.clock,
            )
        except PreparationTimeout as error:
            error.allowed = allowed
            raise

    def _load_unit(self, program: _Program, unit: str):
        def finished_late(kind: str, value) -> None:
            if kind != "ok":
                return
            del value
            started = time.perf_counter()
            try:
                again = _load_compiled(program.compiled, unit)
            except Exception:  # noqa: BLE001
                return
            del again
            if time.perf_counter() - started <= CACHED_LOAD_SECONDS:
                program.clear_timeouts((unit,))

        return self._bounded(unit, lambda: _load_compiled(program.compiled, unit), finished_late)

    def _convert(self, state: dict, unit: str) -> None:
        program: _Program = state["program"]

        def convert() -> None:
            raw = self._export_module()
            program.ensure_compiled(raw, self.input_channels)

        def finished_late(kind: str, _value) -> None:
            if kind == "ok":
                program.clear_timeouts(self.units)

        self._bounded(unit, convert, finished_late)

    def _give_up(self, state: dict, error: PreparationTimeout, units: list[str]) -> None:
        program: _Program = state["program"]
        state["remaining"].clear()
        state["retry"] = True
        allowed = getattr(error, "allowed", 0.0)
        if not error.busy and allowed >= PREPARE_BUDGET_SECONDS / 2:
            for unit in units:
                program.store_verdict(unit, timeout_verdict(allowed))
        reason = (
            "the faster one is still being prepared for an earlier model"
            if error.busy
            else "the faster one was not ready in time"
        )
        logger.warning("Core ML: %s, for %s: %s", reason, self.architecture, error)
        self._note(f"Running on the standard path: {reason}.")

    def _next_runner(self, state: dict, *, count_use: bool = True) -> None:
        program: _Program = state["program"]
        state["runner"], state["unit"], state["pending"] = None, None, False
        skipped_for_timeout = False
        skipped_for_speed = False
        while state["remaining"]:
            unit = state["remaining"].pop(0)
            verdict = program.verdict(unit)
            if verdict is not None and not verdict.get("accepted"):
                skipped_for_timeout |= bool(verdict.get("timed_out"))
                if _is_speed_rejection(verdict):
                    skipped_for_speed = True
                    skipped = state.setdefault("skipped_speed_units", [])
                    if unit not in skipped:
                        skipped.append(unit)
                    if count_use:
                        record_use = getattr(program, "record_verdict_use", None)
                        if callable(record_use):
                            record_use(unit)
                continue
            if not (program.compiled / "coremldata.bin").exists():
                try:
                    self._convert(state, unit)
                except InterruptedError:
                    raise
                except PreparationTimeout as error:
                    self._give_up(state, error, [unit, *state["remaining"]])
                    return
                except Exception as error:  # noqa: BLE001
                    logger.warning("Core ML conversion of %s failed: %s", self.architecture, error)
                    if not _is_resource_failure(error):
                        for rejected in (unit, *state["remaining"]):
                            program.store_verdict(
                                rejected,
                                {"accepted": False, "reason": f"conversion: {error}"[:500]},
                            )
                    state["remaining"].clear()
                    break
            try:
                self._check_cancelled()
                runner = self._load_unit(program, unit)
            except InterruptedError:
                raise
            except PreparationTimeout as error:
                self._give_up(state, error, [unit])
                return
            except Exception as error:  # noqa: BLE001
                logger.warning("Core ML %s for %s failed: %s", unit, self.architecture, error)
                if not _is_resource_failure(error):
                    program.store_verdict(unit, {"accepted": False, "reason": str(error)[:500]})
                continue
            state["runner"], state["unit"] = runner, unit
            state["pending"] = verdict is None
            if not state["pending"]:
                self._announce(unit)
            return
        if skipped_for_speed:
            state["retry"] = True
        if skipped_for_timeout:
            state["retry"] = True
            self._note(
                "Running on the standard path: the faster one was not ready in time for this "
                "model earlier.",
                status=False,
            )

    def batch_lanes(
        self, sample: torch.Tensor, shape: tuple[int, int], *, gpu: bool = False
    ) -> list:
        """Two native runners per accepted unit at one fixed shape, for multi-tile photos.

        Each runner owns its input buffer, so two calls per unit can be in flight while
        releasing the GIL. Stored verdicts are reused; without an accepted Neural Engine
        or a compiled native program, the result is empty and the caller uses one runner.
        """
        if not self._scoped_active:
            return []
        if NEURAL_ENGINE not in self.units or shape != self._shape_for(*shape):
            return []
        if shape[0] * shape[1] > self.maximum_pixels or self.normal_path_gave_up(shape):
            return []
        if self.batch_shape != shape:
            self.batch_shape = shape
            self.batch_runners.clear()
        program = self._state(shape)["program"]
        if program is None or not (program.compiled / "coremldata.bin").exists():
            return []
        lanes = []
        for unit in (NEURAL_ENGINE, CORE_ML_GPU) if gpu else (NEURAL_ENGINE,):
            self._check_cancelled()
            if unit not in self.units:
                continue
            if unit not in self.batch_runners:
                state = {
                    "program": program,
                    "runner": None,
                    "unit": None,
                    "pending": False,
                    "remaining": [unit],
                }
                try:
                    self._next_runner(state, count_use=unit != NEURAL_ENGINE)
                    if state["runner"] is not None and state["pending"]:
                        self._gate(state, sample)
                    runner = state["runner"]
                    second = None
                    if isinstance(runner, _NativeRunner) and not state["pending"]:
                        second = self._load_unit(program, unit)
                    if not isinstance(second, _NativeRunner):
                        if unit == NEURAL_ENGINE:
                            return []
                        continue
                    self.batch_runners[unit] = [runner, second]
                except InterruptedError:
                    raise
                except Exception as error:  # noqa: BLE001 - serial fallback runs the photo
                    logger.warning("Core ML batch lane %s unavailable: %s", unit, error)
                    if unit == NEURAL_ENGINE:
                        return []
                    continue
            lanes.extend(self.batch_runners[unit])
        if lanes:
            units = [unit for unit in (NEURAL_ENGINE, CORE_ML_GPU) if unit in self.batch_runners]
            units = units if gpu else [NEURAL_ENGINE]
            self._say_units(NEURAL_ENGINE, " and ".join(UNIT_LABELS[unit] for unit in units))
            self._drop_fast_fallback()
            self._park_fallback()
        return lanes

    def forget_batch_unit(self, unit: str) -> None:
        """Drop a unit's batch runners after one failed; the next photo loads new ones."""
        self.batch_runners.pop(unit, None)

    def normal_path_gave_up(self, shape: tuple[int, int]) -> bool:
        state = self.states.get(shape)
        return state is not None and state["runner"] is None and not state["remaining"]

    def _say_units(self, unit: str, labels: str) -> None:
        message = f"{self.architecture} runs on {labels}."
        if self.active_unit != unit or self.unit_message != message:
            self.active_unit, self.unit_message = unit, message
            self._status(message)

    def _announce(self, unit: str) -> None:
        self._say_units(unit, UNIT_LABELS.get(unit, unit))

    def _call_time(
        self,
        function,
        *,
        synchronize: torch.device | None = None,
        repeats: int = 3,
        warm: bool = False,
    ) -> float:
        """Invoke ``self._time``, tolerating test monkeypatches without a ``warm`` parameter."""
        parameters = inspect.signature(self._time).parameters
        kwargs: dict = {"synchronize": synchronize, "repeats": repeats}
        if "warm" in parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()
        ):
            kwargs["warm"] = warm
        return self._time(function, **kwargs)

    def _gate(self, state: dict, padded: torch.Tensor) -> torch.Tensor | None:
        unit, runner, program = state["unit"], state["runner"], state["program"]
        large = padded.shape[-2] * padded.shape[-1] > MAXIMUM_PIXELS
        fallback = self._run_fallback_tiled if large else self._run_fallback
        reference = fallback(padded)
        if (
            float(padded.detach().float().std(dim=(-2, -1), unbiased=False).max())
            < MINIMUM_GATE_DETAIL
        ):
            return reference
        reference_cpu = reference.detach().to("cpu", torch.float32)
        if not torch.isfinite(reference_cpu).all() or (
            reference_cpu.amin() < -4 or reference_cpu.amax() > 5
        ):
            return reference
        try:
            candidate = self._bounded(unit, lambda: self._predict(runner, padded))
        except PreparationTimeout as error:
            state["runner"], state["unit"], state["pending"] = None, None, False
            self._give_up(state, error, [unit])
            return None
        psnr = _psnr(candidate.numpy(), reference_cpu.numpy())
        del reference, reference_cpu
        forced = _coreml_forced()
        accepted = bool(np.isfinite(candidate.numpy()).all()) and psnr >= MINIMUM_PSNR
        coreml_ms = torch_ms = None
        if accepted and not forced:
            # The bounded prediction above already ran this program on this tile: it is warm.
            coreml_ms = self._call_time(lambda: self._predict(runner, padded), warm=True)
            torch_ms = self._time_torch_path(padded)
            margin = NEURAL_ENGINE_SPEED_MARGIN if unit == NEURAL_ENGINE else 1.0
            accepted = coreml_ms <= torch_ms * margin
        reason = (
            ("matched (forced)" if forced else "matched and fast enough")
            if accepted
            else (SPEED_REJECTION_REASON if coreml_ms is not None else "did not match PyTorch")
        )
        program.store_verdict(
            unit,
            {
                "accepted": accepted,
                "reason": reason,
                "psnr": None if math.isinf(psnr) else round(psnr, 2),
                "coreml_ms": None if coreml_ms is None else round(coreml_ms, 2),
                "torch_ms": None if torch_ms is None else round(torch_ms, 2),
            },
        )
        logger.info(
            "Core ML gate %s %s: %s (PSNR %.1f dB, %s ms vs PyTorch %s ms)",
            self.architecture,
            unit,
            reason,
            psnr,
            coreml_ms,
            torch_ms,
        )
        if accepted:
            state["pending"] = False
            self._announce(unit)
            self._drop_fast_fallback()
            self._park_fallback()
            return candidate
        if reason == SPEED_REJECTION_REASON:
            state["retry"] = True
            skipped = state.setdefault("skipped_speed_units", [])
            if unit not in skipped:
                skipped.append(unit)
        self._next_runner(state)
        return None

    def _time_torch_path(self, padded: torch.Tensor) -> float:
        """Time the PyTorch path production would run for this tile shape."""
        large = padded.shape[-2] * padded.shape[-1] > MAXIMUM_PIXELS
        if self.fallback_fast_dtype == self.fallback_dtype or self.fallback_device.type == "cpu":
            if large:
                return self._call_time(
                    lambda: self._run_fallback_tiled(padded),
                    synchronize=self.fallback_device,
                    repeats=1,
                    warm=True,
                )
            return self._call_time(
                lambda: self._run_fallback(padded),
                synchronize=self.fallback_device,
                warm=True,
            )
        self._unpark_fallback()
        with _without_runtime_patches(self.fallback):
            fast_model = copy.deepcopy(self.fallback)
        try:
            fast_model = fast_model.to(self.fallback_device, self.fallback_fast_dtype).eval()
            _optimize_torch_fallback(fast_model, self.architecture)

            def run_fast(tensor, _model=fast_model):
                return self.fallback_call(
                    _model, tensor.to(self.fallback_device, self.fallback_fast_dtype)
                )

            if large:
                return self._call_time(
                    lambda: self._run_fallback_tiled(padded, run_fast),
                    synchronize=self.fallback_device,
                    repeats=1,
                )
            return self._call_time(lambda: run_fast(padded), synchronize=self.fallback_device)
        finally:
            del fast_model
            if self.fallback_device.type == "mps" and torch.backends.mps.is_available():
                torch.mps.empty_cache()
            elif self.fallback_device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    @staticmethod
    def _time(
        function,
        *,
        synchronize: torch.device | None = None,
        repeats: int = 3,
        warm: bool = False,
    ) -> float:
        def run():
            function()
            if synchronize is not None and synchronize.type == "mps":
                torch.mps.synchronize()

        if not warm:
            run()
        samples = []
        for _ in range(repeats):
            started = time.perf_counter()
            run()
            samples.append((time.perf_counter() - started) * 1000)
        samples.sort()
        return samples[len(samples) // 2]

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        self._check_cancelled()
        if not self._scoped_active:
            return self._run_fast_fallback(image)
        height, width = image.shape[-2:]
        shape = self.shape
        if shape is None:
            side = max(height, width)
            shape = self.shape = self._shape_for(side, side)
        if height > shape[0] or width > shape[1] or shape[0] * shape[1] > self.maximum_pixels:
            if image.shape[-2] * image.shape[-1] > MAXIMUM_PIXELS:
                return self._run_fallback_tiled(image, self._run_fast_fallback)
            return self._run_fast_fallback(image)
        state = self._state(shape)
        if state["runner"] is None and state["remaining"]:
            self._next_runner(state)
        padded = self._pad(image, shape)
        while state["runner"] is not None:
            self._check_cancelled()
            try:
                if state["pending"]:
                    output = self._gate(state, padded)
                    if output is None:
                        continue
                else:
                    output = self._predict(state["runner"], padded)
                    self._park_fallback()
            except InterruptedError:
                raise
            except Exception as error:  # noqa: BLE001
                logger.warning("Core ML %s failed during a tile: %s", state["unit"], error)
                if _is_resource_failure(error):
                    state["remaining"].clear()
                    state["runner"], state["unit"], state["pending"] = None, None, False
                    break
                state["program"].store_verdict(
                    state["unit"], {"accepted": False, "reason": str(error)[:500]}
                )
                self._next_runner(state)
                continue
            self._check_cancelled()
            return output[..., : height * self.scale, : width * self.scale]
        if self.active_unit is not None:
            self.active_unit = None
            if NEURAL_ENGINE in self.units:
                self._status(f"{self.architecture} runs on the GPU, not the Neural Engine.")
            else:
                self._status(f"{self.architecture} runs on the GPU.")
        if image.shape[-2] * image.shape[-1] > MAXIMUM_PIXELS:
            return self._run_fallback_tiled(image, self._run_fast_fallback)
        return self._run_fast_fallback(image)


class CoreMLImageDescriptor:
    """A Spandrel descriptor whose network runs through Core ML when it can."""

    def __init__(
        self,
        descriptor,
        *,
        units: tuple[str, ...],
        identity: str,
        cache_dir: str | os.PathLike[str] | None = None,
        fallback_fast_dtype: torch.dtype | None = None,
        scoped_compact_auto: bool = False,
    ):
        self.descriptor = copy.copy(descriptor)
        self.descriptor._model = _CoreMLImage(
            descriptor,
            units,
            identity,
            cache_dir=Path(cache_dir) if cache_dir is not None else default_cache_directory(),
            fallback_fast_dtype=fallback_fast_dtype,
            scoped_compact_auto=scoped_compact_auto,
        ).eval()
        self.descriptor._call_fn = lambda model, image: model(image)

    def set_fallback_fast_dtype(self, dtype: torch.dtype) -> None:
        self.model.set_fallback_fast_dtype(dtype)

    def __getattr__(self, name):
        return getattr(self.descriptor, name)

    def __call__(self, image):
        return self.descriptor(image)

    def batch_lanes(
        self, sample: torch.Tensor, shape: tuple[int, int], *, gpu: bool = False
    ) -> list:
        return self.model.batch_lanes(sample, shape, gpu=gpu)

    def forget_batch_unit(self, unit: str) -> None:
        self.model.forget_batch_unit(unit)

    def normal_path_gave_up(self, shape: tuple[int, int]) -> bool:
        return self.model.normal_path_gave_up(shape)

    def close(self) -> None:
        self.model.close()

    def set_cancel_event(self, cancel_event):
        self.model.cancel_event = cancel_event

    def set_status_callback(self, callback):
        self.model.status_callback = callback

    def set_note_callback(self, callback):
        self.model.note_callback = callback

    def prepare_tiles(self, tile_size: int, halo: int, frame: tuple[int, int] | None = None):
        self.model.prepare(tile_size, halo, frame)

    def prepare_whole_frame(self) -> bool:
        return self.model.prepare_whole_frame()

    def defer_compile(self) -> bool:
        return self.model.defer_compile()

    def compile_deferred(self) -> None:
        self.model.compile_deferred()

    def configure_video_scope(
        self,
        *,
        height: int,
        width: int,
        tile_size: int,
        halo: int,
        expected_frames: int | None,
    ) -> bool:
        return self.model.configure_video_scope(
            height=height,
            width=width,
            tile_size=tile_size,
            halo=halo,
            expected_frames=expected_frames,
        )

    def whole_frame_shape(
        self, height: int, width: int, halo: int, *, expected_frames: int | None = None
    ) -> tuple[int, int] | None:
        return self.model.whole_frame_shape(height, width, halo, expected_frames=expected_frames)

    @property
    def active_unit(self) -> str | None:
        return self.model.active_unit

    @property
    def fixed_input_shape(self) -> tuple[int, int] | None:
        return self.model.fixed_shape()

    @property
    def window_phase(self) -> int:
        return self.model.window_phase

    @property
    def input_device(self) -> torch.device | None:
        return torch.device("cpu") if self.model.fixed_shape() is not None else None


class _ChannelLayerNorm(torch.nn.Module):
    """Express NAFNet's channel normalization as standard layer_norm for export."""

    def __init__(self, original):
        super().__init__()
        self.weight, self.bias, self.eps = original.weight, original.bias, original.eps

    def forward(self, image):
        channels_last = image.permute(0, 2, 3, 1)
        return F.layer_norm(
            channels_last, (self.weight.shape[0],), self.weight, self.bias, self.eps
        ).permute(0, 3, 1, 2)


def prepare_export_model(module: torch.nn.Module, architecture: str) -> None:
    """Freeze SPAN's three-branch convolutions and normalize NAFNet LayerNorm2d before tracing."""
    for name, child in list(module.named_children()):
        kind = type(child).__name__
        if architecture == "NAFNet" and kind == "LayerNorm2d":
            setattr(module, name, _ChannelLayerNorm(child))
        elif architecture == "SPAN" and kind == "Conv3XC":
            child.update_params()
            fused = copy.deepcopy(child.eval_conv)
            if child.has_relu:
                fused = torch.nn.Sequential(fused, torch.nn.LeakyReLU(0.05))
            setattr(module, name, fused)
        else:
            prepare_export_model(child, architecture)


class _RawImage(torch.nn.Module):
    """The network as Spandrel calls it, on the CPU in FP32: what is traced and converted."""

    def __init__(self, descriptor):
        super().__init__()
        with _without_runtime_patches(descriptor.model):
            self.model = copy.deepcopy(descriptor.model).cpu().float().eval()
        self.call_fn = descriptor._call_fn
        prepare_export_model(self.model, descriptor.architecture.name)

    def forward(self, image):
        return self.call_fn(self.model, image)
