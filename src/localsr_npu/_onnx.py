# Copyright (c) 2026 Hermes Reisner
# SPDX-License-Identifier: AGPL-3.0-only
# Licensed under GNU AGPL v3 only; see LICENSE and LICENSE-EXCEPTIONS.

"""ONNX Runtime execution for Intel NPUs, Intel OpenVINO GPUs and Windows DirectML GPUs.

Graphs are exported in memory from the verified Spandrel/PULSE checkpoint, optionally
quantized to W8A8 INT8 for fingerprinted PULSE weights on an Intel NPU, and checked on
the first detailed tile plus a deterministic test pattern against FP32 PyTorch on the CPU
(>= 45 dB PSNR on FP16/INT8 NPU, >= 50 dB PSNR on FP32 GPU, and faster than CPU in
automatic mode).
"""

from __future__ import annotations

import copy
import gc
import hashlib
import io
import json
import logging
import math
import os
import signal
import tempfile
import threading
import time
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import _gpu_guard, _npu_int8
from ._gpu_guard import gate_cache_directory
from ._preparation import PreparationTimeout, bounded_preparation, busy_slot

logger = logging.getLogger(__name__)

OPENVINO_IGPU_MAX_TILE_ENV = "LOCALSR_OPENVINO_IGPU_MAX_TILE"
DEFAULT_OPENVINO_IGPU_MAX_TILE = 128


def directml_available() -> bool:
    try:
        import onnxruntime as ort

        ort.disable_telemetry_events()
        return "DmlExecutionProvider" in ort.get_available_providers()
    except (ImportError, OSError, RuntimeError):
        return False


class _ChannelLayerNorm(torch.nn.Module):
    """Express NAFNet's channel normalization as the native ONNX operation."""

    def __init__(self, original) -> None:
        super().__init__()
        self.weight, self.bias, self.eps = original.weight, original.bias, original.eps

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        channels_last = image.permute(0, 2, 3, 1)
        return F.layer_norm(
            channels_last, (self.weight.shape[0],), self.weight, self.bias, self.eps
        ).permute(0, 3, 1, 2)


def prepare_export_model(module: torch.nn.Module, architecture: str) -> None:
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
    def __init__(self, descriptor) -> None:
        super().__init__()
        self.model = copy.deepcopy(descriptor.model).cpu().float().eval()
        self.call_fn = descriptor._call_fn
        prepare_export_model(self.model, descriptor.architecture.name)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.call_fn(self.model, image)


MINIMUM_PSNR = 50.0
CUDA_MAX_ERROR = 1 / 255
NPU_MINIMUM_PSNR = 45.0
NPU_ARCHITECTURES = frozenset({"SPAN", "PULSE", "ESRGAN", "FBCNN", "NAFNet"})
_MAXIMUM_VERDICTS = 400
_LARGE_GRAPH_BYTES = 256 * 1024**2
ONNX_PREPARE_SECONDS = 300.0
OPENVINO_GPU_TILE_TIMEOUT_SECONDS = 60.0
OPENVINO_GPU_TILE_TIMEOUT_MULTIPLIER = 10.0
OPENVINO_GPU_TILE_TIMEOUT_MAX_SECONDS = 300.0
OPENVINO_GPU_SPOT_REGATE_TILE = 2
ONNX_SLOT = "onnx"

_NPU_COMPILER_MISSING_FRAGMENTS = (
    "ze_result_error_unsupported_feature",
    "0x78000003",
)
_PROGRAMS: dict[str, frozenset[str]] = {}
_DEVICE_LOST_FRAGMENTS = (
    "887a0005",
    "887a0006",
    "887a0007",
    "887a0020",
    "device removed",
    "device_removed",
    "device hung",
    "device_hung",
    "device reset",
    "dxgi_error_device",
)
_MEMORY_FRAGMENTS = (
    "out of memory",
    "not enough memory",
    "insufficient memory",
    "failed to allocate",
    "e_outofmemory",
    "0x8007000e",
    "bad allocation",
    "bad_alloc",
    "allocation failed",
    "cudaerrormemoryallocation",
    "out of gpu resources",
    "cl_out_of_resources",
    "cl_mem_object_allocation_failure",
)
_DETAILED_TILE_STD = 0.03
_OPENVINO_FP32 = json.dumps({"GPU": {"INFERENCE_PRECISION_HINT": "f32"}})
_OPENVINO_ACCURACY = json.dumps(
    {"GPU": {"INFERENCE_PRECISION_HINT": "f32", "EXECUTION_MODE_HINT": "ACCURACY"}}
)

ROUTE_CONFIGS = {
    "DmlExecutionProvider": (
        ("default", {}, "all"),
        ("no-metacommands", {"disable_metacommands": "true"}, "all"),
        ("no-metacommands-basic", {"disable_metacommands": "true"}, "basic"),
    ),
    "OpenVINOExecutionProvider": (
        ("fp32", {"load_config": _OPENVINO_FP32}, "all"),
        ("fp32-accuracy-basic", {"load_config": _OPENVINO_ACCURACY}, "basic"),
    ),
    "CUDAExecutionProvider": (("fp32-no-tf32", {"use_tf32": "0"}, "all"),),
    "CPUExecutionProvider": (("default", {}, "all"),),
}
NPU_ROUTE_CONFIGS = (("npu-fp16", {}, "all"),)
NPU_CACHE_LIMIT = 2 * 1024**3


def _route_configs(route: OnnxRoute) -> tuple:
    return NPU_ROUTE_CONFIGS if route.kind == "NPU" else ROUTE_CONFIGS[route.provider]


def _npu_cache_directory(cache_dir: Path | None = None) -> Path:
    return gate_cache_directory(cache_dir) / "npu-cache"


def _trim_npu_cache(directory: Path, limit: int | None = None, keep=frozenset()) -> None:
    limit = NPU_CACHE_LIMIT if limit is None else limit
    try:
        blobs = sorted(
            (path.stat().st_mtime, path.stat().st_size, path)
            for path in directory.iterdir()
            if path.is_file()
        )
    except OSError:
        return
    total = sum(size for _, size, _ in blobs)
    for _, size, path in blobs:
        if total <= limit:
            break
        if path.name in keep:
            continue
        try:
            path.unlink()
        except OSError:
            continue
        total -= size


def _cache_files(directory: Path) -> frozenset[str]:
    try:
        return frozenset(path.name for path in directory.iterdir() if path.is_file())
    except OSError:
        return frozenset()


def _provider_options(
    route: OnnxRoute,
    options: dict,
    keep=frozenset(),
    *,
    cache_dir: Path | None = None,
) -> dict:
    if route.kind != "NPU":
        return dict(options)
    cache = _npu_cache_directory(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    _trim_npu_cache(cache, keep=keep)
    return {**options, "load_config": json.dumps({"NPU": {"CACHE_DIR": str(cache)}})}


def _open_ep_session(ort, graph: bytes, options, route: OnnxRoute, provider_options: dict):
    if route.ep_device is not None:
        options.add_provider_for_devices([route.ep_device], provider_options)
        return ort.InferenceSession(graph, sess_options=options)
    if route.provider == "OpenVINOExecutionProvider":
        raise ValueError("The OpenVINO route needs an OpenVINO device")
    if route.provider not in ort.get_available_providers():
        raise RuntimeError(f"Requested ONNX provider is unavailable: {route.provider}")
    providers: list = [route.provider]
    if route.provider == "DmlExecutionProvider":
        providers = [
            (route.provider, {"device_id": str(route.device_index), **provider_options}),
            "CPUExecutionProvider",
        ]
    elif route.provider == "CUDAExecutionProvider":
        providers = [
            (route.provider, {"device_id": str(route.device_index), **provider_options}),
            "CPUExecutionProvider",
        ]
    return ort.InferenceSession(graph, sess_options=options, providers=providers)


def _uses_profile(route: OnnxRoute) -> bool:
    return route.kind != "NPU"


def _session_options(architecture: str, optimization: str):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_mem_pattern = False
    options.intra_op_num_threads = 2
    if architecture == "NAFNet":
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    elif optimization == "basic":
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    return options


def compile_into_cache(
    route: OnnxRoute,
    graph: bytes,
    architecture: str = "",
    *,
    cache_dir: Path | None = None,
) -> None:
    """Compile an OpenVINO NPU graph only to populate the NPU disk cache."""
    import onnxruntime as ort

    ort.disable_telemetry_events()
    _config_name, config_opts, optimization = NPU_ROUTE_CONFIGS[0]
    options = _session_options(architecture, optimization)
    provider_opts = _provider_options(route, config_opts, cache_dir=cache_dir)
    _open_ep_session(ort, graph, options, route, provider_opts)


class GpuRouteRejected(RuntimeError):
    """No configuration of the ONNX route reproduced the CPU's result for this model."""


class _CpuFallback(GpuRouteRejected):
    def __init__(
        self,
        message: str,
        reference: np.ndarray | None = None,
        *,
        busy: bool = False,
        mismatch: bool = False,
    ) -> None:
        super().__init__(message)
        self.reference = reference
        self.busy = busy
        self.mismatch = mismatch


class GpuDeviceLost(RuntimeError):
    """The graphics driver removed or reset the device."""


class GpuTileTimeout(GpuDeviceLost):
    """A GPU tile run exceeded its watchdog limit."""

    def __init__(
        self,
        message: str,
        *,
        timeout_seconds: float,
        device: str = "",
        architecture: str = "",
    ) -> None:
        super().__init__(message)
        self.timeout_seconds = timeout_seconds
        self.device = device
        self.architecture = architecture


@dataclass(frozen=True)
class OnnxRoute:
    provider: str = "DmlExecutionProvider"
    device_index: int = 0
    ep_device: object = None
    identity: str = ""
    label: str = ""
    persist: bool = True
    device: str = ""
    kind: str = "GPU"
    integrated: bool = False

    def __post_init__(self) -> None:
        if self.provider not in ROUTE_CONFIGS or self.device_index < 0:
            raise ValueError("Invalid ONNX execution provider or device index")
        if self.provider == "OpenVINOExecutionProvider" and self.ep_device is None:
            raise ValueError("The OpenVINO route needs an OpenVINO device")


def cap_tile_size_for_route(tile_size: int, route: OnnxRoute) -> int:
    """Cap OpenVINO integrated GPU tiles to 128 px (avoids Arrow Lake i915 256 px fence hangs)."""
    if route.provider == "OpenVINOExecutionProvider" and route.kind == "GPU" and route.integrated:
        override = os.environ.get(OPENVINO_IGPU_MAX_TILE_ENV, "").strip()
        if override:
            try:
                limit = int(override)
                if limit > 0:
                    return min(tile_size, limit)
            except ValueError:
                pass
        return min(tile_size, DEFAULT_OPENVINO_IGPU_MAX_TILE)
    return tile_size


def _clean_device_name(name: str) -> str:
    return " ".join(str(name or "").split()) or "Accelerator"


def resolve_onnx_route(device_str: str) -> OnnxRoute | None:
    """Resolve an ONNX device specifier ('openvino-npu[:key]', 'openvino-gpu[:key]',
    'openvino:<key>', 'intel-npu', 'directml[:index]') into an OnnxRoute, or None for PyTorch."""
    spec = device_str.strip()
    lower = spec.lower()
    if lower in {"intel-npu", "openvino-npu"} or lower.startswith("openvino-npu:"):
        from ._openvino import device_for

        _, _, key = spec.partition(":")
        device = device_for(key, kind="NPU")
        if device is None:
            raise RuntimeError(
                "No Intel NPU is available through OpenVINO (install localsr-npu[openvino] "
                "and Intel's NPU driver/compiler)."
            )
        return _build_openvino_route(device, f"openvino-npu:{device['key']}")

    if lower == "openvino-gpu" or lower.startswith("openvino-gpu:"):
        from ._openvino import device_for

        _, _, key = spec.partition(":")
        device = device_for(key, kind="GPU")
        if device is None:
            raise RuntimeError(
                "No Intel GPU is available through OpenVINO (install localsr-npu[openvino] "
                "and Intel's graphics compute runtime)."
            )
        return _build_openvino_route(device, f"openvino-gpu:{device['key']}")

    if lower.startswith("openvino:"):
        from ._openvino import device_for

        _, _, key = spec.partition(":")
        device = device_for(key)
        if device is None:
            raise RuntimeError(f"OpenVINO device '{key}' is not available.")
        prefix = "openvino-npu" if device.get("kind") == "NPU" else "openvino-gpu"
        return _build_openvino_route(device, f"{prefix}:{device['key']}")

    if lower == "directml" or lower.startswith("directml:"):
        if not directml_available():
            raise RuntimeError(
                "DirectML is unavailable (install localsr-npu[directml] on Windows)."
            )
        _, has_colon, raw_key = spec.partition(":")
        raw_index = raw_key if has_colon and raw_key else "0"
        try:
            index = int(raw_index)
        except ValueError as error:
            raise ValueError(f"Invalid DirectML device identifier: {device_str}") from error
        if index < 0:
            raise ValueError(f"Invalid DirectML device identifier: {device_str}")
        from ._windows_adapters import directml_adapters

        try:
            adapters = directml_adapters()
        except (OSError, RuntimeError):
            adapters = []
        adapter = next((a for a in adapters if a["index"] == index), None)
        canonical = f"directml:{index}"
        if adapter is None:
            return OnnxRoute(
                "DmlExecutionProvider",
                index,
                identity=canonical,
                label=canonical,
                persist=False,
                device=canonical,
            )

        def describe(entry: dict) -> str:
            return "|".join(
                (
                    entry["name"],
                    f"{entry['vendor_id']:04x}:{entry.get('device_id', 0):04x}"
                    f":{entry.get('subsystem_id', 0):08x}",
                    str(entry.get("driver_version")),
                )
            )

        identity = describe(adapter)
        twins = sum(1 for entry in adapters if describe(entry) == identity)
        return OnnxRoute(
            "DmlExecutionProvider",
            index,
            identity=identity,
            label=f"{_clean_device_name(adapter['name'])} (DirectML)",
            persist=adapter.get("driver_version") is not None and twins == 1,
            device=canonical,
            integrated=bool(adapter.get("uma")),
        )

    return None


def _build_openvino_route(device: dict, canonical_id: str) -> OnnxRoute:
    kind = device.get("kind", "GPU")
    identity = "|".join(
        (
            device["key"],
            device["name"],
            device["device_id"],
            device["architecture"],
            device["plugin_version"],
            str(device.get("driver")),
        )
    )
    suffix = "NPU" if kind == "NPU" else "OpenVINO"
    return OnnxRoute(
        "OpenVINOExecutionProvider",
        ep_device=device["ep_device"],
        identity=identity,
        label=f"{_clean_device_name(device['name'])} ({suffix})",
        persist=device.get("driver") is not None,
        device=canonical_id,
        kind=kind,
        integrated=bool(device.get("integrated", False)),
    )


class _Verdicts:
    """Stored first-tile checks, keyed by graph, route, configuration, device and versions."""

    def __init__(self, directory: Path, persist: bool = True) -> None:
        self.path = directory / "verdicts.json"
        self.memory: dict | None = None if persist else {}

    def _read(self) -> dict:
        if self.memory is not None:
            return self.memory
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}

    def get(self, key: str) -> dict | None:
        value = self._read().get(key)
        return value if isinstance(value, dict) else None

    def put(self, key: str, verdict: dict) -> None:
        verdicts = self._read()
        verdicts[key] = {**verdict, "recorded": datetime.now(UTC).isoformat(timespec="seconds")}
        if self.memory is not None:
            return
        if len(verdicts) > _MAXIMUM_VERDICTS:
            newest = sorted(verdicts.items(), key=lambda item: str(item[1].get("recorded", "")))
            verdicts = dict(newest[-_MAXIMUM_VERDICTS:])
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(f".{os.getpid()}-{threading.get_ident()}.tmp")
            temporary.write_text(json.dumps(verdicts, indent=2), encoding="utf-8")
            os.replace(temporary, self.path)
        except OSError:
            logger.warning("Could not store the ONNX check result", exc_info=True)


def _psnr(first: np.ndarray, second: np.ndarray) -> float:
    error = float(np.mean((np.clip(first, 0, 1) - np.clip(second, 0, 1)) ** 2))
    return math.inf if error == 0 else 10 * math.log10(1 / error)


def _package_version() -> str:
    from ._version import __version__

    return __version__


class _OnnxImage(torch.nn.Module):
    def __init__(
        self,
        descriptor,
        route: OnnxRoute,
        *,
        cache_dir: str | os.PathLike[str] | None = None,
        int8: bool | None = None,
    ) -> None:
        super().__init__()
        self._descriptor = descriptor
        self.reference_model = descriptor.model
        self.reference_call = descriptor._call_fn
        self.architecture = descriptor.architecture.name
        self.scale = descriptor.scale
        self.output_channels = descriptor.output_channels
        self.route = route
        self.int8_setting = int8
        self.int8_graph = False
        self.minimum_psnr = NPU_MINIMUM_PSNR if route.kind == "NPU" else MINIMUM_PSNR
        self.provider = route.provider
        self.device_index = route.device_index
        self.sessions: OrderedDict = OrderedDict()
        self.cancel_event: threading.Event | None = None
        self.status_callback = None
        self.note_callback = None
        self.execution_verified = False
        self.automatic_device = False
        self.cpu_on_mismatch = False
        self.cpu_fallback_reason: str | None = None
        self._cpu_fallback_mismatch = False
        self.cpu_fallback_announced = False
        self._cpu_fallback_busy = False
        self.last_tile_used_gpu = False
        self.cpu_tiles = 0
        self.cache_dir = gate_cache_directory(cache_dir)
        self.verdicts = _Verdicts(self.cache_dir, persist=route.persist)
        self.crashes = _gpu_guard.CrashNotes(self.cache_dir)
        self.preflight_passed = _gpu_guard.Passed(self.cache_dir)
        self.crash_cause: str | None = None
        self.session_limit = 4
        self.fixed_shape: tuple[int, int] | None = None
        self.programs: frozenset[str] = frozenset()
        self._measured_gpu_ms: float | None = None
        self._spot_regate_armed: bool = False
        self._active_verdict_target: tuple[str, str] | None = None

    def export_state(self) -> dict:
        return {
            "sessions": self.sessions,
            "execution_verified": self.execution_verified,
            "fixed_shape": self.fixed_shape,
            "session_limit": self.session_limit,
            "measured_gpu_ms": self._measured_gpu_ms,
            "spot_regate_armed": self._spot_regate_armed,
            "int8_graph": self.int8_graph,
        }

    def restore_state(self, saved: dict) -> None:
        self.sessions = saved["sessions"]
        self.execution_verified = bool(saved["execution_verified"])
        self.fixed_shape = saved["fixed_shape"]
        self.session_limit = int(saved["session_limit"])
        self._measured_gpu_ms = saved.get("measured_gpu_ms")
        self._spot_regate_armed = bool(saved.get("spot_regate_armed", False))
        self.int8_graph = bool(saved.get("int8_graph", False))

    def _check_cancelled(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise InterruptedError("Cancelled")

    def _status(self, message: str | None) -> None:
        if message:
            logger.info(message)
        if self.status_callback is not None and message is not None:
            try:
                self.status_callback(message)
            except Exception:  # noqa: BLE001
                logger.debug("ONNX status callback failed", exc_info=True)

    @property
    def _gated(self) -> bool:
        return self.provider != "CPUExecutionProvider"

    def _label(self) -> str:
        return self.route.label or self.provider

    def _crash_key(self) -> str:
        return "|".join((self.route.identity, self.route.device, self.provider, _package_version()))

    def _prepare(
        self,
        what: str,
        work,
        on_late=None,
        on_timeout=None,
        *,
        allow_cpu_fallback: bool = True,
    ):
        try:
            return bounded_preparation(
                f"{what} for {self._label()}",
                ONNX_PREPARE_SECONDS,
                work,
                fallback=(
                    "continues on the CPU"
                    if self.automatic_device and allow_cpu_fallback
                    else "the job stops"
                ),
                slot=ONNX_SLOT,
                cancel_event=self.cancel_event,
                status=self._status,
                on_late=on_late,
            )
        except PreparationTimeout as error:
            if not error.busy:
                self.crash_cause = "compile-timeout"
                if on_timeout is not None:
                    on_timeout()
            if self.automatic_device and allow_cpu_fallback:
                reason = (
                    f"{self._label()} is still preparing an earlier model"
                    if error.busy
                    else f"{self._label()} did not finish preparing it within five minutes"
                )
                raise _CpuFallback(
                    f"{self.architecture} runs on the CPU because {reason}.",
                    busy=error.busy,
                ) from error
            reason = (
                "is still preparing an earlier model"
                if error.busy
                else f"did not finish preparing {self.architecture} within "
                f"{ONNX_PREPARE_SECONDS / 60:.0f} minutes"
            )
            raise GpuRouteRejected(
                f"{self._label()} {reason}, so the job stopped. Select device='cpu' for this "
                "model, or restart the process to try again."
            ) from error

    def _watch(self):
        return (
            self.crashes.watch(
                self._crash_key(),
                device_id=self.route.device or None,
                device_name=self._label(),
                driver=self.route.identity or None,
                app_version=_package_version(),
            )
            if self._gated
            else nullcontext()
        )

    def _verdict_key(self, graph_hash: str, config: str) -> str:
        import onnxruntime as ort

        return "|".join(
            (
                graph_hash,
                self.provider,
                config,
                self.route.identity,
                f"ort{ort.__version__}",
                f"localsr-npu{_package_version()}",
            )
        )

    def _export_raw(self, image: torch.Tensor) -> bytes:
        import onnx

        source = _RawImage(self._descriptor)
        dynamo_pref = os.environ.get("LOCALSR_ONNX_DYNAMO", "auto").strip().lower()
        with torch.inference_mode(False), torch.no_grad():
            sample = image.detach().clone()
            buffer = io.BytesIO()
            if dynamo_pref == "1":
                torch.onnx.export(
                    source,
                    (sample,),
                    buffer,
                    input_names=["image"],
                    output_names=["restored"],
                    opset_version=18,
                    dynamo=True,
                    external_data=False,
                )
            else:
                try:
                    torch.onnx.export(
                        source,
                        (sample,),
                        buffer,
                        input_names=["image"],
                        output_names=["restored"],
                        opset_version=20,
                        dynamo=False,
                        external_data=False,
                    )
                except (AttributeError, NotImplementedError, TypeError):
                    if dynamo_pref == "0":
                        raise
                    buffer = io.BytesIO()
                    torch.onnx.export(
                        source,
                        (sample,),
                        buffer,
                        input_names=["image"],
                        output_names=["restored"],
                        opset_version=18,
                        dynamo=True,
                        external_data=False,
                    )
        graph = buffer.getvalue()
        onnx.checker.check_model(graph)
        return graph

    def _export(self, image: torch.Tensor) -> bytes:
        return self._npu_int8(self._export_raw(image))

    def _npu_int8(self, graph: bytes) -> bytes:
        """Apply W8A8 INT8 quantization on an Intel NPU when enabled and scales match.
        If an earlier check rejected the INT8 graph, fall back to the FP16 graph."""
        self.int8_graph = False
        if not _npu_int8.enabled(self.int8_setting):
            return graph
        quantized, applied = _npu_int8.maybe_quantize(
            graph,
            self._descriptor.model,
            self.architecture,
            self.route.kind,
            setting=self.int8_setting,
        )
        if not applied:
            return graph
        verdict = self.verdicts.get(
            self._verdict_key(hashlib.sha256(quantized).hexdigest()[:24], NPU_ROUTE_CONFIGS[0][0])
        )
        if verdict is not None and not verdict.get("accepted"):
            logger.info("The INT8 graph failed the NPU check before; using the FP16 graph")
            return graph
        logger.info("Using the INT8 (W8A8) graph on %s", self._label())
        self.int8_graph = True
        return quantized

    def _create(self, graph: bytes, config: tuple, graph_hash: str = ""):
        import onnxruntime as ort

        _name, provider_options, optimization = config
        self._check_cancelled()
        ort.disable_telemetry_events()

        profiled = _uses_profile(self.route)
        trace = (
            tempfile.TemporaryDirectory(prefix="localsr-onnx-profile-", ignore_cleanup_errors=True)
            if profiled
            else None
        )

        def build_options():
            opts = _session_options(self.architecture, optimization)
            if trace is not None:
                opts.enable_profiling = True
                opts.profile_file_prefix = str(Path(trace.name) / "execution")
            return opts

        session = None
        try:
            resolved_provider_opts = _provider_options(
                self.route,
                provider_options,
                self.programs,
                cache_dir=self.cache_dir,
            )
            session = _open_ep_session(
                ort, graph, build_options(), self.route, resolved_provider_opts
            )
            session.disable_fallback()
            if self.route.kind == "NPU":
                _trim_npu_cache(_npu_cache_directory(self.cache_dir), keep=self.programs)
            if self.provider not in session.get_providers():
                raise RuntimeError(f"{self.provider} failed to initialize; select CPU explicitly.")
        except BaseException:
            self._release_session({"session": session, "trace": trace})
            raise
        return session, trace

    def _candidates(self, graph_hash: str) -> list[tuple]:
        configs = []
        if _npu_compiler_missing_from_route(self.route):
            self.crash_cause = "npu-compiler-missing"
            return []
        if self._gated:
            self.crash_cause = self.crashes.crashed(self._crash_key()) or self._preflight()
            if self.crash_cause:
                return []
        if self._compile_key(graph_hash) in _gpu_guard.COMPILE_TIMEOUTS:
            self.crash_cause = "compile-timeout"
            return []
        for config in _route_configs(self.route):
            verdict = (
                self.verdicts.get(self._verdict_key(graph_hash, config[0])) if self._gated else None
            )
            if verdict is not None and not verdict.get("accepted"):
                continue
            if (
                verdict is not None
                and self._measured_gpu_ms is None
                and isinstance(verdict.get("gpu_ms"), (int, float))
            ):
                self._measured_gpu_ms = float(verdict["gpu_ms"])
            configs.append((config, verdict is None and self._gated))
        return configs

    def _preflight(self) -> str | None:
        key = self._crash_key()
        if key in _gpu_guard._PREFLIGHT_TIMEOUTS:
            return "timeout"
        if (
            self.route.kind == "NPU"
            or not self.route.device
            or os.environ.get(_gpu_guard.CHILD_ENV)
            or key in _gpu_guard._PREFLIGHT_TRIED
            or (self.route.persist and key in self.preflight_passed)
        ):
            return None
        self._status(
            f"Testing {self._label()} in a separate process before its first use (once per "
            "graphics driver)."
        )
        at_limit = "continues on the CPU" if self.automatic_device else "the job stops"
        try:
            outcome = _gpu_guard.run(
                self.route.device,
                self.cancel_event,
                lambda elapsed, left: self._status(
                    f"Testing {self._label()} in a separate process before its first use (once per "
                    f"graphics driver). {elapsed} s so far; {at_limit} in {left} s if the test is "
                    "not finished."
                ),
            )
        finally:
            self._status("")
        _gpu_guard._PREFLIGHT_TRIED.add(key)
        if outcome == "timeout":
            _gpu_guard._PREFLIGHT_TIMEOUTS.add(key)
            return "timeout"
        if outcome == "crashed":
            self.crashes.mark(
                key,
                "preflight",
                device_id=self.route.device or None,
                device_name=self._label(),
                driver=self.route.identity or None,
                app_version=_package_version(),
            )
            return "preflight"
        if outcome == "passed" and self.route.persist:
            self.preflight_passed.add(key)
        return None

    def _compile_key(self, graph_hash: str) -> str:
        return f"{self._crash_key()}|{graph_hash}"

    def _compile_in_child(self, state: dict) -> None:
        key = self._compile_key(state["hash"])
        cache = _npu_cache_directory(self.cache_dir)
        self.programs = _PROGRAMS.get(key, frozenset())
        if (
            self.route.kind != "NPU"
            or not self.route.device
            or os.environ.get(_gpu_guard.CHILD_ENV)
            or (self.programs and all((cache / name).is_file() for name in self.programs))
        ):
            return
        before = _cache_files(cache)
        stop = threading.Event()
        try:
            outcome = self._prepare(
                "Compiling the model",
                lambda: _gpu_guard.compile_npu(
                    self.route.device,
                    state["graph"],
                    self.architecture,
                    stop,
                    cache_dir=self.cache_dir,
                ),
                on_timeout=lambda: _gpu_guard.COMPILE_TIMEOUTS.add(key),
            )
        finally:
            stop.set()
            for _ in range(40):
                if not busy_slot(ONNX_SLOT):
                    break
                time.sleep(0.05)
        if outcome == "compiler-missing":
            self.crash_cause = "npu-compiler-missing"
            raise self._rejected()
        if outcome == "crashed":
            self.crashes.mark(
                self._crash_key(),
                "preflight",
                device_id=self.route.device or None,
                device_name=self._label(),
                driver=self.route.identity or None,
                app_version=_package_version(),
            )
            self.crash_cause = "preflight"
            raise self._rejected()
        if outcome == "done":
            after = _cache_files(cache)
            _PROGRAMS[key] = self.programs = (after - before) or after

    def _rejected(self, *, allow_cpu_fallback: bool = True) -> GpuRouteRejected:
        mismatch = not self.crash_cause
        if allow_cpu_fallback and (self.automatic_device or (mismatch and self.cpu_on_mismatch)):
            label = self._label()
            reason = {
                None: f"{label} gives different results",
                "preflight": f"a test run on {label} crashed",
                "timeout": f"{label} did not finish a test run within five minutes",
                "tile-timeout": f"{label} stopped responding during inference earlier",
                "compile-timeout": f"{label} did not finish preparing it earlier",
                "npu-compiler-missing": f"the compiler for {label} is not installed",
            }.get(self.crash_cause or None, f"a previous run crashed on {label}")
            return _CpuFallback(
                f"{self.architecture} runs on the CPU because {reason}.", mismatch=mismatch
            )
        if self.crash_cause == "npu-compiler-missing":
            return GpuRouteRejected(
                f"{self._label()} cannot compile models because its compiler is not installed. "
                "Select device='cpu'."
            )
        if self.crash_cause == "compile-timeout":
            return GpuRouteRejected(
                f"{self._label()} did not finish preparing {self.architecture} earlier, so the "
                "job stopped. Select device='cpu' for this model."
            )
        if self.crash_cause == "tile-timeout":
            return GpuRouteRejected(
                f"{self._label()} stopped responding during inference earlier, so localsr-npu "
                "does not use that device. Select device='cpu'."
            )
        if self.crash_cause == "timeout":
            return GpuRouteRejected(
                f"{self._label()} did not finish a test run within five minutes. "
                "Select device='cpu', or restart the process to try again."
            )
        if self.crash_cause:
            happened = (
                f"A test run on {self._label()} crashed"
                if self.crash_cause == "preflight"
                else f"An earlier run crashed on {self._label()}"
            )
            return GpuRouteRejected(
                f"{happened}, so localsr-npu does not use that device. Select device='cpu'."
            )
        return GpuRouteRejected(
            f"{self.architecture} gives different results on {self._label()} than on the CPU. "
            "Select device='cpu' for this model."
        )

    def _evict_oldest_session(self) -> None:
        if self.sessions:
            _old_key, old_state = self.sessions.popitem(last=False)
            self._release_session(old_state)

    def _clear_all_sessions(self) -> None:
        for state in list(self.sessions.values()):
            self._release_session(state)
        self.sessions.clear()

    def _session(self, image: torch.Tensor) -> dict:
        key = tuple(image.shape)
        cached = self.sessions.pop(key, None)
        if cached is not None:
            self.sessions[key] = cached
            return cached
        self._check_cancelled()
        if len(self.sessions) >= self.session_limit:
            self._evict_oldest_session()
        export_key = self._compile_key(
            f"export|{self.architecture}|{self.scale}|{self.output_channels}|{key}"
        )
        if self._gated and export_key in _gpu_guard.COMPILE_TIMEOUTS:
            self.crash_cause = "compile-timeout"
            raise self._rejected()
        raw_graph = self._prepare(
            "Converting the model",
            lambda: self._export_raw(image),
            on_timeout=(
                (lambda: _gpu_guard.COMPILE_TIMEOUTS.add(export_key)) if self._gated else None
            ),
        )
        graph = self._npu_int8(raw_graph)
        fp16_fallback = raw_graph if self.int8_graph else None
        if len(graph) > _LARGE_GRAPH_BYTES:
            self.session_limit = 2
            while len(self.sessions) >= self.session_limit:
                self._evict_oldest_session()
        graph_hash = hashlib.sha256(graph).hexdigest()[:24]
        candidates = self._candidates(graph_hash)
        if not candidates and fp16_fallback is not None:
            self.int8_graph = False
            graph, fp16_fallback = fp16_fallback, None
            graph_hash = hashlib.sha256(graph).hexdigest()[:24]
            candidates = self._candidates(graph_hash)
        if not candidates:
            raise self._rejected()
        state: dict = {
            "graph": graph,
            "hash": graph_hash,
            "candidates": candidates,
        }
        if fp16_fallback is not None:
            state["fp16_fallback_graph"] = fp16_fallback
        self._open_next(state)
        return state

    def _open_next(self, state: dict) -> None:
        self._release_session(state)
        gc.collect()
        while True:
            if not state["candidates"]:
                fp16_graph = state.pop("fp16_fallback_graph", None)
                if fp16_graph is not None:
                    self.int8_graph = False
                    fp16_hash = hashlib.sha256(fp16_graph).hexdigest()[:24]
                    fp16_candidates = self._candidates(fp16_hash)
                    if fp16_candidates:
                        logger.info(
                            "The INT8 graph was rejected on %s; retrying with the FP16 NPU graph",
                            self._label(),
                        )
                        state["graph"] = fp16_graph
                        state["hash"] = fp16_hash
                        state["candidates"] = fp16_candidates
                        state.pop("pattern", None)
                        continue
                break
            config, pending = state["candidates"].pop(0)
            verdict = (
                self.verdicts.get(self._verdict_key(state["hash"], config[0]))
                if not pending and self._gated
                else None
            )
            timing = (verdict.get("gpu_ms"), verdict.get("cpu_ms")) if verdict else (None, None)
            slower = verdict.get("slower_than_cpu") if verdict else None
            self._check_speed(*timing, slower=slower)
            if pending:
                self._status(
                    f"Checking that {self._label()} gives the same result as the CPU "
                    "(once per model and tile size)."
                )
            self._compile_in_child(state)
            try:
                with self._watch():
                    session, trace = self._prepare(
                        "Preparing the model",
                        lambda config=config: self._create(state["graph"], config, state["hash"]),
                        self._discard_late_session,
                        on_timeout=(
                            (
                                lambda graph_hash=state["hash"]: _gpu_guard.COMPILE_TIMEOUTS.add(
                                    self._compile_key(graph_hash)
                                )
                            )
                            if self._gated
                            else None
                        ),
                    )
            except (InterruptedError, GpuRouteRejected, GpuDeviceLost):
                raise
            except Exception as error:
                if _is_device_lost(error) or _is_memory_error(error):
                    raise
                if self.route.kind == "NPU" and _is_npu_compiler_missing_error(error):
                    self.crash_cause = "npu-compiler-missing"
                    raise self._rejected() from error
                self._check_cancelled()
                logger.warning("ONNX %s %s failed to open: %s", self.provider, config[0], error)
                self._reject(state, config[0], f"session: {error}")
                continue
            state.update(
                session=session,
                trace=trace,
                first_run=True,
                config=config,
                pending=pending,
                timing=timing,
                slower=slower,
                placement=_placement(session, self.provider),
            )
            return
        raise self._rejected()

    def _discard_late_session(self, kind: str, value) -> None:
        if kind == "ok":
            session, trace = value
            self._release_session({"session": session, "trace": trace})

    @staticmethod
    def _release_session(state: dict) -> None:
        session = state.pop("session", None)
        trace = state.pop("trace", None)
        if trace is None:
            return
        if session is not None:
            try:
                session.end_profiling()
            except Exception:  # noqa: BLE001
                logger.debug("Could not end the ONNX profile", exc_info=True)
        trace.cleanup()

    def _reject(self, state: dict, config: str, reason: str) -> None:
        self.verdicts.put(
            self._verdict_key(state["hash"], config), {"accepted": False, "reason": reason[:500]}
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        try:
            if self.using_cpu_fallback:
                return self._fallback_tile(image)
            return self._execute(image)
        except _CpuFallback as fallback:
            for state in self.sessions.values():
                self._release_session(state)
            self.sessions.clear()
            self.execution_verified = False
            self.cpu_fallback_reason = str(fallback)
            self._cpu_fallback_busy = fallback.busy
            self._cpu_fallback_mismatch = fallback.mismatch
            fallback = fallback.with_traceback(None)
            return self._fallback_tile(image, fallback.reference)
        except Exception as error:
            if isinstance(error, (GpuRouteRejected, GpuDeviceLost)):
                raise
            if _is_device_lost(error):
                self.execution_verified = False
                detail = (str(error).strip().splitlines() or [""])[0][:200]
                raise GpuDeviceLost(
                    f"The graphics driver stopped {self._label()} while it ran {self.architecture} "
                    "(device removed or reset)." + (f" Driver message: {detail}" if detail else "")
                ) from error
            if self.cancel_event is not None and self.cancel_event.is_set():
                raise InterruptedError("Cancelled") from error
            if isinstance(error, InterruptedError):
                raise
            if _is_memory_error(error):
                self._clear_all_sessions()
                self.execution_verified = False
                self.cpu_tiles = 0
                error = error.with_traceback(None)
                gc.collect()
                raise RuntimeError("Out of memory in the ONNX inference engine.") from error
            raise

    def _is_openvino_gpu(self) -> bool:
        return self.provider == "OpenVINOExecutionProvider" and self.route.kind == "GPU"

    def _tile_timeout_seconds(self) -> float | None:
        if not self._is_openvino_gpu():
            return None
        limit = float(OPENVINO_GPU_TILE_TIMEOUT_SECONDS)
        if self._measured_gpu_ms is not None and self._measured_gpu_ms > 0:
            scaled = (self._measured_gpu_ms / 1000.0) * float(OPENVINO_GPU_TILE_TIMEOUT_MULTIPLIER)
            limit = max(limit, scaled)
        return min(limit, float(OPENVINO_GPU_TILE_TIMEOUT_MAX_SECONDS))

    def _record_tile_timeout(self, timeout: float) -> None:
        self.execution_verified = False
        self.crash_cause = "tile-timeout"
        self.crashes.mark(
            self._crash_key(),
            "tile-timeout",
            device_id=self.route.device or None,
            device_name=self._label(),
            driver=self.route.identity or None,
            app_version=_package_version(),
        )
        if self._active_verdict_target is not None:
            graph_hash, config_name = self._active_verdict_target
            self.verdicts.put(
                self._verdict_key(graph_hash, config_name),
                {
                    "accepted": False,
                    "status": "timeout",
                    "reason": f"tile watchdog timed out after {timeout:g} s",
                    "architecture": self.architecture,
                    "device": self._label(),
                    "device_id": self.route.device,
                },
            )
        logger.warning(
            "OpenVINO GPU tile watchdog expired for %s on %s after %.2f s",
            self.architecture,
            self._label(),
            timeout,
        )

    def _run_with_watchdog(
        self, session, image: torch.Tensor, options, timeout: float
    ) -> np.ndarray:
        self._check_cancelled()
        feed = {"image": image.detach().contiguous().numpy()}
        done = threading.Event()
        result: list[tuple[str, object]] = []

        def execute() -> None:
            try:
                output = session.run(["restored"], feed, options)[0]
                result.append(("ok", output))
            except BaseException as error:  # noqa: BLE001
                result.append(("error", error))
            finally:
                done.set()

        thread = threading.Thread(target=execute, name="localsr-npu-onnx-tile", daemon=True)
        deadline = time.monotonic() + timeout
        with self._watch():
            thread.start()
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    options.terminate = True
                    self._record_tile_timeout(timeout)
                    timeout_text = f"{timeout:.0f}" if timeout >= 1.0 else f"{timeout:g}"
                    raise GpuTileTimeout(
                        f"{self._label()} did not finish a {self.architecture} tile within "
                        f"{timeout_text} s (driver hung or timed out).",
                        timeout_seconds=timeout,
                        device=self.route.device,
                        architecture=self.architecture,
                    )
                if done.wait(min(0.05, remaining)):
                    break
                if self.cancel_event is not None and self.cancel_event.is_set():
                    options.terminate = True
                    raise InterruptedError("Cancelled")
        self._check_cancelled()
        kind, value = result[0]
        if kind == "error":
            raise value  # type: ignore[misc]
        return value  # type: ignore[return-value]

    def _run(self, session, image: torch.Tensor) -> np.ndarray:
        import onnxruntime as ort

        options = ort.RunOptions()
        timeout = self._tile_timeout_seconds()
        if timeout is not None:
            return self._run_with_watchdog(session, image, options, timeout)
        completed = threading.Event()
        cancel_event = self.cancel_event

        def watch_cancellation() -> None:
            while not completed.wait(0.1):
                if cancel_event is not None and cancel_event.is_set():
                    options.terminate = True
                    return

        watcher = None
        if cancel_event is not None:
            watcher = threading.Thread(target=watch_cancellation, daemon=True)
            watcher.start()
        try:
            self._check_cancelled()
            with self._watch():
                output = session.run(
                    ["restored"], {"image": image.detach().contiguous().numpy()}, options
                )[0]
            self._check_cancelled()
            return output
        finally:
            completed.set()
            if watcher is not None:
                watcher.join()

    def _close_profile(self, state: dict) -> set | None:
        trace = state.pop("trace", None)
        if trace is None:
            return None
        try:
            profile_path = Path(state["session"].end_profiling())
            events = json.loads(profile_path.read_text(encoding="utf-8"))
            return {
                event.get("args", {}).get("provider")
                for event in events
                if event.get("args", {}).get("provider")
            }
        except Exception:  # noqa: BLE001
            logger.debug("Could not read the ONNX profile", exc_info=True)
            return None
        finally:
            trace.cleanup()

    def _reference(self, image: torch.Tensor) -> np.ndarray:
        with torch.inference_mode():
            output = self.reference_call(self.reference_model, image)
        return output.detach().to("cpu", torch.float32).numpy()

    @property
    def using_cpu_fallback(self) -> bool:
        return self.cpu_fallback_reason is not None and (
            self.automatic_device or (self._cpu_fallback_mismatch and self.cpu_on_mismatch)
        )

    def _fallback_tile(
        self, image: torch.Tensor, reference: np.ndarray | None = None
    ) -> torch.Tensor:
        self._check_cancelled()
        if image.device.type != "cpu" or image.dtype != torch.float32:
            raise ValueError("ONNX image staging requires CPU FP32 tensors")
        if not self.cpu_fallback_announced:
            self.cpu_fallback_announced = True
            self._status(self.cpu_fallback_reason)
            if self.note_callback is not None and self.cpu_fallback_reason:
                self.note_callback(self.cpu_fallback_reason)
        if reference is None:
            reference = self._reference(image)
        self._check_cancelled()
        self.cpu_tiles += 1
        self.last_tile_used_gpu = False
        return torch.from_numpy(np.ascontiguousarray(reference))

    def _check_speed(
        self, gpu_ms, cpu_ms, reference: np.ndarray | None = None, *, slower: bool | None = None
    ) -> None:
        if (
            self.automatic_device
            and self._gated
            and isinstance(gpu_ms, (int, float))
            and isinstance(cpu_ms, (int, float))
            and (gpu_ms > cpu_ms if slower is None else slower)
        ):
            raise _CpuFallback(
                f"{self.architecture} runs on the CPU because {self._label()} was slower "
                f"({gpu_ms:.0f} ms against {cpu_ms:.0f} ms per tile).",
                reference,
            )

    def _compare(self, state: dict, sample: torch.Tensor, candidate: np.ndarray | None):
        if candidate is None:
            candidate = self._run(state["session"], sample)
        started = time.perf_counter()
        reference = self._reference(sample)
        cpu_ms = (time.perf_counter() - started) * 1000
        self._check_cancelled()
        if not np.isfinite(reference).all() or reference.min() < -4 or reference.max() > 5:
            return None, reference
        if not np.isfinite(candidate).all():
            return (-math.inf, math.inf, cpu_ms), reference
        difference = np.abs(np.clip(candidate, 0, 1) - np.clip(reference, 0, 1))
        return (_psnr(candidate, reference), float(difference.max()), cpu_ms), reference

    def _pattern_check(self, state: dict, shape: tuple[int, ...]):
        config = state["config"][0]
        cached = state.get("pattern")
        if cached is not None and cached[0] == config:
            return cached[1]
        result = None
        for smooth in (False, True):
            result, _ = self._compare(state, _test_pattern(shape, smooth=smooth), None)
            if result is not None:
                break
        state["pattern"] = (config, result)
        return result

    def _on_cpu(self, state: dict, image: torch.Tensor, reference: np.ndarray | None = None):
        if reference is None:
            reference = self._reference(image)
            self._check_cancelled()
        self.cpu_tiles += 1
        if state.get("cpu_only") and not state.get("told_cpu_only"):
            state["told_cpu_only"] = True
            self._status(
                f"localsr-npu cannot check {self._label()} for {self.architecture}: the model's "
                "result on the CPU is unstable on its test images. These tiles run on the CPU."
            )
        elif not state.get("told_undecided"):
            state["told_undecided"] = True
            self._status(
                f"Tiles with too little detail to check {self._label()} run on the CPU until "
                f"a detailed tile shows that it matches the CPU for {self.architecture}."
            )
        return "undecided", reference

    def _judge(self, state: dict, image: torch.Tensor, output: np.ndarray):
        config = state["config"][0]
        pattern = self._pattern_check(state, tuple(image.shape))
        if pattern is None:
            state["cpu_only"] = True
            self._release_session(state)
            state.pop("graph", None)
            state["candidates"] = []
            return self._on_cpu(state, image)
        tile = None
        reference = None
        results = [pattern]
        if pattern[0] >= self.minimum_psnr:
            tile, reference = self._compare(state, image, output)
            if tile is None:
                return self._on_cpu(state, image, reference)
            results.append(tile)
        psnr = min(result[0] for result in results)
        accepted = psnr >= self.minimum_psnr
        if self.provider == "CUDAExecutionProvider":
            accepted = accepted and all(result[1] <= CUDA_MAX_ERROR for result in results)
        cpu_ms = (tile or pattern)[2]
        gpu_ms = None
        if accepted:
            started = time.perf_counter()
            self._run(state["session"], image)
            gpu_ms = (time.perf_counter() - started) * 1000
        self.verdicts.put(
            self._verdict_key(state["hash"], config),
            {
                "accepted": accepted,
                "reason": "matched the CPU" if accepted else "did not match the CPU",
                "psnr": None if not math.isfinite(psnr) else round(psnr, 2),
                "max_error": round(max(result[1] for result in results), 6)
                if all(math.isfinite(result[1]) for result in results)
                else None,
                "checked": ["pattern", "tile"][: len(results)],
                "gpu_ms": None if gpu_ms is None else round(gpu_ms, 1),
                "cpu_ms": round(cpu_ms, 1),
                "slower_than_cpu": gpu_ms is not None and gpu_ms > cpu_ms,
                "shape": list(image.shape),
                "architecture": self.architecture,
                "device": self._label(),
                "device_id": self.route.device,
                "int8": self.int8_graph,
                "placement": state.get("placement"),
            },
        )
        logger.info(
            "ONNX check %s on %s (%s%s): %s, PSNR %.1f dB, %s ms vs CPU %.0f ms",
            self.architecture,
            self._label(),
            config,
            ", int8" if self.int8_graph else "",
            "accepted" if accepted else "rejected",
            psnr,
            gpu_ms,
            cpu_ms,
        )
        if not accepted:
            keep = self.automatic_device or self.cpu_on_mismatch
            return "rejected", reference if tile is not None and keep else None
        state["timing"] = (gpu_ms, cpu_ms)
        state["slower"] = gpu_ms is not None and gpu_ms > cpu_ms
        self._check_speed(gpu_ms, cpu_ms, reference)
        if gpu_ms is not None:
            self._measured_gpu_ms = gpu_ms
        state["pending"] = False
        if self._is_openvino_gpu() and not self._spot_regate_armed:
            self._spot_regate_armed = True
            state["spot_regate_after"] = OPENVINO_GPU_SPOT_REGATE_TILE
            state["spot_regate_seen"] = 0
        self._announce(state, config, gpu_ms, cpu_ms)
        return "accepted", output

    def _spot_regate(self, state: dict, image: torch.Tensor, output: np.ndarray) -> None:
        config = state["config"][0]
        result, _reference = self._compare(state, image, output)
        if result is None:
            return
        state["spot_regate_after"] = 0
        psnr, max_error, cpu_ms = result
        if psnr >= self.minimum_psnr:
            logger.info(
                "ONNX spot re-gate %s on %s (%s): accepted, PSNR %.1f dB (max error %.4f)",
                self.architecture,
                self._label(),
                config,
                psnr,
                max_error,
            )
            return
        self.execution_verified = False
        self.verdicts.put(
            self._verdict_key(state["hash"], config),
            {
                "accepted": False,
                "reason": "failed spot re-gate on a later tile",
                "psnr": None if not math.isfinite(psnr) else round(psnr, 2),
                "max_error": None if not math.isfinite(max_error) else round(max_error, 6),
                "checked": ["spot_regate"],
                "cpu_ms": round(cpu_ms, 1),
                "shape": list(image.shape),
                "architecture": self.architecture,
                "device": self._label(),
                "device_id": self.route.device,
                "placement": state.get("placement"),
            },
        )
        logger.warning(
            "ONNX spot re-gate %s on %s (%s): rejected on later tile, PSNR %.1f dB",
            self.architecture,
            self._label(),
            config,
            psnr,
        )
        self._release_session(state)
        raise self._rejected(allow_cpu_fallback=False)

    def _announce(
        self, state: dict, config: str, gpu_ms: float | None, cpu_ms: float | None
    ) -> None:
        placement = state.get("placement") or {}
        if placement.get("cpu_heavy") or placement.get("cpu_subgraphs", 0) > 2:
            self._status(
                f"Part of {self.architecture} runs on the CPU on {self._label()} "
                f"({placement['cpu_nodes']} of {placement['nodes']} operations), "
                "which costs speed but not accuracy."
            )
        precision_note = " (INT8 W8A8)" if self.int8_graph else ""
        if gpu_ms is not None and cpu_ms is not None and gpu_ms > cpu_ms:
            self._status(
                f"{self.architecture} runs on {self._label()}{precision_note}, but slower than on "
                f"the CPU here ({gpu_ms:.0f} ms against {cpu_ms:.0f} ms per tile)."
            )
        else:
            fallback = "" if config == _route_configs(self.route)[0][0] else f" ({config})"
            self._status(f"{self.architecture} runs on {self._label()}{precision_note}{fallback}.")

    def _attempt(self, state: dict, image: torch.Tensor, expected) -> tuple[str, np.ndarray | None]:
        if state.get("cpu_only"):
            return self._on_cpu(state, image)
        if state["pending"] and float(image.std()) < _DETAILED_TILE_STD:
            return self._on_cpu(state, image)
        first_run = bool(state.get("first_run"))
        previous_target = self._active_verdict_target
        self._active_verdict_target = (state["hash"], state["config"][0])
        try:
            output = self._run(state["session"], image)
            if first_run:
                state.pop("first_run", None)
            providers = self._close_profile(state) if first_run else set()
            if output.shape != expected:
                raise ValueError("ONNX returned an invalid image shape")
            if first_run and providers is None:
                placement = state.get("placement")
                if placement and placement["nodes"] > 0:
                    providers = (
                        {self.provider} if placement["nodes"] > placement["cpu_nodes"] else set()
                    )
                elif self._gated and not state.get("reprofiled"):
                    state["reprofiled"] = True
                    state["candidates"].insert(0, (state["config"], state["pending"]))
                    self._open_next(state)
                    self._status(
                        f"localsr-npu could not tell where {self.architecture} ran on "
                        f"{self._label()}; this tile ran on the CPU, and the next one checks again."
                    )
                    return self._on_cpu(state, image)
                elif self._gated:
                    state["cpu_only"] = state["told_cpu_only"] = True
                    self._release_session(state)
                    state.pop("graph", None)
                    state["candidates"] = []
                    self._status(
                        f"localsr-npu still could not tell where {self.architecture} ran on "
                        f"{self._label()}; these tiles run on the CPU."
                    )
                    return self._on_cpu(state, image)
                else:
                    providers = set()
            if first_run and self.provider not in providers:
                if not self._gated:
                    raise RuntimeError(
                        f"The model did not execute on {self.provider}, or execution was not profiled."
                    )
                self._reject(state, state["config"][0], "no node ran on the accelerator")
                return "rejected", None
            if first_run:
                logger.info(
                    "ONNX %s executed with providers: %s", self.architecture, sorted(providers)
                )
            if state["pending"]:
                return self._judge(state, image, output)
            if not np.isfinite(output).all():
                raise ValueError("ONNX returned an invalid image shape or non-finite pixels")
            spot_after = state.get("spot_regate_after")
            if spot_after:
                seen = int(state.get("spot_regate_seen", 0)) + 1
                state["spot_regate_seen"] = seen
                if seen >= spot_after and float(image.std()) >= _DETAILED_TILE_STD:
                    self._spot_regate(state, image, output)
            if first_run:
                self._announce(state, state["config"][0], *state.get("timing", (None, None)))
            return "accepted", output
        finally:
            self._active_verdict_target = previous_target

    def _execute(self, image: torch.Tensor) -> torch.Tensor:
        self._check_cancelled()
        if image.device.type != "cpu" or image.dtype != torch.float32:
            raise ValueError("ONNX image staging requires CPU FP32 tensors")
        if self.fixed_shape is not None and (
            image.shape[-2] > self.fixed_shape[0] or image.shape[-1] > self.fixed_shape[1]
        ):
            return self._fallback_tile(image)
        key = tuple(image.shape)
        state = self._session(image)
        expected = (
            image.shape[0],
            self.output_channels,
            image.shape[2] * self.scale,
            image.shape[3] * self.scale,
        )
        try:
            self._check_speed(*state.get("timing", (None, None)), slower=state.get("slower"))
            return self._advance(state, key, image, expected)
        except _CpuFallback:
            self._release_session(state)
            raise
        except BaseException:
            if (
                "session" not in state
                and not state.get("cpu_only")
                and self.sessions.get(key) is state
            ):
                del self.sessions[key]
            raise

    def _advance(self, state: dict, key: tuple, image: torch.Tensor, expected) -> torch.Tensor:
        reference = None
        while True:
            failure = None
            fallible = self._gated and (bool(state.get("first_run")) or bool(state.get("pending")))
            try:
                outcome, output = self._attempt(state, image, expected)
            except (InterruptedError, GpuRouteRejected, GpuDeviceLost):
                raise
            except Exception as error:
                if not fallible or _is_device_lost(error) or _is_memory_error(error):
                    raise
                self._check_cancelled()
                failure = f"run: {error}"
                logger.warning(
                    "ONNX %s %s failed on its first tile: %s",
                    self.provider,
                    state["config"][0],
                    error,
                )
            if failure is not None or outcome == "rejected":
                if failure is not None:
                    self._reject(state, state["config"][0], failure)
                elif output is not None:
                    reference = output
                try:
                    self._open_next(state)
                except _CpuFallback as fallback:
                    fallback.reference = reference
                    raise
                continue
            self.sessions[key] = state
            while len(self.sessions) > self.session_limit:
                self._evict_oldest_session()
            if outcome == "accepted":
                self.execution_verified = True
                state.pop("graph", None)
                state.pop("fp16_fallback_graph", None)
                state["candidates"] = []
            self.last_tile_used_gpu = outcome == "accepted" and self._gated
            return torch.from_numpy(np.ascontiguousarray(output))


_HEAVY_OPERATIONS = {"Conv", "ConvTranspose", "MatMul", "Gemm", "Attention", "FusedConv"}


def _placement(session, provider: str) -> dict | None:
    try:
        subgraphs = session.get_provider_graph_assignment_info()
    except (AttributeError, RuntimeError):
        return None
    nodes = cpu_nodes = cpu_subgraphs = 0
    heavy: set[str] = set()
    for subgraph in subgraphs:
        assigned = subgraph.get_nodes()
        nodes += len(assigned)
        if subgraph.ep_name == "CPUExecutionProvider" and provider != "CPUExecutionProvider":
            cpu_nodes += len(assigned)
            cpu_subgraphs += 1
            heavy.update(node.op_type for node in assigned if node.op_type in _HEAVY_OPERATIONS)
    return {
        "nodes": nodes,
        "cpu_nodes": cpu_nodes,
        "cpu_subgraphs": cpu_subgraphs,
        "cpu_heavy": sorted(heavy),
    }


def _test_pattern(shape: tuple[int, ...], smooth: bool = False) -> torch.Tensor:
    _, channels, height, width = shape
    y = torch.linspace(0, 1, height).view(height, 1)
    x = torch.linspace(0, 1, width).view(1, width)
    if smooth:
        soft = torch.sin(2 * math.pi * (x + y)) * torch.cos(2 * math.pi * 2 * x)
        grain = torch.randn(height, width, generator=torch.Generator().manual_seed(20261109))
        planes = [
            (0.5 + (0.22 + 0.03 * channel) * soft + 0.015 * grain).clamp(0, 1)
            for channel in range(channels)
        ]
        return torch.stack(planes).unsqueeze(0).expand(shape[0], -1, -1, -1).contiguous()
    waves = 0.5 + 0.3 * torch.sin(2 * math.pi * (3 * x + 2 * y)) * torch.cos(
        2 * math.pi * 7 * x * y
    )
    checker = (
        (torch.arange(height).view(height, 1) // 6 + torch.arange(width).view(1, width) // 6) % 2
    ).float()
    noise = torch.randn(height, width, generator=torch.Generator().manual_seed(20261108))
    planes = [
        (0.55 * waves + 0.3 * checker * (0.6 + 0.2 * channel) + 0.04 * noise).clamp(0, 1)
        for channel in range(channels)
    ]
    return torch.stack(planes).unsqueeze(0).expand(shape[0], -1, -1, -1).contiguous()


def _is_memory_error(error: BaseException) -> bool:
    if isinstance(error, MemoryError):
        return True
    message = str(error).lower()
    return any(fragment in message for fragment in _MEMORY_FRAGMENTS)


def _is_device_lost(error: BaseException) -> bool:
    message = str(error).lower()
    return any(fragment in message for fragment in _DEVICE_LOST_FRAGMENTS)


def _is_npu_compiler_missing_error(error: BaseException | str) -> bool:
    message = str(error).lower()
    return any(fragment in message for fragment in _NPU_COMPILER_MISSING_FRAGMENTS)


def _npu_compiler_missing_from_route(route: OnnxRoute) -> bool:
    if route.kind != "NPU" or route.provider != "OpenVINOExecutionProvider":
        return False
    metadata = getattr(route.ep_device, "ep_metadata", None)
    if metadata is not None and callable(getattr(metadata, "get", None)):
        try:
            version = metadata.get("NPU_COMPILER_VERSION")
        except Exception:  # noqa: BLE001
            version = None
        if version is not None and str(version).strip() == "0":
            return True
    return "npu-compiler:0" in route.identity.split("|")


class OnnxImageDescriptor:
    def __init__(
        self,
        descriptor,
        *,
        provider: str = "DmlExecutionProvider",
        device_index: int = 0,
        route: OnnxRoute | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        int8: bool | None = None,
        size_min: int = 1,
        size_mult: int = 1,
    ) -> None:
        resolved_route = route or OnnxRoute(provider=provider, device_index=device_index)
        self.descriptor = copy.copy(descriptor)
        self.descriptor._model = _OnnxImage(
            descriptor,
            resolved_route,
            cache_dir=cache_dir,
            int8=int8,
        ).eval()
        self.descriptor._call_fn = lambda model, image: model(image)
        self._size_min = max(1, int(size_min))
        self._size_mult = max(1, int(size_mult))

    def __getattr__(self, name: str):
        return getattr(self.descriptor, name)

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        return self.descriptor(image)

    @property
    def input_device(self) -> torch.device:
        return torch.device("cpu")

    @property
    def window_phase(self) -> int:
        factor = getattr(self.descriptor.model, "shuffle_factor", 1)
        return factor if isinstance(factor, int) and factor > 0 else 1

    @property
    def active_unit(self) -> str | None:
        if self.using_cpu_fallback or not self.model.last_tile_used_gpu:
            return None
        if self.model.route.kind == "NPU":
            return "INTEL_NPU_INT8" if self.model.int8_graph else "INTEL_NPU_FP16"
        return self.model.provider

    def set_cancel_event(self, cancel_event) -> None:
        self.model.cancel_event = cancel_event

    def set_status_callback(self, callback) -> None:
        if callback is not self.model.status_callback:
            self.model.cpu_fallback_announced = False
        self.model.status_callback = callback

    def set_note_callback(self, callback) -> None:
        self.model.note_callback = callback

    def set_automatic_device(self, enabled: bool) -> None:
        if enabled != self.model.automatic_device:
            self.reset_execution_evidence()
            self.model.cpu_fallback_announced = False
        if self.model._cpu_fallback_busy and not busy_slot(ONNX_SLOT):
            self.model.cpu_fallback_reason = None
            self.model.cpu_fallback_announced = False
            self.model._cpu_fallback_busy = False
        self.model.automatic_device = enabled

    def set_cpu_on_mismatch(self, enabled: bool) -> None:
        if enabled != self.model.cpu_on_mismatch:
            self.reset_execution_evidence()
            self.model.cpu_fallback_announced = False
        self.model.cpu_on_mismatch = enabled

    @property
    def using_cpu_fallback(self) -> bool:
        return self.model.using_cpu_fallback

    @property
    def last_tile_used_gpu(self) -> bool:
        return self.model.last_tile_used_gpu

    def prepare_tiles(
        self, tile_size: int, halo: int, frame: tuple[int, int] | None = None
    ) -> None:
        if self.model.route.kind == "NPU":
            side = max(tile_size + 2 * halo, self._size_min, 1)
            side = ((side + self._size_mult - 1) // self._size_mult) * self._size_mult
            self.model.fixed_shape = (side, side)

    @property
    def fixed_input_shape(self) -> tuple[int, int] | None:
        if self.using_cpu_fallback:
            return None
        return self.model.fixed_shape

    @property
    def execution_provider(self) -> str:
        return "CPUExecutionProvider" if self.using_cpu_fallback else self.model.provider

    @property
    def execution_verified(self) -> bool:
        return self.model.execution_verified and not self.model.cpu_tiles

    def reset_execution_evidence(self) -> None:
        self.model.execution_verified = False
        self.model.cpu_tiles = 0

    def close(self) -> None:
        for state in list(self.model.sessions.values()):
            self.model._release_session(state)
        self.model.sessions.clear()


def preflight_child_main(argv: list[str]) -> int:
    """Run a 1-convolution ONNX model on ``argv[0]`` in a child process."""
    if not argv:
        return _gpu_guard.UNTESTED
    if os.name != "nt":
        signal.alarm(int(_gpu_guard.TIMEOUT_SECONDS) + 30)
    try:
        from types import SimpleNamespace

        import spandrel

        route = resolve_onnx_route(argv[0])
        if route is None:
            raise RuntimeError(f"{argv[0]} is not an ONNX Runtime device")
        network = torch.nn.Conv2d(3, 3, 3, padding=1)
        descriptor = spandrel.ImageModelDescriptor(
            network,
            state_dict=network.state_dict(),
            architecture=SimpleNamespace(name="GPU preflight"),
            purpose="Restoration",
            tags=[],
            supports_half=False,
            supports_bfloat16=False,
            scale=1,
            input_channels=3,
            output_channels=3,
            size_requirements=spandrel.SizeRequirements(minimum=8, multiple_of=8),
        )
        converted = OnnxImageDescriptor(descriptor, route=route)
        try:
            with torch.no_grad():
                converted(torch.rand(1, 3, 64, 64, generator=torch.Generator().manual_seed(0)))
        except GpuRouteRejected:
            pass
        finally:
            converted.close()
    except Exception:  # noqa: BLE001
        logger.exception("The GPU preflight could not run")
        return _gpu_guard.UNTESTED
    return 0


def compile_child_main(argv: list[str]) -> int:
    """Compile the ONNX graph at ``argv[1]`` for NPU ``argv[0]`` into the NPU disk cache."""
    if len(argv) < 3:
        return _gpu_guard.UNTESTED
    if os.name != "nt":
        signal.alarm(int(_gpu_guard.TIMEOUT_SECONDS) + 30)
    try:
        route = resolve_onnx_route(argv[0])
        if route is None:
            raise RuntimeError(f"{argv[0]} is not an ONNX Runtime device")
        compile_into_cache(route, Path(argv[1]).read_bytes(), argv[2])
    except Exception:  # noqa: BLE001
        logger.exception("The NPU compile could not run")
        return _gpu_guard.UNTESTED
    return 0
