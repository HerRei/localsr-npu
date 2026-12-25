# Copyright (c) 2026 Hermes Reisner
# SPDX-License-Identifier: AGPL-3.0-only
# Licensed under GNU AGPL v3 only; see LICENSE and LICENSE-EXCEPTIONS.

"""Frames in, frames out: one checkpoint on Apple Neural Engine, Intel NPU or GPU/CPU."""

from __future__ import annotations

import os
import platform
import threading
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import _coreml, _onnx, _openvino
from ._frames import clear_device_cache, process_frame
from ._model import ModelInfo, describe, read_checkpoint
from ._torch_path import clear_torch_caches, optimize_torch_module, resolve_precision

__all__ = ["AcceleratorInfo", "Upscaler", "available", "devices"]


@dataclass(frozen=True)
class AcceleratorInfo:
    """One accelerator or execution backend detected on this machine."""

    id: str
    kind: str
    backend: str
    name: str
    usable: bool = True
    note: str = ""


def available() -> bool:
    """Whether an NPU backend is ready here: Apple Neural Engine / Core ML on macOS, or an
    Intel Core Ultra NPU with its compiler through OpenVINO on Linux/Windows.

    When this is False an :class:`Upscaler` still works on GPU or CPU.
    """
    coreml_ready = _coreml.coreml_available() and not _coreml._coreml_disabled()
    return bool(coreml_ready or _openvino.intel_npu_available())


def devices() -> list[AcceleratorInfo]:
    """List detected NPUs, GPUs and the CPU fallback in automatic selection order."""
    found: list[AcceleratorInfo] = []
    if _coreml.coreml_available():
        disabled = _coreml._coreml_disabled()
        has_ne = _coreml.neural_engine_present()
        note = (
            "Disabled by LOCALSR_DISABLE_COREML"
            if disabled
            else ("" if has_ne else "Neural Engine not exposed (VM); Core ML uses Apple GPU/CPU")
        )
        found.append(
            AcceleratorInfo(
                id="npu",
                kind="npu" if has_ne else "gpu",
                backend="coreml",
                name="Apple Neural Engine (Core ML)" if has_ne else "Apple Core ML",
                usable=not disabled,
                note=note,
            )
        )
    for dev in _openvino.npu_devices():
        compiler_ok = _openvino.npu_compiler_present(dev)
        found.append(
            AcceleratorInfo(
                id=f"openvino-npu:{dev['key']}",
                kind="npu",
                backend="openvino",
                name=str(dev.get("name") or "Intel NPU"),
                usable=compiler_ok,
                note="" if compiler_ok else "Intel NPU compiler is not installed",
            )
        )
    if torch.backends.mps.is_available():
        found.append(
            AcceleratorInfo(
                id="mps",
                kind="gpu",
                backend="mps",
                name=f"Apple GPU ({platform.machine()})",
                usable=True,
            )
        )
    if torch.cuda.is_available():
        try:
            count = int(torch.cuda.device_count())
        except RuntimeError:
            count = 0
        is_rocm = bool(getattr(torch.version, "hip", None))
        for idx in range(count):
            try:
                gpu_name = str(torch.cuda.get_device_name(idx))
            except RuntimeError:
                gpu_name = f"CUDA:{idx}"
            found.append(
                AcceleratorInfo(
                    id=f"cuda:{idx}",
                    kind="gpu",
                    backend="rocm" if is_rocm else "cuda",
                    name=gpu_name,
                    usable=True,
                )
            )
    if _onnx.directml_available():
        from ._windows_adapters import directml_adapters

        try:
            adapters = directml_adapters()
        except (OSError, RuntimeError):
            adapters = []
        if adapters:
            for adapter in adapters:
                found.append(
                    AcceleratorInfo(
                        id=f"directml:{adapter['index']}",
                        kind="gpu",
                        backend="directml",
                        name=f"{adapter['name']} (DirectML)",
                        usable=True,
                    )
                )
        else:
            found.append(
                AcceleratorInfo(
                    id="directml:0",
                    kind="gpu",
                    backend="directml",
                    name="DirectML GPU",
                    usable=True,
                )
            )
    for dev in _openvino.gpu_devices():
        found.append(
            AcceleratorInfo(
                id=f"openvino-gpu:{dev['key']}",
                kind="gpu",
                backend="openvino",
                name=f"{dev.get('name') or 'Intel GPU'} (OpenVINO)",
                usable=True,
            )
        )
    found.append(
        AcceleratorInfo(
            id="cpu",
            kind="cpu",
            backend="cpu",
            name=f"CPU ({platform.processor() or platform.machine() or 'host'})",
            usable=True,
        )
    )
    return found


def _resolve_route(
    requested: str,
    *,
    neural_engine: bool,
    architecture: str,
) -> tuple[torch.device, _onnx.OnnxRoute | None, bool, bool]:
    """Return ``(torch_device, onnx_route, try_coreml, automatic_device)``."""
    spec = requested.strip()
    lower = spec.lower()

    if lower == "npu":
        if not neural_engine:
            raise ValueError("device='npu' conflicts with neural_engine=False.")
        if _coreml.coreml_available() and not _coreml._coreml_disabled():
            fallback_dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
            return fallback_dev, None, True, False
        if _openvino.intel_npu_available():
            if architecture not in _onnx.NPU_ARCHITECTURES:
                raise RuntimeError(
                    f"{architecture} is not supported on Intel NPU "
                    f"(supported: {', '.join(sorted(_onnx.NPU_ARCHITECTURES))})."
                )
            route = _onnx.resolve_onnx_route("openvino-npu")
            return torch.device("cpu"), route, False, False
        raise RuntimeError(
            "No NPU backend is available on this machine (needs Apple silicon with "
            "coremltools, or an Intel Core Ultra NPU with localsr-npu[openvino])."
        )

    if lower == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps"), None, bool(neural_engine), True
        if neural_engine and _coreml.coreml_available() and not _coreml._coreml_disabled():
            return torch.device("cpu"), None, True, True
        if (
            neural_engine
            and architecture in _onnx.NPU_ARCHITECTURES
            and _openvino.intel_npu_available()
        ):
            route = _onnx.resolve_onnx_route("openvino-npu")
            return torch.device("cpu"), route, False, True
        if torch.cuda.is_available():
            return torch.device("cuda"), None, False, True
        if _onnx.directml_available():
            route = _onnx.resolve_onnx_route("directml:0")
            return torch.device("cpu"), route, False, True
        if _openvino.gpu_devices():
            route = _onnx.resolve_onnx_route("openvino-gpu")
            return torch.device("cpu"), route, False, True
        return torch.device("cpu"), None, False, True

    onnx_route = _onnx.resolve_onnx_route(spec)
    if onnx_route is not None:
        if onnx_route.kind == "NPU" and architecture not in _onnx.NPU_ARCHITECTURES:
            raise RuntimeError(
                f"{architecture} is not supported on {onnx_route.label} "
                f"(supported: {', '.join(sorted(_onnx.NPU_ARCHITECTURES))})."
            )
        return torch.device("cpu"), onnx_route, False, False

    resolved = torch.device(spec)
    if resolved.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("device='mps' needs a Mac with Apple silicon (no MPS device here).")
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' requested, but CUDA/ROCm is not available in PyTorch.")
    return resolved, None, bool(neural_engine and resolved.type == "mps"), False


def _rgb_to_tensor(rgb: np.ndarray) -> torch.Tensor:
    """An H x W x 3 uint8 RGB array as a (3, H, W) float32 tensor in [0, 1]."""
    array = rgb.astype(np.float32)
    array /= np.float32(255.0)
    return torch.from_numpy(array).permute(2, 0, 1)


class Upscaler:
    """Upscale 8-bit RGB frames with one checkpoint on Apple Neural Engine, Intel NPU or GPU/CPU.

    On a Mac with Apple silicon, supported checkpoints (SPAN, PULSE, ESRGAN, RealESRGAN
    Compact, FBCNN, RealPLKSR via exact 9x9 kernel split, and the 1x Faces NAFNet model)
    are converted once into a Core ML program and gated on a detailed tile against PyTorch
    (>= 45 dB PSNR, and not clearly slower). On Linux and Windows with an Intel Core Ultra
    NPU and ``localsr-npu[openvino]``, supported checkpoints (SPAN, PULSE including W8A8
    INT8 graphs for LocalSR Photo S & M, ESRGAN, FBCNN, NAFNet) compile once through ONNX
    Runtime's OpenVINO plugin under the same accuracy and speed gate. Windows DirectML GPUs
    and Intel OpenVINO GPUs use the FP32 ONNX gate (>= 50 dB PSNR), and everything else
    runs on tuned PyTorch (MPS, CUDA/ROCm or CPU).

    Args:
        model_path: A ``.safetensors``, ``.pth`` or ``.ckpt`` checkpoint that Spandrel (or
            the PULSE loader) recognises, with 3 channels in and out. ``.pth`` and ``.ckpt``
            files are read with ``torch.load(weights_only=True)``.
        neural_engine: False skips NPU routes (Core ML on macOS, Intel NPU in ``"auto"``)
            and runs GPU/CPU only.
        precision: ``"auto"``, ``"fp16"`` or ``"fp32"`` for the PyTorch path.
        tile_size: Core of each tile in input pixels (capped to 128 on integrated OpenVINO GPUs).
        halo: Context around each tile in input pixels. Defaults to 0 for the Live x2 PULSE
            video checkpoint and 16 for all other checkpoints.
        device: ``"auto"``, ``"npu"``, ``"openvino-npu[:<uuid>]"``, ``"openvino-gpu[:<uuid>]"``,
            ``"directml[:<index>]"``, ``"mps"``, ``"cuda[:<index>]"`` or ``"cpu"``.
        int8: Opt-in W8A8 INT8 PULSE graphs on Intel NPUs (``True`` enables, ``False``
            disables, ``None`` follows ``LOCALSR_NPU_INT8=1``). If an INT8 graph fails
            the 45 dB first-tile gate on an out-of-distribution input, execution falls
            back to the FP16 NPU graph before CPU.
        background_compile: On macOS Core ML, render the first uncached frame on PyTorch
            while converting the Core ML program in a background child process.
        expected_frames: Optional total frame count for video jobs (unlocks whole-frame
            PULSE on Live x2 clips >= 1 frame or Photo S clips >= 100 frames, and scoped
            RealESRGAN Compact Core ML routing on clips >= 60 frames).
        cache_dir: Folder for compiled programs and gate verdicts.
        on_status: Called with each status sentence of the active NPU/ONNX route.
    """

    DEFAULT_PRECISION = "auto"
    DEFAULT_TILE_SIZE = 256
    DEFAULT_HALO = 16

    def __init__(
        self,
        model_path: str | os.PathLike[str],
        *,
        neural_engine: bool = True,
        precision: str = DEFAULT_PRECISION,
        tile_size: int = DEFAULT_TILE_SIZE,
        halo: int | None = None,
        device: str = "auto",
        int8: bool | None = None,
        background_compile: bool = False,
        expected_frames: int | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"No checkpoint at {path}")
        if precision not in {"auto", "fp16", "fp32"}:
            raise ValueError(f"precision must be 'auto', 'fp16' or 'fp32', not {precision!r}")
        if int(tile_size) < 1:
            raise ValueError("tile_size must be at least 1.")
        if halo is not None and int(halo) < 0:
            raise ValueError("halo must not be negative.")
        _npu_int8_check = _onnx._npu_int8.enabled(int8)
        del _npu_int8_check

        self._path = path.resolve()
        identity = _coreml.checkpoint_identity(self._path)
        resolved_halo = (
            (0 if identity == _coreml.LIVE_X2_SHA256 else self.DEFAULT_HALO)
            if halo is None
            else int(halo)
        )
        self._halo = resolved_halo
        self._background_compile = bool(background_compile)
        self._expected_frames = expected_frames
        self._in_stream = False
        self._cancel = threading.Event()
        self._lock = threading.Lock()
        self._notes: list[str] = []

        descriptor = read_checkpoint(self._path)
        self._info = describe(descriptor, self._path.name)
        if self._info.in_channels != 3 or self._info.out_channels != 3:
            raise ValueError("localsr-npu takes RGB checkpoints (3 channels in and out).")
        architecture = self._info.architecture

        self._device, onnx_route, try_coreml, automatic_device = _resolve_route(
            device,
            neural_engine=neural_engine,
            architecture=architecture,
        )
        resolved_tile_size = int(tile_size)
        if onnx_route is not None:
            resolved_tile_size = _onnx.cap_tile_size_for_route(resolved_tile_size, onnx_route)
        self._tile_size = resolved_tile_size
        self._tile_size_state = [self._tile_size]
        self._onnx_route = onnx_route

        units: tuple[str, ...] = ()
        scoped_compact_auto = False
        if onnx_route is None and try_coreml:
            units = _coreml.coreml_units_for(
                architecture,
                identity=identity,
                scale=self._info.scale,
                model=descriptor.model,
            )
            if not units and _coreml.compact_sustained_auto_load_eligible(
                architecture, self._info.scale
            ):
                units = (_coreml.NEURAL_ENGINE,)
                scoped_compact_auto = True
            if str(device).strip().lower() == "npu" and not units:
                raise RuntimeError(f"{architecture} is not supported on the Core ML Neural Engine.")

        self._precision = resolve_precision(
            precision,
            self._device.type,
            architecture,
            self._info.half_supported,
            coreml_active=bool(units) or onnx_route is not None,
        )
        descriptor = descriptor.to(device=self._device, dtype=self._precision)
        descriptor.eval()
        self._torch_route = not units and onnx_route is None
        if onnx_route is not None:
            onnx_model = _onnx.OnnxImageDescriptor(
                descriptor,
                route=onnx_route,
                cache_dir=cache_dir,
                int8=int8,
                size_min=self._info.size_requirements_min,
                size_mult=self._info.size_requirements_mult,
            )
            onnx_model.set_automatic_device(automatic_device)
            onnx_model.set_cpu_on_mismatch(True)
            onnx_model.set_status_callback(on_status)
            onnx_model.set_note_callback(self._add_note)
            model: object = onnx_model
        elif units:
            coreml_model = _coreml.CoreMLImageDescriptor(
                descriptor,
                units=units,
                identity=identity,
                cache_dir=cache_dir,
                scoped_compact_auto=scoped_compact_auto,
            )
            coreml_model.set_fallback_fast_dtype(
                resolve_precision(
                    precision, self._device.type, architecture, self._info.half_supported
                )
            )
            coreml_model.set_status_callback(on_status)
            coreml_model.set_note_callback(self._add_note)
            model = coreml_model
        else:
            optimize_torch_module(descriptor.model, architecture)
            model = descriptor
        self._model: object | None = model

    # Facts about the loaded model ------------------------------------------------------

    @property
    def info(self) -> ModelInfo:
        """Architecture, scale, channels and size requirements of the checkpoint."""
        return self._info

    @property
    def scale(self) -> int:
        """Output size divided by input size (1 for restoration models)."""
        return self._info.scale

    @property
    def architecture(self) -> str:
        """Spandrel's name for the network, such as ``"SPAN"`` or ``"PULSE"``."""
        return self._info.architecture

    @property
    def device(self) -> torch.device:
        """Where PyTorch runs (reference/fallback on Core ML and ONNX routes)."""
        return self._device

    @property
    def precision(self) -> torch.dtype:
        """The PyTorch precision of the loaded weights (the gate's reference on NPU/ONNX)."""
        return self._precision

    @property
    def backend(self) -> str:
        """Active route name: ``"mps+coreml"``, ``"openvino-npu"``, ``"openvino-gpu"``,
        ``"directml"``, ``"mps"``, ``"cuda"`` or ``"cpu"``."""
        model = self._require_model()
        if self._onnx_route is not None:
            if getattr(model, "using_cpu_fallback", False):
                return "cpu"
            if self._onnx_route.provider == "OpenVINOExecutionProvider":
                return "openvino-npu" if self._onnx_route.kind == "NPU" else "openvino-gpu"
            if self._onnx_route.provider == "DmlExecutionProvider":
                return "directml"
            return self._onnx_route.provider
        return f"{self._device.type}+coreml" if not self._torch_route else self._device.type

    @property
    def compute_unit(self) -> str | None:
        """Accelerator unit that ran the last frame (``"CPU_AND_NE"``, ``"CPU_AND_GPU"``,
        ``"INTEL_NPU_INT8"``, ``"INTEL_NPU_FP16"``, ``"OpenVINOExecutionProvider"``,
        ``"DmlExecutionProvider"``), or None when PyTorch ran it."""
        model = self._require_model()
        return getattr(model, "active_unit", None)

    def take_notes(self) -> list[str]:
        """Sentences about routes given up so far, once each; the list is emptied."""
        notes, self._notes = self._notes, []
        return notes

    # Work ------------------------------------------------------------------------------

    def upscale(self, frame: np.ndarray) -> np.ndarray:
        """One H x W x 3 uint8 RGB frame in, one (H*scale) x (W*scale) x 3 uint8 frame out."""
        if not (
            isinstance(frame, np.ndarray)
            and frame.dtype == np.uint8
            and frame.ndim == 3
            and frame.shape[2] == 3
        ):
            raise ValueError("A frame must be an H x W x 3 uint8 RGB array.")
        with self._lock:
            model = self._require_model()
            return process_frame(
                _rgb_to_tensor(frame),
                model,
                self._info,
                self._device,
                self._precision,
                tile_size=self._tile_size,
                halo=self._halo,
                cancel_event=self._cancel,
                whole_frame=True,
                torch_route=self._torch_route,
                expected_frames=self._expected_frames,
                background_compile=self._background_compile,
                tile_size_state=self._tile_size_state,
                photo=not self._in_stream,
            )

    def upscale_frames(
        self, frames: Iterable[np.ndarray], *, expected_frames: int | None = None
    ) -> Iterator[np.ndarray]:
        """Upscale frames one by one, in order, as :meth:`upscale` does."""
        previous_expected = self._expected_frames
        previous_stream = self._in_stream
        if expected_frames is not None:
            self._expected_frames = expected_frames
        self._in_stream = True
        try:
            for frame in frames:
                yield self.upscale(frame)
        finally:
            self._in_stream = previous_stream
            self._expected_frames = previous_expected

    def cancel(self) -> None:
        """Stop the frame that is running (it raises InterruptedError) and every later one."""
        self._cancel.set()

    def close(self) -> None:
        """Release the model, its compiled sessions and its GPU memory. Closing twice is
        harmless."""
        with self._lock:
            model, self._model = self._model, None
        if model is not None:
            close_fn = getattr(model, "close", None)
            if callable(close_fn):
                close_fn()
            raw_module = getattr(model, "model", None)
            if isinstance(raw_module, torch.nn.Module):
                clear_torch_caches(raw_module)
                fallback = getattr(raw_module, "fallback", None)
                if isinstance(fallback, torch.nn.Module):
                    clear_torch_caches(fallback)
            del model
            clear_device_cache(self._device)

    def __enter__(self) -> Upscaler:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _add_note(self, message: str) -> None:
        if message not in self._notes:
            self._notes.append(message)

    def _require_model(self):
        if self._model is None:
            raise RuntimeError("This Upscaler is closed.")
        return self._model
