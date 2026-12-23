"""Frames in, frames out: one checkpoint on the Mac Neural Engine where it passes the gate."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import numpy as np
import torch

from . import _coreml
from ._frames import clear_device_cache, process_frame
from ._model import ModelInfo, describe, read_checkpoint
from ._torch_path import fuse_span_once, resolve_precision

__all__ = ["Upscaler", "available"]


def available() -> bool:
    """Whether Core ML can run here: macOS on Apple silicon with ``coremltools`` installed.

    When this is False an :class:`Upscaler` still works, on PyTorch alone.
    """
    return _coreml.coreml_available()


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("device='mps' needs a Mac with Apple silicon (no MPS device here).")
    return resolved


def _rgb_to_tensor(rgb: np.ndarray) -> torch.Tensor:
    """An H x W x 3 uint8 RGB array as a (3, H, W) float32 tensor in [0, 1]."""
    array = rgb.astype(np.float32)
    array /= np.float32(255.0)
    return torch.from_numpy(array).permute(2, 0, 1)


class Upscaler:
    """Upscale 8-bit RGB frames with one checkpoint, on the Neural Engine where it passes.

    On a Mac with Apple silicon, a checkpoint of an architecture on the Core ML list (SPAN,
    ESRGAN, FBCNN, PULSE on the Neural Engine and then the GPU through Core ML; RealPLKSR on
    the GPU through Core ML) is converted once into a Core ML program for one input shape
    and cached. The first frame with enough detail is the gate: the Core ML result must
    match PyTorch (PSNR of at least 45 dB) and must not be clearly slower. The verdict is
    stored per Mac, macOS version and toolchain. Anything else, and anything that fails
    the gate, runs on PyTorch (the Apple GPU, or the CPU).

    The defaults are LocalSR's for a video job on a Mac: automatic precision, 256 px tiles
    and a 16 px halo. SPAN runs whole frames up to about 2.4 megapixels (halo included)
    when the disk has room to compile them; other architectures run in tiles.

    Args:
        model_path: A ``.safetensors``, ``.pth`` or ``.ckpt`` checkpoint that Spandrel (or
            the PULSE loader) recognises, with 3 channels in and out. ``.pth`` and ``.ckpt``
            files are read with ``torch.load(weights_only=True)``.
        neural_engine: False skips Core ML and runs PyTorch only.
        precision: ``"auto"``, ``"fp16"`` or ``"fp32"`` for the PyTorch path. Core ML
            programs always compute in FP16.
        tile_size: Core of each tile in input pixels.
        halo: Context around each tile (and around a whole frame) in input pixels.
        device: ``"auto"`` (the Apple GPU if there is one, else the CPU), ``"mps"`` or
            ``"cpu"``: where PyTorch runs. Core ML is only used with ``"mps"``.
        cache_dir: Folder for converted programs and gate verdicts. Default:
            ``~/Library/Caches/localsr-npu/coreml``.
        on_status: Called with each status sentence of the Core ML route ("SPAN runs on
            the Neural Engine.", preparation progress); an empty string clears it.

    Raises:
        FileNotFoundError: No file at ``model_path``.
        UnsupportedCheckpointError: The file is not a checkpoint this package reads.
        ValueError: The model is not 3-channel RGB in and out, or an argument is invalid.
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
        halo: int = DEFAULT_HALO,
        device: str = "auto",
        cache_dir: str | os.PathLike[str] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"No checkpoint at {path}")
        if int(tile_size) < 1:
            raise ValueError("tile_size must be at least 1.")
        if int(halo) < 0:
            raise ValueError("halo must not be negative.")
        self._path = path.resolve()
        self._tile_size = int(tile_size)
        self._halo = int(halo)
        self._device = _resolve_device(device)
        self._cancel = threading.Event()
        self._lock = threading.Lock()
        self._notes: list[str] = []

        descriptor = read_checkpoint(self._path)
        self._info = describe(descriptor, self._path.name)
        if self._info.in_channels != 3 or self._info.out_channels != 3:
            raise ValueError("localsr-npu takes RGB checkpoints (3 channels in and out).")
        architecture = self._info.architecture
        units = (
            _coreml.coreml_units_for(architecture)
            if neural_engine and self._device.type == "mps"
            else ()
        )
        self._precision = resolve_precision(
            precision,
            self._device.type,
            architecture,
            self._info.half_supported,
            coreml_active=bool(units),
        )
        descriptor = descriptor.to(device=self._device, dtype=self._precision)
        descriptor.eval()
        self._torch_route = not units
        if units:
            # The PyTorch descriptor stays on the GPU as the gate's reference and as the
            # fallback for anything Core ML cannot run, in the precision PyTorch alone uses.
            model = _coreml.CoreMLImageDescriptor(
                descriptor,
                units=units,
                identity=_coreml.checkpoint_identity(self._path),
                cache_dir=cache_dir,
            )
            model.set_fallback_fast_dtype(
                resolve_precision(
                    precision, self._device.type, architecture, self._info.half_supported
                )
            )
            model.set_status_callback(on_status)
            model.set_note_callback(self._add_note)
        else:
            if architecture == "SPAN":
                fuse_span_once(descriptor.model)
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
        """Spandrel's name for the network, such as ``"SPAN"`` or ``"ESRGAN"``."""
        return self._info.architecture

    @property
    def device(self) -> torch.device:
        """Where PyTorch runs: ``mps`` (the Apple GPU) or ``cpu``."""
        return self._device

    @property
    def precision(self) -> torch.dtype:
        """The PyTorch precision of the loaded weights (the gate's reference on Core ML)."""
        return self._precision

    @property
    def backend(self) -> str:
        """The route: ``"mps+coreml"`` when Core ML may run the model, else the PyTorch
        device (``"mps"`` or ``"cpu"``). See :attr:`compute_unit` for what ran last."""
        self._require_model()
        return f"{self._device.type}+coreml" if not self._torch_route else self._device.type

    @property
    def compute_unit(self) -> str | None:
        """The Core ML unit the last frame ran on (``"CPU_AND_NE"`` is the Neural Engine,
        ``"CPU_AND_GPU"`` the GPU through Core ML), or None when PyTorch ran it."""
        model = self._require_model()
        return getattr(model, "active_unit", None)

    def take_notes(self) -> list[str]:
        """Sentences about routes given up so far (a Core ML program not ready in time),
        once each; the list is emptied."""
        notes, self._notes = self._notes, []
        return notes

    # Work ------------------------------------------------------------------------------

    def upscale(self, frame: np.ndarray) -> np.ndarray:
        """One H x W x 3 uint8 RGB frame in, one (H*scale) x (W*scale) x 3 uint8 frame out.

        The result is a C-contiguous array of its own. The first frame of a new size
        converts, compiles and checks its Core ML program (seconds to minutes, bounded at
        120 s; then PyTorch); later frames of that size reuse it.

        Raises:
            ValueError: ``frame`` is not an H x W x 3 uint8 array.
            InterruptedError: :meth:`cancel` was called.
            RuntimeError: The Upscaler is closed.
        """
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
            )

    def upscale_frames(self, frames: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
        """Upscale frames one by one, in order, as :meth:`upscale` does."""
        for frame in frames:
            yield self.upscale(frame)

    def cancel(self) -> None:
        """Stop the frame that is running (it raises InterruptedError) and every later one."""
        self._cancel.set()

    def close(self) -> None:
        """Release the model, its Core ML programs and its GPU memory. Closing twice is
        harmless."""
        with self._lock:
            model, self._model = self._model, None
        if model is not None:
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
