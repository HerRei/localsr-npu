# Copyright (c) 2026 Hermes Reisner
# SPDX-License-Identifier: AGPL-3.0-only
# Licensed under GNU AGPL v3 only; see LICENSE and LICENSE-EXCEPTIONS.

"""localsr-npu: LocalSR's Neural Engine and NPU upscaling for any Python program.

Frames in, frames out. A Spandrel or PULSE checkpoint is converted once for the machine's
NPU (Core ML on Apple silicon, OpenVINO on Intel Core Ultra NPUs), checked against PyTorch
on a real tile, and run on the NPU when it matches and is fast enough; otherwise ONNX
Runtime (DirectML / OpenVINO GPU) or PyTorch (MPS / CUDA / ROCm / CPU) runs it.

>>> import localsr_npu
>>> with localsr_npu.Upscaler("4xNomosUni_span_multijpg.pth") as upscaler:  # doctest: +SKIP
...     big = upscaler.upscale(frame)
"""

from ._model import ModelInfo, UnsupportedCheckpointError
from ._upscaler import AcceleratorInfo, Upscaler, available, devices
from ._version import __version__
from ._video import ClipResult, VideoInfo, probe, read_frames, upscale_clip

__all__ = [
    "AcceleratorInfo",
    "ClipResult",
    "ModelInfo",
    "UnsupportedCheckpointError",
    "Upscaler",
    "VideoInfo",
    "__version__",
    "available",
    "devices",
    "probe",
    "read_frames",
    "upscale_clip",
]
