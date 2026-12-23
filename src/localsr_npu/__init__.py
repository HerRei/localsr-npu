"""localsr-npu: LocalSR's Neural Engine upscaling for any Python program.

Frames in, frames out. A Spandrel checkpoint is converted once into a Core ML program,
checked against PyTorch on a real frame, and run on the Mac Neural Engine (then the GPU
through Core ML) when it matches and is fast enough; otherwise PyTorch runs it.

>>> import localsr_npu
>>> with localsr_npu.Upscaler("4xNomosUni_span_multijpg.pth") as upscaler:  # doctest: +SKIP
...     big = upscaler.upscale(frame)
"""

from ._model import ModelInfo, UnsupportedCheckpointError
from ._upscaler import Upscaler, available
from ._version import __version__
from ._video import ClipResult, VideoInfo, probe, read_frames, upscale_clip

__all__ = [
    "ClipResult",
    "ModelInfo",
    "UnsupportedCheckpointError",
    "Upscaler",
    "VideoInfo",
    "__version__",
    "available",
    "probe",
    "read_frames",
    "upscale_clip",
]
