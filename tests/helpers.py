"""Tiny checkpoints and short lossless clips for the tests (no downloads, no real weights)."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from localsr_npu import _coreml


def tiny_span(folder: Path, scale: int = 2) -> Path:
    """A small SPAN network saved as safetensors."""
    from safetensors.torch import save_file
    from spandrel.architectures.SPAN import SPAN

    torch.manual_seed(0)
    network = SPAN(num_in_ch=3, num_out_ch=3, feature_channels=8, upscale=scale).eval()
    with torch.no_grad():
        # Untrained SPAN weights produce values far outside [0, 1], which the Core ML
        # gate treats as an unstable reference; shrink them like a real model.
        for parameter in network.parameters():
            parameter.mul_(0.3)
    path = folder / f"tiny_span_x{scale}.safetensors"
    save_file({name: tensor.contiguous() for name, tensor in network.state_dict().items()}, path)
    return path


def tiny_pulse(folder: Path, scale: int = 4) -> Path:
    """A small PULSE network (LocalSR's own architecture) saved as safetensors."""
    from safetensors.torch import save_file

    from localsr_npu._pulse import PULSE

    torch.manual_seed(1)
    network = PULSE(dim=8, scale=scale, n_blocks=2).eval()
    path = folder / f"tiny_pulse_x{scale}.safetensors"
    save_file({name: tensor.contiguous() for name, tensor in network.state_dict().items()}, path)
    return path


def tiny_esrgan(folder: Path, scale: int = 2) -> Path:
    """A small RRDBNet (Spandrel's ESRGAN) saved as safetensors."""
    from safetensors.torch import save_file
    from spandrel.architectures.ESRGAN import ESRGAN

    torch.manual_seed(2)
    network = ESRGAN(in_nc=3, out_nc=3, num_filters=8, num_blocks=1, scale=scale).eval()
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.mul_(0.5)
    path = folder / f"tiny_esrgan_x{scale}.safetensors"
    save_file({name: tensor.contiguous() for name, tensor in network.state_dict().items()}, path)
    return path


def textured_frames(count: int, height: int, width: int) -> list[np.ndarray]:
    """Moving gradients plus fixed noise: enough detail for the Core ML gate to decide."""
    rng = np.random.default_rng(7)
    noise = rng.integers(0, 48, size=(height, width, 3), dtype=np.int32)
    y, x = np.mgrid[0:height, 0:width]
    frames = []
    for index in range(count):
        base = np.stack(
            [
                (x * 3 + index * 5) % 200,
                (y * 4 + index * 3) % 200,
                ((x + y) * 2 + index * 7) % 200,
            ],
            axis=-1,
        )
        frames.append(np.clip(base + noise, 0, 255).astype(np.uint8))
    return frames


def write_lossless_clip(path: Path, frames: list[np.ndarray], fps: int = 24) -> Path:
    """Lossless FFV1 RGB: every decoder returns exactly these pixels."""
    import av

    height, width = frames[0].shape[:2]
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=fps)
        stream.width, stream.height, stream.pix_fmt = width, height, "bgr0"
        stream.time_base = Fraction(1, fps)
        for index, rgb in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = index
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def accuracy_only_gate(monkeypatch) -> None:
    """Decide the Core ML gate on accuracy alone: a tiny network's timings mean nothing
    (LocalSR's own real-conversion tests do the same)."""
    monkeypatch.setattr(
        _coreml._CoreMLImage,
        "_time",
        staticmethod(lambda function, synchronize=None, repeats=2, warm=False: 1.0),
    )
