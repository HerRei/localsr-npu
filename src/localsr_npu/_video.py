"""A short clip in, an upscaled clip out: an SDR decoder, the Upscaler and a plain PyAV writer.

The decoder follows LocalSR's SDR colour rules (``src/localsr/core/video_io.py``, 0.8.0):
the frame's, then the stream's, then the container's colour tags; untagged HD video as
BT.709 and SD as BT.601; full range for ``yuvj`` formats; display rotation and mirroring
from the display matrix; non-square pixels widened to square ones. It does not
deinterlace, does not use hardware decoders, and refuses HDR (PQ and HLG).
"""

from __future__ import annotations

import os
import queue
import threading
import time
from collections.abc import Callable, Generator, Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from ._upscaler import Upscaler

__all__ = ["ClipResult", "VideoInfo", "probe", "read_frames", "upscale_clip"]

# How many decoded and upscaled frames may wait ahead of the next step.
PREFETCH_DEPTH = 2
_OPEN_OPTIONS = {"protocol_whitelist": "file"}
# Swscale's names for the AVCOL_SPC matrices LocalSR converts.
_SWSCALE_MATRIX = {1: "ITU709", 4: "FCC", 5: "ITU601", 6: "SMPTE170M", 7: "SMPTE240M", 9: "BT2020"}
_HDR_TRANSFERS = (16, 18)  # PQ (SMPTE ST 2084) and HLG (ARIB STD-B67)


def _av():
    try:
        import av
    except ImportError as error:  # pragma: no cover - depends on the installation
        raise ImportError("Video files need PyAV: pip install 'localsr-npu[video]'.") from error
    return av


@dataclass(frozen=True)
class VideoInfo:
    """What :func:`probe` reads from a video's first stream and first frame."""

    width: int
    """Display width in square pixels, after rotation."""
    height: int
    """Display height, after rotation."""
    fps: float
    """Average frame rate, or 0.0 when the file does not say."""
    frame_count: int
    """Frames the container declares, or 0 when it does not say."""
    codec: str


@dataclass(frozen=True)
class ClipResult:
    """What :func:`upscale_clip` wrote."""

    output_path: str
    frames: int
    seconds: float
    """Wall time from opening the source to closing the output."""
    backend: str
    """The Upscaler's route, as :attr:`Upscaler.backend`."""
    compute_unit: str | None
    """The Core ML unit of the last frame, as :attr:`Upscaler.compute_unit`."""

    @property
    def fps(self) -> float:
        """Frames per second, end to end."""
        return self.frames / self.seconds if self.seconds > 0 else 0.0


# Colour and orientation -------------------------------------------------------------------


def _capture_stream_color(stream) -> tuple[int, int, int, int]:
    """Read container/stream colour tags before decoding can overwrite them with unspecified."""
    ctx = getattr(stream, "codec_context", None)
    return (
        int(getattr(ctx, "color_primaries", 0) or 0),
        int(getattr(ctx, "color_trc", 0) or 0),
        int(getattr(ctx, "colorspace", 0) or 0),
        int(getattr(ctx, "color_range", 0) or 0),
    )


def _pick_tag(frame_val: int, stream_val: int, container_val: int, *, unspecified=(0, 2)) -> int:
    for value in (frame_val, stream_val, container_val):
        if value not in unspecified:
            return value
    return 0


def _effective_color_tags(stream, frame, stream_tags) -> tuple[int, int, int, int]:
    """Primaries, transfer, matrix and range from frame, stream and pre-decode container."""
    ctx = getattr(stream, "codec_context", None)
    c_pri, c_trc, c_mat, c_rng = stream_tags or (0, 0, 0, 0)
    primaries = _pick_tag(
        int(getattr(frame, "color_primaries", 0) or 0),
        int(getattr(ctx, "color_primaries", 0) or 0),
        c_pri,
    )
    transfer = _pick_tag(
        int(getattr(frame, "color_trc", 0) or 0), int(getattr(ctx, "color_trc", 0) or 0), c_trc
    )
    matrix = _pick_tag(
        int(getattr(frame, "colorspace", 0) or 0), int(getattr(ctx, "colorspace", 0) or 0), c_mat
    )
    color_range = _pick_tag(
        int(getattr(frame, "color_range", 0) or 0),
        int(getattr(ctx, "color_range", 0) or 0),
        c_rng,
        unspecified=(0,),
    )
    return primaries, transfer, matrix, color_range


def _sdr_matrix_and_range(
    primaries: int, matrix: int, color_range: int, *, width: int, height: int, pix_fmt: str
) -> tuple[int, int]:
    """The YUV matrix and range LocalSR decodes an SDR frame with (``resolve_sdr_color``)."""
    default_code = 1 if width >= 1280 or height >= 720 else 6
    if matrix in _SWSCALE_MATRIX:
        resolved = matrix
    elif primaries in _SWSCALE_MATRIX:
        resolved = primaries
    else:
        resolved = default_code
    if color_range in (1, 2):
        resolved_range = color_range
    elif pix_fmt.startswith("yuvj"):
        resolved_range = 2
    else:
        resolved_range = 1
    return resolved, resolved_range


def _is_yuv_format(frame) -> bool:
    fmt = frame.format
    if getattr(fmt, "is_rgb", False):
        return False
    name = str(getattr(fmt, "name", "") or "")
    return name.startswith(
        ("yuv", "nv12", "nv21", "p010", "p016", "p210", "p216", "p410", "p416", "uyvy", "yuyv")
    )


def _square_pixel_width(stream, width: int) -> int:
    aspect = getattr(stream, "sample_aspect_ratio", None)
    if not aspect or aspect == 1:
        return width
    display_width = round(width * aspect)
    if display_width < 1 or display_width > width * 8:
        raise ValueError("Video has an invalid or unsupported pixel aspect ratio.")
    return display_width


def _display_turns(basis: np.ndarray) -> tuple[int, bool]:
    """Right-angle turns for ``np.rot90`` and a mirror flag from a 2x2 display basis."""
    rotations = (
        np.array([[1, 0], [0, 1]]),
        np.array([[0, -1], [1, 0]]),
        np.array([[-1, 0], [0, -1]]),
        np.array([[0, 1], [-1, 0]]),
    )
    for turns, rotation in enumerate(rotations):
        for flipped in (False, True):
            candidate = rotation @ np.diag([-1, 1]) if flipped else rotation
            if np.allclose(basis, candidate, atol=1e-4):
                return turns, flipped
    raise ValueError("Video display transform must use a right-angle rotation or mirror.")


def _display_transform(frame) -> tuple[int, bool]:
    """A right-angle rotation and horizontal reflection from FFmpeg's display matrix."""
    side_data = frame.side_data.get("DISPLAYMATRIX")
    if side_data is None:
        return 0, False
    matrix = np.frombuffer(bytes(side_data), dtype=np.int32).reshape(3, 3)
    # FFmpeg/ISO BMFF stores [a b u; c d v; x y w]. The bottom-row x/y values are 16.16
    # translations (iPhone MOVs use them to keep a rotated portrait in positive
    # coordinates); they do not change the normalized pixels.
    if matrix[0, 2] or matrix[1, 2] or matrix[2, 2] != 1 << 30:
        raise ValueError("Video display transform includes unsupported perspective or scale.")
    return _display_turns(matrix[:2, :2].astype(float) / 65536)


def _frame_rgb(stream, frame, stream_tags, reformatter) -> np.ndarray:
    turns, flipped = _display_transform(frame)
    width = _square_pixel_width(stream, frame.width)
    scale = (
        {"width": width, "height": frame.height, "interpolation": "BICUBIC"}
        if width != frame.width
        else {}
    )
    primaries, transfer, matrix, color_range = _effective_color_tags(stream, frame, stream_tags)
    if transfer in _HDR_TRANSFERS:
        raise ValueError("localsr-npu reads SDR video only; this video is HDR (PQ or HLG).")
    if _is_yuv_format(frame):
        pix_fmt = str(getattr(frame.format, "name", "") or "")
        code, resolved_range = _sdr_matrix_and_range(
            primaries, matrix, color_range, width=width, height=frame.height, pix_fmt=pix_fmt
        )
        conversion = {
            "format": "rgb24",
            "src_colorspace": _SWSCALE_MATRIX[code],
            "src_color_range": resolved_range,
            "dst_color_range": 2,
            **scale,
        }
    else:
        conversion = {"format": "rgb24", **scale}
    rgb = reformatter.reformat(frame, **conversion).to_ndarray()
    rgb = np.rot90(rgb, turns)
    if flipped:
        rgb = np.fliplr(rgb)
    return np.ascontiguousarray(rgb)


# Reading ----------------------------------------------------------------------------------


def probe(path: str | os.PathLike[str]) -> VideoInfo:
    """Size, frame rate, declared frame count and codec of a video's first stream.

    Raises:
        ValueError: The file has no video stream or its first frame is HDR.
    """
    av = _av()
    with av.open(str(path), options=_OPEN_OPTIONS) as container:
        stream = next((s for s in container.streams if s.type == "video"), None)
        if stream is None:
            raise ValueError(f"{Path(path).name} has no video stream.")
        tags = _capture_stream_color(stream)
        rate = stream.average_rate or stream.guessed_rate
        first = next(container.decode(stream), None)
        if first is None:
            raise ValueError(f"{Path(path).name} contains no decodable picture frames.")
        rgb = _frame_rgb(stream, first, tags, av.video.reformatter.VideoReformatter())
        return VideoInfo(
            width=int(rgb.shape[1]),
            height=int(rgb.shape[0]),
            fps=float(rate) if rate else 0.0,
            frame_count=int(stream.frames or 0),
            codec=str(stream.codec_context.name or ""),
        )


def read_frames(path: str | os.PathLike[str]) -> Iterator[np.ndarray]:
    """The clip's frames, in display order, as H x W x 3 uint8 RGB arrays.

    Raises:
        ValueError: The file has no video stream, or a frame is HDR.
    """
    av = _av()
    with av.open(str(path), options=_OPEN_OPTIONS) as container:
        stream = next((s for s in container.streams if s.type == "video"), None)
        if stream is None:
            raise ValueError(f"{Path(path).name} has no video stream.")
        stream.thread_type = "AUTO"
        tags = _capture_stream_color(stream)
        # One reformatter for the stream keeps swscale's context and threads.
        reformatter = av.video.reformatter.VideoReformatter()
        try:
            for frame in container.decode(stream):
                yield _frame_rgb(stream, frame, tags, reformatter)
        finally:
            stream.codec_context.flush_buffers()


def _prefetch(items: Iterable, depth: int) -> Generator:
    """Run an iterator on a background thread, up to ``depth`` items ahead.

    Decoding, upscaling and encoding then overlap instead of taking turns: the encoder and
    large array copies release the GIL while the next frame runs on the Neural Engine or
    GPU. Items and the producer's exception arrive in order; closing the consumer stops
    the producer after its current item. (LocalSR's ``video_pipeline._prefetch``.)
    """
    buffer: queue.Queue = queue.Queue(maxsize=depth)
    stopped = threading.Event()
    finished = object()

    def offer(entry) -> bool:
        while not stopped.is_set():
            try:
                buffer.put(entry, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def produce() -> None:
        try:
            for item in items:
                entry: tuple | None = (item, None)
                item = None
                if not offer(entry):
                    return
                entry = None
            offer((finished, None))
        except BaseException as error:  # re-raised by the consumer
            offer((finished, error))

    worker = threading.Thread(target=produce, name="localsr-npu-prefetch", daemon=True)
    worker.start()
    try:
        while True:
            item, error = buffer.get()
            if item is finished:
                if error is not None:
                    raise error
                return
            yield item
            item = None
    finally:
        stopped.set()
        worker.join()
        close = getattr(items, "close", None)
        if callable(close):
            close()


# Writing ----------------------------------------------------------------------------------


def upscale_clip(
    source: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    model_path: str | os.PathLike[str] | None = None,
    *,
    codec: str = "ffv1",
    pixel_format: str | None = None,
    crf: int = 18,
    upscaler: Upscaler | None = None,
    on_frame: Callable[[int, int], None] | None = None,
    **upscaler_options,
) -> ClipResult:
    """Upscale every frame of ``source`` into ``destination``; picture only, no sound.

    ``codec`` is any PyAV encoder. FFV1 (the default) is written as lossless RGB
    (``bgr0``), so the file holds exactly the upscaled pixels; other encoders get 4:2:0
    YUV unless ``pixel_format`` says otherwise, and ``crf`` for libx264, libx265 and
    libsvtav1. The frame rate is the source's average rate (constant frame rate); colour
    tags are not written. Pass an open ``upscaler`` to reuse a loaded model across clips;
    otherwise one is made from ``model_path`` and ``upscaler_options`` and closed after.
    ``on_frame(written, declared_total)`` is called after each frame.

    Raises:
        ValueError: Neither ``model_path`` nor ``upscaler`` is given, or the source is HDR
            or has no video stream.
    """
    if upscaler is None and model_path is None:
        raise ValueError("Give model_path or an open upscaler.")
    av = _av()
    info = probe(source)
    rate = Fraction(info.fps).limit_denominator(1001 * 1000) if info.fps > 0 else Fraction(25)
    owned = upscaler is None
    if upscaler is not None:
        active = upscaler
    else:
        assert model_path is not None
        active = Upscaler(model_path, **upscaler_options)
    started = time.perf_counter()
    written = 0
    try:
        width, height = info.width * active.scale, info.height * active.scale
        frames = _prefetch(read_frames(source), PREFETCH_DEPTH)
        upscaled = _prefetch(active.upscale_frames(frames), PREFETCH_DEPTH)
        try:
            with av.open(str(destination), "w") as container:
                stream = container.add_stream(codec, rate=rate)
                stream.width, stream.height = width, height
                stream.pix_fmt = pixel_format or ("bgr0" if codec == "ffv1" else "yuv420p")
                stream.time_base = 1 / rate
                stream.thread_type = "AUTO"
                if codec in {"libx264", "libx265", "libsvtav1"}:
                    stream.options = {"crf": str(int(crf))}
                for rgb in upscaled:
                    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                    frame.pts = written
                    for packet in stream.encode(frame):
                        container.mux(packet)
                    written += 1
                    if on_frame is not None:
                        on_frame(written, info.frame_count)
                for packet in stream.encode():
                    container.mux(packet)
        finally:
            upscaled.close()
            frames.close()
        return ClipResult(
            output_path=str(Path(destination)),
            frames=written,
            seconds=time.perf_counter() - started,
            backend=active.backend,
            compute_unit=active.compute_unit,
        )
    finally:
        if owned:
            active.close()
