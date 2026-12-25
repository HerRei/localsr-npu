# Copyright (c) 2026 Hermes Reisner
# SPDX-License-Identifier: AGPL-3.0-only
# Licensed under GNU AGPL v3 only; see LICENSE and LICENSE-EXCEPTIONS.

"""A short clip in, an upscaled clip out: an SDR decoder, the Upscaler and a PyAV writer.

The decoder follows LocalSR's SDR colour rules (``src/localsr/core/video_io.py``, 0.8.0 RC2):
the frame's, then the stream's, then the container's colour tags; untagged HD video as
BT.709 and SD as BT.601; full range for ``yuvj`` formats; display rotation and mirroring
from the display matrix (read once on frame 0 to avoid PyAV's ``side_data`` reference
cycle); non-square pixels widened to square ones; optional hardware decode with software
fallback; and refuses HDR (PQ and HLG).
"""

from __future__ import annotations

import contextlib
import os
import queue
import sys
import threading
import time
from collections.abc import Callable, Generator, Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from ._upscaler import Upscaler

__all__ = ["ClipResult", "VideoInfo", "probe", "read_frames", "upscale_clip"]

PREFETCH_DEPTH = 2
_OPEN_OPTIONS = {"protocol_whitelist": "file"}
_SWSCALE_MATRIX = {1: "ITU709", 4: "FCC", 5: "ITU601", 6: "SMPTE170M", 7: "SMPTE240M", 9: "BT2020"}
_HDR_TRANSFERS = (16, 18)  # PQ (SMPTE ST 2084) and HLG (ARIB STD-B67)
_FF_QP2LAMBDA = 118
_DISABLED_HWACCEL = frozenset({"", "0", "false", "no", "off", "none"})


def _av():
    try:
        import av
    except ImportError as error:  # pragma: no cover - depends on the installation
        raise ImportError("Video files need PyAV: pip install 'localsr-npu[video]'.") from error
    return av


def _default_hwaccel_device() -> str:
    if sys.platform == "darwin":
        return "videotoolbox"
    if sys.platform == "win32":
        return "d3d11va"
    return "vaapi"


def _open_input(av, path: str | os.PathLike[str], hwaccel: bool | str = False):
    """Open an input container, optionally requesting hardware decode with software fallback."""
    requested: str | None = None
    if hwaccel is True:
        requested = _default_hwaccel_device()
    elif isinstance(hwaccel, str) and hwaccel.strip().lower() not in _DISABLED_HWACCEL:
        requested = hwaccel.strip()

    if requested:
        try:
            from av.codec.hwaccel import HWAccel

            accel = HWAccel(device_type=requested, allow_software_fallback=True)
            return av.open(str(path), options=_OPEN_OPTIONS, hwaccel=accel)
        except (ImportError, OSError, RuntimeError, ValueError):
            pass
    return av.open(str(path), options=_OPEN_OPTIONS)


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
    """The accelerator unit of the last frame, as :attr:`Upscaler.compute_unit`."""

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
        aspect = getattr(getattr(stream, "codec_context", None), "sample_aspect_ratio", None)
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
    if matrix[0, 2] or matrix[1, 2] or matrix[2, 2] != 1 << 30:
        raise ValueError("Video display transform includes unsupported perspective or scale.")
    return _display_turns(matrix[:2, :2].astype(float) / 65536)


def _frame_rgb(
    stream,
    frame,
    stream_tags,
    reformatter,
    *,
    transform: tuple[int, bool] | None = None,
) -> np.ndarray:
    # Accessing frame.side_data in PyAV instantiates a SideDataContainer reference cycle
    # that keeps 4K AVFrame buffers alive until cyclic GC runs. Callers pass ``transform``
    # captured once from frame 0 so later frames release immediately by refcount.
    turns, flipped = _display_transform(frame) if transform is None else transform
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
    if turns:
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
        transform = _display_transform(first)
        rgb = _frame_rgb(
            stream,
            first,
            tags,
            av.video.reformatter.VideoReformatter(),
            transform=transform,
        )
        return VideoInfo(
            width=int(rgb.shape[1]),
            height=int(rgb.shape[0]),
            fps=float(rate) if rate else 0.0,
            frame_count=int(stream.frames or 0),
            codec=str(stream.codec_context.name or ""),
        )


def read_frames(
    path: str | os.PathLike[str],
    *,
    hwaccel: bool | str = False,
) -> Iterator[np.ndarray]:
    """The clip's frames, in display order, as H x W x 3 uint8 RGB arrays.

    Args:
        path: Path to an SDR video file.
        hwaccel: Optional hardware decoder (``True`` selects ``"videotoolbox"`` on macOS,
            ``"d3d11va"`` on Windows, ``"vaapi"`` on Linux, always with software fallback).

    Raises:
        ValueError: The file has no video stream, or a frame is HDR.
    """
    av = _av()
    with _open_input(av, path, hwaccel=hwaccel) as container:
        stream = next((s for s in container.streams if s.type == "video"), None)
        if stream is None:
            raise ValueError(f"{Path(path).name} has no video stream.")
        stream.codec_context.thread_type = "AUTO"
        tags = _capture_stream_color(stream)
        reformatter = av.video.reformatter.VideoReformatter()
        transform: tuple[int, bool] | None = None
        try:
            for frame in container.decode(stream):
                if transform is None:
                    transform = _display_transform(frame)
                yield _frame_rgb(stream, frame, tags, reformatter, transform=transform)
        finally:
            with contextlib.suppress(Exception):
                stream.codec_context.flush_buffers()


def _prefetch(items: Iterable, depth: int) -> Generator:
    """Run an iterator on a background thread, up to ``depth`` items ahead."""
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
        except BaseException as error:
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


def _encoder_defaults(codec: str, pixel_format: str | None, crf: int) -> tuple[str, dict[str, str]]:
    """Default pixel format and stream options for software and VideoToolbox encoders."""
    if codec == "ffv1":
        return pixel_format or "bgr0", {}
    if codec in {"libx264", "libx265", "libsvtav1"}:
        return pixel_format or "yuv420p", {"crf": str(int(crf))}
    if codec in {"h264_videotoolbox", "hevc_videotoolbox"}:
        q = max(1, min(100, round(100 - int(crf) * 1.5)))
        return pixel_format or "yuv420p", {
            "allow_sw": "1",
            "flags": "+qscale",
            "global_quality": str(_FF_QP2LAMBDA * q),
        }
    if codec == "prores_videotoolbox":
        return pixel_format or "yuv422p10le", {"allow_sw": "1"}
    return pixel_format or "yuv420p", {}


def upscale_clip(
    source: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    model_path: str | os.PathLike[str] | None = None,
    *,
    codec: str = "ffv1",
    pixel_format: str | None = None,
    crf: int = 18,
    keep_audio: bool = False,
    hwaccel: bool | str = False,
    upscaler: Upscaler | None = None,
    on_frame: Callable[[int, int], None] | None = None,
    **upscaler_options,
) -> ClipResult:
    """Upscale every frame of ``source`` into ``destination``.

    ``codec`` is any PyAV encoder: ``"ffv1"`` (lossless RGB ``bgr0``, default),
    ``"libx264"``, ``"libx265"``, ``"libsvtav1"``, or macOS VideoToolbox hardware encoders
    (``"h264_videotoolbox"``, ``"hevc_videotoolbox"``, ``"prores_videotoolbox"``). With
    ``keep_audio=True``, compressed audio streams from ``source`` are copied losslessly into
    ``destination`` without re-encoding.
    """
    if upscaler is None and model_path is None:
        raise ValueError("Give model_path or an open upscaler.")
    src_path = Path(source)
    dst_path = Path(destination)
    if src_path.resolve() == dst_path.resolve():
        raise ValueError("source and destination must not refer to the same file.")
    av = _av()
    info = probe(source)
    expected = info.frame_count if info.frame_count > 0 else None
    rate = Fraction(info.fps).limit_denominator(1001 * 1000) if info.fps > 0 else Fraction(25)
    owned = upscaler is None
    if upscaler is not None:
        active = upscaler
    else:
        assert model_path is not None
        opts = dict(upscaler_options)
        opts.setdefault("expected_frames", expected)
        active = Upscaler(model_path, **opts)
    started = time.perf_counter()
    written = 0
    succeeded = False
    dst_existed_before = dst_path.exists()
    try:
        width, height = info.width * active.scale, info.height * active.scale
        pix_fmt, encoder_options = _encoder_defaults(codec, pixel_format, crf)
        frames = _prefetch(read_frames(source, hwaccel=hwaccel), PREFETCH_DEPTH)
        upscaled = _prefetch(
            active.upscale_frames(frames, expected_frames=expected), PREFETCH_DEPTH
        )
        try:
            with contextlib.ExitStack() as stack:
                container = stack.enter_context(av.open(str(destination), "w"))
                stream = container.add_stream(codec, rate=rate, options=encoder_options or None)
                ctx = stream.codec_context
                ctx.width, ctx.height = width, height
                ctx.pix_fmt = pix_fmt
                stream.time_base = 1 / rate
                ctx.thread_type = "AUTO"

                audio_iter = None
                audio_map: dict[int, object] = {}
                pending_audio = None
                if keep_audio:
                    audio_source = stack.enter_context(av.open(str(source), options=_OPEN_OPTIONS))
                    audio_streams = list(audio_source.streams.audio)
                    for src_audio in audio_streams:
                        try:
                            audio_map[src_audio.index] = container.add_stream_from_template(
                                src_audio
                            )
                        except Exception as error:  # noqa: BLE001
                            codec_name = getattr(src_audio.codec_context, "name", "audio")
                            raise ValueError(
                                f"Destination container '{dst_path.suffix}' cannot copy "
                                f"source audio codec '{codec_name}'; use .mkv or keep_audio=False."
                            ) from error
                    if audio_streams:
                        audio_iter = iter(audio_source.demux(audio_streams))

                def mux_audio_until(limit_seconds: float | None) -> None:
                    nonlocal pending_audio
                    if audio_iter is None:
                        return
                    while True:
                        pkt = pending_audio
                        if pkt is None:
                            pkt = next(audio_iter, None)
                            if pkt is None:
                                return
                        if pkt.dts is None:
                            pending_audio = None
                            continue
                        if (
                            limit_seconds is not None
                            and pkt.time_base is not None
                            and float(pkt.dts * pkt.time_base) > limit_seconds
                        ):
                            pending_audio = pkt
                            return
                        pending_audio = None
                        pkt.stream = audio_map[pkt.stream.index]
                        container.mux(pkt)

                for rgb in upscaled:
                    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                    frame.pts = written
                    for packet in stream.encode(frame):
                        container.mux(packet)
                    written += 1
                    mux_audio_until(float(written / rate))
                    if on_frame is not None:
                        on_frame(written, info.frame_count)
                for packet in stream.encode():
                    container.mux(packet)
                mux_audio_until(None)
            succeeded = True
        except BaseException:
            if owned:
                active.cancel()
            raise
        finally:
            upscaled.close()
            frames.close()
            if not succeeded and not dst_existed_before:
                with contextlib.suppress(OSError):
                    dst_path.unlink(missing_ok=True)
        return ClipResult(
            output_path=str(dst_path),
            frames=written,
            seconds=time.perf_counter() - started,
            backend=active.backend,
            compute_unit=active.compute_unit,
        )
    finally:
        if owned:
            active.close()
