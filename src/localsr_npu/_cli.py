# Copyright (c) 2026 Hermes Reisner
# SPDX-License-Identifier: AGPL-3.0-only
# Licensed under GNU AGPL v3 only; see LICENSE and LICENSE-EXCEPTIONS.

"""Command-line interface for ``localsr-npu`` (``devices``, ``info``, ``upscale``, ``bench``)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

from ._model import describe, read_checkpoint
from ._upscaler import Upscaler, available, devices
from ._version import __version__
from ._video import upscale_clip

_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".ppm"})
_VIDEO_SUFFIXES = frozenset({".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".ts"})


def _parse_size(value: str) -> tuple[int, int]:
    parts = value.lower().split("x")
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise argparse.ArgumentTypeError("size must be WIDTHxHEIGHT, e.g. 1280x720")
    width, height = int(parts[0]), int(parts[1])
    if width < 4 or height < 4:
        raise argparse.ArgumentTypeError("width and height must be at least 4")
    return width, height


def _read_image(path: Path) -> np.ndarray:
    try:
        from PIL import Image, ImageOps

        with Image.open(path) as img:
            oriented = ImageOps.exif_transpose(img)
            if oriented.mode in {"RGBA", "LA"} or (
                oriented.mode == "P" and "transparency" in oriented.info
            ):
                rgba = oriented.convert("RGBA")
                alpha = np.asarray(rgba)[:, :, 3]
                if int(alpha.min()) < 255:
                    raise ValueError(
                        f"{path.name} has transparent pixels; convert it to 3-channel RGB first."
                    )
                return np.ascontiguousarray(np.asarray(rgba.convert("RGB"), dtype=np.uint8))
            return np.ascontiguousarray(np.asarray(oriented.convert("RGB"), dtype=np.uint8))
    except ImportError:
        pass

    try:
        import av

        with av.open(str(path), options={"protocol_whitelist": "file"}) as container:
            frame = next(container.decode(video=0), None)
            if frame is None:
                raise ValueError(f"Could not decode image {path}")
            return np.ascontiguousarray(frame.to_ndarray(format="rgb24"))
    except ImportError as error:
        raise ImportError(
            "Image I/O needs Pillow (pip install 'localsr-npu[image]') or PyAV "
            "(pip install 'localsr-npu[video]')."
        ) from error


def _write_image(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image

        Image.fromarray(rgb, mode="RGB").save(path)
        return
    except ImportError:
        pass

    try:
        import av

        codec = "mjpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else "png"
        pix_fmt = "yuvj444p" if codec == "mjpeg" else "rgb24"
        with av.open(str(path), "w") as container:
            stream = container.add_stream(codec, rate=1)
            ctx = stream.codec_context
            ctx.width, ctx.height = int(rgb.shape[1]), int(rgb.shape[0])
            ctx.pix_fmt = pix_fmt
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
    except ImportError as error:
        raise ImportError(
            "Image I/O needs Pillow (pip install 'localsr-npu[image]') or PyAV "
            "(pip install 'localsr-npu[video]')."
        ) from error


def _add_runtime_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-m", "--model", required=True, help="Path to checkpoint (.safetensors/.pth)"
    )
    parser.add_argument(
        "-d",
        "--device",
        default="auto",
        help="Target device: auto, npu, openvino-npu, openvino-gpu, directml, mps, cuda, cpu",
    )
    parser.add_argument(
        "--no-npu",
        action="store_true",
        help="Skip NPU routes (Core ML on macOS, Intel NPU in auto) and use GPU/CPU only",
    )
    parser.add_argument(
        "--precision",
        choices=("auto", "fp16", "fp32"),
        default="auto",
        help="PyTorch precision (default: auto)",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=Upscaler.DEFAULT_TILE_SIZE,
        help=f"Core tile size in input pixels (default: {Upscaler.DEFAULT_TILE_SIZE})",
    )
    parser.add_argument(
        "--halo",
        type=int,
        default=None,
        help="Tile halo in input pixels (default: 0 for Live x2, 16 otherwise)",
    )
    parser.add_argument(
        "--int8",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Opt-in W8A8 INT8 PULSE graphs on Intel NPUs (default: follow LOCALSR_NPU_INT8=1)",
    )
    parser.add_argument(
        "--cache-dir", default=None, help="Directory for compiled programs and verdicts"
    )


def _cmd_devices(args: argparse.Namespace) -> int:
    entries = devices()
    if args.json:
        payload = {
            "version": __version__,
            "npu_available": available(),
            "devices": [dataclasses.asdict(entry) for entry in entries],
        }
        print(json.dumps(payload, indent=2))
        return 0
    print(f"localsr-npu {__version__} (npu_available={available()})")
    for entry in entries:
        state = "ready" if entry.usable else "unavailable"
        extra = f" [{entry.note}]" if entry.note else ""
        print(
            f"  {entry.id:<26} {entry.kind:<4} {entry.backend:<10} {state:<11} {entry.name}{extra}"
        )
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    path = Path(args.model)
    if not path.is_file():
        raise FileNotFoundError(f"No checkpoint at {path}")
    info = describe(read_checkpoint(path), path.name)
    if args.json:
        print(json.dumps(dataclasses.asdict(info), indent=2))
        return 0
    print(f"name:              {info.filename}")
    print(f"architecture:      {info.architecture}")
    print(f"scale:             {info.scale}x")
    print(f"channels:          {info.in_channels} -> {info.out_channels}")
    print(f"half_supported:    {info.half_supported}")
    print(f"size_minimum:      {info.size_requirements_min}")
    print(f"size_multiple_of:  {info.size_requirements_mult}")
    return 0


def _default_video_codec(destination: Path) -> str:
    if destination.suffix.lower() in {".mp4", ".mov", ".m4v"}:
        return "libx264"
    return "ffv1"


def _cmd_upscale(args: argparse.Namespace) -> int:
    src = Path(args.input)
    dst = Path(args.output)
    if not src.is_file():
        raise FileNotFoundError(f"No input file at {src}")
    if dst.exists() and src.resolve() == dst.resolve():
        raise ValueError("Input and output paths must not refer to the same file.")

    src_ext = src.suffix.lower()
    dst_ext = dst.suffix.lower()
    is_image = src_ext in _IMAGE_SUFFIXES
    is_video = src_ext in _VIDEO_SUFFIXES
    if not is_image and not is_video:
        raise ValueError(
            f"Unsupported input extension '{src.suffix}'. "
            f"Images: {', '.join(sorted(_IMAGE_SUFFIXES))}; "
            f"videos: {', '.join(sorted(_VIDEO_SUFFIXES))}."
        )

    def log_status(msg: str) -> None:
        if msg and not args.quiet and not args.json:
            print(msg, file=sys.stderr)

    runtime_kwargs = {
        "neural_engine": not args.no_npu,
        "precision": args.precision,
        "tile_size": args.tile_size,
        "halo": args.halo,
        "device": args.device,
        "int8": args.int8,
        "cache_dir": args.cache_dir,
        "on_status": log_status,
    }

    if is_image:
        if dst_ext and dst_ext not in _IMAGE_SUFFIXES:
            raise ValueError(f"Image input expects an image output path, got '{dst.suffix}'.")
        rgb = _read_image(src)
        started = time.perf_counter()
        with Upscaler(args.model, **runtime_kwargs) as upscaler:
            out = upscaler.upscale(rgb)
            backend = upscaler.backend
            unit = upscaler.compute_unit
        elapsed = time.perf_counter() - started
        _write_image(dst, out)
        payload = {
            "kind": "image",
            "input": str(src),
            "output": str(dst),
            "input_size": [int(rgb.shape[1]), int(rgb.shape[0])],
            "output_size": [int(out.shape[1]), int(out.shape[0])],
            "seconds": round(elapsed, 4),
            "backend": backend,
            "compute_unit": unit,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        elif not args.quiet:
            unit_text = f" ({unit})" if unit else ""
            print(
                f"Wrote {dst} ({out.shape[1]}x{out.shape[0]}) in {elapsed:.2f} s "
                f"on {backend}{unit_text}."
            )
        return 0

    codec = args.codec or _default_video_codec(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)

    def on_frame(done: int, total: int) -> None:
        if not args.quiet and not args.json and (done == 1 or done == total or done % 10 == 0):
            denom = f"/{total}" if total > 0 else ""
            print(f"  frame {done}{denom}", file=sys.stderr)

    result = upscale_clip(
        src,
        dst,
        args.model,
        codec=codec,
        pixel_format=args.pix_fmt,
        crf=args.crf,
        keep_audio=args.keep_audio,
        hwaccel=args.hwaccel,
        on_frame=on_frame,
        **runtime_kwargs,
    )
    payload = {
        "kind": "video",
        "input": str(src),
        "output": result.output_path,
        "frames": result.frames,
        "seconds": round(result.seconds, 4),
        "fps": round(result.fps, 3),
        "backend": result.backend,
        "compute_unit": result.compute_unit,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    elif not args.quiet:
        unit_text = f" ({result.compute_unit})" if result.compute_unit else ""
        print(
            f"Wrote {result.output_path}: {result.frames} frames in {result.seconds:.2f} s "
            f"({result.fps:.2f} fps) on {result.backend}{unit_text}."
        )
    return 0


def _synthetic_frames(count: int, height: int, width: int) -> list[np.ndarray]:
    rng = np.random.default_rng(7)
    noise = rng.integers(0, 48, size=(height, width, 3), dtype=np.int32)
    y, x = np.mgrid[0:height, 0:width]
    frames = []
    for idx in range(count):
        base = np.stack(
            [
                (x * 3 + idx * 5) % 200,
                (y * 4 + idx * 3) % 200,
                ((x + y) * 2 + idx * 7) % 200,
            ],
            axis=-1,
        )
        frames.append(np.clip(base + noise, 0, 255).astype(np.uint8))
    return frames


def _cmd_bench(args: argparse.Namespace) -> int:
    width, height = args.size
    warmup = max(1, int(args.warmup))
    measured = max(1, int(args.frames))
    samples = _synthetic_frames(warmup + measured, height, width)

    with Upscaler(
        args.model,
        neural_engine=not args.no_npu,
        precision=args.precision,
        tile_size=args.tile_size,
        halo=args.halo,
        device=args.device,
        int8=args.int8,
        expected_frames=warmup + measured,
        cache_dir=args.cache_dir,
    ) as upscaler:
        t0 = time.perf_counter()
        first = upscaler.upscale(samples[0])
        first_s = time.perf_counter() - t0
        for frame in samples[1:warmup]:
            upscaler.upscale(frame)
        timings_ms: list[float] = []
        for frame in samples[warmup:]:
            s0 = time.perf_counter()
            upscaler.upscale(frame)
            timings_ms.append((time.perf_counter() - s0) * 1000.0)
        mean_ms = sum(timings_ms) / len(timings_ms)
        median_ms = float(np.median(timings_ms))
        payload = {
            "model": Path(args.model).name,
            "architecture": upscaler.architecture,
            "scale": upscaler.scale,
            "input_size": [width, height],
            "output_size": [int(first.shape[1]), int(first.shape[0])],
            "backend": upscaler.backend,
            "compute_unit": upscaler.compute_unit,
            "warmup_frames": warmup,
            "measured_frames": measured,
            "first_frame_s": round(first_s, 3),
            "mean_ms": round(mean_ms, 2),
            "median_ms": round(median_ms, 2),
            "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
        }

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        unit_text = f" ({payload['compute_unit']})" if payload["compute_unit"] else ""
        print(
            f"{payload['model']} [{payload['architecture']} {payload['scale']}x] "
            f"{width}x{height} -> {payload['output_size'][0]}x{payload['output_size'][1]}"
        )
        print(f"  route:        {payload['backend']}{unit_text}")
        print(f"  first frame:  {payload['first_frame_s']:.3f} s")
        print(
            f"  steady state: {payload['mean_ms']:.1f} ms/frame "
            f"(median {payload['median_ms']:.1f} ms, {payload['fps']:.2f} fps over {measured} frames)"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="localsr-npu",
        description="Upscale images and videos on Apple Neural Engine, Intel Core Ultra NPU or GPU/CPU.",
    )
    parser.add_argument("--version", action="version", version=f"localsr-npu {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dev = sub.add_parser("devices", help="List detected NPUs, GPUs and CPU backends")
    p_dev.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    p_dev.set_defaults(handler=_cmd_devices)

    p_info = sub.add_parser("info", help="Inspect a Spandrel or PULSE checkpoint")
    p_info.add_argument("model", help="Path to checkpoint (.safetensors/.pth/.ckpt)")
    p_info.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    p_info.set_defaults(handler=_cmd_info)

    p_up = sub.add_parser("upscale", help="Upscale an image or SDR video clip")
    p_up.add_argument("input", help="Source image or video path")
    p_up.add_argument("output", help="Destination image or video path")
    _add_runtime_options(p_up)
    p_up.add_argument(
        "--codec", default=None, help="Video encoder (default: libx264 for MP4/MOV, ffv1 for MKV)"
    )
    p_up.add_argument("--crf", type=int, default=18, help="Video quality CRF (default: 18)")
    p_up.add_argument("--pix-fmt", default=None, help="Output video pixel format")
    p_up.add_argument(
        "--keep-audio", action="store_true", help="Copy compressed source audio streams"
    )
    p_up.add_argument(
        "--hwaccel", action="store_true", help="Use hardware video decoding when available"
    )
    p_up.add_argument("-q", "--quiet", action="store_true", help="Suppress progress output")
    p_up.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    p_up.set_defaults(handler=_cmd_upscale)

    p_bench = sub.add_parser("bench", help="Benchmark steady-state throughput on synthetic frames")
    _add_runtime_options(p_bench)
    p_bench.add_argument(
        "--size",
        type=_parse_size,
        default=(512, 512),
        help="Input frame size WIDTHxHEIGHT (default: 512x512)",
    )
    p_bench.add_argument(
        "--frames", type=int, default=8, help="Measured frames after warm-up (default: 8)"
    )
    p_bench.add_argument("--warmup", type=int, default=2, help="Warm-up frames (default: 2)")
    p_bench.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    p_bench.set_defaults(handler=_cmd_bench)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as error:  # noqa: BLE001
        print(f"localsr-npu: {error}", file=sys.stderr)
        return 1
