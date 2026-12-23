"""Measure localsr-npu on one short clip: Core ML against PyTorch, optionally against LocalSR.

The clip is the first ``--frames`` frames of ``--source`` (or a synthetic pattern), resized
to ``--size`` and stored as lossless FFV1 RGB, so every path decodes identical pixels. Each
path writes FFV1 4:2:0 into Matroska. A warm-up run converts, compiles and gates the model
first (its time is reported); the timed runs then load the cached program.

With ``--compare-app`` the LocalSR app's own video path (``run_video_job``, as its worker
calls it) runs too, and the SHA-256 of every upscaled frame of the app must equal the
library's. That needs the app's source on PYTHONPATH and its environment; this package
never imports the app otherwise.

Every cache goes to ``--work``. Usage:

    python bench/bench.py --model 4xNomosUni_span_multijpg.pth --source clip.mp4 \
        --frames 48 --size 640x360 --runs 3 --work /tmp/npu-bench --json result.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path


def private_caches(work: Path) -> None:
    for name, leaf in (
        ("LOCALSR_COREML_CACHE", "coreml-cache"),
        ("LOCALSR_SPEED_TABLE", "speeds.json"),
        ("LOCALSR_PROBE_CACHE", "media-runtime.json"),
        ("LOCALSR_ONNX_GATE_CACHE", "gpu-checks"),
        ("LOCALSR_WORK_DIR", "scratch"),
    ):
        os.environ[name] = str(work / leaf)


def _resize(rgb, width: int, height: int):
    """Area-average resize (OpenCV when installed, else swscale's area filter)."""
    try:
        import cv2
    except ImportError:
        import av

        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        return frame.reformat(width=width, height=height, interpolation="AREA").to_ndarray()
    return cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)


def make_source(path: Path, source: str | None, frames: int, size: tuple[int, int]) -> Path:
    """The first ``frames`` frames of ``source`` (or a synthetic pattern), resized to
    ``size`` and stored as lossless FFV1 RGB, so every path decodes identical pixels."""
    import av
    import numpy as np

    import localsr_npu

    width, height = size
    if source:
        pictures = []
        for rgb in localsr_npu.read_frames(source):
            pictures.append(_resize(rgb, width, height))
            if len(pictures) == frames:
                break
    else:
        rng = np.random.default_rng(3)
        noise = rng.integers(0, 40, size=(height, width, 3), dtype=np.int32)
        y, x = np.mgrid[0:height, 0:width]
        pictures = [
            np.clip(
                np.stack([(x + 4 * i) % 220, (y + 2 * i) % 220, (x + y + 6 * i) % 220], -1) + noise,
                0,
                255,
            ).astype(np.uint8)
            for i in range(frames)
        ]
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=24)
        stream.width, stream.height, stream.pix_fmt = width, height, "bgr0"
        stream.time_base = Fraction(1, 24)
        for index, rgb in enumerate(pictures):
            picture = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
            picture.pts = index
            for packet in stream.encode(picture):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def digest(rgb) -> str:
    import numpy as np

    return hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()


def run_app(clip: Path, model: Path, output: Path, *, neural_engine: bool = True) -> dict:
    from localsr.core.inference import InferenceEngine
    from localsr.core.model_adapter import ModelAdapter
    from localsr.core.video_pipeline import VideoJobConfig, run_video_job

    import localsr_npu

    hashes: list[str] = []
    route: dict = {}

    def keep(_index, _total, rgb) -> None:
        hashes.append(digest(rgb))
        if not route:
            # Read while the model is loaded: the job releases it after the last frame.
            model_object = engine.active_model
            route["backend"] = engine.active_backend_id
            route["unit"] = getattr(getattr(model_object, "model", None), "active_unit", None)

    started = time.perf_counter()
    adapter = ModelAdapter()
    engine = InferenceEngine(adapter)
    engine.neural_engine_enabled = neural_engine
    result = run_video_job(
        VideoJobConfig(
            video_path=str(clip),
            model_path=str(model),
            output_video_path=str(output),
            model_info=adapter.inspect(str(model)),
            device_str="mps",
            precision_str=localsr_npu.Upscaler.DEFAULT_PRECISION,
            tile_size=localsr_npu.Upscaler.DEFAULT_TILE_SIZE,
            halo=localsr_npu.Upscaler.DEFAULT_HALO,
            safe_memory=False,
            container="mkv",
            video_codec="ffv1",
        ),
        engine,
        threading.Event(),
        enhanced_frame_cb=keep,
    )
    engine.release_all()
    seconds = time.perf_counter() - started
    return {
        "path": "app",
        "seconds": seconds,
        "frames": result.frames_processed,
        "fps": result.frames_processed / seconds,
        "backend": route.get("backend"),
        "compute_unit": route.get("unit"),
        "hashes": hashes,
    }


def run_library(clip: Path, model: Path, output: Path, cache: Path, **options) -> dict:
    import localsr_npu

    started = time.perf_counter()
    result = localsr_npu.upscale_clip(clip, output, model, cache_dir=cache, **options)
    seconds = time.perf_counter() - started
    return {
        "path": "library",
        "seconds": seconds,
        "frames": result.frames,
        "fps": result.frames / seconds,
        "backend": result.backend,
        "compute_unit": result.compute_unit,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--source", help="a video to cut the clip from (default: synthetic)")
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--size", default="640x360")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--compare-app", action="store_true", help="also run LocalSR's path")
    parser.add_argument("--keep", action="store_true", help="keep the work folder")
    args = parser.parse_args()

    args.work.mkdir(parents=True, exist_ok=True)
    private_caches(args.work)
    cache = args.work / "library-coreml"
    width, height = (int(v) for v in args.size.lower().split("x"))

    import localsr_npu

    if not localsr_npu.available():
        print("Core ML is not available here.", file=sys.stderr)
        return 2
    clip = make_source(args.work / "source.mkv", args.source, args.frames, (width, height))

    # Warm up: convert, compile and gate once (the timed runs load the cached program).
    warm = time.perf_counter()
    localsr_npu.upscale_clip(clip, args.work / "warm.mkv", args.model, cache_dir=cache)
    warm_seconds = time.perf_counter() - warm
    if args.compare_app:
        run_app(clip, args.model, args.work / "app-warm.mkv")

    paths = ("library", "pytorch")
    if args.compare_app:
        # LocalSR on Core ML, and LocalSR with its Neural Engine setting off (its own PyTorch
        # kernels, which this package does not carry).
        paths = ("app", "library", "app-pytorch", "pytorch")
    runs: list[dict] = []
    for index in range(args.runs):
        # Rotate the order so no path always runs on a warmer chip.
        order = paths[index % len(paths) :] + paths[: index % len(paths)]
        for which in order:
            output = args.work / f"{which}-{index}.mkv"
            if which == "app":
                runs.append(run_app(clip, args.model, output))
            elif which == "app-pytorch":
                run = run_app(clip, args.model, output, neural_engine=False)
                run["path"] = "app-pytorch"
                runs.append(run)
            elif which == "library":
                runs.append(run_library(clip, args.model, output, cache, pixel_format="yuv420p"))
            else:
                run = run_library(
                    clip, args.model, output, cache, pixel_format="yuv420p", neural_engine=False
                )
                run["path"] = "pytorch"
                runs.append(run)
            output.unlink(missing_ok=True)

    def median(path: str) -> float:
        values = sorted(run["fps"] for run in runs if run["path"] == path)
        return values[len(values) // 2]

    summary = {
        "machine": platform.machine(),
        "macos": platform.mac_ver()[0],
        "localsr_npu": localsr_npu.__version__,
        "model": args.model.name,
        "clip": {
            "frames": args.frames,
            "size": [width, height],
            "source": Path(args.source).name if args.source else None,
        },
        "warmup_seconds": warm_seconds,
        "runs": [{k: v for k, v in run.items() if k != "hashes"} for run in runs],
        "median_fps": {path: median(path) for path in paths},
    }
    identical = True
    if args.compare_app:
        # Correctness: the library's frames, kept lossless, against the app's frames.
        exact = localsr_npu.upscale_clip(
            clip, args.work / "library-rgb.mkv", args.model, cache_dir=cache
        )
        library_hashes = [digest(rgb) for rgb in localsr_npu.read_frames(exact.output_path)]
        app_hashes = next(run["hashes"] for run in runs if run["path"] == "app")
        same_everywhere = all(run["hashes"] == app_hashes for run in runs if run["path"] == "app")
        matching = sum(a == b for a, b in zip(app_hashes, library_hashes, strict=False))
        summary.update(
            frames_compared=len(app_hashes),
            frames_identical=matching,
            frame_counts_equal=len(app_hashes) == len(library_hashes),
            app_runs_agree=same_everywhere,
        )
        identical = matching == len(app_hashes) == len(library_hashes) and same_everywhere
        # For information only: the PyTorch routes may differ, because LocalSR runs its own
        # PyTorch kernels there.
        torch_exact = localsr_npu.upscale_clip(
            clip, args.work / "pytorch-rgb.mkv", args.model, cache_dir=cache, neural_engine=False
        )
        torch_hashes = [digest(rgb) for rgb in localsr_npu.read_frames(torch_exact.output_path)]
        app_torch = next(run["hashes"] for run in runs if run["path"] == "app-pytorch")
        summary["pytorch_frames_identical_to_app_pytorch"] = sum(
            a == b for a, b in zip(app_torch, torch_hashes, strict=False)
        )
    print(json.dumps(summary, indent=2))
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2) + "\n")
    if not args.keep:
        shutil.rmtree(args.work, ignore_errors=True)
    return 0 if identical else 1


if __name__ == "__main__":
    raise SystemExit(main())
