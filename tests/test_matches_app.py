"""The library's frames equal LocalSR's own video path, frame for frame, byte for byte.

These tests import the LocalSR app, which this package never does. They run only when the
app's source is importable, for example from a LocalSR checkout with its environment:

    PYTHONPATH=/path/to/LocalSR/src:src /path/to/LocalSR/venv/bin/python -m pytest \
        tests/test_matches_app.py

Everywhere else they are skipped.
"""

from __future__ import annotations

import importlib.util
import threading

import numpy as np
import pytest
from helpers import (
    accuracy_only_gate,
    textured_frames,
    tiny_esrgan,
    tiny_pulse,
    tiny_span,
    write_lossless_clip,
)

import localsr_npu
from localsr_npu import _coreml
from localsr_npu._model import describe, read_checkpoint

pytestmark = [
    pytest.mark.app,
    pytest.mark.skipif(
        importlib.util.find_spec("localsr") is None,
        reason="needs the LocalSR app's source on PYTHONPATH (see this file's docstring)",
    ),
    pytest.mark.skipif(not localsr_npu.available(), reason="needs Core ML on Apple silicon"),
]


@pytest.fixture(autouse=True)
def app_caches(monkeypatch, tmp_path):
    """The app's caches go to the test's own folder, as in LocalSR's own tests."""
    monkeypatch.setenv("LOCALSR_COREML_CACHE", str(tmp_path / "app-coreml"))
    monkeypatch.setenv("LOCALSR_SPEED_TABLE", str(tmp_path / "speeds.json"))
    monkeypatch.setenv("LOCALSR_PROBE_CACHE", str(tmp_path / "media-runtime.json"))
    monkeypatch.setenv("LOCALSR_ONNX_GATE_CACHE", str(tmp_path / "gpu-checks"))
    monkeypatch.setenv("LOCALSR_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("LOCALSR_DISK_RESERVE_BYTES", "0")
    monkeypatch.setenv("LOCALSR_ALLOW_UNVERIFIED_CHECKPOINTS", "1")


def accuracy_only_gates(monkeypatch) -> None:
    """Both gates decide on accuracy alone: a tiny network's timings mean nothing."""
    from localsr.core import coreml_runtime

    accuracy_only_gate(monkeypatch)
    monkeypatch.setattr(
        coreml_runtime._CoreMLImage,
        "_time",
        staticmethod(lambda function, synchronize=None, repeats=2, warm=False: 1.0),
    )


def app_frames(clip, model, output, *, neural_engine=True) -> tuple[list[np.ndarray], dict]:
    """Run the clip through run_video_job as the app's worker does, keeping each final frame
    and the route the first frame ran on."""
    from localsr.core.inference import InferenceEngine
    from localsr.core.model_adapter import ModelAdapter
    from localsr.core.video_pipeline import VideoJobConfig, run_video_job

    adapter = ModelAdapter()
    engine = InferenceEngine(adapter)
    engine.neural_engine_enabled = neural_engine
    frames: list[np.ndarray] = []
    route: dict = {}

    def keep(_index, _total, rgb) -> None:
        frames.append(np.array(rgb, copy=True))
        if not route:
            route["backend"] = engine.active_backend_id
            route["unit"] = getattr(
                getattr(engine.active_model, "model", None), "active_unit", None
            )

    run_video_job(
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
    return frames, route


def assert_same_frames(expected, produced, shape) -> None:
    assert len(expected) == len(produced) > 0
    for index, (app, library) in enumerate(zip(expected, produced, strict=True)):
        assert app.shape == library.shape == shape, index
        np.testing.assert_array_equal(library, app, err_msg=f"frame {index}")


@pytest.mark.parametrize(
    ("make_model", "size", "unit_route"),
    [
        (tiny_span, (48, 64), "whole frame"),
        (tiny_span, (300, 520), "whole frame, several tile widths"),
        (tiny_esrgan, (300, 520), "tiles"),
        (tiny_pulse, (120, 280), "tiles"),
    ],
    ids=["span-small", "span-wide", "esrgan-x2-tiles", "pulse-x4-tiles"],
)
def test_upscale_clip_matches_the_apps_video_path(
    tmp_path, monkeypatch, make_model, size, unit_route
):
    accuracy_only_gates(monkeypatch)
    model = make_model(tmp_path)
    height, width = size
    clip = write_lossless_clip(tmp_path / "clip.mkv", textured_frames(4, height, width))

    expected, route = app_frames(clip, model, tmp_path / "app.mkv")
    result = localsr_npu.upscale_clip(
        clip, tmp_path / "library.mkv", model, cache_dir=tmp_path / "library-coreml"
    )
    written = list(localsr_npu.read_frames(result.output_path))

    assert route["backend"] == result.backend == "mps+coreml", unit_route
    assert result.compute_unit == route["unit"]
    assert result.compute_unit in {_coreml.NEURAL_ENGINE, _coreml.CORE_ML_GPU}
    scale = describe(read_checkpoint(model), model.name).scale
    assert_same_frames(expected, written, (height * scale, width * scale, 3))


def test_the_frame_api_matches_the_apps_video_path(tmp_path, monkeypatch):
    accuracy_only_gates(monkeypatch)
    model = tiny_span(tmp_path)
    source = textured_frames(4, 48, 64)
    clip = write_lossless_clip(tmp_path / "clip.mkv", source)

    expected, _ = app_frames(clip, model, tmp_path / "app.mkv")
    with localsr_npu.Upscaler(model, cache_dir=tmp_path / "library-coreml") as upscaler:
        produced = list(upscaler.upscale_frames(source))
    assert_same_frames(expected, produced, (96, 128, 3))


def test_the_decoder_matches_the_apps_decoder_on_lossless_rgb(tmp_path):
    from localsr.core.video_io import decode_timed_frames

    clip = write_lossless_clip(tmp_path / "clip.mkv", textured_frames(5, 36, 52))
    app = [frame.rgb for frame in decode_timed_frames(str(clip))]
    library = list(localsr_npu.read_frames(clip))
    assert_same_frames(app, library, (36, 52, 3))


def write_yuv_clip(path, frames, *, colorspace=None, fps=24):
    """H.264 4:2:0, optionally tagged with a colour matrix."""
    import av

    height, width = frames[0].shape[:2]
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.options = {"crf": "18"}
        if colorspace is not None:
            stream.codec_context.colorspace = colorspace
            stream.codec_context.color_range = 1
        for index, rgb in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = index
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


@pytest.mark.parametrize(
    ("size", "colorspace"),
    [((360, 640), None), ((720, 1280), None), ((360, 640), 1)],
    ids=["sd-untagged", "hd-untagged", "sd-tagged-bt709"],
)
def test_the_decoder_matches_the_apps_decoder_on_h264(tmp_path, size, colorspace):
    from localsr.core.video_io import decode_timed_frames

    height, width = size
    clip = write_yuv_clip(
        tmp_path / "clip.mp4", textured_frames(3, height, width), colorspace=colorspace
    )
    app = [frame.rgb for frame in decode_timed_frames(str(clip))]
    library = list(localsr_npu.read_frames(clip))
    assert_same_frames(app, library, (height, width, 3))


@pytest.mark.parametrize("make_model", [tiny_span, tiny_pulse, tiny_esrgan])
def test_the_pytorch_route_matches_the_apps_on_these_networks(tmp_path, make_model):
    """Without Core ML both run PyTorch on the Apple GPU. LocalSR adds its own PyTorch
    kernels there, which this package does not carry; on these networks the bytes agree."""
    model = make_model(tmp_path)
    clip = write_lossless_clip(tmp_path / "clip.mkv", textured_frames(3, 300, 520))
    expected, route = app_frames(clip, model, tmp_path / "app.mkv", neural_engine=False)
    with localsr_npu.Upscaler(model, neural_engine=False) as upscaler:
        produced = [upscaler.upscale(frame) for frame in localsr_npu.read_frames(clip)]
        assert route["backend"] == upscaler.backend == "mps"
    scale = describe(read_checkpoint(model), model.name).scale
    assert_same_frames(expected, produced, (300 * scale, 520 * scale, 3))
