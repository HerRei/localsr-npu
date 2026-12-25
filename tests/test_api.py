"""The public API: frames in, frames out, on the Neural Engine where it passes the gate.

The PyTorch tests run on any OS (on the CPU); the Core ML tests need macOS on Apple silicon.
"""

import threading

import numpy as np
import pytest
import torch
from helpers import accuracy_only_gate, textured_frames, tiny_span

import localsr_npu
from localsr_npu._coreml import CORE_ML_GPU, NEURAL_ENGINE, coreml_available

needs_core_ml = pytest.mark.skipif(
    not coreml_available(), reason="Core ML needs macOS on Apple silicon with coremltools"
)
needs_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="needs the Apple GPU (MPS)"
)


@pytest.fixture
def cache(tmp_path):
    return tmp_path / "coreml"


def test_available_matches_platform_npu_backends():
    from localsr_npu._openvino import intel_npu_available

    assert localsr_npu.available() is bool(coreml_available() or intel_npu_available())


def test_devices_lists_accelerators_and_cpu():
    listed = localsr_npu.devices()
    assert listed and listed[-1].id == "cpu" and listed[-1].usable
    assert all(entry.kind in {"npu", "gpu", "cpu"} for entry in listed)


def test_the_public_names():
    assert set(localsr_npu.__all__) == {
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
    }
    assert localsr_npu.__version__ == "0.2.0"


def test_a_frame_is_upscaled_on_the_cpu(tmp_path, cache):
    frame = textured_frames(1, 30, 41)[0]
    with localsr_npu.Upscaler(tiny_span(tmp_path), device="cpu", cache_dir=cache) as upscaler:
        assert (upscaler.scale, upscaler.architecture) == (2, "SPAN")
        assert upscaler.backend == "cpu" and upscaler.compute_unit is None
        assert upscaler.precision == torch.float32
        output = upscaler.upscale(frame)
    assert output.shape == (60, 82, 3) and output.dtype == np.uint8
    assert output.flags.c_contiguous
    assert not cache.exists()


def test_cpu_tiles_match_a_single_untiled_pass(tmp_path, cache):
    """Tiles and halos must not leave seams: on the CPU, in FP32, the tiled frame equals one
    pass of the whole frame. Only the outer pixels differ, because the frame's edge is
    mirrored (as in LocalSR) where the network itself pads with zeros."""
    from localsr_npu._frames import _quantise_8bit
    from localsr_npu._model import read_checkpoint

    model = tiny_span(tmp_path)
    frame = textured_frames(1, 64, 96)[0]
    with localsr_npu.Upscaler(
        model, device="cpu", tile_size=32, halo=16, cache_dir=cache
    ) as upscaler:
        tiled = upscaler.upscale(frame).astype(int)
    network = read_checkpoint(model).model.eval()
    tensor = torch.from_numpy(frame).permute(2, 0, 1).float()[None] / 255
    with torch.no_grad():
        whole = _quantise_8bit(network(tensor)[0]).permute(1, 2, 0).numpy().astype(int)
    edge = 8  # output pixels
    np.testing.assert_array_equal(tiled[edge:-edge, edge:-edge], whole[edge:-edge, edge:-edge])
    assert tiled.shape == whole.shape == (128, 192, 3)


def test_frames_from_an_iterator_match_single_frames(tmp_path, cache):
    frames = textured_frames(3, 24, 32)
    with localsr_npu.Upscaler(tiny_span(tmp_path), device="cpu", cache_dir=cache) as upscaler:
        streamed = list(upscaler.upscale_frames(iter(frames)))
        single = [upscaler.upscale(frame) for frame in frames]
    assert len(streamed) == 3
    for first, second in zip(streamed, single, strict=True):
        np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize(
    "frame",
    [
        np.zeros((16, 16), dtype=np.uint8),
        np.zeros((16, 16, 4), dtype=np.uint8),
        np.zeros((16, 16, 3), dtype=np.float32),
    ],
    ids=["grey", "rgba", "float"],
)
def test_only_8_bit_rgb_frames_are_taken(tmp_path, cache, frame):
    with localsr_npu.Upscaler(tiny_span(tmp_path), device="cpu", cache_dir=cache) as upscaler:
        with pytest.raises(ValueError, match="H x W x 3 uint8"):
            upscaler.upscale(frame)


def test_a_closed_upscaler_refuses_work(tmp_path, cache):
    upscaler = localsr_npu.Upscaler(tiny_span(tmp_path), device="cpu", cache_dir=cache)
    upscaler.close()
    upscaler.close()  # closing twice is harmless
    with pytest.raises(RuntimeError, match="closed"):
        upscaler.upscale(textured_frames(1, 16, 16)[0])


def test_cancel_stops_the_next_frame(tmp_path, cache):
    with localsr_npu.Upscaler(tiny_span(tmp_path), device="cpu", cache_dir=cache) as upscaler:
        upscaler.cancel()
        with pytest.raises(InterruptedError):
            upscaler.upscale(textured_frames(1, 16, 16)[0])


def test_bad_arguments_fail_before_any_work(tmp_path, cache):
    model = tiny_span(tmp_path)
    with pytest.raises(FileNotFoundError):
        localsr_npu.Upscaler(tmp_path / "missing.safetensors")
    with pytest.raises(ValueError, match="precision"):
        localsr_npu.Upscaler(model, device="cpu", precision="int8", cache_dir=cache)
    with pytest.raises(ValueError, match="tile_size"):
        localsr_npu.Upscaler(model, device="cpu", tile_size=0, cache_dir=cache)
    with pytest.raises(ValueError, match="halo"):
        localsr_npu.Upscaler(model, device="cpu", halo=-1, cache_dir=cache)


def test_fp16_on_the_cpu_stays_fp32(tmp_path, cache):
    with localsr_npu.Upscaler(
        tiny_span(tmp_path), device="cpu", precision="fp16", cache_dir=cache
    ) as upscaler:
        assert upscaler.precision == torch.float32


@needs_mps
def test_the_neural_engine_can_be_turned_off(tmp_path, cache):
    with localsr_npu.Upscaler(tiny_span(tmp_path), neural_engine=False, cache_dir=cache) as up:
        up.upscale(textured_frames(1, 32, 32)[0])
        assert up.backend == "mps" and up.compute_unit is None
        # LocalSR's measured FP16 list for the Apple GPU includes SPAN.
        assert up.precision == torch.float16
    assert not cache.exists()


@needs_core_ml
def test_a_frame_is_upscaled_through_core_ml(tmp_path, cache, monkeypatch):
    accuracy_only_gate(monkeypatch)
    statuses = []
    frame = textured_frames(1, 48, 64)[0]
    with localsr_npu.Upscaler(
        tiny_span(tmp_path), cache_dir=cache, on_status=statuses.append
    ) as up:
        output = up.upscale(frame)
        assert output.shape == (96, 128, 3) and output.dtype == np.uint8
        assert output.flags.c_contiguous
        assert up.backend == ("mps+coreml" if torch.backends.mps.is_available() else "cpu+coreml")
        assert up.compute_unit in {NEURAL_ENGINE, CORE_ML_GPU}
        # The Core ML route keeps an FP32 PyTorch reference for the gate.
        assert up.precision == torch.float32
        again = up.upscale(frame)
    np.testing.assert_array_equal(output, again)
    assert any("runs on the" in status for status in statuses)
    assert list(cache.glob("SPAN-*/verdicts.json"))


@needs_core_ml
def test_a_second_upscaler_reuses_the_stored_program_and_verdict(tmp_path, cache, monkeypatch):
    accuracy_only_gate(monkeypatch)
    model = tiny_span(tmp_path)
    frame = textured_frames(1, 48, 64)[0]
    with localsr_npu.Upscaler(model, cache_dir=cache) as first:
        expected = first.upscale(frame)
        unit = first.compute_unit
    import coremltools

    def no_conversion(*_args, **_kwargs):
        raise AssertionError("the stored program should have been reused")

    monkeypatch.setattr(coremltools, "convert", no_conversion)
    with localsr_npu.Upscaler(model, cache_dir=cache) as second:
        np.testing.assert_array_equal(second.upscale(frame), expected)
        assert second.compute_unit == unit


@needs_core_ml
def test_cancel_during_core_ml_preparation_returns(tmp_path, cache, monkeypatch):
    accuracy_only_gate(monkeypatch)
    with localsr_npu.Upscaler(tiny_span(tmp_path), cache_dir=cache) as upscaler:
        timer = threading.Timer(0.05, upscaler.cancel)
        timer.start()
        with pytest.raises(InterruptedError):
            upscaler.upscale(textured_frames(1, 48, 64)[0])
        timer.join()
