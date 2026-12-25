"""Core ML backend: fixed tile windows, the gate and fallbacks, and real conversions.

Ported from LocalSR's ``tests/test_coreml_runtime.py`` (0.8.0) with the module names of this
package. Tests of routes this package does not have (photo batch lanes, the benchmark gate,
RealESRGAN Compact's scoped route, PULSE whole frames, the faces checkpoint, the force and
disable switches, the app's PyTorch kernels and its engine) are not ported.
"""

import importlib.util
import json
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import spandrel
import torch
import torch.nn.functional as F
from fakes import FakeProgram, FakeRunner, tiny_descriptor

from localsr_npu import _coreml as coreml_runtime
from localsr_npu import _preparation as preparation
from localsr_npu._coreml import (
    CORE_ML_GPU,
    NEURAL_ENGINE,
    CoreMLImageDescriptor,
    coreml_available,
)
from localsr_npu._frames import fixed_window as _fixed_window
from localsr_npu._frames import generate_tiles


def image(height=30, width=40):
    y, x = torch.meshgrid(torch.linspace(0, 1, height), torch.linspace(0, 1, width), indexing="ij")
    return torch.stack([x, y, (x * 3 + y * 5) % 1])


def regular_input(img, tile):
    """The halo-padded input LocalSR builds on its regular grid."""
    region = img[
        :, tile.halo_y : tile.halo_y + tile.halo_h, tile.halo_x : tile.halo_x + tile.halo_w
    ]
    pads = (tile.pad_left, tile.pad_right, tile.pad_top, tile.pad_bottom)
    return F.pad(region, pads, mode="reflect") if any(pads) else region


def test_fixed_window_matches_the_regular_grid_for_full_tiles():
    img = image(64, 64)
    for tile in generate_tiles(64, 64, 16, 4, 2):
        window, top, left = _fixed_window(img, tile, (24, 24))
        assert (top, left) == (4, 4)
        torch.testing.assert_close(window, regular_input(img, tile), rtol=0, atol=0)


def test_fixed_window_fills_edge_tiles_with_real_pixels():
    img = image(30, 40)
    for tile in generate_tiles(40, 30, 16, 4, 2):
        window, top, left = _fixed_window(img, tile, (32, 32))
        assert window.shape == (3, 32, 32)
        core = window[:, top : top + tile.core_h, left : left + tile.core_w]
        expected = img[
            :, tile.core_y : tile.core_y + tile.core_h, tile.core_x : tile.core_x + tile.core_w
        ]
        torch.testing.assert_close(core, expected, rtol=0, atol=0)
        # The core keeps at least the halo of context on every side.
        assert top >= 4 and left >= 4
        assert 32 - top - tile.core_h >= 4 and 32 - left - tile.core_w >= 4


@pytest.mark.parametrize("size", [(41, 37), (42, 38)])
def test_fixed_window_keeps_shuffle_phase_on_partial_edges(size):
    width, height = size
    img = image(height, width)
    for tile in generate_tiles(width, height, 16, 4, 2):
        window, top, left = _fixed_window(img, tile, (24, 24), phase=2)
        assert (top - 4) % 2 == 0 and (left - 4) % 2 == 0
        assert top >= 4 and left >= 4
        assert 24 - top - tile.core_h >= 4 and 24 - left - tile.core_w >= 4
        torch.testing.assert_close(
            window[:, top : top + tile.core_h, left : left + tile.core_w],
            img[
                :, tile.core_y : tile.core_y + tile.core_h, tile.core_x : tile.core_x + tile.core_w
            ],
            rtol=0,
            atol=0,
        )
        if tile.core_w == tile.core_h == 16:
            old, old_top, old_left = _fixed_window(img, tile, (24, 24))
            assert (top, left) == (old_top, old_left)
            torch.testing.assert_close(window, old, rtol=0, atol=0)


def test_fixed_window_pads_an_image_smaller_than_the_window():
    img = image(10, 12)
    tile = next(generate_tiles(12, 10, 16, 4, 1))
    window, top, left = _fixed_window(img, tile, (32, 32))
    assert window.shape == (3, 32, 32) and (top, left) == (4, 4)
    torch.testing.assert_close(window[:, 4:14, 4:16], img, rtol=0, atol=0)
    # LocalSR's reflected halo at the border, then replicated fill.
    torch.testing.assert_close(window[:, 4:14, 0:4], img[:, :, 1:5].flip(-1), rtol=0, atol=0)
    torch.testing.assert_close(window[:, 4:14, 31], window[:, 4:14, 19], rtol=0, atol=0)


def test_fixed_window_refuses_a_tile_larger_than_the_window():
    tile = next(generate_tiles(64, 64, 32, 8, 1))
    assert _fixed_window(image(64, 64), tile, (40, 40)) is None


def run(descriptor, side_tile=16, halo=4):
    descriptor.prepare_tiles(side_tile, halo)
    return descriptor(image(20, 20)[None])


def padded_reference(original, sample, shape):
    """What a fixed-shape program computes when called directly on a smaller input."""
    shape = shape if isinstance(shape, tuple) else (shape, shape)
    height, width = sample.shape[-2:]
    padded = F.pad(sample, (0, shape[1] - width, 0, shape[0] - height), mode="replicate")
    return original(padded)[..., : height * original.scale, : width * original.scale]


def test_matching_core_ml_is_accepted_stored_and_reused(fake_coreml):
    messages = []
    converted = CoreMLImageDescriptor(
        fake_coreml.original, units=(NEURAL_ENGINE, CORE_ML_GPU), identity="abc"
    )
    converted.set_status_callback(messages.append)
    first = run(converted)
    second = run(converted)
    expected = padded_reference(fake_coreml.original, image(20, 20)[None], 32)
    torch.testing.assert_close(first, expected)
    torch.testing.assert_close(second, expected)
    assert converted.model.active_unit == NEURAL_ENGINE
    assert converted.fixed_input_shape == (32, 32)
    verdict = FakeProgram.stores[("abc", (32, 32))][NEURAL_ENGINE]
    assert verdict["accepted"] and verdict["psnr"] is None  # identical output
    assert any("runs on the Neural Engine" in message for message in messages)
    # A second wrapper (a later job) trusts the stored verdict: no second gate.
    again = CoreMLImageDescriptor(fake_coreml.original, units=(NEURAL_ENGINE,), identity="abc")
    run(again)
    assert fake_coreml.runners[-1].calls == 1


def test_mismatch_falls_through_to_the_next_unit_then_pytorch(fake_coreml):
    fake_coreml.behaviours.update({NEURAL_ENGINE: "garbage", CORE_ML_GPU: "garbage"})
    converted = CoreMLImageDescriptor(
        fake_coreml.original, units=(NEURAL_ENGINE, CORE_ML_GPU), identity="def"
    )
    output = run(converted)
    torch.testing.assert_close(output, fake_coreml.original(image(20, 20)[None]))
    verdicts = FakeProgram.stores[("def", (32, 32))]
    assert not verdicts[NEURAL_ENGINE]["accepted"] and not verdicts[CORE_ML_GPU]["accepted"]
    assert converted.model.active_unit is None
    # Once ruled out, tiles go back to LocalSR's regular grid and the GPU.
    assert converted.fixed_input_shape is None and converted.input_device is None


def test_a_tile_without_detail_does_not_decide_the_gate(fake_coreml):
    # RealPLKSR HFA2k in FP16 matches FP32 at 64-76 dB on blank tiles but returns
    # non-finite or 6-15 dB output on manga pages (#97). The verdict is kept for later
    # jobs, so a blank first tile (page margin, sky) must not accept the program.
    fake_coreml.behaviours[CORE_ML_GPU] = "flat-only"
    converted = CoreMLImageDescriptor(fake_coreml.original, units=(CORE_ML_GPU,), identity="flat")
    converted.prepare_tiles(16, 4)
    blank = torch.full((1, 3, 20, 20), 0.97)
    torch.testing.assert_close(converted(blank), padded_reference(fake_coreml.original, blank, 32))
    assert not FakeProgram.stores.get(("flat", (32, 32)))
    detailed = image(20, 20)[None]
    torch.testing.assert_close(converted(detailed), fake_coreml.original(detailed))
    assert not FakeProgram.stores[("flat", (32, 32))][CORE_ML_GPU]["accepted"]
    assert converted.model.active_unit is None


def test_gpu_unit_is_used_when_the_neural_engine_does_not_match(fake_coreml):
    fake_coreml.behaviours[NEURAL_ENGINE] = "garbage"
    converted = CoreMLImageDescriptor(
        fake_coreml.original, units=(NEURAL_ENGINE, CORE_ML_GPU), identity="ghi"
    )
    run(converted)
    assert converted.model.active_unit == CORE_ML_GPU


def test_slower_core_ml_keeps_pytorch(fake_coreml, monkeypatch):
    timings = iter([100.0, 10.0])  # Core ML, then PyTorch
    monkeypatch.setattr(
        coreml_runtime._CoreMLImage,
        "_time",
        staticmethod(lambda function, synchronize=None, repeats=2: next(timings)),
    )
    converted = CoreMLImageDescriptor(fake_coreml.original, units=(NEURAL_ENGINE,), identity="jk")
    run(converted)
    verdict = FakeProgram.stores[("jk", (32, 32))][NEURAL_ENGINE]
    assert verdict == {**verdict, "accepted": False, "reason": "slower than PyTorch"}
    assert converted.model.active_unit is None


def test_conversion_failure_rules_out_every_unit_once(fake_coreml, monkeypatch):
    FakeProgram.fail_conversion = True

    class Missing:
        def __truediv__(self, _name):
            return SimpleNamespace(exists=lambda: False)

    original_program = coreml_runtime._Program

    def program(*args):
        value = original_program(*args)
        value.compiled = Missing()
        return value

    monkeypatch.setattr(coreml_runtime, "_Program", program)
    converted = CoreMLImageDescriptor(
        fake_coreml.original, units=(NEURAL_ENGINE, CORE_ML_GPU), identity="lm"
    )
    output = run(converted)
    torch.testing.assert_close(output, fake_coreml.original(image(20, 20)[None]))
    assert FakeProgram.conversions == 1
    assert set(FakeProgram.stores[("lm", (32, 32))]) == {NEURAL_ENGINE, CORE_ML_GPU}


def test_runtime_errors_and_compile_timeouts_fall_back(fake_coreml):
    fake_coreml.behaviours.update({NEURAL_ENGINE: "raise", CORE_ML_GPU: "raise"})
    converted = CoreMLImageDescriptor(
        fake_coreml.original, units=(NEURAL_ENGINE, CORE_ML_GPU), identity="no"
    )
    output = run(converted)
    torch.testing.assert_close(output, fake_coreml.original(image(20, 20)[None]))
    verdicts = FakeProgram.stores[("no", (32, 32))]
    assert "ANE error" in verdicts[CORE_ML_GPU]["reason"]


def test_tiles_larger_than_the_prepared_shape_use_pytorch(fake_coreml):
    converted = CoreMLImageDescriptor(fake_coreml.original, units=(NEURAL_ENGINE,), identity="pq")
    converted.prepare_tiles(8, 2)  # 12 px rounds up to a 16 px program
    output = converted(image(20, 20)[None])
    torch.testing.assert_close(output, fake_coreml.original(image(20, 20)[None]))
    assert fake_coreml.runners == []


def test_a_broken_coremltools_falls_back_instead_of_failing(fake_coreml, monkeypatch):
    def broken(*_args):
        raise ImportError("libcoremlpython missing")

    monkeypatch.setattr(coreml_runtime, "_Program", broken)
    converted = CoreMLImageDescriptor(fake_coreml.original, units=(NEURAL_ENGINE,), identity="b")
    assert converted.fixed_input_shape is None
    torch.testing.assert_close(run(converted), fake_coreml.original(image(20, 20)[None]))
    assert fake_coreml.runners == []


def test_realesrgan_keeps_pytorch_above_its_measured_size(fake_coreml):
    converted = CoreMLImageDescriptor(
        tiny_descriptor("ESRGAN"), units=(NEURAL_ENGINE,), identity="big"
    )
    converted.prepare_tiles(512, 32)  # 576 px
    assert converted.fixed_input_shape is None
    converted = CoreMLImageDescriptor(
        tiny_descriptor("ESRGAN"), units=(NEURAL_ENGINE,), identity="ok"
    )
    converted.prepare_tiles(512, 16)  # 544 px
    assert converted.fixed_input_shape == (544, 544)


def test_spans_whole_frames_get_their_own_rectangular_program(fake_coreml):
    converted = CoreMLImageDescriptor(fake_coreml.original, units=(NEURAL_ENGINE,), identity="wf")
    assert converted.whole_frame_shape(20, 30, 4) == (32, 48)
    assert converted.whole_frame_shape(2000, 2000, 16) is None  # beyond SPAN's limit
    converted.prepare_tiles(16, 4, frame=(20, 30))
    assert converted.fixed_input_shape == (32, 48)
    sample = image(20, 30)[None]
    torch.testing.assert_close(
        converted(sample), padded_reference(fake_coreml.original, sample, (32, 48))
    )
    esrgan = CoreMLImageDescriptor(tiny_descriptor("ESRGAN"), units=(NEURAL_ENGINE,), identity="e")
    assert esrgan.whole_frame_shape(20, 30, 4) is None


def test_whole_frame_compile_needs_free_disk_and_otherwise_falls_back_to_tiles(
    fake_coreml, monkeypatch
):
    """A 1080p SPAN compile took ~6.6 GB of temporary space (QA 0.3.8 F5)."""
    converted = CoreMLImageDescriptor(fake_coreml.original, units=(NEURAL_ENGINE,), identity="wf")
    messages = []
    converted.model.status_callback = messages.append
    state = converted.model._state((1088, 1920))
    state["program"].compiled = type(
        "Missing", (), {"__truediv__": lambda self, name: SimpleNamespace(exists=lambda: False)}
    )()
    free = {"bytes": 4 * 1024**3}
    monkeypatch.setattr(
        coreml_runtime.shutil,
        "disk_usage",
        lambda path: SimpleNamespace(total=0, used=0, free=free["bytes"]),
    )
    assert converted.whole_frame_shape(1080, 1920, 0) is None
    assert any("free disk space" in message for message in messages)
    free["bytes"] = 40 * 1024**3
    assert converted.whole_frame_shape(1080, 1920, 0) == (1088, 1920)
    # A program that is already compiled needs no space.
    free["bytes"] = 1
    state["program"].compiled = type(
        "Done", (), {"__truediv__": lambda self, name: SimpleNamespace(exists=lambda: True)}
    )()
    assert converted.whole_frame_shape(1080, 1920, 0) == (1088, 1920)


def test_cancellation_stops_before_core_ml_runs(fake_coreml):
    converted = CoreMLImageDescriptor(fake_coreml.original, units=(NEURAL_ENGINE,), identity="rs")
    cancelled = threading.Event()
    cancelled.set()
    converted.set_cancel_event(cancelled)
    with pytest.raises(InterruptedError):
        run(converted)


def test_native_runner_view_handles_non_monotonic_strides():
    import ctypes

    import numpy as np

    # Shape (1, 3, 4, 5) stored channels-last in memory: batch stride (20) < 3 * channel stride!
    # Total span is 1 + 0*20 + 2*1 + 3*15 + 4*3 = 60 floats (240 bytes), whereas strides[0]*shape[0] is only 20 floats!
    backing = (ctypes.c_float * 60)(*range(60))

    class Ptr:
        def as_buffer(self, byte_count):
            assert byte_count == 60 * 4
            return memoryview(backing).cast("B")[:byte_count]

    fake_array = SimpleNamespace(
        shape=lambda: [1, 3, 4, 5],
        strides=lambda: [20, 1, 15, 3],
        dataPointer=lambda: Ptr(),
    )
    arr = coreml_runtime._NativeRunner._view(fake_array, np.float32)
    assert arr.shape == (1, 3, 4, 5)
    assert float(arr[0, 2, 3, 4]) == 59.0


def test_program_install_replaces_cleanly_when_directory_already_exists(tmp_path, monkeypatch):
    monkeypatch.setitem(
        __import__("sys").modules, "coremltools", SimpleNamespace(__version__="9.0")
    )
    program = coreml_runtime._Program(tmp_path, "SPAN", "abc", (32, 32))
    # Simulate an earlier timeout having created program.directory for verdicts.json.
    program.directory.mkdir(parents=True)
    program.verdicts_path.write_text("{}")
    staging = tmp_path / ".staging-test"
    bundle = staging / "model.mlmodelc"
    bundle.mkdir(parents=True)
    (bundle / "coremldata.bin").write_bytes(b"ok")
    program._install(staging)
    assert (program.compiled / "coremldata.bin").read_bytes() == b"ok"
    assert not (program.compiled / "model.mlmodelc").exists()


def test_background_compile_whole_frame_span_activates_whole_frame_next(tmp_path, monkeypatch):
    from localsr_npu._frames import process_frame
    from localsr_npu._model import describe

    desc = tiny_descriptor("SPAN")
    info = describe(desc, "tiny_span.safetensors")
    bg_shapes = []

    class BgProgram(FakeProgram):
        def __init__(self, root, architecture, identity, shape):
            super().__init__(root, architecture, identity, shape)
            self.compiled = tmp_path / f"{shape[0]}x{shape[1]}.mlmodelc"

        def compile_in_child(self, source, input_channels):
            bg_shapes.append(self.shape)
            self.compiled.mkdir(parents=True, exist_ok=True)
            (self.compiled / "coremldata.bin").write_bytes(b"ok")

    monkeypatch.setattr(coreml_runtime, "_Program", BgProgram)
    monkeypatch.setattr(
        coreml_runtime,
        "_load_compiled",
        lambda path, unit: FakeRunner(unit, "match", lambda x: desc.model(x).detach()),
    )
    monkeypatch.setattr(
        coreml_runtime._CoreMLImage,
        "_time",
        staticmethod(lambda function, synchronize=None, repeats=2, warm=False: 1.0),
    )
    monkeypatch.setattr(coreml_runtime, "start_in_background", lambda slot, work: (work(), True)[1])

    wrapped = CoreMLImageDescriptor(
        desc, units=(NEURAL_ENGINE,), identity="bg-span", cache_dir=tmp_path
    )
    frame = image(48, 64)
    cancel = threading.Event()
    # Frame 1: runs on PyTorch while compiling the whole-frame (80, 96) program in background.
    out1 = process_frame(
        frame,
        wrapped,
        info,
        torch.device("cpu"),
        torch.float32,
        tile_size=256,
        halo=16,
        cancel_event=cancel,
        whole_frame=True,
        torch_route=False,
        background_compile=True,
    )
    assert out1.shape == (96, 128, 3)
    assert bg_shapes == [(80, 96)]
    assert wrapped.active_unit is None

    # Frame 2: immediately picks up the compiled whole-frame (80, 96) program on NEURAL_ENGINE!
    out2 = process_frame(
        frame,
        wrapped,
        info,
        torch.device("cpu"),
        torch.float32,
        tile_size=256,
        halo=16,
        cancel_event=cancel,
        whole_frame=True,
        torch_route=False,
        background_compile=True,
    )
    assert out2.shape == (96, 128, 3)
    assert wrapped.active_unit == NEURAL_ENGINE
    assert bg_shapes == [(80, 96)]


@pytest.mark.skipif(not coreml_available(), reason="needs Core ML on Apple silicon")
def test_real_conversion_runs_and_matches_pytorch(tmp_path, monkeypatch):
    from spandrel.architectures.SPAN import SPAN

    monkeypatch.setattr(coreml_runtime, "default_cache_directory", lambda: tmp_path)
    # Decide on accuracy alone; tiny CPU models make timing meaningless.
    monkeypatch.setattr(
        coreml_runtime._CoreMLImage,
        "_time",
        staticmethod(lambda function, synchronize=None, repeats=2: 1.0),
    )
    torch.manual_seed(0)
    network = SPAN(num_in_ch=3, num_out_ch=3, feature_channels=8, upscale=2).eval()
    with torch.no_grad():
        # Untrained SPAN weights produce values far outside [0, 1], which the
        # gate treats as an unstable reference; shrink them like a real model.
        for parameter in network.parameters():
            parameter.mul_(0.3)
    original = spandrel.ModelLoader().load_from_state_dict(network.state_dict()).eval()
    assert original.architecture.name == "SPAN"
    converted = CoreMLImageDescriptor(original, units=(NEURAL_ENGINE, CORE_ML_GPU), identity="t")
    sample = image(24, 24)[None]
    converted.prepare_tiles(16, 4)
    output = converted(sample)
    expected = padded_reference(original, sample, 32)
    assert output.shape == expected.shape == (1, 3, 48, 48)
    error = float(torch.mean((output.clamp(0, 1) - expected.clamp(0, 1)) ** 2))
    assert error < 1e-4
    verdicts = json.loads(next(tmp_path.glob("SPAN-*/verdicts.json")).read_text())
    assert verdicts[next(iter(verdicts))]["accepted"]
    if importlib.util.find_spec("CoreML") is not None:
        # Predictions go through PyObjC, which releases the GIL.
        state = next(iter(converted.model.states.values()))
        assert isinstance(state["runner"], coreml_runtime._NativeRunner)
    assert converted.model.active_unit in {NEURAL_ENGINE, CORE_ML_GPU}


@pytest.mark.skipif(not coreml_available(), reason="needs Core ML on Apple silicon")
def test_real_pulse_conversion_runs_and_matches_pytorch(tmp_path, monkeypatch):
    from localsr_npu._model import MODEL_REGISTRY
    from localsr_npu._pulse import PULSE

    monkeypatch.setattr(coreml_runtime, "default_cache_directory", lambda: tmp_path)
    monkeypatch.setattr(
        coreml_runtime._CoreMLImage,
        "_time",
        staticmethod(lambda function, synchronize=None, repeats=2: 1.0),
    )
    torch.manual_seed(0)
    network = PULSE(dim=16, scale=4, n_blocks=2).eval()
    original = (
        spandrel.ModelLoader(registry=MODEL_REGISTRY)
        .load_from_state_dict(network.state_dict())
        .eval()
    )
    assert original.architecture.name == "PULSE"
    converted = CoreMLImageDescriptor(
        original, units=(NEURAL_ENGINE, CORE_ML_GPU), identity="pulse"
    )
    sample = image(24, 24)[None]
    converted.prepare_tiles(16, 4)
    output = converted(sample)
    expected = padded_reference(original, sample, 32)
    assert output.shape == expected.shape == (1, 3, 96, 96)
    error = float(torch.mean((output.clamp(0, 1) - expected.clamp(0, 1)) ** 2))
    assert error < 1e-4
    verdicts = json.loads(next(tmp_path.glob("PULSE-*/verdicts.json")).read_text())
    assert verdicts[next(iter(verdicts))]["accepted"]
    if importlib.util.find_spec("CoreML") is not None:
        state = next(iter(converted.model.states.values()))
        assert isinstance(state["runner"], coreml_runtime._NativeRunner)
    assert converted.model.active_unit in {NEURAL_ENGINE, CORE_ML_GPU}


def test_gate_times_fallback_on_fallback_device(fake_coreml, monkeypatch):
    devices = []
    converted = CoreMLImageDescriptor(fake_coreml.original, units=(NEURAL_ENGINE,), identity="sync")
    converted.model.fallback_device = torch.device("mps")
    monkeypatch.setattr(
        converted.model, "_run_fallback", lambda tensor: fake_coreml.original(tensor)
    )
    monkeypatch.setattr(
        coreml_runtime._CoreMLImage,
        "_time",
        staticmethod(
            lambda function, synchronize=None, repeats=2: devices.append(synchronize) or 1.0
        ),
    )
    run(converted)
    assert devices == [None, torch.device("mps")]


def test_parking_the_fallback_leaves_an_unusable_gpu_backend_alone(fake_coreml, monkeypatch):
    """A Mac without a usable Metal device (CI's macOS VMs) crashed in torch.mps.empty_cache.

    The runtime turns an exception in a tile into a quiet fallback, so the test records the
    call instead of raising."""
    emptied = []
    converted = CoreMLImageDescriptor(fake_coreml.original, units=(NEURAL_ENGINE,), identity="park")
    converted.model.fallback_device = torch.device("mps")
    monkeypatch.setattr(
        converted.model, "_run_fallback", lambda tensor: fake_coreml.original(tensor)
    )
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: emptied.append("mps"))
    run(converted)
    assert converted.model._fallback_parked
    assert emptied == []


def test_old_cached_verdict_is_not_trusted(tmp_path, monkeypatch):
    monkeypatch.setitem(
        __import__("sys").modules, "coremltools", SimpleNamespace(__version__="test")
    )
    program = coreml_runtime._Program(tmp_path, "SPAN", "abc", (32, 32))
    program.directory.mkdir(parents=True)
    program.verdicts_path.write_text(
        json.dumps({program._verdict_key(CORE_ML_GPU): {"accepted": True}})
    )
    assert program.verdict(CORE_ML_GPU) is None


def test_uniform_coloured_tile_does_not_decide_gate(fake_coreml):
    converted = CoreMLImageDescriptor(fake_coreml.original, units=(CORE_ML_GPU,), identity="colour")
    converted.prepare_tiles(16, 4)
    tile = torch.tensor([1.0, 0.8, 0.6]).view(1, 3, 1, 1).expand(1, 3, 20, 20)
    torch.testing.assert_close(converted(tile), padded_reference(fake_coreml.original, tile, 32))
    assert not FakeProgram.stores.get(("colour", (32, 32)))


MPS_OUT_OF_MEMORY = (
    "MPS backend out of memory (MPS allocated 7.02 GiB, other allocations 1.00 GiB, "
    "max allowed 7.34 GiB). Tried to allocate 1.00 GiB on private pool."
)


def test_a_reference_out_of_memory_stores_no_rejection_and_falls_back(fake_coreml, monkeypatch):
    converted = CoreMLImageDescriptor(
        fake_coreml.original, units=(NEURAL_ENGINE, CORE_ML_GPU), identity="oom"
    )
    real = coreml_runtime._CoreMLImage._run_fallback
    calls = []

    def fallback(self, padded):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError(MPS_OUT_OF_MEMORY)
        return real(self, padded)

    monkeypatch.setattr(coreml_runtime._CoreMLImage, "_run_fallback", fallback)
    output = run(converted)
    torch.testing.assert_close(output, fake_coreml.original(image(20, 20)[None]))
    assert not FakeProgram.stores.get(("oom", (32, 32)))
    assert converted.model.active_unit is None


def test_an_accuracy_failure_is_still_stored(fake_coreml):
    fake_coreml.behaviours.update({NEURAL_ENGINE: "garbage"})
    converted = CoreMLImageDescriptor(fake_coreml.original, units=(NEURAL_ENGINE,), identity="acc")
    run(converted)
    assert not FakeProgram.stores[("acc", (32, 32))][NEURAL_ENGINE]["accepted"]


def test_a_stored_out_of_memory_rejection_is_ignored_when_read(tmp_path, monkeypatch):
    monkeypatch.setitem(
        __import__("sys").modules, "coremltools", SimpleNamespace(__version__="test")
    )
    program = coreml_runtime._Program(tmp_path, "SPAN", "abc", (32, 32))
    program.store_verdict(NEURAL_ENGINE, {"accepted": False, "reason": MPS_OUT_OF_MEMORY})
    program.store_verdict(CORE_ML_GPU, {"accepted": False, "reason": "did not match PyTorch"})
    assert program.verdict(NEURAL_ENGINE) is None
    assert program.verdict(CORE_ML_GPU)["accepted"] is False


# A compile that does not finish -------------------------------------------------


def wait_for_idle_slot():
    deadline = time.monotonic() + 2
    while preparation.busy_slot("coreml") and time.monotonic() < deadline:
        time.sleep(0.01)


@pytest.fixture
def short_budget(monkeypatch):
    monkeypatch.setattr(coreml_runtime, "PREPARE_BUDGET_SECONDS", 0.4)
    monkeypatch.setattr(preparation, "WAIT_SLICE_SECONDS", 0.02)
    monkeypatch.setattr(preparation, "STATUS_INTERVAL_SECONDS", 0.1)


def test_a_compile_that_never_returns_is_stored_and_the_next_job_skips_the_unit(
    fake_coreml, short_budget
):
    fake_coreml.behaviours[NEURAL_ENGINE] = "hang"
    first = CoreMLImageDescriptor(
        fake_coreml.original, units=(NEURAL_ENGINE, CORE_ML_GPU), identity="hang"
    )
    started = time.monotonic()
    output = run(first)
    assert time.monotonic() - started < 2.0
    torch.testing.assert_close(output, fake_coreml.original(image(20, 20)[None]))
    verdict = FakeProgram.stores[("hang", (32, 32))][NEURAL_ENGINE]
    assert verdict["timed_out"] and not verdict["accepted"] and verdict["retry_after"]
    # One budget for the whole route: the GPU unit is not tried after the budget is gone.
    assert fake_coreml.loads == [NEURAL_ENGINE]

    second = CoreMLImageDescriptor(
        fake_coreml.original, units=(NEURAL_ENGINE, CORE_ML_GPU), identity="hang"
    )
    fake_coreml.loads.clear()
    started = time.monotonic()
    run(second)
    assert time.monotonic() - started < 0.3
    # The stored timeout skips the Neural Engine at once. The abandoned compile still runs
    # and is the one background compile, so the GPU unit waits for the next job.
    assert fake_coreml.loads == []


def test_a_job_that_skips_a_unit_for_a_stored_timeout_says_so_in_its_notes(fake_coreml):
    FakeProgram.stores[("stored", (32, 32))] = {
        NEURAL_ENGINE: coreml_runtime.timeout_verdict(120.0)
    }
    converted = CoreMLImageDescriptor(
        fake_coreml.original, units=(NEURAL_ENGINE,), identity="stored"
    )
    messages, notes = [], []
    converted.set_status_callback(messages.append)
    converted.set_note_callback(notes.append)
    output = run(converted)
    torch.testing.assert_close(output, fake_coreml.original(image(20, 20)[None]))
    assert fake_coreml.loads == []
    expected = (
        "Running on the standard path: the faster one was not ready in time for this model earlier."
    )
    # Only the result carries it: a video asks for every frame, and a status line would repeat.
    assert notes == [expected] and messages == []
    # The next job (or frame) looks at the stored timeout again.
    run(converted)
    assert notes == [expected, expected]


def test_a_stored_timeout_is_not_a_fallback_when_another_unit_runs(fake_coreml):
    FakeProgram.stores[("other", (32, 32))] = {NEURAL_ENGINE: coreml_runtime.timeout_verdict(120.0)}
    converted = CoreMLImageDescriptor(
        fake_coreml.original, units=(NEURAL_ENGINE, CORE_ML_GPU), identity="other"
    )
    notes = []
    converted.set_note_callback(notes.append)
    run(converted)
    assert converted.model.active_unit == CORE_ML_GPU and notes == []


def test_the_budget_is_shared_by_every_unit_of_a_job(fake_coreml, short_budget):
    fake_coreml.behaviours.update({NEURAL_ENGINE: "hang", CORE_ML_GPU: "hang"})
    converted = CoreMLImageDescriptor(
        fake_coreml.original, units=(NEURAL_ENGINE, CORE_ML_GPU), identity="shared"
    )
    started = time.monotonic()
    run(converted)
    assert time.monotonic() - started < 0.4 * 1.8
    assert fake_coreml.loads == [NEURAL_ENGINE]
    # The route is given up for the rest of this job; the next tile does not wait again.
    started = time.monotonic()
    converted(image(20, 20)[None])
    assert time.monotonic() - started < 0.1


def test_a_hung_conversion_is_bounded_and_stored_for_every_unit(
    fake_coreml, short_budget, monkeypatch
):
    release = threading.Event()
    monkeypatch.setattr(
        FakeProgram, "ensure_compiled", lambda self, source, channels: release.wait()
    )

    class Missing:
        def __truediv__(self, _name):
            return SimpleNamespace(exists=lambda: False)

    original_program = coreml_runtime._Program

    def program(*args):
        value = original_program(*args)
        value.compiled = Missing()
        return value

    monkeypatch.setattr(coreml_runtime, "_Program", program)
    converted = CoreMLImageDescriptor(
        fake_coreml.original, units=(NEURAL_ENGINE, CORE_ML_GPU), identity="conv"
    )
    started = time.monotonic()
    output = run(converted)
    assert time.monotonic() - started < 2.0
    torch.testing.assert_close(output, fake_coreml.original(image(20, 20)[None]))
    verdicts = FakeProgram.stores[("conv", (32, 32))]
    assert verdicts[NEURAL_ENGINE]["timed_out"] and verdicts[CORE_ML_GPU]["timed_out"]
    release.set()


def test_cancelling_while_core_ml_prepares_returns_at_once_and_the_engine_stays_usable(
    fake_coreml,
):
    fake_coreml.behaviours[NEURAL_ENGINE] = "hang"
    converted = CoreMLImageDescriptor(fake_coreml.original, units=(NEURAL_ENGINE,), identity="cx")
    cancel = threading.Event()
    converted.set_cancel_event(cancel)
    threading.Timer(0.2, cancel.set).start()
    started = time.monotonic()
    with pytest.raises(InterruptedError):
        run(converted)
    assert time.monotonic() - started < 2.0
    # Nothing is stored: the user, not the program, ended the wait.
    assert not FakeProgram.stores.get(("cx", (32, 32)))
    fake_coreml.hang.set()
    deadline = time.monotonic() + 2
    while preparation.busy_slot("coreml") and time.monotonic() < deadline:
        time.sleep(0.01)
    # The same engine runs the next job.
    fake_coreml.behaviours[NEURAL_ENGINE] = "match"
    again = CoreMLImageDescriptor(fake_coreml.original, units=(NEURAL_ENGINE,), identity="cx2")
    run(again)
    assert again.model.active_unit == NEURAL_ENGINE


def test_an_out_of_memory_load_stores_nothing(fake_coreml):
    fake_coreml.behaviours[NEURAL_ENGINE] = "memory"
    converted = CoreMLImageDescriptor(fake_coreml.original, units=(NEURAL_ENGINE,), identity="mem")
    output = run(converted)
    torch.testing.assert_close(output, fake_coreml.original(image(20, 20)[None]))
    assert not FakeProgram.stores.get(("mem", (32, 32)))


def test_a_compile_left_running_by_an_earlier_job_is_not_joined_by_a_second(
    fake_coreml, short_budget
):
    fake_coreml.behaviours[NEURAL_ENGINE] = "hang"
    run(CoreMLImageDescriptor(fake_coreml.original, units=(NEURAL_ENGINE,), identity="a1"))
    fake_coreml.behaviours[NEURAL_ENGINE] = "match"
    fake_coreml.loads.clear()
    started = time.monotonic()
    other = CoreMLImageDescriptor(fake_coreml.original, units=(NEURAL_ENGINE,), identity="a2")
    messages = []
    other.set_status_callback(messages.append)
    run(other)
    assert time.monotonic() - started < 0.3
    assert fake_coreml.loads == []
    # Not the program's fault, so nothing is stored for it.
    assert not FakeProgram.stores.get(("a2", (32, 32)))
    assert messages[-1] == (
        "Running on the standard path: the faster one is still being prepared for an earlier model."
    )


def test_the_wait_says_what_happens_and_when_the_route_is_given_up(fake_coreml, monkeypatch):
    now = [0.0]
    load_started = threading.Event()
    load = coreml_runtime._load_compiled

    def signal_load(*args):
        load_started.set()
        return load(*args)

    monkeypatch.setattr(coreml_runtime, "_load_compiled", signal_load)
    monkeypatch.setattr(coreml_runtime, "PREPARE_BUDGET_SECONDS", 4.0)
    monkeypatch.setattr(preparation, "WAIT_SLICE_SECONDS", 1.0)
    monkeypatch.setattr(preparation, "STATUS_INTERVAL_SECONDS", 1.0)
    box_type = preparation._Box

    def box_with_fake_wait():
        box = box_type()

        def wait(seconds):
            assert load_started.wait(5)
            now[0] += seconds
            return False

        box.done.wait = wait
        return box

    monkeypatch.setattr(preparation, "_Box", box_with_fake_wait)
    fake_coreml.behaviours[NEURAL_ENGINE] = "hang"
    converted = CoreMLImageDescriptor(fake_coreml.original, units=(NEURAL_ENGINE,), identity="msg")
    converted.model.clock = lambda: now[0]
    messages, notes = [], []
    converted.set_status_callback(messages.append)
    converted.set_note_callback(notes.append)
    run(converted)
    waiting = [m for m in messages if m.startswith("Preparing")]
    assert waiting == [
        "Preparing the Neural Engine (once per model and tile size). "
        f"{elapsed} s so far; continues on the CPU in {4 - elapsed} s if it is not ready."
        for elapsed in range(4)
    ]
    assert not any("can take a minute" in message for message in messages)
    expected = "Running on the standard path: the faster one was not ready in time."
    assert messages[-1] == expected and notes == [expected]


def test_the_fallback_is_named_after_the_device_it_runs_on(fake_coreml):
    converted = CoreMLImageDescriptor(fake_coreml.original, units=(NEURAL_ENGINE,), identity="dev")
    assert converted.model._fallback_label() == "the CPU"
    converted.model.fallback_device = torch.device("mps")
    assert converted.model._fallback_label() == "the Apple GPU"


@pytest.fixture
def real_program(tmp_path, monkeypatch):
    monkeypatch.setitem(
        __import__("sys").modules, "coremltools", SimpleNamespace(__version__="test")
    )
    return coreml_runtime._Program(tmp_path, "PLKSR", "abc", (400, 400))


def test_a_stored_timeout_holds_for_a_week_and_for_this_app_version(real_program, monkeypatch):
    now = datetime.now(UTC)
    real_program.store_verdict(CORE_ML_GPU, coreml_runtime.timeout_verdict(120.0, now))
    stored = real_program.verdict(CORE_ML_GPU)
    assert stored["timed_out"] and not stored["accepted"]
    # The wording must not be taken for a resource failure and ignored.
    assert not coreml_runtime._is_resource_failure(stored["reason"])
    later = coreml_runtime.TIMEOUT_RETRY_SECONDS
    monkeypatch.setattr(coreml_runtime, "_now", lambda: now + timedelta(seconds=later - 60))
    assert real_program.verdict(CORE_ML_GPU) is not None
    monkeypatch.setattr(coreml_runtime, "_now", lambda: now + timedelta(seconds=later + 60))
    assert real_program.verdict(CORE_ML_GPU) is None
    monkeypatch.setattr(coreml_runtime, "_now", lambda: now)
    monkeypatch.setattr(coreml_runtime, "PACKAGE_VERSION", "9.9.9")
    assert real_program.verdict(CORE_ML_GPU) is None


def test_a_compile_that_finishes_late_lifts_its_stored_timeout(real_program):
    real_program.store_verdict(CORE_ML_GPU, coreml_runtime.timeout_verdict(120.0))
    real_program.store_verdict(NEURAL_ENGINE, {"accepted": False, "reason": "did not match"})
    real_program.clear_timeouts((CORE_ML_GPU, NEURAL_ENGINE))
    assert real_program.verdict(CORE_ML_GPU) is None
    # A rejection for a wrong result stays.
    assert real_program.verdict(NEURAL_ENGINE)["accepted"] is False


def test_conversion_does_not_load_the_program_it_has_just_made(tmp_path, monkeypatch):
    """ct.convert loads its result on every compute unit unless told not to, which
    compiles a second time for the Neural Engine, without a bound and for as long as
    that compiler takes on a large 17x17 kernel."""
    calls = {}

    class Converted:
        def save(self, path):
            Path(path).mkdir()

    def convert(traced, **options):
        calls.update(options)
        return Converted()

    def compile_model(package):
        target = Path(package).with_suffix(".mlmodelc")
        target.mkdir()
        (target / "coremldata.bin").write_bytes(b"")
        return str(target)

    fake = SimpleNamespace(
        __version__="test",
        convert=convert,
        TensorType=lambda **options: options,
        precision=SimpleNamespace(FLOAT16="fp16"),
        target=SimpleNamespace(macOS14="macOS14"),
        models=SimpleNamespace(utils=SimpleNamespace(compile_model=compile_model)),
    )
    monkeypatch.setitem(__import__("sys").modules, "coremltools", fake)
    program = coreml_runtime._Program(tmp_path, "SPAN", "abc", (16, 16))
    program.ensure_compiled(tiny_descriptor().model.eval(), 3)
    assert calls["skip_model_load"] is True
    assert (program.compiled / "coremldata.bin").exists()


def test_a_compile_that_finishes_in_the_background_is_used_by_the_next_job(
    fake_coreml, short_budget
):
    fake_coreml.behaviours[NEURAL_ENGINE] = "hang"
    run(CoreMLImageDescriptor(fake_coreml.original, units=(NEURAL_ENGINE,), identity="late"))
    assert FakeProgram.stores[("late", (32, 32))][NEURAL_ENGINE]["timed_out"]
    # The compile ends; loading again is quick, so the system kept the result.
    fake_coreml.behaviours[NEURAL_ENGINE] = "match"
    fake_coreml.hang.set()
    wait_for_idle_slot()
    assert NEURAL_ENGINE not in FakeProgram.stores[("late", (32, 32))]
    again = CoreMLImageDescriptor(fake_coreml.original, units=(NEURAL_ENGINE,), identity="late")
    run(again)
    assert again.model.active_unit == NEURAL_ENGINE


def test_a_first_prediction_that_never_returns_is_bounded_like_the_load(fake_coreml, short_budget):
    fake_coreml.behaviours[NEURAL_ENGINE] = "hang-predict"
    FakeRunner.release.clear()
    converted = CoreMLImageDescriptor(fake_coreml.original, units=(NEURAL_ENGINE,), identity="fp")
    notes = []
    converted.set_note_callback(notes.append)
    started = time.monotonic()
    output = run(converted)
    assert time.monotonic() - started < 2.0
    torch.testing.assert_close(output, fake_coreml.original(image(20, 20)[None]))
    assert FakeProgram.stores[("fp", (32, 32))][NEURAL_ENGINE]["timed_out"]
    assert notes == ["Running on the standard path: the faster one was not ready in time."]
    FakeRunner.release.set()


def test_elapsed_time_counts_from_the_start_of_the_whole_preparation(fake_coreml, monkeypatch):
    seen = []
    converted = CoreMLImageDescriptor(fake_coreml.original, units=(CORE_ML_GPU,), identity="clock")
    converted.set_status_callback(seen.append)
    now = [100.0]
    converted.model.clock = lambda: now[0]
    converted.model.prepare(16, 4)
    converted.model._bounded(CORE_ML_GPU, lambda: now.__setitem__(0, 140.0))
    converted.model._bounded(CORE_ML_GPU, lambda: None)
    seen = [message for message in seen if message]
    assert "Preparing the faster path (once per model and tile size)" in seen[0]
    assert "0 s so far" in seen[0] and "40 s so far" in seen[1]
    assert "starts on the standard path in 80 s" in seen[1]


def test_esrgan_traces_small_while_converting_the_target_shape(tmp_path, monkeypatch):
    calls = {}

    class Converted:
        def save(self, path):
            Path(path).mkdir()

    def convert(traced, **options):
        calls["traced"] = traced
        calls.update(options)
        return Converted()

    def compile_model(package):
        target = Path(package).with_suffix(".mlmodelc")
        target.mkdir()
        (target / "coremldata.bin").write_bytes(b"")
        return str(target)

    fake = SimpleNamespace(
        __version__="test",
        convert=convert,
        TensorType=lambda **options: options,
        precision=SimpleNamespace(FLOAT16="fp16"),
        target=SimpleNamespace(macOS14="macOS14"),
        models=SimpleNamespace(utils=SimpleNamespace(compile_model=compile_model)),
    )
    monkeypatch.setitem(__import__("sys").modules, "coremltools", fake)

    class RecordingNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 3, 3, padding=1)
            self.seen_shapes = []

        def forward(self, x):
            self.seen_shapes.append(
                tuple(d.node.hint if hasattr(d, "node") else int(d) for d in x.shape)
            )
            return self.conv(x)

    esrgan_net = RecordingNet().eval()
    esrgan_program = coreml_runtime._Program(tmp_path, "ESRGAN", "abc", (576, 576))
    esrgan_program.ensure_compiled(esrgan_net, 3)
    traced_shapes = esrgan_net.seen_shapes or [tuple(calls["traced"].example_inputs[0][0].shape)]
    assert len(traced_shapes) == 1
    assert traced_shapes[0][2] == traced_shapes[0][3] <= 32
    assert calls["inputs"][0]["shape"] == (1, 3, 576, 576)
    assert coreml_runtime.RECIPE_VERSION == 1

    # Non-ESRGAN architectures (e.g. FBCNN with AdaptiveAvgPool2d) keep full-shape tracing.
    fbcnn_net = RecordingNet().eval()
    fbcnn_program = coreml_runtime._Program(tmp_path, "FBCNN", "def", (128, 128))
    fbcnn_program.ensure_compiled(fbcnn_net, 3)
    fbcnn_shapes = fbcnn_net.seen_shapes or [tuple(calls["traced"].example_inputs[0][0].shape)]
    assert fbcnn_shapes == [(1, 3, 128, 128)]


def test_span_whole_frame_1080p_traces_small_while_converting_target_shape(tmp_path, monkeypatch):
    calls = {}

    class Converted:
        def save(self, path):
            Path(path).mkdir()

    def convert(traced, **options):
        calls["traced"] = traced
        calls.update(options)
        return Converted()

    def compile_model(package):
        target = Path(package).with_suffix(".mlmodelc")
        target.mkdir()
        (target / "coremldata.bin").write_bytes(b"")
        return str(target)

    fake = SimpleNamespace(
        __version__="test",
        convert=convert,
        TensorType=lambda **options: options,
        precision=SimpleNamespace(FLOAT16="fp16"),
        target=SimpleNamespace(macOS14="macOS14"),
        models=SimpleNamespace(utils=SimpleNamespace(compile_model=compile_model)),
    )
    monkeypatch.setitem(__import__("sys").modules, "coremltools", fake)

    class RecordingSpanNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 3, 3, padding=1)
            self.seen_shapes = []

        def forward(self, x):
            self.seen_shapes.append(
                tuple(d.node.hint if hasattr(d, "node") else int(d) for d in x.shape)
            )
            return self.conv(x)

    span_net = RecordingSpanNet().eval()
    span_program = coreml_runtime._Program(tmp_path, "SPAN", "span1080p", (1152, 1984))
    span_program.ensure_compiled(span_net, 3)
    span_shapes = span_net.seen_shapes or [tuple(calls["traced"].example_inputs[0][0].shape)]
    assert len(span_shapes) == 1
    assert span_shapes[0][2] == span_shapes[0][3] <= 32
    assert calls["inputs"][0]["shape"] == (1, 3, 1152, 1984)
    assert coreml_runtime.RECIPE_VERSION == 1


def test_large_whole_frame_gate_tiles_the_pytorch_reference(fake_coreml, monkeypatch):
    monkeypatch.setattr(coreml_runtime, "MAXIMUM_PIXELS", 32 * 32)
    converted = CoreMLImageDescriptor(
        fake_coreml.original, units=(NEURAL_ENGINE,), identity="tiled-gate"
    )
    fallback_shapes = []
    real_fallback = converted.model._run_fallback

    def track_fallback(tensor):
        fallback_shapes.append(tuple(tensor.shape[-2:]))
        return real_fallback(tensor)

    monkeypatch.setattr(converted.model, "_run_fallback", track_fallback)
    converted.prepare_tiles(16, 4, frame=(40, 56))  # aligned shape (48, 64) > 32*32
    sample = image(40, 56)[None]
    output = converted(sample)
    expected = padded_reference(fake_coreml.original, sample, (48, 64))
    torch.testing.assert_close(output, expected)
    assert converted.model.active_unit == NEURAL_ENGINE
    assert fallback_shapes, "expected gate to call PyTorch reference"
    assert all(h * w <= 32 * 32 for h, w in fallback_shapes), (
        f"gate ran PyTorch fallback on oversized whole frame: {fallback_shapes}"
    )


@pytest.mark.skipif(not coreml_available(), reason="needs Core ML on Apple silicon")
def test_real_span_small_trace_whole_frame_matches_pytorch(tmp_path, monkeypatch):
    from spandrel.architectures.SPAN import SPAN

    monkeypatch.setattr(coreml_runtime, "default_cache_directory", lambda: tmp_path)
    monkeypatch.setattr(
        coreml_runtime._CoreMLImage,
        "_time",
        staticmethod(lambda function, synchronize=None, repeats=2: 1.0),
    )
    torch.manual_seed(2)
    network = SPAN(num_in_ch=3, num_out_ch=3, feature_channels=8, upscale=2).eval()
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.mul_(0.3)
    original = spandrel.ModelLoader().load_from_state_dict(network.state_dict()).eval()
    assert original.architecture.name == "SPAN"
    converted = CoreMLImageDescriptor(
        original, units=(NEURAL_ENGINE, CORE_ML_GPU), identity="span-wf-rect"
    )
    sample = image(40, 68)[None]
    converted.prepare_tiles(16, 4, frame=(40, 68))  # rectangular (48, 80), traced at (16, 16)
    assert converted.fixed_input_shape == (48, 80)
    assert converted.model._state((48, 80))["program"]._trace_shape() == (16, 16)
    output = converted(sample)
    expected = padded_reference(original, sample, (48, 80))
    assert output.shape == expected.shape == (1, 3, 80, 136)
    error = float(torch.mean((output.clamp(0, 1) - expected.clamp(0, 1)) ** 2))
    assert error < 1e-4
    assert converted.model.active_unit in {NEURAL_ENGINE, CORE_ML_GPU}


@pytest.mark.skipif(not coreml_available(), reason="needs Core ML on Apple silicon")
@pytest.mark.parametrize("shuffle_factor", [None, 2])
def test_real_esrgan_small_trace_matches_pytorch(tmp_path, monkeypatch, shuffle_factor):
    from spandrel.architectures.ESRGAN.__arch.RRDB import RRDBNet

    monkeypatch.setattr(coreml_runtime, "default_cache_directory", lambda: tmp_path)
    monkeypatch.setattr(
        coreml_runtime._CoreMLImage,
        "_time",
        staticmethod(lambda function, synchronize=None, repeats=2: 1.0),
    )
    torch.manual_seed(0)
    in_nc = 3 * (shuffle_factor**2) if shuffle_factor else 3
    network = RRDBNet(
        in_nc=in_nc,
        out_nc=3,
        num_filters=8,
        num_blocks=1,
        scale=4,
        shuffle_factor=shuffle_factor,
    ).eval()
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.mul_(0.2)
    original = spandrel.ModelLoader().load_from_state_dict(network.state_dict()).eval()
    assert original.architecture.name == "ESRGAN"
    converted = CoreMLImageDescriptor(
        original, units=(NEURAL_ENGINE, CORE_ML_GPU), identity=f"esrgan-{shuffle_factor}"
    )
    sample = image(48, 48)[None]
    converted.prepare_tiles(56, 4)  # 64 px target shape, traced at 16 px
    assert converted.fixed_input_shape == (64, 64)
    output = converted(sample)
    expected = padded_reference(original, sample, 64)
    assert output.shape == expected.shape == (1, 3, 48 * original.scale, 48 * original.scale)
    error = float(torch.mean((output.clamp(0, 1) - expected.clamp(0, 1)) ** 2))
    assert error < 1e-4
    assert converted.model.active_unit in {NEURAL_ENGINE, CORE_ML_GPU}


def test_shuffle_esrgan_trace_has_no_size_arithmetic(tmp_path, monkeypatch):
    """The trace must not hold integer operations on the tensor size.

    spandrel's shuffle-factor forward pass (pad, crop to size * scale) adds them when
    traced, and coremltools casts them with int(array), which NumPy 2.4 rejects:
    RealESRGAN x2 then fell back to PyTorch.
    """
    from spandrel.architectures.ESRGAN.__arch.RRDB import RRDBNet

    seen = {}

    class Converted:
        def save(self, path):
            Path(path).mkdir()

    def convert(traced, **options):
        seen["graph"] = str(traced.graph)
        return Converted()

    def compile_model(package):
        target = Path(package).with_suffix(".mlmodelc")
        target.mkdir()
        (target / "coremldata.bin").write_bytes(b"")
        return str(target)

    fake = SimpleNamespace(
        __version__="test",
        convert=convert,
        TensorType=lambda **options: options,
        precision=SimpleNamespace(FLOAT16="fp16"),
        target=SimpleNamespace(macOS14="macOS14"),
        models=SimpleNamespace(utils=SimpleNamespace(compile_model=compile_model)),
    )
    monkeypatch.setitem(__import__("sys").modules, "coremltools", fake)
    network = RRDBNet(
        in_nc=12, out_nc=3, num_filters=8, num_blocks=1, scale=4, shuffle_factor=2
    ).eval()
    program = coreml_runtime._Program(tmp_path, "ESRGAN", "shuffle", (64, 64))
    program.trace_shape = (16, 16)
    program.ensure_compiled(network, 3)
    for forbidden in ("aten::Int", "aten::remainder", "sym_size", "aten.pad", "aten.slice"):
        assert forbidden not in seen["graph"]
    assert "forward" not in vars(network)  # the shortcut is gone after the trace
    # The shortcut computes the same output as the real forward pass on an aligned shape.
    sample = torch.rand(1, 3, 16, 16)
    with torch.no_grad():
        plain = network(sample)
        with program._static_shuffle(network, (16, 16)):
            shortcut = network(sample)
    torch.testing.assert_close(shortcut, plain)

    # A shape that is not a multiple of the shuffle factor keeps the real padding.
    seen.clear()
    odd = coreml_runtime._Program(tmp_path, "ESRGAN", "shuffle-odd", (65, 65))
    odd.trace_shape = (65, 65)
    odd.ensure_compiled(network, 3)
    assert "aten::remainder" in seen["graph"] or "aten.pad" in seen["graph"]


def test_coreml_gate_version_invalidates_stale_v1_verdicts(tmp_path, monkeypatch):
    monkeypatch.setitem(
        __import__("sys").modules, "coremltools", SimpleNamespace(__version__="test")
    )
    assert coreml_runtime.GATE_VERSION >= 2
    program = coreml_runtime._Program(tmp_path, "PLKSR", "stale", (288, 288))
    program.directory.mkdir(parents=True)
    program.verdicts_path.write_text(
        json.dumps(
            {
                program._verdict_key(CORE_ML_GPU): {
                    "accepted": True,
                    "gate_version": 1,
                    "coreml_ms": 335.0,
                    "torch_ms": 481.0,
                }
            }
        ),
        encoding="utf-8",
    )
    assert program.verdict(CORE_ML_GPU) is None


def test_speed_rejection_verdict_expires_after_7_days_or_20_uses_while_accuracy_stays_permanent(
    real_program, monkeypatch
):
    now = datetime(2026, 12, 21, 12, 0, 0, tzinfo=UTC)
    monkeypatch.setattr(coreml_runtime, "_now", lambda: now)

    real_program.store_verdict(
        CORE_ML_GPU,
        {"accepted": False, "reason": "slower than PyTorch", "coreml_ms": 45.0, "torch_ms": 25.0},
    )
    real_program.store_verdict(
        NEURAL_ENGINE,
        {"accepted": False, "reason": "did not match PyTorch", "psnr": 12.0},
    )

    stored = real_program.verdict(CORE_ML_GPU)
    assert stored is not None and stored["accepted"] is False

    # Time expiry: holds just under 7 days, expires after 7 days (even with 0 uses).
    week = 7 * 86400
    monkeypatch.setattr(coreml_runtime, "_now", lambda: now + timedelta(seconds=week - 60))
    assert real_program.verdict(CORE_ML_GPU) is not None
    monkeypatch.setattr(coreml_runtime, "_now", lambda: now + timedelta(seconds=week + 60))
    assert real_program.verdict(CORE_ML_GPU) is None

    # Accuracy rejections stay permanent regardless of age.
    monkeypatch.setattr(coreml_runtime, "_now", lambda: now + timedelta(days=30))
    assert real_program.verdict(NEURAL_ENGINE)["accepted"] is False

    # Use expiry: holds for 20 uses, expires after 20 uses (even within the same day).
    monkeypatch.setattr(coreml_runtime, "_now", lambda: now + timedelta(hours=1))
    assert real_program.verdict(CORE_ML_GPU) is not None
    for _ in range(19):
        real_program.record_verdict_use(CORE_ML_GPU)
        assert real_program.verdict(CORE_ML_GPU) is not None
    real_program.record_verdict_use(CORE_ML_GPU)
    assert real_program.verdict(CORE_ML_GPU) is None

    # Accuracy rejections stay permanent even if record_verdict_use is called.
    for _ in range(25):
        real_program.record_verdict_use(NEURAL_ENGINE)
    assert real_program.verdict(NEURAL_ENGINE)["accepted"] is False


def test_coreml_reprobes_once_after_speed_rejection_expires_by_uses_or_age(tmp_path, monkeypatch):
    monkeypatch.setitem(
        __import__("sys").modules, "coremltools", SimpleNamespace(__version__="test")
    )
    monkeypatch.setattr(coreml_runtime, "default_cache_directory", lambda: tmp_path)
    monkeypatch.setattr(coreml_runtime, "coreml_available", lambda: True)

    current_time = [datetime(2026, 12, 21, 12, 0, 0, tzinfo=UTC)]
    monkeypatch.setattr(coreml_runtime, "_now", lambda: current_time[0])

    # Pre-seed compiled program markers so ensure_compiled is skipped.
    original = tiny_descriptor("SPAN")
    loads: list[str] = []
    behaviours = {NEURAL_ENGINE: "match", CORE_ML_GPU: "match"}

    def fake_load(_path, unit):
        loads.append(unit)
        return FakeRunner(unit, behaviours[unit], original)

    monkeypatch.setattr(coreml_runtime, "_load_compiled", fake_load)

    def seed_compiled(arch, identity, shape=(32, 32)):
        prog = coreml_runtime._Program(tmp_path, arch, identity, shape)
        prog.compiled.mkdir(parents=True, exist_ok=True)
        (prog.compiled / "coremldata.bin").write_bytes(b"ok")
        return prog

    # 1. Use-based expiry: ANE initially busy -> falls back to GPU; after 20 uses, re-probes ANE.
    seed_compiled("SPAN", "ane-busy")
    timings = iter([45.0, 25.0, 20.0, 25.0])  # ANE slow (45 vs 25), GPU fast (20 vs 25)
    monkeypatch.setattr(
        coreml_runtime._CoreMLImage,
        "_time",
        staticmethod(lambda function, synchronize=None, repeats=3: next(timings)),
    )
    desc = CoreMLImageDescriptor(original, units=(NEURAL_ENGINE, CORE_ML_GPU), identity="ane-busy")
    run(desc)
    assert desc.model.active_unit == CORE_ML_GPU
    assert loads == [NEURAL_ENGINE, CORE_ML_GPU]

    # 20 subsequent jobs (10 on the same descriptor + 10 on fresh descriptors) reuse GPU without
    # re-probing ANE.
    loads.clear()
    for _ in range(10):
        run(desc)
        assert desc.model.active_unit == CORE_ML_GPU
    assert loads == []
    for _ in range(10):
        fresh = CoreMLImageDescriptor(
            original, units=(NEURAL_ENGINE, CORE_ML_GPU), identity="ane-busy"
        )
        run(fresh)
        assert fresh.model.active_unit == CORE_ML_GPU
    assert loads == [CORE_ML_GPU] * 10

    # After 20 uses, ANE is idle again: next job re-probes ANE once and accepts it.
    loads.clear()
    timings = iter([14.0, 25.0])  # ANE now faster than PyTorch
    run(desc)
    assert desc.model.active_unit == NEURAL_ENGINE
    assert loads == [NEURAL_ENGINE]

    # 2. Time-based expiry: single-unit route rejected for speed -> re-probes once after 7 days;
    # if still slower, waits another 7 days / 20 uses instead of re-probing every job.
    seed_compiled("PLKSR", "gpu-busy")
    plksr_orig = tiny_descriptor("PLKSR")
    monkeypatch.setattr(
        coreml_runtime,
        "_load_compiled",
        lambda _path, unit: (loads.append(unit), FakeRunner(unit, "match", plksr_orig))[1],
    )
    loads.clear()
    timings = iter([335.0, 290.0])  # slower than PyTorch
    plksr = CoreMLImageDescriptor(plksr_orig, units=(CORE_ML_GPU,), identity="gpu-busy")
    run(plksr)
    assert plksr.model.active_unit is None
    assert loads == [CORE_ML_GPU]

    # 6 days later: still cached, no re-probe.
    loads.clear()
    current_time[0] += timedelta(days=6)
    run(plksr)
    assert plksr.model.active_unit is None
    assert loads == []

    # Past 7 days: re-probes once; still slow -> caches fresh rejection and does not re-probe next.
    current_time[0] += timedelta(days=1, minutes=5)
    timings = iter([330.0, 290.0])
    run(plksr)
    assert plksr.model.active_unit is None
    assert loads == [CORE_ML_GPU]

    loads.clear()
    run(plksr)
    assert plksr.model.active_unit is None
    assert loads == []

    # After another 7 days, GPU is now faster -> accepts on re-probe.
    current_time[0] += timedelta(days=7, minutes=5)
    timings = iter([250.0, 290.0])
    run(plksr)
    assert plksr.model.active_unit == CORE_ML_GPU
    assert loads == [CORE_ML_GPU]

    # 3. Accuracy rejection stays permanent even after 30 days and 25 jobs.
    seed_compiled("SPAN", "bad-acc")
    monkeypatch.setattr(
        coreml_runtime,
        "_load_compiled",
        lambda _path, unit: (loads.append(unit), FakeRunner(unit, "garbage", original))[1],
    )
    loads.clear()
    bad = CoreMLImageDescriptor(original, units=(NEURAL_ENGINE,), identity="bad-acc")
    run(bad)
    assert bad.model.active_unit is None
    assert loads == [NEURAL_ENGINE]

    loads.clear()
    current_time[0] += timedelta(days=30)
    for _ in range(25):
        run(bad)
    assert loads == []


@pytest.mark.skipif(not coreml_available(), reason="needs Core ML on Apple silicon")
def test_torch_export_mode_converts_small_trace_and_nafnet_in_child_process(tmp_path, monkeypatch):
    from spandrel.architectures.NAFNet import NAFNet
    from spandrel.architectures.SPAN import SPAN

    monkeypatch.setenv("LOCALSR_COREML_EXPORT", "export")
    monkeypatch.setattr(coreml_runtime, "default_cache_directory", lambda: tmp_path)
    monkeypatch.setattr(
        coreml_runtime._CoreMLImage,
        "_time",
        staticmethod(lambda function, synchronize=None, repeats=2, warm=False: 1.0),
    )

    torch.manual_seed(0)
    span_net = SPAN(num_in_ch=3, num_out_ch=3, feature_channels=8, upscale=2).eval()
    with torch.no_grad():
        for p in span_net.parameters():
            p.mul_(0.3)
    span_desc = spandrel.ModelLoader().load_from_state_dict(span_net.state_dict()).eval()
    converted = CoreMLImageDescriptor(
        span_desc, units=(NEURAL_ENGINE, CORE_ML_GPU), identity="span-export-wf"
    )
    converted.prepare_tiles(16, 4, frame=(40, 68))
    sample = image(40, 68)[None]
    output = converted(sample)
    expected = padded_reference(span_desc, sample, (48, 80))
    assert float(torch.mean((output.clamp(0, 1) - expected.clamp(0, 1)) ** 2)) < 1e-4
    assert converted.model.active_unit in {NEURAL_ENGINE, CORE_ML_GPU}

    # Exercise child-process .pt2 ExportedProgram save/load + NAFNet alias op handling.
    naf = NAFNet(
        img_channel=3, width=8, middle_blk_num=1, enc_blk_nums=[1], dec_blk_nums=[1]
    ).eval()
    naf_desc = spandrel.ImageModelDescriptor(
        naf,
        state_dict=naf.state_dict(),
        architecture=SimpleNamespace(name="NAFNet"),
        purpose="SR",
        tags=[],
        supports_half=True,
        supports_bfloat16=True,
        scale=1,
        input_channels=3,
        output_channels=3,
    )
    raw_naf = coreml_runtime._RawImage(naf_desc).eval()
    prog = coreml_runtime._Program(tmp_path, "NAFNet", "naf-pt2", (32, 32))
    prog.compile_in_child(raw_naf, 3)
    assert (prog.compiled / "coremldata.bin").exists()
