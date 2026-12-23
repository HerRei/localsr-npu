"""Tiling and stitching, the background prefetch, and the 8-bit output (any OS, no Core ML).

The fixed-shape, whole-frame and fallback tests are LocalSR's (``tests/test_coreml_runtime.py``,
0.8.0) run against this package's frame loop, which returns 8-bit pixels.
"""

import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from fakes import FakeProgram

from localsr_npu import _coreml as coreml_runtime
from localsr_npu._coreml import NEURAL_ENGINE, CoreMLImageDescriptor
from localsr_npu._frames import _quantise_8bit, effective_halo, process_frame
from localsr_npu._video import _prefetch


def image(height=30, width=40):
    y, x = torch.meshgrid(torch.linspace(0, 1, height), torch.linspace(0, 1, width), indexing="ij")
    return torch.stack([x, y, (x * 3 + y * 5) % 1])


def info(architecture="Fake", scale=2):
    return SimpleNamespace(
        architecture=architecture,
        scale=scale,
        out_channels=3,
        size_requirements_mult=1,
        size_requirements_min=0,
    )


def nearest_x2_8bit(img):
    expected = F.interpolate(img[None], scale_factor=2, mode="nearest")[0]
    return _quantise_8bit(expected).permute(1, 2, 0).numpy()


def run(img, model, architecture="Fake", **options):
    return process_frame(
        img,
        model,
        info(architecture),
        torch.device("cpu"),
        torch.float32,
        tile_size=options.pop("tile_size", 16),
        halo=options.pop("halo", 4),
        cancel_event=options.pop("cancel_event", threading.Event()),
        torch_route=options.pop("torch_route", False),
        **options,
    )


class PointwiseModel:
    """A pointwise x2 model that takes any input shape."""

    input_device = torch.device("cpu")

    def __init__(self):
        self.shapes = []

    def __call__(self, tile):
        self.shapes.append(tuple(tile.shape[-2:]))
        return F.interpolate(tile, scale_factor=2, mode="nearest")


class FixedShapeModel(PointwiseModel):
    """A pointwise x2 model that only accepts one input shape."""

    def __init__(self, side):
        super().__init__()
        self.fixed_input_shape = (side, side)


class WholeFrameModel(FixedShapeModel):
    """A fixed-shape model that also takes a whole frame per call."""

    def __init__(self):
        super().__init__(32)
        self.prepared = []

    def whole_frame_shape(self, height, width, halo):
        return (-(-(height + 2 * halo) // 16) * 16, -(-(width + 2 * halo) // 16) * 16)

    def prepare_tiles(self, tile_size, halo, frame=None):
        self.prepared.append(frame)
        if frame is not None:
            self.fixed_input_shape = self.whole_frame_shape(*frame, halo)


def test_tiles_stitch_exactly_into_an_8bit_frame():
    img = image(30, 40)
    model = PointwiseModel()
    output = run(img, model)
    assert len(model.shapes) > 1
    assert output.dtype == np.uint8 and output.shape == (60, 80, 3)
    assert output.flags.c_contiguous
    np.testing.assert_array_equal(output, nearest_x2_8bit(img))


def test_fixed_shape_models_get_one_shape_and_stitch_exactly():
    img = image(30, 40)
    model = FixedShapeModel(32)
    output = run(img, model)
    assert set(model.shapes) == {(32, 32)}
    np.testing.assert_array_equal(output, nearest_x2_8bit(img))


def test_whole_frame_mode_runs_a_video_frame_in_one_call():
    img = image(30, 40)
    model = WholeFrameModel()
    output = run(img, model, whole_frame=True)
    assert model.shapes == [(48, 48)] and model.prepared == [(30, 40)]
    np.testing.assert_array_equal(output, nearest_x2_8bit(img))


def test_without_whole_frames_the_same_model_runs_in_tiles():
    img = image(30, 40)
    model = WholeFrameModel()
    output = run(img, model, whole_frame=False)
    assert set(model.shapes) == {(32, 32)} and len(model.shapes) > 1
    np.testing.assert_array_equal(output, nearest_x2_8bit(img))


def test_out_of_memory_halves_the_tile_and_then_gives_up():
    img = image(30, 40)

    class Tight(PointwiseModel):
        def __call__(self, tile):
            if max(tile.shape[-2:]) > 16:
                raise RuntimeError("MPS backend out of memory")
            return super().__call__(tile)

    model = Tight()
    output = run(img, model, tile_size=16, halo=4)
    assert max(max(shape) for shape in model.shapes) <= 16
    np.testing.assert_array_equal(output, nearest_x2_8bit(img))

    class Never(PointwiseModel):
        def __call__(self, tile):
            raise RuntimeError("out of memory")

    with pytest.raises(MemoryError, match="minimum"):
        run(img, Never())


def test_other_errors_are_not_taken_for_out_of_memory():
    class Broken(PointwiseModel):
        def __call__(self, tile):
            raise RuntimeError("shape mismatch")

    with pytest.raises(RuntimeError, match="shape mismatch"):
        run(image(), Broken())


def test_a_cancelled_frame_stops_before_the_first_tile():
    model = PointwiseModel()
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(InterruptedError):
        run(image(), model, cancel_event=cancelled)
    assert model.shapes == []


def test_eight_bit_output_rounds_and_clamps_like_localsr():
    values = torch.tensor([-0.5, 0.0, 0.5 / 255, 1.5 / 255, 0.5, 1.0, 2.0])
    assert _quantise_8bit(values).tolist() == [0, 0, 0, 2, 128, 255, 255]


def test_the_halo_grows_to_the_receptive_field_only_where_known():
    # Unknown architectures keep the caller's halo.
    assert effective_halo(torch.nn.Identity(), "Fake", 16) == 16


@pytest.mark.parametrize(
    "error",
    [
        MemoryError("cannot allocate memory during whole-frame conversion"),
        RuntimeError("unsupported op during whole-frame conversion"),
    ],
)
def test_span_whole_frame_conversion_failure_falls_back_to_tiles(fake_coreml, monkeypatch, error):
    class Missing:
        def __truediv__(self, _name):
            return SimpleNamespace(exists=lambda: False)

    original_program = coreml_runtime._Program
    real_ensure = FakeProgram.ensure_compiled

    def program(root, architecture, identity, shape):
        value = original_program(root, architecture, identity, shape)
        if shape == (48, 64):
            value.compiled = Missing()
        return value

    def failing_whole_frame(self, source, input_channels):
        if self.shape == (48, 64):
            raise error
        return real_ensure(self, source, input_channels)

    monkeypatch.setattr(coreml_runtime, "_Program", program)
    monkeypatch.setattr(FakeProgram, "ensure_compiled", failing_whole_frame)

    converted = CoreMLImageDescriptor(
        fake_coreml.original, units=(NEURAL_ENGINE,), identity=f"wf-fail-{type(error).__name__}"
    )
    fallback_shapes = []
    real_fallback = converted.model._run_fallback

    def track_fallback(tensor):
        fallback_shapes.append(tuple(tensor.shape[-2:]))
        return real_fallback(tensor)

    monkeypatch.setattr(converted.model, "_run_fallback", track_fallback)
    output = run(image(30, 48), converted, architecture="SPAN", whole_frame=True)
    assert not any(h > 32 or w > 32 for h, w in fallback_shapes), (
        f"PyTorch fallback ran on whole-frame input {fallback_shapes}"
    )
    assert converted.model.active_unit == NEURAL_ENGINE
    assert output.shape == (60, 96, 3)


def test_prefetch_keeps_order_and_reraises_the_producers_error():
    threads = []

    def items():
        threads.append(threading.current_thread().name)
        yield from range(5)
        raise ValueError("decoder failed")

    received = []
    with pytest.raises(ValueError, match="decoder failed"):
        for item in _prefetch(items(), 2):
            received.append(item)
    assert received == [0, 1, 2, 3, 4]
    assert threads == ["localsr-npu-prefetch"]


def test_prefetch_stops_its_producer_when_the_consumer_stops():
    produced, closed = [], threading.Event()

    def items():
        try:
            for index in range(1000):
                produced.append(index)
                yield index
        finally:
            closed.set()

    frames = _prefetch(items(), 2)
    assert next(frames) == 0
    frames.close()
    assert closed.is_set() and len(produced) < 10
