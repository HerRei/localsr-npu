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

from localsr_npu import Upscaler
from localsr_npu import _coreml as coreml_runtime
from localsr_npu._coreml import NEURAL_ENGINE, CoreMLImageDescriptor
from localsr_npu._frames import (
    _quantise_8bit,
    _quantises_like_cpu,
    effective_halo,
    process_frame,
)
from localsr_npu._mps_quantise import quantise_core, quantise_core_hwc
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


def _dat_to_u8(output: torch.Tensor) -> np.ndarray:
    return output.clamp(0, 1).mul(255).round().byte()[0].permute(1, 2, 0).numpy()


def _plain_dat_tiles(net, pixels: np.ndarray, tile: int, halo: int, scale: int) -> np.ndarray:
    h, w, _ = pixels.shape
    out = np.empty((h * scale, w * scale, 3), dtype=np.uint8)
    source = torch.from_numpy(pixels).permute(2, 0, 1).float().div(255.0)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y0, x0 = max(0, y - halo), max(0, x - halo)
            y1, x1 = min(h, y + tile + halo), min(w, x + tile + halo)
            with torch.inference_mode():
                result = _dat_to_u8(net(source[:, y0:y1, x0:x1].unsqueeze(0)))
            top, left = (y - y0) * scale, (x - x0) * scale
            th, tw = (min(h, y + tile) - y) * scale, (min(w, x + tile) - x) * scale
            out[y * scale : y * scale + th, x * scale : x * scale + tw] = result[
                top : top + th, left : left + tw
            ]
    return out


def test_dat_edge_tiles_stop_at_image_edge_and_match_plain_runs(tmp_path):
    from spandrel import ModelLoader
    from spandrel.architectures.DAT import DAT

    torch.manual_seed(406)
    net = DAT(
        upscale=2,
        in_chans=3,
        img_size=64,
        img_range=1.0,
        split_size=[8, 32],
        depth=[2, 2],
        embed_dim=24,
        num_heads=[2, 2],
        expansion_factor=2.0,
        resi_connection="1conv",
    ).eval()
    ckpt = tmp_path / "dat_x2.pth"
    torch.save(net.state_dict(), ckpt)
    ref_net = ModelLoader().load_from_file(ckpt).model.eval()

    rng = np.random.default_rng(406)
    coarse = torch.from_numpy(rng.integers(0, 256, size=(1, 3, 10, 14), dtype=np.uint8)).float()
    smooth = (
        F.interpolate(coarse, size=(40, 56), mode="bicubic", align_corners=False)
        .clamp(0, 255)
        .round()
        .byte()[0]
        .permute(1, 2, 0)
        .numpy()
    )

    with torch.inference_mode():
        whole = _dat_to_u8(
            ref_net(torch.from_numpy(smooth).permute(2, 0, 1).float().div(255.0).unsqueeze(0))
        )
    with Upscaler(ckpt, device="cpu", precision="fp32", tile_size=64, halo=16) as up:
        single_tile = up.upscale(smooth)
    assert int(np.abs(single_tile.astype(np.int16) - whole.astype(np.int16)).max()) <= 1

    for tile_size, halo in ((24, 8), (32, 16)):
        plain = _plain_dat_tiles(ref_net, smooth, tile_size, halo, scale=2)
        with Upscaler(ckpt, device="cpu", precision="fp32", tile_size=tile_size, halo=halo) as up:
            tiled = up.upscale(smooth)
        assert int(np.abs(tiled.astype(np.int16) - plain.astype(np.int16)).max()) <= 1


def test_neural_engine_ahead_alternates_two_runners_and_recovers_failed_lane():
    img = image(36, 52)

    class LaneRunner:
        def __init__(self, idx: int, fail_on_call: int | None = None):
            self.idx = idx
            self.unit = NEURAL_ENGINE
            self.calls = 0
            self.fail_on_call = fail_on_call

        def predict(self, inputs):
            self.calls += 1
            if self.fail_on_call is not None and self.calls == self.fail_on_call:
                raise RuntimeError("transient ANE lane error")
            arr = torch.from_numpy(inputs["image"])
            out = F.interpolate(arr, scale_factor=2, mode="nearest").numpy()
            return {"restored": out}

    class DualLaneModel(FixedShapeModel):
        def __init__(self, r0, r1):
            super().__init__(32)
            self.r0, self.r1 = r0, r1
            self.forgotten = []

        def batch_lanes(self, sample, shape, *, gpu=False):
            assert tuple(sample.shape) == (1, 3, 32, 32)
            assert shape == (32, 32) and gpu is False
            return [self.r0, self.r1]

        def forget_batch_unit(self, unit):
            self.forgotten.append(unit)

    r0, r1 = LaneRunner(0), LaneRunner(1)
    dual = DualLaneModel(r0, r1)
    out = run(img, dual, whole_frame=False, photo=True)
    np.testing.assert_array_equal(out, nearest_x2_8bit(img))
    assert r0.calls >= 2 and r1.calls >= 2
    assert dual.shapes == [] and dual.forgotten == []

    # If lane 1 fails mid-photo, the serial path finishes seamlessly and forgets the failed unit.
    r0_ok, r1_bad = LaneRunner(0), LaneRunner(1, fail_on_call=1)
    recovering = DualLaneModel(r0_ok, r1_bad)
    recovered = run(img, recovering, whole_frame=False, photo=True)
    np.testing.assert_array_equal(recovered, nearest_x2_8bit(img))
    assert recovering.forgotten == [NEURAL_ENGINE]
    assert len(recovering.shapes) >= 1


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Needs Apple Metal (MPS)")
def test_mps_quantise_matches_cpu_exact_8bit_levels():
    assert _quantises_like_cpu(torch.device("mps")) is True
    for dtype in (torch.float16, torch.float32):
        full = torch.linspace(-0.25, 1.25, 3 * 36 * 44, dtype=dtype).reshape(3, 36, 44)
        # Strided interior core slice, as _run_tile_once passes after stripping halo.
        strided_cpu = full[:, 4:32, 6:38]
        strided_mps = full.to("mps")[:, 4:32, 6:38]
        assert not strided_mps.is_contiguous()
        expected_chw = (
            strided_cpu.to(torch.float32, copy=True)
            .clamp_(0, 1)
            .mul_(255.0)
            .round_()
            .to(torch.uint8)
        )
        got_chw = quantise_core(strided_mps)
        got_hwc = quantise_core_hwc(strided_mps)
        assert got_chw is not None and got_hwc is not None
        assert got_hwc.is_contiguous()
        assert torch.equal(got_chw.cpu(), expected_chw)
        assert torch.equal(got_hwc.cpu(), expected_chw.permute(1, 2, 0))
