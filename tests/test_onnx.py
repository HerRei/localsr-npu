"""ONNX Runtime / OpenVINO / DirectML backend unit and export tests (_onnx.py, _openvino.py)."""

from types import SimpleNamespace

import pytest
import spandrel
import torch

from localsr_npu import _gpu_guard, _onnx, _openvino
from localsr_npu._model import MODEL_REGISTRY
from localsr_npu._onnx import OnnxImageDescriptor, OnnxRoute, cap_tile_size_for_route
from localsr_npu._pulse import PULSE


def test_openvino_igpu_tile_size_is_capped_at_128(monkeypatch):
    igpu = OnnxRoute(
        "OpenVINOExecutionProvider",
        ep_device=object(),
        kind="GPU",
        integrated=True,
    )
    dgpu = OnnxRoute(
        "OpenVINOExecutionProvider",
        ep_device=object(),
        kind="GPU",
        integrated=False,
    )
    npu = OnnxRoute(
        "OpenVINOExecutionProvider",
        ep_device=object(),
        kind="NPU",
        integrated=True,
    )
    monkeypatch.delenv(_onnx.OPENVINO_IGPU_MAX_TILE_ENV, raising=False)
    assert cap_tile_size_for_route(256, igpu) == 128
    assert cap_tile_size_for_route(96, igpu) == 96
    assert cap_tile_size_for_route(256, dgpu) == 256
    assert cap_tile_size_for_route(256, npu) == 256

    monkeypatch.setenv(_onnx.OPENVINO_IGPU_MAX_TILE_ENV, "192")
    assert cap_tile_size_for_route(256, igpu) == 192


def test_npu_fixed_window_aligns_to_model_size_requirements():
    network = torch.nn.Conv2d(3, 3, 3, padding=1)
    desc = spandrel.ImageModelDescriptor(
        network,
        state_dict=network.state_dict(),
        architecture=SimpleNamespace(name="SPAN"),
        purpose="SR",
        tags=[],
        supports_half=True,
        supports_bfloat16=True,
        scale=1,
        input_channels=3,
        output_channels=3,
        size_requirements=spandrel.SizeRequirements(minimum=32, multiple_of=16),
    )
    route = OnnxRoute("OpenVINOExecutionProvider", ep_device=object(), kind="NPU")
    wrapped = OnnxImageDescriptor(desc, route=route, size_min=32, size_mult=16)
    wrapped.prepare_tiles(250, 16)  # 282 -> rounds up to 288 (multiple of 16)
    assert wrapped.fixed_input_shape == (288, 288)
    assert wrapped.input_device == torch.device("cpu")


def test_crash_notes_and_passed_store_records(tmp_path):
    notes = _gpu_guard.CrashNotes(tmp_path)
    key = "drv|openvino-gpu:abc|OpenVINOExecutionProvider|0.2.0"
    assert notes.crashed(key) is None
    with notes.watch(key, device_id="openvino-gpu:abc", device_name="Intel GPU"):
        assert len(notes.running()) == 1
    assert notes.running() == []
    assert notes.mark(key, "preflight", device_id="openvino-gpu:abc")
    assert notes.crashed(key) == "preflight"

    passed = _gpu_guard.Passed(tmp_path)
    assert key not in passed
    passed.add(key)
    assert key in passed


def test_openvino_npu_compiler_detection(monkeypatch):
    fake_devices = [
        {
            "key": "a",
            "kind": "NPU",
            "name": "Intel AI Boost",
            "compiler": "0",
            "ep_device": object(),
        },
        {
            "key": "b",
            "kind": "NPU",
            "name": "Intel AI Boost",
            "compiler": "1.32.0",
            "ep_device": object(),
        },
    ]
    monkeypatch.setattr(_openvino, "npu_devices", lambda: fake_devices)
    assert not _openvino.npu_compiler_present(fake_devices[0])
    assert _openvino.npu_compiler_present(fake_devices[1])
    assert _openvino.intel_npu_available() is True
    # Default NPU selection picks the device that actually has a compiler.
    picked = _openvino.device_for("", kind="NPU")
    assert picked is not None and picked["key"] == "b"


def test_npu_oversized_recovery_tile_falls_back_to_cpu_without_exporting():
    network = torch.nn.Conv2d(3, 3, 3, padding=1)
    desc = spandrel.ImageModelDescriptor(
        network.eval(),
        state_dict=network.state_dict(),
        architecture=SimpleNamespace(name="SPAN"),
        purpose="SR",
        tags=[],
        supports_half=True,
        supports_bfloat16=True,
        scale=1,
        input_channels=3,
        output_channels=3,
    )
    route = OnnxRoute("OpenVINOExecutionProvider", ep_device=object(), kind="NPU")
    wrapped = OnnxImageDescriptor(desc, route=route)
    wrapped.prepare_tiles(256, 16)  # fixed_shape = (288, 288)
    exports = []
    wrapped.model._session = lambda img: exports.append(img.shape)  # type: ignore[method-assign]
    big = torch.rand(1, 3, 544, 544)
    with torch.no_grad():
        got = wrapped(big)
        want = desc(big)
    assert exports == []
    assert wrapped.model.cpu_tiles == 1
    torch.testing.assert_close(got, want)


def test_onnx_session_eviction_releases_profiler_trace():
    network = torch.nn.Conv2d(3, 3, 3, padding=1)
    desc = spandrel.ImageModelDescriptor(
        network.eval(),
        state_dict=network.state_dict(),
        architecture=SimpleNamespace(name="SPAN"),
        purpose="SR",
        tags=[],
        supports_half=True,
        supports_bfloat16=True,
        scale=1,
        input_channels=3,
        output_channels=3,
    )
    img_model = _onnx._OnnxImage(desc, OnnxRoute("CPUExecutionProvider"))
    cleaned = []
    fake_session = SimpleNamespace(end_profiling=lambda: cleaned.append("ended"))
    fake_trace = SimpleNamespace(cleanup=lambda: cleaned.append("cleaned"))
    img_model.sessions[(1, 3, 16, 16)] = {"session": fake_session, "trace": fake_trace}
    img_model._evict_oldest_session()
    assert cleaned == ["ended", "cleaned"]


@pytest.mark.parametrize("arch", ["SPAN", "PULSE", "ESRGAN"])
def test_onnx_export_and_cpu_provider_match_pytorch(arch):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    torch.manual_seed(0)
    if arch == "SPAN":
        from spandrel.architectures.SPAN import SPAN

        net = SPAN(num_in_ch=3, num_out_ch=3, feature_channels=8, upscale=2).eval()
        with torch.no_grad():
            for p in net.parameters():
                p.mul_(0.3)
        desc = spandrel.ModelLoader().load_from_state_dict(net.state_dict()).eval()
    elif arch == "PULSE":
        net = PULSE(dim=8, scale=4, n_blocks=2).eval()
        desc = (
            spandrel.ModelLoader(registry=MODEL_REGISTRY)
            .load_from_state_dict(net.state_dict())
            .eval()
        )
    else:
        from spandrel.architectures.ESRGAN import ESRGAN

        net = ESRGAN(in_nc=3, out_nc=3, num_filters=8, num_blocks=1, scale=2).eval()
        with torch.no_grad():
            for p in net.parameters():
                p.mul_(0.5)
        desc = spandrel.ModelLoader().load_from_state_dict(net.state_dict()).eval()

    wrapped = OnnxImageDescriptor(desc, route=OnnxRoute("CPUExecutionProvider"))
    sample = torch.rand(1, 3, 24, 24)
    with torch.no_grad():
        got = wrapped(sample)
        want = desc(sample)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
    wrapped.close()
