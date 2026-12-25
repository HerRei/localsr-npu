"""W8A8 INT8 graphs for PULSE on an Intel NPU (_npu_int8.py)."""

import json

import numpy as np
import pytest
import torch

from localsr_npu import _npu_int8, _onnx
from localsr_npu._onnx import OnnxRoute
from localsr_npu._pulse import PULSE, PULSEArch


def test_the_shipped_scales_cover_photo_s_and_m_body_convolutions():
    table = json.loads(_npu_int8.QPARAMS_PATH.read_text(encoding="utf-8"))
    by_name = {entry["name"]: entry for entry in table["models"].values()}
    assert set(by_name) == {
        "4xLocalSRPhoto_PULSE-64x8.safetensors",
        "4xLocalSRPhoto_PULSE-96x12.safetensors",
    }
    for name, (blocks, dim) in {
        "4xLocalSRPhoto_PULSE-64x8.safetensors": (8, 64),
        "4xLocalSRPhoto_PULSE-96x12.safetensors": (12, 96),
    }.items():
        convs = by_name[name]["convs"]
        assert set(convs) == {f"/body/body.{i}/conv{j}/Conv" for i in range(blocks) for j in (1, 2)}
        for conv, entry in convs.items():
            assert entry["input_scale"] > 0 and len(entry["weight_scale"]) == dim
            assert min(entry["weight_scale"]) > 0
            assert entry["input_dtype"] == ("uint8" if conv.endswith("conv2/Conv") else "int8")


def test_enabled_respects_explicit_and_env_settings(monkeypatch):
    monkeypatch.delenv(_npu_int8.ENV, raising=False)
    assert _npu_int8.enabled(None) is False
    assert _npu_int8.enabled(True) is True
    assert _npu_int8.enabled(False) is False

    monkeypatch.setenv(_npu_int8.ENV, "1")
    assert _npu_int8.enabled(None) is True
    assert _npu_int8.enabled(False) is False

    monkeypatch.setenv(_npu_int8.ENV, "0")
    assert _npu_int8.enabled(None) is False
    assert _npu_int8.enabled(True) is True

    with pytest.raises(ValueError, match="int8"):
        _npu_int8.enabled("bogus")  # type: ignore[arg-type]


def _pulse_descriptor(seed=0, dim=8, blocks=2):
    torch.manual_seed(seed)
    model = PULSE(dim=dim, scale=4, n_blocks=blocks)
    with torch.no_grad():
        model.head[0].weight.mul_(300)
    return PULSEArch().load(model.state_dict())


def _body_convs(model):
    return {
        f"/body/body.{i}/conv{j}/Conv": getattr(block, f"conv{j}")
        for i, block in enumerate(model.body)
        for j in (1, 2)
    }


def _calibrate(model, image) -> dict:
    convs, seen = _body_convs(model), {}

    def hook(name):
        def record(_module, inputs, _output):
            seen[name] = inputs[0].abs().max()

        return record

    hooks = [conv.register_forward_hook(hook(name)) for name, conv in convs.items()]
    with torch.no_grad():
        model(image)
    for handle in hooks:
        handle.remove()
    params = {}
    for name, conv in convs.items():
        unsigned = name.endswith("conv2/Conv")
        params[name] = {
            "input_scale": float(seen[name]) / (255 if unsigned else 127),
            "input_zero_point": 0,
            "input_dtype": "uint8" if unsigned else "int8",
            "weight_scale": (conv.weight.abs().amax(dim=(1, 2, 3)) / 127).tolist(),
        }
    return {"convs": params}


def _fake_quant_reference(model, params, image):
    convs = _body_convs(model)
    originals = {}

    def make(name, conv):
        entry = params["convs"][name]
        lo, hi = (0, 255) if entry["input_dtype"] == "uint8" else (-128, 127)
        w_scale = torch.tensor(entry["weight_scale"]).view(-1, 1, 1, 1)
        weight = torch.clamp(torch.round(conv.weight / w_scale), -128, 127) * w_scale

        def forward(x):
            s = entry["input_scale"]
            xq = torch.clamp(torch.round(x / s), lo, hi) * s
            return torch.nn.functional.conv2d(xq, weight, None, 1, 1)

        return forward

    for name, conv in convs.items():
        originals[name] = conv.forward
        conv.forward = make(name, conv)
    try:
        with torch.no_grad():
            return model(image).numpy()
    finally:
        for name, conv in convs.items():
            conv.forward = originals[name]


def _export(desc, side=32) -> bytes:
    route = OnnxRoute("CPUExecutionProvider")
    return _onnx._OnnxImage(desc, route)._export(torch.zeros(1, 3, side, side))


def test_the_int8_graph_computes_what_its_scales_say():
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    desc = _pulse_descriptor()
    image = torch.rand(1, 3, 32, 32)
    params = _calibrate(desc.model, image)
    graph = _export(desc)
    quantized = _npu_int8.quantize_graph(graph, params)

    nodes = onnx.load_from_string(quantized).graph.node
    assert sum(n.op_type == "QuantizeLinear" for n in nodes) == 4
    producers = {o: n for n in nodes for o in n.output}
    for n in nodes:
        if n.op_type == "Conv" and "/body/" not in n.name:
            assert all(
                producers.get(i) is None or producers[i].op_type != "DequantizeLinear"
                for i in n.input
            ), n.name

    def run(g, *, fuse: bool = True):
        options = ort.SessionOptions()
        if not fuse:
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        return ort.InferenceSession(
            g, sess_options=options, providers=["CPUExecutionProvider"]
        ).run(None, {"image": image.numpy()})[0]

    want = _fake_quant_reference(desc.model, params, image)
    # Canonical QDQ evaluation matches fake-quant float32 conv2d within float32 precision.
    got_exact = run(quantized, fuse=False)
    assert np.max(np.abs(got_exact - want)) < 1e-4
    # Optimized QLinearConv fusion on AVX-512 VNNI uses reciprocal multiply (x * (1/s)),
    # which can move an occasional half-way tie by 1 quantization bin while keeping tight mean error.
    got_fused = run(quantized, fuse=True)
    assert np.mean(np.abs(got_fused - want)) < 5e-3
    diff = np.abs(got_exact - run(graph, fuse=False))
    assert 0 < diff.max() < 0.1


def test_a_graph_without_the_measured_convolutions_is_refused():
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    desc = _pulse_descriptor(blocks=2)
    params = _calibrate(_pulse_descriptor(blocks=3).model, torch.rand(1, 3, 16, 16))
    with pytest.raises(ValueError, match="lacks"):
        _npu_int8.quantize_graph(_export(desc, 16), params)


def test_the_npu_route_exports_the_int8_graph_until_its_check_rejects_it(monkeypatch):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    desc = _pulse_descriptor()
    params = _calibrate(desc.model, torch.rand(1, 3, 16, 16))
    monkeypatch.setattr(
        _npu_int8,
        "_table",
        lambda: {"models": {_npu_int8.weights_fingerprint(desc.model): params}},
    )
    route = OnnxRoute(
        "OpenVINOExecutionProvider", ep_device=object(), kind="NPU", identity="npu-test"
    )
    model = _onnx._OnnxImage(desc, route, int8=True)

    def quantizers(graph):
        return sum(n.op_type == "QuantizeLinear" for n in onnx.load_from_string(graph).graph.node)

    graph = model._export(torch.zeros(1, 3, 16, 16))
    assert quantizers(graph) == 4 and model.int8_graph
    key = model._verdict_key(_onnx.hashlib.sha256(graph).hexdigest()[:24], "npu-fp16")
    model.verdicts.put(key, {"accepted": False, "reason": "psnr"})
    fp16 = model._export(torch.zeros(1, 3, 16, 16))
    assert quantizers(fp16) == 0 and not model.int8_graph

    default_fp16 = _onnx._OnnxImage(desc, route, int8=None)
    assert quantizers(default_fp16._export(torch.zeros(1, 3, 16, 16))) == 0

    disabled = _onnx._OnnxImage(desc, route, int8=False)
    assert quantizers(disabled._export(torch.zeros(1, 3, 16, 16))) == 0

    gpu = _onnx._OnnxImage(
        desc, OnnxRoute("OpenVINOExecutionProvider", ep_device=object()), int8=True
    )
    assert quantizers(gpu._export(torch.zeros(1, 3, 16, 16))) == 0


def test_rejected_int8_graph_falls_back_to_fp16_npu_in_the_same_call(monkeypatch):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    desc = _pulse_descriptor()
    params = _calibrate(desc.model, torch.rand(1, 3, 16, 16))
    # Corrupt one scale so INT8 fails the 45 dB PSNR gate while FP16 passes.
    first_conv = next(iter(params["convs"].values()))
    first_conv["input_scale"] = 50.0
    monkeypatch.setattr(
        _npu_int8,
        "_table",
        lambda: {"models": {_npu_int8.weights_fingerprint(desc.model): params}},
    )
    route = OnnxRoute(
        "OpenVINOExecutionProvider", ep_device=object(), kind="NPU", identity="npu-fallback-test"
    )
    wrapped = _onnx.OnnxImageDescriptor(desc, route=route, int8=True)
    opened_quantizers: list[int] = []

    class FakeSession:
        def __init__(self, graph: bytes):
            self._inner = ort.InferenceSession(graph, providers=["CPUExecutionProvider"])

        def disable_fallback(self):
            pass

        def get_providers(self):
            return ["OpenVINOExecutionProvider"]

        def get_provider_graph_assignment_info(self):
            from types import SimpleNamespace

            return [SimpleNamespace(ep_name="OpenVINOExecutionProvider", get_nodes=lambda: [1])]

        def run(self, outputs, feed, options=None):
            return self._inner.run(outputs, feed)

    def fake_create(self_img, graph: bytes, config: tuple, graph_hash: str = ""):
        q = sum(n.op_type == "QuantizeLinear" for n in onnx.load_from_string(graph).graph.node)
        opened_quantizers.append(q)
        return FakeSession(graph), None

    monkeypatch.setattr(_onnx._OnnxImage, "_create", fake_create)
    sample = _onnx._test_pattern((1, 3, 32, 32))
    out = wrapped(sample)
    with torch.no_grad():
        expected = desc(sample)
    # First tried INT8 (4 QuantizeLinear nodes), rejected on PSNR, then retried FP16 (0) in the same call!
    assert opened_quantizers == [4, 0]
    assert wrapped.active_unit == "INTEL_NPU_FP16"
    assert not wrapped.using_cpu_fallback
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


def test_quantize_graph_supports_dynamo_torch_export_onnx(monkeypatch):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")

    monkeypatch.setenv("LOCALSR_ONNX_DYNAMO", "1")
    desc = _pulse_descriptor()
    image = torch.rand(1, 3, 32, 32)
    params = _calibrate(desc.model, image)
    graph = _export(desc, 32)
    quantized = _npu_int8.quantize_graph(graph, params)
    nodes = onnx.load_from_string(quantized).graph.node
    assert sum(n.op_type == "QuantizeLinear" for n in nodes) == 4
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    got = ort.InferenceSession(
        quantized, sess_options=options, providers=["CPUExecutionProvider"]
    ).run(None, {"image": image.numpy()})[0]
    want = _fake_quant_reference(desc.model, params, image)
    assert np.max(np.abs(got - want)) < 1e-4
