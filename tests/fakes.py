"""A fake Core ML for the gate and fallback tests: conversions and predictions without
coremltools (from LocalSR's ``tests/test_coreml_runtime.py``, 0.8.0)."""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import spandrel
import torch

from localsr_npu import _coreml as coreml_runtime
from localsr_npu import _preparation as preparation


@pytest.fixture(autouse=True)
def private_cache(monkeypatch, tmp_path):
    """No test reads or writes the user's own Core ML or ONNX cache."""
    monkeypatch.setattr(coreml_runtime, "default_cache_directory", lambda: tmp_path / "coreml")
    monkeypatch.setenv("LOCALSR_ONNX_GATE_CACHE", str(tmp_path / "onnx"))


class FakeProgram:
    stores: dict = {}
    conversions = 0
    fail_conversion = False

    def __init__(self, root, architecture, identity, shape):
        self.shape = shape
        self.key = (identity, shape)
        self.compiled = SimpleNamespace(exists=lambda: True)
        self.verdicts = FakeProgram.stores.setdefault(self.key, {})
        self.compiled_ready = False

    def verdict(self, unit):
        return self.verdicts.get(unit)

    def store_verdict(self, unit, verdict):
        self.verdicts[unit] = verdict

    def clear_timeouts(self, units):
        for unit in units:
            if self.verdicts.get(unit, {}).get("timed_out"):
                del self.verdicts[unit]

    def ensure_compiled(self, source, input_channels):
        FakeProgram.conversions += 1
        if FakeProgram.fail_conversion:
            raise RuntimeError("unsupported op")

    def compile_in_child(self, source, input_channels):
        self.ensure_compiled(source, input_channels)


class FakeRunner:
    def __init__(self, unit, behaviour, reference):
        self.unit, self.behaviour, self.reference, self.calls = unit, behaviour, reference, 0

    release = threading.Event()

    def predict(self, inputs):
        self.calls += 1
        if self.behaviour == "hang-predict":
            FakeRunner.release.wait()
        if self.behaviour == "raise":
            raise RuntimeError("ANE error")
        output = self.reference(torch.from_numpy(inputs["image"])).numpy()
        if self.behaviour == "hang-predict":
            return {"restored": output}
        # "flat-only": right on a tile without detail, wrong on real content, like an
        # FP16 program that overflows only where the picture has structure.
        matches = self.behaviour == "match" or (
            self.behaviour == "flat-only" and float(np.std(inputs["image"])) < 0.01
        )
        return {"restored": output if matches else np.zeros_like(output)}


def tiny_descriptor(name="SPAN"):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 12, 3, padding=1), torch.nn.PixelShuffle(2))
    with torch.no_grad():
        model[0].weight.mul_(0.1)
    return spandrel.ImageModelDescriptor(
        model.eval(),
        state_dict=model.state_dict(),
        architecture=SimpleNamespace(name=name),
        purpose="SR",
        tags=[],
        supports_half=True,
        supports_bfloat16=True,
        scale=2,
        input_channels=3,
        output_channels=3,
    )


@pytest.fixture
def fake_coreml(monkeypatch):
    FakeProgram.stores = {}
    FakeProgram.conversions = 0
    FakeProgram.fail_conversion = False
    behaviours = {}
    runners = []
    loads = []
    hang = threading.Event()
    original = tiny_descriptor()

    def reference(image):
        with torch.no_grad():
            return original.model(image)

    def load(path, unit):
        behaviour = behaviours.get(unit, "match")
        loads.append(unit)
        if behaviour == "hang":
            # A compile that does not return until the test lets it.
            hang.wait()
        if behaviour == "memory":
            raise MemoryError("Core ML could not allocate memory")
        runner = FakeRunner(unit, behaviour, reference)
        runners.append(runner)
        return runner

    class Compiled:
        def __truediv__(self, _name):
            return SimpleNamespace(exists=lambda: True)

    def program(root, architecture, identity, shape):
        value = FakeProgram(root, architecture, identity, shape)
        value.compiled = Compiled()
        return value

    monkeypatch.setattr(coreml_runtime, "_Program", program)
    monkeypatch.setattr(coreml_runtime, "_load_compiled", load)
    monkeypatch.setattr(
        coreml_runtime._CoreMLImage,
        "_time",
        staticmethod(lambda function, synchronize=None, repeats=2: 1.0),
    )
    preparation._abandoned.clear()
    yield SimpleNamespace(
        behaviours=behaviours, runners=runners, original=original, loads=loads, hang=hang
    )
    hang.set()
    deadline = time.monotonic() + 2
    while preparation.busy_slot("coreml") and time.monotonic() < deadline:
        time.sleep(0.01)
