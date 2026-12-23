"""Reading checkpoints: Spandrel architectures and PULSE, tensors only, nothing executed."""

import pickle

import pytest
import torch
from helpers import tiny_esrgan, tiny_pulse, tiny_span

import localsr_npu
from localsr_npu._model import UnsupportedCheckpointError, describe, read_checkpoint


@pytest.mark.parametrize(
    ("make", "architecture", "scale"),
    [(tiny_span, "SPAN", 2), (tiny_pulse, "PULSE", 4), (tiny_esrgan, "ESRGAN", 2)],
)
def test_safetensors_checkpoints_are_recognised(tmp_path, make, architecture, scale):
    path = make(tmp_path)
    info = describe(read_checkpoint(path), path.name)
    assert (info.architecture, info.scale) == (architecture, scale)
    assert (info.in_channels, info.out_channels) == (3, 3)
    assert info.filename == path.name


def test_pth_checkpoints_load_as_tensors_only(tmp_path):
    from safetensors.torch import load_file

    state = load_file(tiny_span(tmp_path))
    path = tmp_path / "span.pth"
    torch.save({"params_ema": state}, path)
    assert read_checkpoint(path).architecture.name == "SPAN"


class _RunsCode:
    def __reduce__(self):
        return (print, ("this must never run",))


def test_a_pickle_that_would_run_code_is_refused(tmp_path, capsys):
    path = tmp_path / "evil.pth"
    with path.open("wb") as handle:
        pickle.dump({"weight": _RunsCode()}, handle)
    with pytest.raises(UnsupportedCheckpointError, match="could not be read"):
        read_checkpoint(path)
    assert "this must never run" not in capsys.readouterr().out


@pytest.mark.parametrize("suffix", [".pt", ".onnx", ".bin", ""])
def test_other_formats_are_refused(tmp_path, suffix):
    path = tmp_path / f"model{suffix}"
    path.write_bytes(b"\0" * 16)
    with pytest.raises(UnsupportedCheckpointError, match="reads .safetensors, .pth and .ckpt"):
        read_checkpoint(path)


def test_an_unknown_network_is_refused(tmp_path):
    from safetensors.torch import save_file

    path = tmp_path / "unknown.safetensors"
    save_file({"mystery.weight": torch.zeros(4, 4)}, path)
    with pytest.raises(UnsupportedCheckpointError, match="not one Spandrel or PULSE recognises"):
        read_checkpoint(path)


def test_a_grey_model_is_refused_by_the_upscaler(tmp_path):
    from safetensors.torch import save_file
    from spandrel.architectures.SPAN import SPAN

    network = SPAN(num_in_ch=1, num_out_ch=1, feature_channels=8, upscale=2)
    path = tmp_path / "grey.safetensors"
    save_file({k: v.contiguous() for k, v in network.state_dict().items()}, path)
    with pytest.raises(ValueError, match="RGB checkpoints"):
        localsr_npu.Upscaler(path, device="cpu", cache_dir=tmp_path / "c")


def test_the_pulse_registry_leaves_spandrels_own_registry_alone():
    import spandrel

    from localsr_npu._model import MODEL_REGISTRY

    assert "PULSE" in {support.architecture.id for support in MODEL_REGISTRY}
    assert "PULSE" not in {support.architecture.id for support in spandrel.MAIN_REGISTRY}
