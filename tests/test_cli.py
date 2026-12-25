"""Command-line interface tests (_cli.py)."""

import json

import numpy as np
import pytest
from helpers import textured_frames, tiny_span, write_lossless_clip

from localsr_npu._cli import main


def test_cli_devices_json(capsys):
    assert main(["devices", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["version"] == "0.2.0"
    assert isinstance(payload["npu_available"], bool)
    assert any(d["id"] == "cpu" for d in payload["devices"])


def test_cli_info_json(tmp_path, capsys):
    model = tiny_span(tmp_path)
    assert main(["info", str(model), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["architecture"] == "SPAN"
    assert payload["scale"] == 2
    assert payload["in_channels"] == 3 and payload["out_channels"] == 3


def test_cli_info_plain_text_and_same_file_guard(tmp_path, capsys):
    pil = pytest.importorskip("PIL.Image")
    model = tiny_span(tmp_path)
    assert main(["info", str(model)]) == 0
    out = capsys.readouterr().out
    assert model.name in out and "SPAN" in out and "2x" in out

    img = tmp_path / "same.png"
    pil.fromarray(textured_frames(1, 16, 16)[0], mode="RGB").save(img)
    before = img.read_bytes()
    assert main(["upscale", str(img), str(img), "-m", str(model), "--device", "cpu"]) == 1
    assert "same file" in capsys.readouterr().err
    assert img.read_bytes() == before


def test_cli_upscale_image(tmp_path, capsys):
    pil = pytest.importorskip("PIL.Image")
    model = tiny_span(tmp_path)
    src = tmp_path / "in.png"
    dst = tmp_path / "out.png"
    frame = textured_frames(1, 24, 32)[0]
    pil.fromarray(frame, mode="RGB").save(src)

    code = main(
        [
            "upscale",
            str(src),
            str(dst),
            "--model",
            str(model),
            "--device",
            "cpu",
            "--cache-dir",
            str(tmp_path / "cache"),
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["kind"] == "image"
    assert payload["output_size"] == [64, 48]
    assert payload["backend"] == "cpu"
    saved = np.asarray(pil.open(dst).convert("RGB"))
    assert saved.shape == (48, 64, 3)


def test_cli_upscale_video_and_bench(tmp_path, capsys):
    pytest.importorskip("av")
    model = tiny_span(tmp_path)
    src = write_lossless_clip(tmp_path / "in.mkv", textured_frames(3, 24, 32))
    dst = tmp_path / "out.mkv"

    code = main(
        [
            "upscale",
            str(src),
            str(dst),
            "-m",
            str(model),
            "--device",
            "cpu",
            "--json",
        ]
    )
    assert code == 0
    up_payload = json.loads(capsys.readouterr().out)
    assert up_payload["kind"] == "video" and up_payload["frames"] == 3

    code = main(
        [
            "bench",
            "-m",
            str(model),
            "--device",
            "cpu",
            "--size",
            "32x24",
            "--warmup",
            "1",
            "--frames",
            "2",
            "--json",
        ]
    )
    assert code == 0
    bench_payload = json.loads(capsys.readouterr().out)
    assert bench_payload["architecture"] == "SPAN"
    assert bench_payload["output_size"] == [64, 48]
    assert bench_payload["fps"] > 0
