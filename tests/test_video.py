"""Clips: LocalSR's SDR decode rules, the lossless writer and upscale_clip (any OS, on the CPU)."""

from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
from helpers import textured_frames, tiny_span, write_lossless_clip

pytest.importorskip("av", reason="video tests need PyAV (pip install 'localsr-npu[video]')")

import av  # noqa: E402

import localsr_npu  # noqa: E402
from localsr_npu import _video  # noqa: E402


def test_a_lossless_clip_reads_back_exactly(tmp_path):
    frames = textured_frames(5, 36, 52)
    clip = write_lossless_clip(tmp_path / "clip.mkv", frames)
    read = list(localsr_npu.read_frames(clip))
    assert len(read) == 5
    for original, decoded in zip(frames, read, strict=True):
        np.testing.assert_array_equal(decoded, original)
        assert decoded.flags.c_contiguous


def test_probe_reports_size_rate_count_and_codec(tmp_path):
    clip = write_lossless_clip(tmp_path / "clip.mkv", textured_frames(3, 36, 52), fps=30)
    info = localsr_npu.probe(clip)
    assert (info.width, info.height, info.codec) == (52, 36, "ffv1")
    assert info.fps == pytest.approx(30.0)


def test_a_file_without_video_is_refused(tmp_path):
    path = tmp_path / "audio.mka"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("pcm_s16le", rate=8000)
        frame = av.AudioFrame.from_ndarray(
            np.zeros((1, 800), dtype=np.int16), format="s16", layout="mono"
        )
        frame.sample_rate = 8000
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with pytest.raises(ValueError, match="no video stream"):
        localsr_npu.probe(path)
    with pytest.raises(ValueError, match="no video stream"):
        list(localsr_npu.read_frames(path))


def _tagged_clip(path, frames, *, transfer=None, matrix=None, color_range=None):
    height, width = frames[0].shape[:2]
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=24)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv444p"
        if transfer is not None:
            stream.codec_context.color_trc = transfer
        if matrix is not None:
            stream.codec_context.colorspace = matrix
        if color_range is not None:
            stream.codec_context.color_range = color_range
        for index, rgb in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(format="yuv444p")
            frame.pts = index
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


@pytest.mark.parametrize("transfer", [16, 18], ids=["pq", "hlg"])
def test_hdr_video_is_refused(tmp_path, transfer):
    clip = _tagged_clip(tmp_path / "hdr.mkv", textured_frames(2, 32, 32), transfer=transfer)
    with pytest.raises(ValueError, match="SDR video only"):
        list(localsr_npu.read_frames(clip))


def test_untagged_sd_and_hd_get_localsrs_matrices():
    pick = _video._sdr_matrix_and_range
    assert pick(0, 0, 0, width=720, height=576, pix_fmt="yuv420p") == (6, 1)
    assert pick(0, 0, 0, width=1280, height=720, pix_fmt="yuv420p") == (1, 1)
    assert pick(0, 0, 0, width=640, height=720, pix_fmt="yuv420p") == (1, 1)
    # Tags win over the size rule; primaries stand in for a missing matrix.
    assert pick(0, 9, 0, width=720, height=576, pix_fmt="yuv420p") == (9, 1)
    assert pick(1, 0, 0, width=720, height=576, pix_fmt="yuv420p") == (1, 1)
    # Full range from the tag or from a JPEG-range format.
    assert pick(0, 0, 2, width=720, height=576, pix_fmt="yuv420p") == (6, 2)
    assert pick(0, 0, 0, width=720, height=576, pix_fmt="yuvj420p") == (6, 2)


def test_the_matrix_tag_changes_the_decoded_colours(tmp_path):
    frames = textured_frames(1, 32, 48)
    bt601 = _tagged_clip(tmp_path / "601.mkv", frames, matrix=6, color_range=1)
    bt709 = _tagged_clip(tmp_path / "709.mkv", frames, matrix=1, color_range=1)
    first = next(localsr_npu.read_frames(bt601)).astype(int)
    second = next(localsr_npu.read_frames(bt709)).astype(int)
    assert np.abs(first - second).max() > 2


def test_display_rotations_and_mirrors_are_right_angles_only():
    turns = _video._display_turns
    assert turns(np.array([[1, 0], [0, 1]])) == (0, False)
    assert turns(np.array([[0, -1], [1, 0]])) == (1, False)
    assert turns(np.array([[-1, 0], [0, -1]])) == (2, False)
    assert turns(np.array([[-1, 0], [0, 1]])) == (0, True)
    with pytest.raises(ValueError, match="right-angle"):
        turns(np.array([[0.7, -0.7], [0.7, 0.7]]))


def test_non_square_pixels_are_widened():
    stream = SimpleNamespace(sample_aspect_ratio=Fraction(4, 3))
    assert _video._square_pixel_width(stream, 720) == 960
    assert _video._square_pixel_width(SimpleNamespace(sample_aspect_ratio=None), 720) == 720
    with pytest.raises(ValueError, match="pixel aspect"):
        _video._square_pixel_width(SimpleNamespace(sample_aspect_ratio=Fraction(100)), 720)


def test_upscale_clip_writes_exactly_the_upscaled_frames(tmp_path):
    model = tiny_span(tmp_path)
    frames = textured_frames(4, 30, 44)
    clip = write_lossless_clip(tmp_path / "clip.mkv", frames, fps=25)
    seen = []
    result = localsr_npu.upscale_clip(
        clip,
        tmp_path / "out.mkv",
        model,
        device="cpu",
        cache_dir=tmp_path / "c",
        on_frame=lambda done, total: seen.append((done, total)),
    )
    assert result.frames == 4 and result.backend == "cpu" and result.compute_unit is None
    assert result.fps > 0 and result.seconds > 0
    assert [done for done, _ in seen] == [1, 2, 3, 4]
    written = list(localsr_npu.read_frames(result.output_path))
    with localsr_npu.Upscaler(model, device="cpu", cache_dir=tmp_path / "c") as upscaler:
        expected = [upscaler.upscale(frame) for frame in frames]
    for produced, wanted in zip(written, expected, strict=True):
        np.testing.assert_array_equal(produced, wanted)
    info = localsr_npu.probe(result.output_path)
    assert (info.width, info.height) == (88, 60) and info.fps == pytest.approx(25.0)


def test_upscale_clip_reuses_an_open_upscaler_and_leaves_it_open(tmp_path):
    clip = write_lossless_clip(tmp_path / "clip.mkv", textured_frames(2, 24, 32))
    with localsr_npu.Upscaler(tiny_span(tmp_path), device="cpu", cache_dir=tmp_path / "c") as up:
        first = localsr_npu.upscale_clip(clip, tmp_path / "a.mp4", codec="libx264", upscaler=up)
        second = localsr_npu.upscale_clip(clip, tmp_path / "b.mkv", upscaler=up)
        up.upscale(textured_frames(1, 8, 8)[0])  # still open
    assert first.frames == second.frames == 2
    assert localsr_npu.probe(first.output_path).codec == "h264"


def test_upscale_clip_needs_a_model(tmp_path):
    with pytest.raises(ValueError, match="model_path or an open upscaler"):
        localsr_npu.upscale_clip(tmp_path / "in.mkv", tmp_path / "out.mkv")
