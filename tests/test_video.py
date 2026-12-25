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


def test_read_frames_does_not_leak_video_frames_via_side_data_cycles(tmp_path):
    """Accessing frame.side_data on every frame creates a Cython SideDataContainer reference
    cycle in PyAV. Reading DISPLAYMATRIX once on frame 0 lets frames 1..N-1 free immediately."""
    import gc

    clip = write_lossless_clip(tmp_path / "leak_check.mkv", textured_frames(20, 32, 32))
    gc.collect()
    before_ids = {id(obj) for obj in gc.get_objects() if isinstance(obj, av.VideoFrame)}
    gc.disable()
    try:
        decoded = sum(1 for _ in localsr_npu.read_frames(clip))
        assert decoded == 20
        leaked = [
            obj
            for obj in gc.get_objects()
            if isinstance(obj, av.VideoFrame) and id(obj) not in before_ids
        ]
        assert len(leaked) <= 2, f"Leaked {len(leaked)} av.VideoFrame objects without GC"
    finally:
        gc.enable()
        gc.collect()


def _write_mp4_with_tkhd_matrix(path, frames, matrix_3x3):
    """Write an H.264 MP4 and patch its tkhd 3x3 display matrix (9 big-endian int32s)."""
    import struct

    height, width = frames[0].shape[:2]
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=24, options={"crf": "0"})
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv444p"
        for idx, rgb in enumerate(frames):
            vf = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(format="yuv444p")
            vf.pts = idx
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    data = bytearray(path.read_bytes())
    atom = data.index(b"tkhd")
    assert data[atom + 4] == 0  # version-0 track header
    struct.pack_into(">9i", data, atom + 44, *matrix_3x3)
    path.write_bytes(data)
    return path


@pytest.mark.parametrize(
    ("matrix", "expected_shape"),
    [
        # 90 deg rotation + iPhone-style positive-bounds translation in bottom row
        ([0, 1 << 16, 0, -(1 << 16), 0, 0, 32 << 16, 0, 1 << 30], (48, 32, 3)),
        # 180 deg rotation
        ([-(1 << 16), 0, 0, 0, -(1 << 16), 0, 48 << 16, 32 << 16, 1 << 30], (32, 48, 3)),
        # 270 deg rotation
        ([0, -(1 << 16), 0, 1 << 16, 0, 0, 0, 48 << 16, 1 << 30], (48, 32, 3)),
    ],
    ids=["rot90-translated", "rot180", "rot270"],
)
def test_rotated_mp4_display_matrix_is_probed_decoded_and_upscaled(
    tmp_path, matrix, expected_shape
):
    frames = textured_frames(3, 32, 48)
    clip = _write_mp4_with_tkhd_matrix(tmp_path / "rotated.mp4", frames, matrix)
    info = localsr_npu.probe(clip)
    assert (info.height, info.width) == expected_shape[:2]
    decoded = list(localsr_npu.read_frames(clip))
    assert len(decoded) == 3 and decoded[0].shape == expected_shape

    model = tiny_span(tmp_path)
    out = localsr_npu.upscale_clip(clip, tmp_path / "out.mkv", model, device="cpu")
    out_info = localsr_npu.probe(out.output_path)
    assert (out_info.height, out_info.width) == (expected_shape[0] * 2, expected_shape[1] * 2)


def test_anamorphic_sar_video_is_widened_before_upscaling(tmp_path):
    frames = textured_frames(2, 32, 48)
    clip = tmp_path / "anamorphic.mkv"
    with av.open(str(clip), "w") as container:
        stream = container.add_stream("libx264", rate=24, options={"crf": "0", "sar": "2:1"})
        stream.width, stream.height, stream.pix_fmt = 48, 32, "yuv444p"
        stream.sample_aspect_ratio = Fraction(2, 1)
        stream.codec_context.sample_aspect_ratio = Fraction(2, 1)
        for idx, rgb in enumerate(frames):
            vf = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(format="yuv444p")
            vf.pts = idx
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)

    info = localsr_npu.probe(clip)
    assert (info.width, info.height) == (96, 32)
    decoded = list(localsr_npu.read_frames(clip))
    assert decoded[0].shape == (32, 96, 3)

    model = tiny_span(tmp_path)
    out = localsr_npu.upscale_clip(clip, tmp_path / "out.mkv", model, device="cpu")
    out_info = localsr_npu.probe(out.output_path)
    assert (out_info.width, out_info.height) == (192, 64)


def test_keep_audio_copies_compressed_audio_stream(tmp_path):
    clip = tmp_path / "with_audio.mp4"
    frames = textured_frames(4, 32, 32)
    with av.open(str(clip), "w") as container:
        v = container.add_stream("libx264", rate=24, options={"crf": "18"})
        v.width, v.height, v.pix_fmt = 32, 32, "yuv420p"
        a = container.add_stream("aac", rate=48000)
        for idx, rgb in enumerate(frames):
            vf = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            vf.pts = idx
            for pkt in v.encode(vf):
                container.mux(pkt)
            af = av.AudioFrame.from_ndarray(
                np.zeros((1, 1024), dtype=np.float32), format="fltp", layout="mono"
            )
            af.sample_rate = 48000
            af.pts = idx * 1024
            for pkt in a.encode(af):
                container.mux(pkt)
        for pkt in v.encode():
            container.mux(pkt)
        for pkt in a.encode():
            container.mux(pkt)

    model = tiny_span(tmp_path)
    with_sound = tmp_path / "with_sound.mp4"
    localsr_npu.upscale_clip(
        clip, with_sound, model, codec="libx264", keep_audio=True, device="cpu"
    )
    with av.open(str(with_sound)) as check:
        assert len(check.streams.video) == 1
        assert len(check.streams.audio) == 1
        assert check.streams.audio[0].codec_context.name == "aac"
        assert sum(1 for _ in check.decode(check.streams.audio[0])) >= 4

    silent = tmp_path / "silent.mp4"
    localsr_npu.upscale_clip(clip, silent, model, codec="libx264", keep_audio=False, device="cpu")
    with av.open(str(silent)) as check:
        assert len(check.streams.audio) == 0


def test_keep_audio_interleaves_packets_on_long_clips_above_10s(tmp_path):
    """Regression test: clips > 10 s must interleave audio and video progressively so
    FFmpeg's max_interleave_delta never flushes video ahead of t=0 audio packets."""
    clip = tmp_path / "long_audio.mkv"
    fps = 12
    total_frames = 156  # 13 seconds (> 10 s max_interleave_delta)
    frame_rgb = textured_frames(1, 16, 16)[0]
    with av.open(str(clip), "w") as container:
        v = container.add_stream("libx264", rate=fps, options={"crf": "28"})
        v.codec_context.width, v.codec_context.height = 16, 16
        v.codec_context.pix_fmt = "yuv420p"
        v.time_base = Fraction(1, fps)
        a = container.add_stream("aac", rate=48000)
        samples_per_video_frame = 48000 // fps  # 4000 samples
        for idx in range(total_frames):
            vf = av.VideoFrame.from_ndarray(frame_rgb, format="rgb24")
            vf.pts = idx
            for pkt in v.encode(vf):
                container.mux(pkt)
            af = av.AudioFrame.from_ndarray(
                np.zeros((1, samples_per_video_frame), dtype=np.float32),
                format="fltp",
                layout="mono",
            )
            af.sample_rate = 48000
            af.pts = idx * samples_per_video_frame
            for pkt in a.encode(af):
                container.mux(pkt)
        for pkt in v.encode():
            container.mux(pkt)
        for pkt in a.encode():
            container.mux(pkt)

    model = tiny_span(tmp_path)
    out = tmp_path / "long_out.mkv"
    localsr_npu.upscale_clip(clip, out, model, codec="libx264", keep_audio=True, device="cpu")
    with av.open(str(out)) as check:
        timestamps = [
            float(pkt.dts * pkt.time_base)
            for pkt in check.demux()
            if pkt.dts is not None and pkt.time_base is not None
        ]
    assert len(timestamps) > total_frames
    # Adjacent muxed packets across streams must stay close in time (never jumping backwards > 2 s).
    worst_backward_jump = min(b - a for a, b in zip(timestamps, timestamps[1:], strict=False))
    assert worst_backward_jump > -2.0, f"Non-interleaved backward jump: {worst_backward_jump:.2f} s"


def test_upscale_clip_refuses_same_source_and_destination(tmp_path):
    clip = write_lossless_clip(tmp_path / "same.mkv", textured_frames(2, 16, 16))
    before = clip.read_bytes()
    model = tiny_span(tmp_path)
    with pytest.raises(ValueError, match="same file"):
        localsr_npu.upscale_clip(clip, clip, model, device="cpu")
    assert clip.read_bytes() == before


@pytest.mark.skipif(__import__("sys").platform != "darwin", reason="VideoToolbox is macOS-only")
def test_videotoolbox_encode_and_hwaccel_decode(tmp_path):
    clip = write_lossless_clip(tmp_path / "src.mkv", textured_frames(4, 64, 64))
    model = tiny_span(tmp_path)
    out = tmp_path / "vt.mp4"
    result = localsr_npu.upscale_clip(
        clip,
        out,
        model,
        codec="h264_videotoolbox",
        crf=20,
        hwaccel=True,
        device="cpu",
    )
    assert result.frames == 4
    decoded = list(localsr_npu.read_frames(out, hwaccel=True))
    assert len(decoded) == 4 and decoded[0].shape == (128, 128, 3)
