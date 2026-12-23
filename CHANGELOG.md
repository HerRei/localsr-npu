# Changelog

## 0.1.0

First version, taken out of LocalSR's 0.8.0 development line.

- `Upscaler`: one Spandrel checkpoint (or a LocalSR PULSE model), 8-bit RGB frames in and
  out. On Apple silicon, SPAN, ESRGAN, FBCNN and PULSE run on the Neural Engine and PLKSR
  on the GPU through Core ML when the Core ML result passes LocalSR's gate on the first
  detailed frame; everything else runs on PyTorch (Apple GPU or CPU).
- `read_frames`, `probe` and `upscale_clip`: SDR video in, picture-only video out (lossless
  FFV1 RGB by default), with LocalSR's colour, rotation and pixel-aspect rules.
- The Core ML route is LocalSR's own code (conversion, gate, verdict cache, preparation
  limit, whole SPAN frames), so its frames are byte-identical to LocalSR's video path; the
  tests check that against the app when its source is available.
