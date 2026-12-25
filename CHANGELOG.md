# Changelog

## 0.2.1

PyTorch 2.16 compatibility via `torch.export.ExportedProgram`.

- **Core ML (`_coreml.py`):** Automatically switches from `torch.jit.trace` / `.pt` to
  `torch.export.export` (`ExportedProgram`) / `.pt2` on PyTorch 2.16+ (where `torch.jit.trace`
  was removed) or when `LOCALSR_COREML_EXPORT=export` is set, preserving dynamic spatial
  dimensions for `SMALL_TRACE_ARCHITECTURES` (`SPAN`, `ESRGAN`, `RealESRGAN Compact`),
  child-process `.pt2` conversion, and registering ATen `alias` identity ops in
  `coremltools 9.0` for `FBCNN` and `NAFNet`.
- **ONNX & Intel NPU INT8 (`_onnx.py`, `_npu_int8.py`):** Added automatic fallback to
  `torch.onnx.export(..., dynamo=True)` (or opt-in via `LOCALSR_ONNX_DYNAMO=1`) and
  weight-initializer matching in `quantize_graph` so W8A8 INT8 PULSE graphs build
  identically from both TorchScript and `torch.export` ONNX graphs.
- **Packaging & CI (`pyproject.toml`, `ci.yml`):** Removed the `torch<2.16` ceiling and
  expanded GitHub Actions CI to test both PyTorch 2.15 and PyTorch 2.16 across macOS,
  Linux, and Windows.

## 0.2.0

Cross-platform NPU and ONNX accelerator release, bringing the library to parity with
LocalSR 0.8.0 RC2 on Apple silicon and adding Intel Core Ultra NPUs, Intel OpenVINO GPUs
and Windows DirectML GPUs.

- **Apple Neural Engine (LocalSR 0.8.0 RC2 parity):**
  - Exact 17x17 to 9x9 depthwise kernel decomposition (`_plksr_ane.py`), moving RealPLKSR
    (>1x) onto the Neural Engine (`CPU_AND_NE`, recipe `r2`) instead of Core ML GPU while
    keeping 1x GroupNorm denoisers on PyTorch.
  - Measured whole-frame Neural Engine execution for Live x2 PULSE (`1280x720` and
    `720x1280`, default `halo=0`, 18.18 fps on M1 Pro) and LocalSR Photo S video clips,
    using Mach `host_statistics64` available-memory checks without external `psutil`.
  - Scoped sustained-video Neural Engine routing for 4x RealESRGAN Compact and the 1x
    Faces NAFNet checkpoint (`_ChannelLayerNorm`).
  - Child-process Core ML conversion (`_child.py` with `sys.frozen` fallback), optional
    `background_compile=True`, dual-runner Neural Engine tile overlap (`batch_lanes` /
    `_NeuralEngineAhead`) for multi-tile photos, runtime-compiled Metal 8-bit tile
    quantization (`_mps_quantise.py`), unpadded edge tiles on `DAT` models, fast warm
    first-tile gate, cached `(path, size, mtime_ns)` SHA-256 checkpoint identities, and
    LocalSR's PyTorch inference optimizations (`_fast_cnn.py`, `_restore_kernels.py`).
- **Intel Core Ultra NPU and ONNX backends (`[openvino]` / `[intel-npu]`, `[directml]`):**
  - OpenVINO plugin execution provider discovery and execution (`_openvino.py`, `_onnx.py`)
    for Intel AI Boost NPUs (`INTEL_NPU_FP16`) and Intel GPUs on Linux and Windows x86_64.
  - Opt-in calibrated W8A8 INT8 PULSE graphs (`int8=True` / `LOCALSR_NPU_INT8=1`,
    `_npu_int8.py`) keyed by SHA-256 weight fingerprint for LocalSR Photo S and Photo M,
    with automatic same-call fallback to the FP16 NPU graph when an input fails the 45 dB
    first-tile gate.
  - Isolated child-process NPU graph compilation and GPU preflight crash guards
    (`_gpu_guard.py`, with Windows Job Object member-handle draining in `_child.py`),
    per-tile watchdog and cold-job spot re-gate on OpenVINO GPUs, a 128 px default tile
    ceiling on integrated OpenVINO GPUs, and Windows DirectX 12 adapter enumeration for
    DirectML (`_windows_adapters.py`).
  - `localsr_npu.devices()` and `AcceleratorInfo` to inspect detected NPUs, GPUs and CPU.
- **Video, CLI and CI:**
  - Fixed a PyAV `frame.side_data` reference-cycle memory leak in `read_frames` by reading
    `DISPLAYMATRIX` once on frame 0; checked both container and codec `sample_aspect_ratio`;
    migrated stream setup to `codec_context` for PyAV 19 compatibility.
  - Added optional lossless compressed audio passthrough (`keep_audio=True`), optional
    hardware decoding (`hwaccel=True`), and macOS VideoToolbox encoder quality mapping
    (`h264_videotoolbox`, `hevc_videotoolbox`, `prores_videotoolbox`) in `upscale_clip`.
  - Added the `localsr-npu` / `python -m localsr_npu` CLI (`devices`, `info`, `upscale` for
    images and videos, `bench`) and multi-OS GitHub Actions CI (`macos-15`, `ubuntu-24.04`,
    `windows-2025`).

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
