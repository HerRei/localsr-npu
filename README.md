# localsr-npu

localsr-npu runs image upscaling and restoration models on the Apple Neural Engine and on
Intel Core Ultra NPUs, from Python or the command line. It takes the PyTorch checkpoints
that [Spandrel](https://github.com/chaiNNer-org/spandrel) reads (plus LocalSR's PULSE
models), converts each checkpoint once for the machine's NPU, checks the compiled program
against PyTorch on a real tile, and uses it only when the output matches and is fast
enough. Frames go in and come out as 8-bit RGB NumPy arrays; helpers and a CLI handle
images and video clips.

It is the NPU and accelerator runtime of [LocalSR](https://localsr.com), taken out of the
desktop app as a standalone library. On Apple silicon its Core ML route is LocalSR 0.8.0's
own code, producing byte-identical frames to LocalSR's video path (see
[Measured](#measured)). On Linux and Windows it adds LocalSR's OpenVINO NPU/GPU and
DirectML routes, with tuned PyTorch fallback everywhere else.

## Install

Python 3.11 or later. Clone the repository and install with the extras that match your
machine:

```sh
git clone https://github.com/HerRei/localsr-npu.git

# Apple silicon Mac (Core ML Neural Engine + image/video I/O)
pip install "./localsr-npu[coreml,image,video]"

# Linux or Windows x86_64 with Intel Core Ultra NPU or Intel GPU
pip install "./localsr-npu[openvino,image,video]"

# Windows with DirectML GPUs (install separately from openvino's plain onnxruntime)
pip install "./localsr-npu[directml,image,video]"
```

The extras are optional:

- `coreml`: `coremltools` and `pyobjc-framework-CoreML`, for the Neural Engine and Core ML
  GPU on Apple silicon Macs.
- `openvino` (alias `intel-npu`): `onnx`, `onnxruntime` (`>=1.28` on Linux so
  `/sys/class/accel` NPUs enumerate) and `onnxruntime-ep-openvino`, for Intel Core Ultra
  NPUs and Intel GPUs on Linux and Windows x86_64.
- `directml`: `onnx` and `onnxruntime-directml`, for DirectX 12 GPUs on Windows. Keep
  `openvino` and `directml` in separate environments when installing from extras, because
  `onnxruntime` and `onnxruntime-directml` share the `onnxruntime` module name.
- `image`: Pillow, for image files in the CLI.
- `video`: PyAV, for `read_frames`, `probe` and `upscale_clip`.

PyTorch, Spandrel, NumPy and safetensors are always installed.

## Example

```python
import numpy as np
import localsr_npu

print(localsr_npu.available())  # True when Apple Core ML or an Intel NPU with compiler is ready
for dev in localsr_npu.devices():
    print(dev.id, dev.kind, dev.backend, dev.usable, dev.name)

with localsr_npu.Upscaler("4xNomosUni_span_multijpg.pth") as upscaler:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)  # any H x W x 3 uint8 RGB frame
    big = upscaler.upscale(frame)                     # (1440, 2560, 3) uint8
    print(upscaler.backend, upscaler.compute_unit)    # e.g. mps+coreml CPU_AND_NE

    for out in upscaler.upscale_frames(localsr_npu.read_frames("clip.mp4")):
        ...                                           # your own writer

# Or a whole clip (lossless FFV1 RGB by default, or H.264/HEVC/VideoToolbox with audio copy):
result = localsr_npu.upscale_clip(
    "clip.mp4",
    "clip-x4.mp4",
    "4xNomosUni_span_multijpg.pth",
    codec="libx264",
    keep_audio=True,
)
print(f"{result.frames} frames at {result.fps:.1f} fps on {result.compute_unit}")
```

The first use of a checkpoint at a frame or tile size converts, compiles and gates the
program in a child process and stores the compiled artifact and verdict in the platform
cache (`~/Library/Caches/localsr-npu` on macOS, `~/.cache/localsr-npu` on Linux,
`%LOCALAPPDATA%\localsr-npu` on Windows, or `cache_dir=`). Later runs reuse it.
`on_status=print` reports preparation progress; `neural_engine=False` skips NPU routes;
`int8=True` (or `LOCALSR_NPU_INT8=1`) enables calibrated W8A8 INT8 graphs for LocalSR
Photo S and Photo M on Intel NPUs.

## Command line

Installing the package provides `localsr-npu` (also runnable as `python -m localsr_npu`):

```sh
localsr-npu devices
localsr-npu info 4xLocalSRPhoto_PULSE-64x8.safetensors
localsr-npu upscale input.png output-x4.png -m 4xLocalSRPhoto_PULSE-64x8.safetensors
localsr-npu upscale clip.mp4 clip-x4.mp4 -m 4xNomosUni_span_multijpg.pth --keep-audio
localsr-npu bench -m 4xLocalSRPhoto_PULSE-96x12.safetensors --size 512x512 --int8
```

Pass `--json` to any subcommand for machine-readable output.

## What runs where

| Architecture (Spandrel name) | Apple silicon (Core ML) | Intel Core Ultra NPU (OpenVINO) | DirectML / OpenVINO GPU | PyTorch GPU |
| --- | --- | --- | --- | --- |
| SPAN | Neural Engine, then GPU; whole frames up to 2.4 MP | FP16 fixed window | FP32 | FP16 (MPS, CUDA/ROCm) |
| PULSE (LocalSR models) | Neural Engine, then GPU; whole frames on measured 720p Live x2 and Photo S video | FP16, or opt-in W8A8 INT8 for Photo S & M | FP32 | FP16 (MPS, CUDA/ROCm) |
| ESRGAN (incl. Real-ESRGAN) | Neural Engine, then GPU; tiles | FP16 fixed window | FP32 | FP16 on MPS |
| RealESRGAN Compact | Scoped 4x 1080p+ sustained video on Neural Engine (`LOCALSR_COREML_COMPACT=1` forces) | PyTorch / GPU fallback | FP32 | FP32 |
| PLKSR (incl. RealPLKSR >1x) | Neural Engine via exact 17x17 to 9x9 kernel split, then Core ML GPU | PyTorch / GPU fallback | FP32 | FP32 |
| FBCNN | Neural Engine, then GPU; tiles | FP16 fixed window | FP32 | FP32 |
| NAFNet | Neural Engine for the 1x Faces checkpoint; PyTorch otherwise | FP16 fixed window | FP32 | FP32 |
| other Spandrel models | PyTorch | PyTorch | FP32 where ONNX export gates | FP32 |

Every accelerator route gates on a real detailed tile before delivering output:

- **Core ML (Apple silicon):** output must reach 45 dB PSNR against FP32 PyTorch on the
  same pixels and must not exceed PyTorch's tile time (1.3x margin on the Neural Engine so
  the GPU stays free). Preparation is bounded at 120 s.
- **Intel NPU (OpenVINO):** output must reach 45 dB PSNR against FP32 CPU PyTorch on both
  a deterministic test pattern and the first detailed tile, and must beat CPU speed in
  `device="auto"`. When `int8=True` is opted into and an out-of-distribution input fails
  the 45 dB check, the session retries with the FP16 NPU graph in the same call before
  falling back to CPU.
- **OpenVINO GPU and DirectML:** FP32 execution must reach 50 dB PSNR against CPU PyTorch.
  OpenVINO GPUs run under a per-tile watchdog, a cold-job spot re-gate on a later interior
  tile, and a 128 px default tile ceiling on integrated GPUs.

## Supported hardware

- **Apple Neural Engine and Core ML GPU:** Apple silicon Macs on macOS 14 or later.
  Measured on an M1 Pro (17 GB), macOS 27.2.
- **Intel Core Ultra NPU (AI Boost):** Linux (kernel `intel_vpu` `/dev/accel`,
  Intel NPU Level Zero driver and compiler, `onnxruntime>=1.28`) and Windows x64 (DXCore),
  through `onnxruntime-ep-openvino`. Measured on a Core Ultra 7 270K Plus (Arrow Lake NPU
  3720, driver 1.32.0) on Linux 7.3.8.
- **DirectML and OpenVINO GPUs:** Windows DirectX 12 adapters (`DmlExecutionProvider`) and
  Intel GPUs with Intel's OpenCL/Level Zero compute runtime (`OpenVINOExecutionProvider`).
- **PyTorch GPUs and CPU:** Apple MPS, NVIDIA CUDA, AMD ROCm and any CPU PyTorch supports,
  using LocalSR's inference fusions and fast CNN/restoration kernels.

## Measured

### Apple M1 Pro (17 GB, macOS 27.2)

SPAN 4x NomosUni (`4xNomosUni_span_multijpg.pth`), first 48 frames of a 1536x1096 H.264
film-grain pan resized to 640x360 lossless FFV1 RGB, upscaled to 2560x1440 and written as
FFV1 4:2:0. Three runs per path in rotating order after one cold warm-up run (6.8 s,
conversion and gate included). Raw data:
[m1pro-macos27.2-span-nomosuni-640x360.json](bench/results/m1pro-macos27.2-span-nomosuni-640x360.json).

| Path | Runs (fps) | Median |
| --- | --- | ---: |
| localsr-npu 0.2.0, Core ML (`CPU_AND_NE`) | 14.88, 14.97, 15.91 | 14.97 fps |
| LocalSR 0.8.0 RC2 video job, Core ML (`CPU_AND_NE`) | 12.79, 12.97, 12.76 | 12.79 fps |
| LocalSR 0.8.0 RC2 video job, Neural Engine off (MPS FP16) | 8.46, 8.89, 8.90 | 8.89 fps |
| localsr-npu 0.2.0, `neural_engine=False` (PyTorch MPS FP16) | 8.19, 7.90, 8.04 | 8.04 fps |

All 48 frames of `localsr-npu` and LocalSR 0.8.0 RC2 were SHA-256 byte-identical on both
Core ML and PyTorch.

Additional checkpoints on the same M1 Pro Neural Engine (`CPU_AND_NE`), raw data in
[m1pro-macos27.2-ane-models.json](bench/results/m1pro-macos27.2-ane-models.json):

| Model | Architecture | Input -> Output | Core ML (`CPU_AND_NE`) | PyTorch MPS | Speedup | PSNR vs CPU FP32 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `live_x2_32x4_best.safetensors` | PULSE 2x (whole frame) | 1280x720 -> 2560x1440 | 18.18 fps (55.0 ms) | 10.83 fps (92.3 ms) | 1.68x | 49.51 dB |
| `4xLocalSRPhoto_PULSE-64x8.safetensors` | PULSE 4x | 640x360 -> 2560x1440 | 9.05 fps (110.5 ms) | 8.11 fps (123.4 ms) | 1.12x | 59.92 dB |
| `4xNomosWebPhoto_RealPLKSR.pth` | RealPLKSR 4x (9x9 split, dual-lane tiles) | 512x384 -> 2048x1536 | 1.13 fps (885.3 ms) | 0.95 fps (1051.0 ms) | 1.19x | 53.53 dB |

### Intel Core Ultra 7 270K Plus (Arrow Lake NPU 3720, Linux 7.3.8)

Measured with Intel NPU driver/compiler 1.32.0, `onnxruntime` 1.32.0,
`onnxruntime-ep-openvino` 1.9.0 and Python 3.13.13 on CC0 natural photo evaluation frames
(`512x512 -> 2048x2048`, four `288x288` NPU windows per frame). Raw data:
[arrowlake-npu3720-linux-pulse.json](bench/results/arrowlake-npu3720-linux-pulse.json).

| Model | Intel NPU FP16 | Intel NPU W8A8 INT8 (`int8=True`) | CPU FP32 | NPU speedup vs CPU | PSNR vs CPU FP32 (FP16 / INT8) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `4xLocalSRPhoto_PULSE-96x12.safetensors` (Photo M) | 587.3 ms (146.8 ms/tile) | 481.4 ms (120.3 ms/tile) | 4236.4 ms | 7.21x FP16 / 8.80x INT8 | 62.36 dB / 46.90 dB |
| `4xLocalSRPhoto_PULSE-64x8.safetensors` (Photo S) | 480.7 ms (120.2 ms/tile) | 463.3 ms (115.8 ms/tile) | 2519.0 ms | 5.24x FP16 / 5.44x INT8 | 61.92 dB / 47.29 dB |
| `xs_pulse48_lens_dino_gan_s100_flat_x4.safetensors` (Photo XS) | 486.8 ms (121.7 ms/tile) | n/a (FP16 only) | 2437.8 ms | 5.01x FP16 | 61.22 dB |

## Limits

- **8-bit RGB only.** No alpha, grey, 16-bit or float frames; checkpoints must take and
  return 3 channels. The CLI accepts opaque RGBA images and refuses images with transparent
  pixels.
- **Video:** SDR only (PQ and HLG are refused); constant frame rate at the source's
  average; no deinterlacing; colour tags are not written on output. Compressed audio
  streams are copied when `keep_audio=True` (default `False` writes picture only).
  Hardware decoding (`hwaccel=True`) and macOS VideoToolbox encoders
  (`h264_videotoolbox`, `hevc_videotoolbox`, `prores_videotoolbox`) are optional.
- **Static NPU shapes.** Core ML and Intel NPU compile one input shape per program, cutting
  edge tiles as full windows of real pixels (`fixed_window`). Every new whole-frame or tile
  shape triggers a new compile (seconds to minutes).
- **Opt-in INT8 calibration domain.** The shipped W8A8 INT8 scales cover LocalSR Photo S
  and Photo M (matched by SHA-256 weight fingerprint) and were calibrated on natural
  photographs. Extreme synthetic high-frequency inputs (such as uniform white noise) can
  exceed those activation ranges; the first-tile 45 dB gate detects that and retries with
  the FP16 NPU graph in the same call.
- **No Qualcomm QNN provider.** `LICENSE-EXCEPTIONS` covers NVIDIA, Intel, Microsoft and
  AMD runtimes; Qualcomm's QTI AI Stack is not bundled or targeted.
- **Checkpoints** are read from `.safetensors`, or from `.pth` and `.ckpt` with
  `torch.load(weights_only=True)`. TorchScript (`.pt`), raw ONNX files and pickles with
  executable objects are refused.
- **One frame at a time.** `Upscaler` is thread-safe and processes one frame per call;
  `upscale_clip` overlaps decoding, upscaling and encoding on background threads.

## Model weights

No weights are part of this repository or package; you bring the checkpoint. Each keeps
its author's licence, which applies to what you make with it. Checkpoints that LocalSR
offers and that this package runs on NPU routes include:

| Model | Architecture | Source | Licence |
| --- | --- | --- | --- |
| 4x NomosUni SPAN multijpg (Philip Hofmann) | SPAN | [Phhofm/models releases](https://github.com/Phhofm/models/releases) | CC BY 4.0 |
| LocalSR Photo S and Photo M (Hermes Reisner) | PULSE | [localsr-models v1](https://github.com/HerRei/localsr-models/releases/tag/v1) | CC BY 4.0 |
| 4x NomosWebPhoto RealPLKSR (Philip Hofmann) | PLKSR | [Phhofm/models releases](https://github.com/Phhofm/models/releases) | CC BY 4.0 |
| Real-ESRGAN x2plus, x4plus, x4plus anime 6B | ESRGAN | [xinntao/Real-ESRGAN releases](https://github.com/xinntao/Real-ESRGAN/releases) | BSD-3-Clause (project licence) |
| FBCNN colour | FBCNN | [jiaxi-jiang/FBCNN v1.0](https://github.com/jiaxi-jiang/FBCNN/releases/tag/v1.0) | Apache-2.0 (project licence) |

LocalSR's PULSE weights ask for this attribution: *LocalSR models by Hermes Reisner
(https://github.com/HerRei/localsr-models), CC BY 4.0*. Sizes, SHA-256 digests and the
evidence for each licence are in LocalSR's
[model licences](https://github.com/HerRei/local-upscale/blob/main/docs/model-licenses.md).

The PULSE network code in `src/localsr_npu/_pulse/` is MIT, LocalSR's independent
reimplementation of Philip Hofmann's PULSE specification
([NOTICE](src/localsr_npu/_pulse/NOTICE.md)).

## Licence

GNU AGPL v3 only (`AGPL-3.0-only`, [LICENSE](LICENSE)), with the additional terms in
[LICENSE-EXCEPTIONS](LICENSE-EXCEPTIONS), which are LocalSR's: a section 7 permission to
combine it with GPU and accelerator runtimes (CUDA, cuDNN, TensorRT, oneAPI, OpenVINO,
DirectML, ROCm), no extra permission for app stores, and no use of the names "localsr-npu"
or "LocalSR" for modified versions. You may use, change and share it; if you distribute it,
or let people use a changed version over a network, you must offer them the source of your
version under the same licence. Model weights are not covered (see above).

Contributions need LocalSR's contributor licence agreement ([CONTRIBUTING](CONTRIBUTING.md)).
Security reports: [SECURITY](SECURITY.md). Changes: [CHANGELOG](CHANGELOG.md).

## How it relates to LocalSR

LocalSR is the desktop application; this package extracts its NPU and ONNX accelerator
engine (`_coreml.py`, `_plksr_ane.py`, `_openvino.py`, `_onnx.py`, `_npu_int8.py`,
`_gpu_guard.py`, `_fast_cnn.py`, `_restore_kernels.py`, `_preparation.py`) with just enough
around it to upscale frames, images and clips. LocalSR does not import this package;
`tests/test_matches_app.py` verifies, when LocalSR's source is available on `PYTHONPATH`,
that both produce byte-identical frames across whole-frame SPAN, tiled ESRGAN and tiled
PULSE on Core ML and PyTorch, and across FFV1 and H.264 SDR video decode.
