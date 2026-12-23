# localsr-npu

localsr-npu runs image upscaling and restoration models on the Neural Engine of Apple
silicon Macs, from Python. It takes the PyTorch checkpoints that
[Spandrel](https://github.com/chaiNNer-org/spandrel) reads, converts them once into Core ML
programs, checks each program against PyTorch on a real frame, and uses it only when the
result matches. Frames go in and come out as 8-bit RGB NumPy arrays; a small helper does
whole video clips.

It is the Neural Engine part of [LocalSR](https://localsr.com), a desktop app for
upscaling photos and video, taken out of the app as a library. The Core ML route is
LocalSR's own code, so its frames are byte-identical to LocalSR's video path (see
[Measured](#measured)).

It is for developers who want the Neural Engine for super-resolution in their own Python
program or pipeline, on a Mac, without the LocalSR app. On other systems it still works,
on PyTorch alone.

## Install

Python 3.11 or later. The package is not on PyPI; install it from a checkout:

```sh
pip install "./localsr-npu[coreml,video]"
```

The extras are optional:

- `coreml`: `coremltools` and `pyobjc-framework-CoreML`, for the Neural Engine (macOS only).
  Without it everything runs on PyTorch.
- `video`: PyAV, for `read_frames`, `probe` and `upscale_clip`.

PyTorch, Spandrel, NumPy and safetensors are always installed.

## Example

```python
import numpy as np
import localsr_npu

print(localsr_npu.available())  # True on Apple silicon with the coreml extra

with localsr_npu.Upscaler("4xNomosUni_span_multijpg.pth") as upscaler:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)  # any H x W x 3 uint8 RGB frame
    big = upscaler.upscale(frame)                     # (1440, 2560, 3) uint8
    print(upscaler.backend, upscaler.compute_unit)    # mps+coreml CPU_AND_NE

    for out in upscaler.upscale_frames(localsr_npu.read_frames("clip.mp4")):
        ...                                           # your own writer

# Or a whole clip, picture only, lossless FFV1 RGB:
result = localsr_npu.upscale_clip("clip.mp4", "clip-x4.mkv", "4xNomosUni_span_multijpg.pth")
print(f"{result.frames} frames at {result.fps:.1f} fps on {result.compute_unit}")
```

The first use of a checkpoint at a frame size converts and compiles a Core ML program
(for the SPAN model above at 640x360 on an M1 Pro, the first 48-frame clip took about
9 s, conversion included) and stores it, with the gate's verdict, in
`~/Library/Caches/localsr-npu/coreml` (or `cache_dir=`). Later runs load it from there.
`on_status=print` shows what is happening; `neural_engine=False` skips Core ML.

## What runs where

| Architecture (Spandrel name) | Core ML units, in order | PyTorch on the Apple GPU |
| --- | --- | --- |
| SPAN | Neural Engine, then GPU; whole frames up to about 2.4 MP | FP16 |
| ESRGAN (incl. Real-ESRGAN) | Neural Engine, then GPU; tiles | FP16 |
| PULSE (LocalSR's own models) | Neural Engine, then GPU; tiles | FP16 |
| FBCNN | Neural Engine, then GPU; tiles | FP32 |
| PLKSR (incl. RealPLKSR) | GPU through Core ML; tiles | FP32 |
| every other Spandrel architecture | none | FP32 |

For each unit the first frame with enough detail is the gate: the Core ML output must reach
45 dB PSNR against PyTorch (FP32) on the same pixels, and must not be slower than PyTorch
(the Neural Engine may be up to 1.3 times slower, because it leaves the GPU free). A unit
that fails is skipped; if none passes, PyTorch runs. Verdicts are kept per chip, macOS
version and toolchain; a speed rejection is retried after 7 days or 20 uses, an accuracy
rejection is final. Preparing Core ML is limited to 120 s; past that the job goes on on
PyTorch and the compile finishes in the background for the next run.

These lists, thresholds and FP16 choices are LocalSR's, measured for its 0.8.0 release.

## Supported hardware

- **Neural Engine and Core ML GPU:** Macs with Apple silicon, macOS 14 or later (the
  programs target macOS 14). Measured on one Mac only: an M1 Pro (16 GB) on macOS 27.2.
- **PyTorch on the Apple GPU (MPS):** the same Macs, with any architecture Spandrel loads.
- **CPU:** any system PyTorch supports, in FP32. Slow, but the same code path.

Tested with Python 3.11, PyTorch 2.15.0, Spandrel 0.4.2, coremltools 9.0 (which warns that it
was not tested with PyTorch 2.15; the conversions pass the gate), PyAV 18.1.1 and NumPy 1.26.4.

## Measured

On an M1 Pro (16 GB), macOS 27.2: SPAN 4x NomosUni (`4xNomosUni_span_multijpg.pth`), the
first 48 frames of a 1536x1096 H.264 clip, area-resized to 640x360 and stored as lossless
FFV1 RGB, upscaled to 2560x1440 and written as FFV1 4:2:0. Three runs per path, in rotating
order, after one warm-up run that converted, compiled and gated the model. LocalSR is its
0.8.0 development source (`run_video_job`, as its worker calls it).

| Path | Runs (fps) | Median |
| --- | --- | ---: |
| localsr-npu, Core ML (Neural Engine) | 11.07, 11.90, 10.89 | 11.07 fps |
| LocalSR video job, Core ML (Neural Engine) | 9.61, 10.32, 10.05 | 10.05 fps |
| LocalSR video job, Neural Engine off (its PyTorch kernels, MPS FP16) | 6.14, 7.15, 6.95 | 6.95 fps |
| localsr-npu, `neural_engine=False` (PyTorch, MPS FP16) | 5.63, 5.81, 5.86 | 5.81 fps |

The warm-up run (conversion, compile and gate included) took 9.3 s. The whole benchmark
process peaked at 1.4 GB resident memory (`/usr/bin/time -l`). The raw result is in
[bench/results](bench/results/m1pro-macos27.2-span-nomosuni-640x360.json).

All 48 frames of the library and of LocalSR were byte-identical (SHA-256 per frame), and
so were the frames of the two PyTorch paths. Command, from this repository with LocalSR's
0.8.0 source and environment:

```sh
PYTHONPATH=src:/path/to/LocalSR/src /path/to/LocalSR/venv/bin/python bench/bench.py \
    --model 4xNomosUni_span_multijpg.pth --source pan_grain.mp4 \
    --frames 48 --size 640x360 --runs 3 --work /tmp/npu-bench --compare-app --json result.json
```

Without `--compare-app` the benchmark needs only this package (Core ML against PyTorch).
The clip is a pan over film grain from LocalSR's own test footage; it is not part of this
repository. These numbers are from one Mac on one day, with other work running on it: two
earlier runs of the same command gave library medians of 11.93 and 9.72 fps and LocalSR
medians of 10.68 and 8.23 fps, and every run had all 48 frames identical.

## Limits

- **8-bit RGB only.** No alpha, grey, 16-bit or float frames; checkpoints must take and give
  3 channels.
- **Video:** SDR only (PQ and HLG are refused); picture only, no sound, subtitles or
  metadata; constant frame rate at the source's average; no deinterlacing; no hardware
  decoding; colour tags are not written. Decoding follows LocalSR's rules for colour
  matrix and range (untagged HD as BT.709, SD as BT.601), display rotation and
  non-square pixels.
- **Static shapes.** Core ML runs one input shape per program, so every new frame size or
  tile size is another conversion and compile (seconds to minutes, and up to about 1.6 KB
  of disk per pixel while compiling; whole SPAN frames are only compiled with that room
  plus 3 GB free).
- **Not all of LocalSR.** These are LocalSR's and are not here: its own PyTorch kernels
  (on this clip LocalSR's PyTorch path was faster than this package's, with the same
  pixels), photo batch lanes, RealESRGAN Compact's measured Core ML route, PULSE whole
  frames, the Faces model's NAFNet exception, the safe-memory mode, deflicker and every
  other step of LocalSR's video and photo jobs. The gate compares Core ML with this
  package's PyTorch path.
- **Models are told apart by architecture.** LocalSR treats a few checkpoints in its
  catalogue specially; this package treats every checkpoint of an architecture the same.
  A RealPLKSR denoiser that normalises per tile, for example, gets the GPU Core ML route
  like any RealPLKSR.
- **Checkpoints** are read from `.safetensors`, or from `.pth` and `.ckpt` with
  `torch.load(weights_only=True)`. TorchScript (`.pt`) and ONNX are refused, and so are
  pickles that hold anything but tensors and plain containers (Spandrel's own loader allows
  a few more types).
- **One frame at a time.** `Upscaler` is thread-safe but runs one frame at a time; the
  clip helper overlaps decoding, upscaling and encoding on background threads.

## Model weights

No weights are part of this repository or package; you bring the checkpoint. Each keeps
its author's licence, which applies to what you make with it. Checkpoints that LocalSR
offers and that this package runs on the Core ML route include:

| Model | Architecture | Source | Licence |
| --- | --- | --- | --- |
| 4x NomosUni SPAN multijpg (Philip Hofmann) | SPAN | [Phhofm/models releases](https://github.com/Phhofm/models/releases) | CC BY 4.0 |
| LocalSR Photo S and Photo M (Hermes Reisner) | PULSE | [localsr-models v1](https://github.com/HerRei/localsr-models/releases/tag/v1) | CC BY 4.0 |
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
or "LocalSR" for modified versions. In short: you may use, change and share it; if you
distribute it, or let people use a changed version over a network, you must offer them the
source of your version under the same licence. Model weights are not covered (see above).

Contributions need LocalSR's contributor licence agreement ([CONTRIBUTING](CONTRIBUTING.md)).
Security reports: [SECURITY](SECURITY.md). Changes: [CHANGELOG](CHANGELOG.md).

## How it relates to LocalSR

LocalSR is the app; this is the one part of its engine that sends models to the Neural
Engine, with just enough around it to run frames and clips. The Core ML code
(`_coreml.py`, `_preparation.py`), the tiling and the 8-bit output are copied from LocalSR's
0.8.0 development line with the app-only parts removed, and the tests that came with them
are copied too. LocalSR does not import this package; a fix to the shared code is made in
LocalSR and copied here. `tests/test_matches_app.py` checks, when LocalSR's source is
available, that both give the same bytes for SPAN (whole frames), ESRGAN and PULSE (tiles),
on Core ML and on PyTorch, and that both decoders give the same pixels.
