"""Core ML execution on Apple silicon: the Neural Engine first, then the GPU.

A PyTorch checkpoint is converted on first use into an fp16 Core ML program for
one square input shape, compiled, and cached on disk. Every tile is padded to
that shape because the Neural Engine only runs static shapes, and each new shape
costs a conversion and a compile. The first real tile is a gate: Core ML must
reproduce the PyTorch result on the same pixels and must not be meaningfully
slower than the PyTorch MPS path. The verdict is stored per Mac, macOS version
and toolchain, so later jobs skip the gate. Anything that fails keeps PyTorch.

Copied from LocalSR's ``src/localsr/core/coreml_runtime.py`` (0.8.0 development line) and cut
loose from the app: the verdict key carries this package's version instead of the app's,
the cache folder is an argument instead of an environment variable, checkpoints are
identified by their SHA-256 alone (no model catalog), and the app-only routes are gone
(photo batch lanes, the benchmark gate, RealESRGAN Compact's scoped route, PULSE whole
frames, per-checkpoint exceptions and the force, disable and FP16-input switches). The
PyTorch fallback gets SPAN's branch fusion but not the app's other PyTorch kernels.
Everything that decides a frame's pixels on the Core ML route is unchanged.
"""

from __future__ import annotations

import contextlib
import copy
import errno
import functools
import hashlib
import importlib.util
import json
import logging
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ._preparation import PreparationTimeout, bounded_preparation
from ._torch_path import fuse_span_once
from ._version import __version__ as PACKAGE_VERSION

logger = logging.getLogger(__name__)

NEURAL_ENGINE = "CPU_AND_NE"
CORE_ML_GPU = "CPU_AND_GPU"

# SPAN, RRDBNet, FBCNN and PULSE map to the Neural Engine. RealPLKSR's 17x17
# partial convolutions fall back to the CPU on the Neural Engine, and the Neural
# Engine's compiler did not finish loading the 400x400 program in over 10 minutes
# (M1 Pro, macOS 27.2), so its Core ML route uses the GPU, which loads it in 3 s.
# HAT, SwinIR and NAFNet produce broken fp16 output and SCUNet does not convert,
# so every other architecture keeps PyTorch. LocalSR runs its one RealPLKSR checkpoint with
# group norms (the 1x denoiser) on PyTorch with the photo's statistics shared across tiles,
# which a compiled program cannot take; it finds that checkpoint through its catalog. This
# package has neither, so it treats every checkpoint as LocalSR treats one outside its
# catalog: by architecture alone (README, "Limits"). NERVE and HEART were not verified on
# Core ML either; this package does not load them.
COMPUTE_UNITS = {
    "SPAN": (NEURAL_ENGINE, CORE_ML_GPU),
    "ESRGAN": (NEURAL_ENGINE, CORE_ML_GPU),
    "FBCNN": (NEURAL_ENGINE, CORE_ML_GPU),
    "PULSE": (NEURAL_ENGINE, CORE_ML_GPU),
    "PLKSR": (CORE_ML_GPU,),
}
# The Neural Engine uses far less energy than the GPU, so keep it unless the
# PyTorch path is clearly faster on this Mac (newer GPUs can be).
NEURAL_ENGINE_SPEED_MARGIN = 1.3
MINIMUM_PSNR = 45.0
# A gate tile needs this much input detail: a blank tile can hide FP16
# overflow that occurs on detailed content.
MINIMUM_GATE_DETAIL = 4 / 255
# Limit conversion size to bound memory use. SPAN can convert whole video frames.
MAXIMUM_PIXELS = 576 * 576
MAXIMUM_PIXELS_BY_ARCHITECTURE = {"ESRGAN": 544 * 544, "SPAN": 2_400_000}
# Every frame of a video has the same size, so these run one call per frame
# instead of overlapping tiles, reducing pixels and calls.
WHOLE_FRAME_ARCHITECTURES = {"SPAN"}
# Compile whole-frame programs only when enough temporary space is free:
# bytes per input pixel, plus headroom for the system.
COMPILE_BYTES_PER_PIXEL = 1600
COMPILE_FREE_HEADROOM = 3 * 1024**3
SIDE_ALIGNMENT = 16
# RRDBNet and SPAN use convolutions, activations, elementwise ops, scale-factor
# nearest upsampling, aligned pixel-unshuffle and pixel-shuffle, so tracing at a
# small aligned side produces the identical MIL program without running the CPU
# forward pass at full tile or whole-frame resolution.
SMALL_TRACE_ARCHITECTURES = frozenset({"ESRGAN", "RealESRGAN", "SPAN"})
SMALL_TRACE_SIDE = 16
# One budget for everything a job waits for before Core ML runs its first tile:
# converting, compiling and loading, across all compute units together. When it is
# spent the job continues on PyTorch.
PREPARE_BUDGET_SECONDS = 120.0
# A program that did not finish within the budget is skipped for this long, and
# again after an app update or an OS update (the verdict key holds the OS build).
# A week lets a one-off slow compile on a busy Mac try again, but spares every
# job the wait for a program that never compiles.
TIMEOUT_RETRY_SECONDS = 7 * 86400
# A speed rejection can reflect a busy Neural Engine or GPU during the probe, so
# re-probe once after a week or after this many uses, whichever comes first.
SPEED_REJECTION_RETRY_SECONDS = 7 * 86400
SPEED_REJECTION_MAX_USES = 20
SPEED_REJECTION_REASON = "slower than PyTorch"
# A load after a late finish that takes no longer than this came from the system's
# compile cache, so the next job can use the program at once.
CACHED_LOAD_SECONDS = 15.0
COREML_SLOT = "coreml"
# Bump when the conversion recipe changes so stale programs are not reused.
RECIPE_VERSION = 1
GATE_VERSION = 2
# Where converted programs and their verdicts live unless the caller names a folder.
CACHE_FOLDER = ("Library", "Caches", "localsr-npu", "coreml")

UNIT_LABELS = {NEURAL_ENGINE: "the Neural Engine", CORE_ML_GPU: "the GPU (Core ML)"}


@functools.cache
def coreml_available() -> bool:
    """Whether this process can convert and run Core ML programs."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False
    # coremltools imports even without its native module and then silently
    # cannot run anything, so look for that module. Finding it does not import
    # the package, which would add most of a second to every worker start.
    spec = importlib.util.find_spec("coremltools")
    locations = spec.submodule_search_locations if spec is not None else None
    return any(any(Path(location).glob("libcoremlpython*.so")) for location in (locations or ()))


# The SPAN fusion of the PyTorch fallback (``fuse_span_once``) patches modules in place: a
# copy or a trace must see the plain modules.
_RUNTIME_PATCH_MARKERS = ("_fused_from",)
_RUNTIME_PATCH_ATTRS = ("forward", "_fused_from")


def _optimize_torch_fallback(module: torch.nn.Module, architecture: str) -> None:
    """Fuse SPAN's branch convolutions in the PyTorch fallback, as LocalSR does.

    LocalSR also applies its own PyTorch kernels (``fast_cnn``, ``restore_kernels``) here;
    this package does not carry them, so its fallback runs Spandrel's plain modules.
    """
    if architecture == "SPAN":
        fuse_span_once(module)


@contextlib.contextmanager
def _without_runtime_patches(root: torch.nn.Module):
    """Temporarily strip instance-level runtime forward patches before deepcopy/tracing."""
    saved: list[tuple[torch.nn.Module, dict[str, object]]] = []
    saved_inplace: list[torch.nn.Module] = []
    for module in root.modules():
        if isinstance(module, torch.nn.Mish) and module.inplace:
            saved_inplace.append(module)
            module.inplace = False
        if not any(marker in module.__dict__ for marker in _RUNTIME_PATCH_MARKERS):
            continue
        stashed: dict[str, object] = {}
        for attr in _RUNTIME_PATCH_ATTRS:
            if attr in module.__dict__:
                stashed[attr] = module.__dict__.pop(attr)
        if stashed:
            saved.append((module, stashed))
    try:
        yield
    finally:
        for module, stashed in saved:
            module.__dict__.update(stashed)
        for module in saved_inplace:
            module.inplace = True


def coreml_units_for(architecture: str) -> tuple[str, ...]:
    """Return the Core ML compute units to try for an architecture, if any."""
    units = COREML_UNITS_OVERRIDE if COREML_UNITS_OVERRIDE is not None else COMPUTE_UNITS
    if not units.get(architecture) or not coreml_available():
        return ()
    return units[architecture]


# Tests replace the policy without patching the module's constant.
COREML_UNITS_OVERRIDE: dict[str, tuple[str, ...]] | None = None


def default_cache_directory() -> Path:
    """``~/Library/Caches/localsr-npu/coreml``: programs and verdicts of every Upscaler that
    names no folder of its own."""
    return Path.home().joinpath(*CACHE_FOLDER)


def _existing_parent(path: Path) -> Path:
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def checkpoint_identity(path: str | os.PathLike[str]) -> str:
    """Identify a checkpoint by content: the SHA-256 of the file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _free_bytes(path: Path) -> int:
    """Free bytes on the volume holding ``path``.

    LocalSR also asks macOS for the capacity it would free for important use, which can be
    larger; this reads only ``statvfs``, so it never reports more room than there is.
    """
    return int(shutil.disk_usage(path).free)


def _chip_name() -> str:
    try:
        return subprocess.run(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return platform.processor() or "unknown"


def _psnr(first: np.ndarray, second: np.ndarray) -> float:
    first_flat = first.reshape(-1)
    second_flat = second.reshape(-1)
    total = first_flat.size
    if total == 0:
        return math.inf
    chunk = 1 << 20
    sse = 0.0
    for start in range(0, total, chunk):
        a = np.clip(first_flat[start : start + chunk].astype(np.float32, copy=False), 0.0, 1.0)
        b = np.clip(second_flat[start : start + chunk].astype(np.float32, copy=False), 0.0, 1.0)
        diff = a - b
        sse += float(np.dot(diff, diff))
    error = sse / total
    return math.inf if error == 0 else 10 * math.log10(1 / error)


def _align(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


def _move_tensor_attributes(module: torch.nn.Module, device: torch.device) -> None:
    """Move plain tensor attributes that .to() does not see.

    SPAN keeps its RGB mean as an ordinary attribute and moves it to the input's
    device during forward, so a model that already ran on MPS carries an MPS
    tensor into an otherwise CPU copy.
    """
    for child in module.modules():
        for name, value in list(vars(child).items()):
            if isinstance(value, torch.Tensor) and value.device != device:
                setattr(child, name, value.to(device))


_UNIT_CODES = {"CPU_ONLY": 0, "CPU_AND_GPU": 1, "ALL": 2, "CPU_AND_NE": 3}
_ARRAY_TYPES = {65552: np.float16, 65568: np.float32}


class _NativeRunner:
    """Predict through Core ML's Objective-C API (PyObjC).

    coremltools holds the GIL for the whole prediction, so nothing else in the
    worker (decoding, the encoder hand-off) can run while the Neural Engine
    works; Core ML called through PyObjC releases it. It also hands back the
    program's FP16 output directly, which halves the time per call.
    """

    def __init__(self, path: Path, unit: str):
        import CoreML
        import Foundation

        configuration = CoreML.MLModelConfiguration.alloc().init()
        configuration.setComputeUnits_(_UNIT_CODES[unit])
        model, error = CoreML.MLModel.modelWithContentsOfURL_configuration_error_(
            Foundation.NSURL.fileURLWithPath_(str(path)), configuration, None
        )
        if model is None:
            raise RuntimeError(str(error))
        constraint = model.modelDescription().inputDescriptionsByName()["image"]
        shape = [int(value) for value in constraint.multiArrayConstraint().shape()]
        array, error = CoreML.MLMultiArray.alloc().initWithShape_dataType_error_(
            shape, CoreML.MLMultiArrayDataTypeFloat32, None
        )
        if array is None:
            raise RuntimeError(str(error))
        features, error = CoreML.MLDictionaryFeatureProvider.alloc().initWithDictionary_error_(
            {"image": array}, None
        )
        if features is None:
            raise RuntimeError(str(error))
        self.unit = unit
        self.model, self.array, self.features = model, array, features
        self.input = self._view(array, np.float32)

    @staticmethod
    def _view(array, dtype) -> np.ndarray:
        shape = [int(value) for value in array.shape()]
        strides = [int(value) for value in array.strides()]
        item = np.dtype(dtype).itemsize
        raw = np.frombuffer(array.dataPointer().as_buffer(strides[0] * shape[0] * item), dtype)
        return np.lib.stride_tricks.as_strided(
            raw, shape=shape, strides=[stride * item for stride in strides]
        )

    def predict(self, inputs: dict) -> dict:
        import objc

        np.copyto(self.input, inputs["image"])
        # Core ML returns autoreleased outputs (about 100 MB for a whole frame).
        # Worker threads have no run loop to drain them, so drain per call.
        with objc.autorelease_pool():
            output, error = self.model.predictionFromFeatures_error_(self.features, None)
            if output is None:
                raise RuntimeError(str(error))
            result = output.featureValueForName_("restored").multiArrayValue()
            # Copy while Core ML still owns the buffer, keeping its FP16; PyTorch's
            # copy is multithreaded, and the engine casts to FP32 once afterwards.
            view = self._view(result, _ARRAY_TYPES[int(result.dataType())])
            restored = torch.from_numpy(view).clone()
            del view, result, output
        return {"restored": restored}


_RESOURCE_FAILURE = re.compile(
    r"out of memory|out of disk|not enough memory|no space left|cannot allocate memory"
    r"|did not finish compiling|timed out|was killed|killed by signal|terminated by signal"
    r"|signal 9|\bsigkill\b",
    re.IGNORECASE,
)


def _is_resource_failure(error: BaseException | str) -> bool:
    """True when a failure came from missing resources, not from a wrong result.

    Out of memory (MPS, CUDA, Core ML), a full disk and a killed or timed-out
    compile say nothing about the Core ML program, so they are never stored as
    a rejection: a later run with more resources tries the program again.
    """
    if isinstance(error, MemoryError | TimeoutError):
        return True
    if isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.ENOMEM):
        return True
    return bool(_RESOURCE_FAILURE.search(str(error)))


def _now() -> datetime:
    return datetime.now(UTC)


def timeout_verdict(seconds: float, now: datetime | None = None) -> dict:
    """The stored verdict for a program that did not finish preparing in time."""
    now = now or _now()
    return {
        "accepted": False,
        "timed_out": True,
        "reason": f"Core ML had not finished preparing this program after {seconds:.0f} s",
        "retry_after": (now + timedelta(seconds=TIMEOUT_RETRY_SECONDS)).isoformat(
            timespec="seconds"
        ),
        "version": PACKAGE_VERSION,
    }


def _timeout_holds(value: dict) -> bool:
    try:
        retry_after = datetime.fromisoformat(str(value["retry_after"]))
    except (KeyError, ValueError):
        return False
    return value.get("version") == PACKAGE_VERSION and _now() < retry_after


def _is_speed_rejection(value: dict) -> bool:
    return not value.get("accepted") and value.get("reason") == SPEED_REJECTION_REASON


def _speed_rejection_holds(value: dict) -> bool:
    uses = value.get("uses", 0)
    if not isinstance(uses, int) or isinstance(uses, bool) or uses >= SPEED_REJECTION_MAX_USES:
        return False
    try:
        recorded = datetime.fromisoformat(str(value["recorded"]))
    except (KeyError, ValueError):
        return False
    return _now() < recorded + timedelta(seconds=SPEED_REJECTION_RETRY_SECONDS)


def _load_compiled(path: Path, unit: str):
    """Load a compiled program; the Neural Engine compiles it on first load.

    That compile can run for minutes on some graphs and cannot be interrupted, so
    callers run this through ``bounded_preparation``.
    """
    try:
        try:
            return _NativeRunner(path, unit)
        except ImportError:
            import coremltools as ct

            return ct.models.CompiledMLModel(str(path), compute_units=getattr(ct.ComputeUnit, unit))
    except Exception as error:  # noqa: BLE001
        raise RuntimeError(f"Core ML could not load the program: {error}") from error


class _Program:
    """One converted shape of one checkpoint, with its stored verdicts."""

    def __init__(self, root: Path, architecture: str, identity: str, shape: tuple[int, int]):
        import coremltools as ct

        self.architecture = architecture
        self.shape = shape
        self.chip = _chip_name()
        self.macos = platform.mac_ver()[0]
        self.prefix = f"{architecture}-{identity[:16]}-{shape[0]}x{shape[1]}-"
        ct_parts = str(ct.__version__).split(".")
        ct_minor = ".".join(ct_parts[:2]) if len(ct_parts) >= 2 else str(ct.__version__)
        self.directory = root / f"{self.prefix}r{RECIPE_VERSION}-ct{ct_minor}"
        self.compiled = self.directory / "model.mlmodelc"
        self.verdicts_path = self.directory / "verdicts.json"
        self.trace_shape: tuple[int, int] | None = None
        self.torch_tag: str = ""

    def _trace_shape(self) -> tuple[int, int]:
        if self.architecture not in SMALL_TRACE_ARCHITECTURES:
            return self.shape
        candidate = self.trace_shape or (SMALL_TRACE_SIDE, SMALL_TRACE_SIDE)
        if candidate[0] <= self.shape[0] and candidate[1] <= self.shape[1]:
            return candidate
        return self.shape

    def _verdict_key(self, unit: str) -> str:
        key = f"{unit}|{self.chip}|{self.macos}"
        if self.torch_tag:
            key = f"{key}|{self.torch_tag}"
        return key

    def verdict(self, unit: str) -> dict | None:
        try:
            verdicts = json.loads(self.verdicts_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        value = verdicts.get(self._verdict_key(unit))
        if not isinstance(value, dict) or value.get("gate_version") != GATE_VERSION:
            return None
        if value.get("timed_out"):
            return value if _timeout_holds(value) else None
        # Rejections stored by older builds for a resource failure are not trusted.
        if not value.get("accepted") and _is_resource_failure(str(value.get("reason", ""))):
            return None
        if _is_speed_rejection(value):
            return value if _speed_rejection_holds(value) else None
        return value

    def store_verdict(self, unit: str, verdict: dict) -> None:
        try:
            verdicts = json.loads(self.verdicts_path.read_text(encoding="utf-8"))
            if not isinstance(verdicts, dict):
                verdicts = {}
        except (OSError, ValueError):
            verdicts = {}
        entry = {
            **verdict,
            "gate_version": GATE_VERSION,
            "unit": unit,
            "shape": list(self.shape),
            "chip": self.chip,
            "macos": self.macos,
            "recorded": _now().isoformat(timespec="seconds"),
        }
        if _is_speed_rejection(entry):
            entry.setdefault("uses", 0)
        verdicts[self._verdict_key(unit)] = entry
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            temporary = self.verdicts_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(verdicts, indent=2), encoding="utf-8")
            os.replace(temporary, self.verdicts_path)
        except OSError:
            logger.warning("Could not store the Core ML verdict", exc_info=True)

    def record_verdict_use(self, unit: str) -> int | None:
        """Increment the use count of a stored speed-rejection verdict."""
        try:
            verdicts = json.loads(self.verdicts_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(verdicts, dict):
            return None
        value = verdicts.get(self._verdict_key(unit))
        if (
            not isinstance(value, dict)
            or value.get("gate_version") != GATE_VERSION
            or not _is_speed_rejection(value)
        ):
            return None
        uses = value.get("uses", 0)
        if not isinstance(uses, int) or isinstance(uses, bool):
            uses = 0
        uses += 1
        value["uses"] = uses
        try:
            temporary = self.verdicts_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(verdicts, indent=2), encoding="utf-8")
            os.replace(temporary, self.verdicts_path)
        except OSError:
            logger.warning("Could not update the Core ML verdict use count", exc_info=True)
        return uses

    def clear_timeouts(self, units) -> None:
        """Forget stored timeouts of these units, after the program finished late."""
        try:
            verdicts = json.loads(self.verdicts_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(verdicts, dict):
            return
        kept = {
            key: value
            for key, value in verdicts.items()
            if not (
                isinstance(value, dict)
                and value.get("timed_out")
                and any(key.startswith(f"{unit}|") for unit in units)
            )
        }
        if kept != verdicts:
            temporary = self.verdicts_path.with_suffix(".tmp")
            try:
                temporary.write_text(json.dumps(kept, indent=2), encoding="utf-8")
                os.replace(temporary, self.verdicts_path)
            except OSError:
                logger.warning("Could not update the Core ML verdicts", exc_info=True)

    def _prune(self) -> None:
        """Drop this shape's programs from older recipes or toolchains, and
        staging folders a crashed conversion left behind."""
        cutoff = time.time() - 86400
        for entry in self.directory.parent.iterdir():
            stale_program = entry.name.startswith(self.prefix) and entry != self.directory
            abandoned = entry.name.startswith(".staging-") and entry.stat().st_mtime < cutoff
            if entry.is_dir() and (stale_program or abandoned):
                shutil.rmtree(entry, ignore_errors=True)

    @contextlib.contextmanager
    def _static_shuffle(self, source: torch.nn.Module, trace_shape: tuple[int, int]):
        """Trace a shuffle-factor ESRGAN without the size arithmetic of its forward pass.

        spandrel pads the input to a multiple of the shuffle factor and crops the output
        to ``size * scale``. Traced, that becomes integer operations on the tensor size,
        which coremltools casts with ``int(array)``; NumPy 2.4 rejects that for a
        one-element array, so RealESRGAN x2 failed to convert there and ran on PyTorch.
        The traced shape and the program shape are both aligned to the factor, so the
        pad and the crop do nothing and the forward pass is just unshuffle plus the body.
        Any other shape keeps the original forward pass.
        """
        patched = []
        if self.architecture in SMALL_TRACE_ARCHITECTURES and self.shape is not None:
            for part in source.modules():
                factor = getattr(part, "shuffle_factor", None)
                body = getattr(part, "model", None)
                aligned = isinstance(factor, int) and factor > 0
                aligned = aligned and all(
                    side % factor == 0 for shape in (trace_shape, self.shape) for side in shape
                )
                if aligned and isinstance(body, torch.nn.Module):

                    def forward(image, _factor=factor, _body=body):
                        return _body(torch.pixel_unshuffle(image, downscale_factor=_factor))

                    part.forward = forward
                    patched.append(part)
        try:
            yield
        finally:
            for part in patched:
                del part.forward

    def ensure_compiled(self, source: torch.nn.Module, input_channels: int) -> None:
        if (self.compiled / "coremldata.bin").exists():
            return
        import coremltools as ct

        self.directory.parent.mkdir(parents=True, exist_ok=True)
        self._prune()
        import tqdm

        # coremltools reports progress through tqdm, whose default lock is a
        # multiprocessing semaphore. Creating one starts multiprocessing's
        # resource tracker, a child process that a frozen worker would launch
        # as another copy of itself, over and over.
        tqdm.tqdm.set_lock(threading.RLock())
        staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=self.directory.parent))
        try:
            started = time.perf_counter()
            _move_tensor_attributes(source, torch.device("cpu"))
            with torch.inference_mode(False), torch.no_grad():
                trace_shape = self._trace_shape()
                example = torch.rand(1, input_channels, *trace_shape)
                with self._static_shuffle(source, trace_shape):
                    traced = torch.jit.trace(source, example, check_trace=False)
            program = ct.convert(
                traced,
                inputs=[ct.TensorType(name="image", shape=(1, input_channels, *self.shape))],
                outputs=[ct.TensorType(name="restored")],
                convert_to="mlprogram",
                compute_precision=ct.precision.FLOAT16,
                minimum_deployment_target=ct.target.macOS14,
                # Without this, convert() loads the program on every compute unit
                # to hand back a model that is only saved here, and that load
                # compiles it for the Neural Engine with no bound.
                skip_model_load=True,
            )
            package = staging / "model.mlpackage"
            program.save(str(package))
            del program, traced
            compiled = Path(ct.models.utils.compile_model(str(package)))
            shutil.move(str(compiled), staging / "model.mlmodelc")
            shutil.rmtree(package, ignore_errors=True)
            if self.directory.exists():
                # A previous attempt left a verdict file but no program.
                shutil.move(str(staging / "model.mlmodelc"), self.compiled)
            else:
                os.replace(staging, self.directory)
            logger.info(
                "Converted %s for Core ML at %sx%s px in %.1f s",
                self.architecture,
                *self.shape,
                time.perf_counter() - started,
            )
        finally:
            shutil.rmtree(staging, ignore_errors=True)


class _CoreMLImage(torch.nn.Module):
    """Run a Spandrel model through Core ML at one fixed, padded input shape."""

    def __init__(
        self,
        descriptor,
        units: tuple[str, ...],
        identity: str,
        *,
        cache_dir: Path,
        fallback_fast_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.fallback = descriptor.model
        self.fallback_call = descriptor._call_fn
        reference = next(descriptor.model.parameters())
        self.fallback_device, self.fallback_dtype = reference.device, reference.dtype
        self.fallback_fast_dtype = (
            fallback_fast_dtype if fallback_fast_dtype is not None else self.fallback_dtype
        )
        # The fallback is the gate's reference and the path for anything Core ML cannot run.
        # Once Core ML is accepted it waits on the CPU and returns to fallback_device on demand.
        self._fallback_parked = False
        self._fast_fallback: torch.nn.Module | None = None
        self.architecture = descriptor.architecture.name
        _optimize_torch_fallback(self.fallback, self.architecture)
        factor = getattr(descriptor.model, "shuffle_factor", None)
        self.window_phase = factor if isinstance(factor, int) and factor > 0 else 1
        self.scale = descriptor.scale
        self.input_channels = descriptor.input_channels
        requirements = descriptor.size_requirements
        self.minimum = int(getattr(requirements, "minimum", 0) or 0)
        multiple = int(getattr(requirements, "multiple_of", 1) or 1)
        self.alignment = math.lcm(SIDE_ALIGNMENT, multiple)
        self.maximum_pixels = MAXIMUM_PIXELS_BY_ARCHITECTURE.get(self.architecture, MAXIMUM_PIXELS)
        self.units = units
        self.identity = identity
        self.cache_dir = Path(cache_dir)
        self.source_descriptor = descriptor
        # (height, width) of the one input shape Core ML runs at.
        self.shape: tuple[int, int] | None = None
        self.cancel_event: threading.Event | None = None
        self.status_callback: Callable[[str], None] | None = None
        self.note_callback: Callable[[str], None] | None = None
        # When this job's preparation budget ends (a monotonic time), once it started.
        self.deadline: float | None = None
        self.prepare_began: float = 0.0
        self.clock: Callable[[], float] = time.monotonic
        # shape -> {"program", "runner", "unit", "pending", "remaining"}
        self.states: OrderedDict[tuple[int, int], dict] = OrderedDict()
        self.active_unit: str | None = None
        # The last "runs on" sentence, said again only when it changes.
        self.unit_message: str | None = None

    # Engine hooks ---------------------------------------------------------
    def _shape_for(self, height: int, width: int) -> tuple[int, int]:
        return (
            _align(max(height, self.minimum, 1), self.alignment),
            _align(max(width, self.minimum, 1), self.alignment),
        )

    def prepare(self, tile_size: int, halo: int, frame: tuple[int, int] | None = None) -> None:
        """Choose the input shape: a square tile, or a whole (height, width) frame."""
        if frame is not None:
            shape = self._shape_for(frame[0] + 2 * halo, frame[1] + 2 * halo)
        else:
            side = tile_size + 2 * halo
            shape = self._shape_for(side, side)
        # A new job gets its own budget, and tries again the routes it gave up for lack
        # of time (a stored timeout still skips its unit at once).
        self.deadline = None
        for state in self.states.values():
            if state.pop("retry", False) and state["runner"] is None:
                state["remaining"] = list(self.units)
                skipped = state.get("skipped_speed_units")
                if isinstance(skipped, list):
                    skipped.clear()
        current = self.shape
        # Keep a larger existing program for smaller tiles (the OOM retry), but not
        # one so much larger that padding would waste most of the work.
        if (
            current is None
            or not self._usable(current)
            or shape[0] > current[0]
            or shape[1] > current[1]
            or current[0] * current[1] > 1.5 * shape[0] * shape[1]
        ):
            self.shape = shape
        active = self.states.get(self.shape) if self.shape is not None else None
        if active is not None and active["runner"] is not None:
            skipped = active.get("skipped_speed_units")
            program: _Program | None = active["program"]
            if skipped and program is not None:
                expired = False
                for unit in list(skipped):
                    verdict = program.verdict(unit)
                    if verdict is None:
                        expired = True
                        break
                    if _is_speed_rejection(verdict):
                        record_use = getattr(program, "record_verdict_use", None)
                        if callable(record_use):
                            record_use(unit)
                if expired:
                    active["runner"] = None
                    active["unit"] = None
                    active["pending"] = False
                    active["remaining"] = list(self.units)
                    skipped.clear()

    def prepare_whole_frame(self) -> bool:
        """Convert and load the prepared whole-frame program; False when unavailable."""
        self._check_cancelled()
        shape = self.shape
        if shape is None or shape[0] * shape[1] > self.maximum_pixels:
            return False
        state = self._state(shape)
        if state["runner"] is None and state["remaining"]:
            self._next_runner(state)
        return state["runner"] is not None

    def whole_frame_shape(self, height: int, width: int, halo: int) -> tuple[int, int] | None:
        """The program shape for one whole frame, if this model can run it."""
        shape = self._shape_for(height + 2 * halo, width + 2 * halo)
        if self.architecture not in WHOLE_FRAME_ARCHITECTURES:
            return None
        return shape if self._usable(shape) and self._room_to_compile(shape) else None

    def _room_to_compile(self, shape: tuple[int, int]) -> bool:
        """False, with a message, when compiling this program could fill the disk.

        The frame then runs in tiles, whose programs are small. Nothing is stored
        as a verdict, so a later run with free space still uses the whole frame.
        """
        state = self._state(shape)
        program: _Program = state["program"]
        if (program.compiled / "coremldata.bin").exists():
            return True
        needed = COMPILE_BYTES_PER_PIXEL * shape[0] * shape[1] + COMPILE_FREE_HEADROOM
        free = min(
            _free_bytes(path)
            for path in (_existing_parent(self.cache_dir), Path(tempfile.gettempdir()))
        )
        if free >= needed:
            return True
        if not state.get("low_space"):
            state["low_space"] = True
            self._status(
                f"Not enough free disk space to prepare {self.architecture} for "
                f"{shape[1]}x{shape[0]} px frames ({needed / 1024**3:.1f} GB needed, "
                f"{free / 1024**3:.1f} GB free). Using smaller tiles instead."
            )
        return False

    def _usable(self, shape: tuple[int, int], maximum_pixels: int | None = None) -> bool:
        if shape[0] * shape[1] > (
            self.maximum_pixels if maximum_pixels is None else maximum_pixels
        ):
            return False
        state = self._state(shape)
        if state["program"] is None:
            return False
        if state["runner"] is not None:
            return True
        program: _Program = state["program"]
        return any(
            (verdict := program.verdict(unit)) is None or verdict.get("accepted")
            for unit in state["remaining"]
        )

    def fixed_shape(self) -> tuple[int, int] | None:
        """The input shape Core ML runs at, or None once it is ruled out."""
        shape = self.shape
        return shape if shape is not None and self._usable(shape) else None

    def _status(self, message: str) -> None:
        logger.info(message)
        if self.status_callback is not None:
            try:
                self.status_callback(message)
            except Exception:  # noqa: BLE001
                logger.debug("Core ML status callback failed", exc_info=True)

    def _note(self, message: str, *, status: bool = True) -> None:
        """A sentence for the finished result, and for the status line unless ``status`` is off."""
        if status:
            self._status(message)
        if self.note_callback is not None:
            try:
                self.note_callback(message)
            except Exception:  # noqa: BLE001
                logger.debug("Core ML note callback failed", exc_info=True)

    def _fallback_label(self) -> str:
        return "the Apple GPU" if self.fallback_device.type == "mps" else "the CPU"

    def _check_cancelled(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise InterruptedError("Cancelled")

    # Execution ------------------------------------------------------------
    def _run_fallback(self, image: torch.Tensor) -> torch.Tensor:
        self._unpark_fallback()
        image = image.to(self.fallback_device, self.fallback_dtype)
        return self.fallback_call(self.fallback, image)

    def _run_fast_fallback(self, image: torch.Tensor) -> torch.Tensor:
        if self.fallback_fast_dtype == self.fallback_dtype or self.fallback_device.type == "cpu":
            return self._run_fallback(image)
        if self._fast_fallback is None:
            self._unpark_fallback()
            with _without_runtime_patches(self.fallback):
                fast_model = copy.deepcopy(self.fallback)
            self._fast_fallback = fast_model.to(
                self.fallback_device, self.fallback_fast_dtype
            ).eval()
            _optimize_torch_fallback(self._fast_fallback, self.architecture)
            self._park_fallback()
        image = image.to(self.fallback_device, self.fallback_fast_dtype)
        return self.fallback_call(self._fast_fallback, image)

    def _run_fallback_tiled(
        self,
        image: torch.Tensor,
        runner: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Run a PyTorch fallback path in tiles for whole-frame inputs larger than a tile.

        A 1080p FP32 MPS pass for SPAN exceeds the 16 GB allocator cap, so whole-frame
        gating and fallback tile the reference while keeping outer boundaries exact.
        """
        run_tile = self._run_fallback if runner is None else runner
        _, _, height, width = image.shape
        max_side = max(int(math.isqrt(MAXIMUM_PIXELS)), 1)
        halo = min(32, max_side // 4)
        tile = max(min(256, max_side - 2 * halo), 1)
        requirements = self.source_descriptor.size_requirements
        multiple = int(getattr(requirements, "multiple_of", 1) or 1)
        scale = self.scale
        output: torch.Tensor | None = None
        with torch.no_grad():
            for cy in range(0, height, tile):
                ch = min(tile, height - cy)
                y0, y1 = max(0, cy - halo), min(height, cy + ch + halo)
                for cx in range(0, width, tile):
                    self._check_cancelled()
                    cw = min(tile, width - cx)
                    x0, x1 = max(0, cx - halo), min(width, cx + cw + halo)
                    chunk = image[:, :, y0:y1, x0:x1]
                    ch_in, cw_in = chunk.shape[-2:]
                    pad_h = _align(max(ch_in, self.minimum), multiple) - ch_in
                    pad_w = _align(max(cw_in, self.minimum), multiple) - cw_in
                    if pad_h > 0 or pad_w > 0:
                        chunk = F.pad(chunk, (0, pad_w, 0, pad_h), mode="replicate")
                    piece = run_tile(chunk).detach().to("cpu", torch.float32)
                    if output is None:
                        output = torch.empty(
                            (1, piece.shape[1], height * scale, width * scale),
                            dtype=torch.float32,
                        )
                    output[:, :, cy * scale : (cy + ch) * scale, cx * scale : (cx + cw) * scale] = (
                        piece[
                            :,
                            :,
                            (cy - y0) * scale : (cy - y0 + ch) * scale,
                            (cx - x0) * scale : (cx - x0 + cw) * scale,
                        ]
                    )
                    del chunk, piece
        if self.fallback_device.type == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        assert output is not None
        return output

    def _drop_fast_fallback(self) -> None:
        if self._fast_fallback is not None:
            self._fast_fallback = None
            if self.fallback_device.type == "mps" and torch.backends.mps.is_available():
                torch.mps.empty_cache()
            elif self.fallback_device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    def set_fallback_fast_dtype(self, dtype: torch.dtype) -> None:
        if self.fallback_fast_dtype != dtype:
            self.fallback_fast_dtype = dtype
            self._drop_fast_fallback()
            self.states.clear()
            self.active_unit = None
            self.unit_message = None

    def _torch_tag(self) -> str:
        tags: list[str] = []
        if self.fallback_fast_dtype != torch.float32:
            tags.append(str(self.fallback_fast_dtype).removeprefix("torch."))
        return "-".join(tags)

    def _park_fallback(self) -> None:
        """Move the PyTorch fallback to the CPU while Core ML runs the tiles.

        The weights sit twice otherwise (compiled program plus PyTorch on the GPU), and the
        gate's reference run leaves its peak in the driver's cache. ``_run_fallback`` brings
        the module back when a tile needs it.
        """
        if self._fallback_parked or self.fallback_device.type == "cpu":
            return
        self.fallback.to("cpu")
        self._fallback_parked = True
        # Only a backend that is really there: emptying the cache of an unusable Metal
        # device crashes the process (CI's macOS VMs have none).
        if self.fallback_device.type == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif self.fallback_device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _unpark_fallback(self) -> None:
        if self._fallback_parked:
            self.fallback.to(self.fallback_device)
            self._fallback_parked = False

    def _predict(self, runner, image: torch.Tensor) -> torch.Tensor:
        array = image.detach().to("cpu", torch.float32).contiguous().numpy()
        output = runner.predict({"image": array})["restored"]
        if isinstance(output, torch.Tensor):
            return output
        return torch.from_numpy(np.asarray(output, dtype=np.float32))

    def _pad(self, image: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
        height, width = image.shape[-2:]
        if (height, width) == shape:
            return image
        # Replicate like LocalSR's own size-multiple padding: right and bottom.
        return F.pad(image, (0, shape[1] - width, 0, shape[0] - height), mode="replicate")

    def _state(self, shape: tuple[int, int]) -> dict:
        state = self.states.get(shape)
        if state is not None:
            self.states.move_to_end(shape)
            return state
        try:
            program = _Program(self.cache_dir, self.architecture, self.identity, shape)
            program.torch_tag = self._torch_tag()
            if self.architecture in SMALL_TRACE_ARCHITECTURES:
                program.trace_shape = self._shape_for(SMALL_TRACE_SIDE, SMALL_TRACE_SIDE)
        except Exception:  # noqa: BLE001
            # A broken coremltools installation must not fail the job.
            logger.warning("Core ML is unavailable; using PyTorch", exc_info=True)
            program = None
        state = {
            "program": program,
            "runner": None,
            "unit": None,
            "pending": False,
            "remaining": list(self.units) if program is not None else [],
        }
        self.states[shape] = state
        while len(self.states) > 2:
            self.states.popitem(last=False)
        return state

    def _bounded(self, unit: str, work, on_late=None):
        """Run one preparation step inside the job's shared budget.

        Raises ``PreparationTimeout`` (with ``allowed``, the seconds the step had) when
        the budget runs out, and ``InterruptedError`` on cancellation.
        """
        if self.deadline is None:
            self.prepare_began = self.clock()
            self.deadline = self.prepare_began + PREPARE_BUDGET_SECONDS
        allowed = self.deadline - self.clock()
        # The user chooses nothing here: Core ML is the faster path and PyTorch the standard
        # one, on the same GPU. Only the Neural Engine is a different piece of hardware.
        if unit == NEURAL_ENGINE:
            name = "Preparing the Neural Engine (once per model and tile size)"
            fallback = f"continues on {self._fallback_label()}"
        else:
            name = "Preparing the faster path (once per model and tile size)"
            fallback = "starts on the standard path"
        if allowed <= 0:
            error = PreparationTimeout(name, PREPARE_BUDGET_SECONDS)
            error.allowed = 0.0
            raise error
        try:
            return bounded_preparation(
                name,
                PREPARE_BUDGET_SECONDS,
                work,
                fallback=fallback,
                slot=COREML_SLOT,
                cancel_event=self.cancel_event,
                status=self._status,
                deadline=self.deadline,
                since=self.prepare_began,
                on_late=on_late,
                clock=self.clock,
            )
        except PreparationTimeout as error:
            error.allowed = allowed
            raise

    def _load_unit(self, program: _Program, unit: str):
        """Load the compiled program on one unit, within the budget.

        A load that finishes after the job gave up is timed again: when the second
        load is quick, the system kept the result and stored timeouts are lifted, so
        the next job uses Core ML at once.
        """

        def finished_late(kind: str, value) -> None:
            if kind != "ok":
                return
            del value
            started = time.perf_counter()
            try:
                again = _load_compiled(program.compiled, unit)
            except Exception:  # noqa: BLE001
                return
            del again
            if time.perf_counter() - started <= CACHED_LOAD_SECONDS:
                program.clear_timeouts((unit,))

        return self._bounded(unit, lambda: _load_compiled(program.compiled, unit), finished_late)

    def _convert(self, state: dict, unit: str) -> None:
        program: _Program = state["program"]

        def convert() -> None:
            with _without_runtime_patches(self.source_descriptor.model):
                raw = _RawImage(self.source_descriptor).eval()
            program.ensure_compiled(raw, self.input_channels)

        def finished_late(kind: str, _value) -> None:
            if kind == "ok":
                program.clear_timeouts(self.units)

        self._bounded(unit, convert, finished_late)

    def _give_up(self, state: dict, error: PreparationTimeout, units: list[str]) -> None:
        """Continue this job on PyTorch because Core ML was not ready within the budget."""
        program: _Program = state["program"]
        state["remaining"].clear()
        state["retry"] = True
        allowed = getattr(error, "allowed", 0.0)
        # A program that had less than half the budget, or that was refused because an
        # earlier compile still runs, may be fine with more time: store nothing.
        if not error.busy and allowed >= PREPARE_BUDGET_SECONDS / 2:
            for unit in units:
                program.store_verdict(unit, timeout_verdict(allowed))
        reason = (
            "the faster one is still being prepared for an earlier model"
            if error.busy
            else "the faster one was not ready in time"
        )
        logger.warning("Core ML: %s, for %s: %s", reason, self.architecture, error)
        self._note(f"Running on the standard path: {reason}.")

    def _next_runner(self, state: dict, *, count_use: bool = True) -> None:
        """Load the next candidate unit, honouring stored verdicts."""
        program: _Program = state["program"]
        state["runner"], state["unit"], state["pending"] = None, None, False
        skipped_for_timeout = False
        skipped_for_speed = False
        while state["remaining"]:
            unit = state["remaining"].pop(0)
            verdict = program.verdict(unit)
            if verdict is not None and not verdict.get("accepted"):
                skipped_for_timeout |= bool(verdict.get("timed_out"))
                if _is_speed_rejection(verdict):
                    skipped_for_speed = True
                    skipped = state.setdefault("skipped_speed_units", [])
                    if unit not in skipped:
                        skipped.append(unit)
                    if count_use:
                        record_use = getattr(program, "record_verdict_use", None)
                        if callable(record_use):
                            record_use(unit)
                continue
            if not (program.compiled / "coremldata.bin").exists():
                try:
                    self._convert(state, unit)
                except InterruptedError:
                    raise
                except PreparationTimeout as error:
                    # Conversion does not depend on the compute unit.
                    self._give_up(state, error, [unit, *state["remaining"]])
                    return
                except Exception as error:  # noqa: BLE001
                    logger.warning("Core ML conversion of %s failed: %s", self.architecture, error)
                    if not _is_resource_failure(error):
                        for rejected in (unit, *state["remaining"]):
                            program.store_verdict(
                                rejected,
                                {"accepted": False, "reason": f"conversion: {error}"[:500]},
                            )
                    state["remaining"].clear()
                    break
            try:
                self._check_cancelled()
                runner = self._load_unit(program, unit)
            except InterruptedError:
                raise
            except PreparationTimeout as error:
                self._give_up(state, error, [unit])
                return
            except Exception as error:  # noqa: BLE001
                logger.warning("Core ML %s for %s failed: %s", unit, self.architecture, error)
                if not _is_resource_failure(error):
                    program.store_verdict(unit, {"accepted": False, "reason": str(error)[:500]})
                continue
            state["runner"], state["unit"] = runner, unit
            state["pending"] = verdict is None
            if not state["pending"]:
                self._announce(unit)
            return
        if skipped_for_speed:
            state["retry"] = True
        if skipped_for_timeout:
            # Every later job looks again: the stored timeout may have expired or been lifted,
            # and each result that ran without Core ML for this reason says so.
            state["retry"] = True
            # Not a status: a video asks again for every frame, and the line would repeat.
            self._note(
                "Running on the standard path: the faster one was not ready in time for this "
                "model earlier.",
                status=False,
            )

    def normal_path_gave_up(self, shape: tuple[int, int]) -> bool:
        """Whether the normal path runs PyTorch at this shape for the rest of the run: no
        runner and no unit left to try (after a resource failure or the time budget)."""
        state = self.states.get(shape)
        return state is not None and state["runner"] is None and not state["remaining"]

    def _say_units(self, unit: str, labels: str) -> None:
        """Say which units run the model, once: a run of frames or tiles repeats nothing."""
        message = f"{self.architecture} runs on {labels}."
        if self.active_unit != unit or self.unit_message != message:
            self.active_unit, self.unit_message = unit, message
            self._status(message)

    def _announce(self, unit: str) -> None:
        self._say_units(unit, UNIT_LABELS.get(unit, unit))

    def _gate(self, state: dict, padded: torch.Tensor) -> torch.Tensor | None:
        """Compare Core ML with PyTorch on a real tile and decide.

        Returns the PyTorch output when the tile is inconclusive (the reference
        itself is unstable, or the tile has no detail to compare), so the next tile
        repeats the gate.
        """
        unit, runner, program = state["unit"], state["runner"], state["program"]
        large = padded.shape[-2] * padded.shape[-1] > MAXIMUM_PIXELS
        fallback = self._run_fallback_tiled if large else self._run_fallback
        reference = fallback(padded)
        if (
            float(padded.detach().float().std(dim=(-2, -1), unbiased=False).max())
            < MINIMUM_GATE_DETAIL
        ):
            return reference
        reference_cpu = reference.detach().to("cpu", torch.float32)
        if not torch.isfinite(reference_cpu).all() or (
            reference_cpu.amin() < -4 or reference_cpu.amax() > 5
        ):
            return reference
        # The program's first prediction can still hold lazy set-up, so it is bounded
        # like the load; the timing runs after it are not.
        try:
            candidate = self._bounded(unit, lambda: self._predict(runner, padded))
        except PreparationTimeout as error:
            state["runner"], state["unit"], state["pending"] = None, None, False
            self._give_up(state, error, [unit])
            return None
        psnr = _psnr(candidate.numpy(), reference_cpu.numpy())
        del reference, reference_cpu
        accepted = bool(np.isfinite(candidate.numpy()).all()) and psnr >= MINIMUM_PSNR
        coreml_ms = torch_ms = None
        if accepted:
            coreml_ms = self._time(lambda: self._predict(runner, padded))
            torch_ms = self._time_torch_path(padded)
            margin = NEURAL_ENGINE_SPEED_MARGIN if unit == NEURAL_ENGINE else 1.0
            accepted = coreml_ms <= torch_ms * margin
        reason = (
            "matched and fast enough"
            if accepted
            else (SPEED_REJECTION_REASON if coreml_ms is not None else "did not match PyTorch")
        )
        program.store_verdict(
            unit,
            {
                "accepted": accepted,
                "reason": reason,
                "psnr": None if math.isinf(psnr) else round(psnr, 2),
                "coreml_ms": None if coreml_ms is None else round(coreml_ms, 2),
                "torch_ms": None if torch_ms is None else round(torch_ms, 2),
            },
        )
        logger.info(
            "Core ML gate %s %s: %s (PSNR %.1f dB, %s ms vs PyTorch %s ms)",
            self.architecture,
            unit,
            reason,
            psnr,
            coreml_ms,
            torch_ms,
        )
        if accepted:
            state["pending"] = False
            self._announce(unit)
            self._drop_fast_fallback()
            self._park_fallback()
            return candidate
        if reason == SPEED_REJECTION_REASON:
            state["retry"] = True
            skipped = state.setdefault("skipped_speed_units", [])
            if unit not in skipped:
                skipped.append(unit)
        self._next_runner(state)
        return None

    def _time_torch_path(self, padded: torch.Tensor) -> float:
        """Time the PyTorch path production would run for this tile shape."""
        large = padded.shape[-2] * padded.shape[-1] > MAXIMUM_PIXELS
        if self.fallback_fast_dtype == self.fallback_dtype or self.fallback_device.type == "cpu":
            if large:
                return self._time(
                    lambda: self._run_fallback_tiled(padded),
                    synchronize=self.fallback_device,
                    repeats=1,
                )
            return self._time(lambda: self._run_fallback(padded), synchronize=self.fallback_device)
        self._unpark_fallback()
        with _without_runtime_patches(self.fallback):
            fast_model = copy.deepcopy(self.fallback)
        try:
            fast_model = fast_model.to(self.fallback_device, self.fallback_fast_dtype).eval()
            _optimize_torch_fallback(fast_model, self.architecture)

            def run_fast(tensor, _model=fast_model):
                return self.fallback_call(
                    _model, tensor.to(self.fallback_device, self.fallback_fast_dtype)
                )

            if large:
                return self._time(
                    lambda: self._run_fallback_tiled(padded, run_fast),
                    synchronize=self.fallback_device,
                    repeats=1,
                )
            return self._time(lambda: run_fast(padded), synchronize=self.fallback_device)
        finally:
            del fast_model
            if self.fallback_device.type == "mps" and torch.backends.mps.is_available():
                torch.mps.empty_cache()
            elif self.fallback_device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    @staticmethod
    def _time(function, *, synchronize: torch.device | None = None, repeats: int = 3) -> float:
        def run():
            function()
            if synchronize is not None and synchronize.type == "mps":
                torch.mps.synchronize()

        run()
        samples = []
        for _ in range(repeats):
            started = time.perf_counter()
            run()
            samples.append((time.perf_counter() - started) * 1000)
        samples.sort()
        return samples[len(samples) // 2]

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        self._check_cancelled()
        height, width = image.shape[-2:]
        shape = self.shape
        if shape is None:
            side = max(height, width)
            shape = self.shape = self._shape_for(side, side)
        if height > shape[0] or width > shape[1] or shape[0] * shape[1] > self.maximum_pixels:
            # Larger recovery crops and tile sizes keep PyTorch.
            return self._run_fallback(image)
        state = self._state(shape)
        if state["runner"] is None and state["remaining"]:
            self._next_runner(state)
        padded = self._pad(image, shape)
        while state["runner"] is not None:
            self._check_cancelled()
            try:
                if state["pending"]:
                    output = self._gate(state, padded)
                    if output is None:
                        continue
                else:
                    output = self._predict(state["runner"], padded)
                    self._park_fallback()
            except InterruptedError:
                raise
            except Exception as error:  # noqa: BLE001
                logger.warning("Core ML %s failed during a tile: %s", state["unit"], error)
                if _is_resource_failure(error):
                    # Out of resources says nothing about the program: store nothing
                    # and finish this run on PyTorch.
                    state["remaining"].clear()
                    state["runner"], state["unit"], state["pending"] = None, None, False
                    break
                state["program"].store_verdict(
                    state["unit"], {"accepted": False, "reason": str(error)[:500]}
                )
                self._next_runner(state)
                continue
            self._check_cancelled()
            return output[..., : height * self.scale, : width * self.scale]
        if self.active_unit is not None:
            self.active_unit = None
            if NEURAL_ENGINE in self.units:
                self._status(f"{self.architecture} runs on the GPU, not the Neural Engine.")
            else:
                self._status(f"{self.architecture} runs on the GPU.")
        if image.shape[-2] * image.shape[-1] > MAXIMUM_PIXELS:
            return self._run_fallback_tiled(image, self._run_fast_fallback)
        return self._run_fast_fallback(image)


class CoreMLImageDescriptor:
    """A Spandrel descriptor whose network runs through Core ML when it can."""

    def __init__(
        self,
        descriptor,
        *,
        units: tuple[str, ...],
        identity: str,
        cache_dir: str | os.PathLike[str] | None = None,
        fallback_fast_dtype: torch.dtype | None = None,
    ):
        self.descriptor = copy.copy(descriptor)
        self.descriptor._model = _CoreMLImage(
            descriptor,
            units,
            identity,
            cache_dir=Path(cache_dir) if cache_dir is not None else default_cache_directory(),
            fallback_fast_dtype=fallback_fast_dtype,
        ).eval()
        self.descriptor._call_fn = lambda model, image: model(image)

    def set_fallback_fast_dtype(self, dtype: torch.dtype) -> None:
        self.model.set_fallback_fast_dtype(dtype)

    def __getattr__(self, name):
        return getattr(self.descriptor, name)

    def __call__(self, image):
        return self.descriptor(image)

    def normal_path_gave_up(self, shape: tuple[int, int]) -> bool:
        return self.model.normal_path_gave_up(shape)

    def set_cancel_event(self, cancel_event):
        self.model.cancel_event = cancel_event

    def set_status_callback(self, callback):
        self.model.status_callback = callback

    def set_note_callback(self, callback):
        self.model.note_callback = callback

    def prepare_tiles(self, tile_size: int, halo: int, frame: tuple[int, int] | None = None):
        self.model.prepare(tile_size, halo, frame)

    def prepare_whole_frame(self) -> bool:
        return self.model.prepare_whole_frame()

    def whole_frame_shape(self, height: int, width: int, halo: int) -> tuple[int, int] | None:
        return self.model.whole_frame_shape(height, width, halo)

    @property
    def active_unit(self) -> str | None:
        """The compute unit of the last tile Core ML ran, or None when PyTorch ran it."""
        return self.model.active_unit

    @property
    def fixed_input_shape(self) -> tuple[int, int] | None:
        return self.model.fixed_shape()

    @property
    def window_phase(self) -> int:
        return self.model.window_phase

    @property
    def input_device(self) -> torch.device | None:
        return torch.device("cpu") if self.model.fixed_shape() is not None else None


def prepare_export_model(module: torch.nn.Module, architecture: str) -> None:
    """Freeze SPAN's three-branch convolutions into plain ones before tracing.

    From LocalSR's ``onnx_runtime.prepare_export_model``, SPAN part (the NAFNet part is for
    architectures this package keeps on PyTorch).
    """
    for name, child in list(module.named_children()):
        kind = type(child).__name__
        if architecture == "SPAN" and kind == "Conv3XC":
            # Freeze the exact FP32 inference weights before tracing. Repeating
            # reparameterization inside forward adds stateful export operations.
            child.update_params()
            fused = copy.deepcopy(child.eval_conv)
            if child.has_relu:
                fused = torch.nn.Sequential(fused, torch.nn.LeakyReLU(0.05))
            setattr(module, name, fused)
        else:
            prepare_export_model(child, architecture)


class _RawImage(torch.nn.Module):
    """The network as Spandrel calls it, on the CPU in FP32: what is traced and converted."""

    def __init__(self, descriptor):
        super().__init__()
        self.model = copy.deepcopy(descriptor.model).cpu().float().eval()
        self.call_fn = descriptor._call_fn
        prepare_export_model(self.model, descriptor.architecture.name)

    def forward(self, image):
        return self.call_fn(self.model, image)
