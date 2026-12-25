# Copyright (c) 2026 Hermes Reisner
# SPDX-License-Identifier: AGPL-3.0-only
# Licensed under GNU AGPL v3 only; see LICENSE and LICENSE-EXCEPTIONS.

"""One frame through one model: tiles or a whole frame, fixed NPU windows, exact stitching.

The functions here are LocalSR's video frame path (``src/localsr/core/inference.py`` and
``tiling.py``, 0.8.0 RC2), reduced to what an 8-bit RGB frame on Core ML, Intel NPU / ONNX,
the GPU or the CPU needs. On fixed-shape NPU routes every step that decides a pixel is
unchanged: the fixed window around each tile, the padding, SPAN and NAFNet instability
checks, the recovery with more context, and the rounding to 8 bits.
"""

from __future__ import annotations

import contextlib
import gc
import inspect
import logging
import math
import platform
import threading
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ._mps_quantise import quantise_core, quantise_core_hwc

logger = logging.getLogger(__name__)

# Networks where every output pixel sees the whole input: DAT pools its channel attention over
# the tile and anchors its 8x32 attention windows at the tile's corner. Pixels mirrored around a
# tile at the picture's edge change that whole tile, not only the border band, so their edge
# tiles stop at the picture's edge, as upstream runs them.
EDGE_CUT_ARCHITECTURES = frozenset({"DAT"})


def _cuts_edges(info) -> bool:
    return getattr(info, "architecture", "") in EDGE_CUT_ARCHITECTURES


class UnstableRestorationError(ValueError):
    """Raw restoration values are invalid before the descriptor's range clipping."""


class _TilesInstead(Exception):
    """A whole video frame failed a check: the frame runs again in tiles."""


# Tiles ------------------------------------------------------------------------------------


@dataclass
class TileCoordinates:
    # Input coordinates for the core tile (non-overlapping)
    core_x: int
    core_y: int
    core_w: int
    core_h: int

    # Input coordinates including the halo (might go out of bounds, requiring padding)
    halo_x: int
    halo_y: int
    halo_w: int
    halo_h: int

    # How much padding was needed for out-of-bounds halo regions
    pad_left: int
    pad_right: int
    pad_top: int
    pad_bottom: int

    # Where to write the output tile in the final scaled image
    out_x: int
    out_y: int
    out_w: int
    out_h: int


def generate_tiles(
    width: int, height: int, tile_size: int, halo: int, scale: int
) -> Iterator[TileCoordinates]:
    """Tile coordinates for an image of ``width`` x ``height``, row by row."""
    for y in range(0, height, tile_size):
        for x in range(0, width, tile_size):
            core_w = min(tile_size, width - x)
            core_h = min(tile_size, height - y)
            yield make_tile(width, height, x, y, core_w, core_h, halo, scale)


def make_tile(
    width: int, height: int, x: int, y: int, core_w: int, core_h: int, halo: int, scale: int
) -> TileCoordinates:
    """Construct a bounded image region with the same edge padding as the grid."""
    halo_x = x - halo
    halo_y = y - halo
    halo_w = core_w + 2 * halo
    halo_h = core_h + 2 * halo

    pad_left = max(0, -halo_x)
    pad_top = max(0, -halo_y)
    pad_right = max(0, (halo_x + halo_w) - width)
    pad_bottom = max(0, (halo_y + halo_h) - height)

    return TileCoordinates(
        core_x=x,
        core_y=y,
        core_w=core_w,
        core_h=core_h,
        halo_x=halo_x + pad_left,
        halo_y=halo_y + pad_top,
        halo_w=halo_w - pad_left - pad_right,
        halo_h=halo_h - pad_top - pad_bottom,
        pad_left=pad_left,
        pad_right=pad_right,
        pad_top=pad_top,
        pad_bottom=pad_bottom,
        out_x=x * scale,
        out_y=y * scale,
        out_w=core_w * scale,
        out_h=core_h * scale,
    )


def fixed_window(
    img_tensor: torch.Tensor, tile, shape: tuple[int, int], phase: int = 1
) -> tuple[torch.Tensor, int, int] | None:
    """Cut a fixed (height, width) input around a tile's core from real image pixels.

    Fixed-shape backends (Core ML, Intel NPU) would otherwise pad a smaller edge tile with
    replicated pixels, which large receptive fields notice. The window keeps LocalSR's
    reflected halo at image borders and fills the rest of the shape with neighbouring
    pixels; only an image smaller than the window is padded.
    Returns the window and the core's offset inside it.
    """
    halo = tile.core_x - (tile.halo_x - tile.pad_left)
    _, height, width = img_tensor.shape
    if tile.core_h + 2 * halo > shape[0] or tile.core_w + 2 * halo > shape[1]:
        return None

    def axis(length: int, core_start: int, core_size: int, side: int):
        virtual = length + 2 * halo
        start = core_start + halo - (side - core_size) // 2
        start = max(0, min(start, virtual - side))
        if core_start + core_size == length:
            aligned = start + (core_start - start) % phase
            if aligned <= core_start:
                start = aligned
        low, high = start - halo, start - halo + side
        reflect_before = max(0, -low)
        reflect_after = max(0, min(high, length + halo) - length)
        replicate_after = max(0, high - (length + halo))
        return (
            max(low, 0),
            min(high, length),
            reflect_before,
            reflect_after,
            replicate_after,
            core_start + halo - start,
        )

    y0, y1, top, bottom, extra_bottom, core_top = axis(height, tile.core_y, tile.core_h, shape[0])
    x0, x1, left, right, extra_right, core_left = axis(width, tile.core_x, tile.core_w, shape[1])
    window = img_tensor[:, y0:y1, x0:x1]
    if top or bottom or left or right:
        mode = (
            "replicate"
            if max(left, right) >= window.shape[2] or max(top, bottom) >= window.shape[1]
            else "reflect"
        )
        window = F.pad(window, (left, right, top, bottom), mode=mode)
    if extra_bottom or extra_right:
        window = F.pad(window, (0, extra_right, 0, extra_bottom), mode="replicate")
    return window, core_top, core_left


# Checks and rounding ----------------------------------------------------------------------


def _span_unstable(output: torch.Tensor) -> torch.Tensor:
    low, high = torch.aminmax(output)
    return ~((low >= -4) & (high <= 5))


def _introduced_periodic_signal(output: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    height, width = (output.shape[-2] // 16 * 16, output.shape[-1] // 16 * 16)
    if not height or not width:
        return output.new_zeros(())

    def phases(value):
        value = value[..., :height, :width]
        a, b = value[..., ::2, ::2], value[..., ::2, 1::2]
        c, d = value[..., 1::2, ::2], value[..., 1::2, 1::2]
        return torch.stack(
            [
                F.avg_pool2d(band * 0.25, 8, 8).abs()
                for band in (a - b + c - d, a + b - c - d, a - b - c + d)
            ]
        )

    return (phases(output) - phases(source)).amax()


def _nafnet_unstable(output: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    low, high = torch.aminmax(output)
    added_chroma = (output.amax(dim=1) - output.amin(dim=1)) - (
        source.amax(dim=1) - source.amin(dim=1)
    )
    kernel = (min(4, added_chroma.shape[-2]), min(4, added_chroma.shape[-1]))
    local_added_chroma = F.avg_pool2d(added_chroma.unsqueeze(1), kernel, stride=1)
    return (
        ~((low >= -0.25) & (high <= 1.25))
        | ((output - source).abs().amax() > 0.5)
        | (local_added_chroma.amax() > 0.35)
        | (_introduced_periodic_signal(output, source) > 4 / 255)
    )


def _all_finite(values: torch.Tensor) -> torch.Tensor:
    low, high = torch.aminmax(values)
    return torch.isfinite(low) & torch.isfinite(high)


def _quantise_8bit(values: torch.Tensor) -> torch.Tensor:
    if values.device.type == "mps" and values.ndim == 3:
        pixels = quantise_core(values)
        if pixels is not None:
            return pixels
    return values.to(torch.float32, copy=True).clamp_(0, 1).mul_(255.0).round_().to(torch.uint8)


_DEVICE_QUANTISES: dict[str, bool] = {}


def _quantise_probe() -> tuple[torch.Tensor, torch.Tensor]:
    """Every finite half-precision value, and float32 values around each (k + 0.5) / 255 boundary."""
    half = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.float16)
    half = half[torch.isfinite(half)]
    boundaries = torch.tensor(
        [(k + 0.5) / 255 for k in range(-1, 256)] + [0.0, 1.0, -0.0], dtype=torch.float32
    )
    single = [boundaries]
    for _ in range(8):
        single.append(torch.nextafter(single[-1], torch.full_like(boundaries, 2.0)))
    lower = [boundaries]
    for _ in range(8):
        lower.append(torch.nextafter(lower[-1], torch.full_like(boundaries, -2.0)))
    return half, torch.cat(single + lower[1:])


def _device_key(device) -> str:
    if not isinstance(device, torch.device):
        return str(device)
    index = device.index
    if index is None:
        index = torch.cuda.current_device() if device.type == "cuda" else 0
    return f"{device.type}:{index}"


def _quantises_like_cpu(device: torch.device) -> bool:
    """Whether ``device`` rounds model output to the CPU's exact 8-bit levels, checked once."""
    key = _device_key(device)
    known = _DEVICE_QUANTISES.get(key)
    if known is not None:
        return known
    try:
        agrees = all(
            torch.equal(
                _quantise_8bit(probe.unsqueeze(0).unsqueeze(0).expand(3, 1, -1).to(device)).cpu(),
                _quantise_8bit(probe.unsqueeze(0).unsqueeze(0).expand(3, 1, -1)),
            )
            for probe in _quantise_probe()
        )
    except Exception:  # noqa: BLE001 - a device that fails the check keeps CPU rounding
        agrees = False
    _DEVICE_QUANTISES[key] = agrees
    return agrees


def _fixed_tile_pixels(
    output: torch.Tensor,
    source_window: torch.Tensor,
    tile: TileCoordinates,
    top: int,
    left: int,
    info,
) -> np.ndarray | None:
    if not bool(_all_finite(output)):
        return None
    scale = info.scale
    core = output[
        0,
        :,
        top * scale : (top + tile.core_h) * scale,
        left * scale : (left + tile.core_w) * scale,
    ]
    architecture = getattr(info, "architecture", "").lower()
    if architecture == "span" and bool(_span_unstable(core)):
        return None
    if architecture == "nafnet":
        source_core = source_window[:, top : top + tile.core_h, left : left + tile.core_w]
        if bool(_nafnet_unstable(core.unsqueeze(0), source_core.unsqueeze(0))):
            return None
    return _quantise_8bit(core).numpy()


def _write_tile_core(out_hwc: np.ndarray, out_array: np.ndarray, tile, core: np.ndarray) -> None:
    """Write one tile's (C, H, W) output core into a frame backed by (H, W, C) memory."""
    rows = slice(tile.out_y, tile.out_y + tile.out_h)
    columns = slice(tile.out_x, tile.out_x + tile.out_w)
    if core.ndim == 3 and core.shape[0] == out_hwc.shape[2]:
        core_hwc = core.transpose(1, 2, 0)
        if core_hwc.flags.c_contiguous:
            out_hwc[rows, columns, :] = core_hwc
            return
        if (
            core.dtype == out_hwc.dtype
            and core.dtype in (np.uint8, np.float32)
            and core.flags.writeable
            and min(core.strides) >= 0
        ):
            torch.from_numpy(out_hwc[rows, columns, :]).copy_(torch.from_numpy(core_hwc))
            return
    out_array[:, rows, columns] = core


class _NeuralEngineAhead:
    """One photo's tiles overlapped across two Neural Engine runners of the same program."""

    def __init__(
        self,
        runners: list,
        tiles: list[TileCoordinates],
        img_tensor: torch.Tensor,
        info,
        shape: tuple[int, int],
        *,
        forget=None,
        gave_up=None,
        phase: int = 1,
    ) -> None:
        from concurrent.futures import ThreadPoolExecutor

        self.forget = forget
        self.gave_up = gave_up
        self.runners = runners[:2]
        self.tiles, self.image, self.info = tiles, img_tensor, info
        self.shape, self.phase = shape, phase
        self.expected = (1, info.out_channels, shape[0] * info.scale, shape[1] * info.scale)
        self.pool = ThreadPoolExecutor(2, thread_name_prefix="localsr-npu-ne")
        self.futures: dict[int, tuple] = {}
        self.failed_unit: str | None = None
        self.stopped = False

    def _render(self, runner, tile: TileCoordinates) -> np.ndarray | None:
        window = fixed_window(self.image, tile, self.shape, self.phase)
        if window is None:
            return None
        pixels, top, left = window
        with torch.inference_mode():
            output = torch.as_tensor(
                runner.predict({"image": pixels.unsqueeze(0).contiguous().numpy()})["restored"]
            )
            if tuple(output.shape) != self.expected:
                return None
            return _fixed_tile_pixels(output, pixels, tile, top, left, self.info)

    def _start(self, index: int) -> None:
        if (
            index < len(self.tiles)
            and index not in self.futures
            and self.failed_unit is None
            and not self.stopped
        ):
            runner = self.runners[index % 2]
            self.futures[index] = (
                runner,
                self.pool.submit(self._render, runner, self.tiles[index]),
            )

    def take(self, index: int) -> np.ndarray | None:
        """Tile ``index``'s pixels, or None so the serial path renders/recovers it."""
        if not self.stopped and callable(self.gave_up) and self.gave_up(self.shape):
            self.stopped = True
        self._start(index)
        self._start(index + 1)
        entry = self.futures.pop(index, None)
        if entry is None:
            return None
        runner, future = entry
        if self.stopped:
            future.cancel()
            return None
        try:
            return future.result()
        except InterruptedError:
            raise
        except Exception as error:  # noqa: BLE001 - the serial path renders the tile
            logger.warning(
                "A Neural Engine lane failed; the photo continues on one runner: %s", error
            )
            self.failed_unit = str(getattr(runner, "unit", ""))
            return None

    def close(self) -> None:
        failed, self.failed_unit = self.failed_unit, None
        for _, future in self.futures.values():
            future.cancel()
        self.pool.shutdown(wait=True)
        self.futures.clear()
        if failed and callable(self.forget):
            self.forget(failed)


def _neural_engine_ahead(
    model, tiles: list[TileCoordinates], img_tensor: torch.Tensor, info
) -> _NeuralEngineAhead | None:
    if len(tiles) < 2:
        return None
    lanes = getattr(model, "batch_lanes", None)
    shape = getattr(model, "fixed_input_shape", None)
    if not callable(lanes) or shape is None:
        return None
    phase = getattr(model, "window_phase", 1)
    window = fixed_window(img_tensor, tiles[0], shape, phase)
    if window is None:
        return None
    try:
        with torch.inference_mode():
            runners = lanes(window[0].unsqueeze(0).contiguous(), shape, gpu=False)
    except InterruptedError:
        raise
    except Exception as error:  # noqa: BLE001 - the serial path runs the photo
        logger.warning("Neural Engine lanes are unavailable; using one runner: %s", error)
        return None
    if len(runners) < 2:
        return None
    return _NeuralEngineAhead(
        runners,
        tiles,
        img_tensor,
        info,
        shape,
        forget=getattr(model, "forget_batch_unit", None),
        gave_up=getattr(model, "normal_path_gave_up", None),
        phase=phase,
    )


def _out_of_memory(error: BaseException) -> bool:
    if isinstance(error, MemoryError) or type(error).__name__ == "OutOfMemoryError":
        return True
    text = str(error).lower()
    return "out of memory" in text or "not enough memory" in text or "allocate" in text


def clear_device_cache(device: torch.device) -> None:
    if device.type == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


_X86_MACHINES = frozenset({"x86_64", "amd64", "i386", "i686"})


def _mkldnn_context(architecture: str, device: torch.device, torch_route: bool):
    if (
        torch_route
        and architecture in {"plksr", "realplksr"}
        and device.type == "cpu"
        and platform.machine().lower() in _X86_MACHINES
    ):
        flags = getattr(getattr(torch.backends, "mkldnn", None), "flags", None)
        if callable(flags):
            return flags(enabled=False)
    return contextlib.nullcontext()


# The halo the PyTorch route needs -----------------------------------------------------------


def _receptive_radius(network, architecture: str) -> int | None:
    if not isinstance(network, torch.nn.Module):
        return None
    if architecture == "PULSE":
        body = getattr(network, "body", None)
        return 2 + 2 * len(body) if isinstance(body, torch.nn.Sequential) else None
    if architecture == "SPAN":
        blocks = [m for m in network.modules() if type(m).__name__ == "SPAB"]
        return 3 + 3 * len(blocks) if blocks else None
    return None


def effective_halo(network, architecture: str, halo: int, min_dim: int | None = None) -> int:
    if halo <= 0:
        return halo
    if min_dim is not None and min_dim <= halo:
        return halo
    radius = _receptive_radius(network, architecture)
    if radius is None:
        return halo
    aligned = ((radius + 7) // 8) * 8
    return min(halo, aligned)


# One tile ---------------------------------------------------------------------------------


def _tile_input(tile, img_tensor: torch.Tensor, model, halo: int, *, info, tile_size: int):
    from ._coreml import MAXIMUM_PIXELS, MAXIMUM_PIXELS_BY_ARCHITECTURE, SIDE_ALIGNMENT

    fixed_shape = getattr(model, "fixed_input_shape", None)
    phase = getattr(model, "window_phase", 1)
    if (
        not fixed_shape
        and info.architecture in {"ESRGAN", "RealESRGAN"}
        and (tile.core_w < tile_size or tile.core_h < tile_size)
    ):
        multiple = math.lcm(SIDE_ALIGNMENT, max(1, info.size_requirements_mult))
        side = max(tile_size + 2 * halo, info.size_requirements_min, 1)
        side = ((side + multiple - 1) // multiple) * multiple
        limit = MAXIMUM_PIXELS_BY_ARCHITECTURE.get(info.architecture, MAXIMUM_PIXELS)
        if side * side <= limit:
            fixed_shape = (side, side)
            factor = getattr(getattr(model, "model", model), "shuffle_factor", phase)
            phase = factor if isinstance(factor, int) and factor > 0 else 1
    if fixed_shape:
        window = fixed_window(img_tensor, tile, fixed_shape, phase)
        if window is not None:
            return window

    tile_input = img_tensor[
        :, tile.halo_y : tile.halo_y + tile.halo_h, tile.halo_x : tile.halo_x + tile.halo_w
    ]
    if _cuts_edges(info):
        return tile_input, halo - tile.pad_top, halo - tile.pad_left
    if tile.pad_left > 0 or tile.pad_right > 0 or tile.pad_top > 0 or tile.pad_bottom > 0:
        if (
            tile.pad_left >= tile_input.shape[2]
            or tile.pad_right >= tile_input.shape[2]
            or tile.pad_top >= tile_input.shape[1]
            or tile.pad_bottom >= tile_input.shape[1]
        ):
            mode = "replicate"
        else:
            mode = "reflect"
        tile_input = F.pad(
            tile_input, (tile.pad_left, tile.pad_right, tile.pad_top, tile.pad_bottom), mode=mode
        )
    return tile_input, halo, halo


def _run_tile_once(
    tile,
    img_tensor: torch.Tensor,
    info,
    device: torch.device,
    precision: torch.dtype,
    halo: int,
    model,
    *,
    tile_size: int,
    torch_route: bool,
) -> np.ndarray:
    tile_input, core_top, core_left = _tile_input(
        tile, img_tensor, model, halo, info=info, tile_size=tile_size
    )
    mult = info.size_requirements_mult
    min_size = info.size_requirements_min
    th, tw = tile_input.shape[1], tile_input.shape[2]
    target_w = ((max(tw, min_size) + mult - 1) // mult) * mult
    target_h = ((max(th, min_size) + mult - 1) // mult) * mult
    if getattr(info, "size_requirements_square", False):
        target_w = target_h = max(target_w, target_h)
    pad_w, pad_h = target_w - tw, target_h - th
    if pad_w > 0 or pad_h > 0:
        tile_input = F.pad(tile_input, (0, pad_w, 0, pad_h), mode="replicate")

    staging = getattr(model, "input_device", None)
    source = tile_input.unsqueeze(0)
    if staging is not None:
        network_input = source.to(staging, torch.float32)
    else:
        network_input = source.to(device).to(precision)

    hook = None
    unstable: list[torch.Tensor] = []
    architecture = info.architecture.lower()
    scale = info.scale
    if architecture in {"nafnet", "span"}:
        raw_model = getattr(model, "model", model)
        if isinstance(raw_model, torch.nn.Module):

            def validate_raw(_module, args, output):
                core = output[
                    ...,
                    core_top * scale : (core_top + tile.core_h) * scale,
                    core_left * scale : (core_left + tile.core_w) * scale,
                ]
                if architecture == "span":
                    unstable.append(_span_unstable(core))
                    return
                source_core = args[0][
                    ..., core_top : core_top + tile.core_h, core_left : core_left + tile.core_w
                ]
                unstable.append(_nafnet_unstable(core, source_core))

            hook = raw_model.register_forward_hook(validate_raw)
    try:
        with torch.no_grad(), _mkldnn_context(architecture, device, torch_route):
            out_device = model(network_input)
    finally:
        if hook is not None:
            hook.remove()

    output = out_device.squeeze(0)
    core = output[
        :,
        core_top * scale : (core_top + tile.core_h) * scale,
        core_left * scale : (core_left + tile.core_w) * scale,
    ]
    finite = _all_finite(out_device)

    def require_usable() -> None:
        if any(bool(flag) for flag in unstable):
            if architecture == "span":
                raise UnstableRestorationError("SPAN produced extreme pixel values.")
            raise UnstableRestorationError("NAFNet produced unstable SDR values or colour changes.")
        if not bool(finite):
            raise ValueError("Model produced NaN or Infinity. Precision might be unsupported.")

    if core.device.type != "cpu" and _quantises_like_cpu(core.device):
        if core.device.type == "mps" and core.ndim == 3 and core.shape[0] == 3:
            hwc = quantise_core_hwc(core)
            if hwc is not None:
                pixels_hwc = hwc.cpu()
                require_usable()
                return pixels_hwc.numpy().transpose(2, 0, 1)
        if core.ndim == 3 and core.shape[0] == 3:
            pixels_hwc = _quantise_8bit(core).permute(1, 2, 0).contiguous().cpu()
            require_usable()
            return pixels_hwc.numpy().transpose(2, 0, 1)
        pixels = _quantise_8bit(core).cpu()
    else:
        pixels = _quantise_8bit(core.cpu())
    require_usable()
    return pixels.numpy()


def run_tile(
    tile,
    img_tensor: torch.Tensor,
    info,
    device: torch.device,
    precision: torch.dtype,
    halo: int,
    model,
    *,
    cancel_event: threading.Event,
    tile_size: int,
    torch_route: bool,
) -> np.ndarray:
    def run(region, image=img_tensor):
        if cancel_event.is_set():
            raise InterruptedError("Cancelled")
        set_cancel = getattr(model, "set_cancel_event", None)
        if callable(set_cancel):
            set_cancel(cancel_event)
        return _run_tile_once(
            region,
            image,
            info,
            device,
            precision,
            halo,
            model,
            tile_size=tile_size,
            torch_route=torch_route,
        )

    try:
        return run(tile)
    except UnstableRestorationError:
        pass
    _, height, width = img_tensor.shape
    attempted = {(tile.core_x, tile.core_y, tile.core_w, tile.core_h)}
    for size, fill_edges in ((512, False), (512, True), (1024, False), (1024, True)):
        if size <= max(tile.core_w, tile.core_h):
            continue
        x = max(tile.core_x // size * size, tile.core_x + tile.core_w - size)
        y = max(tile.core_y // size * size, tile.core_y + tile.core_h - size)
        if fill_edges:
            x, y = min(x, max(0, width - size)), min(y, max(0, height - size))
        region = make_tile(
            width, height, x, y, min(size, width - x), min(size, height - y), halo, info.scale
        )
        key = (region.core_x, region.core_y, region.core_w, region.core_h)
        if key in attempted:
            continue
        attempted.add(key)
        try:
            output = run(region)
        except UnstableRestorationError:
            continue
        except (RuntimeError, MemoryError) as error:
            if _out_of_memory(error):
                raise UnstableRestorationError(
                    f"{info.architecture} needs more image context for this region, but the "
                    "device has insufficient memory. No damaged output was produced."
                ) from error
            raise
        scale = info.scale
        ox, oy = (tile.core_x - x) * scale, (tile.core_y - y) * scale
        logger.warning(
            "Recovered %s region (%s, %s) using %s-pixel context on %s.",
            info.architecture,
            tile.core_x,
            tile.core_y,
            size,
            device,
        )
        return output[:, oy : oy + tile.out_h, ox : ox + tile.out_w].copy()
    window = img_tensor[
        :, tile.halo_y : tile.halo_y + tile.halo_h, tile.halo_x : tile.halo_x + tile.halo_w
    ]
    for name, flip_rows in (("mirrored left-right", False), ("rotated 180 degrees", True)):
        axes = (-2, -1) if flip_rows else (-1,)
        mirrored = make_tile(
            tile.halo_w,
            tile.halo_h,
            tile.halo_w - (tile.core_x - tile.halo_x) - tile.core_w,
            (tile.halo_h - (tile.core_y - tile.halo_y) - tile.core_h)
            if flip_rows
            else tile.core_y - tile.halo_y,
            tile.core_w,
            tile.core_h,
            halo,
            info.scale,
        )
        try:
            output = run(mirrored, window.flip(axes).contiguous())
        except UnstableRestorationError:
            continue
        logger.warning(
            "Recovered %s region (%s, %s) %s on %s.",
            info.architecture,
            tile.core_x,
            tile.core_y,
            name,
            device,
        )
        return np.ascontiguousarray(np.flip(output, axis=axes))
    raise UnstableRestorationError(
        f"{info.architecture} produced unstable values in this image region even with more "
        "context. No damaged output was produced. Try another model."
    )


# One frame --------------------------------------------------------------------------------


def _whole_frame_gave_up(model) -> bool:
    gave_up = getattr(model, "normal_path_gave_up", None)
    shape = getattr(getattr(model, "model", None), "shape", None)
    return callable(gave_up) and shape is not None and bool(gave_up(shape))


def _call_whole_frame_shape(frame_shape, h: int, w: int, halo: int, expected_frames: int | None):
    params = inspect.signature(frame_shape).parameters
    if "expected_frames" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    ):
        return frame_shape(h, w, halo, expected_frames=expected_frames)
    return frame_shape(h, w, halo)


def process_frame(
    img_tensor: torch.Tensor,
    model,
    info,
    device: torch.device,
    precision: torch.dtype,
    *,
    tile_size: int,
    halo: int,
    cancel_event: threading.Event,
    whole_frame: bool = True,
    torch_route: bool,
    expected_frames: int | None = None,
    background_compile: bool = False,
    tile_size_state: list[int] | None = None,
    photo: bool = False,
) -> np.ndarray:
    """One (3, H, W) float32 frame in [0, 1] through ``model``: (H*s, W*s, 3) uint8 out.

    With ``whole_frame``, a Core ML model that can run the frame in one call (SPAN, or
    measured PULSE checkpoints such as Live x2) does so; a frame whose whole-frame program
    is unavailable or rejected runs in tiles. Out of memory halves the tile size, down to
    4 pixels, and persists the reduced tile size into ``tile_size_state`` when provided.
    """
    _, h, w = img_tensor.shape
    scale = info.scale
    channels = info.out_channels

    def new_output() -> tuple[np.ndarray, np.ndarray]:
        hwc = np.empty((h * scale, w * scale, channels), dtype=np.uint8)
        return hwc, hwc.transpose(2, 0, 1)

    base_tile_size = tile_size_state[0] if tile_size_state else tile_size
    configure_scope = getattr(model, "configure_video_scope", None)
    if callable(configure_scope):
        configure_scope(
            height=h,
            width=w,
            tile_size=base_tile_size,
            halo=halo,
            expected_frames=expected_frames,
        )

    out_hwc, out_array = new_output()
    current_tile_size = base_tile_size
    min_tile_size = 4
    frame_shape = getattr(model, "whole_frame_shape", None)
    whole = bool(
        whole_frame
        and callable(frame_shape)
        and _call_whole_frame_shape(frame_shape, h, w, halo, expected_frames)
    )
    if whole:
        current_tile_size = max(w, h)
    elif torch_route:
        halo = effective_halo(getattr(model, "model", model), info.architecture, halo, min(h, w))

    while whole or current_tile_size >= min_tile_size:
        deferred = False
        deferred_compile = False
        ahead: _NeuralEngineAhead | None = None
        try:
            tiles = list(generate_tiles(w, h, current_tile_size, halo, scale))
            prepare = getattr(model, "prepare_tiles", None)
            if callable(prepare):
                prepare(current_tile_size, halo, (h, w) if whole else None)
            if background_compile:
                defer = getattr(model, "defer_compile", None)
                if callable(defer):
                    deferred_compile = bool(defer())
                    deferred = True
            if whole and not deferred_compile:
                set_cancel = getattr(model, "set_cancel_event", None)
                if callable(set_cancel):
                    set_cancel(cancel_event)
                prepare_whole = getattr(model, "prepare_whole_frame", None)
                if callable(prepare_whole) and not prepare_whole():
                    raise _TilesInstead
            if photo and not whole and not deferred_compile:
                set_cancel = getattr(model, "set_cancel_event", None)
                if callable(set_cancel):
                    set_cancel(cancel_event)
                ahead = _neural_engine_ahead(model, tiles, img_tensor, info)
            for idx, tile in enumerate(tiles):
                if cancel_event.is_set():
                    raise InterruptedError("Cancelled")
                core = ahead.take(idx) if ahead is not None else None
                if core is None:
                    core = run_tile(
                        tile,
                        img_tensor,
                        info,
                        device,
                        precision,
                        halo,
                        model,
                        cancel_event=cancel_event,
                        tile_size=current_tile_size,
                        torch_route=torch_route,
                    )
                if whole and not deferred_compile and _whole_frame_gave_up(model):
                    raise _TilesInstead
                _write_tile_core(out_hwc, out_array, tile, core)
            if not whole and tile_size_state is not None:
                tile_size_state[0] = current_tile_size
            return out_hwc
        except _TilesInstead:
            whole = False
            current_tile_size = base_tile_size
            out_hwc, out_array = new_output()
            continue
        except (RuntimeError, MemoryError) as error:
            if not _out_of_memory(error):
                raise
            if ahead is not None:
                ahead.close()
                ahead = None
            clear_device_cache(device)
            gc.collect()
            if whole:
                whole = False
                current_tile_size = base_tile_size
            else:
                previous = current_tile_size
                current_tile_size //= 2
                if current_tile_size >= min_tile_size:
                    logger.warning(
                        "Tile size fell back from %d to %d after running out of memory.",
                        previous,
                        current_tile_size,
                    )
            if current_tile_size < min_tile_size:
                raise MemoryError(
                    "Out of memory. Reduced the tile size to the minimum and it still failed."
                ) from error
            out_hwc, out_array = new_output()
            continue
        finally:
            if ahead is not None:
                ahead.close()
            if deferred:
                compile_deferred = getattr(model, "compile_deferred", None)
                if callable(compile_deferred):
                    compile_deferred()
    raise RuntimeError("Failed to process the frame.")
