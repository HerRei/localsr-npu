"""One frame through one model: tiles or a whole frame, fixed Core ML windows, exact stitching.

The functions here are LocalSR's video frame path (``src/localsr/core/inference.py`` and
``tiling.py``, 0.8.0), reduced to what an 8-bit RGB frame on Core ML, the Apple GPU or the
CPU needs. On the Core ML route every step that decides a pixel is unchanged: the fixed
window around each tile, the padding, SPAN's instability check, the recovery with more
context, and the rounding to 8 bits. The app's other GPU back ends, its photo paths, its
progress and preview hooks and its safe-memory mode are not here. PyTorch tiles are
always rounded on the CPU; LocalSR rounds on the GPU only where it has checked that the
GPU gives the CPU's bytes, so the bytes are the same.
"""

from __future__ import annotations

import contextlib
import gc
import logging
import math
import platform
import threading
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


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

    Fixed-shape backends (Core ML) would otherwise pad a smaller edge tile with
    replicated pixels, which large receptive fields notice. The window keeps
    LocalSR's reflected halo at image borders and fills the rest of the shape
    with neighbouring pixels; only an image smaller than the window is padded.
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
        # Pixel-unshuffle networks depend on the input origin modulo their
        # shuffle factor. Keep an edge window on the regular tile's grid.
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
    """Whether SPAN's raw output is unusable, as a tensor on the output's device.

    The normalized RGB contract is [0, 1]. Allow ordinary ringing/overshoot,
    but reject the extreme values reproduced on high-contrast periodic crops.
    Clamping these hides the failure as saturated coloured blocks. One pass:
    a NaN makes both ends NaN, and NaN fails both comparisons, so non-finite
    values count as out of range.
    """
    low, high = torch.aminmax(output)
    return ~((low >= -4) & (high <= 5))


def _introduced_periodic_signal(output: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    """Measure new coherent two-pixel patterns, apart from existing texture.

    Some NAFNet failures create faint coloured checks while staying in range.
    Average the three alternating phases over 16x16 regions so isolated noise
    and ordinary edges do not dominate the check. Compare with the source;
    an existing periodic texture is not itself a restoration failure.
    """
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
    """Whether NAFNet's raw output is unusable, as a tensor on the output's device.

    Some unstable crops remain inside the nominal range but introduce large
    coloured checker patterns on neutral scans. Range checks alone miss them.
    A denoiser should not invent this much colour over a coherent patch or
    replace half the SDR signal in a pixel. Averaging added chroma over a 4x4
    neighbourhood keeps catching invented colour blocks while tolerating
    isolated noisy pixels whose true colour returns after denoising.
    """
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
    """``torch.isfinite(values).all()`` in one pass and without a mask the size of the
    output: a NaN makes both ends NaN, and an infinity is an end itself."""
    low, high = torch.aminmax(values)
    return torch.isfinite(low) & torch.isfinite(high)


def _quantise_8bit(values: torch.Tensor) -> torch.Tensor:
    """8-bit levels of model output: clamped to [0, 1], times 255, rounded half to even, all
    in float32."""
    return values.to(torch.float32, copy=True).clamp_(0, 1).mul_(255.0).round_().to(torch.uint8)


def _out_of_memory(error: BaseException) -> bool:
    if isinstance(error, MemoryError) or type(error).__name__ == "OutOfMemoryError":
        return True
    text = str(error).lower()
    return "out of memory" in text or "not enough memory" in text or "allocate" in text


def clear_device_cache(device: torch.device) -> None:
    """Hand cached device memory back to the driver (only for a backend that is there)."""
    if device.type == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


_X86_MACHINES = frozenset({"x86_64", "amd64", "i386", "i686"})


def _mkldnn_context(architecture: str, device: torch.device, torch_route: bool):
    """Disable oneDNN for RealPLKSR on an x86 CPU, where its im2col crashed (torch 2.13)."""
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
    """How far, in input pixels, an output pixel of these networks can see; None if unknown."""
    if not isinstance(network, torch.nn.Module):
        return None
    if architecture == "PULSE":
        body = getattr(network, "body", None)
        # stem and head 3x3 (1 each), two 3x3 per block, Magic Kernel 5x5 alongside (2)
        return 2 + 2 * len(body) if isinstance(body, torch.nn.Sequential) else None
    if architecture == "SPAN":
        blocks = [m for m in network.modules() if type(m).__name__ == "SPAB"]
        # conv_1, three 3x3 Conv3XC per block, conv_2 and the upsampler's 3x3
        return 3 + 3 * len(blocks) if blocks else None
    return None


def effective_halo(network, architecture: str, halo: int, min_dim: int | None = None) -> int:
    """Clamp a tiled halo to the 8-pixel-aligned receptive radius when lossless.

    A pixel inside a tile depends only on input pixels within the network's receptive radius.
    Keeping the halo on a multiple of 8 preserves 8x8 GPU convolution block alignment so
    tiles match the full-halo and whole-frame output byte-for-byte. When an image dimension
    is at most ``halo``, keep ``halo`` unchanged so border padding mode stays identical.
    """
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
    """A tile's network input and the core's offset inside it: a fixed window for a
    fixed-shape backend, else the tile with its halo and edge padding."""
    from ._coreml import MAXIMUM_PIXELS, MAXIMUM_PIXELS_BY_ARCHITECTURE, SIDE_ALIGNMENT

    fixed_shape = getattr(model, "fixed_input_shape", None)
    phase = getattr(model, "window_phase", 1)
    # Match the better-context fixed window on PyTorch's partial ESRGAN
    # edges too, without changing any full tiles.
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
    """One tile through the network: its core as uint8 (C, H, W)."""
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
        # Core ML reads CPU memory; skip the round trip through the GPU.
        network_input = source.to(staging, torch.float32)
    else:
        network_input = source.to(device).to(precision)

    hook = None
    unstable: list[torch.Tensor] = []
    architecture = info.architecture.lower()
    scale = info.scale
    if architecture in {"nafnet", "span"}:
        # Check the network output before Spandrel clamps it. NAFNet and SPAN use separate
        # limits so normal sharpening overshoot is allowed.
        raw_model = getattr(model, "model", model)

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
    # Only the core leaves the device; the halo and the size padding stay behind.
    core = output[
        :,
        core_top * scale : (core_top + tile.core_h) * scale,
        core_left * scale : (core_left + tile.core_w) * scale,
    ]
    finite = _all_finite(out_device)
    pixels = _quantise_8bit(core.cpu())
    if any(bool(flag) for flag in unstable):
        if architecture == "span":
            raise UnstableRestorationError("SPAN produced extreme pixel values.")
        raise UnstableRestorationError("NAFNet produced unstable SDR values or colour changes.")
    if not bool(finite):
        raise ValueError("Model produced NaN or Infinity. Precision might be unsupported.")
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
    """Render a tile, recovering unstable regions with more real context.

    NAFNet and SPAN can produce extreme finite values on some small crops. The
    descriptor clips those into colourful blocks. Retry only that region
    on a larger aligned crop, with the same weights, precision and device.
    If more context does not help, retry it mirrored left-right, then rotated
    180 degrees: the failure can sit on a few pixels and depend on orientation.
    Never publish the damaged tile or substitute an unprocessed source.
    """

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
        # Preserve alignment, including a partial region at the image's
        # right/bottom edges. Non-power-of-two user tile sizes also fit.
        x = max(tile.core_x // size * size, tile.core_x + tile.core_w - size)
        y = max(tile.core_y // size * size, tile.core_y + tile.core_h - size)
        if fill_edges:
            # A partial border crop may still be almost entirely flat
            # paper/black. Fill the context window inward with real pixels.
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
    # Cut out the tile's real pixels (core and halo, clamped to the image) and mirror
    # them. A tile at the image edge keeps the padding it had, mirrored with the rest,
    # so the output is the same region at the same coordinates.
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
) -> np.ndarray:
    """One (3, H, W) float32 frame in [0, 1] through ``model``: (H*s, W*s, 3) uint8 out.

    With ``whole_frame``, a Core ML model that can run the frame in one call (SPAN) does so;
    a frame whose whole-frame program is unavailable or rejected runs in tiles. Out of
    memory halves the tile size, down to 4 pixels.
    """
    _, h, w = img_tensor.shape
    scale = info.scale
    channels = info.out_channels

    def new_output() -> tuple[np.ndarray, np.ndarray]:
        # A (C, H, W) view of (H, W, C) memory: callers get interleaved pixels without a
        # transposing copy. Every tile overwrites its core before the frame is returned.
        hwc = np.empty((h * scale, w * scale, channels), dtype=np.uint8)
        return hwc, hwc.transpose(2, 0, 1)

    out_hwc, out_array = new_output()
    current_tile_size = tile_size
    min_tile_size = 4
    frame_shape = getattr(model, "whole_frame_shape", None)
    whole = bool(whole_frame and callable(frame_shape) and frame_shape(h, w, halo))
    if whole:
        current_tile_size = max(w, h)
    elif torch_route:
        halo = effective_halo(getattr(model, "model", model), info.architecture, halo, min(h, w))

    while whole or current_tile_size >= min_tile_size:
        try:
            tiles = list(generate_tiles(w, h, current_tile_size, halo, scale))
            prepare = getattr(model, "prepare_tiles", None)
            if callable(prepare):
                prepare(current_tile_size, halo, (h, w) if whole else None)
            if whole:
                set_cancel = getattr(model, "set_cancel_event", None)
                if callable(set_cancel):
                    set_cancel(cancel_event)
                prepare_whole = getattr(model, "prepare_whole_frame", None)
                if callable(prepare_whole) and not prepare_whole():
                    raise _TilesInstead
            for tile in tiles:
                if cancel_event.is_set():
                    raise InterruptedError("Cancelled")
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
                if whole and _whole_frame_gave_up(model):
                    # A rejected or unavailable whole-frame Core ML program must use the
                    # ordinary tiled route for this frame.
                    raise _TilesInstead
                out_array[
                    :, tile.out_y : tile.out_y + tile.out_h, tile.out_x : tile.out_x + tile.out_w
                ] = core
            return out_hwc
        except _TilesInstead:
            whole = False
            current_tile_size = tile_size
            out_hwc, out_array = new_output()
            continue
        except (RuntimeError, MemoryError) as error:
            if not _out_of_memory(error):
                raise
            clear_device_cache(device)
            gc.collect()
            if whole:
                whole = False
                current_tile_size = tile_size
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
    raise RuntimeError("Failed to process the frame.")
