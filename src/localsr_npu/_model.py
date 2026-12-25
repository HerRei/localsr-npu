# Copyright (c) 2026 Hermes Reisner
# SPDX-License-Identifier: AGPL-3.0-only
# Licensed under GNU AGPL v3 only; see LICENSE and LICENSE-EXCEPTIONS.

"""Reading a checkpoint: Spandrel's architectures plus PULSE, without running pickled code."""

from __future__ import annotations

import os
from dataclasses import dataclass
from math import lcm
from pathlib import Path

import spandrel
import torch

from ._pulse import pulse_support

# Spandrel's registry plus PULSE, the network of LocalSR's own models. A copy, so Spandrel's
# global registry stays unchanged; PULSE is detected after Spandrel's own architectures.
MODEL_REGISTRY = spandrel.MAIN_REGISTRY.copy()
MODEL_REGISTRY.add(pulse_support())

# Read as plain tensors: ``torch.load(weights_only=True)`` refuses anything a pickle would run.
PICKLE_SUFFIXES = frozenset({".pth", ".ckpt"})
SAFE_SUFFIXES = frozenset({".safetensors"})


class UnsupportedCheckpointError(ValueError):
    """The file is not a checkpoint this package can read, or its network is not supported."""


@dataclass(frozen=True)
class ModelInfo:
    """What the frame loop needs to know about a checkpoint."""

    architecture: str
    scale: int
    in_channels: int
    out_channels: int
    half_supported: bool
    size_requirements_min: int
    size_requirements_mult: int
    size_requirements_square: bool
    filename: str


class _WeightsOnlyLoader(spandrel.ModelLoader):
    """Spandrel's loader with tensors-only reading of ``.pth`` and ``.ckpt`` files."""

    def _load_pth(self, path):
        return torch.load(path, map_location=self.device, weights_only=True)


def read_checkpoint(path: str | os.PathLike[str]):
    """Load a checkpoint as a Spandrel image descriptor on the CPU, in FP32.

    ``.safetensors`` files are read as they are; ``.pth`` and ``.ckpt`` files are read with
    ``torch.load(weights_only=True)``, which loads tensors and refuses code. TorchScript
    (``.pt``) and other formats are refused.
    """
    file = Path(path)
    suffix = file.suffix.lower()
    if suffix not in SAFE_SUFFIXES | PICKLE_SUFFIXES:
        raise UnsupportedCheckpointError(
            f"{file.name}: localsr-npu reads .safetensors, .pth and .ckpt checkpoints only."
        )
    loader = _WeightsOnlyLoader(registry=MODEL_REGISTRY)
    try:
        descriptor = loader.load_from_file(file)
    except spandrel.UnsupportedModelError as error:
        raise UnsupportedCheckpointError(
            f"{file.name}: its architecture is not one Spandrel or PULSE recognises."
        ) from error
    except FileNotFoundError:
        raise
    except Exception as error:
        raise UnsupportedCheckpointError(f"{file.name} could not be read: {error}") from error
    if not isinstance(descriptor, spandrel.ImageModelDescriptor):
        raise UnsupportedCheckpointError(
            f"{file.name}: only image-to-image models are supported, not "
            f"{type(descriptor).__name__}."
        )
    return descriptor


def describe(descriptor, filename: str) -> ModelInfo:
    """The model facts LocalSR's engine reads (``ModelAdapter.inspect``), from a descriptor."""
    requirements = descriptor.size_requirements
    minimum = int(getattr(requirements, "minimum", 0) or 0)
    multiple = int(getattr(requirements, "multiple_of", 1) or 1)
    square = bool(getattr(requirements, "square", False))
    # Some transformer descriptors (including HAT in Spandrel 0.4.2) expose neutral size
    # requirements even though their model requires inputs aligned to its attention window.
    window_size = getattr(descriptor.model, "window_size", None)
    if isinstance(window_size, int) and window_size > 1:
        multiple = lcm(multiple, window_size)
    elif isinstance(window_size, tuple | list):
        for dimension in window_size:
            if isinstance(dimension, int) and dimension > 1:
                multiple = lcm(multiple, dimension)
    return ModelInfo(
        architecture=str(descriptor.architecture.name),
        scale=int(descriptor.scale),
        in_channels=int(descriptor.input_channels),
        out_channels=int(descriptor.output_channels),
        half_supported=bool(descriptor.supports_half),
        size_requirements_min=minimum,
        size_requirements_mult=multiple,
        size_requirements_square=square,
        filename=filename,
    )
