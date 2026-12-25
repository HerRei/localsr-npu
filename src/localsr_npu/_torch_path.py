# Copyright (c) 2026 Hermes Reisner
# SPDX-License-Identifier: AGPL-3.0-only
# Licensed under GNU AGPL v3 only; see LICENSE and LICENSE-EXCEPTIONS.

"""The PyTorch side: SPAN's one-time branch fusion, tuned PyTorch kernels, and auto precision.

Copied from LocalSR's ``src/localsr/core/inference.py`` (0.8.0), together with ``_fast_cnn``
and ``_restore_kernels``. The fusion and Metal/CPU/CUDA optimizations give the PyTorch route
and the Core ML gate's reference speed check the same performance as LocalSR itself.
"""

from __future__ import annotations

import types
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from . import _fast_cnn
from ._restore_kernels import accelerate_restoration_model

# Architectures that passed LocalSR's committed FP16 gate on the Apple GPU (``mps-apple`` in
# its ``fp16_gate.json``: ESRGAN, PULSE and SPAN passed; HAT and PLKSR did not). ``auto``
# picks FP16 for these on MPS when the checkpoint supports it, and FP32 everywhere else.
APPLE_FP16_ARCHITECTURES = frozenset({"ESRGAN", "PULSE", "SPAN"})
CUDA_FP16_ARCHITECTURES = frozenset({"PULSE", "SPAN"})
_GATE_ARCH_ALIASES = {"RealESRGAN": "ESRGAN", "RealPLKSR": "PLKSR"}
PRECISIONS = ("auto", "fp16", "fp32")


def resolve_precision(
    precision: str,
    device_type: str,
    architecture: str,
    half_supported: bool,
    *,
    coreml_active: bool = False,
) -> torch.dtype:
    """The dtype a precision setting means for one device and architecture.

    The CPU runs FP32 whatever is asked: PyTorch has no fast FP16 path there. ``fp16`` gives
    FP16 where the checkpoint supports it. ``auto`` gives FP16 on the Apple GPU (and CUDA/ROCm
    for PULSE and SPAN) only for an architecture that passed LocalSR's FP16 gate there, and
    not while Core ML runs the model (the PyTorch copy is then the gate's FP32 reference).
    """
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}, not {precision!r}.")
    if device_type == "cpu":
        return torch.float32
    if precision == "fp16":
        return torch.float16 if half_supported else torch.float32
    if precision == "auto" and not coreml_active and half_supported:
        canonical = _GATE_ARCH_ALIASES.get(architecture, architecture)
        if device_type == "mps" and canonical in APPLE_FP16_ARCHITECTURES:
            return torch.float16
        if device_type == "cuda" and canonical in CUDA_FP16_ARCHITECTURES:
            return torch.float16
    return torch.float32


def _conv3xc_branches(module) -> tuple:
    """Where and how a Conv3XC's branch weights live; a move or a cast changes it."""
    return tuple(
        (p.data_ptr(), p.dtype, p.device)
        for name, p in module.named_parameters()
        if not name.startswith("eval_conv.")
    )


def _fused_conv3xc_forward(self, x):
    if self.training:
        return type(self).forward(self, x)
    branches = _conv3xc_branches(self)
    if self.__dict__.get("_fused_from") != branches:
        # Moved or cast since the last fusion: fuse again where the weights are now.
        with torch.no_grad():
            self.update_params()
        self.__dict__["_fused_from"] = branches
    out = self.eval_conv(x)
    if self.has_relu:
        out = F.leaky_relu(out, negative_slope=0.05)
    return out


def fuse_span_once(network: torch.nn.Module) -> None:
    """Fuse SPAN's three-branch convolutions once instead of on every call."""
    with torch.no_grad():
        for module in network.modules():
            if type(module).__name__ == "Conv3XC" and callable(
                getattr(module, "update_params", None)
            ):
                module.update_params()
                module.__dict__["_fused_from"] = _conv3xc_branches(module)
                module.forward = types.MethodType(_fused_conv3xc_forward, module)


def optimize_torch_module(module: torch.nn.Module, architecture: str) -> None:
    """Apply LocalSR's inference-only PyTorch optimizations to ``module``."""
    wrapper = SimpleNamespace(model=module)
    if architecture == "SPAN":
        fuse_span_once(module)
    else:
        accelerate_restoration_model(module, architecture)
    _fast_cnn.optimize_model(wrapper, architecture)


def clear_torch_caches(module: object) -> None:
    """Release per-module scratch/FFT/attention buffers allocated by ``_fast_cnn``."""
    target = getattr(module, "model", module)
    if isinstance(target, torch.nn.Module):
        _fast_cnn.clear_runtime_caches(SimpleNamespace(model=target))
