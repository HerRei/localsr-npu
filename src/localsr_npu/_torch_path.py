"""The PyTorch side: SPAN's one-time branch fusion and the automatic precision.

Both are copied from LocalSR's ``src/localsr/core/inference.py`` (0.8.0). The fusion gives
every tile the weights SPAN computed for itself before; the precision rule is LocalSR's for
the Apple GPU, with its FP16 gate table for that one backend.
"""

from __future__ import annotations

import types

import torch
import torch.nn.functional as F

# Architectures that passed LocalSR's committed FP16 gate on the Apple GPU (``mps-apple`` in
# its ``fp16_gate.json``: ESRGAN, PULSE and SPAN passed; HAT and PLKSR did not). ``auto``
# picks FP16 for these on MPS when the checkpoint supports it, and FP32 everywhere else.
APPLE_FP16_ARCHITECTURES = frozenset({"ESRGAN", "PULSE", "SPAN"})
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
    FP16 where the checkpoint supports it. ``auto`` gives FP16 only on the Apple GPU, only
    for an architecture that passed LocalSR's FP16 gate there, and not while Core ML runs the
    model (the PyTorch copy is then the gate's FP32 reference).
    """
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}, not {precision!r}.")
    if device_type == "cpu":
        return torch.float32
    if precision == "fp16":
        return torch.float16 if half_supported else torch.float32
    if precision == "auto" and device_type == "mps" and not coreml_active and half_supported:
        if _GATE_ARCH_ALIASES.get(architecture, architecture) in APPLE_FP16_ARCHITECTURES:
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
    """Fuse SPAN's three-branch convolutions once instead of on every call.

    Spandrel's Conv3XC recomputes its fused ``eval_conv`` weights from its branches at
    every forward in eval mode: most of the kernels a SPAN tile runs. They depend on the
    weights alone, so they are computed here once, on the device and in the precision
    the model runs in, which gives every tile the weights it computed for itself before.
    A model moved or cast later fuses again at its next call.
    """
    with torch.no_grad():
        for module in network.modules():
            if type(module).__name__ == "Conv3XC" and callable(
                getattr(module, "update_params", None)
            ):
                module.update_params()
                module.__dict__["_fused_from"] = _conv3xc_branches(module)
                module.forward = types.MethodType(_fused_conv3xc_forward, module)
