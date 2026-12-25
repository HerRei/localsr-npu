# Copyright (c) 2026 Hermes Reisner
# SPDX-License-Identifier: MIT
# Independent MIT reimplementation of the PULSE specification; see NOTICE.md.

"""Vendored PULSE network (MIT) and its Spandrel loader."""

from .arch import PULSE
from .loader import PULSE_DETECTION_KEYS, PULSEArch, pulse_support

__all__ = ["PULSE", "PULSE_DETECTION_KEYS", "PULSEArch", "pulse_support"]
