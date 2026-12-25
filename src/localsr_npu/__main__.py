# Copyright (c) 2026 Hermes Reisner
# SPDX-License-Identifier: AGPL-3.0-only
# Licensed under GNU AGPL v3 only; see LICENSE and LICENSE-EXCEPTIONS.

"""Entry point for ``python -m localsr_npu``."""

from ._cli import main

if __name__ == "__main__":
    raise SystemExit(main())
