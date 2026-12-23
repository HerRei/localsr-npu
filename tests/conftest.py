"""Shared test setup: helpers live in this folder, and no test touches the user's own
Core ML cache."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from fakes import fake_coreml, private_cache  # noqa: E402, F401
