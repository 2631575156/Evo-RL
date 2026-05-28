"""Ensure vendored RISE `openpi_value` package is importable."""

from __future__ import annotations

import sys
from pathlib import Path

_VENDOR_ROOT = Path(__file__).resolve().parent / "vendor"


def ensure_openpi_value_path() -> None:
    vendor_path = str(_VENDOR_ROOT)
    if vendor_path not in sys.path:
        sys.path.insert(0, vendor_path)
