"""Thin adapter around vendored RISE Observation helpers."""

from __future__ import annotations

from lerobot.values.rise.vendor_setup import ensure_openpi_value_path


def observation_from_batch(obs_dict: dict):
    """Build a vendored ``Observation`` from a preprocessed batch dict."""
    ensure_openpi_value_path()
    from openpi_value.models.model import Observation

    return Observation.from_dict(obs_dict)
