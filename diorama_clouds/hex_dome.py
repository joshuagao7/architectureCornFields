"""Hexagonal-footprint dome geometry — compatibility layer.

Core implementation lives in :mod:`diorama_clouds.profiles`.
``build_hex_dome`` uses the spherical (original) Z profile.
"""

from __future__ import annotations

import numpy as np

from diorama_clouds.profiles import DomeConfig, ProfileId, build_hex_solid


def hex_dist(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Hexagonal distance; level sets are regular hexagons centred at the origin."""
    ax = np.abs(x)
    ay = np.abs(y)
    return np.maximum(ay, np.maximum(ax * (np.sqrt(3) / 2) + ay * 0.5,
                                      ax * (np.sqrt(3) / 2) - ay * 0.5))


def build_hex_dome(
    radius: float,
    height: float,
    rotation_rad: float = 0.0,
    config: DomeConfig | None = None,
):
    """Spherical-cap hex dome (same as ``ProfileId.SPHERICAL``)."""
    return build_hex_solid(
        radius, height, rotation_rad,
        ProfileId.SPHERICAL, None, config,
    )


__all__ = ["hex_dist", "DomeConfig", "build_hex_dome"]
