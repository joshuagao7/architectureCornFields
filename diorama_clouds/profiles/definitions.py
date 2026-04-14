"""Z-height profile types for hexagonal-footprint domes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


class ProfileId(str, Enum):
    """Vertical extrusion / silhouette of the hex dome."""

    SPHERICAL = "spherical"
    ANGULAR = "angular"
    STEPPED = "stepped"
    SUPERELLIPTIC = "superelliptic"
    POWER = "power"


@dataclass
class ProfileParams:
    """Optional numeric knobs per profile."""

    superelliptic_p: float = 2.5
    """Exponent p in (1 - r^p)^(1/p); larger => flatter top."""
    step_count: int = 8
    """Number of terraces for STEPPED profile."""
    power_gamma: float = 1.85
    """Exponent for POWER profile: (1-r)^gamma."""


def height_factor(r: float, profile: ProfileId, params: ProfileParams | None = None) -> float:
    """Normalized height h(r) in [0, 1] for ring radius fraction r = k / n_rings.

    Apex uses a separate vertex at z=H; rings use z = H * h(r) with h(1)=0.
    """
    p = params or ProfileParams()
    r = float(min(1.0, max(0.0, r)))

    if profile == ProfileId.SPHERICAL:
        return float(np.sqrt(max(0.0, 1.0 - r * r)))

    if profile == ProfileId.ANGULAR:
        return float(1.0 - r)

    if profile == ProfileId.STEPPED:
        n = max(1, int(p.step_count))
        # Plateau levels: h = floor((1-r) * n) / n  => h(0)=1, h(1)=0
        lev = np.floor((1.0 - r) * n)
        return float(lev / n)

    if profile == ProfileId.SUPERELLIPTIC:
        pe = max(1.01, float(p.superelliptic_p))
        rp = r**pe
        return float((max(0.0, 1.0 - rp)) ** (1.0 / pe))

    if profile == ProfileId.POWER:
        g = max(1.01, float(p.power_gamma))
        return float((1.0 - r) ** g)

    raise ValueError(f"Unknown profile: {profile}")
