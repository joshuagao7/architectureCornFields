"""Cloud placement and per-cloud parameter sampling.

Generates a field of hexagonal-footprint domes using either Poisson-disk
or jittered-grid sampling, with optional cumulus clustering.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh

from diorama_clouds.profiles import (
    DomeConfig,
    ProfileId,
    ProfileParams,
    build_hex_solid,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _sample_height_ratio(
    rng: np.random.Generator,
    base: float,
    spread: float,
) -> float:
    """Per-cloud height ratio: base * U(1-spread, 1+spread), clamped."""
    lo = max(0.12, base * (1.0 - spread))
    hi = min(1.15, base * (1.0 + spread))
    return float(rng.uniform(lo, hi))


@dataclass
class CloudFieldConfig:
    n_clouds: int = 24
    min_radius_mm: float = 6.0
    max_radius_mm: float = 24.0
    height_ratio: float = 0.55
    """Mean dome height factor: height ≈ radius * sampled_height_ratio."""
    height_ratio_spread: float = 0.42
    """Multiplicative variation per cloud: ratio in [base*(1-spread), base*(1+spread)] (clamped)."""
    z_base_mm: float = 25.0
    """Nominal Z height of the cloud layer above the terrain."""
    z_offset_sigma_mm: float = 2.0
    """Random vertical jitter (normal distribution)."""
    cluster_probability: float = 0.4
    """Chance a primary dome spawns satellite domes."""
    cluster_count_min: int = 2
    cluster_count_max: int = 4
    cluster_radius_scale: tuple[float, float] = (0.35, 0.65)
    """Satellite radius as fraction of parent radius."""
    cluster_spread_factor: float = 0.8
    """How far satellites scatter relative to parent radius."""
    sampling_method: str = "poisson"
    """'poisson' for Poisson-disk, 'grid' for jittered grid."""
    dome_n_rings: int = 12
    profile: ProfileId = ProfileId.SPHERICAL
    profile_params: ProfileParams | None = None
    seed: int = 42


# ---------------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------------

def _poisson_disk_sample(
    width: float,
    height: float,
    n_target: int,
    rng: np.random.Generator,
    min_dist: float | None = None,
    max_attempts: int = 30,
) -> np.ndarray:
    """Simple dart-throwing Poisson-disk sampler in 2-D.

    Returns (n, 2) array of points inside [0, width] x [0, height].
    """
    if min_dist is None:
        min_dist = min(width, height) / (np.sqrt(n_target) * 1.2)

    points: list[list[float]] = []
    for _ in range(n_target * max_attempts):
        if len(points) >= n_target:
            break
        candidate = rng.uniform([0, 0], [width, height])
        if len(points) == 0:
            points.append(candidate.tolist())
            continue
        dists = np.linalg.norm(np.array(points) - candidate, axis=1)
        if np.all(dists >= min_dist):
            points.append(candidate.tolist())

    return np.array(points, dtype=np.float64) if points else np.empty((0, 2))


def _jittered_grid_sample(
    width: float,
    height: float,
    n_target: int,
    rng: np.random.Generator,
) -> np.ndarray:
    cols = max(1, int(np.round(np.sqrt(n_target * width / height))))
    rows = max(1, int(np.round(n_target / cols)))
    dx = width / cols
    dy = height / rows
    pts = []
    for r in range(rows):
        for c in range(cols):
            jx = rng.uniform(0.15, 0.85) * dx
            jy = rng.uniform(0.15, 0.85) * dy
            pts.append([c * dx + jx, r * dy + jy])
    return np.array(pts[:n_target], dtype=np.float64)


# ---------------------------------------------------------------------------
# Cloud descriptor
# ---------------------------------------------------------------------------

@dataclass
class CloudInstance:
    cx: float
    cy: float
    cz: float
    radius: float
    height: float
    rotation_rad: float


# ---------------------------------------------------------------------------
# Field generation
# ---------------------------------------------------------------------------

def generate_cloud_instances(
    field_width: float,
    field_height: float,
    config: CloudFieldConfig | None = None,
) -> list[CloudInstance]:
    """Sample a set of cloud instances (primary + satellites)."""
    cfg = config or CloudFieldConfig()
    rng = np.random.default_rng(cfg.seed)

    if cfg.sampling_method == "poisson":
        centres = _poisson_disk_sample(field_width, field_height, cfg.n_clouds, rng)
    else:
        centres = _jittered_grid_sample(field_width, field_height, cfg.n_clouds, rng)

    clouds: list[CloudInstance] = []

    for cx, cy in centres:
        radius = rng.uniform(cfg.min_radius_mm, cfg.max_radius_mm)
        hr = _sample_height_ratio(rng, cfg.height_ratio, cfg.height_ratio_spread)
        h = radius * hr
        rot = rng.uniform(0, np.pi / 3)  # 60-deg symmetry period
        z_off = rng.normal(0, cfg.z_offset_sigma_mm)

        clouds.append(CloudInstance(
            cx=cx, cy=cy,
            cz=cfg.z_base_mm + z_off,
            radius=radius, height=h,
            rotation_rad=rot,
        ))

        # Satellite domes for cumulus clusters
        if rng.random() < cfg.cluster_probability:
            n_sat = rng.integers(cfg.cluster_count_min, cfg.cluster_count_max + 1)
            for _ in range(n_sat):
                s_scale = rng.uniform(*cfg.cluster_radius_scale)
                s_rad = radius * s_scale
                hr_sat = _sample_height_ratio(rng, cfg.height_ratio, cfg.height_ratio_spread)
                angle = rng.uniform(0, 2 * np.pi)
                dist = radius * cfg.cluster_spread_factor * rng.uniform(0.4, 1.0)
                s_cx = cx + dist * np.cos(angle)
                s_cy = cy + dist * np.sin(angle)
                s_z = cfg.z_base_mm + z_off + rng.normal(0, cfg.z_offset_sigma_mm * 0.5)
                s_rot = rng.uniform(0, np.pi / 3)
                clouds.append(CloudInstance(
                    cx=s_cx, cy=s_cy,
                    cz=s_z,
                    radius=s_rad, height=s_rad * hr_sat,
                    rotation_rad=s_rot,
                ))

    return clouds


def build_cloud_meshes(
    clouds: list[CloudInstance],
    dome_config: DomeConfig | None = None,
    profile: ProfileId = ProfileId.SPHERICAL,
    profile_params: ProfileParams | None = None,
) -> trimesh.Trimesh:
    """Build and concatenate dome meshes for all cloud instances."""
    cfg = dome_config or DomeConfig()
    pp = profile_params
    parts: list[trimesh.Trimesh] = []

    for cl in clouds:
        dome = build_hex_solid(
            cl.radius, cl.height, cl.rotation_rad,
            profile, pp, cfg,
        )
        dome.apply_translation([cl.cx, cl.cy, cl.cz])
        parts.append(dome)

    if not parts:
        return trimesh.Trimesh()

    return trimesh.util.concatenate(parts)
