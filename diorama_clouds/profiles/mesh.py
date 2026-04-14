"""Shared hex-ring layout and triangulation for all Z profiles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh

from diorama_clouds.profiles.definitions import ProfileId, ProfileParams, height_factor


def _rotate_xy(x: float, y: float, angle_rad: float) -> tuple[float, float]:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return c * x - s * y, s * x + c * y


def hex_ring_xy(ring_index: int, n_rings: int, radius: float) -> np.ndarray:
    """Return (6*ring_index, 2) XY coords on a hexagonal ring (flat-top)."""
    k = ring_index
    if k == 0:
        return np.empty((0, 2), dtype=np.float64)

    r_hex = radius * k / n_rings
    corners = []
    for c_idx in range(6):
        angle = np.pi / 3 * c_idx + np.pi / 6
        corners.append((r_hex * np.cos(angle), r_hex * np.sin(angle)))

    pts = []
    for c_idx in range(6):
        x0, y0 = corners[c_idx]
        x1, y1 = corners[(c_idx + 1) % 6]
        for j in range(k):
            t = j / k
            pts.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))

    return np.array(pts, dtype=np.float64)


@dataclass
class DomeConfig:
    n_rings: int = 12
    """Number of concentric hex rings (mesh density)."""


def build_hex_solid(
    radius: float,
    height: float,
    rotation_rad: float,
    profile: ProfileId,
    profile_params: ProfileParams | None = None,
    config: DomeConfig | None = None,
) -> trimesh.Trimesh:
    """Watertight hex-footprint solid with Z from ``height_factor``."""
    cfg = config or DomeConfig()
    pp = profile_params or ProfileParams()
    n_rings = cfg.n_rings

    verts: list[list[float]] = []
    verts.append([0.0, 0.0, height])
    apex_id = 0

    ring_start: list[int] = []
    ring_counts: list[int] = []

    for k in range(1, n_rings + 1):
        ring_xy = hex_ring_xy(k, n_rings, radius)
        ring_start.append(len(verts))
        ring_counts.append(len(ring_xy))
        r_frac = k / n_rings
        z = height * height_factor(r_frac, profile, pp)
        for x, y in ring_xy:
            rx, ry = _rotate_xy(x, y, rotation_rad)
            verts.append([rx, ry, z])

    faces: list[list[int]] = []

    r1_start = ring_start[0]
    r1_count = ring_counts[0]
    for i in range(r1_count):
        v0 = r1_start + i
        v1 = r1_start + (i + 1) % r1_count
        faces.append([apex_id, v0, v1])

    for rk_idx in range(len(ring_start) - 1):
        inner_start = ring_start[rk_idx]
        inner_count = ring_counts[rk_idx]
        outer_start = ring_start[rk_idx + 1]
        outer_count = ring_counts[rk_idx + 1]

        k_inner = rk_idx + 1
        k_outer = rk_idx + 2

        for side in range(6):
            i_base = side * k_inner
            o_base = side * k_outer
            i_ptr = 0
            o_ptr = 0
            total_tris = k_inner + k_outer - 1

            for _ in range(total_tris):
                iv = inner_start + (i_base + i_ptr) % inner_count
                iv_next = inner_start + (i_base + i_ptr + 1) % inner_count
                ov = outer_start + (o_base + o_ptr) % outer_count
                ov_next = outer_start + (o_base + o_ptr + 1) % outer_count

                if k_outer * i_ptr <= k_inner * o_ptr and i_ptr < k_inner:
                    faces.append([iv, iv_next, ov])
                    i_ptr += 1
                else:
                    faces.append([ov, iv, ov_next])
                    o_ptr += 1

    base_center_id = len(verts)
    verts.append([0.0, 0.0, 0.0])
    last_start = ring_start[-1]
    last_count = ring_counts[-1]
    for i in range(last_count):
        v0 = last_start + i
        v1 = last_start + (i + 1) % last_count
        faces.append([base_center_id, v1, v0])

    mesh = trimesh.Trimesh(
        vertices=np.array(verts, dtype=np.float64),
        faces=np.array(faces, dtype=np.int64),
        process=True,
    )
    mesh.fix_normals()
    if not mesh.is_watertight:
        mesh.fill_holes()
    return mesh
