"""
Single-stalk prototype mesh: loaded from hand-authored STL (default: corn_stalk.stl).
After load, geometry is uniformly scaled so vertical (Z) extent matches
``STALK_HEIGHT * STALK_SCALE`` (default 2.0 × 1.5 = 3.0 units).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from stl import mesh

_DIR = Path(__file__).resolve().parent
DEFAULT_STALK_STL = _DIR / "corn_stalk.stl"

# Base height along Z before global scale; final height is STALK_HEIGHT * STALK_SCALE.
STALK_HEIGHT = 2.0
STALK_SCALE = 1.5


def _scale_mesh_to_z_height(m: mesh.Mesh, height: float) -> mesh.Mesh:
    """Uniform scale so Z span equals ``height``, then shift so min Z is 0."""
    data = m.data.copy()
    vectors = np.asarray(data["vectors"], dtype=np.float64, order="C")
    z = vectors[:, :, 2]
    z_min = float(z.min())
    z_max = float(z.max())
    span = z_max - z_min
    if span <= 1e-12:
        return m
    s = height / span
    vectors *= s
    vectors[:, :, 2] -= vectors[:, :, 2].min()
    data["vectors"] = vectors.astype(np.float32)
    return mesh.Mesh(data, calculate_normals=True)


def make_stalk_mesh(
    *,
    stl_path: Path | str | None = None,
    stalk_height: float = STALK_HEIGHT,
    scale: float = STALK_SCALE,
) -> mesh.Mesh:
    """
    Return one stalk mesh in numpy-stl form. Callers copy ``.data`` per instance.

    The STL is scaled uniformly so its bounding-box height in Z is
    ``stalk_height * scale``, then lowered so the bottom sits at Z = 0.
    """
    path = Path(stl_path) if stl_path is not None else DEFAULT_STALK_STL
    if not path.is_absolute():
        path = _DIR / path
    if not path.is_file():
        raise FileNotFoundError(
            f"Corn stalk STL not found: {path}\n"
            "Place your designed stalk mesh at that path (or pass stl_path=)."
        )
    raw = mesh.Mesh.from_file(str(path))
    return _scale_mesh_to_z_height(raw, stalk_height * scale)
