"""
Extrude biased irrigation random walks into 3D: each *straight run* of the
polyline becomes one thin prism (width in XY, extruded along +Z). Consecutive
collinear steps are merged so there are no end-cap “ticks” at every lattice
point along a straight segment. One random height per walk in [z_min, z_max].

Run from assignment root:
    python fieldIrrigation/extrude_walks.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from stl import mesh

# Sibling import when run as script
_DIR = Path(__file__).resolve().parent
if str(_DIR) not in sys.path:
    sys.path.insert(0, str(_DIR))

from main import collect_walks  # noqa: E402


# Defaults (match main.py)
DEFAULT_N_WALKS = 20
DEFAULT_MAX_STEPS = 150
DEFAULT_WIDTH = 0.1
Z_MIN = 1.0
Z_MAX = 3.0


def _box_triangles(
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    zmin: float,
    zmax: float,
) -> np.ndarray:
    """12 triangles (shape 12, 3, 3) for an axis-aligned box."""
    # 8 corners
    v000 = np.array([xmin, ymin, zmin], dtype=np.float64)
    v100 = np.array([xmax, ymin, zmin], dtype=np.float64)
    v110 = np.array([xmax, ymax, zmin], dtype=np.float64)
    v010 = np.array([xmin, ymax, zmin], dtype=np.float64)
    v001 = np.array([xmin, ymin, zmax], dtype=np.float64)
    v101 = np.array([xmax, ymin, zmax], dtype=np.float64)
    v111 = np.array([xmax, ymax, zmax], dtype=np.float64)
    v011 = np.array([xmin, ymax, zmax], dtype=np.float64)

    tris = [
        # zmin (-Z)
        (v000, v100, v110),
        (v000, v110, v010),
        # zmax (+Z)
        (v001, v011, v111),
        (v001, v111, v101),
        # xmin (-X)
        (v000, v001, v011),
        (v000, v011, v010),
        # xmax (+X)
        (v100, v110, v111),
        (v100, v111, v101),
        # ymin (-Y)
        (v000, v100, v101),
        (v000, v101, v001),
        # ymax (+Y)
        (v010, v011, v111),
        (v010, v111, v110),
    ]
    return np.stack([np.stack(t, axis=0) for t in tris], axis=0)


def _maximal_straight_runs(path: list[tuple[int, int]]) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Merge consecutive unit steps with the same direction into one span (start, end)."""
    if len(path) < 2:
        return []
    runs: list[tuple[tuple[int, int], tuple[int, int]]] = []
    a = 0
    while a < len(path) - 1:
        b = a + 1
        dx = path[b][0] - path[a][0]
        dy = path[b][1] - path[a][1]
        while b + 1 < len(path):
            e0 = path[b + 1][0] - path[b][0]
            e1 = path[b + 1][1] - path[b][1]
            if (e0, e1) != (dx, dy):
                break
            b += 1
        runs.append((path[a], path[b]))
        a = b
    return runs


def _segment_to_box(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    half_w: float,
    z_top: float,
) -> np.ndarray:
    """One axis-aligned straight run -> 12 triangles (z from 0 to z_top)."""
    dx, dy = x1 - x0, y1 - y0
    if abs(dx) >= abs(dy):
        # Horizontal in X (or degenerate): thickness in Y
        xmin, xmax = min(x0, x1), max(x0, x1)
        yc = 0.5 * (y0 + y1)
        ymin, ymax = yc - half_w, yc + half_w
    else:
        # Vertical in Y: thickness in X
        xc = 0.5 * (x0 + x1)
        xmin, xmax = xc - half_w, xc + half_w
        ymin, ymax = min(y0, y1), max(y0, y1)
    return _box_triangles(xmin, xmax, ymin, ymax, 0.0, z_top)


def extrude_walk_edges(
    walk_segments: list[list[tuple[int, int]]],
    half_w: float,
    z_top: float,
) -> list[np.ndarray]:
    """Return list of (12,3,3) triangle arrays, one prism per maximal straight run."""
    blocks: list[np.ndarray] = []
    for seg in walk_segments:
        for (p0, p1) in _maximal_straight_runs(seg):
            x0, y0 = p0
            x1, y1 = p1
            blocks.append(_segment_to_box(float(x0), float(y0), float(x1), float(y1), half_w, z_top))
    return blocks


def build_combined_mesh(
    ensemble: list,
    rng: np.random.Generator,
    *,
    half_w: float,
    z_min: float,
    z_max: float,
) -> mesh.Mesh:
    """One random Z height per walk; merge all triangles."""
    all_tris: list[np.ndarray] = []
    for walk in ensemble:
        z_top = float(rng.uniform(z_min, z_max))
        for block in extrude_walk_edges(walk, half_w, z_top):
            all_tris.append(block)
    if not all_tris:
        raise ValueError("No geometry to export (empty walks?)")
    stacked = np.concatenate(all_tris, axis=0)
    data = np.zeros(len(stacked), dtype=mesh.Mesh.dtype)
    data["vectors"] = stacked
    return mesh.Mesh(data, calculate_normals=True)


def run(
    *,
    seed: int | None = None,
    n_walks: int = DEFAULT_N_WALKS,
    max_steps: int = DEFAULT_MAX_STEPS,
    width: float = DEFAULT_WIDTH,
    z_min: float = Z_MIN,
    z_max: float = Z_MAX,
    out_stl: str | Path = "irrigation_walks.stl",
) -> Path:
    rng = np.random.default_rng(seed)
    ensemble = collect_walks(rng, n_walks, max_steps)
    half_w = 0.5 * width
    m = build_combined_mesh(ensemble, rng, half_w=half_w, z_min=z_min, z_max=z_max)

    out = Path(out_stl)
    if not out.is_absolute():
        out = _DIR / out
    m.save(str(out))
    print(f"Wrote STL ({n_walks} walks): {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Extrude irrigation walks to STL")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--n-walks", type=int, default=DEFAULT_N_WALKS)
    ap.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    ap.add_argument("--width", type=float, default=DEFAULT_WIDTH)
    ap.add_argument("--z-min", type=float, default=Z_MIN)
    ap.add_argument("--z-max", type=float, default=Z_MAX)
    ap.add_argument("--out", type=str, default="irrigation_walks.stl")
    ns = ap.parse_args()
    run(
        seed=ns.seed,
        n_walks=ns.n_walks,
        max_steps=ns.max_steps,
        width=ns.width,
        z_min=ns.z_min,
        z_max=ns.z_max,
        out_stl=ns.out,
    )


if __name__ == "__main__":
    main()
