"""
Place one abstract corn stalk at each (x, y) from `generate_points`, with random
Z rotation per stalk, and export a single combined STL.

Tunable parameters live at the top of this file; stalk geometry from `corn_stalk.stl`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from stl import mesh

# Ensure sibling imports work when run from repo root or from fieldCorn/
_FIELD_CORN = Path(__file__).resolve().parent
if str(_FIELD_CORN) not in sys.path:
    sys.path.insert(0, str(_FIELD_CORN))

from corn_stalk import make_stalk_mesh  # noqa: E402
from generate_points import SEED, generate_all_points  # noqa: E402

# ---------------------------------------------------------------------------
# Tunable placement (edit these)
# ---------------------------------------------------------------------------

# RNG seed for yaw rotations only (field layout uses `generate_points.SEED`).
ROTATION_SEED = 1001

# Taper zone (y > TAPER_Y_START): linear rejection so density → 0 by TAPER_Y_END.
# No rejection at y = TAPER_Y_START (boundary uses y <= TAPER_Y_START for full density).
TAPER_Y_START = 40.0
TAPER_Y_END = 60.0


def default_field_stl_path() -> Path:
    return _FIELD_CORN / "corn_field.stl"


def assemble_field(
    *,
    rotation_seed: int = ROTATION_SEED,
    out_path: Path | str | None = None,
) -> Path:
    """
    Generate the same point cloud as the 2D plot, instantiate stalks with
    random Z rotations, merge meshes, write STL.
    """
    out = Path(out_path) if out_path is not None else default_field_stl_path()
    if not out.is_absolute():
        out = _FIELD_CORN / out

    rng_pts = np.random.default_rng(SEED)
    xs, ys = generate_all_points(rng_pts)

    rng_taper = np.random.default_rng(rotation_seed + 1)
    keep = np.ones(len(xs), dtype=bool)
    in_taper = ys > TAPER_Y_START
    rejection_prob = np.clip(
        (ys[in_taper] - TAPER_Y_START) / (TAPER_Y_END - TAPER_Y_START),
        0.0,
        1.0,
    )
    keep[in_taper] = rng_taper.random(in_taper.sum()) >= rejection_prob
    xs, ys = xs[keep], ys[keep]

    rng_rot = np.random.default_rng(rotation_seed)
    base = make_stalk_mesh()

    parts: list[np.ndarray] = []
    for x, y in zip(xs, ys, strict=True):
        m = mesh.Mesh(base.data.copy())
        angle = float(rng_rot.uniform(0.0, 2.0 * np.pi))
        m.rotate([0.0, 0.0, 1.0], angle, [0.0, 0.0, 0.0])
        m.translate([float(x), float(y), 0.0])
        parts.append(m.data)

    combined = mesh.Mesh(np.concatenate(parts), calculate_normals=True)
    combined.save(str(out))
    print(f"Wrote field STL ({len(xs)} stalks): {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Assemble corn field STL from sampled points.")
    ap.add_argument(
        "--rotation-seed",
        type=int,
        default=ROTATION_SEED,
        help=f"RNG seed for per-stalk Z rotation (default: {ROTATION_SEED}).",
    )
    ap.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output path for corn_field.stl (default: fieldCorn/corn_field.stl).",
    )
    ns = ap.parse_args()
    assemble_field(rotation_seed=ns.rotation_seed, out_path=ns.out)


if __name__ == "__main__":
    main()
