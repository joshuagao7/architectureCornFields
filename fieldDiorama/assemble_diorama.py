"""
Combine the corn field mesh (fieldCorn), irrigation walks mesh (fieldIrrigation),
and clouds (diorama_clouds) into one STL for a diorama. All use compatible world
coordinates on the XY plane (corn field footprint 60×60).

Also writes each component to its own STL under ``fieldDiorama/``.

Run from assignment root:
    python fieldDiorama/assemble_diorama.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from stl import mesh

# Sibling packages: fieldCorn / fieldIrrigation / diorama_clouds (assignment root on path)
_DIORAMA = Path(__file__).resolve().parent
_ASSIGNMENT = _DIORAMA.parent
for _p in (_ASSIGNMENT / "fieldCorn", _ASSIGNMENT / "fieldIrrigation", _ASSIGNMENT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from assemble_field import ROTATION_SEED  # noqa: E402
from corn_stalk import make_stalk_mesh  # noqa: E402
from diorama_clouds.main import CloudParams, build_cloud_trimesh  # noqa: E402
from extrude_walks import (  # noqa: E402
    DEFAULT_MAX_STEPS,
    DEFAULT_N_WALKS,
    DEFAULT_WIDTH,
    Z_MAX,
    Z_MIN,
    build_combined_mesh,
)
from generate_points import generate_all_points  # noqa: E402
from main import collect_walks  # noqa: E402


def default_diorama_stl_path() -> Path:
    return _DIORAMA / "field_diorama.stl"


def trimesh_to_numpystl(tm) -> mesh.Mesh:
    """Convert a ``trimesh.Trimesh`` to ``numpy-stl`` mesh (vectorized)."""
    verts = np.asarray(tm.vertices, dtype=np.float64)
    faces = np.asarray(tm.faces, dtype=np.int64)
    if faces.size == 0:
        return mesh.Mesh(np.zeros(0, dtype=mesh.Mesh.dtype), calculate_normals=True)
    tri_verts = verts[faces]
    data = np.zeros(len(faces), dtype=mesh.Mesh.dtype)
    data["vectors"] = tri_verts.astype(np.float32)
    return mesh.Mesh(data, calculate_normals=True)


def build_corn_field_mesh(*, corn_seed: int, rotation_seed: int = ROTATION_SEED) -> mesh.Mesh:
    """Same logic as fieldCorn.assemble_field.assemble_field, without writing a file."""
    rng_pts = np.random.default_rng(corn_seed)
    xs, ys = generate_all_points(rng_pts)

    rng_rot = np.random.default_rng(rotation_seed)
    base = make_stalk_mesh()

    parts: list[np.ndarray] = []
    for x, y in zip(xs, ys, strict=True):
        m = mesh.Mesh(base.data.copy())
        angle = float(rng_rot.uniform(0.0, 2.0 * np.pi))
        m.rotate([0.0, 0.0, 1.0], angle, [0.0, 0.0, 0.0])
        m.translate([float(x), float(y), 0.0])
        parts.append(m.data)

    return mesh.Mesh(np.concatenate(parts), calculate_normals=True)


def merge_meshes(*parts: mesh.Mesh) -> mesh.Mesh:
    combined = np.concatenate([p.data for p in parts])
    return mesh.Mesh(combined, calculate_normals=True)


def _resolve_under_diorama(path: Path | str | None, default_name: str) -> Path:
    if path is None:
        return _DIORAMA / default_name
    p = Path(path)
    return p if p.is_absolute() else _DIORAMA / p.name


def assemble_diorama(
    *,
    corn_seed: int = 42,
    rotation_seed: int = ROTATION_SEED,
    irrigation_seed: int | None = 42,
    n_walks: int = DEFAULT_N_WALKS,
    max_steps: int = DEFAULT_MAX_STEPS,
    width: float = DEFAULT_WIDTH,
    z_min: float = Z_MIN,
    z_max: float = Z_MAX,
    cloud_params: CloudParams | None = None,
    out_path: Path | str | None = None,
    corn_out: Path | str | None = None,
    irrigation_out: Path | str | None = None,
    clouds_out: Path | str | None = None,
) -> Path:
    """Build corn, irrigation, and clouds; save each component and one combined STL."""
    out = Path(out_path) if out_path is not None else default_diorama_stl_path()
    if not out.is_absolute():
        out = _DIORAMA / out

    p_corn = _resolve_under_diorama(corn_out, "field_corn.stl")
    p_irr = _resolve_under_diorama(irrigation_out, "field_irrigation.stl")
    p_clouds = _resolve_under_diorama(clouds_out, "field_clouds.stl")

    corn = build_corn_field_mesh(corn_seed=corn_seed, rotation_seed=rotation_seed)
    corn.save(str(p_corn))

    rng_irr = np.random.default_rng(irrigation_seed)
    ensemble = collect_walks(rng_irr, n_walks, max_steps)
    half_w = 0.5 * width
    irrigation = build_combined_mesh(
        ensemble,
        rng_irr,
        half_w=half_w,
        z_min=z_min,
        z_max=z_max,
    )
    # Irrigation walks live in [0,30]×[0,30]; scale 2× in XY to match the corn field [0,60]×[0,60].
    irrigation.vectors[:, :, 0] *= 2.0
    irrigation.vectors[:, :, 1] *= 2.0
    irrigation.save(str(p_irr))

    cp = cloud_params or CloudParams()
    cloud_tm, _ = build_cloud_trimesh(cp)
    clouds_np = trimesh_to_numpystl(cloud_tm)
    clouds_np.save(str(p_clouds))

    combined = merge_meshes(corn, irrigation, clouds_np)
    combined.save(str(out))

    n_corn_tris = len(corn.data)
    n_irr_tris = len(irrigation.data)
    n_cloud_tris = len(clouds_np.data)
    print(
        f"Wrote diorama STL: {out}\n"
        f"  corn: {n_corn_tris} facets -> {p_corn}\n"
        f"  irrigation: {n_irr_tris} facets -> {p_irr}\n"
        f"  clouds: {n_cloud_tris} facets -> {p_clouds}\n"
        f"  total facets: {len(combined.data)}",
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Merge corn field, irrigation walks, and clouds into one STL; also export each part.",
    )
    ap.add_argument("--corn-seed", type=int, default=42, help="RNG seed for corn point layout (default: 42).")
    ap.add_argument(
        "--rotation-seed",
        type=int,
        default=ROTATION_SEED,
        help=f"RNG seed for per-stalk Z rotation (default: {ROTATION_SEED}, same as fieldCorn).",
    )
    ap.add_argument(
        "--irrigation-seed",
        type=int,
        default=42,
        help="RNG seed for irrigation walks and prism heights (default: 42).",
    )
    ap.add_argument("--n-walks", type=int, default=DEFAULT_N_WALKS)
    ap.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    ap.add_argument("--width", type=float, default=DEFAULT_WIDTH)
    ap.add_argument("--z-min", type=float, default=Z_MIN)
    ap.add_argument("--z-max", type=float, default=Z_MAX)
    ap.add_argument("--out", type=str, default=None, help="Combined output path (default: fieldDiorama/field_diorama.stl).")
    ap.add_argument("--out-corn", type=str, default=None, help="Corn-only STL (default: fieldDiorama/field_corn.stl).")
    ap.add_argument("--out-irrigation", type=str, default=None, help="Irrigation-only STL (default: fieldDiorama/field_irrigation.stl).")
    ap.add_argument("--out-clouds", type=str, default=None, help="Clouds-only STL (default: fieldDiorama/field_clouds.stl).")
    ap.add_argument("--cloud-seed", type=int, default=42, help="RNG seed for cloud placement (default: 42).")
    ap.add_argument("--n-clouds", type=int, default=None, help="Primary cloud count (default: CloudParams default).")
    ap.add_argument("--cloud-z-base", type=float, default=None, help="Cloud layer base Z (default: CloudParams).")
    ns = ap.parse_args()

    cloud_params = CloudParams(seed=ns.cloud_seed)
    if ns.n_clouds is not None:
        cloud_params.n_clouds = ns.n_clouds
    if ns.cloud_z_base is not None:
        cloud_params.z_base_mm = ns.cloud_z_base

    assemble_diorama(
        corn_seed=ns.corn_seed,
        rotation_seed=ns.rotation_seed,
        irrigation_seed=ns.irrigation_seed,
        n_walks=ns.n_walks,
        max_steps=ns.max_steps,
        width=ns.width,
        z_min=ns.z_min,
        z_max=ns.z_max,
        cloud_params=cloud_params,
        out_path=ns.out,
        corn_out=ns.out_corn,
        irrigation_out=ns.out_irrigation,
        clouds_out=ns.out_clouds,
    )


if __name__ == "__main__":
    main()
