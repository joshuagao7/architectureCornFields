"""
Hexagonal Geodesic Cloud Generator — entry point.

Run from repo root (parent of ``diorama_clouds/``):

    python -m diorama_clouds.main

Or with CLI options:

    python -m diorama_clouds.main --n-clouds 12 --seed 7 --out clouds.stl
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

from diorama_clouds.cloud_field import (
    CloudFieldConfig,
    CloudInstance,
    build_cloud_meshes,
    generate_cloud_instances,
)
from diorama_clouds.profiles import DomeConfig, ProfileId, ProfileParams


@dataclass
class CloudParams:
    """Top-level parameters for the cloud generator.

    Defaults match the corn field footprint in ``fieldCorn/generate_points``:
    60×60 world units (same XY as the diorama assembly).
    """

    field_width_mm: float = 60.0
    field_height_mm: float = 60.0

    n_clouds: int = 24
    min_radius_mm: float = 1.5
    max_radius_mm: float = 12.0
    height_ratio: float = 0.55
    height_ratio_spread: float = 0.42
    """Per-cloud height variation around ``height_ratio`` (multiplicative)."""
    z_base_mm: float = 5.0
    z_offset_sigma_mm: float = 0.5

    cluster_probability: float = 0.4
    cluster_count_min: int = 2
    cluster_count_max: int = 4

    sampling_method: str = "poisson"
    dome_n_rings: int = 12
    profile: ProfileId = ProfileId.SPHERICAL
    superelliptic_p: float = 2.5
    step_count: int = 8
    power_gamma: float = 1.85
    seed: int = 42

    out_stl: str = "clouds_output.stl"
    out_preview_png: str = "clouds_preview.png"
    save_preview: bool = True
    show_3d: bool = False

    flip_z: bool = True
    """Mirror domes so they hang downward (flat top, bulge below z_base)."""

    merge_terrain_stl: str | None = None
    """Optional path to existing terrain STL to combine with clouds."""


def build_cloud_trimesh(
    params: CloudParams,
) -> tuple[trimesh.Trimesh, list[CloudInstance]]:
    """Build cloud mesh only (no file I/O). Used by ``run`` and diorama assembly.

    Returns the mesh and the sampled cloud instances (for previews / stats).
    """
    p = params
    pp = ProfileParams(
        superelliptic_p=p.superelliptic_p,
        step_count=p.step_count,
        power_gamma=p.power_gamma,
    )
    field_cfg = CloudFieldConfig(
        n_clouds=p.n_clouds,
        min_radius_mm=p.min_radius_mm,
        max_radius_mm=p.max_radius_mm,
        height_ratio=p.height_ratio,
        height_ratio_spread=p.height_ratio_spread,
        z_base_mm=p.z_base_mm,
        z_offset_sigma_mm=p.z_offset_sigma_mm,
        cluster_probability=p.cluster_probability,
        cluster_count_min=p.cluster_count_min,
        cluster_count_max=p.cluster_count_max,
        sampling_method=p.sampling_method,
        dome_n_rings=p.dome_n_rings,
        profile=p.profile,
        profile_params=pp,
        seed=p.seed,
    )
    dome_cfg = DomeConfig(n_rings=p.dome_n_rings)

    clouds = generate_cloud_instances(p.field_width_mm, p.field_height_mm, field_cfg)
    cloud_mesh = build_cloud_meshes(
        clouds, dome_cfg, profile=p.profile, profile_params=pp,
    )

    if p.flip_z:
        verts = cloud_mesh.vertices.copy()
        verts[:, 2] = 2.0 * p.z_base_mm - verts[:, 2]
        flipped_faces = np.fliplr(cloud_mesh.faces)
        cloud_mesh = trimesh.Trimesh(vertices=verts, faces=flipped_faces, process=False)

    if p.merge_terrain_stl:
        terrain_path = Path(p.merge_terrain_stl)
        if terrain_path.exists():
            terrain = trimesh.load(str(terrain_path))
            cloud_mesh = trimesh.util.concatenate([terrain, cloud_mesh])

    return cloud_mesh, clouds


def run(params: CloudParams | None = None) -> Path:
    p = params or CloudParams()
    root = Path(__file__).resolve().parent

    print(f"Generating {p.n_clouds} primary clouds over "
          f"{p.field_width_mm}x{p.field_height_mm} mm field …")
    print(f"  Profile: {p.profile.value}")

    cloud_mesh, clouds = build_cloud_trimesh(p)
    if p.merge_terrain_stl and Path(p.merge_terrain_stl).exists():
        print(f"  Merged with terrain: {Path(p.merge_terrain_stl).name}")

    print(f"  Total dome instances (primary + satellites): {len(clouds)}")
    print(f"  Cloud mesh: {len(cloud_mesh.vertices)} verts, "
          f"{len(cloud_mesh.faces)} faces")

    out_stl = root / p.out_stl
    cloud_mesh.export(str(out_stl))
    print(f"Wrote STL: {out_stl}")

    if p.save_preview:
        from diorama_clouds.visualize import plot_cloud_field

        png_path = root / p.out_preview_png
        plot_cloud_field(
            clouds,
            p.field_width_mm,
            p.field_height_mm,
            out_path=png_path,
        )
        print(f"Wrote preview: {png_path}")

    if p.show_3d:
        try:
            import pyvista as pv

            pv_mesh = pv.wrap(cloud_mesh)
            plotter = pv.Plotter()
            plotter.add_mesh(pv_mesh, color="white", opacity=0.9)
            plotter.show()
        except ImportError:
            print("pyvista not available — skipping 3-D preview")

    return out_stl


def _parse_args() -> CloudParams:
    ap = argparse.ArgumentParser(description="Generate hexagonal geodesic cloud STL")
    ap.add_argument("--width", type=float, default=60.0, help="Field width (mm)")
    ap.add_argument("--height", type=float, default=60.0, help="Field depth (mm)")
    ap.add_argument("--n-clouds", type=int, default=24)
    ap.add_argument("--min-radius", type=float, default=1.5)
    ap.add_argument("--max-radius", type=float, default=12.0)
    ap.add_argument("--height-ratio", type=float, default=0.55)
    ap.add_argument(
        "--height-spread",
        type=float,
        default=0.42,
        help="Multiplicative spread for per-cloud height (0=flat, ~0.5=wide variation)",
    )
    ap.add_argument("--z-base", type=float, default=5.0)
    ap.add_argument("--cluster-prob", type=float, default=0.4)
    ap.add_argument("--sampling", choices=["poisson", "grid"], default="poisson")
    ap.add_argument("--n-rings", type=int, default=12)
    ap.add_argument(
        "--profile",
        type=str,
        default="spherical",
        choices=[x.value for x in ProfileId],
        help="Z extrusion profile",
    )
    ap.add_argument("--profile-p", type=float, default=2.5,
                    help="Superelliptic exponent p")
    ap.add_argument("--steps", type=int, default=8,
                    help="Terrace count for stepped profile")
    ap.add_argument("--power-gamma", type=float, default=1.85,
                    help="Exponent for power profile")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="clouds_output.stl")
    ap.add_argument("--merge-terrain", type=str, default=None,
                    help="Path to terrain STL to combine with clouds")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--show-3d", action="store_true")
    ns = ap.parse_args()
    return CloudParams(
        field_width_mm=ns.width,
        field_height_mm=ns.height,
        n_clouds=ns.n_clouds,
        min_radius_mm=ns.min_radius,
        max_radius_mm=ns.max_radius,
        height_ratio=ns.height_ratio,
        height_ratio_spread=ns.height_spread,
        z_base_mm=ns.z_base,
        cluster_probability=ns.cluster_prob,
        sampling_method=ns.sampling,
        dome_n_rings=ns.n_rings,
        profile=ProfileId(ns.profile),
        superelliptic_p=ns.profile_p,
        step_count=ns.steps,
        power_gamma=ns.power_gamma,
        seed=ns.seed,
        out_stl=ns.out,
        save_preview=not ns.no_preview,
        show_3d=ns.show_3d,
        merge_terrain_stl=ns.merge_terrain,
    )


def main() -> None:
    if __package__ is None or __package__ == "":
        parent = Path(__file__).resolve().parent.parent
        if str(parent) not in sys.path:
            sys.path.insert(0, str(parent))
    params = _parse_args() if len(sys.argv) > 1 else CloudParams()
    run(params)


if __name__ == "__main__":
    main()
