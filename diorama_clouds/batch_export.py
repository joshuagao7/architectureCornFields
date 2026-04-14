"""Export one STL per Z profile (same cloud field, fair comparison)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Must run before diorama_clouds imports so `python diorama_clouds/batch_export.py` works.
if __package__ is None or __package__ == "":
    _assign_root = Path(__file__).resolve().parent.parent
    if str(_assign_root) not in sys.path:
        sys.path.insert(0, str(_assign_root))

from diorama_clouds.cloud_field import (
    CloudFieldConfig,
    build_cloud_meshes,
    generate_cloud_instances,
)
from diorama_clouds.main import CloudParams
from diorama_clouds.profiles import DomeConfig, ProfileId, ProfileParams


def export_all(
    params: CloudParams | None = None,
    out_dir: Path | None = None,
    with_preview: bool = False,
) -> list[Path]:
    """Generate clouds once, then write ``clouds_<profile>.stl`` for each profile."""
    p = params or CloudParams()
    root = Path(__file__).resolve().parent
    out = out_dir or (root / "stl")
    out.mkdir(parents=True, exist_ok=True)
    prev_dir = out / "previews"
    if with_preview:
        prev_dir.mkdir(parents=True, exist_ok=True)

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
        seed=p.seed,
    )
    dome_cfg = DomeConfig(n_rings=p.dome_n_rings)

    print(
        f"Sampling cloud field once: {p.n_clouds} primaries, seed={p.seed}, "
        f"{p.field_width_mm}x{p.field_height_mm} mm"
    )
    clouds = generate_cloud_instances(p.field_width_mm, p.field_height_mm, field_cfg)
    print(f"  Total instances (incl. satellites): {len(clouds)}")

    written: list[Path] = []
    for prof in ProfileId:
        mesh = build_cloud_meshes(
            clouds, dome_cfg, profile=prof, profile_params=pp,
        )
        path = out / f"clouds_{prof.value}.stl"
        mesh.export(str(path))
        ok = bool(mesh.is_watertight)
        print(f"  [{prof.value}] {len(mesh.vertices)} verts — watertight={ok} -> {path.name}")
        written.append(path)

        if with_preview:
            from diorama_clouds.visualize import plot_cloud_field

            plot_cloud_field(
                clouds,
                p.field_width_mm,
                p.field_height_mm,
                out_path=prev_dir / f"preview_{prof.value}.png",
                title=f"{prof.value} profile",
            )

    print(f"Wrote {len(written)} STL files under {out}")
    return written


def _parse_args() -> tuple[CloudParams, Path, bool]:
    ap = argparse.ArgumentParser(
        description="Export one STL per Z profile (shared cloud layout)",
    )
    ap.add_argument("--out-dir", type=str, default=None, help="Output directory")
    ap.add_argument("--with-preview", action="store_true", help="PNG per profile")
    ap.add_argument("--width", type=float, default=60.0)
    ap.add_argument("--height", type=float, default=60.0)
    ap.add_argument("--n-clouds", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-rings", type=int, default=12)
    ap.add_argument("--profile-p", type=float, default=2.5)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--power-gamma", type=float, default=1.85)
    ns = ap.parse_args()
    base = CloudParams(
        field_width_mm=ns.width,
        field_height_mm=ns.height,
        n_clouds=ns.n_clouds,
        seed=ns.seed,
        dome_n_rings=ns.n_rings,
        superelliptic_p=ns.profile_p,
        step_count=ns.steps,
        power_gamma=ns.power_gamma,
    )
    od = Path(ns.out_dir) if ns.out_dir else None
    return base, od, ns.with_preview


def main() -> None:
    params, out_dir, with_preview = _parse_args()
    export_all(params, out_dir, with_preview)


if __name__ == "__main__":
    main()
