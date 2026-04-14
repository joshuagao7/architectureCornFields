"""Preview renderings for the cloud field."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from diorama_clouds.cloud_field import CloudInstance


def plot_cloud_field(
    clouds: list[CloudInstance],
    field_width: float,
    field_height: float,
    out_path: str | Path | None = None,
    title: str = "Hex-dome cloud field",
) -> None:
    """Top-down and side-elevation plots of the cloud field."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # --- Top-down (XY) view ---
    ax_top: plt.Axes = axes[0]
    ax_top.set_xlim(-2, field_width + 2)
    ax_top.set_ylim(-2, field_height + 2)
    ax_top.set_aspect("equal")
    ax_top.set_title(f"{title} — top (XY)")
    ax_top.set_xlabel("X (mm)")
    ax_top.set_ylabel("Y (mm)")

    # Field boundary
    ax_top.plot(
        [0, field_width, field_width, 0, 0],
        [0, 0, field_height, field_height, 0],
        "k--", linewidth=0.8, alpha=0.4,
    )

    for cl in clouds:
        hex_xy = _hex_outline(cl.cx, cl.cy, cl.radius, cl.rotation_rad)
        ax_top.fill(hex_xy[:, 0], hex_xy[:, 1], alpha=0.25, color="steelblue")
        ax_top.plot(hex_xy[:, 0], hex_xy[:, 1], color="steelblue", linewidth=0.7)
        ax_top.plot(cl.cx, cl.cy, "k.", markersize=2)

    # --- Side (XZ) elevation ---
    ax_side: plt.Axes = axes[1]
    ax_side.set_xlim(-2, field_width + 2)
    z_vals = [cl.cz + cl.height for cl in clouds] if clouds else [30]
    ax_side.set_ylim(0, max(z_vals) * 1.3)
    ax_side.set_aspect("equal")
    ax_side.set_title(f"{title} — side (XZ)")
    ax_side.set_xlabel("X (mm)")
    ax_side.set_ylabel("Z (mm)")

    for cl in clouds:
        xs = np.linspace(cl.cx - cl.radius, cl.cx + cl.radius, 80)
        zs = cl.cz + cl.height * np.sqrt(np.maximum(0, 1 - ((xs - cl.cx) / cl.radius) ** 2))
        ax_side.fill_between(xs, cl.cz, zs, alpha=0.25, color="steelblue")
        ax_side.plot(xs, zs, color="steelblue", linewidth=0.7)

    fig.tight_layout()

    if out_path is not None:
        fig.savefig(str(out_path), dpi=200)
        plt.close(fig)
    else:
        plt.show()


def _hex_outline(cx: float, cy: float, radius: float, rotation: float) -> np.ndarray:
    """Return (7, 2) XY vertices for a closed hexagon outline."""
    angles = np.linspace(0, 2 * np.pi, 7) + rotation + np.pi / 6
    xs = cx + radius * np.cos(angles)
    ys = cy + radius * np.sin(angles)
    return np.column_stack([xs, ys])
