"""
Field Corn: multiple points per 2x2 cell on a 60x60 plane.
Y is uniform within each cell; X is a mixture of uniform and Gaussian
with mixture weight t(y) given by a logistic sigmoid.
"""

from __future__ import annotations

import argparse
import numpy as np

# --- Grid (each sampling cell spans CELL_SIZE × CELL_SIZE in world units) ---
CELL_SIZE = 2.0
N_COLS = 30
N_ROWS = 30
POINTS_PER_CELL = 4

# --- Gaussian for X (centered on each cell) ---
SIGMA = 0.1

# --- Sigmoid transition t(y) = 1 / (1 + exp(-K * (y - Y_MID))) ---
K = 0.35
Y_MID = 15.0

# --- Reproducibility ---
SEED = 42

# --- If True, clamp X to [col, col+1] after sampling ---
CLIP_X_TO_CELL = False


def transition_t(y: np.ndarray) -> np.ndarray:
    """Logistic sigmoid in y: ~0 at bottom, ~1 at top."""
    return 1.0 / (1.0 + np.exp(-K * (y - Y_MID)))


def generate_all_points(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return arrays x, y for all cells × POINTS_PER_CELL samples."""
    n = N_COLS * N_ROWS * POINTS_PER_CELL
    xs = np.empty(n)
    ys = np.empty(n)

    idx = 0
    for row in range(N_ROWS):
        for col in range(N_COLS):
            x0 = col * CELL_SIZE
            x1 = x0 + CELL_SIZE
            y0 = row * CELL_SIZE
            y1 = y0 + CELL_SIZE
            cx = (x0 + x1) * 0.5
            for _ in range(POINTS_PER_CELL):
                y = rng.uniform(y0, y1)
                t = float(transition_t(np.array([y]))[0])
                if rng.random() < t:
                    x = rng.normal(cx, SIGMA)
                else:
                    x = rng.uniform(x0, x1)
                if CLIP_X_TO_CELL:
                    x = np.clip(x, x0, x1)
                xs[idx] = x
                ys[idx] = y
                idx += 1

    return xs, ys


def main() -> None:
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description="Field Corn point generation and plot.")
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open an interactive plot window after saving (default: save PNG only).",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(SEED)
    xs, ys = generate_all_points(rng)

    fig, ax = plt.subplots(figsize=(8, 12))
    n_pts = N_COLS * N_ROWS * POINTS_PER_CELL
    ax.scatter(xs, ys, c="black", s=8, alpha=0.85, edgecolors="none")

    field_w = N_COLS * CELL_SIZE
    field_h = N_ROWS * CELL_SIZE
    ax.set_xlim(0, field_w)
    ax.set_ylim(0, field_h)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(
        f"Field Corn — {n_pts} points ({POINTS_PER_CELL}/{CELL_SIZE:g}×{CELL_SIZE:g} cell; "
        f"sigmoid: K={K}, Y_MID={Y_MID}, σ={SIGMA})"
    )

    # CELL_SIZE × CELL_SIZE sampling cell grid
    ax.set_xticks(np.arange(0, field_w + 1e-9, CELL_SIZE), minor=True)
    ax.set_yticks(np.arange(0, field_h + 1e-9, CELL_SIZE), minor=True)
    ax.grid(True, which="minor", color="gray", linewidth=0.3, alpha=0.5)
    ax.grid(False, which="major")

    plt.tight_layout()
    out = __file__.replace(".py", "_plot.png")
    plt.savefig(out, dpi=150)
    print(f"Saved plot to {out}")
    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
