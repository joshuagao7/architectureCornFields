"""
Field Irrigation — biased self-avoiding random walks on Z^2.

Walk bounds match half the corn field footprint (see ``fieldCorn/generate_points``):
same width/length as the stalk layout, then halved — by default X in [0, W/2],
Y in [0, H/2] in integer lattice coordinates (= world units for extrusion).
Each walk starts in the lower half of that Y range.

During generation, only moves that stay inside the bounds are allowed (zero
probability of stepping outside). Plotting still clips to the same bounds;
with hard walls, paths are usually a single in-bounds segment per walk.

Usage:
    python fieldIrrigation/main.py                   # 4 random panels
    python fieldIrrigation/main.py --seed 42         # reproducible
    python -m fieldIrrigation.main --panels 1        # single panel
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import TypeAlias

import matplotlib.pyplot as plt
import numpy as np

# Corn field geometry (single source of truth with ``fieldCorn/generate_points``)
_IRR = Path(__file__).resolve().parent
_ASSIGN = _IRR.parent
_CORN = _ASSIGN / "fieldCorn"
if str(_CORN) not in sys.path:
    sys.path.insert(0, str(_CORN))

from generate_points import CELL_SIZE, N_COLS, N_ROWS  # noqa: E402

_FIELD_W = float(N_COLS * CELL_SIZE)
_FIELD_H = float(N_ROWS * CELL_SIZE)
# Halved footprint: lower-left quadrant of the corn field (world units == lattice ints).
X_MIN, X_MAX = 0, int(round(_FIELD_W / 2.0))
Y_MIN, Y_MAX = 0, int(round(_FIELD_H / 2.0))
# Starts: lower half of the walk rectangle in Y (same relative idea as before).
_START_Y_HALF = (Y_MAX - Y_MIN) // 2
START_Y_MIN, START_Y_MAX = Y_MIN, Y_MIN + _START_Y_HALF

# ---------------------------------------------------------------------------
# Type aliases (avoid deeply nested generics everywhere)
# ---------------------------------------------------------------------------
Point: TypeAlias = tuple[int, int]
Path2D: TypeAlias = list[Point]          # one contiguous in-bounds segment
Walk: TypeAlias = list[Path2D]           # segments of a single walk
Ensemble: TypeAlias = list[Walk]         # all walks from one run

# ---------------------------------------------------------------------------
# Lattice (walk indices == world XY for ``extrude_walks``)
# ---------------------------------------------------------------------------
DIRECTIONS = ((0, 1), (0, -1), (1, 0), (-1, 0))

# +Y bias: at the lowest y, weight ratio chosen so that with *four* open
# neighbours (weight W for +Y, 1 for each other), P(+Y)=W/(W+3) ≈ 0.98
# ⇒ W = 0.98/0.02 × 3 = 147.
_PLUS_Y_WEIGHT_PEAK = 147.0
# u = (y - Y_MIN) / _Y_BIAS_U_SCALE; sigmoid blends peak → 1 (unbiased) as u grows.
# Midpoint at u=4 → y = Y_MIN + 4×_Y_BIAS_U_SCALE; k=0.8 gives a gradual S-curve.
_Y_BIAS_U_SCALE = 5.0
_SIGMOID_K = 0.8
_SIGMOID_MID_U = 4.0


def _in_bounds(x: int, y: int) -> bool:
    """Closed lattice rectangle for walks and for plotting."""
    return X_MIN <= x <= X_MAX and Y_MIN <= y <= Y_MAX


# ---------------------------------------------------------------------------
# Walk generation
# ---------------------------------------------------------------------------

def _sigmoid(x: float) -> float:
    """Numerically stable logistic σ(x) = 1/(1+e^{-x})."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _plus_y_weight(y: int) -> float:
    """
    Relative weight for +Y vs other directions. Near Y_MIN it is ~147 so
    P(+Y)≈98% when four moves are available; it relaxes sigmoidally toward 1
    (uniform) as y increases.
    """
    u = (y - Y_MIN) / _Y_BIAS_U_SCALE
    t = _sigmoid(_SIGMOID_K * (_SIGMOID_MID_U - u))
    return 1.0 + (_PLUS_Y_WEIGHT_PEAK - 1.0) * t


def _generate_walk(rng: np.random.Generator, start: Point, max_steps: int) -> Path2D:
    """Biased self-avoiding walk confined to the rectangle [X_MIN,X_MAX]×[Y_MIN,Y_MAX]."""
    x, y = start
    path: Path2D = [(x, y)]
    visited: set[Point] = {(x, y)}

    for _ in range(max_steps):
        neighbours: list[tuple[Point, float]] = []
        for dx, dy in DIRECTIONS:
            nx, ny = x + dx, y + dy
            if (nx, ny) in visited:
                continue
            if not _in_bounds(nx, ny):
                continue
            w = _plus_y_weight(y) if (dx, dy) == (0, 1) else 1.0
            neighbours.append(((nx, ny), w))

        if not neighbours:
            break

        total = sum(w for _, w in neighbours)
        r = rng.random() * total
        cumulative = 0.0
        chosen = neighbours[-1][0]
        for pt, w in neighbours:
            cumulative += w
            if r <= cumulative:
                chosen = pt
                break

        x, y = chosen
        path.append((x, y))
        visited.add((x, y))

    return path


# ---------------------------------------------------------------------------
# Boundary trimming (paths are already confined; this still splits if needed)
# ---------------------------------------------------------------------------

def _in_bounds_segments(path: Path2D) -> Walk:
    """Split a full walk into maximal contiguous in-bounds runs."""
    segments: Walk = []
    current: Path2D = []
    for x, y in path:
        if _in_bounds(x, y):
            current.append((x, y))
        elif current:
            segments.append(current)
            current = []
    if current:
        segments.append(current)
    return segments


# ---------------------------------------------------------------------------
# Collect an ensemble of walks
# ---------------------------------------------------------------------------

def _sample_start(rng: np.random.Generator) -> Point:
    return (
        int(rng.integers(X_MIN, X_MAX + 1)),
        int(rng.integers(START_Y_MIN, START_Y_MAX + 1)),
    )


def collect_walks(
    rng: np.random.Generator,
    n_walks: int,
    max_steps: int,
    max_attempts: int = 500_000,
) -> Ensemble:
    """Keep generating walks until n_walks complete the full max_steps without getting stuck."""
    kept: Ensemble = []
    attempts = 0
    while len(kept) < n_walks and attempts < max_attempts:
        attempts += 1
        path = _generate_walk(rng, _sample_start(rng), max_steps)
        if len(path) - 1 < max_steps:
            continue
        kept.append(_in_bounds_segments(path))
    if len(kept) < n_walks:
        print(
            f"Warning: only {len(kept)}/{n_walks} full-length walks found "
            f"in {max_attempts} attempts. Try fewer steps or a larger grid.",
        )
    return kept


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _draw_ensemble(ax: plt.Axes, walks: Ensemble, *, title: str | None = None) -> None:
    """Render one ensemble (grid + coloured polylines) on an Axes."""
    ax.set_xticks(range(X_MIN, X_MAX + 1))
    ax.set_yticks(range(Y_MIN, Y_MAX + 1))
    ax.tick_params(labelsize=6)
    ax.grid(color="#e0e0e0", linewidth=0.5, zorder=0)
    ax.set_xlim(X_MIN - 0.5, X_MAX + 0.5)
    ax.set_ylim(Y_MIN - 0.5, Y_MAX + 0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    if title is not None:
        ax.set_title(title)

    cmap = plt.get_cmap("tab20")
    for i, walk_segs in enumerate(walks):
        colour = cmap(i % 20)
        for seg in walk_segs:
            # Skip single-vertex segments: nothing to draw as a polyline (no stray dots).
            if len(seg) < 2:
                continue
            xs, ys = zip(*seg)
            ax.plot(xs, ys, "-", color=colour, linewidth=1.4, alpha=0.9, zorder=2)


def _plot_panels(
    runs: list[Ensemble],
    out_path: Path,
    *,
    suptitle: str | None = None,
) -> None:
    n = len(runs)
    ncols = min(n, 2)
    nrows = -(-n // ncols)   # ceiling division
    fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 8 * nrows), squeeze=False)

    for k, ax in enumerate(axes.ravel()):
        if k < n:
            _draw_ensemble(ax, runs[k], title=f"Run {k + 1}")
        else:
            ax.set_visible(False)

    if suptitle:
        fig.suptitle(suptitle, fontsize=11, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def _make_rngs(seed: int | None, n: int) -> list[np.random.Generator]:
    """Create *n* independent RNGs (seed=None → OS entropy)."""
    return [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(n)]


def run(
    *,
    seed: int | None = None,
    n_walks: int = 20,
    max_steps: int = 150,
    n_panels: int = 4,
    out_png: str | Path = "field_irrigation_walks.png",
) -> Path:
    rngs = _make_rngs(seed, n_panels)
    runs = [collect_walks(rng, n_walks, max_steps) for rng in rngs]

    out = Path(out_png)
    if not out.is_absolute():
        out = Path(__file__).resolve().parent / out

    seed_label = "random" if seed is None else f"seed={seed}"
    _plot_panels(
        runs,
        out,
        suptitle=f"Biased SAWs ({n_walks} walks × {n_panels} runs, {max_steps} steps, {seed_label})",
    )
    print(f"Wrote plot: {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Field Irrigation — biased SAWs")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--n-walks", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--panels", type=int, default=4)
    ap.add_argument("--out", default="field_irrigation_walks.png")
    ns = ap.parse_args()
    run(
        seed=ns.seed,
        n_walks=ns.n_walks,
        max_steps=ns.max_steps,
        n_panels=ns.panels,
        out_png=ns.out,
    )


if __name__ == "__main__":
    main()
