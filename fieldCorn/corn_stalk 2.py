"""
Single-stalk geometry for the corn field: load from `corn_stalk.stl` beside this file.

`assemble_field` and `assemble_diorama` copy this mesh per placement, rotate about Z,
and translate in XY.
"""

from __future__ import annotations

from pathlib import Path

from stl import mesh

_DIR = Path(__file__).resolve().parent
DEFAULT_STALK_STL = _DIR / "corn_stalk.stl"


def make_stalk_mesh(stl_path: Path | str | None = None) -> mesh.Mesh:
    """Return one stalk as an ``stl.mesh.Mesh`` (callers rotate/translate copies)."""
    path = Path(stl_path) if stl_path is not None else DEFAULT_STALK_STL
    if not path.is_file():
        raise FileNotFoundError(f"Corn stalk STL not found: {path}")
    return mesh.Mesh.from_file(str(path))
