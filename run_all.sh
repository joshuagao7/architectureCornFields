#!/usr/bin/env bash
# Run the full generation pipeline with the project venv (has numpy-stl, trimesh, etc.).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PY="${ROOT}/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "Missing ${PY}" >&2
  echo "Create the venv and install deps:" >&2
  echo "  cd \"$ROOT\" && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
  exit 1
fi

"$PY" fieldCorn/generate_points.py
"$PY" fieldCorn/assemble_field.py
"$PY" fieldIrrigation/main.py
"$PY" fieldIrrigation/extrude_walks.py
# Combined field + irrigation + clouds, plus field_corn.stl / field_irrigation.stl / field_clouds.stl
"$PY" fieldDiorama/assemble_diorama.py
# Standalone cloud STL + preview under diorama_clouds/ (same 20×60 defaults as diorama)
"$PY" -m diorama_clouds.main
"$PY" diorama_clouds/batch_export.py
