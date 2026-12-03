#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ -n "${ISAAC_PYTHON:-}" ]]; then
    PYTHON_LAUNCHER="$ISAAC_PYTHON"
elif [[ -x /isaac-sim/python.sh ]]; then
    PYTHON_LAUNCHER=/isaac-sim/python.sh
elif command -v isaac >/dev/null 2>&1; then
    PYTHON_LAUNCHER="$(command -v isaac)"
else
    echo "Isaac Sim 4.5 Python not found. Set ISAAC_PYTHON to its python.sh path." >&2
    exit 1
fi

cd "$PROJECT_ROOT"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
exec "$PYTHON_LAUNCHER" "$@"
