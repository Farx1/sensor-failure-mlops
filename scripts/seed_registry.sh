#!/usr/bin/env bash
# Register v1 (100 trees) and v2 (300 trees), champion -> v1. Run on a fresh mlflow.db.
set -euo pipefail
export MLFLOW_DISABLE_AGENT_HINT=1
PY="${PYTHON:-.venv/Scripts/python.exe}"
[ -n "${PYTHON:-}" ] || [ -x "$PY" ] || PY=".venv/bin/python"
"$PY" -m sensor_failure.train --register --n-estimators 100
"$PY" -m sensor_failure.train --register --n-estimators 300
"$PY" scripts/set_alias.py champion 1
