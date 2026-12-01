#!/usr/bin/env bash
# Full demo: cluster + monitoring + API v1, then v1 -> slow v2 -> rollback with real load.
# Writes results/demo-<date>.md. Needs registry versions 1 and 2 (scripts/seed_registry.sh).
set -euo pipefail
PY="${PYTHON:-.venv/Scripts/python.exe}"
[ -n "${PYTHON:-}" ] || [ -x "$PY" ] || PY=".venv/bin/python"
bash scripts/cluster_up.sh
"$PY" -m pytest -m e2e tests/e2e -s -p no:cacheprovider
