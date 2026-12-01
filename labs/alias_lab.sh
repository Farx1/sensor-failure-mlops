#!/usr/bin/env bash
# Lab: a running API keeps the version it resolved at startup, even if the alias moves.
# Needs registry versions 1 and 2 (scripts/seed_registry.sh). Leaves champion -> v1.
set -euo pipefail
export MLFLOW_DISABLE_AGENT_HINT=1
PY="${PYTHON:-.venv/Scripts/python.exe}"
[ -n "${PYTHON:-}" ] || [ -x "$PY" ] || PY=".venv/bin/python"
PORT=8002
PID=""
stop() { [ -n "$PID" ] && kill "$PID" 2>/dev/null && wait "$PID" 2>/dev/null || true; PID=""; }
trap stop EXIT

start() {
  MODEL_URI='models:/ai4i-failure@champion' "$PY" -m uvicorn sensor_failure.api:app --port $PORT \
    --no-access-log >/dev/null 2>&1 &
  PID=$!
  for _ in $(seq 1 60); do curl -sf localhost:$PORT/health >/dev/null && return 0; sleep 1; done
  echo "API did not start" >&2; exit 1
}
health() { echo "GET /health -> $(curl -s localhost:$PORT/health)"; }

"$PY" scripts/set_alias.py champion 1
echo "--- start API with MODEL_URI=models:/ai4i-failure@champion"; start; health
echo "--- move alias while the process runs"; "$PY" scripts/set_alias.py champion 2
health
echo "--- restart"; stop; start; health
echo "--- restore"; stop; "$PY" scripts/set_alias.py champion 1
