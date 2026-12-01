#!/usr/bin/env bash
# Same request against local uvicorn and the container: responses must be identical.
# Usage: scripts/parity_check.sh [image]   (needs models/ and the venv python on PATH or .venv)
set -euo pipefail
IMAGE="${1:-ai4i-api:dev}"
PY="${PYTHON:-.venv/Scripts/python.exe}"
[ -x "$PY" ] || PY="${PYTHON:-.venv/bin/python}"
BODY='{"type":"L","air_temperature":298.1,"process_temperature":308.6,"rotational_speed":1551,"torque":42.8,"tool_wear":0}'

cleanup() { kill "${LOCAL_PID:-}" 2>/dev/null || true; docker rm -f parity >/dev/null 2>&1 || true; }
trap cleanup EXIT

"$PY" -m uvicorn sensor_failure.api:app --port 8001 --no-access-log >/dev/null 2>&1 &
LOCAL_PID=$!
docker run -d --name parity -p 8000:8000 "$IMAGE" >/dev/null

wait_for() { for _ in $(seq 1 60); do curl -sf "$1/health" >/dev/null && return 0; sleep 1; done; echo "timeout $1" >&2; exit 1; }
wait_for http://localhost:8001
wait_for http://localhost:8000

for path in /health "/predict -H content-type:application/json -d $BODY"; do
  # shellcheck disable=SC2086
  a="$(curl -s http://localhost:8001$path)"; b="$(curl -s http://localhost:8000$path)"
  echo "local:     $a"; echo "container: $b"
  diff <(echo "$a") <(echo "$b") && echo "IDENTICAL"
done
