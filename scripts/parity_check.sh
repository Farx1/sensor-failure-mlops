#!/usr/bin/env bash
set -euo pipefail
IMAGE="${1:-ai4i-api:v1}"
. "$(dirname "$0")/_py.sh"
BODY='{"type":"L","air_temperature":298.1,"process_temperature":308.6,"rotational_speed":1551,"torque":42.8,"tool_wear":0}'

cleanup() { kill "${LOCAL_PID:-}" 2>/dev/null || true; docker rm -f parity >/dev/null 2>&1 || true; }
trap cleanup EXIT

MODEL_URI="build/model-v${IMAGE##*:v}" "$PY" -m uvicorn sensor_failure.api:app --port 8001 --no-access-log >/dev/null 2>&1 &
LOCAL_PID=$!
docker run -d --name parity -p 8000:8000 "$IMAGE" >/dev/null

wait_for() { for _ in $(seq 1 60); do curl -sf "$1/health" >/dev/null && return 0; sleep 1; done; echo "timeout $1" >&2; exit 1; }
wait_for http://localhost:8001
wait_for http://localhost:8000

compare() {
  local path="$1"; shift
  local a b
  a="$(curl -sf "http://localhost:8001$path" "$@")"; b="$(curl -sf "http://localhost:8000$path" "$@")"
  echo "local:     $a"; echo "container: $b"
  diff <(echo "$a") <(echo "$b") && echo "IDENTICAL" || { echo "DIFFERENT" >&2; exit 1; }
}

compare /health
compare /predict -H content-type:application/json -d "$BODY"
