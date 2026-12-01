#!/usr/bin/env bash
# Idempotent: kind cluster "mlops" + kube-prometheus-stack + API v1. Needs registry versions 1 and 2.
set -euo pipefail
export MLFLOW_DISABLE_AGENT_HINT=1
PY="${PYTHON:-.venv/Scripts/python.exe}"
[ -n "${PYTHON:-}" ] || [ -x "$PY" ] || PY=".venv/bin/python"
CLUSTER=mlops

for n in 1 2; do
  if ! docker image inspect "ai4i-api:v$n" >/dev/null 2>&1; then
    "$PY" scripts/export_model.py "$n"
    docker build -q --build-arg MODEL_VERSION="$n" -t "ai4i-api:v$n" .
  fi
done

kind get clusters | grep -qx "$CLUSTER" || kind create cluster --config k8s/kind-config.yaml
kubectl config use-context "kind-$CLUSTER" >/dev/null
for n in 1 2; do kind load docker-image "ai4i-api:v$n" --name "$CLUSTER"; done

helm repo add prometheus-community https://prometheus-community.github.io/helm-charts >/dev/null 2>&1 || true
helm repo update prometheus-community >/dev/null
helm upgrade --install kps prometheus-community/kube-prometheus-stack \
  --namespace monitoring --create-namespace -f k8s/monitoring-values.yaml --wait --timeout 10m

kubectl apply -f k8s/api.yaml -f k8s/prometheus-rule.yaml -f k8s/grafana-dashboard.yaml
kubectl rollout status deployment/ai4i-api --timeout=180s
echo "API http://localhost:30080  Prometheus http://localhost:30090  Grafana http://localhost:30030 (admin/admin)"
