"""End to end on the kind cluster `mlops` (scripts/cluster_up.sh): healthy v1, slow v2 detected by
the Prometheus alert, rollback to v1. Run: pytest -m e2e tests/e2e -s

Latencies are client side (load generator -> NodePort), the alert is evaluated by Prometheus.
"""

import json
import subprocess
import time
import urllib.request
from datetime import date
from pathlib import Path

import loadgen
import pytest

pytestmark = pytest.mark.e2e

ROOT = Path(__file__).resolve().parents[2]
# 127.0.0.1, not localhost: on Windows "localhost" tries IPv6 first and adds ~200 ms per request
API, PROM = "http://127.0.0.1:30080", "http://127.0.0.1:30090"
THRESHOLD_S = 0.2
# 10 req/s: with the 300 ms delay, 20 req/s saturated the 2 pods (p95 several seconds, queueing
# inside the pods, cause not investigated) and hid the delay itself. See README, limits.
RATE = 10
WINDOW_S = 20
STABLE_HEALTH_CALLS = 10
ALERT = "PredictLatencyP95High"
CONTEXT = ["--context", "kind-mlops"]


def kubectl(*args, check=True):
    return subprocess.run(["kubectl", *CONTEXT, *args], cwd=ROOT, capture_output=True, text=True,
                          check=check)


def get_json(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.loads(r.read())


def served_version():
    return get_json(f"{API}/health")["model_version"]


def rollout_done():
    return kubectl("rollout", "status", "deployment/ai4i-api", "--timeout=1s", check=False
                   ).returncode == 0


def alert_state():
    alerts = get_json(f"{PROM}/api/v1/alerts")["data"]["alerts"]
    return next((a["state"] for a in alerts if a["labels"]["alertname"] == ALERT), "inactive")


def wait_for(condition, timeout, what):
    start = time.time()
    while time.time() - start < timeout:
        if condition():
            return time.time() - start
        time.sleep(1)
    raise AssertionError(f"timeout after {timeout}s waiting for {what}")


def stable_v1():
    try:
        return all(served_version() == "1" for _ in range(STABLE_HEALTH_CALLS))
    except OSError:
        return False


@pytest.fixture
def v1_deployed():
    kubectl("apply", "-f", "k8s/api.yaml")
    kubectl("rollout", "pause", "deployment/ai4i-api")
    kubectl("set", "image", "deployment/ai4i-api", "api=ai4i-api:v1")
    kubectl("set", "env", "deployment/ai4i-api", "ARTIFICIAL_DELAY_MS-")
    kubectl("rollout", "resume", "deployment/ai4i-api")
    kubectl("rollout", "status", "deployment/ai4i-api", "--timeout=180s")
    wait_for(stable_v1, 60, "v1 served")
    wait_for(lambda: alert_state() == "inactive", 120, f"{ALERT} inactive")


def test_slow_v2_fires_alert_and_rollback_restores_v1(v1_deployed):
    gen = loadgen.LoadGen(API, rate=RATE).start()
    try:
        time.sleep(WINDOW_S + 15)  # first 15 s: pods warm up, not measured
        before = gen.p95_last(WINDOW_S)
        assert before < THRESHOLD_S, f"v1 not healthy: p95 {before:.3f}s"
        assert alert_state() == "inactive"

        t_deploy = time.time()
        kubectl("patch", "deployment", "ai4i-api", "--patch-file", "k8s/patch-v2-slow.yaml")
        wait_for(lambda: alert_state() == "firing", 240, f"{ALERT} firing")
        time_to_alert = time.time() - t_deploy
        wait_for(rollout_done, 120, "v2 rollout")
        assert served_version() == "2"
        time.sleep(WINDOW_S)
        during = gen.p95_last(WINDOW_S)
        assert during > THRESHOLD_S, f"v2 not slow: p95 {during:.3f}s"

        t_undo = time.time()
        kubectl("rollout", "undo", "deployment/ai4i-api")
        wait_for(
            lambda: rollout_done() and stable_v1() and gen.p95_last(10) < THRESHOLD_S,
            240, "rollout done + version 1 on 10 calls + p95 below threshold",
        )
        recovery = time.time() - t_undo
        time.sleep(WINDOW_S)
        after = gen.p95_last(WINDOW_S)
        assert after < THRESHOLD_S, f"p95 after rollback {after:.3f}s"
        wait_for(lambda: alert_state() != "firing", 120, f"{ALERT} resolved")
    finally:
        gen.stop()

    errors = sum(1 for r in gen.rows if r[2] != 200)
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    stamp = date.today().isoformat()
    gen.write_csv(results / f"demo-{stamp}.csv")
    report = f"""# Rollback demo, {stamp}

Scenario: API v1 on kind (2 replicas) under constant load, then v2 with ARTIFICIAL_DELAY_MS=300,
then `kubectl rollout undo`. Reproduce: `bash scripts/demo.sh`.

| Measure | Value |
|---|---|
| Load | {RATE} req/s constant, fixed payload, {len(gen.rows)} requests in total |
| Failed requests (status != 200) | {errors} |
| p95 before (v1, last {WINDOW_S} s) | {before * 1000:.0f} ms |
| p95 during (v2 slow, last {WINDOW_S} s) | {during * 1000:.0f} ms |
| p95 after (v1 restored, {WINDOW_S} s after recovery) | {after * 1000:.0f} ms |
| Alert threshold | p95 over 30 s > {THRESHOLD_S * 1000:.0f} ms for 15 s |
| `kubectl patch` launch to alert firing | {time_to_alert:.0f} s |
| `kubectl rollout undo` launch to recovered | {recovery:.0f} s |

Recovered means all three hold: rollout finished, {STABLE_HEALTH_CALLS} consecutive `/health` calls
return version 1, client p95 over the last 10 s is below {THRESHOLD_S * 1000:.0f} ms.
Both delays are measured from the moment the kubectl command is launched (`t_deploy`, `t_undo`).
Each check runs kubectl and HTTP calls, then waits 1 s, so the resolution is a few seconds.
The alert returned to inactive within 120 s after recovery (asserted).
Latencies are measured by the load generator on the host (through the kind NodePort).
Deployment started at {time.strftime('%H:%M:%S', time.localtime(t_deploy))},
rollback at {time.strftime('%H:%M:%S', time.localtime(t_undo))} (local time).
"""
    (results / f"demo-{stamp}.md").write_text(report)
    print(report)
