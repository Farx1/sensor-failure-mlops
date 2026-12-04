# sensor-failure-mlops

![python](https://img.shields.io/badge/python-3.11-blue) ![license](https://img.shields.io/badge/license-MIT-green) ![CI](https://github.com/Farx1/sensor-failure-mlops/actions/workflows/ci.yml/badge.svg)

A machine failure classifier served over HTTP, with a model registry, an immutable image per model
version, Prometheus alerting on latency and an automated rollback test on a local Kubernetes cluster.
The model is deliberately simple. The project is about shipping and operating it.

## Problem

Predict `Machine failure` from five sensor readings and the product type, using the synthetic
[AI4I 2020 dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
(10 000 rows, 3.4 % failures). The service must:

- return a prediction and a probability for one reading,
- report which model version produced the answer,
- detect a latency regression after a deployment and recover by rolling back.

## Architecture

```mermaid
flowchart LR
    UCI[UCI dataset] --> TRAIN[train.py]
    TRAIN -->|metrics gate| REG[(MLflow registry<br/>sqlite + mlruns)]
    REG -->|export_model.py N| EXP[build/model-vN]
    EXP -->|docker build| IMG[image ai4i-api:vN]
    IMG -->|kind load| K8S

    subgraph K8S[kind cluster mlops]
        API[Deployment ai4i-api<br/>2 replicas]
        PROM[Prometheus + Alertmanager]
        GRAF[Grafana]
        API -->|/metrics every 5 s| PROM
        PROM --> GRAF
    end

    LOAD[loadgen.py] -->|POST /predict| API
    TEST[e2e rollback test] -->|kubectl, alerts API| K8S

    classDef store fill:#eef,stroke:#446
    classDef job fill:#efe,stroke:#464
    class REG,EXP,IMG store
    class TRAIN,LOAD,TEST job
```

Code layout:

| Path | Role |
|---|---|
| `src/sensor_failure/features.py` | dataset download, feature list, stratified split |
| `src/sensor_failure/train.py` | pipeline, metrics, quality gate, MLflow registration |
| `src/sensor_failure/predict.py` | command line prediction with input validation |
| `src/sensor_failure/registry.py` | load a model by `MODEL_URI`, report the version number |
| `src/sensor_failure/api.py` | FastAPI app: `/predict`, `/health`, `/ready`, `/metrics` |
| `scripts/` | export, alias, load generator, cluster setup, demo |
| `k8s/` | kind config, Prometheus stack values, API manifests, rule, dashboard |
| `tests/unit`, `tests/contract`, `tests/e2e` | unit, API contract, Kubernetes rollback test |

## Quickstart

Needs Python 3.11, uv, Docker, kind, kubectl and helm. On the exFAT disk used for development,
hardlinks fail, hence `UV_LINK_MODE=copy`.

```bash
export UV_LINK_MODE=copy
uv venv .venv && uv pip install -r requirements-dev.txt && uv pip install --no-deps -e .
bash scripts/seed_registry.sh      # downloads data, trains, registers v1 and v2, alias champion -> v1
.venv/Scripts/python.exe -m pytest --cov   # unit + contract tests (use .venv/bin/python on Linux)
bash scripts/demo.sh               # kind + Prometheus + Grafana + API v1, then the rollback scenario
```

To run the alias lab separately, use the optional command `bash labs/alias_lab.sh`. The demo leaves the cluster
running: API on `http://127.0.0.1:30080`, Prometheus on `:30090`, Grafana on `:30030` (admin/admin,
local only).

## Reproduce by milestone

The git history follows these steps. Each commit was verified before it was made.

1. Rule-based CLI: `python predict.py --torque 40 --rpm 1500` printed `{"prediction": 0, ...}`
   (power failure rule: W = torque x rpm x 2 pi / 60, failure if below 3500 W or above 9000 W).
2. Training and CLI: `python -m sensor_failure.train`, then
   `python -m sensor_failure.predict --type L --air-temperature 298.1 --process-temperature 308.6 --rpm 1551 --torque 42.8 --tool-wear 0`
   in separate processes returned the same answer and the same `model_version`.
3. API and image: `bash scripts/parity_check.sh` sends the same requests to local uvicorn and to the
   container and diffs the answers.
4. Registry: `bash scripts/seed_registry.sh`, `python scripts/export_model.py 1`,
   `docker build --build-arg MODEL_VERSION=1 -t ai4i-api:v1 .`, `bash labs/alias_lab.sh`.
5. Kubernetes and monitoring: `bash scripts/demo.sh`.
6. CI and docs: `.github/workflows/ci.yml`.

## Results

The numbers come from two sources. The local runs use the development machine (Windows 11,
16 CPUs, Docker Desktop, kind v0.30). The CI runs use a GitHub Actions runner (ubuntu-26.04, kind).
Nothing is estimated. [Latest green CI run](https://github.com/Farx1/sensor-failure-mlops/actions/runs/46709404653)
(commit `f63c28d`).

### Model, reserved test set (stratified 20 %, `random_state=42`)

| Version | Trees | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| v1 (alias champion) | 100 | 0.754 | 0.676 | 0.713 | 0.970 |
| v2 | 300 | 0.692 | 0.662 | 0.677 | 0.970 |

Test set: 2000 rows, failure rate 0.034. Recall is limited by the data: the failures are rare
and some are random (`RNF`).

### Rollback demo and test suite

| Measure | Local (Docker Desktop, Windows, 2026-12-01) | GitHub Actions runner (ubuntu-26.04, kind) |
|---|---|---|
| Load | 10 req/s constant, fixed payload, 1332 requests | 10 req/s constant, fixed payload, 1458 requests |
| p95 before (v1) | 32 ms | 10 ms |
| p95 during (v2 with 300 ms delay) | 401 ms | 322 ms |
| p95 after rollback | 46 ms | 10 ms |
| `kubectl patch` to alert `PredictLatencyP95High` firing | 36 s | 52 s |
| `kubectl rollout undo` to recovered | 21 s | 19 s |
| Failed requests | 11 of 1332 with a connection error (status 0), all during rollouts | 15 of 1458 (status != 200) |
| Unit and contract tests | 83 passed, coverage 98.7 % | 83 passed |
| e2e rollback test | 1 passed | 1 passed in 147 s |
| Trivy image scan | skipped locally | run |

The local report is `results/demo-2026-12-01.md`. The CI report is an artifact of the run.

Recovered means: rollout finished, 10 consecutive `/health` calls return version 1, and the client
p95 over the last 10 s is below 200 ms. Latencies are measured by the load generator on the host,
through the kind port mapping.

The delays in this table start when the kubectl command returns. From this version on, the test
measures them from the launch of the command (`t_deploy`, `t_undo`).

Earlier runs at 20 req/s on the same cluster gave p95 before of 37 to 69 ms and recovery of 33 to
56 s (see Limits for why the demo now uses 10 req/s). The recovery time varies with pod start time
and node load.

The coverage threshold is 85 %. One e2e test runs the rollback scenario on the cluster.

![Grafana dashboard](docs/grafana-dashboard.png)

The screenshot was taken after several demo runs. It also shows two earlier runs at 20 req/s.

## Alias lab

`labs/alias_lab.md` records the real output. The API started with
`MODEL_URI=models:/ai4i-failure@champion` served v1. After `champion` moved to v2, the running
process still reported v1. A restart reported v2.

An alias resolves once, at startup. For that reason the images embed a frozen version number
(`scripts/export_model.py N`, image `ai4i-api:vN`) and the API reports the number, never the alias.

## Design decisions

- Frozen version, not an alias. With an alias, replicas started at different times serve different
  models, and a rollback does not change the replicas that are already running. An image tag
  `vN` states what it serves, and `kubectl rollout undo` returns to the previous tag.
- Leakage columns are excluded. `TWF`, `HDF`, `PWF`, `OSF` and `RNF` are the failure causes.
  `Machine failure` is 1 when any of them is 1. Using them gives a near perfect score that is
  worthless in production, where the cause is not known before the failure. `UDI` and
  `Product ID` are identifiers.
- Quality gate. `train` refuses to save or register a model if recall is below `--min-recall`
  (0.5) or ROC AUC is below `--min-auc` (0.9) on the reserved test set. Both are tested.
- p95 over 30 s above 200 ms for 15 s. The mean hides a slow tail. Measured p95 on healthy v1 is
  32 to 69 ms, so 200 ms leaves a margin against noise and is far below the 300 ms regression.
  A 30 s window holds six 5 s scrapes, and `for: 15s` avoids firing on a single bad scrape.
- Probes. `/health` is liveness (the process answers). `/ready` is readiness (a model is loaded).
  The rolling update uses `maxUnavailable: 0`, so capacity never drops during a deployment.
- Single thread inference. The saved forest uses `n_jobs=1`. Threads cost more than they save for
  one row.
- Tool wear may be 0. A new tool has 0 min of wear, so this field accepts 0 while the other
  numeric fields must be greater than 0. All must be finite.
- 422 responses do not echo the input. The default body would contain `NaN`, which JSON cannot
  carry, and turned a validation error into a 500 before this was handled.
- Models are saved with cloudpickle. The default skops format refuses scikit-learn trees unless
  every type is whitelisted. Load only models you produced.
- The CI image job registers a model in a local MLflow store and exports it, so the Dockerfile has
  the same input in CI and locally.

## What I would do next

- Push images to a registry and deploy by digest instead of `kind load`.
- Add a canary step: send 10 % of traffic to the new version and let the alert block promotion.
- Store the dataset hash with each registered version.
- Track input drift, since a latency alert says nothing about prediction quality.
- Add authentication to the API and a NetworkPolicy around it.

## Limits

- The data is synthetic. The metrics say nothing about real machines.
- At 20 req/s the slow v2 saturated the two pods (p95 of several seconds, requests queueing in the
  pods). I did not find the cause, so the demo uses 10 req/s. At 10 req/s the 300 ms delay shows up
  as p95 of about 400 ms.
- The load generator runs on the host and reaches the cluster through the Docker Desktop port
  mapping. Absolute latencies include that hop. Use `127.0.0.1`: on Windows `localhost` adds about
  200 ms per request.
- In the local run, 11 requests (0.8 %) failed during the rollouts with a connection error.
- Prometheus, Alertmanager and Grafana use a small local configuration. Grafana has the password
  `admin`. Alertmanager has no receiver configured, so alerts are only visible in Prometheus.
- The GitHub Actions workflow runs lint, tests, image build, the Trivy scan and the
  `helm/kind-action` e2e job on a GitHub-hosted runner. Local runs skip the Trivy scan.
- Single node cluster, no resource contention from other workloads.

## Credits

[Nizarassad/mlops-pipeline](https://github.com/Nizarassad/mlops-pipeline) (MIT) was consulted
after the first prototype of this project, as a reference.

## License

MIT, see `LICENSE`.
