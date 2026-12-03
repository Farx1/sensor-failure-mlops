import json
import re
import time

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from sensor_failure import api
from sensor_failure.api import app

BODY = {"type": "L", "air_temperature": 298.1, "process_temperature": 308.6,
        "rotational_speed": 1551, "torque": 42.8, "tool_wear": 0}


@pytest.fixture
def client(model_dir, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    with TestClient(app) as c:  # runs lifespan: model loaded once at startup
        yield c


def test_predict_returns_contract(client):
    r = client.post("/predict", json=BODY)
    assert r.status_code == 200
    out = r.json()
    assert set(out) == {"prediction", "probability", "model_version"}
    assert out["prediction"] in (0, 1) and 0 <= out["probability"] <= 1


def test_predict_is_deterministic(client):
    assert client.post("/predict", json=BODY).json() == client.post("/predict", json=BODY).json()


def test_health_and_predict_report_same_version(client):
    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert client.post("/predict", json=BODY).json()["model_version"] == health["model_version"]


def test_ready_is_distinct_from_health(client):
    assert client.get("/ready").json()["status"] == "ready"


@pytest.mark.parametrize("field", ["air_temperature", "process_temperature",
                                   "rotational_speed", "torque"])
@pytest.mark.parametrize("bad", [0, -1, "abc", None])
def test_predict_rejects_invalid_numbers(client, field, bad):
    assert client.post("/predict", json={**BODY, field: bad}).status_code == 422


def test_predict_rejects_nan_and_infinity(client):
    for token in ("NaN", "Infinity"):
        raw = json.dumps(BODY).replace("42.8", token)
        r = client.post("/predict", content=raw, headers={"content-type": "application/json"})
        assert r.status_code == 422, token


@pytest.mark.parametrize("field", ["air_temperature", "process_temperature",
                                   "rotational_speed", "torque", "tool_wear"])
def test_predict_rejects_values_above_float32_max_without_counting_error(client, field):
    before = sample("predict_errors_total")
    assert client.post("/predict", json={**BODY, field: 1e308}).status_code == 422
    assert sample("predict_errors_total") == before


def test_predict_rejects_negative_tool_wear_but_accepts_zero(client):
    assert client.post("/predict", json={**BODY, "tool_wear": -1}).status_code == 422
    assert client.post("/predict", json={**BODY, "tool_wear": 0}).status_code == 200


@pytest.mark.parametrize("bad", ["X", "l", "", 1])
def test_predict_rejects_unknown_type(client, bad):
    assert client.post("/predict", json={**BODY, "type": bad}).status_code == 422


def test_predict_rejects_missing_field(client):
    body = {k: v for k, v in BODY.items() if k != "torque"}
    assert client.post("/predict", json=body).status_code == 422


def test_request_id_echoed_or_generated_and_logged_as_json(client, caplog):
    caplog.set_level("INFO", logger="sensor_failure.api")
    assert client.get("/health", headers={"x-request-id": "abc"}).headers["x-request-id"] == "abc"
    generated = client.get("/health").headers["x-request-id"]
    assert len(generated) == 32
    line = json.loads(caplog.records[-1].message)
    assert line["request_id"] == generated and line["status"] == 200
    assert line["model_version"].startswith("local-") and line["latency_ms"] >= 0


def test_valid_request_id_is_echoed_unchanged_and_logged(client, caplog):
    caplog.set_level("INFO", logger="sensor_failure.api")
    response = client.get("/health", headers={"x-request-id": "A-b_1.2"})
    assert response.headers["x-request-id"] == "A-b_1.2"
    assert json.loads(caplog.records[-1].message)["request_id"] == "A-b_1.2"


@pytest.mark.parametrize("bad", ["a" * 65, "bad id!", "a/b"])
def test_invalid_request_id_is_replaced_by_uuid_hex(client, caplog, bad):
    caplog.set_level("INFO", logger="sensor_failure.api")
    returned = client.get("/health", headers={"x-request-id": bad}).headers["x-request-id"]
    assert re.fullmatch(r"[0-9a-f]{32}", returned)
    assert json.loads(caplog.records[-1].message)["request_id"] == returned


def test_invalid_request_id_is_replaced_on_422(client):
    response = client.post("/predict", json={}, headers={"x-request-id": "bad id!"})
    assert response.status_code == 422
    assert re.fullmatch(r"[0-9a-f]{32}", response.headers["x-request-id"])


def test_invalid_request_id_is_replaced_on_500(client, monkeypatch):
    def boom(*_, **__):
        raise RuntimeError("model broke")

    monkeypatch.setattr(api.predict, "predict_one", boom)
    response = client.post("/predict", json=BODY, headers={"x-request-id": "bad id!"})
    assert response.status_code == 500
    assert re.fullmatch(r"[0-9a-f]{32}", response.headers["x-request-id"])


def sample(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0


def test_metrics_count_predictions_per_model_version(client):
    version = client.get("/health").json()["model_version"]
    before = sample("predict_latency_seconds_count", model_version=version)
    client.post("/predict", json=BODY)
    assert sample("predict_latency_seconds_count", model_version=version) == before + 1
    text = client.get("/metrics").text
    assert "predict_latency_seconds_bucket" in text and "predict_errors_total" in text


def test_artificial_delay_slows_predict(client, monkeypatch):
    monkeypatch.setattr(api, "ARTIFICIAL_DELAY_MS", 120)
    start = time.perf_counter()
    assert client.post("/predict", json=BODY).status_code == 200
    assert time.perf_counter() - start >= 0.12


@pytest.mark.parametrize("raw", ["-1", "nan", "inf", "abc"])
def test_invalid_artificial_delay_is_rejected(monkeypatch, raw):
    monkeypatch.setenv("ARTIFICIAL_DELAY_MS", raw)
    with pytest.raises(ValueError, match="ARTIFICIAL_DELAY_MS"):
        api.delay_ms_from_env()


@pytest.mark.parametrize("raw", ["0", "150"])
def test_valid_artificial_delay_is_accepted(monkeypatch, raw):
    monkeypatch.setenv("ARTIFICIAL_DELAY_MS", raw)
    assert api.delay_ms_from_env() == float(raw)


def test_missing_artificial_delay_defaults_to_zero(monkeypatch):
    monkeypatch.delenv("ARTIFICIAL_DELAY_MS", raising=False)
    assert api.delay_ms_from_env() == 0


def test_prediction_failure_increments_error_counter(client, monkeypatch):
    def boom(*_, **__):
        raise RuntimeError("model broke")

    monkeypatch.setattr(api.predict, "predict_one", boom)
    before = sample("predict_errors_total")
    assert client.post("/predict", json=BODY).status_code == 500
    assert sample("predict_errors_total") == before + 1


def test_unhandled_error_returns_500_with_request_id_and_is_logged(client, monkeypatch, caplog):
    def boom(*_, **__):
        raise RuntimeError("model broke")

    monkeypatch.setattr(api.predict, "predict_one", boom)
    caplog.set_level("INFO", logger="sensor_failure.api")
    response = client.post("/predict", json=BODY, headers={"x-request-id": "rid-500"})
    assert response.status_code == 500
    assert response.headers["x-request-id"] == "rid-500"
    line = json.loads(caplog.records[-1].message)
    assert line["status"] == 500 and line["request_id"] == "rid-500"
