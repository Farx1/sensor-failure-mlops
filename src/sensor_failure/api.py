import json
import logging
import math
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from sensor_failure import predict, registry

log = logging.getLogger("sensor_failure.api")
log.setLevel(logging.INFO)
log.addHandler(logging.StreamHandler(sys.stdout))  # bare message: each record is one JSON line


def delay_ms_from_env() -> float:
    raw = os.environ.get("ARTIFICIAL_DELAY_MS", "0")
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"ARTIFICIAL_DELAY_MS invalide: {raw!r}") from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"ARTIFICIAL_DELAY_MS invalide: {raw!r}")
    return value


ARTIFICIAL_DELAY_MS = delay_ms_from_env()
PREDICT_LATENCY = Histogram(
    "predict_latency_seconds", "Time spent in /predict", ["model_version"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1, 2.5),
)
PREDICT_ERRORS = Counter("predict_errors_total", "Unhandled errors in /predict")

Positive = Field(gt=0, allow_inf_nan=False)


class PredictRequest(BaseModel):
    type: Literal["L", "M", "H"]
    air_temperature: float = Positive
    process_temperature: float = Positive
    rotational_speed: float = Positive
    torque: float = Positive
    tool_wear: float = Field(ge=0, allow_inf_nan=False)  # a fresh tool has 0 min of wear


class PredictResponse(BaseModel):
    prediction: int
    probability: float
    model_version: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    if uri := os.environ.get("MODEL_URI"):
        app.state.model, app.state.version = registry.load(uri)
    else:  # no registry: model saved by `python -m sensor_failure.train`
        app.state.model, app.state.version = predict.load(os.environ.get("MODEL_DIR", "models"))
    yield


app = FastAPI(title="sensor-failure", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_request(_: Request, exc: RequestValidationError):
    # default body echoes the offending input; NaN/Infinity there is not serialisable as JSON
    detail = [{k: e[k] for k in ("loc", "msg", "type")} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


@app.middleware("http")
async def access_log(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("unhandled error")
        response = JSONResponse(status_code=500, content={"detail": "Internal Server Error"})
    response.headers["x-request-id"] = request_id
    log.info(json.dumps({
        "request_id": request_id,
        "method": request.method,
        "path": request.url.path,
        "status": response.status_code,
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
        "model_version": getattr(request.app.state, "version", None),
    }))
    return response


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/health")
def health(request: Request):
    """Liveness: the process is up."""
    return {"status": "ok", "model_version": request.app.state.version}


@app.get("/ready")
def ready(request: Request):
    """Readiness: a model is loaded and can serve."""
    if getattr(request.app.state, "model", None) is None:
        raise HTTPException(503, "model not loaded")
    return {"status": "ready", "model_version": request.app.state.version}


@app.post("/predict")
def predict_endpoint(body: PredictRequest, request: Request) -> PredictResponse:
    start = time.perf_counter()
    try:
        # controlled regression for the rollback demo, 0 everywhere else
        time.sleep(ARTIFICIAL_DELAY_MS / 1000)
        label, proba = predict.predict_one(request.app.state.model, **body.model_dump())
    except Exception:
        PREDICT_ERRORS.inc()
        raise
    finally:
        PREDICT_LATENCY.labels(request.app.state.version).observe(time.perf_counter() - start)
    return PredictResponse(
        prediction=label, probability=proba, model_version=request.app.state.version
    )
