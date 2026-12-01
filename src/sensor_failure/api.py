import json
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from sensor_failure import predict, registry

log = logging.getLogger("sensor_failure.api")
log.setLevel(logging.INFO)
log.addHandler(logging.StreamHandler(sys.stdout))  # bare message: each record is one JSON line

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
    response = await call_next(request)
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
    label, proba = predict.predict_one(request.app.state.model, **body.model_dump())
    return PredictResponse(
        prediction=label, probability=proba, model_version=request.app.state.version
    )
