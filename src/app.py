"""FastAPI prediction service: /health, /predict, /explain, /stats, /version (+ auto /docs).

/explain takes the same input as /predict and says how much each feature moved the forecast
(src/explain.py).

Monitoring: a middleware times every request. /stats shows the request count,
average latency overall and per endpoint (with p95 and max), and how long the
model itself takes per prediction. Every request is also logged with its
latency (visible in `docker logs`). Counters live in memory and reset when the
app restarts.
"""

import json
import logging
import os
import pickle
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from src.explain import NotExplainable, explain
from src.prepare_data import FEATURES, add_derived

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.pkl")

DESCRIPTION = """
District-level crop yield forecasts for Pakistan (wheat, rice, cotton, sugarcane), in tonnes per
hectare, from each district's last three yields, the season's weather and the soil.

**How to use this page:** open an endpoint, press **Execute**. The request is already filled in
with a real district (Faisalabad wheat 2025); change any value and execute again.

| Endpoint | What it gives |
|---|---|
| `POST /predict` | the forecast yield (t/ha) |
| `POST /explain` | the same forecast, and how much each input moved it up or down (%) |
| `GET /version` | which model and data version are serving, and their scores |
| `GET /stats` | requests served and response times since this copy started |
| `GET /health` | `{"status": "ok"}` when the service is up |

Requests sent to the public address go to the live copy of the service (blue or green); the
`X-Deploy-Color` response header says which one answered.
"""

TAGS = [
    {"name": "Forecast", "description": "Forecast a district's yield, and see what drove it."},
    {"name": "Model and data", "description": "Which model is serving and how the service is doing."},
    {"name": "Service", "description": "Is the service up."},
]

app = FastAPI(
    title="Pakistan District Crop Yield API",
    description=DESCRIPTION,
    version=os.getenv("IMAGE_TAG") or "local build",
    openapi_tags=TAGS,
    # /docs: requests ready to execute, request time shown, the "Schemas" list at the bottom hidden
    swagger_ui_parameters={"tryItOutEnabled": True, "displayRequestDuration": True,
                           "defaultModelsExpandDepth": -1, "docExpansion": "list"},
)

logger = logging.getLogger("crop_yield_api")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)
logger.propagate = False

# ---------- monitoring ----------

RECENT = 1000  # latencies kept per endpoint for the p95 figure
_lock = threading.Lock()
_started = time.time()
_stats = {"count": 0, "total_ms": 0.0, "status": {}, "paths": {}, "model_count": 0, "model_ms": 0.0}


def _path_label(path):
    """Known endpoints by name; anything else (typos, scanners) is grouped as 'other'."""
    known = {route.path for route in app.routes}
    return path if path in known else "other"


def _record(path, status, ms):
    label = _path_label(path)
    with _lock:
        _stats["count"] += 1
        _stats["total_ms"] += ms
        group = f"{status // 100}xx"
        _stats["status"][group] = _stats["status"].get(group, 0) + 1
        p = _stats["paths"].setdefault(label, {"count": 0, "total_ms": 0.0, "max_ms": 0.0, "recent": deque(maxlen=RECENT)})
        p["count"] += 1
        p["total_ms"] += ms
        p["max_ms"] = max(p["max_ms"], ms)
        p["recent"].append(ms)


@app.middleware("http")
async def track_requests(request: Request, call_next):
    """Count and time every request; log one line per request."""
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        ms = (time.perf_counter() - start) * 1000
        _record(request.url.path, 500, ms)
        logger.exception("%s %s 500 %.1fms", request.method, request.url.path, ms)
        raise
    ms = (time.perf_counter() - start) * 1000
    response.headers["X-Latency-ms"] = f"{ms:.1f}"
    _record(request.url.path, response.status_code, ms)
    logger.info("%s %s %d %.1fms", request.method, request.url.path, response.status_code, ms)
    return response

_model = None


def load_model(path=MODEL_PATH):
    """Load the trained pipeline once and cache it."""
    global _model
    if _model is None:
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found. Run python -m src.train first.")
        with open(path, "rb") as f:
            _model = pickle.load(f)
    return _model


# A real row of the training table: Faisalabad, wheat, 2025 (data/gold/processed.csv). It fills the
# request on /docs, so "Execute" works at once; tests/test_app.py checks it still matches the table.
EXAMPLE = {"district": "Faisalabad", "province": "Punjab", "crop": "wheat", "year": 2025,
           "season_tmax_mean": 29.57, "season_rain_mm": 63.93, "heat_days_40c": 22, "rain_anomaly": -19.59,
           "soil_ph": 8.02, "soil_oc": 7.18, "soil_clay": 20.99, "soil_sand": 34.26, "soil_nitrogen": 0.73,
           "prev_yield": 3.764, "prev2_yield": 3.659, "prev3_yield": 3.276}


class YieldInput(BaseModel):
    district: str = Field(..., min_length=1, description="District name, e.g. Faisalabad")
    province: Literal[
        "Punjab", "Sindh", "Khyber Pakhtunkhwa", "Balochistan", "Islamabad"
    ]
    crop: Literal["wheat", "cotton", "rice", "sugarcane"]
    year: int = Field(..., ge=1980, le=2100, description="Harvest year")
    season_tmax_mean: float = Field(..., ge=-10, le=60, description="Mean daily maximum temperature in the season (C)")
    season_rain_mm: float = Field(..., ge=0, le=5000, description="Rain in the season (mm)")
    heat_days_40c: int = Field(..., ge=0, le=200, description="Days in the season over 40 C")
    rain_anomaly: float = Field(..., description="Season rain minus the district's normal (mm)")
    soil_ph: float = Field(..., ge=3, le=11, description="Soil pH")
    soil_oc: float = Field(..., ge=0, description="Soil organic carbon (g/kg)")
    soil_clay: float = Field(..., ge=0, le=100, description="Soil clay (%)")
    soil_sand: float = Field(..., ge=0, le=100, description="Soil sand (%)")
    soil_nitrogen: float = Field(..., ge=0, description="Soil nitrogen (g/kg)")
    prev_yield: float = Field(..., gt=0, description="Yield 1 year before (t/ha)")
    prev2_yield: float = Field(..., gt=0, description="Yield 2 years before (t/ha)")
    prev3_yield: float = Field(..., gt=0, description="Yield 3 years before (t/ha)")


# The request body of /predict and /explain, with the example shown (in this order) on /docs.
ForecastRequest = Annotated[YieldInput, Body(openapi_examples={
    "faisalabad_wheat_2025": {"summary": "Faisalabad wheat 2025 (a real row)", "value": EXAMPLE}})]


class YieldOutput(BaseModel):
    district: str
    crop: str
    year: int
    predicted_yield_t_ha: float


@app.get("/", include_in_schema=False)
def root():
    """The bare address opens the interactive docs instead of 'Not Found'."""
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["Service"], summary="Is the service up")
def health():
    return {"status": "ok"}


VERSION_FIELDS = ["registered_version", "model_type", "trained_at", "data_version", "data_rows",
                  "data_newest_year", "data_inputs_sha256", "git_commit", "val_score", "test_score",
                  "train_end"]  # train_end: last training year, the reference of the drift check (src/drift.py)


@app.get("/version", tags=["Model and data"], summary="Which model and data are serving")
def version():
    """Which model is serving, and which data version and code it was trained on (models/best_run.json)."""
    path = os.path.join(os.path.dirname(MODEL_PATH) or ".", "best_run.json")
    if not os.path.exists(path):
        raise HTTPException(status_code=503, detail=f"{path} not found: no trained model")
    with open(path) as f:
        run = json.load(f)
    # deploy_color: "blue" or "green" when run in the blue-green setup, else null
    # image_tag: the version tag of the image (e.g. v3.1) when built by the release workflow, else null
    return {"deploy_color": os.getenv("DEPLOY_COLOR"), "image_tag": os.getenv("IMAGE_TAG") or None,
            **{k: run.get(k) for k in VERSION_FIELDS}}


@app.post("/predict", response_model=YieldOutput, tags=["Forecast"], summary="Forecast the yield (t/ha)")
def predict(data: ForecastRequest):
    """The forecast yield for one district, crop and year, from its inputs (example: Faisalabad
    wheat 2025)."""
    try:
        model = load_model()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    start = time.perf_counter()
    row = add_derived(pd.DataFrame([data.model_dump()]))[FEATURES]
    pred = float(model.predict(row)[0])
    model_ms = (time.perf_counter() - start) * 1000
    with _lock:
        _stats["model_count"] += 1
        _stats["model_ms"] += model_ms
    return YieldOutput(
        district=data.district,
        crop=data.crop,
        year=data.year,
        predicted_yield_t_ha=round(pred, 3),
    )


class Effect(BaseModel):
    feature: str
    value: str | float | int
    effect_percent: float = Field(..., description="% change this feature makes to the forecast")
    direction: Literal["up", "down", "none"]


class ExplainOutput(BaseModel):
    district: str
    crop: str
    year: int
    predicted_yield_t_ha: float
    recent_average_t_ha: float = Field(..., description="Mean of the previous 3 years' yields")
    baseline_t_ha: float = Field(..., description="Forecast before any feature is looked at")
    effects: list[Effect] = Field(..., description="Largest effect first")
    how_to_read: str
    method: str


@app.post("/explain", response_model=ExplainOutput, tags=["Forecast"],
          summary="Forecast, and what moved it up or down")
def explain_prediction(data: ForecastRequest):
    """Same input as /predict: the forecast, and how much each feature moved it up or down.

    Start from `baseline_t_ha` and apply each `effect_percent` in turn (largest first in the
    list); the result is `predicted_yield_t_ha`."""
    try:
        model = load_model()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    row = add_derived(pd.DataFrame([data.model_dump()]))[FEATURES]
    try:
        result = explain(model, row)
    except NotExplainable as e:
        raise HTTPException(status_code=501, detail=str(e))
    return ExplainOutput(district=data.district, crop=data.crop, year=data.year, **result)


@app.get("/stats", tags=["Model and data"], summary="Requests served and response times")
def stats():
    """Request count and latency since the app started (resets on restart)."""
    with _lock:
        count = _stats["count"]
        endpoints = {
            path: {
                "count": p["count"],
                "average_latency_ms": round(p["total_ms"] / p["count"], 2),
                "p95_latency_ms": round(float(np.percentile(list(p["recent"]), 95)), 2),
                "max_latency_ms": round(p["max_ms"], 2),
            }
            for path, p in sorted(_stats["paths"].items())
        }
        model_count = _stats["model_count"]
        return {
            "total_requests": count,
            "average_latency_ms": round(_stats["total_ms"] / count, 2) if count else 0.0,
            "status_codes": dict(sorted(_stats["status"].items())),
            "endpoints": endpoints,
            "model": {
                "predictions": model_count,
                "average_model_latency_ms": round(_stats["model_ms"] / model_count, 2) if model_count else 0.0,
            },
            "uptime_seconds": round(time.time() - _started, 1),
            "started_at": datetime.fromtimestamp(_started, tz=timezone.utc).isoformat(timespec="seconds"),
        }
