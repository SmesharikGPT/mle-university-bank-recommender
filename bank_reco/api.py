import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import BoundedSemaphore
from time import perf_counter
from typing import Annotated
from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.datastructures import MutableHeaders
from starlette.exceptions import HTTPException as StarletteHTTPException

from bank_reco.features import PRODUCTS, PROFILE_CATEGORICAL, PROFILE_NUMERIC
from bank_reco.model import load_model, rank_products

LOGGER = logging.getLogger("bank_reco.requests")
API_VERSION = "2.0.0"
DEFAULT_MODEL = Path("models/model.bin")
PRODUCTION_MODEL = Path("runtime/model.bin")
PROFILE_FIELDS = PROFILE_NUMERIC + PROFILE_CATEGORICAL
PRODUCT_SET = frozenset(PRODUCTS)
PREDICTION_PATHS = ("/predict", "/recommend")
TRACKED_PATHS = (*PREDICTION_PATHS, "/health", "/health/live", "/health/ready", "/version")
KNOWN_PATHS = {*TRACKED_PATHS, "/metrics", "/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}
VALIDATION_LOCATIONS = {"body", "clients", "profile", "owned_products", "top_k", *PROFILE_FIELDS}
MAX_BODY_BYTES = 256 * 1024
MAX_PARALLEL_SCORES = 2

HTTP_REQUESTS = Counter(
    "bank_reco_http_requests_total", "Запросы к рабочим эндпоинтам", ("endpoint", "status_class")
)
RECOMMEND_DURATION = Histogram(
    "bank_reco_recommend_duration_seconds",
    "Время обработки запросов /predict и /recommend",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
MODEL_READY = Gauge("bank_reco_model_ready", "Модель загружена в память")
SCORED_CLIENTS = Counter("bank_reco_scored_clients_total", "Клиенты с рассчитанным ответом")
EMPTY_LISTS = Counter("bank_reco_empty_recommendations_total", "Клиенты с пустым ответом")
MISSING_PROFILE = Counter(
    "bank_reco_missing_profile_values_total", "Пропуски в анкетах клиентов", ("feature",)
)
RECOMMENDED = Counter(
    "bank_reco_recommended_products_total", "Частота продуктов в рекомендациях", ("product",)
)

for path in TRACKED_PATHS:
    for status_class in ("2xx", "3xx", "4xx", "5xx"):
        HTTP_REQUESTS.labels(path, status_class)
for field in PROFILE_FIELDS:
    MISSING_PROFILE.labels(field)
for product in PRODUCTS:
    RECOMMENDED.labels(product)

Flag = Annotated[int, Field(ge=0, le=1)]
Category = Annotated[str, Field(max_length=128)]
MAX_TENURE = float(np.finfo(np.float32).max)
Tenure = Annotated[int, Field(ge=0, le=int(MAX_TENURE))] | Annotated[float, Field(ge=0, le=MAX_TENURE)]


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True, allow_inf_nan=False)

    antiguedad: Tenure | None = None
    ind_actividad_cliente: Flag | None = None
    ind_nuevo: Flag | None = None
    tiprel_1mes: Category | None = None
    segmento: Category | None = None
    canal_entrada: Category | None = None


class ClientSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    profile: Profile = Field(default_factory=Profile)
    owned_products: dict[str, Flag] = Field(min_length=len(PRODUCTS), max_length=len(PRODUCTS))

    @field_validator("owned_products")
    @classmethod
    def validate_products(cls, products: dict[str, int]) -> dict[str, int]:
        if products.keys() != PRODUCT_SET:
            raise ValueError("Укажите статус для каждого из 24 продуктов из справочника")
        return products


class RecommendRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    clients: Annotated[list[ClientSnapshot], Field(min_length=1, max_length=100)]
    top_k: Annotated[int, Field(ge=1, le=7)] = 7


class Recommendation(BaseModel):
    product: str
    score: float


class ClientPrediction(BaseModel):
    recommendations: list[Recommendation]


class RecommendResponse(BaseModel):
    request_id: str
    model_version: str
    predictions: list[ClientPrediction]


def log_event(event: str, **fields) -> None:
    LOGGER.info(json.dumps({"event": event, **fields}, ensure_ascii=False))


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not LOGGER.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False

    app.state.model = None
    app.state.scoring_slots = BoundedSemaphore(MAX_PARALLEL_SCORES)
    MODEL_READY.set(0)
    model_path = PRODUCTION_MODEL if PRODUCTION_MODEL.exists() else DEFAULT_MODEL
    try:
        app.state.model = load_model(Path(os.environ.get("MODEL_PATH") or model_path))
    except Exception as error:
        log_event("model_load", status="failed", error_type=type(error).__name__)
    else:
        MODEL_READY.set(1)
        log_event("model_load", status="ready", model_version=app.state.model.version)

    try:
        yield
    finally:
        app.state.model = None
        MODEL_READY.set(0)


class RequestContextMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        start = perf_counter()
        state = scope.setdefault("state", {})
        state.update(request_id=uuid4().hex, input_bytes=0)
        request = Request(scope)
        model = getattr(request.app.state, "model", None)
        path = scope["path"]
        prediction = path in PREDICTION_PATHS and request.method == "POST"
        status = 500
        response_started = False

        async def bounded_receive():
            message = await receive()
            state["input_bytes"] += len(message.get("body", b""))
            if state["input_bytes"] > MAX_BODY_BYTES:
                raise HTTPException(413, "Тело запроса превышает 256 КиБ")
            return message

        async def send_with_context(message):
            nonlocal status, response_started
            if message["type"] == "http.response.start":
                status = message["status"]
                response_started = True
                MutableHeaders(scope=message)["X-Request-ID"] = state["request_id"]
            await send(message)

        try:
            if prediction:
                media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                if media_type != "application/json":
                    raise HTTPException(415, "Передайте тело с Content-Type: application/json")
            await self.app(scope, bounded_receive if prediction else receive, send_with_context)
        except Exception as error:
            if response_started:
                raise
            if isinstance(error, StarletteHTTPException):
                response = http_error_response(request, error)
            else:
                state["error_type"] = type(error).__name__
                response = JSONResponse(
                    {"request_id": state["request_id"], "detail": "Внутренняя ошибка сервиса"}, status_code=500
                )
            await response(scope, receive, send_with_context)
        finally:
            duration = perf_counter() - start
            if path in TRACKED_PATHS:
                HTTP_REQUESTS.labels(path, f"{status // 100}xx").inc()
            if prediction:
                RECOMMEND_DURATION.observe(duration)
            log_event(
                "request",
                request_id=state["request_id"],
                method=request.method if request.method in {"GET", "POST", "HEAD", "OPTIONS"} else "OTHER",
                route=path if path in KNOWN_PATHS else "<другой>",
                status=status,
                duration_ms=round(duration * 1000, 3),
                inference_ms=state.get("inference_ms"),
                model_version=model.version if model is not None else None,
                input_bytes=state["input_bytes"],
                batch_size=state.get("batch_size"),
                top_k=state.get("top_k"),
                result_count=state.get("result_count"),
                empty_count=state.get("empty_count"),
                error_type=state.get("error_type"),
            )


app = FastAPI(title="Рекомендации банковских продуктов", version=API_VERSION, lifespan=lifespan)
app.add_middleware(RequestContextMiddleware)

def http_error_response(request: Request, error: StarletteHTTPException) -> JSONResponse:
    return JSONResponse(
        {"request_id": request.state.request_id, "detail": error.detail},
        status_code=error.status_code,
        headers=error.headers,
    )


@app.exception_handler(StarletteHTTPException)
async def handle_http_error(request: Request, error: StarletteHTTPException) -> JSONResponse:
    return http_error_response(request, error)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
    # В ответ попадает путь к полю без присланных значений и произвольных ключей.
    errors = []
    for error in exc.errors():
        location = [part for part in error["loc"] if isinstance(part, int) or part in VALIDATION_LOCATIONS]
        errors.append({"loc": location, "type": error["type"]})
    return JSONResponse({"request_id": request.state.request_id, "detail": errors}, status_code=422)


@app.get("/health/live", summary="Проверить доступность API")
def live(request: Request) -> dict[str, str]:
    return {"request_id": request.state.request_id, "status": "ok"}


@app.get("/health", summary="Проверить готовность модели")
@app.get("/health/ready", summary="Проверить готовность модели")
def ready(request: Request) -> dict[str, str]:
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    return {"request_id": request.state.request_id, "status": "ready", "model_version": model.version}


@app.get("/version", summary="Получить версии API и модели")
def version(request: Request) -> dict[str, str | None]:
    model = getattr(request.app.state, "model", None)
    return {
        "request_id": request.state.request_id,
        "api_version": API_VERSION,
        "model_version": model.version if model is not None else None,
    }


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})


@app.post("/predict", summary="Подобрать новые продукты")
@app.post("/recommend", summary="Подобрать новые продукты")
def recommend(payload: RecommendRequest, request: Request) -> RecommendResponse:
    request.state.batch_size = len(payload.clients)
    request.state.top_k = payload.top_k
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")

    slots = request.app.state.scoring_slots
    if not slots.acquire(blocking=False):
        raise HTTPException(status_code=503, detail="Сервис занят, повторите запрос позже", headers={"Retry-After": "1"})
    try:
        profiles = [client.profile.model_dump() | client.owned_products for client in payload.clients]
        frame = pd.DataFrame(profiles)
        eligible = frame.loc[:, list(PRODUCTS)].to_numpy() == 0
        start = perf_counter()
        scores = model.score(frame)
        request.state.inference_ms = round((perf_counter() - start) * 1000, 3)
        if scores.shape != eligible.shape or not np.isfinite(scores[eligible]).all():
            raise ValueError("Некорректные оценки кандидатов")
        ranked = rank_products(scores, eligible, k=payload.top_k)
    except Exception as error:
        request.state.error_type = type(error).__name__
        raise HTTPException(status_code=500, detail="Не удалось рассчитать рекомендации") from None
    finally:
        slots.release()

    predictions = []
    for row, product_indices in enumerate(ranked):
        recommendations = [
            Recommendation(product=PRODUCTS[index], score=float(scores[row, index]))
            for index in product_indices
            if index >= 0
        ]
        for item in recommendations:
            RECOMMENDED.labels(item.product).inc()
        if not recommendations:
            EMPTY_LISTS.inc()
        predictions.append(ClientPrediction(recommendations=recommendations))

    SCORED_CLIENTS.inc(len(frame))
    for field in PROFILE_FIELDS:
        missing_count = sum(row[field] is None or row[field] == "" for row in profiles)
        MISSING_PROFILE.labels(field).inc(missing_count)

    request.state.result_count = sum(len(item.recommendations) for item in predictions)
    request.state.empty_count = sum(not item.recommendations for item in predictions)
    return RecommendResponse(request_id=request.state.request_id, model_version=model.version, predictions=predictions)
