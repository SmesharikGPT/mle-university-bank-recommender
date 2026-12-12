import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field, field_validator

from bank_reco.features import PRODUCTS, PROFILE_CATEGORICAL, PROFILE_NUMERIC
from bank_reco.model import load_model, rank_products

LOGGER = logging.getLogger(__name__)
DEFAULT_MODEL = Path("models/model.bin")
PRODUCTION_MODEL = Path("runtime/model.bin")
PROFILE_FIELDS = PROFILE_NUMERIC + PROFILE_CATEGORICAL
PRODUCT_SET = frozenset(PRODUCTS)
TRACKED_PATHS = ("/recommend", "/health/live", "/health/ready")
VALIDATION_LOCATIONS = {"body", "clients", "profile", "owned_products", "top_k", *PROFILE_FIELDS}

HTTP_REQUESTS = Counter(
    "bank_reco_http_requests_total", "Запросы к рабочим эндпоинтам", ("endpoint", "status_class")
)
RECOMMEND_DURATION = Histogram(
    "bank_reco_recommend_duration_seconds",
    "Полное время обработки запроса рекомендаций",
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
    model_version: str
    predictions: list[ClientPrediction]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    MODEL_READY.set(0)
    model_path = PRODUCTION_MODEL if PRODUCTION_MODEL.exists() else DEFAULT_MODEL
    try:
        app.state.model = load_model(Path(os.environ.get("MODEL_PATH") or model_path))
    except Exception:
        LOGGER.exception("Ошибка загрузки модели рекомендаций")
    else:
        MODEL_READY.set(1)
        LOGGER.info("Загружена модель %s", app.state.model.version)

    try:
        yield
    finally:
        app.state.model = None
        MODEL_READY.set(0)


app = FastAPI(title="Рекомендации банковских продуктов", version="1.0", lifespan=lifespan)


@app.middleware("http")
async def measure_requests(request: Request, call_next):
    path = request.url.path
    if path not in TRACKED_PATHS:
        return await call_next(request)

    start = perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        HTTP_REQUESTS.labels(path, f"{status_code // 100}xx").inc()
        if path == "/recommend":
            RECOMMEND_DURATION.observe(perf_counter() - start)


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, exc: RequestValidationError):
    # В ответ попадает путь к полю без присланных значений и произвольных ключей.
    errors = []
    for error in exc.errors():
        location = [part for part in error["loc"] if isinstance(part, int) or part in VALIDATION_LOCATIONS]
        errors.append({"loc": location, "type": error["type"], "msg": error["msg"]})
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get("/health/live", summary="Проверить доступность API")
def live() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/ready", summary="Проверить готовность модели")
def ready(request: Request) -> dict[str, str]:
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    return {"status": "ready", "model_version": model.version}


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})


@app.post("/recommend", summary="Подобрать новые продукты")
def recommend(payload: RecommendRequest, request: Request) -> RecommendResponse:
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")

    profiles = [client.profile.model_dump() | client.owned_products for client in payload.clients]
    frame = pd.DataFrame(profiles)
    eligible = frame.loc[:, list(PRODUCTS)].to_numpy() == 0
    try:
        scores = model.score(frame)
        if scores.shape != eligible.shape or not np.isfinite(scores[eligible]).all():
            raise ValueError("Некорректные оценки кандидатов")
        ranked = rank_products(scores, eligible, k=payload.top_k)
    except Exception as error:
        LOGGER.error("Ошибка расчета рекомендаций (%s)", type(error).__name__)
        raise HTTPException(status_code=500, detail="Не удалось рассчитать рекомендации") from None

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

    return RecommendResponse(model_version=model.version, predictions=predictions)
