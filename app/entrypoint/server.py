from __future__ import annotations

import time
import json
import uuid
import logging
from collections.abc import AsyncIterator

from contextlib import asynccontextmanager
from entities.entitie import InferenceRequest
from adapters.model_adapter import ModelAdapter
from domain.logging_config import setup_logging

import pandas as pd
from pydantic import ValidationError
from fastapi import FastAPI, Request, Response


setup_logging()
logger = logging.getLogger(__name__)


def initialize(fastapi_app: FastAPI) -> None:
    logger.info("Inicializando a API...")
    fastapi_app.state.inference = ModelAdapter.load()
    fastapi_app.state.setup = True
    

#----------------------------
# FastAPI app
#----------------------------
@asynccontextmanager
async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
    "Carrega o modelo antes de iniciar o trafego e libera ao desligar"
    initialize(fastapi_app)
    try:
        yield
    finally:
        logger.info("Encerrando aplicacao: liberando dependecias")
        fastapi_app.state.inference = None


app = FastAPI(
    title = "Previsao de Churn",
    description = "SageMaker Endpoint para previsao de churn",
    version = "1.0.0",
    lifespan = lifespan,
)

app.state.inference = None


#----------------------------
# Endpoints
#----------------------------
@app.get("/ping")
async def ping() -> Response:
    if getattr(app.state, "setup", False) and getattr(app.state, "inference", None) is not None:
        return Response(content="\n", status_code=200, media_type="application/json")
    return Response(status_code=503)

@app.post("/invocations")
async def predict(request: Request) -> Response:
    request_id = str(uuid.uuid4())
    t0 = time.perf_counter()

    content_type = request.headers.get("content-type", "application/json")
    if "application/json" not in content_type.lower():
        return Response(
            content="Unsupported media type",
            status_code=415,
        )

    try:
        raw_data = await request.body()
        payload = InferenceRequest.model_validate(json.loads(raw_data))

        if app.state.inference is None:
            return Response(status_code=503)

        result = app.state.inference.predict(pd.DataFrame([payload.model_dump()]))

        logger.info(
            "Inferencia finalizada",
            extra={
                "request_id": request_id,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                "event": "inference_metrics",
                "records_processed": 1,
                "prediction": result["prediction"],
                "churn_probability": round(result["churn_probability"], 6),
                "prediction_confidence": round(max(result["churn_probability"], 1 - result["churn_probability"]), 6),
                "inference_latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                "model_version": app.state.inference.metadata.get("version", "unknown"),
            },
        )

        return result

    except UnicodeDecodeError:
        logger.warning(
            "Corpo da requisicao nao possui codificacao UTF-8 valida",
            extra={
                "request_id": request_id,
                "event": "invalid_encoding",
            },
        )

        return Response(
            content="Codificacao UTF-8 invalida",
            status_code=400,
        )

    except json.JSONDecodeError:
        return Response(
            content="JSON Invalido",
            status_code=400,
        )

    except ValidationError as exc:
        logger.warning(
            f"Payload invalido: {exc}",
            extra={"request_id": request_id, "event":"erro"},
        )

        return Response(
            content="Payload invalido",
            status_code=422,
        )

    except Exception as exc:
        logger.exception(
            f"Inferencia falhou: {exc}",
            extra={"request_id": request_id, "event":"erro"},
        )

        return Response(
            content="Error interno",
            status_code=500,
        )
