"""
ML-сервіс: лише інференс. Тренування — у ml/research.
ML service: inference only. Training lives in ml/research.

Запуск / Run:  uvicorn app.main:app --reload --port 8000
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.registry import ModelRegistry
from app.schemas import BatchPredictRequest, Prediction, PredictRequest

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("ml-service")

registry: ModelRegistry | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Моделі завантажуються один раз / Models are loaded once
    global registry
    registry = ModelRegistry()
    logger.info("Статус моделей / Models status: %s", registry.status())
    yield


app = FastAPI(title="Rumor Detection ML Service", version="0.1.0", lifespan=lifespan)


def _predictor(name: str):
    predictor = registry.get(name)
    if predictor is None:
        raise HTTPException(status_code=400, detail=f"Невідома модель / Unknown model: {name}")
    if not predictor.is_ready:
        raise HTTPException(status_code=503, detail=f"Модель не завантажена / Model not loaded: {name}")
    return predictor


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "models": registry.status()}


@app.get("/models")
def models() -> list[str]:
    return registry.available()


@app.post("/predict", response_model=Prediction)
def predict(req: PredictRequest) -> Prediction:
    return _predictor(req.model).predict(req.text)


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(req: BatchPredictRequest) -> list[Prediction]:
    predictor = _predictor(req.model)
    return [predictor.predict(t) for t in req.texts]
