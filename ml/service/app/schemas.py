"""Схеми запитів/відповідей API / API request and response schemas."""
from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    model: str = "tfidf_logreg"


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=100)
    model: str = "tfidf_logreg"


class TokenWeight(BaseModel):
    token: str
    weight: float


class Prediction(BaseModel):
    model: str
    probability: float
    label: str
    explanation: list[TokenWeight]
