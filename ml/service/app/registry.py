"""Реєстр моделей: завантаження при старті / Model registry: loading at startup."""
import os
from pathlib import Path

from app.predictors.base import BasePredictor
from app.predictors.dummy import DummyPredictor
from app.predictors.emb import EmbeddingPredictor
from app.predictors.rules import RulesPredictor
from app.predictors.tfidf import TfidfPredictor
from app.predictors.xlmr import XlmrPredictor

MODELS_DIR = Path(os.getenv("MODELS_DIR", Path(__file__).resolve().parents[2] / "models"))


class ModelRegistry:
    def __init__(self, models_dir: Path = MODELS_DIR):
        self._predictors: dict[str, BasePredictor] = {
            "dummy": DummyPredictor(),
            "rules": RulesPredictor(),
            "tfidf_logreg": TfidfPredictor(models_dir / "tfidf_logreg.joblib"),
            "emb_lr": EmbeddingPredictor(models_dir / "emb_lr.joblib"),
            "xlmr": XlmrPredictor(models_dir / "xlmr"),
        }

    def get(self, name: str) -> BasePredictor | None:
        return self._predictors.get(name)

    def status(self) -> dict[str, bool]:
        return {name: p.is_ready for name, p in self._predictors.items()}

    def available(self) -> list[str]:
        return [name for name, p in self._predictors.items() if p.is_ready]
